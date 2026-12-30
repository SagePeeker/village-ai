#!/usr/bin/env python3
"""Run Village AI v3 benchmarks, save reusable checkpoint, or answer --ask in <0.1s."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from village_ai.memory import build_default_cave_wall
from village_ai.model import VillageLoopedMoE, build_dataset
from village_ai.multihop import MULTIHOP_DIM_IN, build_multihop_dataset
from village_ai.pipeline import VillagePipeline, evaluate_rag_rescue
from village_ai.scheduler import (
    build_mixed_workload,
    compare_schedulers,
    run_pressure_autoscaling,
)
from village_ai.tuner import (
    autotune_layout,
    autotune_scheduler_thresholds,
    compare_stopwatches,
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
CHECKPOINT_PATH = RESULTS_DIR / "village_model.json"


def _load_or_train_village(force_train: bool = False) -> tuple[VillageLoopedMoE, list[float], list, list, list, list]:
    train_data, test_data = build_dataset(samples_per_archetype=16, noise_std=0.11, seed=7)
    noisy_train, noisy_eval = build_dataset(samples_per_archetype=40, noise_std=0.30, seed=99)
    if not force_train and CHECKPOINT_PATH.exists():
        return VillageLoopedMoE.load_json(str(CHECKPOINT_PATH)), [], train_data, test_data, noisy_train, noisy_eval

    looped = VillageLoopedMoE(
        d_model=10,
        per_loop_router=True,
        tie_weights=True,
        use_campfire=True,
        diversity_weight=0.25,
        load_balance_weight=0.08,
        seed=42,
    )
    loss_hist = looped.fit(train_data, epochs=28, batch_size=16, lr=0.032, seed=123)
    looped.save_json(str(CHECKPOINT_PATH))
    return looped, loss_hist, train_data, test_data, noisy_train, noisy_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Village AI v3 benchmark and fast interactive CLI")
    parser.add_argument("--ask", type=str, default=None, help="Run a custom natural-language prompt")
    parser.add_argument("--retrain", action="store_true", help="Force retraining instead of loading checkpoint")
    args = parser.parse_args()

    t0 = time.perf_counter()
    wall = build_default_cave_wall()

    if args.ask:
        looped, _, _, _, _, _ = _load_or_train_village(force_train=args.retrain)
        pipeline = VillagePipeline(looped, wall)
        ans = pipeline.ask(args.ask, use_rag=True)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        print(f"Prompt:    {ans.prompt} ({elapsed_ms} ms)")
        print(f"Answer:    {ans.answer_text}")
        print(f"Cave Wall: {ans.cave_wall_hit} (score={ans.rag_score})")
        print(
            f"Laps used: {ans.trace.laps_used} | lap1_conf={ans.trace.lap1_confidence:.3f} "
            f"| latent_delta={ans.trace.latent_delta_norms}"
        )
        for i, rt in enumerate(ans.trace.lap_routes):
            print(
                f"  Lap {i + 1}: {rt} | campfire_norm={ans.trace.lap_campfire_norm[i]} "
                f"| halt={ans.trace.lap_halt_probs[i]}"
            )
        if ans.checklist:
            print(f"Checklist: {ans.checklist.summary}")
            print(f"Picked:    {ans.checklist.picked}")
        return

    # Always retrain cleanly during full benchmark runs and refresh checkpoint.
    looped, loss_hist, train_data, test_data, noisy_train, noisy_eval = _load_or_train_village(force_train=True)
    pipeline = VillagePipeline(looped, wall)

    # Creature trait ablations (same data, seed, epochs)
    lazy_boss = VillageLoopedMoE(
        d_model=10, per_loop_router=False, tie_weights=True, use_campfire=True,
        diversity_weight=0.0, load_balance_weight=0.0, seed=42,
    )
    lazy_boss.fit(train_data, epochs=28, batch_size=16, lr=0.032, seed=123)

    no_campfire = VillageLoopedMoE(
        d_model=10, per_loop_router=True, tie_weights=True, use_campfire=False,
        diversity_weight=0.25, load_balance_weight=0.08, seed=42,
    )
    no_campfire.fit(train_data, epochs=28, batch_size=16, lr=0.032, seed=123)

    dense_param_matched = VillageLoopedMoE(
        d_model=10, max_loops=1, per_loop_router=True, tie_weights=True, use_campfire=True,
        diversity_weight=0.0, load_balance_weight=0.08, seed=42,
    )
    dense_param_matched.fit(train_data, epochs=28, batch_size=16, lr=0.032, seed=123)

    untied_compute_matched = VillageLoopedMoE(
        d_model=10, max_loops=4, per_loop_router=True, tie_weights=False, use_campfire=True,
        diversity_weight=0.25, load_balance_weight=0.08, seed=42,
    )
    untied_compute_matched.fit(train_data, epochs=28, batch_size=16, lr=0.032, seed=123)

    comparisons = {
        "looped_moe_adaptive": looped.evaluate(noisy_eval, halt_threshold=0.65),
        "looped_moe_fixed_4": looped.evaluate(noisy_eval, forced_loops=4),
        "looped_moe_clean_adaptive": looped.evaluate(test_data, halt_threshold=0.65),
        "lazy_boss_fixed_4": lazy_boss.evaluate(noisy_eval, forced_loops=4),
        "no_campfire_fixed_4": no_campfire.evaluate(noisy_eval, forced_loops=4),
        "dense_1pass_param_matched": dense_param_matched.evaluate(noisy_eval, forced_loops=1),
        "untied_4block_compute_matched": untied_compute_matched.evaluate(noisy_eval, forced_loops=4),
    }
    lap_curve = {str(k): looped.evaluate(noisy_eval, forced_loops=k) for k in range(1, 5)}

    # v3 Multi-Hop Pointer-Chasing Benchmark on strictly unseen 4-node directed graphs!
    mh_train, mh_test = build_multihop_dataset(
        n_train_graphs=85, n_test_graphs=25, hops_choices=(1, 2, 3), seed=2026
    )
    mh_dense = VillageLoopedMoE(
        d_in=MULTIHOP_DIM_IN, d_model=12, n_experts=4, n_classes=4, max_loops=1,
        tie_weights=True, diversity_weight=0.0, load_balance_weight=0.06, seed=42,
    )
    mh_dense_loss = mh_dense.fit(mh_train, epochs=24, batch_size=24, lr=0.028, seed=7)

    mh_looped = VillageLoopedMoE(
        d_in=MULTIHOP_DIM_IN, d_model=12, n_experts=4, n_classes=4, max_loops=3,
        tie_weights=True, diversity_weight=0.15, load_balance_weight=0.06, seed=42,
    )
    mh_looped_loss = mh_looped.fit(mh_train, epochs=24, batch_size=24, lr=0.028, seed=7)

    mh_untied = VillageLoopedMoE(
        d_in=MULTIHOP_DIM_IN, d_model=12, n_experts=4, n_classes=4, max_loops=3,
        tie_weights=False, diversity_weight=0.15, load_balance_weight=0.06, seed=42,
    )
    mh_untied_loss = mh_untied.fit(mh_train, epochs=24, batch_size=24, lr=0.028, seed=7)

    mh_eval = {
        "train_count": len(mh_train),
        "test_count": len(mh_test),
        "dense_1pass": {
            **mh_dense.evaluate(mh_test, forced_loops=1),
            "loss_end": round(mh_dense_loss[-1], 4),
        },
        "looped_3lap": {
            **mh_looped.evaluate(mh_test, forced_loops=3),
            "loss_end": round(mh_looped_loss[-1], 4),
        },
        "untied_3block": {
            **mh_untied.evaluate(mh_test, forced_loops=3),
            "loss_end": round(mh_untied_loss[-1], 4),
        },
        "looped_by_lap": {str(k): mh_looped.evaluate(mh_test, forced_loops=k) for k in range(1, 4)},
    }

    # Stopwatch RL on the HARD Multi-Hop task (zero oracle hop labels — only Lap-1 confidence!)
    mh_unguarded_sw, mh_guarded_sw = compare_stopwatches(mh_looped, mh_train, mh_test)

    # Sample latent convergence trace on a hard 3-hop unseen query
    sample_3hop = next(ex for ex in mh_test if ex.tier == 3)
    sample_mh_trace = mh_looped.infer(sample_3hop.x, query_name=sample_3hop.name, true_label=sample_3hop.label, forced_loops=3)

    # Natural-Language End-to-End Pipeline demos (now includes numeric weight filter!) + RAG rescue
    nl_prompts = [
        "ant",
        "why does a penguin swim like a fish",
        "heavy semi-aquatic animal that walks on land and swims in rivers",
        "find 1 red Afghan apple out of 10",
        "find 2 red Kashmiri apples over 180g out of 10000",
    ]
    nl_demos = []
    for p in nl_prompts:
        ans = pipeline.ask(p, use_rag=True)
        nl_demos.append(
            {
                "prompt": ans.prompt,
                "answer_text": ans.answer_text,
                "cave_wall_hit": ans.cave_wall_hit,
                "rag_score": ans.rag_score,
                "laps_used": ans.trace.laps_used,
                "lap1_confidence": ans.trace.lap1_confidence,
                "latent_delta_norms": ans.trace.latent_delta_norms,
                "lap_routes": ans.trace.lap_routes,
                "lap_campfire_norm": ans.trace.lap_campfire_norm,
                "lap_halt_probs": ans.trace.lap_halt_probs,
                "switched": ans.trace.switched_expert_between_laps,
                "checklist_summary": ans.checklist.summary if ans.checklist else None,
                "checklist_picked": ans.checklist.picked if ans.checklist else None,
            }
        )

    rag_rescue = evaluate_rag_rescue(pipeline)

    # 4-Way Easy/Hard Lane Scheduler benchmark + rush-hour lap-cap comparison
    workload = build_mixed_workload(seed=99, n_jobs=120, rush_hour=True)
    sched_results = compare_schedulers(workload, slo_ticks=6)
    sched_capped = run_pressure_autoscaling(workload, rush_hour_lap_cap=2, slo_ticks=6)

    # Creature-task Stopwatch RL + Autotuners
    unguarded_sw, guarded_sw = compare_stopwatches(looped, noisy_train, noisy_eval)
    layout_tune = autotune_layout(mh_looped, mh_test)
    sched_tune = autotune_scheduler_thresholds(workload, slo_ticks=6)

    elapsed_s = round(time.perf_counter() - t0, 2)

    results = {
        "version": "v3-multihop-checkpointed",
        "runtime_seconds": elapsed_s,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "dataset": {
            "train_count": len(train_data),
            "test_count": len(test_data),
            "noisy_eval_count": len(noisy_eval),
            "noisy_std": 0.30,
        },
        "training": {
            "looped_loss_start": round(loss_hist[0], 4),
            "looped_loss_end": round(loss_hist[-1], 4),
        },
        "comparisons": comparisons,
        "noisy_accuracy_by_forced_lap": lap_curve,
        "multihop": {
            **mh_eval,
            "stopwatch": {
                "unguarded": asdict(mh_unguarded_sw),
                "guarded": asdict(mh_guarded_sw),
            },
            "sample_3hop_trace": asdict(sample_mh_trace),
        },
        "nl_demos": nl_demos,
        "rag_rescue": rag_rescue,
        "schedulers": [asdict(m) for m in sched_results],
        "scheduler_rush_hour_capped": asdict(sched_capped),
        "stopwatch": {
            "unguarded": asdict(unguarded_sw),
            "guarded": asdict(guarded_sw),
        },
        "layout_autotuner": asdict(layout_tune),
        "scheduler_autotuner": asdict(sched_tune),
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = RESULTS_DIR / "last_run.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"=== VILLAGE AI v3 RUN ({elapsed_s}s) ===")
    print(f"\n[Creature Traits — Noisy Stress Test (std=0.30, n={len(noisy_eval)})]")
    for key in [
        "dense_1pass_param_matched",
        "looped_moe_adaptive",
        "looped_moe_fixed_4",
        "lazy_boss_fixed_4",
        "no_campfire_fixed_4",
        "untied_4block_compute_matched",
    ]:
        ev = comparisons[key]
        print(
            f"  {key:30s} | params={ev['params']:4d} | acc={ev['accuracy']:.1%} | "
            f"T3={ev['by_tier']['3']['accuracy']:.1%} | switch={ev['cross_hut_switch_rate']:.1%}"
        )

    print(f"\n[Multi-Hop Pointer Chasing — Unseen Graphs (train={len(mh_train)}, test={len(mh_test)})]")
    for key in ["dense_1pass", "looped_3lap", "untied_3block"]:
        ev = mh_eval[key]
        tiers = " | ".join(f"{k}hop={v['accuracy']:.1%}" for k, v in ev["by_tier"].items())
        print(f"  {key:15s} | params={ev['params']:4d} | acc={ev['accuracy']:.1%} | {tiers} | loss={ev['loss_end']}")
    print(
        "  Looped by lap:  "
        + " | ".join(f"L{k}={mh_eval['looped_by_lap'][str(k)]['accuracy']:.1%}" for k in range(1, 4))
    )
    print(f"  Sample 3-hop latent deltas: {sample_mh_trace.latent_delta_norms}")

    print("\n[Zero-Oracle Confidence Stopwatch RL — Multi-Hop]")
    print(
        f"  Unguarded: gears={mh_unguarded_sw.learned_gears_by_confidence} | "
        f"acc={mh_unguarded_sw.eval_accuracy:.1%} | laps={mh_unguarded_sw.eval_avg_laps}"
    )
    print(
        f"  Guarded:   gears={mh_guarded_sw.learned_gears_by_confidence} | "
        f"acc={mh_guarded_sw.eval_accuracy:.1%} | laps={mh_guarded_sw.eval_avg_laps}"
    )

    print(
        f"\n[RAG Rescue] without_RAG={rag_rescue['without_rag_accuracy']:.1%} -> "
        f"with_RAG={rag_rescue['with_rag_accuracy']:.1%}"
    )
    print("\n[Natural-Language Demos]")
    for d in nl_demos:
        print(f"  \"{d['prompt']}\" -> {d['answer_text']}")

    print("\n[Schedulers (120 jobs, SLO=6 ticks)]")
    for m in [*sched_results, sched_capped]:
        tag = " (cap=2)" if m is sched_capped else ""
        print(
            f"  {(m.strategy + tag):36s} | avg={m.avg_latency_ticks:4.2f} | p95={m.p95_latency_ticks:4.1f} | "
            f"slo_miss={m.slo_violations:2d} | waste={m.wasted_lap_slots:3d} | cost={m.compute_cost_units:5.1f}"
        )

    print("\n[Autotuners]")
    print(
        f"  Multi-hop layout: {layout_tune.initial_layout} ({layout_tune.initial_comm_cost}) -> "
        f"{layout_tune.best_layout} ({layout_tune.best_comm_cost}, kept={layout_tune.kept_new_layout})"
    )
    print(
        f"  Scheduler thresholds: {sched_tune.default_params} ({sched_tune.default_cost}) -> "
        f"{sched_tune.best_params} ({sched_tune.best_cost}, kept={sched_tune.kept_new_params})"
    )
    print(f"\nSaved checkpoint to {CHECKPOINT_PATH} and metrics to {out_path}")


if __name__ == "__main__":
    main()
