#!/usr/bin/env python3
"""Run Village AI v2 end-to-end benchmarks or answer a custom prompt with --ask."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from village_ai.memory import build_default_cave_wall
from village_ai.model import VillageLoopedMoE, build_dataset
from village_ai.pipeline import VillagePipeline, evaluate_rag_rescue
from village_ai.scheduler import build_mixed_workload, compare_schedulers
from village_ai.tuner import (
    autotune_layout,
    autotune_scheduler_thresholds,
    compare_stopwatches,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Village AI v2 benchmark and interactive runner")
    parser.add_argument("--ask", type=str, default=None, help="Run a custom natural-language prompt")
    args = parser.parse_args()

    t0 = time.perf_counter()
    train_data, test_data = build_dataset(samples_per_archetype=16, noise_std=0.11, seed=7)
    noisy_train, noisy_eval = build_dataset(samples_per_archetype=40, noise_std=0.30, seed=99)

    # 1. Main v2 model: Zero-oracle Looped MoE (weight-tied, per-loop routers, campfire, self-halting)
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

    wall = build_default_cave_wall()
    pipeline = VillagePipeline(looped, wall)

    if args.ask:
        ans = pipeline.ask(args.ask, use_rag=True)
        print(f"Prompt:    {ans.prompt}")
        print(f"Answer:    {ans.answer_text}")
        print(f"Cave Wall: {ans.cave_wall_hit} (score={ans.rag_score})")
        print(f"Laps used: {ans.trace.laps_used} | lap1_conf={ans.trace.lap1_confidence:.3f}")
        for i, rt in enumerate(ans.trace.lap_routes):
            print(f"  Lap {i + 1}: {rt} | campfire_norm={ans.trace.lap_campfire_norm[i]} | halt={ans.trace.lap_halt_probs[i]}")
        if ans.checklist:
            print(f"Checklist: {ans.checklist.summary}")
            print(f"Picked:    {ans.checklist.picked}")
        return

    # 2. Honest baselines & ablations (same data, same seed, same epochs)
    lazy_boss = VillageLoopedMoE(
        d_model=10,
        per_loop_router=False,
        tie_weights=True,
        use_campfire=True,
        diversity_weight=0.0,
        load_balance_weight=0.0,
        seed=42,
    )
    lazy_boss.fit(train_data, epochs=28, batch_size=16, lr=0.032, seed=123)

    no_campfire = VillageLoopedMoE(
        d_model=10,
        per_loop_router=True,
        tie_weights=True,
        use_campfire=False,
        diversity_weight=0.25,
        load_balance_weight=0.08,
        seed=42,
    )
    no_campfire.fit(train_data, epochs=28, batch_size=16, lr=0.032, seed=123)

    # Parameter-matched 1-pass baseline (same single block, NO looping!)
    dense_param_matched = VillageLoopedMoE(
        d_model=10,
        max_loops=1,
        per_loop_router=True,
        tie_weights=True,
        use_campfire=True,
        diversity_weight=0.0,
        load_balance_weight=0.08,
        seed=42,
    )
    dense_param_matched.fit(train_data, epochs=28, batch_size=16, lr=0.032, seed=123)

    # Compute-matched untied stack (4 UNIQUE parameter blocks = ~4x stored weights!)
    untied_compute_matched = VillageLoopedMoE(
        d_model=10,
        max_loops=4,
        per_loop_router=True,
        tie_weights=False,
        use_campfire=True,
        diversity_weight=0.25,
        load_balance_weight=0.08,
        seed=42,
    )
    untied_compute_matched.fit(train_data, epochs=28, batch_size=16, lr=0.032, seed=123)

    # Evaluations on clean AND noisy stress test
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

    # 3. Unified Natural-Language Pipeline demos + Cave Wall RAG Rescue ablation
    nl_prompts = [
        "ant",
        "why does a penguin swim like a fish",
        "heavy semi-aquatic animal that walks on land and swims in rivers",
        "find 1 red Afghan apple out of 10",
        "find 2 red Kashmiri apples out of 10000",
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
                "lap_routes": ans.trace.lap_routes,
                "lap_campfire_norm": ans.trace.lap_campfire_norm,
                "lap_halt_probs": ans.trace.lap_halt_probs,
                "switched": ans.trace.switched_expert_between_laps,
                "checklist_summary": ans.checklist.summary if ans.checklist else None,
                "checklist_picked": ans.checklist.picked if ans.checklist else None,
            }
        )

    rag_rescue = evaluate_rag_rescue(pipeline)

    # 4. 4-Way Easy/Hard Lane Scheduler benchmark (with SLO violations)
    workload = build_mixed_workload(seed=99, n_jobs=120, rush_hour=True)
    sched_results = compare_schedulers(workload, slo_ticks=6)

    # 5. Zero-Oracle Confidence-Based Stopwatch RL Bandit
    unguarded_sw, guarded_sw = compare_stopwatches(looped, noisy_train, noisy_eval)

    # 6. Autotuners: Hut Layout + Scheduler Thresholds
    layout_tune = autotune_layout(looped, noisy_eval)
    sched_tune = autotune_scheduler_thresholds(workload, slo_ticks=6)

    elapsed_s = round(time.perf_counter() - t0, 2)

    results = {
        "version": "v2-zero-oracle",
        "runtime_seconds": elapsed_s,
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
        "nl_demos": nl_demos,
        "rag_rescue": rag_rescue,
        "schedulers": [asdict(m) for m in sched_results],
        "stopwatch": {
            "unguarded": asdict(unguarded_sw),
            "guarded": asdict(guarded_sw),
        },
        "layout_autotuner": asdict(layout_tune),
        "scheduler_autotuner": asdict(sched_tune),
    }

    out_dir = Path(__file__).resolve().parent / "results"
    os.makedirs(out_dir, exist_ok=True)
    out_path = out_dir / "last_run.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"=== VILLAGE AI v2 ZERO-ORACLE RUN ({elapsed_s}s) ===")
    print(f"\n[Model Comparisons on Noisy Stress Test (std=0.30, n={len(noisy_eval)})]")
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
            f"T3={ev['by_tier']['3']['accuracy']:.1%} | laps={ev['avg_laps']:.2f} | "
            f"switch={ev['cross_hut_switch_rate']:.1%}"
        )
    print(f"  Looped MoE Hut Share: {comparisons['looped_moe_fixed_4']['hut_share']}")
    print(
        "  Noisy lap curve (overall / T3): "
        + " | ".join(
            f"L{k}:{lap_curve[str(k)]['accuracy']:.1%}/{lap_curve[str(k)]['by_tier']['3']['accuracy']:.1%}"
            for k in range(1, 5)
        )
    )

    print(
        f"\n[RAG Rescue Ablation ({rag_rescue['probe_count']} vague entity-hidden prompts)] "
        f"without_RAG={rag_rescue['without_rag_accuracy']:.1%} -> "
        f"with_RAG={rag_rescue['with_rag_accuracy']:.1%}"
    )

    print("\n[Natural-Language End-to-End Demos]")
    for d in nl_demos:
        print(f"  \"{d['prompt']}\" -> {d['answer_text']} (laps={d['laps_used']}, lap1_conf={d['lap1_confidence']:.2f})")

    print("\n[4-Way Easy/Hard Lane Scheduler (120 jobs, SLO=6 ticks)]")
    for m in sched_results:
        print(
            f"  {m.strategy:28s} | ticks={m.total_ticks:2d} | avg={m.avg_latency_ticks:4.2f} | "
            f"p95={m.p95_latency_ticks:4.1f} | slo_miss={m.slo_violations:2d} | "
            f"waste={m.wasted_lap_slots:3d} | cost={m.compute_cost_units:5.1f} | scale={m.autoscale_events}"
        )

    print("\n[Zero-Oracle Confidence Stopwatch RL]")
    print(
        f"  Unguarded: gears={unguarded_sw.learned_gears_by_confidence} | "
        f"acc={unguarded_sw.eval_accuracy:.1%} | T3={unguarded_sw.eval_tier_accuracy['3']:.1%} | "
        f"laps={unguarded_sw.eval_avg_laps}"
    )
    print(
        f"  Guarded:   gears={guarded_sw.learned_gears_by_confidence} | "
        f"acc={guarded_sw.eval_accuracy:.1%} | T3={guarded_sw.eval_tier_accuracy['3']:.1%} | "
        f"laps={guarded_sw.eval_avg_laps}"
    )

    print("\n[Autotuners]")
    print(
        f"  Layout: {layout_tune.initial_layout} ({layout_tune.initial_comm_cost}) -> "
        f"{layout_tune.best_layout} ({layout_tune.best_comm_cost}, kept={layout_tune.kept_new_layout})"
    )
    print(
        f"  Scheduler thresholds: {sched_tune.default_params} (score={sched_tune.default_score}, p95={sched_tune.default_p95}) -> "
        f"{sched_tune.best_params} (score={sched_tune.best_score}, p95={sched_tune.best_p95}, kept={sched_tune.kept_new_params})"
    )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
