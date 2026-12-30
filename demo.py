#!/usr/bin/env python3
"""Run Village AI v4 benchmarks, save reusable checkpoints, or run instant CLI queries."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from village_ai.memory import build_default_cave_wall
from village_ai.model import TRAIT_NAMES, VillageLoopedMoE, build_dataset
from village_ai.multihop import MULTIHOP_DIM_IN, build_multihop_dataset
from village_ai.pipeline import VillagePipeline, encode_prompt_traits, evaluate_rag_rescue
from village_ai.pointer import LoopedPointerNet, build_sink_graph_dataset
from village_ai.scheduler import (
    build_mixed_workload,
    compare_schedulers,
    evaluate_schedulers_multiseed,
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
POINTER_CKPT_PATH = RESULTS_DIR / "pointer_model.json"


def _load_or_train_village(
    force_train: bool = False,
) -> tuple[VillageLoopedMoE, list[float], list, list, list, list]:
    train_data, test_data = build_dataset(samples_per_archetype=16, noise_std=0.11, seed=7)
    noisy_train, noisy_eval = build_dataset(samples_per_archetype=40, noise_std=0.30, seed=99)
    if not force_train and CHECKPOINT_PATH.exists():
        return VillageLoopedMoE.load_json(str(CHECKPOINT_PATH)), [], train_data, test_data, noisy_train, noisy_eval

    looped = VillageLoopedMoE(
        d_model=10,
        per_loop_router=True,
        tie_weights=True,
        use_campfire=True,
        use_rmsnorm=False,
        diversity_weight=0.25,
        load_balance_weight=0.08,
        seed=42,
    )
    loss_hist = looped.fit(train_data, epochs=28, batch_size=16, lr=0.032, seed=123)
    looped.save_json(str(CHECKPOINT_PATH))
    return looped, loss_hist, train_data, test_data, noisy_train, noisy_eval


def _load_or_train_pointer(
    force_train: bool = False,
) -> tuple[LoopedPointerNet, list[float], list, list, list]:
    tr, te, ood = build_sink_graph_dataset(
        n_nodes=6, n_sinks=2, n_train=220, n_test=120, n_ood_depth4=40, seed=123
    )
    if not force_train and POINTER_CKPT_PATH.exists():
        return LoopedPointerNet.load_json(str(POINTER_CKPT_PATH)), [], tr, te, ood

    p_loop = LoopedPointerNet(
        n_nodes=6,
        d_model=8,
        max_loops=3,
        tie_weights=True,
        aux_ce_weight=0.0,
        halt_weight=0.35,
        seed=42,
    )
    loss_hist = p_loop.fit(tr, epochs=35, batch_size=22, lr=0.03, seed=7)
    p_loop.save_json(str(POINTER_CKPT_PATH))
    return p_loop, loss_hist, tr, te, ood


def _print_pointer_trace(model: LoopedPointerNet, sample) -> None:
    tr = model.infer(sample.x, query_name=sample.name, true_label=sample.label, forced_loops=sample.tier)
    print(f"Query:   {sample.name} (true sink=node_{sample.label}, depth={sample.tier})")
    print(f"Graph:   {dict(enumerate(sample.graph))}")
    print(f"Pred:    {tr.predicted_class} (correct={tr.correct}, conf={tr.confidence:.1%})")
    for i, (peak, delta, hp) in enumerate(zip(tr.lap_routes, tr.latent_delta_norms, tr.lap_halt_probs)):
        print(f"  Lap {i + 1}: attn_peak={peak[0]} | latent_delta={delta} | halt={hp}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Village AI v4 benchmark and fast interactive CLI")
    parser.add_argument("--ask", type=str, default=None, help="Run a custom natural-language prompt")
    parser.add_argument("--trace-pointer", action="store_true", help="Inspect a saved LoopedPointerNet trace")
    parser.add_argument("--retrain", action="store_true", help="Force retraining instead of loading checkpoint")
    args = parser.parse_args()

    t0 = time.perf_counter()
    wall = build_default_cave_wall()

    if args.trace_pointer:
        p_loop, _, _, te, ood = _load_or_train_pointer(force_train=args.retrain)
        sample_3 = next(q for q in te if q.tier == 3)
        sample_4 = ood[0]
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        print(f"=== LoopedPointerNet Trace ({elapsed_ms} ms) ===")
        _print_pointer_trace(p_loop, sample_3)
        print()
        _print_pointer_trace(p_loop, sample_4)
        return

    if args.ask:
        looped, _, _, _, _, _ = _load_or_train_village(force_train=args.retrain)
        pipeline = VillagePipeline(looped, wall)
        ans = pipeline.ask(args.ask, use_rag=True)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        raw_hits = {n: v for n, v in zip(TRAIT_NAMES, encode_prompt_traits(args.ask)) if v > 0}
        print(f"Prompt:    {ans.prompt} ({elapsed_ms} ms)")
        print(f"Answer:    {ans.answer_text}")
        print(f"Raw cues:  {raw_hits}")
        print(f"Cave Wall: {ans.cave_wall_hit} (bm25={ans.rag_score})")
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

    # Full v4 benchmark run (retrains cleanly and refreshes both checkpoints)
    looped, loss_hist, train_data, test_data, noisy_train, noisy_eval = _load_or_train_village(force_train=True)
    pipeline = VillagePipeline(looped, wall)

    # 1. Creature trait ablations (same data, seed, epochs — honest v3 vs v4 RMSNorm/batch-balance comparison)
    looped_v4_norm = VillageLoopedMoE(
        d_model=10, per_loop_router=True, tie_weights=True, use_campfire=True, use_rmsnorm=True,
        diversity_weight=0.25, load_balance_weight=0.08, seed=42,
    )
    looped_v4_norm.fit(
        train_data, epochs=28, batch_size=16, lr=0.032, weight_decay=0.002,
        cosine_lr=True, batch_balance=True, seed=123,
    )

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
        "looped_moe_rmsnorm_batch_bal": looped_v4_norm.evaluate(noisy_eval, forced_loops=4),
        "looped_moe_clean_adaptive": looped.evaluate(test_data, halt_threshold=0.65),
        "lazy_boss_fixed_4": lazy_boss.evaluate(noisy_eval, forced_loops=4),
        "no_campfire_fixed_4": no_campfire.evaluate(noisy_eval, forced_loops=4),
        "dense_1pass_param_matched": dense_param_matched.evaluate(noisy_eval, forced_loops=1),
        "untied_4block_compute_matched": untied_compute_matched.evaluate(noisy_eval, forced_loops=4),
    }
    lap_curve = {str(k): looped.evaluate(noisy_eval, forced_loops=k) for k in range(1, 5)}

    # 2. NEW v4 Headline Benchmark: Sink-Finding with LoopedPointerNet (NO hop count `k` given!)
    ptr_looped, ptr_loss, ptr_tr, ptr_te, ptr_ood = _load_or_train_pointer(force_train=True)

    ptr_dense = LoopedPointerNet(
        n_nodes=6, d_model=8, max_loops=1, tie_weights=True, aux_ce_weight=0.0, halt_weight=0.35, seed=42
    )
    ptr_dense_loss = ptr_dense.fit(ptr_tr, epochs=35, batch_size=22, lr=0.03, seed=7)

    ptr_untied = LoopedPointerNet(
        n_nodes=6, d_model=8, max_loops=3, tie_weights=False, aux_ce_weight=0.0, halt_weight=0.35, seed=42
    )
    ptr_untied_loss = ptr_untied.fit(ptr_tr, epochs=35, batch_size=22, lr=0.03, seed=7)

    ptr_unguarded_sw, ptr_guarded_sw = compare_stopwatches(ptr_looped, ptr_tr, ptr_te)

    sample_d3 = next(q for q in ptr_te if q.tier == 3)
    sample_d4 = ptr_ood[0]
    sample_d3_trace = ptr_looped.infer(sample_d3.x, query_name=sample_d3.name, true_label=sample_d3.label, forced_loops=3)
    sample_d4_trace = ptr_looped.infer(sample_d4.x, query_name=sample_d4.name, true_label=sample_d4.label, forced_loops=4)

    pointer_eval = {
        "n_nodes": 6,
        "n_sinks": 2,
        "train_count": len(ptr_tr),
        "test_count": len(ptr_te),
        "ood_depth4_count": len(ptr_ood),
        "checkpoint_path": str(POINTER_CKPT_PATH),
        "dense_1pass": {
            **ptr_dense.evaluate(ptr_te, forced_loops=1),
            "ood_depth4_accuracy": ptr_dense.evaluate(ptr_ood, forced_loops=1)["accuracy"],
            "loss_end": round(ptr_dense_loss[-1], 4),
        },
        "untied_3block": {
            **ptr_untied.evaluate(ptr_te, forced_loops=3),
            "ood_depth4_accuracy": ptr_untied.evaluate(ptr_ood, forced_loops=3)["accuracy"],
            "loss_end": round(ptr_untied_loss[-1], 4),
        },
        "looped_1block": {
            **ptr_looped.evaluate(ptr_te, forced_loops=3),
            "ood_depth4_accuracy": ptr_looped.evaluate(ptr_ood, forced_loops=4)["accuracy"],
            "loss_end": round(ptr_loss[-1], 4),
        },
        "looped_by_lap": {str(k): ptr_looped.evaluate(ptr_te, forced_loops=k) for k in range(1, 4)},
        "looped_adaptive": {
            "t_0.65": ptr_looped.evaluate(ptr_te, halt_threshold=0.65),
            "t_0.85": ptr_looped.evaluate(ptr_te, halt_threshold=0.85),
        },
        "stopwatch": {
            "unguarded": asdict(ptr_unguarded_sw),
            "guarded": asdict(ptr_guarded_sw),
        },
        "sample_depth3_trace": asdict(sample_d3_trace),
        "sample_ood_depth4_trace": asdict(sample_d4_trace),
    }

    # 3. Reference v3 MLP Pointer-Chasing baseline (kept for honest MLP vs Attention comparison)
    mh_train, mh_test = build_multihop_dataset(
        n_train_graphs=85, n_test_graphs=25, hops_choices=(1, 2, 3), seed=2026
    )
    mh_looped = VillageLoopedMoE(
        d_in=MULTIHOP_DIM_IN, d_model=12, n_experts=4, n_classes=4, max_loops=3,
        tie_weights=True, diversity_weight=0.15, load_balance_weight=0.06, seed=42,
    )
    mh_looped_loss = mh_looped.fit(mh_train, epochs=24, batch_size=24, lr=0.028, seed=7)
    mlp_multihop = {
        "train_count": len(mh_train),
        "test_count": len(mh_test),
        "looped_3lap": {
            **mh_looped.evaluate(mh_test, forced_loops=3),
            "loss_end": round(mh_looped_loss[-1], 4),
        },
    }

    # 4. BM25 Cave Wall RAG + Word-Boundary / Range Checklist NL demos
    nl_prompts = [
        "ant",
        "why does a pengun swim like a fish",
        "venus flytrap",
        "heavy semi-aquatic animal that walks on land and swims in rivers",
        "find 1 red Afghan apple out of 10",
        "show all green Afghan apples out of 10",
        "find 2 red Kashmiri apples over 180g out of 10000",
        "find 2 red Kashmiri apples between 165g and 195g out of 10000",
    ]
    nl_demos = []
    for p in nl_prompts:
        ans = pipeline.ask(p, use_rag=True)
        raw_hits = {n: v for n, v in zip(TRAIT_NAMES, encode_prompt_traits(p)) if v > 0}
        nl_demos.append(
            {
                "prompt": ans.prompt,
                "answer_text": ans.answer_text,
                "raw_trait_cues": raw_hits,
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

    # 5. Schedulers: single-seed + rush-hour lap cap + 5-seed robustness + held-out autotuner
    workload = build_mixed_workload(seed=99, n_jobs=120, rush_hour=True)
    holdout_workloads = [build_mixed_workload(seed=s, n_jobs=120, rush_hour=True) for s in (11, 29, 42, 73)]
    sched_results = compare_schedulers(workload, slo_ticks=6)
    sched_capped = run_pressure_autoscaling(workload, rush_hour_lap_cap=2, slo_ticks=6)
    sched_multiseed = evaluate_schedulers_multiseed(seeds=(11, 29, 42, 73, 99), n_jobs=120, slo_ticks=6)

    unguarded_sw, guarded_sw = compare_stopwatches(looped, noisy_train, noisy_eval)
    layout_tune = autotune_layout(mh_looped, mh_test)
    sched_tune = autotune_scheduler_thresholds(workload, slo_ticks=6, holdout_workloads=holdout_workloads)

    elapsed_s = round(time.perf_counter() - t0, 2)

    results = {
        "version": "v4-pointer-attention-bm25",
        "runtime_seconds": elapsed_s,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "pointer_checkpoint_path": str(POINTER_CKPT_PATH),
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
        "pointer_sink": pointer_eval,
        "mlp_multihop_baseline": mlp_multihop,
        "nl_demos": nl_demos,
        "rag_rescue": rag_rescue,
        "schedulers": [asdict(m) for m in sched_results],
        "scheduler_rush_hour_capped": asdict(sched_capped),
        "scheduler_multiseed": sched_multiseed,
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

    print(f"=== VILLAGE AI v4 RUN ({elapsed_s}s) ===")
    print(f"\n[Creature Traits — Noisy Stress Test (std=0.30, n={len(noisy_eval)})]")
    for key in [
        "dense_1pass_param_matched",
        "looped_moe_adaptive",
        "looped_moe_fixed_4",
        "looped_moe_rmsnorm_batch_bal",
        "lazy_boss_fixed_4",
        "no_campfire_fixed_4",
        "untied_4block_compute_matched",
    ]:
        ev = comparisons[key]
        print(
            f"  {key:30s} | params={ev['params']:4d} | acc={ev['accuracy']:.1%} | "
            f"T3={ev['by_tier']['3']['accuracy']:.1%} | huts={list(ev['hut_share'].values())}"
        )

    print(f"\n[NEW: Sink-Finding LoopedPointerNet — Unseen Graphs, NO hop oracle (n={len(ptr_te)}, OOD d4={len(ptr_ood)})]")
    for key in ["dense_1pass", "untied_3block", "looped_1block"]:
        ev = pointer_eval[key]
        tiers = " | ".join(f"d{k}={v['accuracy']:.1%}" for k, v in ev["by_tier"].items())
        print(
            f"  {key:15s} | params={ev['params']:4d} | acc={ev['accuracy']:.1%} | {tiers} | "
            f"OOD_d4={ev['ood_depth4_accuracy']:.1%}"
        )
    print(
        "  Looped by lap:  "
        + " | ".join(f"L{k}={pointer_eval['looped_by_lap'][str(k)]['accuracy']:.1%}" for k in range(1, 4))
    )
    print(
        f"  MLP v3 baseline (4-node k-hop): {mlp_multihop['looped_3lap']['accuracy']:.1%} "
        f"(params={mlp_multihop['looped_3lap']['params']})"
    )

    print("\n[Zero-Oracle Confidence Stopwatch RL — LoopedPointerNet]")
    print(
        f"  Unguarded: gears={ptr_unguarded_sw.learned_gears_by_confidence} | "
        f"acc={ptr_unguarded_sw.eval_accuracy:.1%} | laps={ptr_unguarded_sw.eval_avg_laps}"
    )
    print(
        f"  Guarded:   gears={ptr_guarded_sw.learned_gears_by_confidence} | "
        f"acc={ptr_guarded_sw.eval_accuracy:.1%} | laps={ptr_guarded_sw.eval_avg_laps}"
    )

    print(
        f"\n[BM25 RAG Rescue] without_RAG={rag_rescue['without_rag_accuracy']:.1%} -> "
        f"with_RAG={rag_rescue['with_rag_accuracy']:.1%}"
    )
    print("\n[Natural-Language Demos (word-boundary + BM25 typo fallback + range filters)]")
    for d in nl_demos:
        print(f"  \"{d['prompt']}\" -> {d['answer_text']} | cues={list(d['raw_trait_cues'].keys())}")

    print("\n[Schedulers (seed=99, 120 jobs, SLO=6 ticks)]")
    for m in [*sched_results, sched_capped]:
        tag = " (cap=2)" if m is sched_capped else ""
        print(
            f"  {(m.strategy + tag):36s} | avg={m.avg_latency_ticks:4.2f} | p95={m.p95_latency_ticks:4.1f} | "
            f"slo={m.slo_violations:2d} | steals={m.tail_steals:2d} | cost={m.compute_cost_units:5.1f}"
        )

    print("\n[5-Seed Scheduler Average (seeds=11,29,42,73,99)]")
    for row in sched_multiseed:
        print(
            f"  {str(row['strategy']):28s} | avg={row['avg_latency_ticks']:4.2f} | p95={row['avg_p95_ticks']:3.1f} | "
            f"slo={row['avg_slo_violations']:4.1f} (max {row['max_slo_violations']:2d}) | "
            f"steals={row['avg_tail_steals']:4.1f} | cost={row['avg_cost']:5.1f}"
        )

    print("\n[Autotuners (canonical defaults + held-out validation)]")
    print(
        f"  Layout: {layout_tune.initial_layout} ({layout_tune.initial_comm_cost}) -> "
        f"{layout_tune.best_layout} ({layout_tune.best_comm_cost}, kept={layout_tune.kept_new_layout})"
    )
    print(
        f"  Scheduler: {sched_tune.default_params} (train={sched_tune.default_score}, holdout={sched_tune.held_out_default_score}) -> "
        f"{sched_tune.best_params} (train={sched_tune.best_score}, holdout={sched_tune.held_out_best_score}, kept={sched_tune.kept_new_params})"
    )
    print(f"\nSaved checkpoints ({CHECKPOINT_PATH}, {POINTER_CKPT_PATH}) and metrics to {out_path}")


if __name__ == "__main__":
    main()
