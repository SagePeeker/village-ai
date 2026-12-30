"""Unit and numerical gradient-check tests for Village AI v4."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from village_ai.checklist import run_checklist
from village_ai.memory import build_default_cave_wall, generate_apple_inventory
from village_ai.model import TRAIT_NAMES, VillageLoopedMoE, archetype_vector, build_dataset
from village_ai.multihop import MULTIHOP_DIM_IN, build_multihop_dataset, encode_pointer_query, follow_hops
from village_ai.pipeline import VillagePipeline, encode_prompt_traits, evaluate_rag_rescue, parse_apple_filters
from village_ai.pointer import LoopedPointerNet, build_sink_graph_dataset
from village_ai.scheduler import (
    DEFAULT_HARD_QUEUE_THRESHOLD,
    DEFAULT_SCALE_DOWN_COOLDOWN,
    DEFAULT_WAIT_PRESSURE_TICKS,
    build_mixed_workload,
    evaluate_schedulers_multiseed,
    run_continuous_active_packing,
    run_naive_fixed_batching,
    run_pressure_autoscaling,
    run_tiered_autoscaling,
)
from village_ai.tuner import (
    autotune_layout,
    autotune_scheduler_thresholds,
    compare_stopwatches,
)


class TestVillageAIV4(unittest.TestCase):
    def test_moe_analytical_gradients_including_rmsnorm(self) -> None:
        configs = [
            (True, True, False),
            (False, True, False),
            (True, False, False),
            (True, True, True),
        ]
        for tie_weights, use_campfire, use_rmsnorm in configs:
            model = VillageLoopedMoE(
                d_model=6,
                max_loops=3,
                per_loop_router=True,
                tie_weights=tie_weights,
                use_campfire=use_campfire,
                use_rmsnorm=use_rmsnorm,
                diversity_weight=0.25,
                load_balance_weight=0.08,
                router_temp=0.85,
                seed=9,
            )
            ex = archetype_vector("penguin")
            _, grads, _ = model.loss_and_grads(ex)

            eps = 1e-5
            checks = [
                ("W_pre", 0, 1),
                ("W_e0_b0", 2, 1),
                ("W_g1_b0", 1, 3),
                ("W_r0", 1, 2),
                ("W_r1", 2, 0),
                ("W_halt", 0, 2),
                ("W_coda", 4, 1),
            ]
            if use_campfire:
                checks.extend([("W_sh_b0", 1, 2), ("W_sh_g_b0", 0, 0)])
            if not tie_weights:
                checks.extend([("W_e0_b1", 0, 2), ("W_e2_b2", 1, 1)])

            for key, r, c in checks:
                orig = model.params[key][r][c]
                model.params[key][r][c] = orig + eps
                l_plus, _, _ = model.loss_and_grads(ex)
                model.params[key][r][c] = orig - eps
                l_minus, _, _ = model.loss_and_grads(ex)
                model.params[key][r][c] = orig
                num_g = (l_plus - l_minus) / (2.0 * eps)
                self.assertAlmostEqual(
                    grads[key][r][c],
                    num_g,
                    places=4,
                    msg=f"Mismatch (tie={tie_weights}, fire={use_campfire}, norm={use_rmsnorm}) on {key}[{r}][{c}]",
                )

            if use_rmsnorm:
                orig = model.params["g_norm_b0"][2]
                model.params["g_norm_b0"][2] = orig + eps
                l_plus, _, _ = model.loss_and_grads(ex)
                model.params["g_norm_b0"][2] = orig - eps
                l_minus, _, _ = model.loss_and_grads(ex)
                model.params["g_norm_b0"][2] = orig
                self.assertAlmostEqual(grads["g_norm_b0"][2], (l_plus - l_minus) / (2.0 * eps), places=4)

    def test_pointer_net_gradients_and_disjoint_sink_ood(self) -> None:
        tr, te, ood = build_sink_graph_dataset(n_nodes=6, n_sinks=2, n_train=80, n_test=40, n_ood_depth4=20, seed=7)
        tr_g = {q.graph for q in tr}
        te_g = {q.graph for q in te}
        ood_g = {q.graph for q in ood}
        self.assertTrue(tr_g.isdisjoint(te_g))
        self.assertTrue(tr_g.isdisjoint(ood_g))
        self.assertTrue(te_g.isdisjoint(ood_g))

        for tie in (True, False):
            net = LoopedPointerNet(
                n_nodes=6, d_model=6, max_loops=3, tie_weights=tie, aux_ce_weight=0.2, halt_weight=0.35, seed=9
            )
            q = te[0]
            _, grads = net.loss_and_grads(q.start, q.graph, q.label, loops=3)
            eps = 1e-5
            checks = [
                ("E", q.start, 1),
                ("W_q_b0", 1, 2),
                ("W_k_b0", 2, 0),
                ("W_v_b0", 0, 3),
                ("W_o_b0", 1, 1),
                ("W_g_b0", 0, 0),
                ("W_halt", 0, 2),
                ("W_coda", q.label, 1),
            ]
            if not tie:
                checks.extend([("W_q_b1", 0, 1), ("W_v_b2", 2, 2)])
            for key, r, c in checks:
                orig = net.params[key][r][c]
                net.params[key][r][c] = orig + eps
                lp, _ = net.loss_and_grads(q.start, q.graph, q.label, loops=3)
                net.params[key][r][c] = orig - eps
                lm, _ = net.loss_and_grads(q.start, q.graph, q.label, loops=3)
                net.params[key][r][c] = orig
                self.assertAlmostEqual(
                    grads[key][r][c], (lp - lm) / (2.0 * eps), places=4, msg=f"tie={tie} {key}[{r}][{c}]"
                )
            orig = net.params["g_norm_b0"][1]
            net.params["g_norm_b0"][1] = orig + eps
            lp, _ = net.loss_and_grads(q.start, q.graph, q.label, loops=3)
            net.params["g_norm_b0"][1] = orig - eps
            lm, _ = net.loss_and_grads(q.start, q.graph, q.label, loops=3)
            net.params["g_norm_b0"][1] = orig
            self.assertAlmostEqual(grads["g_norm_b0"][1], (lp - lm) / (2.0 * eps), places=4)

    def test_checkpoints_roundtrip_and_v3_compat(self) -> None:
        model = VillageLoopedMoE(d_model=8, max_loops=3, use_rmsnorm=True, seed=5)
        ex = archetype_vector("penguin")
        tr1 = model.infer(ex.x, forced_loops=3)
        self.assertEqual(len(tr1.latent_delta_norms), 3)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "m.json"
            model.save_json(str(ckpt))
            loaded = VillageLoopedMoE.load_json(str(ckpt))
            tr2 = loaded.infer(ex.x, forced_loops=3)
            self.assertEqual(tr1.predicted_label, tr2.predicted_label)
            self.assertEqual(tr1.confidence, tr2.confidence)

            # Verify legacy v3 schema (no use_rmsnorm key, no schema_version) loads cleanly
            legacy = VillageLoopedMoE(d_model=6, max_loops=2, use_rmsnorm=False, seed=3)
            legacy_ckpt = Path(tmp) / "v3.json"
            legacy.save_json(str(legacy_ckpt))
            raw = json.loads(legacy_ckpt.read_text(encoding="utf-8"))
            raw.pop("schema_version", None)
            raw["config"].pop("use_rmsnorm", None)
            legacy_ckpt.write_text(json.dumps(raw), encoding="utf-8")
            self.assertEqual(
                VillageLoopedMoE.load_json(str(legacy_ckpt)).infer(ex.x, forced_loops=2).predicted_label,
                legacy.infer(ex.x, forced_loops=2).predicted_label,
            )

            # LoopedPointerNet checkpoint roundtrip
            ptr = LoopedPointerNet(n_nodes=6, d_model=6, max_loops=3, seed=11)
            _, te, _ = build_sink_graph_dataset(n_nodes=6, n_train=20, n_test=10, n_ood_depth4=5, seed=2)
            pt1 = ptr.infer(te[0].x, forced_loops=3)
            ptr_path = Path(tmp) / "ptr.json"
            ptr.save_json(str(ptr_path))
            pt2 = LoopedPointerNet.load_json(str(ptr_path)).infer(te[0].x, forced_loops=3)
            self.assertEqual(pt1.predicted_label, pt2.predicted_label)
            self.assertEqual(pt1.confidence, pt2.confidence)

    def test_pointer_looped_improves_with_depth(self) -> None:
        tr, te, _ = build_sink_graph_dataset(n_nodes=6, n_sinks=2, n_train=200, n_test=60, n_ood_depth4=10, seed=123)
        net = LoopedPointerNet(n_nodes=6, d_model=8, max_loops=3, tie_weights=True, seed=42)
        net.fit(tr, epochs=32, batch_size=22, lr=0.03, seed=7)
        acc1 = net.evaluate(te, forced_loops=1)["accuracy"]
        acc3 = net.evaluate(te, forced_loops=3)["accuracy"]
        self.assertGreater(acc3, acc1)
        self.assertGreaterEqual(acc3, 0.85)

    def test_multihop_dataset_disjoint_and_param_counts(self) -> None:
        g = (1, 2, 3, 0)
        self.assertEqual(follow_hops(0, g, 1), 1)
        self.assertEqual(follow_hops(0, g, 3), 3)
        self.assertEqual(len(encode_pointer_query(0, g, 2)), MULTIHOP_DIM_IN)
        tr, te = build_multihop_dataset(n_train_graphs=40, n_test_graphs=15, hops_choices=(1, 2, 3), seed=3)
        self.assertTrue(
            {ex.name.split("_g", 1)[1] for ex in tr}.isdisjoint({ex.name.split("_g", 1)[1] for ex in te})
        )
        self.assertGreater(
            VillageLoopedMoE(d_model=10, max_loops=4, tie_weights=False, seed=1).param_count(),
            VillageLoopedMoE(d_model=10, max_loops=4, tie_weights=True, seed=1).param_count() * 2,
        )

    def test_bm25_memory_upsert_and_typo_fallback(self) -> None:
        wall = build_default_cave_wall()
        hits = wall.search("why does a pengun swim", top_k=1, collection="facts")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][1].record_id, "fact_penguin")

        # Upsert replaces without duplicating
        before = len(wall.get_collection("facts"))
        wall.add("fact_ant", "facts", "ant tiny strong insect colony soil", {"entity": "ant", "archetype": "ant"})
        self.assertEqual(len(wall.get_collection("facts")), before)

    def test_pipeline_word_boundaries_rag_rescue_and_range_checklist(self) -> None:
        # Word-boundary regressions fixed in v4
        cues_find = {n: v for n, v in zip(TRAIT_NAMES, encode_prompt_traits("find 2 red Kashmiri apples over 180g out of 10000"))}
        self.assertEqual(cues_find["fins"], 0.0)
        cues_want = {n: v for n, v in zip(TRAIT_NAMES, encode_prompt_traits("want 1 green apple"))}
        self.assertEqual(cues_want["tiny"], 0.0)
        self.assertEqual(cues_want["runs_on_land"], 0.0)
        cues_trap = {n: v for n, v in zip(TRAIT_NAMES, encode_prompt_traits("venus flytrap"))}
        self.assertEqual(cues_trap["flies"], 0.0)

        filters_between, pick_n, inv_size = parse_apple_filters(
            "find 2 red Kashmiri apples between 165g and 195g out of 10000"
        )
        self.assertEqual(pick_n, 2)
        self.assertEqual(inv_size, 10000)
        self.assertIn(("weight_g>=", 165), filters_between)
        self.assertIn(("weight_g<=", 195), filters_between)

        _, pick_all, _ = parse_apple_filters("show all green Afghan apples out of 10")
        self.assertIsNone(pick_all)

        train_data, _ = build_dataset(samples_per_archetype=12, noise_std=0.09, seed=5)
        model = VillageLoopedMoE(d_model=10, seed=11)
        model.fit(train_data, epochs=24, batch_size=16, lr=0.032, seed=11)
        pipe = VillagePipeline(model, build_default_cave_wall())

        rescue = evaluate_rag_rescue(pipe)
        self.assertGreater(rescue["with_rag_accuracy"], rescue["without_rag_accuracy"])

        ans10 = pipe.ask("show all green Afghan apples out of 10")
        self.assertIsNotNone(ans10.checklist)
        self.assertEqual(ans10.checklist.final_count, 1)  # type: ignore[union-attr]
        self.assertEqual(ans10.checklist.picked[0]["id"], "A04")  # type: ignore[union-attr]

        inv = generate_apple_inventory(500, seed=42)
        res = run_checklist(inv, [("color", "red"), ("weight_g>=", 165), ("weight_g<=", 195)])
        expected = sum(1 for a in inv if a["color"] == "red" and 165 <= a["weight_g"] <= 195)
        self.assertEqual(res.final_count, expected)

    def test_schedulers_multiseed_cooldown_and_heldout_tuner(self) -> None:
        workload = build_mixed_workload(seed=99, n_jobs=120, rush_hour=True)
        holdouts = [build_mixed_workload(seed=s, n_jobs=120, rush_hour=True) for s in (11, 29, 42, 73)]

        naive = run_naive_fixed_batching(workload, slo_ticks=6)
        cont = run_continuous_active_packing(workload, slo_ticks=6)
        tiered = run_tiered_autoscaling(workload, slo_ticks=6)
        pressure = run_pressure_autoscaling(workload, slo_ticks=6)
        cooldown = run_pressure_autoscaling(workload, scale_down_cooldown=2, slo_ticks=6)
        capped = run_pressure_autoscaling(workload, rush_hour_lap_cap=2, slo_ticks=6)

        for m in (naive, cont, tiered, pressure, cooldown, capped):
            self.assertEqual(m.jobs_completed, 120)

        self.assertEqual(pressure.wasted_lap_slots, 0)
        self.assertGreater(pressure.tail_steals, 0)
        self.assertLess(pressure.compute_cost_units, cont.compute_cost_units)
        self.assertLessEqual(capped.compute_cost_units, pressure.compute_cost_units)

        ms = evaluate_schedulers_multiseed(seeds=(11, 29, 42, 73, 99), n_jobs=120, slo_ticks=6)
        pressure_ms = next(r for r in ms if r["strategy"] == "pressure_aware_autoscaling")
        cont_ms = next(r for r in ms if r["strategy"] == "continuous_active_packing")
        self.assertEqual(pressure_ms["max_slo_violations"], 0)
        self.assertLess(pressure_ms["avg_cost"], cont_ms["avg_cost"])

        tune = autotune_scheduler_thresholds(workload, slo_ticks=6, holdout_workloads=holdouts)
        self.assertEqual(tune.default_params["hard_queue_threshold"], DEFAULT_HARD_QUEUE_THRESHOLD)
        self.assertEqual(tune.default_params["wait_pressure_ticks"], DEFAULT_WAIT_PRESSURE_TICKS)
        self.assertEqual(tune.default_params["scale_down_cooldown"], DEFAULT_SCALE_DOWN_COOLDOWN)
        self.assertLessEqual(tune.best_score, tune.default_score)
        self.assertIsNotNone(tune.held_out_default_score)

    def test_zero_oracle_stopwatch_and_layout(self) -> None:
        train_data, _ = build_dataset(samples_per_archetype=12, noise_std=0.09, seed=5)
        noisy_tr, noisy_ev = build_dataset(samples_per_archetype=24, noise_std=0.30, seed=99)
        model = VillageLoopedMoE(d_model=10, seed=11)
        model.fit(train_data, epochs=24, batch_size=16, lr=0.032, seed=11)

        unguarded, guarded = compare_stopwatches(model, noisy_tr, noisy_ev)
        self.assertEqual(unguarded.learned_gears_by_confidence["high"], 1)
        self.assertGreaterEqual(guarded.eval_accuracy, unguarded.eval_accuracy)

        layout = autotune_layout(model, noisy_ev)
        self.assertLessEqual(layout.best_comm_cost, layout.initial_comm_cost)
        self.assertGreaterEqual(layout.saving_pct, 0.0)


if __name__ == "__main__":
    unittest.main()
