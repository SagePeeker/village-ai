"""Unit and gradient-check tests for Village AI v3."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from village_ai.checklist import run_checklist
from village_ai.memory import build_default_cave_wall, generate_apple_inventory
from village_ai.model import VillageLoopedMoE, archetype_vector, build_dataset
from village_ai.multihop import MULTIHOP_DIM_IN, build_multihop_dataset, encode_pointer_query, follow_hops
from village_ai.pipeline import VillagePipeline, evaluate_rag_rescue
from village_ai.scheduler import (
    build_mixed_workload,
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


class TestVillageAIV3(unittest.TestCase):
    def test_analytical_gradients_looped_and_untied(self) -> None:
        for tie_weights, use_campfire in [(True, True), (False, True), (True, False)]:
            model = VillageLoopedMoE(
                d_model=6,
                max_loops=3,
                per_loop_router=True,
                tie_weights=tie_weights,
                use_campfire=use_campfire,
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
                ana_g = grads[key][r][c]
                self.assertAlmostEqual(
                    ana_g,
                    num_g,
                    places=4,
                    msg=f"Mismatch (tie={tie_weights}, fire={use_campfire}) on {key}[{r}][{c}]: ana={ana_g}, num={num_g}",
                )

    def test_checkpoint_roundtrip_and_latent_deltas(self) -> None:
        model = VillageLoopedMoE(d_model=8, max_loops=3, seed=5)
        ex = archetype_vector("penguin")
        tr1 = model.infer(ex.x, forced_loops=3)
        self.assertEqual(len(tr1.latent_delta_norms), 3)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = str(Path(tmp) / "m.json")
            model.save_json(ckpt)
            loaded = VillageLoopedMoE.load_json(ckpt)
            tr2 = loaded.infer(ex.x, forced_loops=3)
            self.assertEqual(tr1.predicted_label, tr2.predicted_label)
            self.assertEqual(tr1.confidence, tr2.confidence)
            self.assertEqual(tr1.latent_delta_norms, tr2.latent_delta_norms)

    def test_multihop_dataset_disjoint_and_exact_labels(self) -> None:
        g = (1, 2, 3, 0)
        self.assertEqual(follow_hops(0, g, 1), 1)
        self.assertEqual(follow_hops(0, g, 3), 3)
        self.assertEqual(len(encode_pointer_query(0, g, 2)), MULTIHOP_DIM_IN)

        tr, te = build_multihop_dataset(n_train_graphs=40, n_test_graphs=15, hops_choices=(1, 2, 3), seed=3)
        tr_graphs = {ex.name.split("_g", 1)[1] for ex in tr}
        te_graphs = {ex.name.split("_g", 1)[1] for ex in te}
        self.assertTrue(tr_graphs.isdisjoint(te_graphs))

    def test_param_counts_looped_vs_untied(self) -> None:
        looped = VillageLoopedMoE(d_model=10, max_loops=4, tie_weights=True, seed=1)
        untied = VillageLoopedMoE(d_model=10, max_loops=4, tie_weights=False, seed=1)
        self.assertGreater(untied.param_count(), looped.param_count() * 2)

    def test_pipeline_rag_rescue_and_numeric_checklist(self) -> None:
        train_data, _ = build_dataset(samples_per_archetype=12, noise_std=0.09, seed=5)
        model = VillageLoopedMoE(d_model=10, seed=11)
        model.fit(train_data, epochs=24, batch_size=16, lr=0.032, seed=11)
        wall = build_default_cave_wall()
        pipe = VillagePipeline(model, wall)

        rescue = evaluate_rag_rescue(pipe)
        self.assertGreater(rescue["with_rag_accuracy"], rescue["without_rag_accuracy"])

        ans10 = pipe.ask("find 1 red Afghan apple out of 10")
        self.assertEqual(ans10.checklist.steps[0].matched_count, 3)  # type: ignore[union-attr]
        self.assertEqual(ans10.checklist.final_count, 1)  # type: ignore[union-attr]
        self.assertEqual(ans10.checklist.picked[0]["id"], "A01")  # type: ignore[union-attr]

        ans10k = pipe.ask("find 2 red Kashmiri apples over 180g out of 10000")
        self.assertIsNotNone(ans10k.checklist)
        self.assertEqual(ans10k.checklist.start_count, 10000)  # type: ignore[union-attr]
        self.assertEqual(len(ans10k.checklist.steps), 3)  # type: ignore[union-attr]
        for picked in ans10k.checklist.picked:  # type: ignore[union-attr]
            self.assertEqual(picked["color"], "red")
            self.assertEqual(picked["origin"], "Kashmiri")
            self.assertGreaterEqual(picked["weight_g"], 180)

        inv = generate_apple_inventory(500, seed=42)
        res = run_checklist(inv, [("color", "red"), ("weight_g<=", 160)])
        expected = sum(1 for a in inv if a["color"] == "red" and a["weight_g"] <= 160)
        self.assertEqual(res.final_count, expected)

    def test_schedulers_lap_cap_and_threshold_autotuner(self) -> None:
        workload = build_mixed_workload(seed=99, n_jobs=120, rush_hour=True)
        naive = run_naive_fixed_batching(workload, slo_ticks=6)
        cont = run_continuous_active_packing(workload, slo_ticks=6)
        tiered = run_tiered_autoscaling(workload, slo_ticks=6)
        pressure = run_pressure_autoscaling(workload, slo_ticks=6)
        capped = run_pressure_autoscaling(workload, rush_hour_lap_cap=2, slo_ticks=6)

        for m in (naive, cont, tiered, pressure, capped):
            self.assertEqual(m.jobs_completed, 120)

        self.assertEqual(pressure.wasted_lap_slots, 0)
        self.assertLess(pressure.compute_cost_units, cont.compute_cost_units)
        self.assertLessEqual(capped.compute_cost_units, pressure.compute_cost_units)

        tune = autotune_scheduler_thresholds(workload, slo_ticks=6)
        self.assertLessEqual(tune.best_score, tune.default_score)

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


if __name__ == "__main__":
    unittest.main()
