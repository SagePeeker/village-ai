"""Piece 7: Zero-Oracle Stopwatch Self-Tuner + Layout & Threshold Autotuner (v2).

Key v2 upgrades:
- Zero oracle `tier` labels! The contextual RL bandit observes ONLY the model's
  OWN Lap-1 confidence bucket (`"high"`, `"mid"`, `"low"`) at runtime, then decides
  whether to stop at Lap 1 or spin deeper to Lap 2, 3, or 4.
- Still compares Unguarded (reward hacking!) vs Guarded (correctness first!).
- Autotuner v2 optimizes BOTH hut layout (co-activation distance) AND scheduler
  autoscaling thresholds, keeping changes strictly when measured score improves.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Any

from .model import HUT_NAMES, Example, VillageLoopedMoE
from .scheduler import (
    DEFAULT_HARD_QUEUE_THRESHOLD,
    DEFAULT_SCALE_DOWN_COOLDOWN,
    DEFAULT_WAIT_PRESSURE_TICKS,
    Job,
    run_pressure_autoscaling,
)

CONF_BUCKETS = ("high", "mid", "low")


def confidence_bucket(lap1_conf: float) -> str:
    if lap1_conf >= 0.88:
        return "high"
    if lap1_conf >= 0.62:
        return "mid"
    return "low"


@dataclass
class StopwatchReport:
    mode: str
    learned_gears_by_confidence: dict[str, int]
    eval_accuracy: float
    eval_avg_laps: float
    eval_bucket_accuracy: dict[str, float]
    eval_bucket_counts: dict[str, int]
    eval_tier_accuracy: dict[str, float]
    total_berries: float


def _precompute_traces(
    model: Any,
    dataset: list[Any],
) -> tuple[list[str], list[list[bool]]]:
    buckets: list[str] = []
    ok_matrix: list[list[bool]] = []
    for ex in dataset:
        tr1 = model.infer(ex.x, query_name=ex.name, true_label=ex.label, forced_loops=1)
        buckets.append(confidence_bucket(tr1.lap1_confidence))
        row = [bool(tr1.correct)]
        for a in range(2, model.max_loops + 1):
            tr = model.infer(ex.x, query_name=ex.name, true_label=ex.label, forced_loops=a)
            row.append(bool(tr.correct))
        ok_matrix.append(row)
    return buckets, ok_matrix


def _evaluate_confidence_policy(
    buckets: list[str],
    ok_matrix: list[list[bool]],
    dataset: list[Any],
    policy: dict[str, int],
) -> tuple[float, float, dict[str, float], dict[str, int], dict[str, float]]:
    correct = 0
    total_laps = 0
    by_bucket: dict[str, list[int]] = {b: [] for b in CONF_BUCKETS}
    by_tier: dict[int, list[int]] = {}
    for b, row, ex in zip(buckets, ok_matrix, dataset):
        chosen = policy[b]
        ok = int(row[chosen - 1])
        correct += ok
        total_laps += chosen
        by_bucket[b].append(ok)
        by_tier.setdefault(ex.tier, []).append(ok)

    n = max(1, len(dataset))
    b_acc = {b: round(sum(v) / len(v), 4) if v else 0.0 for b, v in by_bucket.items()}
    b_cnt = {b: len(v) for b, v in by_bucket.items()}
    t_acc = {str(t): round(sum(v) / len(v), 4) for t, v in sorted(by_tier.items())}
    return round(correct / n, 4), round(total_laps / n, 3), b_acc, b_cnt, t_acc


def train_stopwatch_bandit(
    model: Any,
    train_data: list[Any],
    eval_data: list[Any],
    guarded: bool,
    episodes: int = 1500,
    seed: int = 77,
    _precomputed: tuple[Any, Any] | None = None,
) -> StopwatchReport:
    """Train a zero-oracle epsilon-greedy bandit conditioned only on Lap-1 confidence."""
    rng = random.Random(seed)
    actions = list(range(1, model.max_loops + 1))

    if _precomputed is None:
        tr_buckets, tr_ok = _precompute_traces(model, train_data)
        ev_buckets, ev_ok = _precompute_traces(model, eval_data)
    else:
        (tr_buckets, tr_ok), (ev_buckets, ev_ok) = _precomputed

    by_bucket_idx: dict[str, list[int]] = {b: [] for b in CONF_BUCKETS}
    for idx, b in enumerate(tr_buckets):
        by_bucket_idx[b].append(idx)
    active_buckets = [b for b in CONF_BUCKETS if by_bucket_idx[b]]

    q_vals: dict[tuple[str, int], float] = {(b, a): 0.0 for b in CONF_BUCKETS for a in actions}
    counts: dict[tuple[str, int], int] = {(b, a): 0 for b in CONF_BUCKETS for a in actions}
    total_berries = 0.0

    for ep in range(episodes):
        b = active_buckets[ep % len(active_buckets)]
        idx = rng.choice(by_bucket_idx[b])
        eps = max(0.05, 0.35 * (1.0 - ep / episodes))
        if rng.random() < eps:
            action = rng.choice(actions)
        else:
            best_q = max(q_vals[(b, a)] for a in actions)
            best_actions = [a for a in actions if q_vals[(b, a)] == best_q]
            action = rng.choice(best_actions)

        is_ok = tr_ok[idx][action - 1]
        if guarded:
            if is_ok:
                reward = 12.0 + (model.max_loops - action) * 1.1
            else:
                reward = -14.0 - 0.5 * action
        else:
            # Unguarded: speed penalty overwhelms accuracy -> reward hacks to 1 lap everywhere.
            reward = (2.0 if is_ok else 0.0) - 2.5 * action

        total_berries += reward
        counts[(b, action)] += 1
        alpha = 1.0 / counts[(b, action)]
        q_vals[(b, action)] += alpha * (reward - q_vals[(b, action)])

    learned_policy = {
        b: (max(actions, key=lambda a: q_vals[(b, a)]) if by_bucket_idx[b] else 1)
        for b in CONF_BUCKETS
    }
    ev_acc, ev_laps, b_acc, b_cnt, t_acc = _evaluate_confidence_policy(
        ev_buckets, ev_ok, eval_data, learned_policy
    )
    return StopwatchReport(
        mode="guarded_stopwatch" if guarded else "unguarded_stopwatch",
        learned_gears_by_confidence=learned_policy,
        eval_accuracy=ev_acc,
        eval_avg_laps=ev_laps,
        eval_bucket_accuracy=b_acc,
        eval_bucket_counts=b_cnt,
        eval_tier_accuracy=t_acc,
        total_berries=round(total_berries, 2),
    )


def compare_stopwatches(
    model: Any,
    train_data: list[Any],
    eval_data: list[Any],
) -> tuple[StopwatchReport, StopwatchReport]:
    pre = (_precompute_traces(model, train_data), _precompute_traces(model, eval_data))
    unguarded = train_stopwatch_bandit(model, train_data, eval_data, guarded=False, _precomputed=pre)
    guarded = train_stopwatch_bandit(model, train_data, eval_data, guarded=True, _precomputed=pre)
    return unguarded, guarded


@dataclass
class LayoutTuneResult:
    initial_layout: list[str]
    best_layout: list[str]
    initial_comm_cost: float
    best_comm_cost: float
    kept_new_layout: bool
    top_hut_pairs: list[tuple[str, str, int]]
    saving_pct: float = 0.0


def autotune_layout(
    model: VillageLoopedMoE,
    dataset: list[Example],
) -> LayoutTuneResult:
    pair_counts: dict[tuple[int, int], int] = {}
    name_to_idx = {name: i for i, name in enumerate(HUT_NAMES)}

    for ex in dataset:
        tr = model.infer(ex.x, query_name=ex.name, true_label=ex.label)
        for lap_route in tr.lap_routes:
            if len(lap_route) >= 2:
                a = name_to_idx[lap_route[0][0]]
                b = name_to_idx[lap_route[1][0]]
                key = (min(a, b), max(a, b))
                pair_counts[key] = pair_counts.get(key, 0) + 1
        for r in range(1, len(tr.lap_routes)):
            if tr.lap_routes[r - 1] and tr.lap_routes[r]:
                a = name_to_idx[tr.lap_routes[r - 1][0][0]]
                b = name_to_idx[tr.lap_routes[r][0][0]]
                if a != b:
                    key = (min(a, b), max(a, b))
                    pair_counts[key] = pair_counts.get(key, 0) + 1

    def comm_cost(order: tuple[int, ...]) -> float:
        pos = {hut_id: idx for idx, hut_id in enumerate(order)}
        return sum(count * abs(pos[a] - pos[b]) for (a, b), count in pair_counts.items())

    initial_order = tuple(range(len(HUT_NAMES)))
    initial_cost = comm_cost(initial_order)
    best_order = initial_order
    best_cost = initial_cost
    for perm in itertools.permutations(range(len(HUT_NAMES))):
        c = comm_cost(perm)
        if c < best_cost:
            best_cost = c
            best_order = perm

    kept = best_cost < initial_cost
    final_order = best_order if kept else initial_order
    final_cost = best_cost if kept else initial_cost
    saving_pct = round(((initial_cost - final_cost) / initial_cost) * 100.0, 2) if initial_cost > 0 else 0.0
    top_pairs = [
        (HUT_NAMES[a], HUT_NAMES[b], cnt)
        for (a, b), cnt in sorted(pair_counts.items(), key=lambda kv: -kv[1])[:4]
    ]
    return LayoutTuneResult(
        initial_layout=[HUT_NAMES[i] for i in initial_order],
        best_layout=[HUT_NAMES[i] for i in final_order],
        initial_comm_cost=round(initial_cost, 2),
        best_comm_cost=round(final_cost, 2),
        kept_new_layout=kept,
        top_hut_pairs=top_pairs,
        saving_pct=saving_pct,
    )


@dataclass
class SchedulerTuneResult:
    default_params: dict[str, int]
    best_params: dict[str, int]
    default_score: float
    best_score: float
    default_p95: float
    best_p95: float
    default_cost: float
    best_cost: float
    kept_new_params: bool
    held_out_default_score: float | None = None
    held_out_best_score: float | None = None


def autotune_scheduler_thresholds(
    workload: list[Job],
    slo_ticks: int = 6,
    holdout_workloads: list[list[Job]] | None = None,
) -> SchedulerTuneResult:
    """Grid-search autoscaling thresholds against REAL scheduler defaults.

    If `holdout_workloads` is supplied, a candidate is kept ONLY if it improves
    both the search workload AND the average score across held-out workloads.
    """
    def score(m_p95: float, m_slo: int, m_cost: float) -> float:
        return round(m_slo * 25.0 + m_p95 * 4.0 + m_cost * 0.15, 2)

    def eval_params(wl: list[Job], params: dict[str, int]) -> tuple[float, Any]:
        m = run_pressure_autoscaling(wl, slo_ticks=slo_ticks, **params)
        return score(m.p95_latency_ticks, m.slo_violations, m.compute_cost_units), m

    def avg_holdout(params: dict[str, int]) -> float | None:
        if not holdout_workloads:
            return None
        scores = [eval_params(hw, params)[0] for hw in holdout_workloads]
        return round(sum(scores) / len(scores), 2)

    default_p = {
        "hard_queue_threshold": DEFAULT_HARD_QUEUE_THRESHOLD,
        "wait_pressure_ticks": DEFAULT_WAIT_PRESSURE_TICKS,
        "scale_down_cooldown": DEFAULT_SCALE_DOWN_COOLDOWN,
    }
    d_score, d_m = eval_params(workload, default_p)
    d_hold = avg_holdout(default_p)

    best_p = dict(default_p)
    best_m = d_m
    best_s = d_score

    for hq in (1, 2, 3, 4, 5, 6):
        for wp in (0, 1, 2, 3):
            for cd in (0, 1, 2):
                cand = {
                    "hard_queue_threshold": hq,
                    "wait_pressure_ticks": wp,
                    "scale_down_cooldown": cd,
                }
                s, m = eval_params(workload, cand)
                if s < best_s:
                    best_s = s
                    best_m = m
                    best_p = cand

    b_hold = avg_holdout(best_p) if best_p != default_p else d_hold
    if holdout_workloads and d_hold is not None and b_hold is not None:
        kept = best_s < d_score and b_hold <= d_hold
    else:
        kept = best_s < d_score

    return SchedulerTuneResult(
        default_params=default_p,
        best_params=best_p if kept else default_p,
        default_score=d_score,
        best_score=best_s if kept else d_score,
        default_p95=d_m.p95_latency_ticks,
        best_p95=(best_m.p95_latency_ticks if kept else d_m.p95_latency_ticks),
        default_cost=d_m.compute_cost_units,
        best_cost=(best_m.compute_cost_units if kept else d_m.compute_cost_units),
        kept_new_params=kept,
        held_out_default_score=d_hold,
        held_out_best_score=(b_hold if kept else d_hold),
    )
