"""Piece 6: Easy/Hard Lane Continuous Batching, Active Packing & SLO Autoscaling (v2).

Simulates four GPU scheduling strategies on the exact same mixed traffic stream:
1. Naive Fixed Batching        -> whole batch waits for slowest 4-lap job (huge idle waste)
2. Continuous Active Packing   -> finished jobs exit instantly; slots refill next tick
3. Tiered Lanes + Autoscaling  -> cheaper Easy Lane + Hard Lane borrowing 1 worker at a time
4. Pressure-Aware Autoscaling  -> scales immediately on queue wait time + count, bidirectional
                                  work stealing (Easy workers take 1-lap tails!), optional SLO gear cap
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass


DEFAULT_HARD_QUEUE_THRESHOLD = 4
DEFAULT_WAIT_PRESSURE_TICKS = 1
DEFAULT_SCALE_DOWN_COOLDOWN = 0


@dataclass
class Job:
    job_id: int
    name: str
    arrival_tick: int
    tier: int
    required_laps: int


@dataclass
class SchedulerMetrics:
    strategy: str
    jobs_completed: int
    total_ticks: int
    throughput_jobs_per_tick: float
    avg_latency_ticks: float
    p95_latency_ticks: float
    slo_violations: int
    wasted_lap_slots: int
    compute_cost_units: float
    autoscale_events: int
    worker_laps_done: int
    tail_steals: int = 0
    easy_p95_latency_ticks: float = 0.0
    hard_p95_latency_ticks: float = 0.0
    cost_per_job: float = 0.0


def build_mixed_workload(
    seed: int = 99,
    n_jobs: int = 120,
    rush_hour: bool = True,
) -> list[Job]:
    """Generate a realistic workload: mostly easy 'ant' queries + a hard 'hippo' spike."""
    rng = random.Random(seed)
    jobs: list[Job] = []
    tick = 0
    for i in range(n_jobs):
        in_spike = rush_hour and (45 <= i < 75)
        if in_spike:
            tick += 0 if (i % 3 != 0) else 1
            r = rng.random()
            if r < 0.7:
                name, tier, laps = "hippopotamus", 3, rng.choice([3, 4])
            elif r < 0.9:
                name, tier, laps = "penguin", 2, 2
            else:
                name, tier, laps = "ant", 1, 1
        else:
            tick += 0 if (i % 2 == 0) else 1
            r = rng.random()
            if r < 0.65:
                name, tier, laps = "ant", 1, 1
            elif r < 0.88:
                name, tier, laps = "penguin", 2, 2
            else:
                name, tier, laps = "red_afghan_apple", 3, rng.choice([3, 4])
        jobs.append(Job(job_id=i, name=name, arrival_tick=tick, tier=tier, required_laps=laps))
    return jobs


def _p95(vals: list[int]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(0.95 * len(s)) - 1))
    return round(float(s[idx]), 3)


def _summarize(
    strategy: str,
    latencies: list[int],
    total_ticks: int,
    wasted_lap_slots: int,
    compute_cost: float,
    autoscale_events: int,
    worker_laps_done: int,
    slo_ticks: int = 6,
    tail_steals: int = 0,
    easy_latencies: list[int] | None = None,
    hard_latencies: list[int] | None = None,
) -> SchedulerMetrics:
    lat_sorted = sorted(latencies)
    n = len(lat_sorted)
    slo_violations = sum(1 for x in lat_sorted if x > slo_ticks)
    return SchedulerMetrics(
        strategy=strategy,
        jobs_completed=n,
        total_ticks=total_ticks,
        throughput_jobs_per_tick=round(n / max(1, total_ticks), 3),
        avg_latency_ticks=round(sum(lat_sorted) / max(1, n), 3),
        p95_latency_ticks=_p95(lat_sorted),
        slo_violations=slo_violations,
        wasted_lap_slots=wasted_lap_slots,
        compute_cost_units=round(compute_cost, 2),
        autoscale_events=autoscale_events,
        worker_laps_done=worker_laps_done,
        tail_steals=tail_steals,
        easy_p95_latency_ticks=_p95(easy_latencies or []),
        hard_p95_latency_ticks=_p95(hard_latencies or []),
        cost_per_job=round(compute_cost / max(1, n), 3),
    )


def run_naive_fixed_batching(
    workload: list[Job],
    n_workers: int = 8,
    max_loops: int = 4,
    slo_ticks: int = 6,
) -> SchedulerMetrics:
    pending = deque(sorted(workload, key=lambda j: (j.arrival_tick, j.job_id)))
    ready: deque[Job] = deque()
    latencies: list[int] = []
    easy_lat: list[int] = []
    hard_lat: list[int] = []
    wasted = 0
    worker_laps_done = 0
    compute_cost = 0.0
    tick = 0

    while pending or ready:
        while pending and pending[0].arrival_tick <= tick:
            ready.append(pending.popleft())
        if not ready:
            tick = pending[0].arrival_tick
            continue

        batch = [ready.popleft() for _ in range(min(n_workers, len(ready)))]
        batch_len = max_loops
        for j in batch:
            wasted += max(0, batch_len - j.required_laps)
            worker_laps_done += j.required_laps
        wasted += (n_workers - len(batch)) * batch_len
        compute_cost += n_workers * batch_len * 1.0

        tick += batch_len
        for j in batch:
            lat = tick - j.arrival_tick
            latencies.append(lat)
            (easy_lat if j.tier == 1 else hard_lat).append(lat)

    return _summarize(
        "naive_fixed_batch",
        latencies,
        tick,
        wasted,
        compute_cost,
        0,
        worker_laps_done,
        slo_ticks,
        easy_latencies=easy_lat,
        hard_latencies=hard_lat,
    )


def run_continuous_active_packing(
    workload: list[Job],
    n_workers: int = 8,
    slo_ticks: int = 6,
) -> SchedulerMetrics:
    pending = deque(sorted(workload, key=lambda j: (j.arrival_tick, j.job_id)))
    ready: deque[Job] = deque()
    active: list[tuple[Job, int]] = []
    latencies: list[int] = []
    easy_lat: list[int] = []
    hard_lat: list[int] = []
    worker_laps_done = 0
    compute_cost = 0.0
    tick = 0

    while pending or ready or active:
        while pending and pending[0].arrival_tick <= tick:
            ready.append(pending.popleft())

        while len(active) < n_workers and ready:
            j = ready.popleft()
            active.append((j, j.required_laps))

        if not active:
            if pending:
                tick = pending[0].arrival_tick
                continue
            break

        compute_cost += len(active) * 1.0
        worker_laps_done += len(active)
        tick += 1

        next_active: list[tuple[Job, int]] = []
        for j, rem in active:
            if rem <= 1:
                lat = tick - j.arrival_tick
                latencies.append(lat)
                (easy_lat if j.tier == 1 else hard_lat).append(lat)
            else:
                next_active.append((j, rem - 1))
        active = next_active

    return _summarize(
        "continuous_active_packing",
        latencies,
        tick,
        0,
        compute_cost,
        0,
        worker_laps_done,
        slo_ticks,
        easy_latencies=easy_lat,
        hard_latencies=hard_lat,
    )


def run_tiered_autoscaling(
    workload: list[Job],
    base_easy_workers: int = 3,
    base_hard_workers: int = 5,
    easy_cost_per_lap: float = 0.6,
    hard_cost_per_lap: float = 1.0,
    autoscale_hard_queue_threshold: int = 4,
    max_borrowed: int = 2,
    slo_ticks: int = 6,
) -> SchedulerMetrics:
    pending = deque(sorted(workload, key=lambda j: (j.arrival_tick, j.job_id)))
    easy_q: deque[Job] = deque()
    hard_q: deque[Job] = deque()
    easy_active: list[tuple[Job, int]] = []
    hard_active: list[tuple[Job, int]] = []

    latencies: list[int] = []
    easy_lat: list[int] = []
    hard_lat: list[int] = []
    worker_laps_done = 0
    compute_cost = 0.0
    borrowed = 0
    autoscale_events = 0
    tick = 0

    while pending or easy_q or hard_q or easy_active or hard_active:
        while pending and pending[0].arrival_tick <= tick:
            j = pending.popleft()
            if j.tier == 1:
                easy_q.append(j)
            else:
                hard_q.append(j)

        if len(hard_q) >= autoscale_hard_queue_threshold and len(easy_q) <= 4 and borrowed < max_borrowed:
            borrowed += 1
            autoscale_events += 1
        elif len(hard_q) <= 1 and borrowed > 0:
            borrowed -= 1
            autoscale_events += 1

        easy_cap = max(1, base_easy_workers - borrowed)
        hard_cap = base_hard_workers + borrowed

        while len(easy_active) < easy_cap and easy_q:
            j = easy_q.popleft()
            easy_active.append((j, j.required_laps))
        while len(hard_active) < hard_cap and hard_q:
            j = hard_q.popleft()
            hard_active.append((j, j.required_laps))
        while len(hard_active) < hard_cap and easy_q:
            j = easy_q.popleft()
            hard_active.append((j, j.required_laps))

        if not easy_active and not hard_active:
            if pending:
                tick = pending[0].arrival_tick
                continue
            break

        compute_cost += len(easy_active) * easy_cost_per_lap + len(hard_active) * hard_cost_per_lap
        worker_laps_done += len(easy_active) + len(hard_active)
        tick += 1

        next_easy: list[tuple[Job, int]] = []
        for j, rem in easy_active:
            if rem <= 1:
                lat = tick - j.arrival_tick
                latencies.append(lat)
                (easy_lat if j.tier == 1 else hard_lat).append(lat)
            else:
                next_easy.append((j, rem - 1))
        easy_active = next_easy

        next_hard: list[tuple[Job, int]] = []
        for j, rem in hard_active:
            if rem <= 1:
                lat = tick - j.arrival_tick
                latencies.append(lat)
                (easy_lat if j.tier == 1 else hard_lat).append(lat)
            else:
                next_hard.append((j, rem - 1))
        hard_active = next_hard

    return _summarize(
        "tiered_lanes_autoscaling",
        latencies,
        tick,
        0,
        compute_cost,
        autoscale_events,
        worker_laps_done,
        slo_ticks,
        easy_latencies=easy_lat,
        hard_latencies=hard_lat,
    )


def run_pressure_autoscaling(
    workload: list[Job],
    base_easy_workers: int = 3,
    base_hard_workers: int = 5,
    easy_cost_per_lap: float = 0.6,
    hard_cost_per_lap: float = 1.0,
    hard_queue_threshold: int = DEFAULT_HARD_QUEUE_THRESHOLD,
    wait_pressure_ticks: int = DEFAULT_WAIT_PRESSURE_TICKS,
    scale_down_cooldown: int = DEFAULT_SCALE_DOWN_COOLDOWN,
    rush_hour_lap_cap: int | None = None,
    slo_ticks: int = 6,
) -> SchedulerMetrics:
    """v4 pressure-aware scheduler: scales on queue wait time + count, releases
    borrowed workers with optional cooldown hysteresis, steals 1-lap tails on idle
    Easy workers (tracked in `tail_steals`), and optionally caps loops under rush-hour load.
    """
    pending = deque(sorted(workload, key=lambda j: (j.arrival_tick, j.job_id)))
    easy_q: deque[Job] = deque()
    hard_q: deque[Job] = deque()
    easy_active: list[tuple[Job, int]] = []
    hard_active: list[tuple[Job, int]] = []

    latencies: list[int] = []
    easy_lat: list[int] = []
    hard_lat: list[int] = []
    worker_laps_done = 0
    compute_cost = 0.0
    borrowed = 0
    idle_hard_ticks = 0
    autoscale_events = 0
    tail_steals = 0
    tick = 0
    max_borrowed = base_easy_workers

    while pending or easy_q or hard_q or easy_active or hard_active:
        while pending and pending[0].arrival_tick <= tick:
            j = pending.popleft()
            if j.tier == 1:
                easy_q.append(j)
            else:
                hard_q.append(j)

        hard_wait = (tick - hard_q[0].arrival_tick) if hard_q else 0
        easy_wait = (tick - easy_q[0].arrival_tick) if easy_q else 0
        target_borrow = borrowed
        if hard_q and (len(hard_q) >= hard_queue_threshold or hard_wait >= wait_pressure_ticks):
            idle_hard_ticks = 0
            if easy_wait <= 1:
                target_borrow = min(max_borrowed, max(borrowed + 1, min(len(hard_q), max_borrowed)))
            elif borrowed > 0:
                target_borrow = borrowed - 1
        elif not hard_q and borrowed > 0:
            idle_hard_ticks += 1
            if idle_hard_ticks > scale_down_cooldown:
                target_borrow = 0
        else:
            idle_hard_ticks = 0

        if target_borrow != borrowed:
            autoscale_events += 1
            borrowed = target_borrow

        easy_cap = max(0, base_easy_workers - borrowed)
        hard_cap = base_hard_workers + borrowed

        # 1. Serve Easy jobs on cheap Easy workers first (cheaper cost!).
        while len(easy_active) < easy_cap and easy_q:
            j = easy_q.popleft()
            easy_active.append((j, j.required_laps))

        # 2. Serve Hard jobs on Hard workers (optional lap cap under severe queue pressure).
        while len(hard_active) < hard_cap and hard_q:
            j = hard_q.popleft()
            laps = j.required_laps
            if rush_hour_lap_cap is not None and (len(hard_q) >= hard_queue_threshold or hard_wait >= 2):
                laps = min(laps, rush_hour_lap_cap)
            hard_active.append((j, laps))

        # 3. Bidirectional tail stealing: if an Easy worker is idle, grab a Hard job's
        #    final lap (rem == 1) so it finishes cheaper without stalling multi-lap work.
        if len(easy_active) < easy_cap and hard_active:
            for idx in range(len(hard_active) - 1, -1, -1):
                if len(easy_active) >= easy_cap:
                    break
                if hard_active[idx][1] == 1:
                    easy_active.append(hard_active.pop(idx))
                    tail_steals += 1

        # 4. Also let idle Hard workers steal from Easy queue when Hard queue is empty.
        while len(hard_active) < hard_cap and easy_q:
            j = easy_q.popleft()
            hard_active.append((j, j.required_laps))

        if not easy_active and not hard_active:
            if pending:
                tick = pending[0].arrival_tick
                continue
            break

        compute_cost += len(easy_active) * easy_cost_per_lap + len(hard_active) * hard_cost_per_lap
        worker_laps_done += len(easy_active) + len(hard_active)
        tick += 1

        next_easy: list[tuple[Job, int]] = []
        for j, rem in easy_active:
            if rem <= 1:
                lat = tick - j.arrival_tick
                latencies.append(lat)
                (easy_lat if j.tier == 1 else hard_lat).append(lat)
            else:
                next_easy.append((j, rem - 1))
        easy_active = next_easy

        next_hard: list[tuple[Job, int]] = []
        for j, rem in hard_active:
            if rem <= 1:
                lat = tick - j.arrival_tick
                latencies.append(lat)
                (easy_lat if j.tier == 1 else hard_lat).append(lat)
            else:
                next_hard.append((j, rem - 1))
        hard_active = next_hard

    return _summarize(
        "pressure_aware_autoscaling",
        latencies,
        tick,
        0,
        compute_cost,
        autoscale_events,
        worker_laps_done,
        slo_ticks,
        tail_steals=tail_steals,
        easy_latencies=easy_lat,
        hard_latencies=hard_lat,
    )


def compare_schedulers(workload: list[Job], slo_ticks: int = 6) -> list[SchedulerMetrics]:
    return [
        run_naive_fixed_batching(workload, slo_ticks=slo_ticks),
        run_continuous_active_packing(workload, slo_ticks=slo_ticks),
        run_tiered_autoscaling(workload, slo_ticks=slo_ticks),
        run_pressure_autoscaling(workload, slo_ticks=slo_ticks),
    ]


def evaluate_schedulers_multiseed(
    seeds: tuple[int, ...] = (11, 29, 42, 73, 99),
    n_jobs: int = 120,
    slo_ticks: int = 6,
) -> list[dict[str, float | int | str]]:
    """Average scheduler metrics across multiple rush-hour traffic seeds."""
    buckets: dict[str, list[SchedulerMetrics]] = {}
    for seed in seeds:
        wl = build_mixed_workload(seed=seed, n_jobs=n_jobs, rush_hour=True)
        for m in compare_schedulers(wl, slo_ticks=slo_ticks):
            buckets.setdefault(m.strategy, []).append(m)
    rows: list[dict[str, float | int | str]] = []
    for strategy, items in buckets.items():
        n = len(items)
        rows.append(
            {
                "strategy": strategy,
                "seeds": n,
                "avg_latency_ticks": round(sum(m.avg_latency_ticks for m in items) / n, 3),
                "avg_p95_ticks": round(sum(m.p95_latency_ticks for m in items) / n, 3),
                "avg_slo_violations": round(sum(m.slo_violations for m in items) / n, 2),
                "max_slo_violations": max(m.slo_violations for m in items),
                "avg_cost": round(sum(m.compute_cost_units for m in items) / n, 2),
                "avg_tail_steals": round(sum(m.tail_steals for m in items) / n, 2),
                "avg_autoscale_events": round(sum(m.autoscale_events for m in items) / n, 2),
            }
        )
    return rows
