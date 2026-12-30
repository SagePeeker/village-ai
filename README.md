# Village AI (`v0.4.0`)

[![CI](https://github.com/SagePeeker/village-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/SagePeeker/village-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-zero%20(stdlib)-2ea44f)
![License](https://img.shields.io/badge/license-MIT-blue)

A **zero-dependency, pure-Python 3.11+** prototype of a 7-piece looped AI stack — built from scratch with exact analytical backpropagation verified against finite-difference numerical gradients.

Every claim in this README comes directly from measured outputs saved in [`results/last_run.json`](results/last_run.json) with **zero oracle cheating** (no hand-labeled `tier` or hop-count `k` passed during training or inference on the adaptive/sink-finding tasks).

---

## What's new in v4 (`v0.4.0`)

1. **Looped Pointer-Attention Transformer ([`village_ai/pointer.py`](village_ai/pointer.py))**:
   - In v3, a fixed-weight MLP (`VillageLoopedMoE`, 2,081 params) plateaued at **58.7%** on unseen pointer-chasing graphs because matrix multiplies can't dynamically index an unseen graph table.
   - v4 adds a pure-Python **weight-tied cross-attention + gated-residual + Pre-RMSNorm** pointer cell (`LoopedPointerNet`, **447 params**) that iterates over a graph key-value table until finding the sink node — **with NO hop count `k` given**.
   - Hits **98.3%** on strictly unseen 6-node graphs (climbing strictly **`L1=60.0% → L2=87.5% → L3=98.3%`**) and **82.5% on OOD depth-4 trees** (trained only on depth 1–3!), beating a **2.5× larger** untied 3-block stack (**7.5%** on OOD depth-4) by **+75.0 pts**.
   - Zero-oracle **Confidence Stopwatch RL** discovers `{'high': 2, 'mid': 3, 'low': 3}` from Lap-1 confidence alone: **94.2% accuracy** at **2.35 avg laps** (vs unguarded collapsing to **60.0%** at 1.0 lap).
2. **Pre-RMSNorm, Mini-Batch Switch Balancing & AdamW in [`village_ai/model.py`](village_ai/model.py)**:
   - Optional `use_rmsnorm=True` (with exact RMSNorm backprop verified by finite differences), `batch_balance=True` (mini-batch average routing instead of per-example uniformity), `cosine_lr=True`, `weight_decay`, and `schema_version: 4` backwards-compatible checkpoints (still loads v3 JSON files).
3. **Okapi BM25 Cave Wall RAG + Typo Fallback ([`village_ai/memory.py`](village_ai/memory.py))**:
   - Upgraded from naive TF-IDF to **BM25 (`k1=1.2, b=0.75`)** with stopword filtering, exact-entity boosts, upsert-by-ID (no duplicates), and `difflib` fuzzy typo fallback (`"pengun"` → `fact_penguin`).
4. **Word-Boundary Trait Parser & Range Checklists ([`village_ai/pipeline.py`](village_ai/pipeline.py))**:
   - Fixed substring bugs caught in v3 (`"find"` no longer triggers `"fins"`, `"want"` no longer triggers `"ant"`, `"venus flytrap"` no longer triggers `"flies"`).
   - Added `between Xg and Yg`, `more than` / `heavier than`, `less than` / `lighter than`, `exactly Xg`, and `show all` (`pick_n=None`) filters.
5. **5-Seed Scheduler Robustness, `tail_steals` Telemetry & Fixed Held-Out Autotuner ([`village_ai/scheduler.py`](village_ai/scheduler.py), [`village_ai/tuner.py`](village_ai/tuner.py))**:
   - Tracks `tail_steals`, `easy_p95_latency_ticks`, `hard_p95_latency_ticks`, `cost_per_job`, and optional `scale_down_cooldown`.
   - Fixed the stale autotuner default bug by importing canonical `DEFAULT_HARD_QUEUE_THRESHOLD=4`, `DEFAULT_WAIT_PRESSURE_TICKS=1`, `DEFAULT_SCALE_DOWN_COOLDOWN=0`, and added held-out multi-seed validation.
6. **GitHub Actions CI**: Upgraded `actions/checkout` and `actions/setup-python` to `@v7` (clears Node.js 20 deprecation warnings) and smoke-tests both `--ask` and `--trace-pointer`.

---

## Quick Start

```bash
# Run all 9 unit tests & finite-difference gradient checks (~23 s)
python3 -m unittest discover -s tests -v

# Instant natural-language query using saved v4 checkpoint (~69 ms)
python3 demo.py --ask "find 2 red Kashmiri apples between 165g and 195g out of 10000"

# Instant hop-by-hop attention trace on unseen depth-3 & OOD depth-4 graphs (~34 ms)
python3 demo.py --trace-pointer

# Run the full v4 benchmark suite (retrains both checkpoints, ~104 s)
python3 demo.py
```

---

## Benchmark Results (Verbatim from `results/last_run.json`, 103.52 s)

### 1. Sink-Finding `LoopedPointerNet` — Strictly Unseen 6-Node Graphs (NO hop count `k` given)

Trained on 220 queries (depths 1–3 only); tested on 120 unseen-graph queries (depths 1–3) plus 40 **OOD depth-4** queries.

| Model | Params | Overall (`n=120`) | Depth 1 | Depth 2 | Depth 3 | **OOD Depth 4** (`n=40`) |
|---|---:|---:|---:|---:|---:|---:|
| `dense_1pass` | 447 | 65.8% | 84.5% | 35.9% | 50.0% | 37.5% |
| `untied_3block` (2.5× weights) | 1,119 | 92.5% | 97.2% | 89.7% | 70.0% | 7.5% |
| **`looped_1block` (1× weights)** | **447** | **98.3%** | **100.0%** | **97.4%** | **90.0%** | **82.5%** |

- **Accuracy climbs every loop:** `L1=60.0% → L2=87.5% → L3=98.3%`
- **MLP v3 comparison (`VillageLoopedMoE`, 4-node k-hop):** `58.7%` (`2,081` params) vs `LoopedPointerNet` `98.3%` (`447` params).
- **Sample OOD depth-4 trace** (`s2_d4_g(1, 1, 3, 5, 4, 0)`, true path `2 → 3 → 5 → 0 → 1`):
  - Lap 1: `attn_peak=('node_2', 0.497)` | `delta=2.143` | `halt=0.135`
  - Lap 2: `attn_peak=('node_3', 0.588)` | `delta=1.689` | `halt=0.685`
  - Lap 3: `attn_peak=('node_5', 0.654)` | `delta=2.415` | `halt=0.923`
  - Lap 4: `attn_peak=('node_0', 0.923)` | `delta=3.284` | `halt=0.751`
  - **Pred:** `node_1` (`correct=True`, `conf=87.3%`)

### 2. Zero-Oracle Confidence Stopwatch RL (`LoopedPointerNet`)

Bandit observes **only** Lap-1 confidence (`high`/`mid`/`low`), never true depth:

| Mode | Learned Gears (`high/mid/low`) | Eval Accuracy | Avg Laps |
|---|---|---:|---:|
| Unguarded (reward hacks speed) | `{'high': 1, 'mid': 1, 'low': 1}` | 60.0% | 1.00 |
| **Guarded (correctness first)** | **`{'high': 2, 'mid': 3, 'low': 3}`** | **94.2%** | **2.35** |

### 3. Creature Traits — Noisy Stress Test (`std=0.30`, `n=160`)

| Variant | Params | Overall | Tier 3 | Hut Share `[Bird, Fish, Plant, Land]` |
|---|---:|---:|---:|---|
| `dense_1pass_param_matched` | 1,373 | 94.4% | 100.0% | `[0.231, 0.250, 0.425, 0.094]` |
| `untied_4block_compute_matched` | 4,805 | 91.2% | 97.5% | `[0.183, 0.367, 0.148, 0.302]` |
| `looped_moe_adaptive` (unnorm) | 1,505 | 90.6% | 92.5% | `[0.019, 0.000, 0.362, 0.619]` |
| `looped_moe_fixed_4` (unnorm) | 1,505 | 90.0% | 90.0% | `[0.145, 0.359, 0.180, 0.316]` |
| `looped_moe_rmsnorm_batch_bal` | 1,515 | 88.1% | 90.0% | **`[0.237, 0.244, 0.231, 0.287]`** |
| `no_campfire_fixed_4` | 1,285 | 86.2% | 95.0% | `[0.203, 0.277, 0.277, 0.244]` |
| `lazy_boss_fixed_4` | 1,373 | 85.0% | 75.0% | `[0.283, 0.116, 0.114, 0.487]` |

*Honest note:* On linearly-separable 12-dim trait vectors, 1-pass `dense_1pass` still wins (`94.4%`), and Pre-RMSNorm + `batch_balance` achieved nearly ideal hut balance (`23–29%` each) at a modest accuracy trade-off (`88.1%` vs `90.0%`) because normalization discards raw trait magnitude cues. The looped advantage shines on genuinely compositional multi-hop tasks (Section 1 above).

### 4. BM25 Cave Wall RAG Rescue & Word-Boundary Checklist Demos

- **RAG rescue (8 vague entity-hidden probes):** `62.5% → 100.0%` (**+37.5 pts**)
- `"why does a pengun swim like a fish"` → typo rescued by BM25 fuzzy fallback → `swimming_bird` (99%, 1 lap)
- `"venus flytrap"` → raw cues `['roots', 'leaves', 'multi_step']` (false `flies` cue fixed) → `special_plant_query` (97%)
- `"find 2 red Kashmiri apples between 165g and 195g out of 10000"` (`68.5 ms`) → `10000 → 2540 → 443 → 310 → 163 → 2` (`A00063` 168g, `A00086` 188g), raw cues `['leaves', 'red', 'multi_step']` (false `fins` cue fixed)
- `"show all green Afghan apples out of 10"` → `10 → 4 → 1 → 1` (`A04`)

### 5. 5-Seed Scheduler Robustness (`120` jobs/seed, `SLO=6` ticks, `seeds=11,29,42,73,99`)

| Strategy | Avg Latency | Avg p95 | Avg SLO Misses (Max) | Avg Tail Steals | Avg Cost |
|---|---:|---:|---:|---:|---:|
| `naive_fixed_batch` | 8.00 | 12.0 | 80.0 (80) | 0.0 | 512.0 |
| `continuous_active_packing` | 1.93 | 4.4 | 0.0 (0) | 0.0 | 218.4 |
| `tiered_lanes_autoscaling` | 2.12 | 5.0 | 1.6 (5) | 0.0 | 193.0 |
| **`pressure_aware_autoscaling`** | **1.98** | **4.4** | **0.0 (0)** | **27.8** | **183.4** |

- **−64.2% cost vs naive**, **−16.0% vs continuous packing**, **−4.9% vs tiered autoscaling**, with **0 SLO violations across all 5 seeds**.
- **Held-out autotuner** (now comparing against canonical defaults `{hard_queue_threshold: 4, wait_pressure_ticks: 1, scale_down_cooldown: 0}`): `train=47.23`, `holdout=44.59`, `kept=False` (already optimal).

---

## Architecture

| File | Piece | Role |
|---|---|---|
| [`village_ai/model.py`](village_ai/model.py) | 1, 2, 3, 5a | Trainable Looped MoE (gated huts, campfire shared expert, Pre-RMSNorm, mini-batch Switch load balancing, AdamW, cosine LR, v3/v4 checkpoints) |
| [`village_ai/pointer.py`](village_ai/pointer.py) | 1–3, 5a (attn) | `LoopedPointerNet`: weight-tied cross-attention + gated residual + Pre-RMSNorm + self-halting on unseen directed graphs & OOD depth |
| [`village_ai/multihop.py`](village_ai/multihop.py) | Benchmark | Disjoint-graph `f^k(s)` MLP baseline benchmark |
| [`village_ai/memory.py`](village_ai/memory.py) | 4 | `CaveWallMemory`: Okapi BM25 with stopword filtering, upsert-by-ID, and fuzzy typo fallback |
| [`village_ai/checklist.py`](village_ai/checklist.py) | 5b | Deterministic multi-step checklist funnel (`=`, `>=`, `<=`, `>`, `<`) |
| [`village_ai/pipeline.py`](village_ai/pipeline.py) | 1–5 | Unified NL query runner with word-boundary trait cues, BM25 RAG trait blending, and range/all filter parsing |
| [`village_ai/scheduler.py`](village_ai/scheduler.py) | 6 | 4-strategy continuous batching, bidirectional tail stealing, cooldown hysteresis, and 5-seed robustness evaluator |
| [`village_ai/tuner.py`](village_ai/tuner.py) | 7 | Zero-oracle confidence Stopwatch RL + layout & held-out-validated scheduler autotuners |
| [`demo.py`](demo.py) | CLI | Benchmark runner + fast `--ask` & `--trace-pointer` CLIs |
| [`tests/test_village_ai.py`](tests/test_village_ai.py) | QA | 9 unit tests including finite-difference gradient checks for MoE, RMSNorm, and Pointer Attention |

---

## License

MIT — see [`LICENSE`](LICENSE).
