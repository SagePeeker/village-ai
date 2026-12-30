# Village AI

A zero-dependency pure-Python prototype connecting **7 pieces of a modern looped AI stack** — built from first principles, with zero oracle labels during training or runtime and exact analytical gradients checked by finite differences.

## The 7 Pieces
1. **Looped Wheel (`village_ai/model.py`)** — Weight-tied recurrent core (Looped Transformer / LoopLM) with input re-injection, residual scaling, gradient clipping, latent delta tracking, and JSON checkpoint save/load.
2. **4 Specialist Huts + Per-Loop Router (`village_ai/model.py`)** — Sparse Mixture-of-Experts (`top_k=2`) with per-loop routers, uncertainty-gated diversity loss, and Switch-style load balancing (plus a shared-router "Lazy Boss" ablation).
3. **Trait Doors, Gates & Campfire (`village_ai/model.py`)** — Trait feature inputs, sigmoid gates, and an always-on gated shared expert (`use_campfire` toggle for ablation).
4. **Cave Wall Lookup (`village_ai/memory.py`)** — External TF-IDF memory/RAG store that blends missing trait cues back into vague prompts.
5. **Gear Shift + Checklist Funnel (`village_ai/model.py`, `village_ai/checklist.py`, `village_ai/pipeline.py`)** — Self-supervised halting head (learns from own correctness & confidence) + exact deterministic filter/counting tool supporting equality and numeric rules (`>=`, `<=`, `>`, `<`).
6. **Easy/Hard Lanes & Continuous Batching (`village_ai/scheduler.py`)** — Compares naive fixed batching, continuous active-only packing, tiered lanes, bidirectional pressure-aware autoscaling, and rush-hour lap capping with SLO violation tracking.
7. **Zero-Oracle Stopwatch RL & Autotuners (`village_ai/tuner.py`)** — Contextual bandit conditioned only on **Lap-1 confidence buckets** (`high`, `mid`, `low`), plus nightly hut layout and scheduler threshold autotuners that keep only strictly better configs.

Also includes **[`village_ai/multihop.py`](village_ai/multihop.py)**, a disjoint-graph **multi-hop pointer-chasing** benchmark (`f^k(s)` for `k ∈ {1, 2, 3}` on strictly unseen 4-node directed graphs).

## Quickstart

```bash
python3 -m unittest discover -s tests -v
python3 demo.py
python3 demo.py --ask "find 2 red Kashmiri apples over 180g out of 10000"
```

After running `demo.py`, `--ask` loads the saved checkpoint (`results/village_model.json`) and answers in ~60 ms.

## Latest Measured Results (v3 — `results/last_run.json`)

### Creature Traits — Noisy Stress Test (`std=0.30`, `n=160`)
| Variant | Params | Overall | Tier 3 | Switch Rate |
|---|---:|---:|---:|---:|
| `dense_1pass_param_matched` | 1,373 | 94.4% | 100.0% | 0.0% |
| `untied_4block_compute_matched` | 4,805 | 91.2% | 97.5% | 100.0% |
| `looped_moe_adaptive` | 1,505 | 90.6% | 92.5% | 0.0% |
| `looped_moe_fixed_4` | 1,505 | 90.0% | 90.0% | 100.0% |
| `no_campfire_fixed_4` | 1,285 | 86.2% | 95.0% | 100.0% |
| `lazy_boss_fixed_4` | 1,373 | 85.0% | 75.0% | 11.2% |

### Multi-Hop Pointer Chasing — Strictly Unseen Graphs (`train=510`, `test=300`)
| Variant | Params | Overall | 1-hop | 2-hop | 3-hop |
|---|---:|---:|---:|---:|---:|
| `dense_1pass` | 1,977 | 60.7% | 68.0% | 50.0% | 64.0% |
| `looped_3lap` (weight-tied) | 2,081 | 58.7% | 71.0% | 45.0% | 60.0% |
| `untied_3block` | 5,201 | 55.7% | 59.0% | 50.0% | 58.0% |

* **Cave Wall RAG Rescue** (8 vague entity-hidden prompts): `62.5% → 100.0%` (+37.5 pts)
* **Zero-Oracle Stopwatch RL (multi-hop):** Unguarded picked `{high:1, mid:1, low:1}` (`60.0%`, `1.0` laps); Guarded learned `{high:1, mid:3, low:3}` (`59.0%`, `2.08` laps).
* **Sample 3-hop latent deltas** (`||h_{r+1} - h_r||`): `[1.3, 0.895, 0.843]` (shrinking update magnitude across laps).

### 5-Way Scheduler (`120` mixed jobs + rush-hour spike, `SLO = 6 ticks`)
| Strategy | Avg Lat | P95 | SLO Miss | Wasted Slots | Cost |
|---|---:|---:|---:|---:|---:|
| `naive_fixed_batch` | 8.00 | 12.0 | 80 | 271 | 512.0 |
| `continuous_active_packing` | 2.09 | 4.0 | 0 | 0 | 241.0 |
| `tiered_lanes_autoscaling` | 2.31 | 5.0 | 0 | 0 | 220.2 |
| `pressure_aware_autoscaling` | 2.18 | 4.0 | 0 | 0 | 208.2 |
| `pressure_aware_autoscaling (cap=2)` | 2.12 | 4.0 | 0 | 0 | 206.2 |

## Notes
This is a small pure-Python research/learning prototype (no PyTorch/NumPy required), built to inspect real mechanics honestly — including where looping helps (beating the 2.5× larger untied stack on unseen multi-hop graphs, rescuing accuracy via per-loop routing and shared campfire) and where a 1-pass dense model still wins (simple linearly-separable traits and low-epoch runs).
