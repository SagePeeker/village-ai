# Village AI (`v0.5.0`)

[![CI](https://github.com/SagePeeker/village-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/SagePeeker/village-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-zero%20(stdlib)-2ea44f)
![License](https://img.shields.io/badge/license-MIT-blue)

A **zero-dependency, OpenAI-compatible Adaptive Inference Gateway, Enterprise ROI Modeler, and Looped-Compute Reference Engine** — built in pure Python 3.11+ with Docker support, Prometheus `/metrics`, and **14/14 passing unit, gradient, and live HTTP integration tests**.

> **Honest scale check:** Village AI's built-in micro-models (447–1,505 params) are NOT replacements for ChatGPT, Claude, Gemini, GLM-5.4, or DeepSeek. The **sellable product** is the zero-dependency **Adaptive Inference Gateway** that wraps *any* real LLM endpoint (vLLM, SGLang, Ollama, OpenRouter, or compatible APIs) to cut inference bills, enforce tenant budgets, offload exact counting/filter queries, and cache repeat traffic.

---

## Plain-English Comparison to Other AI Models

Read the full guide in [`docs/MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md).

| Our Model | Simple Name | Real-World Equivalent | Size | Unseen 1–3 Hop (`3 seeds`) | Surprise 4-Hop (`3 seeds`) |
|---|---|---|---:|---:|---:|
| `dense_1pass` | **One Quick Glance** | Shallow 1-pass layer (no looping) | 447 params | 63.3% ± 1.7% | 30.8% ± 2.9% |
| `untied_3block` | **3 Separate Workers** | Classic stacked layers (GPT / Llama / Claude style) | 1,119 params (**2.5×**) | 82.0% ± 11.9% | 22.5% ± 18.9% |
| **`looped_1block`** | **1 Smart Worker Running Laps** | **Looped Transformers** (Universal Transformer, **Huginn-3.5B**, **Ouro**, **GLM-5.4**, **Inkling 2 Mini**) | **447 params (1×)** | **93.1% ± 7.7%** | **85.8% ± 18.4%** |
| **`looped_adaptive_rl`** | **Same Worker + Speedometer** | Adaptive-depth / Q-exit models (**Ouro Q-exit**, **Mixture-of-Recursions**) | 447 params + bandit | 92.5% ± 8.7% (2.90 avg laps) | **85.8% ± 18.4%** |

*Verbatim from [`results/multiseed_compare.json`](results/multiseed_compare.json) (`seeds=[11, 42, 77]`, 220 train / 120 unseen test / 40 OOD depth-4 queries).*

---

## What's New in `v0.5.0` (Commercialization & Production Gateway)

1. **OpenAI-Compatible Adaptive Gateway & HTTP Server ([`village_ai/gateway.py`](village_ai/gateway.py), [`village_ai/server.py`](village_ai/server.py)):**
   - Drop-in `POST /v1/chat/completions` proxy forwarding to **any** `UPSTREAM_FAST_URL` / `UPSTREAM_DEEP_URL` (vLLM, SGLang, Ollama, OpenRouter), or running standalone with local engines.
   - **Deterministic Tool Offloading** (`lane="tool"`, \$0 LLM cost, 0% miscount) + **TTL Exact Response Cache** (`lane="cache"`, \$0 cost).
   - **Per-Tenant Daily USD Budget Guard** (downgrades `deep → fast` near 80% spend, returns HTTP `429` at cap) + **Sliding-Window Rate Limiter** + optional Bearer **`GATEWAY_API_KEY`** auth.
   - **Grafana-Ready Prometheus `/metrics`**, `/healthz`, `/v1/models`, `/v1/roi`, and structured JSON `/v1/audit`.
2. **Enterprise ROI Modeler ([`village_ai/roi.py`](village_ai/roi.py)):**
   - Default scenario (`100k req/day`, `600 in / 250 out tokens`, `\$0.15` fast vs `\$2.50` deep per 1M tokens, `18%` cache, `8%` tool offload — verbatim from [`results/roi_sample.json`](results/roi_sample.json)):
     - Naive Always-Deep: **\$6,375.00/mo** → Batching Only: **\$3,697.50/mo** → Village Gateway: **\$1,613.38/mo**
     - Modeled savings: **\$4,761.61/mo (74.7%, \$57,139.38/yr)** vs Naive; **\$2,084.11/mo (56.4%)** vs Batching Only (**9.5×** ROI vs \$499/mo license; ~1,408.8 H100-class hrs/mo equivalent).
     - *Clearly labeled modeled estimate from caller inputs — not fabricated customer revenue.*
3. **Multi-Seed Benchmark Suite ([`village_ai/benchmark.py`](village_ai/benchmark.py)):** 3-seed `mean ± std` + plain-English comparison table.
4. **Optional PyTorch Drop-In Bridge ([`village_ai/torch_bridge.py`](village_ai/torch_bridge.py)):** Lazy-import `build_looped_block`, `build_q_exit_gate`, and `switch_load_balance_loss` (zero deps required unless `pip install "village-ai[torch]"`).
5. **Unified CLI, Installable Package & Docker:** [`village_ai/cli.py`](village_ai/cli.py), [`pyproject.toml`](pyproject.toml), [`Dockerfile`](Dockerfile) (non-root, `/healthz` healthcheck), [`docker-compose.yml`](docker-compose.yml).
6. **Honest Business Playbook:** [`docs/COMMERCIALIZATION.md`](docs/COMMERCIALIZATION.md) (what sells, pricing bands, competitive positioning vs LiteLLM / RouteLLM / vLLM, and v0.6 roadmap).

---

## Quick Start

```bash
# Run all 14 unit, numerical gradient & live HTTP integration tests (~23 s)
python3 -m unittest discover -s tests -v

# Start the OpenAI-compatible Adaptive Gateway locally (or via docker compose up)
python3 -m village_ai.cli serve --host 127.0.0.1 --port 8080

# Model your own monthly/annual inference savings
python3 -m village_ai.cli roi --requests-per-day 100000 --fast-price 0.15 --deep-price 2.50

# Plain-English comparison table (or add --run-multiseed for live 3-seed test)
python3 -m village_ai.cli compare

# Instant local queries using saved v4 checkpoints
python3 -m village_ai.cli ask "find 2 red Kashmiri apples between 165g and 195g out of 10000"
python3 -m village_ai.cli trace
```

### Proxy a Real Upstream LLM (e.g. Ollama / vLLM / SGLang)

```bash
UPSTREAM_FAST_URL="http://localhost:11434/v1/chat/completions" \
UPSTREAM_FAST_MODEL="llama3.2:3b" \
UPSTREAM_DEEP_URL="http://localhost:8000/v1/chat/completions" \
UPSTREAM_DEEP_MODEL="deepseek-r1" \
GATEWAY_API_KEY="change-me" \
TENANT_DAILY_BUDGET_USD="25" \
python3 -m village_ai.cli serve --host 0.0.0.0 --port 8080
```

Or with Docker:

```bash
docker compose up --build
```

---

## Core Library Benchmarks (from v4, [`results/last_run.json`](results/last_run.json))

- **LoopedPointerNet single-seed depth-4 trace** (`s2_d4_g(1, 1, 3, 5, 4, 0)`, true path `2 → 3 → 5 → 0 → 1`): attended `node_2 (0.497) → node_3 (0.588) → node_5 (0.654) → node_0 (0.923)` → predicted `node_1` (`conf=87.3%`).
- **Zero-Oracle Confidence Stopwatch RL** (Lap-1 confidence only): unguarded `{'high': 1, 'mid': 1, 'low': 1}` (**60.0%**, 1.0 lap) vs guarded `{'high': 2, 'mid': 3, 'low': 3}` (**94.2%**, **+34.2 pts**, 2.35 avg laps).
- **BM25 Cave Wall RAG Rescue:** **62.5% → 100.0%** (8 vague probes), plus typo fallback (`"pengun"` → `swimming_bird`, 99%).
- **5-Seed Scheduler Average (`seeds=11,29,42,73,99`, 120 jobs, SLO=6 ticks):**
  - `naive_fixed_batch`: avg lat `8.00` | p95 `12.0` | SLO misses `80.0 (max 80)` | cost `512.0`
  - `continuous_active_packing`: avg lat `1.93` | p95 `4.4` | SLO misses `0.0 (max 0)` | cost `218.4`
  - `tiered_lanes_autoscaling`: avg lat `2.12` | p95 `5.0` | SLO misses `1.6 (max 5)` | cost `193.0`
  - **`pressure_aware_autoscaling`**: avg lat **`1.98`** | p95 **`4.4`** | SLO misses **`0.0 (max 0)`** | tail steals **`27.8`** | cost **`183.4`** (**−64.2%** vs naive, **−16.0%** vs continuous)

---

## Repository Map

| Path | Role |
|---|---|
| [`village_ai/gateway.py`](village_ai/gateway.py) | OpenAI-compatible router, cache, tool offload, budgets, rate limits, Prometheus metrics |
| [`village_ai/server.py`](village_ai/server.py) | `ThreadingHTTPServer` (`/healthz`, `/metrics`, `/v1/models`, `/v1/chat/completions`, `/v1/roi`, `/v1/audit`) |
| [`village_ai/roi.py`](village_ai/roi.py) | Enterprise cost/ROI scenario modeler |
| [`village_ai/benchmark.py`](village_ai/benchmark.py) | 3-seed `mean ± std` architecture comparison & plain-English real-world mapping |
| [`village_ai/torch_bridge.py`](village_ai/torch_bridge.py) | Optional lazy-import PyTorch looped-block, Q-exit gate & Switch load-balance helpers |
| [`village_ai/cli.py`](village_ai/cli.py) | Unified `village-ai` CLI (`serve`, `roi`, `compare`, `ask`, `trace`, `bench`) |
| [`village_ai/pointer.py`](village_ai/pointer.py) | Pure-Python `LoopedPointerNet` cross-attention transformer (447 params) |
| [`village_ai/model.py`](village_ai/model.py) | Pure-Python `VillageLoopedMoE` (Pre-RMSNorm, mini-batch Switch balancing, AdamW, cosine LR) |
| [`village_ai/memory.py`](village_ai/memory.py) | Okapi BM25 Cave Wall memory with stopwords, upsert, and fuzzy typo fallback |
| [`village_ai/checklist.py`](village_ai/checklist.py) | Deterministic multi-step checklist funnel (`=`, `>=`, `<=`, `>`, `<`) |
| [`village_ai/pipeline.py`](village_ai/pipeline.py) | Word-boundary NL encoder, BM25 RAG blending, range/`all` checklist parser |
| [`village_ai/scheduler.py`](village_ai/scheduler.py) | 4-strategy continuous batching, bidirectional tail stealing, cooldown hysteresis, 5-seed runner |
| [`village_ai/tuner.py`](village_ai/tuner.py) | Zero-oracle Stopwatch RL + layout & held-out-validated scheduler autotuners |
| [`Dockerfile`](Dockerfile) / [`docker-compose.yml`](docker-compose.yml) | Non-root container deployment with `/healthz` check |
| [`docs/MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md) | Plain-English guide comparing Village AI & real 2025–2026 looped LLMs |
| [`docs/COMMERCIALIZATION.md`](docs/COMMERCIALIZATION.md) | Honest monetization playbook, pricing bands & v0.6 enterprise roadmap |

## License

MIT — see [`LICENSE`](LICENSE).
