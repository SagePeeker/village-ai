# Village AI (`v0.6.0`)

[![CI](https://github.com/SagePeeker/village-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/SagePeeker/village-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-zero%20(stdlib)-2ea44f)
![License](https://img.shields.io/badge/license-MIT-blue)

A **zero-dependency, OpenAI-compatible Adaptive Inference Gateway, Enterprise ROI Modeler, and Looped-Compute Reference Engine** — pure Python 3.11+ stdlib with Docker support, SQLite budget persistence, SSE streaming, automatic upstream failover, pluggable `$0` deterministic tools, Prometheus `/metrics`, and **19/19 passing unit, gradient & live HTTP integration tests**.

> **Honest scale check:** Village AI's built-in micro-models (447–1,505 params) are NOT replacements for ChatGPT, Claude, Gemini, GLM-5.4, or DeepSeek. The **sellable product** is the zero-dependency **Adaptive Inference Gateway** that wraps *any* real LLM endpoint (vLLM, SGLang, Ollama, OpenRouter, or compatible APIs) to cut inference bills, enforce persistent tenant budgets, offload exact math/filter queries, cache repeat traffic, and fail over gracefully.

---

## What's New in `v0.6.0` (Production Readiness)

1. **Pluggable `$0` Deterministic Tool Registry ([`village_ai/tools.py`](village_ai/tools.py)):**
   - Built-in **AST-whitelisted `safe_math` calculator** (handles percentages like `"calculate 18% of 4250"`, thousands separators like `1,000,000`, and `sqrt`/`round`/`min`/`max` — **zero `eval()`**, blocks code-injection payloads).
   - **Generic JSON Dataset Filter** (`--tools-data /path/to/records.json` / `TOOLS_DATA_PATH`) so companies plug in real tickets, orders, or SaaS exports instead of hardcoded demo apples (e.g. `"count tickets where status=open and priority>=3"`).
   - Exposed via **`GET /v1/tools`**.
2. **OpenAI SSE Streaming (`stream: true`) & Automatic Failover ([`village_ai/gateway.py`](village_ai/gateway.py), [`village_ai/server.py`](village_ai/server.py)):**
   - Emits spec-compliant `text/event-stream` (`chat.completion.chunk` + `data: [DONE]`) for OpenAI SDK clients using `stream=True` *(note: currently chunked post-response framing so caching, cost accounting, and failover remain atomic)*.
   - Deep-lane HTTP `5xx`/timeout errors retry (`UPSTREAM_RETRIES`) and **automatically fail over** to the fast lane (`failover_used: true`, Prometheus counter `village_failovers_total`).
3. **Persistent SQLite Tenant Budgets & Audit Log ([`village_ai/store.py`](village_ai/store.py)):**
   - Optional **`STATE_DB_PATH` / `--state-db`** (stdlib `sqlite3`, WAL mode) ensures daily USD budget caps and structured audit logs **survive container restarts**.
4. **Penny-Exact ROI Accounting ([`village_ai/roi.py`](village_ai/roi.py)):**
   - Line items round prior to subtraction so `naive − gateway == savings_vs_naive` exactly (`$6,375.00 − $1,613.38 = $4,761.62/mo`).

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

## Modeled Enterprise ROI (`results/roi_sample.json`)

Default scenario: `100,000 req/day`, `600 in / 250 out tokens`, `$0.15` fast vs `$2.50` deep per 1M tokens, `18%` cache, `8%` tool offload *(modeled estimate from caller inputs — not fabricated customer revenue)*:

- Naive Always-Deep: **$6,375.00/mo**
- Continuous Batching Only (`0.58×`): **$3,697.50/mo**
- Village Adaptive Gateway: **$1,613.38/mo**
- **Modeled Savings vs Naive:** **$4,761.62/mo (74.7%, $57,139.44/yr)** · **9.54×** ROI vs `$499/mo` license (~1,408.8 H100-class hrs/mo equivalent)
- **Modeled Savings vs Batching Only:** **$2,084.12/mo (56.4%)**

---

## Quick Start

```bash
# Run all 19 unit, gradient & live HTTP/SSE/SQLite integration tests (~25 s)
python3 -m unittest discover -s tests -v

# Start the OpenAI-compatible Adaptive Gateway with persistent SQLite budgets
python3 -m village_ai.cli serve --host 127.0.0.1 --port 8080 --state-db ./village_state.db

# Or attach your own JSON dataset for $0 deterministic filtering:
python3 -m village_ai.cli serve --port 8080 --state-db ./state.db --tools-data ./tickets.json

# Model your own monthly/annual inference savings
python3 -m village_ai.cli roi --requests-per-day 100000 --fast-price 0.15 --deep-price 2.50

# Plain-English comparison table (add --run-multiseed for live 3-seed test)
python3 -m village_ai.cli compare

# Instant local queries using saved checkpoints
python3 -m village_ai.cli ask "find 2 red Kashmiri apples between 165g and 195g out of 10000"
python3 -m village_ai.cli trace
```

### Proxy Real Upstream LLMs (Docker Compose)

```bash
docker compose up --build
```

Env vars supported: `UPSTREAM_FAST_URL`, `UPSTREAM_FAST_MODEL`, `UPSTREAM_DEEP_URL`, `UPSTREAM_DEEP_MODEL`, `UPSTREAM_API_KEY`, `UPSTREAM_RETRIES`, `GATEWAY_API_KEY`, `STATE_DB_PATH`, `TOOLS_DATA_PATH`, `FAST_COST_PER_1M_USD`, `DEEP_COST_PER_1M_USD`, `TENANT_DAILY_BUDGET_USD`, `TENANT_RATE_LIMIT_RPM`, `CACHE_TTL_SECONDS`, `COMPLEXITY_DEEP_THRESHOLD`.

---

## Core Endpoints

| Method & Path | Auth | Purpose |
|---|---|---|
| `GET /healthz` | Open | Liveness, version (`0.6.0`), mode, SQLite status |
| `GET /v1/models` | Bearer* | Router aliases (`village-auto`, `village-fast`, `village-deep`) |
| `GET /v1/tools` | Bearer* | Registered `$0` deterministic offload tools |
| `POST /v1/chat/completions` | Bearer* | Adaptive routing, cache, tool offload, failover, `stream: true` SSE |
| `POST /v1/roi` | Bearer* | Live ROI scenario calculator |
| `GET /v1/audit?limit=50` | Bearer* | Structured JSON audit records (SQLite-backed when enabled) |
| `GET /metrics` | Bearer* | Prometheus metrics (`village_requests_total`, `village_failovers_total`, etc.) |

*\*Auth enforced whenever `GATEWAY_API_KEY` is configured.*

---

## Core Research & Scheduler Benchmarks (`results/last_run.json`)

- **LoopedPointerNet single-seed depth-4 trace** (`s2_d4_g(1, 1, 3, 5, 4, 0)`, true path `2 → 3 → 5 → 0 → 1`): attended `node_2 (0.497) → node_3 (0.588) → node_5 (0.654) → node_0 (0.923)` → predicted `node_1` (`conf=87.3%`).
- **Zero-Oracle Confidence Stopwatch RL** (Lap-1 confidence only): unguarded `{'high': 1, 'mid': 1, 'low': 1}` (**60.0%**, 1.0 lap) vs guarded `{'high': 2, 'mid': 3, 'low': 3}` (**94.2%**, **+34.2 pts**, 2.35 avg laps).
- **BM25 Cave Wall RAG Rescue:** **62.5% → 100.0%** (8 vague probes), plus typo fallback (`"pengun"` → `swimming_bird`, 99%).
- **5-Seed Scheduler Average (`seeds=11,29,42,73,99`, 120 jobs, SLO=6 ticks):**
  - `naive_fixed_batch`: avg lat `8.00` | p95 `12.0` | SLO misses `80.0 (max 80)` | cost `512.0`
  - `continuous_active_packing`: avg lat `1.93` | p95 `4.4` | SLO misses `0.0 (max 0)` | cost `218.4`
  - `tiered_lanes_autoscaling`: avg lat `2.12` | p95 `5.0` | SLO misses `1.6 (max 5)` | cost `193.0`
  - **`pressure_aware_autoscaling`**: avg lat **`1.98`** | p95 **`4.4`** | SLO misses **`0.0 (max 0)`** | tail steals **`27.8`** | cost **`183.4`** (**−64.2%** vs naive, **−16.0%** vs continuous)

---

## Documentation

- [`docs/MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md) — Plain-English guide comparing Village AI & real 2025–2026 looped LLMs
- [`docs/COMMERCIALIZATION.md`](docs/COMMERCIALIZATION.md) — Honest monetization playbook, pricing bands & v0.7 roadmap
- [`LICENSE`](LICENSE) — MIT
