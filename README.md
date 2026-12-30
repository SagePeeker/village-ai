# Village AI (`v0.7.0`)

[![CI](https://github.com/SagePeeker/village-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/SagePeeker/village-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-zero%20(stdlib)-2ea44f)
![License](https://img.shields.io/badge/license-MIT-blue)

A **zero-dependency, OpenAI-compatible Adaptive Inference Gateway, Learned Feedback Router, Replay Harness, ROI Modeler, and Looped-Compute Reference Engine** — pure Python 3.11+ stdlib with **24/24 passing unit, gradient, TCP Redis, SQL, webhook & live streaming SSE tests**.

> **Honest scale check:** Village AI's built-in micro-models (447–1,505 params) are NOT replacements for ChatGPT, Claude, Gemini, GLM-5.4, or DeepSeek. The **sellable product** is the zero-dependency **Adaptive Inference Gateway** that wraps *any* real LLM endpoint (vLLM, SGLang, Ollama, OpenRouter, or compatible APIs) to cut bills, spot tricky everyday prompts, stream live tokens, share state across server fleets, and plug straight into real SQL databases and APIs.

---

## What's New in `v0.7.0` (Fixing Every Core Weakness)

1. **Learned Online Complexity Router + `POST /v1/feedback` ([`village_ai/router.py`](village_ai/router.py)):**
   - Replaced keyword-only routing with a lightweight logistic regression router using logic, negation, causal, multi-step, code, and hashed n-gram features — **de-biased with polite long-easy and short-tricky examples** so it doesn't just guess by word count.
   - Learns continuously from real feedback (`POST /v1/feedback` with `needs_deep` or `fast_ok`) and persists weights across restarts in SQLite or Redis.
2. **True Token-by-Token SSE Passthrough & `ttft_ms` ([`village_ai/gateway.py`](village_ai/gateway.py), [`village_ai/server.py`](village_ai/server.py)):**
   - Streams upstream `data:` lines live via HTTP/1.1 `Transfer-Encoding: chunked` (flush per token — zero waiting for the whole answer!).
   - Tracks real **time-to-first-token (`ttft_ms`)**, peeks the first chunk before committing HTTP `200` headers (so 429/502 errors stay proper HTTP errors), still populates the cache, and updates daily budgets when the stream finishes.
3. **Multi-Replica Fleet Backend — Zero-Dep Redis RESP2 Client ([`village_ai/redis_store.py`](village_ai/redis_store.py)):**
   - Set `REDIS_URL=redis://host:6379/0` (or `rediss://` TLS, or `docker compose --profile fleet up`) so multiple gateway replicas share the exact same **response cache, daily tenant budgets, audit log, and learned router weights**.
4. **Real Business Tool Adapters ([`village_ai/adapters.py`](village_ai/adapters.py)):**
   - **Read-only SQLite SQL Adapter (`--tools-sqlite ./business.db`):** auto-discovers schemas, enforces `mode=ro`, validates identifiers against whitelist, executes **100% parameterized SQL** (blocks SQL injection!).
   - **Declarative Webhook API Adapter (`--tools-config ./tools.json`):** connects regex triggers straight to Stripe/Shopify/Zendesk/ERP REST endpoints with Bearer tokens loaded from env vars only (see [`examples/`](examples/)).
5. **Real-Traffic Replay Harness & 1-Command Live Demo ([`village_ai/replay.py`](village_ai/replay.py), [`village_ai/cli.py`](village_ai/cli.py)):**
   - `python3 -m village_ai.cli replay --input traffic.jsonl` evaluates Always-Deep vs Old Keyword vs Learned Router vs Full Gateway on your real traffic log (or built-in 40-prompt unseen messy-human set).
   - `python3 -m village_ai.cli demo-live --url http://127.0.0.1:8080` runs a 4-prompt live walkthrough against any running gateway.

---

## Measured Results: Unseen Messy-Human Prompt Replay ([`results/replay_eval.json`](results/replay_eval.json))

40 strictly **unseen, length-matched** prompts (`18` tricky everyday-word/short-logic prompts with **no** obvious words like `"prove"`/`"debug"`, plus `22` easy/long-polite/repeat/math prompts):

| Policy | Tricky Caught | Missed Tricky | Cache Hits | Tool Hits | Cost Saved vs Always-Deep |
|---|---:|---:|---:|---:|---:|
| `always_deep` | 18/18 (100%) | 0 | 0 | 0 | **0.0%** |
| `legacy_keyword_router` (old v0.6) | **0/18 (0%)** | **18** | 0 | 0 | 94.0% *(broke quality!)* |
| `learned_router_only` (new v0.7) | **18/18 (100%)** | **0** | 0 | 0 | **43.1%** |
| **`full_v07_gateway`** | **18/18 (100%)** | **0** | **3** | **3** | **44.0%** |

---

## Plain-English Comparison to Other AI Models

Read [`docs/MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md).

| Our Model | Simple Name | Real-World Equivalent | Size | Unseen 1–3 Hop (`3 seeds`) | Surprise 4-Hop (`3 seeds`) |
|---|---|---|---:|---:|---:|
| `dense_1pass` | **One Quick Glance** | Shallow 1-pass layer (no looping) | 447 params | 63.3% ± 1.7% | 30.8% ± 2.9% |
| `untied_3block` | **3 Separate Workers** | Classic stacked layers (GPT / Llama / Claude style) | 1,119 params (**2.5×**) | 82.0% ± 11.9% | 22.5% ± 18.9% |
| **`looped_1block`** | **1 Smart Worker Running Laps** | **Looped Transformers** (Universal Transformer, **Huginn-3.5B**, **Ouro**, **GLM-5.4**, **Inkling 2 Mini**) | **447 params (1×)** | **93.1% ± 7.7%** | **85.8% ± 18.4%** |
| **`looped_adaptive_rl`** | **Same Worker + Speedometer** | Adaptive-depth / Q-exit models (**Ouro Q-exit**, **Mixture-of-Recursions**) | 447 params + bandit | 92.5% ± 8.7% (2.90 avg laps) | **85.8% ± 18.4%** |

*Verbatim from [`results/multiseed_compare.json`](results/multiseed_compare.json) (`seeds=[11, 42, 77]`).*

---

## Modeled Enterprise ROI (`results/roi_sample.json`)

Default scenario (`100,000 req/day`, `600 in / 250 out tokens`, `$0.15` fast vs `$2.50` deep per 1M tokens, `18%` cache, `8%` tool offload — *modeled estimate from caller inputs, not fabricated customer revenue*):

- Naive Always-Deep: **$6,375.00/mo** → Batching Only: **$3,697.50/mo** → Village Gateway: **$1,613.38/mo**
- **Modeled Savings vs Naive:** **$4,761.62/mo (74.7%, $57,139.44/yr)** · **9.54×** ROI vs `$499/mo` license

---

## Quick Start

```bash
# Run all 24 unit, gradient, TCP Redis, SQL, webhook & live SSE tests (~31 s)
python3 -m unittest discover -s tests -v

# Compare Always-Deep vs Keyword vs Learned Router vs Full Gateway
python3 -m village_ai.cli replay

# Run standalone with SQLite persistence & real business tool adapters
python3 -m village_ai.cli serve --port 8080 --state-db ./state.db \
  --tools-data ./examples/sample_orders.json

# Or launch multi-replica-ready fleet with Redis (Docker Compose)
docker compose --profile fleet up --build

# Send 4 live test queries against a running gateway
python3 -m village_ai.cli demo-live --url http://127.0.0.1:8080

# Model your own monthly/annual savings
python3 -m village_ai.cli roi --requests-per-day 100000 --fast-price 0.15 --deep-price 2.50
```

### API Endpoints

| Method & Path | Auth | Purpose |
|---|---|---|
| `GET /healthz` | Open | Liveness, version (`0.7.0`), router mode, backend (`memory`/`sqlite`/`redis`) |
| `GET /v1/models` | Bearer* | `village-auto`, `village-fast`, `village-deep` |
| `GET /v1/tools` | Bearer* | Active `$0` deterministic tools (math, JSON, read-only SQL, webhooks) |
| `POST /v1/chat/completions` | Bearer* | Adaptive routing, cache, tools, failover, **live chunked SSE** (`stream: true`) |
| `POST /v1/feedback` | Bearer* | Teach the learned router online (`needs_deep` or `fast_ok`) |
| `POST /v1/roi` | Bearer* | Live ROI scenario calculator |
| `GET /v1/audit?limit=50` | Bearer* | Structured JSON audit records (includes `ttft_ms`) |
| `GET /metrics` | Bearer* | Prometheus metrics (`village_requests_total`, `village_avg_ttft_ms`, `village_failovers_total`, etc.) |

*\*Bearer auth enforced whenever `GATEWAY_API_KEY` is set.*

## Documentation & Examples

- [`docs/MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md) — Plain-English guide comparing Village AI & real 2025–2026 looped LLMs
- [`docs/COMMERCIALIZATION.md`](docs/COMMERCIALIZATION.md) — Honest monetization playbook & shipped checklist
- [`examples/sample_orders.json`](examples/sample_orders.json) · [`examples/tools_config.example.json`](examples/tools_config.example.json)
- [`LICENSE`](LICENSE) — MIT
