# Commercialization Playbook: What Actually Sells

## The honest reality

Nobody buys a 447-parameter pure-Python toy neural network by itself.
**What AI companies and engineering teams *do* pay for:**

1. **Lower inference/API bills** (routing easy prompts to cheap fast models, caching repeats, offloading exact counting/filter work out of the LLM).
2. **Hard reliability & cost guardrails** (daily USD budget caps per customer/tenant, graceful downgrade to cheap model instead of outages, rate limits).
3. **Zero-drama deployment & observability** (single tiny zero-dependency container, OpenAI-compatible drop-in URL, Prometheus `/metrics` for Grafana, structured JSON audit trail).
4. **Clear ROI proof** (`village-ai roi` and `POST /v1/roi`) showing FinOps/CTOs estimated monthly savings vs license cost.

---

## Three realistic ways to monetize this repo

| Path | Who Buys It | Typical Price Band | What You Need Next |
|---|---|---|---|
| **1. Open-Core Self-Hosted Gateway** | Startups & mid-size AI SaaS spending \$5k–\$100k+/mo on LLM APIs/GPUs | \$299–\$1,499/mo per org (enterprise features: SSO, Redis shared cache, HA cluster) | Replace in-memory cache/budget store with Redis/Postgres, add OpenTelemetry + real customer case studies |
| **2. Cloud Marketplace Container / Managed Proxy** | Teams wanting 1-click AWS/GCP/Cloud Run deployment | \$0.01–\$0.05/1k routed reqs or flat monthly subscription | Publish Docker image + Terraform/Helm chart + billing metering |
| **3. Inference-Cost Consulting & Custom Tool Offloading** | E-commerce, fintech, support-bot teams paying LLMs to hallucinate counts/filters | \$3k–\$15k per engagement | Swap the sample `apple` checklist with the client's real SQL/inventory/API tool adapters |

---

## Honest competitive landscape

- **LiteLLM / OpenRouter**: huge multi-provider ecosystems with streaming, retries, and admin UIs. Village AI's edge is **zero dependencies, built-in deterministic tool offloading, BM25 grounding cache, and tiny auditable codebase** (~1,500 LOC core) — ideal for air-gapped/edge or embedded routing, though it lacks streaming SSE, Redis HA, and 100+ provider adapters today.
- **RouteLLM**: learned preference routing between strong/weak LLMs. Village AI currently uses a transparent heuristic complexity scorer — next high-value upgrade is plugging in a calibrated learned router trained on the buyer's real traffic logs.
- **vLLM / SGLang**: GPU-level continuous batching + PagedAttention engines. Village AI sits **in front of** vLLM/SGLang as an L7 cost/cache/budget gateway rather than replacing them.

---

## Shipped in `v0.6.0`–`v0.7.0`

**Shipped in `v0.6.0`:**
- ✅ OpenAI-compatible SSE framing, HTTP 5xx retry & deep → fast failover (`village_failovers_total`).
- ✅ Persistent SQLite daily tenant budgets & audit logs (`STATE_DB_PATH`).
- ✅ Pluggable `$0` deterministic `ToolRegistry` (`safe_math` AST calculator + JSON dataset loader + `GET /v1/tools`).

**Shipped in `v0.7.0`:**
- ✅ **Learned online complexity router** (`village_ai/router.py` + `POST /v1/feedback`, de-biased against word-length shortcuts, persisted in SQLite/Redis).
- ✅ **True token-by-token upstream SSE passthrough** (HTTP/1.1 chunked flush per token + real `ttft_ms` telemetry).
- ✅ **Zero-dependency Redis RESP2 shared fleet store** (`REDIS_URL`, `docker compose --profile fleet up`).
- ✅ **Real business tool adapters** (read-only parameterized SQLite adapter `--tools-sqlite` + declarative webhook API adapter `--tools-config`).
- ✅ **Replay evaluation harness & live demo CLI** (`village-ai replay`, `village-ai demo-live`).

**Remaining step to close paying customers:**
- Run `village-ai serve` + `village-ai replay --input real_logs.jsonl` against a **real live GPU/API endpoint** (Ollama, vLLM, or OpenRouter) to record a 60-second screen demo and real traffic savings report.
