"""Production-style Adaptive Inference Gateway (zero external dependencies).

Sits in front of ANY OpenAI-compatible LLM endpoint (vLLM, SGLang, Ollama,
OpenRouter, Gemini/OpenAI-compatible APIs) OR runs standalone with the built-in
local Village AI engines (`VillageLoopedMoE`, `CaveWallMemory`, `checklist`).

Value proposition for AI teams:
1. Deterministic Tool Offloading -> exact filter/count/range queries skip LLM tokens (0% hallucination)
2. Exact TTL Response Cache      -> repeated prompts return in <2 ms at $0 token cost
3. Complexity-Aware Lane Routing -> easy queries go to Fast/Cheap lane; hard multi-step to Deep lane
4. Per-Tenant Budget & Rate Limit-> enforces daily USD cap + sliding-window RPM with graceful downgrade
5. Observability                 -> structured JSON audit ring buffer + Prometheus `/metrics` exposition
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass, field
from typing import Any

from .memory import CaveWallMemory, build_default_cave_wall
from .model import VillageLoopedMoE, build_dataset
from .pipeline import VillagePipeline


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _normalize_cache_key(model: str, messages: list[dict[str, Any]]) -> str:
    payload = json.dumps({"model": model, "messages": messages}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class GatewayConfig:
    upstream_fast_url: str | None = None
    upstream_deep_url: str | None = None
    upstream_fast_model: str = "fast-lane"
    upstream_deep_model: str = "deep-lane"
    upstream_api_key: str | None = None
    upstream_timeout_s: float = 30.0
    fast_cost_per_1m_tokens_usd: float = 0.15
    deep_cost_per_1m_tokens_usd: float = 2.50
    cache_max_entries: int = 1024
    cache_ttl_seconds: float = 300.0
    tenant_daily_budget_usd: float = 10.0
    tenant_rate_limit_rpm: int = 120
    complexity_deep_threshold: float = 0.55
    audit_max_entries: int = 500
    gateway_api_key: str | None = None


@dataclass
class TenantState:
    spend_usd: float = 0.0
    day_bucket: int = 0
    requests: deque[float] = field(default_factory=deque)


@dataclass
class AuditRecord:
    request_id: str
    timestamp: float
    tenant: str
    lane: str
    model_used: str
    mode: str  # "tool_offload" | "cache_hit" | "local_engine" | "upstream_proxy"
    complexity_score: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    baseline_deep_cost_usd: float
    savings_usd: float
    budget_downgraded: bool
    latency_ms: float


class BudgetExceededError(RuntimeError):
    pass


class RateLimitExceededError(RuntimeError):
    pass


def score_prompt_complexity(prompt: str) -> float:
    """Fast heuristic complexity estimator in [0.0, 1.0] for lane routing (no LLM call)."""
    low = prompt.lower()
    score = 0.10
    n_words = len(prompt.split())
    if n_words >= 20:
        score += 0.18
    if n_words >= 60:
        score += 0.22
    if prompt.count("?") >= 2 or prompt.count("\n") >= 3:
        score += 0.12

    hard_cues = (
        r"\b(?:prove|derive|theorem|architect|refactor|debug|optimize|compare|"
        r"trade[- ]?offs?|multi[- ]?step|algorithm|security\s+audit|sql|traceback|"
        r"concurrent|deadlock|distributed|explain\s+why|step\s+by\s+step)\b"
    )
    hits = len(re.findall(hard_cues, low))
    score += min(0.45, hits * 0.18)

    if "```" in prompt or "def " in prompt or "class " in prompt:
        score += 0.25

    easy_cues = r"^(?:hi|hello|hey|thanks|thank\s+you|ok|yes|no|ant|eagle|oak|salmon)[\s.!?]*$"
    if re.match(easy_cues, low.strip()):
        score = min(score, 0.12)

    return round(max(0.0, min(1.0, score)), 3)


def _extract_user_prompt(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


class AdaptiveGateway:
    """Thread-safe OpenAI-compatible router with caching, tool offload, budgets, and metrics."""

    def __init__(
        self,
        config: GatewayConfig | None = None,
        pipeline: VillagePipeline | None = None,
    ) -> None:
        self.config = config if config is not None else GatewayConfig()
        if pipeline is None:
            wall: CaveWallMemory = build_default_cave_wall()
            # Prefer loading the saved v4 checkpoint if available; otherwise quick-train.
            from pathlib import Path

            ckpt = Path(__file__).resolve().parent.parent / "results" / "village_model.json"
            if ckpt.exists():
                model = VillageLoopedMoE.load_json(str(ckpt))
            else:
                train_data, _ = build_dataset(samples_per_archetype=12, noise_std=0.10, seed=7)
                model = VillageLoopedMoE(d_model=10, seed=42)
                model.fit(train_data, epochs=24, batch_size=16, lr=0.032, seed=123)
            self.pipeline = VillagePipeline(model, wall)
        else:
            self.pipeline = pipeline

        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._tenants: dict[str, TenantState] = {}
        self._audit: deque[AuditRecord] = deque(maxlen=self.config.audit_max_entries)
        self._totals: dict[str, float] = {
            "requests": 0.0,
            "cache_hits": 0.0,
            "tool_offloads": 0.0,
            "fast_lane": 0.0,
            "deep_lane": 0.0,
            "budget_downgrades": 0.0,
            "budget_blocks": 0.0,
            "rate_limits": 0.0,
            "cost_usd": 0.0,
            "baseline_deep_cost_usd": 0.0,
            "latency_ms_sum": 0.0,
        }

    def _check_rate_and_budget(self, tenant: str, now: float) -> tuple[float, bool]:
        day = int(now // 86400)
        st = self._tenants.setdefault(tenant, TenantState(day_bucket=day))
        if st.day_bucket != day:
            st.spend_usd = 0.0
            st.day_bucket = day

        cutoff = now - 60.0
        while st.requests and st.requests[0] < cutoff:
            st.requests.popleft()
        if len(st.requests) >= self.config.tenant_rate_limit_rpm:
            self._totals["rate_limits"] += 1.0
            raise RateLimitExceededError(
                f"Tenant '{tenant}' exceeded {self.config.tenant_rate_limit_rpm} req/min"
            )
        if st.spend_usd >= self.config.tenant_daily_budget_usd:
            self._totals["budget_blocks"] += 1.0
            raise BudgetExceededError(
                f"Tenant '{tenant}' reached daily budget cap (${self.config.tenant_daily_budget_usd:.2f})"
            )
        st.requests.append(now)
        remaining_ratio = 1.0 - (st.spend_usd / max(self.config.tenant_daily_budget_usd, 1e-9))
        return remaining_ratio, remaining_ratio <= 0.20

    def _cache_get(self, key: str, now: float) -> dict[str, Any] | None:
        item = self._cache.get(key)
        if item is None:
            return None
        expires_at, payload = item
        if now >= expires_at:
            del self._cache[key]
            return None
        self._cache.move_to_end(key)
        return payload

    def _cache_put(self, key: str, payload: dict[str, Any], now: float) -> None:
        if self.config.cache_max_entries <= 0 or self.config.cache_ttl_seconds <= 0:
            return
        self._cache[key] = (now + self.config.cache_ttl_seconds, payload)
        self._cache.move_to_end(key)
        while len(self._cache) > self.config.cache_max_entries:
            self._cache.popitem(last=False)

    def _call_upstream(self, url: str, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "messages": messages}
        for k in ("temperature", "max_tokens", "top_p"):
            if k in extra:
                body[k] = extra[k]
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.config.upstream_api_key:
            headers["Authorization"] = f"Bearer {self.config.upstream_api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.config.upstream_timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"Upstream HTTP {exc.code}: {detail}") from exc

    def handle_chat_completion(
        self,
        request_body: dict[str, Any],
        tenant: str = "default",
        bypass_cache: bool = False,
    ) -> dict[str, Any]:
        """Handle an OpenAI-compatible `/v1/chat/completions` payload."""
        t0 = time.perf_counter()
        now = time.time()
        messages = request_body.get("messages", [])
        if not isinstance(messages, list) or not messages:
            raise ValueError("'messages' must be a non-empty list")
        req_model = str(request_body.get("model", "village-auto"))
        prompt = _extract_user_prompt(messages)
        if not prompt.strip():
            raise ValueError("No user message content found")

        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        complexity = score_prompt_complexity(prompt)
        prompt_tokens = _estimate_tokens(prompt)
        cache_key = _normalize_cache_key(req_model, messages)

        with self._lock:
            _, near_budget = self._check_rate_and_budget(tenant, now)
            cached = None if bypass_cache else self._cache_get(cache_key, now)

        if cached is not None:
            completion_tokens = int(cached["usage"]["completion_tokens"])
            baseline_cost = ((prompt_tokens + completion_tokens) / 1_000_000.0) * self.config.deep_cost_per_1m_tokens_usd
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            resp = json.loads(json.dumps(cached))
            resp["id"] = request_id
            resp["village_meta"] = {
                "tenant": tenant,
                "lane": "cache",
                "mode": "cache_hit",
                "complexity_score": complexity,
                "estimated_cost_usd": 0.0,
                "baseline_deep_cost_usd": round(baseline_cost, 8),
                "savings_usd": round(baseline_cost, 8),
                "budget_downgraded": False,
                "latency_ms": latency_ms,
            }
            self._record(
                AuditRecord(
                    request_id=request_id, timestamp=now, tenant=tenant, lane="cache",
                    model_used="cache", mode="cache_hit", complexity_score=complexity,
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                    estimated_cost_usd=0.0, baseline_deep_cost_usd=round(baseline_cost, 8),
                    savings_usd=round(baseline_cost, 8), budget_downgraded=False, latency_ms=latency_ms,
                )
            )
            return resp

        # Route decision: respect explicit model overrides, otherwise complexity + budget guard.
        budget_downgraded = False
        if req_model == "village-fast":
            lane = "fast"
        elif req_model == "village-deep":
            lane = "deep"
        else:
            lane = "deep" if complexity >= self.config.complexity_deep_threshold else "fast"

        if lane == "deep" and near_budget:
            lane = "fast"
            budget_downgraded = True

        # Check deterministic checklist offload BEFORE calling any LLM upstream!
        local_ans = self.pipeline.ask(prompt, use_rag=True)
        if local_ans.checklist is not None:
            mode = "tool_offload"
            lane = "tool"
            model_used = "village-checklist-v4"
            content = (
                f"{local_ans.answer_text}\n"
                f"Picked: {json.dumps(local_ans.checklist.picked)}"
            )
            completion_tokens = _estimate_tokens(content)
            est_cost = 0.0
            upstream_resp = None
        else:
            upstream_url = self.config.upstream_fast_url if lane == "fast" else self.config.upstream_deep_url
            if upstream_url:
                mode = "upstream_proxy"
                model_used = self.config.upstream_fast_model if lane == "fast" else self.config.upstream_deep_model
                upstream_resp = self._call_upstream(upstream_url, model_used, messages, request_body)
                content = str(upstream_resp["choices"][0]["message"]["content"])
                usage = upstream_resp.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                completion_tokens = int(usage.get("completion_tokens", _estimate_tokens(content)))
            else:
                mode = "local_engine"
                model_used = "village-moe-fast" if lane == "fast" else "village-moe-deep"
                content = (
                    f"{local_ans.answer_text} | Cave Wall: {local_ans.cave_wall_hit} "
                    f"(bm25={local_ans.rag_score}) | Laps: {local_ans.trace.laps_used}"
                )
                completion_tokens = _estimate_tokens(content)
                upstream_resp = None

            rate = (
                self.config.fast_cost_per_1m_tokens_usd
                if lane == "fast"
                else self.config.deep_cost_per_1m_tokens_usd
            )
            est_cost = ((prompt_tokens + completion_tokens) / 1_000_000.0) * rate

        baseline_cost = ((prompt_tokens + completion_tokens) / 1_000_000.0) * self.config.deep_cost_per_1m_tokens_usd
        savings = max(0.0, baseline_cost - est_cost)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if upstream_resp is not None:
            response = upstream_resp
            response.setdefault("id", request_id)
        else:
            response = {
                "id": request_id,
                "object": "chat.completion",
                "created": int(now),
                "model": model_used,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }

        response["village_meta"] = {
            "tenant": tenant,
            "lane": lane,
            "mode": mode,
            "complexity_score": complexity,
            "estimated_cost_usd": round(est_cost, 8),
            "baseline_deep_cost_usd": round(baseline_cost, 8),
            "savings_usd": round(savings, 8),
            "budget_downgraded": budget_downgraded,
            "latency_ms": latency_ms,
        }

        if not bypass_cache:
            with self._lock:
                self._cache_put(cache_key, response, now)

        self._record(
            AuditRecord(
                request_id=request_id, timestamp=now, tenant=tenant, lane=lane,
                model_used=model_used, mode=mode, complexity_score=complexity,
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                estimated_cost_usd=round(est_cost, 8),
                baseline_deep_cost_usd=round(baseline_cost, 8),
                savings_usd=round(savings, 8),
                budget_downgraded=budget_downgraded,
                latency_ms=latency_ms,
            )
        )
        return response

    def _record(self, rec: AuditRecord) -> None:
        with self._lock:
            self._audit.append(rec)
            self._totals["requests"] += 1.0
            self._totals["cost_usd"] += rec.estimated_cost_usd
            self._totals["baseline_deep_cost_usd"] += rec.baseline_deep_cost_usd
            self._totals["latency_ms_sum"] += rec.latency_ms
            if rec.mode == "cache_hit":
                self._totals["cache_hits"] += 1.0
            elif rec.mode == "tool_offload":
                self._totals["tool_offloads"] += 1.0
            elif rec.lane == "fast":
                self._totals["fast_lane"] += 1.0
            elif rec.lane == "deep":
                self._totals["deep_lane"] += 1.0
            if rec.budget_downgraded:
                self._totals["budget_downgrades"] += 1.0
            st = self._tenants.setdefault(rec.tenant, TenantState(day_bucket=int(rec.timestamp // 86400)))
            st.spend_usd += rec.estimated_cost_usd

    def get_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = list(self._audit)[-max(1, min(limit, self.config.audit_max_entries)) :]
        return [asdict(r) for r in reversed(rows)]

    def get_metrics_snapshot(self) -> dict[str, Any]:
        with self._lock:
            reqs = self._totals["requests"]
            base = self._totals["baseline_deep_cost_usd"]
            cost = self._totals["cost_usd"]
            saved = max(0.0, base - cost)
            return {
                "requests_total": int(reqs),
                "cache_hits": int(self._totals["cache_hits"]),
                "tool_offloads": int(self._totals["tool_offloads"]),
                "fast_lane": int(self._totals["fast_lane"]),
                "deep_lane": int(self._totals["deep_lane"]),
                "budget_downgrades": int(self._totals["budget_downgrades"]),
                "budget_blocks": int(self._totals["budget_blocks"]),
                "rate_limits": int(self._totals["rate_limits"]),
                "cache_entries": len(self._cache),
                "cost_usd_total": round(cost, 6),
                "baseline_deep_cost_usd_total": round(base, 6),
                "savings_usd_total": round(saved, 6),
                "savings_pct": round((saved / base) * 100.0, 2) if base > 0 else 0.0,
                "avg_latency_ms": round(self._totals["latency_ms_sum"] / reqs, 2) if reqs > 0 else 0.0,
            }

    def prometheus_metrics(self) -> str:
        """Render Prometheus text exposition format ready for Grafana scraping."""
        m = self.get_metrics_snapshot()
        lines = [
            "# HELP village_requests_total Total requests handled by AdaptiveGateway.",
            "# TYPE village_requests_total counter",
            f"village_requests_total {m['requests_total']}",
            "# HELP village_requests_by_lane_total Requests partitioned by routing lane.",
            "# TYPE village_requests_by_lane_total counter",
            f'village_requests_by_lane_total{{lane="cache"}} {m["cache_hits"]}',
            f'village_requests_by_lane_total{{lane="tool"}} {m["tool_offloads"]}',
            f'village_requests_by_lane_total{{lane="fast"}} {m["fast_lane"]}',
            f'village_requests_by_lane_total{{lane="deep"}} {m["deep_lane"]}',
            "# HELP village_budget_events_total Budget downgrades, blocks, and rate limits.",
            "# TYPE village_budget_events_total counter",
            f'village_budget_events_total{{event="downgrade"}} {m["budget_downgrades"]}',
            f'village_budget_events_total{{event="block"}} {m["budget_blocks"]}',
            f'village_budget_events_total{{event="rate_limit"}} {m["rate_limits"]}',
            "# HELP village_cost_usd_total Modeled cumulative inference spend in USD.",
            "# TYPE village_cost_usd_total counter",
            f"village_cost_usd_total {m['cost_usd_total']}",
            "# HELP village_savings_usd_total Modeled cumulative USD saved vs always-deep.",
            "# TYPE village_savings_usd_total counter",
            f"village_savings_usd_total {m['savings_usd_total']}",
            "# HELP village_avg_latency_ms Rolling average request latency in milliseconds.",
            "# TYPE village_avg_latency_ms gauge",
            f"village_avg_latency_ms {m['avg_latency_ms']}",
        ]
        return "\n".join(lines) + "\n"
