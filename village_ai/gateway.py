"""Production Adaptive Inference Gateway v0.7.0 (zero external dependencies).

Upgrades over v0.6.0:
1. Learned Online Complexity Router (`village_ai/router.py`) + `record_feedback()`
   (catches tricky everyday-word prompts and learns from real mistakes).
2. True token-by-token upstream SSE passthrough (`stream_chat_completion()`)
   measuring real `ttft_ms` (time to first token) while preserving caching, budgets & failover.
3. Multi-replica Redis shared state (`REDIS_URL` via stdlib RESP2 socket client)
   sharing response cache, daily budgets, audit log, and learned router weights!
4. Real business tool adapters (`--tools-sqlite` read-only SQL + `--tools-config` webhooks).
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
from pathlib import Path
from typing import Any, Iterator

from .adapters import build_sqlite_readonly_tools, build_webhook_tools_from_json
from .memory import CaveWallMemory, build_default_cave_wall
from .model import VillageLoopedMoE, build_dataset
from .pipeline import VillagePipeline
from .redis_store import RedisSharedStore
from .router import LearnedComplexityRouter
from .store import SQLiteStateStore
from .tools import ToolRegistry, build_default_tool_registry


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
    upstream_retries: int = 1
    fast_cost_per_1m_tokens_usd: float = 0.15
    deep_cost_per_1m_tokens_usd: float = 2.50
    cache_max_entries: int = 1024
    cache_ttl_seconds: float = 300.0
    tenant_daily_budget_usd: float = 10.0
    tenant_rate_limit_rpm: int = 120
    router_mode: str = "learned"  # "learned" | "keyword"
    complexity_deep_threshold: float = 0.50
    audit_max_entries: int = 500
    gateway_api_key: str | None = None
    state_db_path: str | None = None
    redis_url: str | None = None
    tools_data_path: str | None = None
    tools_sqlite_path: str | None = None
    tools_config_path: str | None = None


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
    mode: str  # "tool_offload" | "cache_hit" | "local_engine" | "upstream_proxy" | "upstream_stream"
    complexity_score: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    baseline_deep_cost_usd: float
    savings_usd: float
    budget_downgraded: bool
    failover_used: bool
    latency_ms: float
    ttft_ms: float | None = None


class BudgetExceededError(RuntimeError):
    pass


class RateLimitExceededError(RuntimeError):
    pass


def score_prompt_complexity(prompt: str) -> float:
    """Legacy keyword heuristic complexity scorer (kept for replay comparisons & fallback)."""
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
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


def iter_sse_chunks(response: dict[str, Any], chunk_size: int = 24) -> Iterator[bytes]:
    """Convert an OpenAI chat.completion dict into standard SSE `chat.completion.chunk` frames."""
    req_id = response.get("id", f"chatcmpl-{uuid.uuid4().hex[:12]}")
    created = int(response.get("created", time.time()))
    model = str(response.get("model", "village-auto"))
    content = str(response["choices"][0]["message"]["content"])

    first = {
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
    }
    yield f"data: {json.dumps(first)}\n\n".encode("utf-8")

    for i in range(0, len(content), chunk_size):
        piece = content[i : i + chunk_size]
        chunk = {
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")

    final = {
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": response.get("usage"),
        "village_meta": response.get("village_meta"),
    }
    yield f"data: {json.dumps(final)}\n\n".encode("utf-8")
    yield b"data: [DONE]\n\n"


class AdaptiveGateway:
    """Thread-safe OpenAI-compatible router with learned routing, live SSE, Redis/SQLite & business tools."""

    def __init__(
        self,
        config: GatewayConfig | None = None,
        pipeline: VillagePipeline | None = None,
        tools: ToolRegistry | None = None,
        router: LearnedComplexityRouter | None = None,
    ) -> None:
        self.config = config if config is not None else GatewayConfig()
        self.tools = tools if tools is not None else build_default_tool_registry(self.config.tools_data_path)
        if tools is None:
            if self.config.tools_sqlite_path:
                for tool in build_sqlite_readonly_tools(self.config.tools_sqlite_path):
                    self.tools.register_tool(tool)
            if self.config.tools_config_path:
                for tool in build_webhook_tools_from_json(self.config.tools_config_path):
                    self.tools.register_tool(tool)

        self.redis: RedisSharedStore | None = (
            RedisSharedStore(self.config.redis_url) if self.config.redis_url else None
        )
        self.store: SQLiteStateStore | None = (
            SQLiteStateStore(self.config.state_db_path) if self.config.state_db_path else None
        )
        self.backend: Any = self.redis if self.redis is not None else self.store
        self.backend_kind = "redis" if self.redis is not None else ("sqlite" if self.store is not None else "memory")

        self.router = router if router is not None else LearnedComplexityRouter()
        if self.backend is not None and router is None:
            saved_state = self.backend.load_router_state()
            if saved_state:
                self.router.load_state(saved_state)

        if pipeline is None:
            wall: CaveWallMemory = build_default_cave_wall()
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
            "failovers": 0.0,
            "feedback_updates": 0.0,
            "cost_usd": 0.0,
            "baseline_deep_cost_usd": 0.0,
            "latency_ms_sum": 0.0,
            "ttft_ms_sum": 0.0,
            "ttft_count": 0.0,
        }

    def close(self) -> None:
        if self.store is not None:
            self.store.close()
        if self.redis is not None:
            self.redis.close()

    def score_complexity(self, prompt: str) -> float:
        if self.config.router_mode == "keyword":
            return score_prompt_complexity(prompt)
        return self.router.score(prompt)

    def record_feedback(self, prompt: str, needs_deep: bool, repeat: int = 2) -> dict[str, Any]:
        """Update the learned router from real user/evaluator feedback and persist weights."""
        if not prompt.strip():
            raise ValueError("'prompt' must be non-empty")
        before = self.router.score(prompt)
        after = self.router.update(prompt, needs_deep=needs_deep, repeat=repeat)
        with self._lock:
            self._totals["feedback_updates"] += 1.0
        if self.backend is not None:
            self.backend.save_router_state(self.router.export_state())
        return {
            "prompt_preview": prompt[:80],
            "needs_deep": needs_deep,
            "score_before": before,
            "score_after": after,
            "feedback_updates_total": self.router.feedback_updates,
            "persisted": self.backend is not None,
        }

    def _get_or_load_tenant(self, tenant: str, day: int) -> TenantState:
        st = self._tenants.get(tenant)
        if st is None or st.day_bucket != day:
            persisted = self.backend.get_tenant_spend(tenant, day) if self.backend is not None else 0.0
            st = TenantState(spend_usd=persisted, day_bucket=day)
            self._tenants[tenant] = st
        elif self.redis is not None:
            # Always read fresh cross-replica spend from Redis!
            st.spend_usd = self.redis.get_tenant_spend(tenant, day)
        return st

    def _check_rate_and_budget(self, tenant: str, now: float) -> tuple[float, bool]:
        day = int(now // 86400)
        st = self._get_or_load_tenant(tenant, day)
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
        if self.redis is not None:
            return self.redis.cache_get(key)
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
        if self.redis is not None:
            self.redis.cache_set(key, payload, self.config.cache_ttl_seconds)
            return
        self._cache[key] = (now + self.config.cache_ttl_seconds, payload)
        self._cache.move_to_end(key)
        while len(self._cache) > self.config.cache_max_entries:
            self._cache.popitem(last=False)

    def _build_upstream_req(
        self,
        url: str,
        model: str,
        messages: list[dict[str, Any]],
        extra: dict[str, Any],
        stream: bool = False,
    ) -> urllib.request.Request:
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": stream}
        for k in ("temperature", "max_tokens", "top_p"):
            if k in extra:
                body[k] = extra[k]
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.config.upstream_api_key:
            headers["Authorization"] = f"Bearer {self.config.upstream_api_key}"
        return urllib.request.Request(url, data=data, headers=headers, method="POST")

    def _call_upstream_once(
        self,
        url: str,
        model: str,
        messages: list[dict[str, Any]],
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        req = self._build_upstream_req(url, model, messages, extra, stream=False)
        with urllib.request.urlopen(req, timeout=self.config.upstream_timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _call_upstream_with_failover(
        self,
        primary_lane: str,
        messages: list[dict[str, Any]],
        extra: dict[str, Any],
    ) -> tuple[dict[str, Any], str, str, bool]:
        primary_url = self.config.upstream_fast_url if primary_lane == "fast" else self.config.upstream_deep_url
        primary_model = self.config.upstream_fast_model if primary_lane == "fast" else self.config.upstream_deep_model
        fallback_lane = "fast" if primary_lane == "deep" else "deep"
        fallback_url = self.config.upstream_fast_url if fallback_lane == "fast" else self.config.upstream_deep_url
        fallback_model = self.config.upstream_fast_model if fallback_lane == "fast" else self.config.upstream_deep_model

        last_exc: Exception | None = None
        if primary_url:
            for _ in range(max(1, self.config.upstream_retries + 1)):
                try:
                    resp = self._call_upstream_once(primary_url, primary_model, messages, extra)
                    return resp, primary_lane, primary_model, False
                except urllib.error.HTTPError as exc:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                    last_exc = RuntimeError(f"Upstream HTTP {exc.code}: {detail}")
                    if exc.code < 500:
                        break
                except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                    last_exc = exc

        if fallback_url and (fallback_url != primary_url or fallback_model != primary_model):
            try:
                resp = self._call_upstream_once(fallback_url, fallback_model, messages, extra)
                return resp, fallback_lane, fallback_model, True
            except Exception as exc:  # noqa: BLE001
                last_exc = exc

        raise RuntimeError(f"Upstream call failed: {last_exc}") from last_exc

    def _resolve_lane(self, req_model: str, complexity: float, near_budget: bool) -> tuple[str, bool]:
        if req_model == "village-fast":
            lane = "fast"
        elif req_model == "village-deep":
            lane = "deep"
        else:
            lane = "deep" if complexity >= self.config.complexity_deep_threshold else "fast"
        downgraded = False
        if lane == "deep" and near_budget:
            lane = "fast"
            downgraded = True
        return lane, downgraded

    def stream_chat_completion(
        self,
        request_body: dict[str, Any],
        tenant: str = "default",
        bypass_cache: bool = False,
    ) -> Iterator[bytes]:
        """True token-by-token SSE passthrough for upstreams + instant SSE for cache/tools/local."""
        t0 = time.perf_counter()
        now = time.time()
        messages = request_body.get("messages", [])
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            raise ValueError("'messages' must be a non-empty list of objects")
        req_model = str(request_body.get("model", "village-auto"))
        prompt = _extract_user_prompt(messages)
        if not prompt.strip():
            raise ValueError("No user message content found")

        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        complexity = self.score_complexity(prompt)
        prompt_tokens = _estimate_tokens(prompt)
        cache_key = _normalize_cache_key(req_model, messages)

        # Pre-check auth/rate/budget & cache BEFORE emitting first byte so errors stay proper HTTP 429!
        with self._lock:
            _, near_budget = self._check_rate_and_budget(tenant, now)
            cached = None if bypass_cache else self._cache_get(cache_key, now)

        has_upstream = bool(self.config.upstream_fast_url or self.config.upstream_deep_url)
        tool_hit = None if cached is not None else self.tools.match(prompt)
        local_ans = None if (cached is not None or tool_hit is not None or has_upstream) else self.pipeline.ask(prompt, use_rag=True)

        # If served by cache, deterministic tool, or local engine -> fast chunked SSE directly.
        if cached is not None or tool_hit is not None or not has_upstream or (local_ans is not None and local_ans.checklist is not None):
            resp = self.handle_chat_completion(request_body, tenant=tenant, bypass_cache=bypass_cache, _skip_limit=True)
            yield from iter_sse_chunks(resp)
            return

        # Check demo apple checklist offload even when upstream IS configured.
        if "apple" in prompt.lower():
            maybe_ans = self.pipeline.ask(prompt, use_rag=True)
            if maybe_ans.checklist is not None:
                resp = self.handle_chat_completion(request_body, tenant=tenant, bypass_cache=bypass_cache, _skip_limit=True)
                yield from iter_sse_chunks(resp)
                return

        primary_lane, budget_downgraded = self._resolve_lane(req_model, complexity, near_budget)
        attempts: list[tuple[str, str, str, bool]] = []
        p_url = self.config.upstream_fast_url if primary_lane == "fast" else self.config.upstream_deep_url
        p_mod = self.config.upstream_fast_model if primary_lane == "fast" else self.config.upstream_deep_model
        if p_url:
            for _ in range(max(1, self.config.upstream_retries + 1)):
                attempts.append((primary_lane, p_url, p_mod, False))
        f_lane = "fast" if primary_lane == "deep" else "deep"
        f_url = self.config.upstream_fast_url if f_lane == "fast" else self.config.upstream_deep_url
        f_mod = self.config.upstream_fast_model if f_lane == "fast" else self.config.upstream_deep_model
        if f_url and (f_url != p_url or f_mod != p_mod):
            attempts.append((f_lane, f_url, f_mod, True))

        # Open upstream connection synchronously so failover happens BEFORE sending headers/chunks.
        resp_obj = None
        chosen_lane = primary_lane
        chosen_model = p_mod
        failover_used = False
        last_exc: Exception | None = None
        for cand_lane, cand_url, cand_mod, is_fb in attempts:
            try:
                req = self._build_upstream_req(cand_url, cand_mod, messages, request_body, stream=True)
                resp_obj = urllib.request.urlopen(req, timeout=self.config.upstream_timeout_s)
                chosen_lane, chosen_model, failover_used = cand_lane, cand_mod, is_fb
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc

        if resp_obj is None:
            raise RuntimeError(f"Upstream streaming failed: {last_exc}") from last_exc

        ttft_ms: float | None = None
        assembled_parts: list[str] = []
        try:
            ctype = (resp_obj.headers.get("Content-Type") or "").lower()
            if "text/event-stream" in ctype:
                while True:
                    raw_line = resp_obj.readline()
                    if not raw_line:
                        break
                    if ttft_ms is None and raw_line.startswith(b"data:"):
                        ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    if raw_line.startswith(b"data:") and not raw_line.strip().endswith(b"[DONE]"):
                        try:
                            chunk_obj = json.loads(raw_line[5:].decode("utf-8").strip())
                            delta = chunk_obj.get("choices", [{}])[0].get("delta", {})
                            if "content" in delta and delta["content"]:
                                assembled_parts.append(str(delta["content"]))
                        except Exception:  # noqa: BLE001
                            pass
                    yield raw_line
            else:
                data_obj = json.loads(resp_obj.read().decode("utf-8"))
                ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                content_txt = str(data_obj["choices"][0]["message"]["content"])
                assembled_parts.append(content_txt)
                usage = data_obj.get("usage") or {}
                c_tok = int(usage.get("completion_tokens", _estimate_tokens(content_txt)))
                p_tok = int(usage.get("prompt_tokens", prompt_tokens))
                rate_tmp = (
                    self.config.fast_cost_per_1m_tokens_usd
                    if chosen_lane == "fast"
                    else self.config.deep_cost_per_1m_tokens_usd
                )
                est_tmp = ((p_tok + c_tok) / 1_000_000.0) * rate_tmp
                base_tmp = ((p_tok + c_tok) / 1_000_000.0) * self.config.deep_cost_per_1m_tokens_usd
                data_obj["village_meta"] = {
                    "tenant": tenant,
                    "lane": chosen_lane,
                    "mode": "upstream_stream",
                    "router_mode": self.config.router_mode,
                    "complexity_score": complexity,
                    "estimated_cost_usd": round(est_tmp, 8),
                    "baseline_deep_cost_usd": round(base_tmp, 8),
                    "savings_usd": round(max(0.0, base_tmp - est_tmp), 8),
                    "budget_downgraded": budget_downgraded,
                    "failover_used": failover_used,
                    "latency_ms": ttft_ms,
                    "ttft_ms": ttft_ms,
                }
                yield from iter_sse_chunks(data_obj)
        finally:
            resp_obj.close()

        full_text = "".join(assembled_parts)
        completion_tokens = _estimate_tokens(full_text)
        rate = (
            self.config.fast_cost_per_1m_tokens_usd
            if chosen_lane == "fast"
            else self.config.deep_cost_per_1m_tokens_usd
        )
        est_cost = ((prompt_tokens + completion_tokens) / 1_000_000.0) * rate
        baseline_cost = ((prompt_tokens + completion_tokens) / 1_000_000.0) * self.config.deep_cost_per_1m_tokens_usd
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if not bypass_cache and full_text:
            cached_obj = {
                "id": request_id,
                "object": "chat.completion",
                "created": int(now),
                "model": chosen_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": full_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
            with self._lock:
                self._cache_put(cache_key, cached_obj, now)

        self._record(
            AuditRecord(
                request_id=request_id, timestamp=now, tenant=tenant, lane=chosen_lane,
                model_used=chosen_model, mode="upstream_stream", complexity_score=complexity,
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                estimated_cost_usd=round(est_cost, 8),
                baseline_deep_cost_usd=round(baseline_cost, 8),
                savings_usd=round(max(0.0, baseline_cost - est_cost), 8),
                budget_downgraded=budget_downgraded,
                failover_used=failover_used,
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
            )
        )

    def handle_chat_completion(
        self,
        request_body: dict[str, Any],
        tenant: str = "default",
        bypass_cache: bool = False,
        _skip_limit: bool = False,
    ) -> dict[str, Any]:
        """Handle a non-streaming OpenAI-compatible `/v1/chat/completions` payload."""
        t0 = time.perf_counter()
        now = time.time()
        messages = request_body.get("messages", [])
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            raise ValueError("'messages' must be a non-empty list of objects")
        req_model = str(request_body.get("model", "village-auto"))
        prompt = _extract_user_prompt(messages)
        if not prompt.strip():
            raise ValueError("No user message content found")

        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        complexity = self.score_complexity(prompt)
        prompt_tokens = _estimate_tokens(prompt)
        cache_key = _normalize_cache_key(req_model, messages)

        with self._lock:
            if _skip_limit:
                day = int(now // 86400)
                st = self._get_or_load_tenant(tenant, day)
                near_budget = (1.0 - st.spend_usd / max(self.config.tenant_daily_budget_usd, 1e-9)) <= 0.20
            else:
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
                "router_mode": self.config.router_mode,
                "complexity_score": complexity,
                "estimated_cost_usd": 0.0,
                "baseline_deep_cost_usd": round(baseline_cost, 8),
                "savings_usd": round(baseline_cost, 8),
                "budget_downgraded": False,
                "failover_used": False,
                "latency_ms": latency_ms,
                "ttft_ms": latency_ms,
            }
            self._record(
                AuditRecord(
                    request_id=request_id, timestamp=now, tenant=tenant, lane="cache",
                    model_used="cache", mode="cache_hit", complexity_score=complexity,
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                    estimated_cost_usd=0.0, baseline_deep_cost_usd=round(baseline_cost, 8),
                    savings_usd=round(baseline_cost, 8), budget_downgraded=False,
                    failover_used=False, latency_ms=latency_ms, ttft_ms=latency_ms,
                )
            )
            return resp

        lane, budget_downgraded = self._resolve_lane(req_model, complexity, near_budget)
        failover_used = False
        upstream_resp: dict[str, Any] | None = None

        tool_hit = self.tools.match(prompt)
        if tool_hit is not None:
            mode = "tool_offload"
            lane = "tool"
            model_used = f"village-tool:{tool_hit.tool_name}"
            content = tool_hit.content
            completion_tokens = _estimate_tokens(content)
            est_cost = 0.0
        else:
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
            else:
                has_upstream = bool(self.config.upstream_fast_url or self.config.upstream_deep_url)
                if has_upstream:
                    upstream_resp, lane, model_used, failover_used = self._call_upstream_with_failover(
                        lane, messages, request_body
                    )
                    mode = "upstream_proxy"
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
            "router_mode": self.config.router_mode,
            "complexity_score": complexity,
            "estimated_cost_usd": round(est_cost, 8),
            "baseline_deep_cost_usd": round(baseline_cost, 8),
            "savings_usd": round(savings, 8),
            "budget_downgraded": budget_downgraded,
            "failover_used": failover_used,
            "latency_ms": latency_ms,
            "ttft_ms": latency_ms,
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
                failover_used=failover_used,
                latency_ms=latency_ms,
                ttft_ms=latency_ms,
            )
        )
        return response

    def _record(self, rec: AuditRecord) -> None:
        day = int(rec.timestamp // 86400)
        with self._lock:
            self._audit.append(rec)
            self._totals["requests"] += 1.0
            self._totals["cost_usd"] += rec.estimated_cost_usd
            self._totals["baseline_deep_cost_usd"] += rec.baseline_deep_cost_usd
            self._totals["latency_ms_sum"] += rec.latency_ms
            if rec.ttft_ms is not None:
                self._totals["ttft_ms_sum"] += rec.ttft_ms
                self._totals["ttft_count"] += 1.0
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
            if rec.failover_used:
                self._totals["failovers"] += 1.0
            st = self._get_or_load_tenant(rec.tenant, day)
            st.spend_usd += rec.estimated_cost_usd

        if self.backend is not None:
            self.backend.add_tenant_spend(rec.tenant, day, rec.estimated_cost_usd)
            self.backend.append_audit(asdict(rec))

    def get_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        if self.backend is not None:
            return self.backend.recent_audit(limit=limit)
        with self._lock:
            rows = list(self._audit)[-max(1, min(limit, self.config.audit_max_entries)) :]
        return [asdict(r) for r in reversed(rows)]

    def get_metrics_snapshot(self) -> dict[str, Any]:
        with self._lock:
            reqs = self._totals["requests"]
            base = self._totals["baseline_deep_cost_usd"]
            cost = self._totals["cost_usd"]
            saved = max(0.0, base - cost)
            ttft_n = self._totals["ttft_count"]
            return {
                "requests_total": int(reqs),
                "cache_hits": int(self._totals["cache_hits"]),
                "tool_offloads": int(self._totals["tool_offloads"]),
                "fast_lane": int(self._totals["fast_lane"]),
                "deep_lane": int(self._totals["deep_lane"]),
                "budget_downgrades": int(self._totals["budget_downgrades"]),
                "budget_blocks": int(self._totals["budget_blocks"]),
                "rate_limits": int(self._totals["rate_limits"]),
                "failovers": int(self._totals["failovers"]),
                "feedback_updates": int(self._totals["feedback_updates"]),
                "cache_entries": len(self._cache),
                "cost_usd_total": round(cost, 6),
                "baseline_deep_cost_usd_total": round(base, 6),
                "savings_usd_total": round(saved, 6),
                "savings_pct": round((saved / base) * 100.0, 2) if base > 0 else 0.0,
                "avg_latency_ms": round(self._totals["latency_ms_sum"] / reqs, 2) if reqs > 0 else 0.0,
                "avg_ttft_ms": round(self._totals["ttft_ms_sum"] / ttft_n, 2) if ttft_n > 0 else 0.0,
                "router_mode": self.config.router_mode,
                "backend": self.backend_kind,
                "sqlite_persisted": self.store is not None,
            }

    def prometheus_metrics(self) -> str:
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
            "# HELP village_failovers_total Upstream failover events between deep and fast lanes.",
            "# TYPE village_failovers_total counter",
            f"village_failovers_total {m['failovers']}",
            "# HELP village_feedback_updates_total Online learned-router feedback updates.",
            "# TYPE village_feedback_updates_total counter",
            f"village_feedback_updates_total {m['feedback_updates']}",
            "# HELP village_cost_usd_total Modeled cumulative inference spend in USD.",
            "# TYPE village_cost_usd_total counter",
            f"village_cost_usd_total {m['cost_usd_total']}",
            "# HELP village_savings_usd_total Modeled cumulative USD saved vs always-deep.",
            "# TYPE village_savings_usd_total counter",
            f"village_savings_usd_total {m['savings_usd_total']}",
            "# HELP village_avg_latency_ms Rolling average request latency in milliseconds.",
            "# TYPE village_avg_latency_ms gauge",
            f"village_avg_latency_ms {m['avg_latency_ms']}",
            "# HELP village_avg_ttft_ms Rolling average time-to-first-token in milliseconds.",
            "# TYPE village_avg_ttft_ms gauge",
            f"village_avg_ttft_ms {m['avg_ttft_ms']}",
        ]
        return "\n".join(lines) + "\n"
