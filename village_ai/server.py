"""OpenAI-compatible HTTP server v0.7.0 wrapping AdaptiveGateway (stdlib ThreadingHTTPServer).

Endpoints:
  GET  /healthz              -> liveness, version, backend (`memory`/`sqlite`/`redis`), router mode
  GET  /v1/models            -> available router model aliases
  GET  /v1/tools             -> registered deterministic `$0` offload tools (math, JSON, SQL, webhooks)
  POST /v1/chat/completions  -> adaptive route (TRUE chunked token-by-token SSE when `stream: true`!)
  POST /v1/feedback          -> teach the learned complexity router from real fast/deep outcomes
  POST /v1/roi               -> modeled monthly/annual ROI calculation for any traffic profile
  GET  /v1/audit?limit=50    -> recent structured JSON audit records (incl. `ttft_ms`)
  GET  /metrics              -> Prometheus text metrics for Grafana / alerting
"""

from __future__ import annotations

import hmac
import json
import os
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator
from urllib.parse import parse_qs, urlparse

from .gateway import (
    AdaptiveGateway,
    BudgetExceededError,
    GatewayConfig,
    RateLimitExceededError,
)
from .roi import ROIScenario, compute_roi

MAX_BODY_BYTES = 1_048_576  # 1 MiB request cap


def config_from_env() -> GatewayConfig:
    def _opt_float(key: str, default: float) -> float:
        val = os.environ.get(key)
        return float(val) if val else default

    def _opt_int(key: str, default: int) -> int:
        val = os.environ.get(key)
        return int(val) if val else default

    return GatewayConfig(
        upstream_fast_url=os.environ.get("UPSTREAM_FAST_URL") or None,
        upstream_deep_url=os.environ.get("UPSTREAM_DEEP_URL") or None,
        upstream_fast_model=os.environ.get("UPSTREAM_FAST_MODEL", "fast-lane"),
        upstream_deep_model=os.environ.get("UPSTREAM_DEEP_MODEL", "deep-lane"),
        upstream_api_key=os.environ.get("UPSTREAM_API_KEY") or None,
        upstream_retries=_opt_int("UPSTREAM_RETRIES", 1),
        fast_cost_per_1m_tokens_usd=_opt_float("FAST_COST_PER_1M_USD", 0.15),
        deep_cost_per_1m_tokens_usd=_opt_float("DEEP_COST_PER_1M_USD", 2.50),
        cache_max_entries=_opt_int("CACHE_MAX_ENTRIES", 1024),
        cache_ttl_seconds=_opt_float("CACHE_TTL_SECONDS", 300.0),
        tenant_daily_budget_usd=_opt_float("TENANT_DAILY_BUDGET_USD", 10.0),
        tenant_rate_limit_rpm=_opt_int("TENANT_RATE_LIMIT_RPM", 120),
        router_mode=os.environ.get("ROUTER_MODE", "learned"),
        complexity_deep_threshold=_opt_float("COMPLEXITY_DEEP_THRESHOLD", 0.50),
        gateway_api_key=os.environ.get("GATEWAY_API_KEY") or None,
        state_db_path=os.environ.get("STATE_DB_PATH") or None,
        redis_url=os.environ.get("REDIS_URL") or None,
        tools_data_path=os.environ.get("TOOLS_DATA_PATH") or None,
        tools_sqlite_path=os.environ.get("TOOLS_SQLITE_PATH") or None,
        tools_config_path=os.environ.get("TOOLS_CONFIG_PATH") or None,
    )


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    gateway: AdaptiveGateway | None = None,
) -> ThreadingHTTPServer:
    gw = gateway if gateway is not None else AdaptiveGateway(config_from_env())

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8")

        def _send_chunked_sse(self, stream_iter: Iterator[bytes]) -> None:
            """True HTTP/1.1 chunked Transfer-Encoding SSE writer — flushes every token immediately."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                for chunk in stream_iter:
                    if not chunk:
                        continue
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

        def _authorized(self) -> bool:
            expected = gw.config.gateway_api_key
            if not expected:
                return True
            auth = self.headers.get("Authorization", "")
            prefix = "Bearer "
            if not auth.startswith(prefix):
                return False
            return hmac.compare_digest(auth[len(prefix) :], expected)

        def _read_json(self) -> dict[str, Any]:
            length_str = self.headers.get("Content-Length", "0")
            try:
                length = int(length_str)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header") from exc
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError(f"Request body must be between 1 and {MAX_BODY_BYTES} bytes")
            raw = self.rfile.read(length)
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("JSON body must be an object")
            return obj

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/healthz":
                mode = (
                    "upstream_proxy"
                    if (gw.config.upstream_fast_url or gw.config.upstream_deep_url)
                    else "local_engine"
                )
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "version": "0.7.0",
                        "mode": mode,
                        "router_mode": gw.config.router_mode,
                        "backend": gw.backend_kind,
                        "sqlite_persisted": gw.store is not None,
                    },
                )
                return

            if not self._authorized():
                self._send_json(401, {"error": {"message": "Unauthorized", "type": "auth_error"}})
                return

            if path == "/metrics":
                self._send_bytes(200, gw.prometheus_metrics().encode("utf-8"), "text/plain; version=0.0.4")
                return

            if path == "/v1/tools":
                self._send_json(200, {"object": "list", "data": gw.tools.list_tools()})
                return

            if path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"id": "village-auto", "object": "model", "owned_by": "village-ai"},
                            {"id": "village-fast", "object": "model", "owned_by": "village-ai"},
                            {"id": "village-deep", "object": "model", "owned_by": "village-ai"},
                        ],
                    },
                )
                return

            if path == "/v1/audit":
                qs = parse_qs(parsed.query)
                try:
                    limit = int(qs.get("limit", ["50"])[0])
                except ValueError:
                    limit = 50
                self._send_json(
                    200,
                    {
                        "metrics": gw.get_metrics_snapshot(),
                        "records": gw.get_audit(limit=limit),
                    },
                )
                return

            self._send_json(404, {"error": {"message": f"Unknown path: {path}", "type": "not_found"}})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if not self._authorized():
                self._send_json(401, {"error": {"message": "Unauthorized", "type": "auth_error"}})
                return

            if path == "/v1/feedback":
                try:
                    body = self._read_json()
                    prompt = str(body.get("prompt", ""))
                    if "needs_deep" in body:
                        needs_deep = bool(body["needs_deep"])
                    elif "fast_ok" in body:
                        needs_deep = not bool(body["fast_ok"])
                    else:
                        raise ValueError("Provide 'needs_deep' or 'fast_ok' boolean")
                    repeat = int(body.get("repeat", 2))
                    res = gw.record_feedback(prompt, needs_deep=needs_deep, repeat=repeat)
                    self._send_json(200, res)
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return

            if path == "/v1/roi":
                try:
                    body = self._read_json()
                    allowed = set(ROIScenario.__dataclass_fields__.keys())
                    kwargs = {k: v for k, v in body.items() if k in allowed}
                    report = compute_roi(ROIScenario(**kwargs))
                    self._send_json(200, asdict(report))
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return

            if path == "/v1/chat/completions":
                try:
                    body = self._read_json()
                    tenant = self.headers.get("X-Tenant-Id", "default")[:64]
                    bypass = self.headers.get("X-Village-No-Cache", "").lower() in ("1", "true", "yes")
                    if bool(body.get("stream", False)):
                        stream_iter = gw.stream_chat_completion(body, tenant=tenant, bypass_cache=bypass)
                        first_chunk = next(stream_iter, None)

                        def _chained():
                            if first_chunk is not None:
                                yield first_chunk
                            yield from stream_iter

                        self._send_chunked_sse(_chained())
                    else:
                        resp = gw.handle_chat_completion(body, tenant=tenant, bypass_cache=bypass)
                        self._send_json(200, resp)
                except RateLimitExceededError as exc:
                    self._send_json(429, {"error": {"message": str(exc), "type": "rate_limit_error"}})
                except BudgetExceededError as exc:
                    self._send_json(429, {"error": {"message": str(exc), "type": "budget_exceeded"}})
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except RuntimeError as exc:
                    self._send_json(502, {"error": {"message": str(exc), "type": "upstream_error"}})
                return

            self._send_json(404, {"error": {"message": f"Unknown path: {path}", "type": "not_found"}})

    server = ThreadingHTTPServer((host, port), Handler)
    server.gateway = gw  # type: ignore[attr-defined]
    return server
