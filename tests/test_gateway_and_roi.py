"""Unit & live HTTP integration tests for AdaptiveGateway, server, ROI, benchmark, and torch bridge."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from village_ai.benchmark import REAL_WORLD_COMPARISON
from village_ai.gateway import (
    AdaptiveGateway,
    BudgetExceededError,
    GatewayConfig,
    RateLimitExceededError,
    score_prompt_complexity,
)
from village_ai.roi import ROIScenario, compute_roi, format_roi_markdown
from village_ai.server import create_server
from village_ai.torch_bridge import (
    build_looped_block,
    build_q_exit_gate,
    is_torch_available,
    switch_load_balance_loss,
)


def _http_req(url: str, method: str = "GET", payload: dict | None = None, headers: dict | None = None):
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, resp.read().decode("utf-8"), dict(resp.headers)


class TestGatewayROIAndServer(unittest.TestCase):
    def test_roi_math_and_validation(self) -> None:
        rep = compute_roi(
            ROIScenario(
                requests_per_day=100_000,
                avg_input_tokens=600,
                avg_output_tokens=250,
                fast_cost_per_1m_tokens_usd=0.15,
                deep_cost_per_1m_tokens_usd=2.50,
                cache_hit_rate=0.18,
                tool_offload_rate=0.08,
            )
        )
        self.assertEqual(rep.monthly_requests, 3_000_000)
        self.assertGreater(rep.monthly_savings_vs_naive_usd, 0.0)
        self.assertGreater(rep.monthly_savings_vs_batching_usd, 0.0)
        self.assertGreater(rep.roi_multiple_vs_license, 1.0)
        md = format_roi_markdown(rep)
        self.assertIn("Savings vs Naive", md)

        with self.assertRaises(ValueError):
            compute_roi(ROIScenario(easy_share=0.5, medium_share=0.5, hard_share=0.5))

    def test_complexity_scorer(self) -> None:
        self.assertLess(score_prompt_complexity("hi"), 0.2)
        self.assertLess(score_prompt_complexity("ant"), 0.2)
        hard = score_prompt_complexity(
            "Explain why this distributed deadlock occurs and refactor the concurrent algorithm step by step:\n```python\ndef run(): pass\n```"
        )
        self.assertGreaterEqual(hard, 0.55)

    def test_gateway_routing_cache_offload_budget_and_ratelimit(self) -> None:
        gw = AdaptiveGateway(
            GatewayConfig(
                tenant_daily_budget_usd=0.0005,
                tenant_rate_limit_rpm=20,
                cache_ttl_seconds=60.0,
            )
        )
        # 1. Deterministic checklist offload -> $0, lane="tool"
        r_tool = gw.handle_chat_completion(
            {"model": "village-auto", "messages": [{"role": "user", "content": "find 2 red Kashmiri apples between 165g and 195g out of 10000"}]},
            tenant="acme",
        )
        self.assertEqual(r_tool["village_meta"]["mode"], "tool_offload")
        self.assertEqual(r_tool["village_meta"]["estimated_cost_usd"], 0.0)

        # 2. Repeated query -> cache hit, $0, lane="cache"
        r_cache = gw.handle_chat_completion(
            {"model": "village-auto", "messages": [{"role": "user", "content": "find 2 red Kashmiri apples between 165g and 195g out of 10000"}]},
            tenant="acme",
        )
        self.assertEqual(r_cache["village_meta"]["mode"], "cache_hit")
        self.assertEqual(r_cache["village_meta"]["estimated_cost_usd"], 0.0)

        # 3. Easy prompt -> fast lane
        r_fast = gw.handle_chat_completion(
            {"model": "village-auto", "messages": [{"role": "user", "content": "ant"}]},
            tenant="acme",
        )
        self.assertEqual(r_fast["village_meta"]["lane"], "fast")

        # 4. Hard prompt -> deep lane
        r_deep = gw.handle_chat_completion(
            {"model": "village-auto", "messages": [{"role": "user", "content": "Prove this theorem and optimize the distributed algorithm step by step"}]},
            tenant="acme",
        )
        self.assertEqual(r_deep["village_meta"]["lane"], "deep")

        # 5. Prometheus & audit snapshot
        prom = gw.prometheus_metrics()
        self.assertIn("village_requests_total 4", prom)
        self.assertIn('village_requests_by_lane_total{lane="tool"} 1', prom)
        self.assertIn('village_requests_by_lane_total{lane="cache"} 1', prom)
        self.assertEqual(len(gw.get_audit(limit=10)), 4)

        # 6. Budget exhaustion -> BudgetExceededError
        gw_tight = AdaptiveGateway(GatewayConfig(tenant_daily_budget_usd=0.0000001))
        gw_tight.handle_chat_completion(
            {"model": "village-deep", "messages": [{"role": "user", "content": "Prove deadlock algorithm step by step"}]},
            tenant="broke",
        )
        with self.assertRaises(BudgetExceededError):
            gw_tight.handle_chat_completion(
                {"model": "village-deep", "messages": [{"role": "user", "content": "Another hard query"}]},
                tenant="broke",
            )

        # 7. Rate limit -> RateLimitExceededError
        gw_rl = AdaptiveGateway(GatewayConfig(tenant_rate_limit_rpm=2))
        gw_rl.handle_chat_completion({"messages": [{"role": "user", "content": "ant"}]}, tenant="spam")
        gw_rl.handle_chat_completion({"messages": [{"role": "user", "content": "eagle"}]}, tenant="spam")
        with self.assertRaises(RateLimitExceededError):
            gw_rl.handle_chat_completion({"messages": [{"role": "user", "content": "oak"}]}, tenant="spam")

    def test_live_http_server_auth_roi_and_upstream_proxy(self) -> None:
        seen_models: list[str] = []

        class MockUpstream(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_models.append(body["model"])
                reply = {
                    "id": "upstream-1",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": f"mock:{body['model']}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
                }
                raw = json.dumps(reply).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
        u_port = upstream.server_address[1]
        u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        u_thread.start()

        gw = AdaptiveGateway(
            GatewayConfig(
                upstream_fast_url=f"http://127.0.0.1:{u_port}/v1/chat/completions",
                upstream_deep_url=f"http://127.0.0.1:{u_port}/v1/chat/completions",
                upstream_fast_model="mini-fast",
                upstream_deep_model="reasoning-deep",
                gateway_api_key="test-secret-key",
            )
        )
        srv = create_server(host="127.0.0.1", port=0, gateway=gw)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

        try:
            # /healthz works unauthenticated
            code, body, _ = _http_req(f"http://127.0.0.1:{port}/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body)["mode"], "upstream_proxy")

            # Missing key -> 401
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                _http_req(f"http://127.0.0.1:{port}/v1/models")
            self.assertEqual(ctx.exception.code, 401)

            auth = {"Authorization": "Bearer test-secret-key", "X-Tenant-Id": "org-1"}
            # Easy prompt routes to mini-fast upstream
            code, body, _ = _http_req(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                method="POST",
                payload={"model": "village-auto", "messages": [{"role": "user", "content": "hi"}]},
                headers=auth,
            )
            self.assertEqual(code, 200)
            data = json.loads(body)
            self.assertEqual(data["choices"][0]["message"]["content"], "mock:mini-fast")
            self.assertEqual(data["village_meta"]["mode"], "upstream_proxy")

            # Hard prompt routes to reasoning-deep upstream
            code, body, _ = _http_req(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                method="POST",
                payload={"model": "village-auto", "messages": [{"role": "user", "content": "Debug distributed deadlock and prove correctness step by step"}]},
                headers=auth,
            )
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "mock:reasoning-deep")
            self.assertEqual(seen_models, ["mini-fast", "reasoning-deep"])

            # /v1/roi works over HTTP
            code, body, _ = _http_req(
                f"http://127.0.0.1:{port}/v1/roi",
                method="POST",
                payload={"requests_per_day": 50000, "deep_cost_per_1m_tokens_usd": 3.0},
                headers=auth,
            )
            self.assertEqual(code, 200)
            self.assertGreater(json.loads(body)["monthly_savings_vs_naive_usd"], 0.0)

            # /metrics exposes Prometheus text format
            code, metrics_txt, _ = _http_req(f"http://127.0.0.1:{port}/metrics", headers=auth)
            self.assertEqual(code, 200)
            self.assertIn("village_requests_total 2", metrics_txt)
        finally:
            srv.shutdown()
            srv.server_close()
            upstream.shutdown()
            upstream.server_close()

    def test_real_world_mapping_and_torch_bridge_lazy_import(self) -> None:
        names = {r["village_name"] for r in REAL_WORLD_COMPARISON}
        self.assertIn("looped_1block", names)
        self.assertIn("untied_3block", names)
        if not is_torch_available():
            with self.assertRaises(ImportError):
                build_looped_block(None)
            with self.assertRaises(ImportError):
                build_q_exit_gate(8)
            with self.assertRaises(ImportError):
                switch_load_balance_loss(None)


if __name__ == "__main__":
    unittest.main()
