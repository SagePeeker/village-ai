"""Production tests for v0.6.0: safe AST math, pluggable JSON tools, SQLite persistence, failover, and SSE streaming."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from village_ai.gateway import AdaptiveGateway, BudgetExceededError, GatewayConfig
from village_ai.roi import ROIScenario, compute_roi
from village_ai.server import create_server
from village_ai.tools import ToolRegistry, build_default_tool_registry, safe_math_eval


class TestV6ProductionFeatures(unittest.TestCase):
    def test_safe_math_eval_accuracy_and_injection_blocks(self) -> None:
        self.assertAlmostEqual(safe_math_eval("(1200 * 1.18) / 4"), 354.0)
        self.assertAlmostEqual(safe_math_eval("sqrt(144) + max(3, 7)"), 19.0)

        for evil in (
            "__import__('os').system('echo pwn')",
            "(1).__class__.__bases__",
            "open('/etc/passwd')",
            "9 ** 999",
            "lambda x: x",
        ):
            with self.assertRaises((ValueError, SyntaxError)):
                safe_math_eval(evil)

        gw = AdaptiveGateway()
        pct = gw.handle_chat_completion(
            {"model": "village-auto", "messages": [{"role": "user", "content": "calculate 18% of 4250"}]}
        )
        self.assertEqual(pct["village_meta"]["mode"], "tool_offload")
        self.assertEqual(pct["village_meta"]["estimated_cost_usd"], 0.0)
        self.assertIn("765", pct["choices"][0]["message"]["content"])

        arith = gw.handle_chat_completion(
            {"model": "village-auto", "messages": [{"role": "user", "content": "what is (1200 * 1.18) / 4?"}]}
        )
        self.assertEqual(arith["village_meta"]["mode"], "tool_offload")
        self.assertIn("354", arith["choices"][0]["message"]["content"])

    def test_pluggable_json_dataset_tool(self) -> None:
        records = [
            {"id": "T1", "status": "open", "priority": 4, "region": "india"},
            {"id": "T2", "status": "open", "priority": 2, "region": "us"},
            {"id": "T3", "status": "closed", "priority": 5, "region": "india"},
            {"id": "T4", "status": "open", "priority": 5, "region": "india"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            data_path = Path(tmp) / "tickets.json"
            data_path.write_text(json.dumps(records), encoding="utf-8")
            reg: ToolRegistry = build_default_tool_registry(str(data_path))
            gw = AdaptiveGateway(tools=reg)
            ans = gw.handle_chat_completion(
                {
                    "model": "village-auto",
                    "messages": [{"role": "user", "content": "count tickets where status=open and priority>=3"}],
                }
            )
            self.assertEqual(ans["village_meta"]["mode"], "tool_offload")
            self.assertEqual(ans["village_meta"]["estimated_cost_usd"], 0.0)
            self.assertIn("final_picked': 2", ans["choices"][0]["message"]["content"])

    def test_sqlite_budget_and_audit_persist_across_restarts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "state.db")
            gw1 = AdaptiveGateway(
                GatewayConfig(
                    tenant_daily_budget_usd=0.0000001,
                    state_db_path=db_path,
                )
            )
            gw1.handle_chat_completion(
                {"model": "village-deep", "messages": [{"role": "user", "content": "Prove deadlock algorithm step by step"}]},
                tenant="org-persist",
            )
            gw1.close()

            # Restart a brand-new gateway pointing at the same SQLite DB.
            gw2 = AdaptiveGateway(
                GatewayConfig(
                    tenant_daily_budget_usd=0.0000001,
                    state_db_path=db_path,
                )
            )
            try:
                audit = gw2.get_audit(limit=10)
                self.assertEqual(len(audit), 1)
                self.assertEqual(audit[0]["tenant"], "org-persist")
                with self.assertRaises(BudgetExceededError):
                    gw2.handle_chat_completion(
                        {"model": "village-deep", "messages": [{"role": "user", "content": "Second query after restart"}]},
                        tenant="org-persist",
                    )
            finally:
                gw2.close()

    def test_upstream_failover_and_live_sse_streaming_and_tools_endpoint(self) -> None:
        class FailingDeep(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"overloaded")

        class HealthyFast(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                reply = {
                    "id": "fast-fallback",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "rescued-by-fast"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                }
                raw = json.dumps(reply).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        s_deep = ThreadingHTTPServer(("127.0.0.1", 0), FailingDeep)
        s_fast = ThreadingHTTPServer(("127.0.0.1", 0), HealthyFast)
        t_deep = threading.Thread(target=s_deep.serve_forever, daemon=True)
        t_fast = threading.Thread(target=s_fast.serve_forever, daemon=True)
        t_deep.start()
        t_fast.start()

        gw = AdaptiveGateway(
            GatewayConfig(
                upstream_deep_url=f"http://127.0.0.1:{s_deep.server_address[1]}/v1/chat/completions",
                upstream_fast_url=f"http://127.0.0.1:{s_fast.server_address[1]}/v1/chat/completions",
                upstream_retries=1,
            )
        )
        srv = create_server(host="127.0.0.1", port=0, gateway=gw)
        port = srv.server_address[1]
        t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
        t_srv.start()

        try:
            # 1. GET /v1/tools lists safe_math
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/tools", timeout=5) as resp:
                tools = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(any(t["name"] == "safe_math" for t in tools["data"]))

            # 2. Deep fails with 503 -> automatic failover to fast + SSE streaming response
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "model": "village-deep",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Prove distributed consensus step by step"}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                ctype = resp.headers.get("Content-Type", "")
                raw = resp.read().decode("utf-8")
                self.assertIn("text/event-stream", ctype)
                self.assertIn("chat.completion.chunk", raw)
                self.assertIn("rescued-by-fast", raw)
                self.assertIn('"failover_used": true', raw)
                self.assertTrue(raw.rstrip().endswith("data: [DONE]"))

            # 3. Prometheus reports failover counter = 1
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as resp:
                prom = resp.read().decode("utf-8")
                self.assertIn("village_failovers_total 1", prom)
        finally:
            srv.shutdown()
            srv.server_close()
            s_deep.shutdown()
            s_deep.server_close()
            s_fast.shutdown()
            s_fast.server_close()

    def test_roi_penny_exact_arithmetic(self) -> None:
        rep = compute_roi(ROIScenario())
        self.assertAlmostEqual(rep.naive_monthly_usd - rep.village_gateway_monthly_usd, rep.monthly_savings_vs_naive_usd, places=2)
        self.assertAlmostEqual(rep.batching_only_monthly_usd - rep.village_gateway_monthly_usd, rep.monthly_savings_vs_batching_usd, places=2)


if __name__ == "__main__":
    unittest.main()
