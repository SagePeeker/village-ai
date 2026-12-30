"""Tests for Village AI v0.7.0: learned router + feedback, live SSE passthrough, Redis RESP2 fleet store, SQLite read-only & webhook adapters, and replay harness."""

from __future__ import annotations

import json
import os
import socketserver
import sqlite3
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from village_ai.adapters import build_sqlite_readonly_tools, build_webhook_tools_from_json
from village_ai.gateway import AdaptiveGateway, GatewayConfig
from village_ai.replay import load_jsonl_prompts, run_replay_eval
from village_ai.server import create_server


def _start_mock_redis():
    """Minimal in-memory RESP2 TCP server supporting PING/GET/SET/EXPIRE/INCRBYFLOAT/LPUSH/LTRIM/LRANGE."""
    store: dict[str, str] = {}
    lists: dict[str, list[str]] = {}
    lock = threading.Lock()

    def read_resp(rfile):
        header = rfile.readline()
        if not header:
            return None
        if header.startswith(b"*"):
            n = int(header[1:].strip())
            parts = []
            for _ in range(n):
                sz = int(rfile.readline()[1:].strip())
                data = rfile.read(sz)
                rfile.read(2)
                parts.append(data.decode("utf-8"))
            return parts
        return None

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            while True:
                cmd = read_resp(self.rfile)
                if not cmd:
                    break
                op = cmd[0].upper()
                with lock:
                    if op == "PING":
                        self.wfile.write(b"+PONG\r\n")
                    elif op == "GET":
                        val = store.get(cmd[1])
                        if val is None:
                            self.wfile.write(b"$-1\r\n")
                        else:
                            b = val.encode("utf-8")
                            self.wfile.write(f"${len(b)}\r\n".encode("ascii") + b + b"\r\n")
                    elif op == "SET":
                        store[cmd[1]] = cmd[2]
                        self.wfile.write(b"+OK\r\n")
                    elif op == "EXPIRE":
                        self.wfile.write(b":1\r\n")
                    elif op == "INCRBYFLOAT":
                        cur = float(store.get(cmd[1], "0")) + float(cmd[2])
                        s = f"{cur:.10f}"
                        store[cmd[1]] = s
                        b = s.encode("utf-8")
                        self.wfile.write(f"${len(b)}\r\n".encode("ascii") + b + b"\r\n")
                    elif op == "LPUSH":
                        lists.setdefault(cmd[1], []).insert(0, cmd[2])
                        self.wfile.write(f":{len(lists[cmd[1]])}\r\n".encode("ascii"))
                    elif op == "LTRIM":
                        start, end = int(cmd[2]), int(cmd[3])
                        lists[cmd[1]] = lists.get(cmd[1], [])[start : end + 1]
                        self.wfile.write(b"+OK\r\n")
                    elif op == "LRANGE":
                        start, end = int(cmd[2]), int(cmd[3])
                        items = lists.get(cmd[1], [])[start : end + 1]
                        out = [f"*{len(items)}\r\n".encode("ascii")]
                        for it in items:
                            b = it.encode("utf-8")
                            out.append(f"${len(b)}\r\n".encode("ascii") + b + b"\r\n")
                        self.wfile.write(b"".join(out))
                    else:
                        self.wfile.write(b"-ERR unsupported\r\n")
                self.wfile.flush()

    class ThreadedTCP(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = ThreadedTCP(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, srv.server_address[1]


class TestV7Upgrades(unittest.TestCase):
    def test_learned_router_beats_keyword_router_on_unseen_messy_prompts(self) -> None:
        rep = run_replay_eval()
        by_pol = {p["policy"]: p for p in rep["policies"]}
        self.assertEqual(by_pol["legacy_keyword_router"]["hard_recall"], 0.0)
        self.assertGreaterEqual(by_pol["learned_router_only"]["hard_recall"], 0.90)
        self.assertGreater(by_pol["full_v07_gateway"]["cost_savings_pct_vs_deep"], 35.0)
        self.assertEqual(by_pol["full_v07_gateway"]["cache_hits"], 3)
        self.assertEqual(by_pol["full_v07_gateway"]["tool_hits"], 3)

    def test_feedback_endpoint_updates_router_and_persists_in_sqlite(self) -> None:
        tricky_phrase = "could you please remind me what the capital city of france is right now"
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "gw.db")
            gw1 = AdaptiveGateway(GatewayConfig(state_db_path=db))
            srv = create_server("127.0.0.1", 0, gateway=gw1)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/feedback",
                    data=json.dumps({"prompt": tricky_phrase, "fast_ok": True, "repeat": 4}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    fb = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(fb["persisted"])
                self.assertLess(fb["score_after"], fb["score_before"])
                after_score = fb["score_after"]
            finally:
                srv.shutdown()
                srv.server_close()
                gw1.close()

            # Restart gateway -> learned weight persists!
            gw2 = AdaptiveGateway(GatewayConfig(state_db_path=db))
            try:
                self.assertAlmostEqual(gw2.score_complexity(tricky_phrase), after_score, places=3)
            finally:
                gw2.close()

    def test_true_token_by_token_sse_passthrough_and_ttft(self) -> None:
        class SlowSSEUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                assert body.get("stream") is True
                for idx, token in enumerate(("Hello", " live", " world!")):
                    if idx == 2:
                        time.sleep(0.18)  # Real delay on last token so TTFT < total latency!
                    line = (
                        f"data: {json.dumps({'id': 's1', 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'content': token}}]})}\n\n"
                    ).encode("utf-8")
                    self.wfile.write(f"{len(line):x}\r\n".encode("ascii") + line + b"\r\n")
                    self.wfile.flush()
                done = b"data: [DONE]\n\n"
                self.wfile.write(f"{len(done):x}\r\n".encode("ascii") + done + b"\r\n0\r\n\r\n")
                self.wfile.flush()

        up = ThreadingHTTPServer(("127.0.0.1", 0), SlowSSEUpstream)
        t_up = threading.Thread(target=up.serve_forever, daemon=True)
        t_up.start()

        gw = AdaptiveGateway(
            GatewayConfig(upstream_fast_url=f"http://127.0.0.1:{up.server_address[1]}/v1/chat/completions")
        )
        srv = create_server("127.0.0.1", 0, gateway=gw)
        port = srv.server_address[1]
        t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
        t_srv.start()

        try:
            t0 = time.perf_counter()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "model": "village-fast",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            first_chunk_ms = None
            received = []
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    if line.startswith(b"data:"):
                        if first_chunk_ms is None:
                            first_chunk_ms = (time.perf_counter() - t0) * 1000.0
                        received.append(line.decode("utf-8"))
            total_ms = (time.perf_counter() - t0) * 1000.0
            self.assertIsNotNone(first_chunk_ms)
            # First token arrived dramatically before the delayed final token!
            self.assertLess(first_chunk_ms, total_ms - 80.0)  # type: ignore[operator]
            joined = "".join(received)
            self.assertIn("Hello", joined)
            self.assertIn("world!", joined)

            # Audit log records real stream mode + ttft_ms < latency_ms, and cache was populated!
            audit = gw.get_audit(limit=5)
            self.assertEqual(audit[0]["mode"], "upstream_stream")
            self.assertLess(audit[0]["ttft_ms"], audit[0]["latency_ms"] - 80.0)

            cached = gw.handle_chat_completion(
                {"model": "village-fast", "messages": [{"role": "user", "content": "hi"}]}
            )
            self.assertEqual(cached["village_meta"]["mode"], "cache_hit")
            self.assertEqual(cached["choices"][0]["message"]["content"], "Hello live world!")
        finally:
            srv.shutdown()
            srv.server_close()
            up.shutdown()
            up.server_close()

    def test_redis_shared_store_syncs_cache_budgets_and_audit_across_replicas(self) -> None:
        redis_srv, rport = _start_mock_redis()
        rurl = f"redis://127.0.0.1:{rport}/0"
        gw_a = AdaptiveGateway(GatewayConfig(redis_url=rurl, tenant_daily_budget_usd=5.0))
        gw_b = AdaptiveGateway(GatewayConfig(redis_url=rurl, tenant_daily_budget_usd=5.0))
        try:
            self.assertEqual(gw_a.backend_kind, "redis")
            self.assertTrue(gw_a.redis.ping())  # type: ignore[union-attr]

            # Replica A handles prompt -> Replica B gets immediate cache hit!
            r1 = gw_a.handle_chat_completion(
                {"model": "village-auto", "messages": [{"role": "user", "content": "ant"}]},
                tenant="shared-org",
            )
            self.assertEqual(r1["village_meta"]["mode"], "local_engine")
            r2 = gw_b.handle_chat_completion(
                {"model": "village-auto", "messages": [{"role": "user", "content": "ant"}]},
                tenant="shared-org",
            )
            self.assertEqual(r2["village_meta"]["mode"], "cache_hit")
            self.assertEqual(len(gw_b.get_audit(limit=10)), 2)

            # Router feedback recorded on A loads cleanly on a brand-new replica C!
            fb = gw_a.record_feedback("custom internal billing code zeta", needs_deep=True, repeat=5)
            gw_c = AdaptiveGateway(GatewayConfig(redis_url=rurl))
            try:
                self.assertAlmostEqual(
                    gw_c.score_complexity("custom internal billing code zeta"),
                    fb["score_after"],
                    places=3,
                )
            finally:
                gw_c.close()
        finally:
            gw_a.close()
            gw_b.close()
            redis_srv.shutdown()
            redis_srv.server_close()

    def test_sqlite_readonly_adapter_and_webhook_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "business.db")
            conn = sqlite3.connect(db)
            conn.execute("CREATE TABLE orders (id TEXT, status TEXT, amount INTEGER)")
            conn.executemany(
                "INSERT INTO orders VALUES (?, ?, ?)",
                [("O1", "paid", 120), ("O2", "paid", 350), ("O3", "pending", 90)],
            )
            conn.commit()
            conn.close()

            tools = build_sqlite_readonly_tools(db)
            self.assertEqual(len(tools), 1)
            hit = tools[0].handler("count orders where status=paid and amount>=100")
            self.assertIsNotNone(hit)
            self.assertIn("exact count (orders): 2", hit.content)  # type: ignore[union-attr]

            # Unknown column / injection attempt rejected cleanly
            bad = tools[0].handler("count orders where hacked=1; DROP TABLE orders--")
            self.assertIsNone(bad)

            # Live webhook adapter reading bearer secret from env var
            seen_auth = []

            class MockShop(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args):  # noqa: A002
                    return

                def do_GET(self):  # noqa: N802
                    seen_auth.append(self.headers.get("Authorization"))
                    raw = json.dumps({"order": self.path.split("/")[-1], "state": "shipped"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            shop = ThreadingHTTPServer(("127.0.0.1", 0), MockShop)
            t = threading.Thread(target=shop.serve_forever, daemon=True)
            t.start()
            os.environ["TEST_SHOP_TOKEN"] = "tok-xyz"
            cfg_path = Path(tmp) / "tools.json"
            cfg_path.write_text(
                json.dumps([
                    {
                        "name": "order_status",
                        "pattern": r"\border\s+(ORD-\d+)\b",
                        "method": "GET",
                        "url": f"http://127.0.0.1:{shop.server_address[1]}/orders/{{group1}}",
                        "auth_env": "TEST_SHOP_TOKEN",
                    }
                ]),
                encoding="utf-8",
            )
            try:
                wh = build_webhook_tools_from_json(str(cfg_path))
                whit = wh[0].handler("where is my order ORD-42")
                self.assertIsNotNone(whit)
                self.assertIn("shipped", whit.content)  # type: ignore[union-attr]
                self.assertEqual(seen_auth, ["Bearer tok-xyz"])
            finally:
                os.environ.pop("TEST_SHOP_TOKEN", None)
                shop.shutdown()
                shop.server_close()

            # JSONL replay loader sanity
            jl = Path(tmp) / "traffic.jsonl"
            jl.write_text(
                '{"prompt":"hi","fast_ok":true}\n{"prompt":"if x beats y and y beats z why","needs_deep":true}\n',
                encoding="utf-8",
            )
            loaded = load_jsonl_prompts(str(jl))
            self.assertEqual(len(loaded), 2)
            self.assertFalse(loaded[0][1])
            self.assertTrue(loaded[1][1])


if __name__ == "__main__":
    unittest.main()
