"""Unified `village-ai` CLI v0.7.0 — serve, replay, demo-live, roi, compare, ask, trace, bench."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from dataclasses import asdict

from .benchmark import REAL_WORLD_COMPARISON, run_multiseed_pointer_benchmark
from .replay import format_replay_markdown, load_jsonl_prompts, run_replay_eval
from .roi import ROIScenario, compute_roi, format_roi_markdown
from .server import create_server


def _run_live_demo(base_url: str, api_key: str | None) -> None:
    """Send 4 representative requests against a running Village AI Gateway & print plain-English results."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    headers = {"Content-Type": "application/json", "X-Tenant-Id": "demo"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    probes = [
        ("Easy greeting", "hi there"),
        ("Exact math ($0 tool)", "calculate 18% of 4250"),
        ("Tricky everyday logic", "my checkout works when one person buys yet loses the discount when two click at once"),
        ("Repeat greeting ($0 cache)", "hi there"),
    ]
    print(f"=== Live Demo against {url} ===")
    for label, prompt in probes:
        req = urllib.request.Request(
            url,
            data=json.dumps({"model": "village-auto", "messages": [{"role": "user", "content": prompt}]}).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        meta = obj.get("village_meta", {})
        reply = str(obj["choices"][0]["message"]["content"]).replace("\n", " ")[:90]
        print(
            f"  [{label}] lane={meta.get('lane')} | mode={meta.get('mode')} | "
            f"score={meta.get('complexity_score')} | cost=${meta.get('estimated_cost_usd')} | "
            f"{meta.get('latency_ms')} ms | reply={reply!r}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="village-ai",
        description="Village AI v0.7.0 — Adaptive Inference Gateway, Learned Router, Replay & Looped-Compute Suite",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start OpenAI-compatible AdaptiveGateway HTTP server")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 in Docker)")
    p_serve.add_argument("--port", type=int, default=8080, help="Listen port")
    p_serve.add_argument("--state-db", default=None, help="Optional SQLite path for persistent budgets & audit")
    p_serve.add_argument("--redis-url", default=None, help="Optional redis:// or rediss:// URL for multi-replica state")
    p_serve.add_argument("--tools-data", default=None, help="Optional JSON list path for deterministic filter tool")
    p_serve.add_argument("--tools-sqlite", default=None, help="Optional read-only SQLite DB path for safe SQL tools")
    p_serve.add_argument("--tools-config", default=None, help="Optional JSON webhook config path for live API tools")
    p_serve.add_argument("--router-mode", choices=("learned", "keyword"), default=None)

    p_replay = sub.add_parser("replay", help="Compare Always-Deep, Keyword, Learned Router & Full Gateway on unseen prompts")
    p_replay.add_argument("--input", default=None, help="Optional JSONL log ({prompt, needs_deep} or {prompt, fast_ok})")
    p_replay.add_argument("--json", action="store_true", help="Output JSON instead of Markdown")

    p_live = sub.add_parser("demo-live", help="Send 4 demo queries to a running Village AI Gateway (or real upstream)")
    p_live.add_argument("--url", default="http://127.0.0.1:8080", help="Gateway base URL")
    p_live.add_argument("--api-key", default=None, help="Optional GATEWAY_API_KEY bearer token")

    p_roi = sub.add_parser("roi", help="Compute modeled monthly/annual inference cost savings")
    p_roi.add_argument("--requests-per-day", type=int, default=100_000)
    p_roi.add_argument("--fast-price", type=float, default=0.15, help="USD per 1M tokens (fast model)")
    p_roi.add_argument("--deep-price", type=float, default=2.50, help="USD per 1M tokens (deep model)")
    p_roi.add_argument("--cache-hit-rate", type=float, default=0.18)
    p_roi.add_argument("--tool-offload-rate", type=float, default=0.08)
    p_roi.add_argument("--license-monthly", type=float, default=499.0)
    p_roi.add_argument("--json", action="store_true", help="Output JSON instead of Markdown")

    p_cmp = sub.add_parser("compare", help="Show plain-English comparison to real-world AI models")
    p_cmp.add_argument("--run-multiseed", action="store_true", help="Run 3-seed pointer benchmark (~40 s)")
    p_cmp.add_argument("--json", action="store_true", help="Output JSON")

    p_ask = sub.add_parser("ask", help="Delegate natural-language prompt to demo.py")
    p_ask.add_argument("prompt", type=str)

    sub.add_parser("trace", help="Show instant LoopedPointerNet depth-3 & OOD depth-4 traces")
    sub.add_parser("bench", help="Run full benchmark suite (demo.py)")

    args = parser.parse_args(argv)

    if args.command == "serve":
        env_map = {
            "STATE_DB_PATH": args.state_db,
            "REDIS_URL": args.redis_url,
            "TOOLS_DATA_PATH": args.tools_data,
            "TOOLS_SQLITE_PATH": args.tools_sqlite,
            "TOOLS_CONFIG_PATH": args.tools_config,
            "ROUTER_MODE": args.router_mode,
        }
        for key, val in env_map.items():
            if val:
                os.environ[key] = val
        server = create_server(host=args.host, port=args.port)
        gw = server.gateway  # type: ignore[attr-defined]
        mode = "upstream_proxy" if (gw.config.upstream_fast_url or gw.config.upstream_deep_url) else "local_engine"
        print(
            f"Village AI Gateway v0.7.0 listening on http://{args.host}:{args.port} "
            f"(mode={mode}, router={gw.config.router_mode}, backend={gw.backend_kind}, tools={len(gw.tools.list_tools())})",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down cleanly.")
            gw.close()
            server.server_close()
        return

    if args.command == "replay":
        ds = load_jsonl_prompts(args.input) if args.input else None
        rep = run_replay_eval(dataset=ds)
        print(json.dumps(rep, indent=2) if args.json else format_replay_markdown(rep))
        return

    if args.command == "demo-live":
        _run_live_demo(args.url, args.api_key or os.environ.get("GATEWAY_API_KEY"))
        return

    if args.command == "roi":
        report = compute_roi(
            ROIScenario(
                requests_per_day=args.requests_per_day,
                fast_cost_per_1m_tokens_usd=args.fast_price,
                deep_cost_per_1m_tokens_usd=args.deep_price,
                cache_hit_rate=args.cache_hit_rate,
                tool_offload_rate=args.tool_offload_rate,
                gateway_license_monthly_usd=args.license_monthly,
            )
        )
        print(json.dumps(asdict(report), indent=2) if args.json else format_roi_markdown(report))
        return

    if args.command == "compare":
        if args.run_multiseed:
            res = run_multiseed_pointer_benchmark()
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(f"=== 3-Seed Architecture Comparison (seeds={res['seeds']}) ===")
                for name, stats in res["models"].items():
                    print(
                        f"  {name:20s} | params={stats['params']:4d} | "
                        f"acc={stats['acc_mean']:.1%} ± {stats['acc_std']:.1%} | "
                        f"OOD_d4={stats['ood4_mean']:.1%} ± {stats['ood4_std']:.1%} | "
                        f"laps={stats['avg_laps_mean']:.2f}"
                    )
            return
        if args.json:
            print(json.dumps(REAL_WORLD_COMPARISON, indent=2))
        else:
            for row in REAL_WORLD_COMPARISON:
                print(f"- {row['village_name']} ({row['plain_english']}): {row['real_world_family']}")
                print(f"    Best at: {row['strength']} | Limit: {row['weakness']}")
        return

    import demo

    if args.command == "ask":
        sys.argv = ["demo.py", "--ask", args.prompt]
        demo.main()
    elif args.command == "trace":
        sys.argv = ["demo.py", "--trace-pointer"]
        demo.main()
    elif args.command == "bench":
        sys.argv = ["demo.py"]
        demo.main()


if __name__ == "__main__":
    main()
