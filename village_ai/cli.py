"""Unified `village-ai` CLI for serving, ROI modeling, querying, and benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from .benchmark import REAL_WORLD_COMPARISON, run_multiseed_pointer_benchmark
from .roi import ROIScenario, compute_roi, format_roi_markdown
from .server import create_server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="village-ai",
        description="Village AI v0.6.0 — Adaptive Inference Gateway, ROI Modeler & Looped-Compute Suite",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start OpenAI-compatible AdaptiveGateway HTTP server")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 in Docker)")
    p_serve.add_argument("--port", type=int, default=8080, help="Listen port")
    p_serve.add_argument("--state-db", default=None, help="Optional SQLite path for persistent budgets & audit log")
    p_serve.add_argument("--tools-data", default=None, help="Optional JSON list path for deterministic filter tool")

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
        import os

        if args.state_db:
            os.environ["STATE_DB_PATH"] = args.state_db
        if args.tools_data:
            os.environ["TOOLS_DATA_PATH"] = args.tools_data
        server = create_server(host=args.host, port=args.port)
        gw = server.gateway  # type: ignore[attr-defined]
        mode = "upstream_proxy" if (gw.config.upstream_fast_url or gw.config.upstream_deep_url) else "local_engine"
        print(
            f"Village AI Gateway v0.6.0 listening on http://{args.host}:{args.port} "
            f"(mode={mode}, sqlite={'on' if gw.store else 'off'}, tools={len(gw.tools.list_tools())})",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down cleanly.")
            gw.close()
            server.server_close()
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
