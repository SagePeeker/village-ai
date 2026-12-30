"""Real Business Tool Adapters (`village_ai/adapters.py`) — zero external dependencies.

Connects Village AI's `$0` deterministic offload layer to real company data:
1. `SQLiteTableAdapter` -> Read-only (`mode=ro`) parameterized queries over any SQLite DB
   (auto-discovers tables/columns, whitelists identifiers, zero raw SQL from users).
2. `WebhookToolAdapter` -> Declarative JSON config linking regex triggers to live REST APIs
   (Stripe/Shopify/Zendesk/internal services) with Bearer token loaded from env var only.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .tools import RegisteredTool, ToolHit

_CLAUSE_RE = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*(>=|<=|>|<|=)\s*([^\s,]+)")
_PICK_RE = re.compile(r"\b(?:find|list|show|get)\s+(\d+)\b", re.IGNORECASE)
_OPS_SQL = {"=": "=", ">=": ">=", "<=": "<=", ">": ">", "<": "<"}


def _discover_sqlite_schema(db_path: str) -> dict[str, list[str]]:
    abs_path = Path(db_path).resolve()
    uri = f"file:{urllib.parse.quote(str(abs_path))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        schema: dict[str, list[str]] = {}
        for tbl in tables:
            cols = [row[1] for row in conn.execute(f'PRAGMA table_info("{tbl}")').fetchall()]
            if cols:
                schema[tbl] = cols
        return schema
    finally:
        conn.close()


def build_sqlite_readonly_tools(db_path: str) -> list[RegisteredTool]:
    """Build safe read-only parameterized filter/count tools for every table in a SQLite DB."""
    abs_path = Path(db_path).resolve()
    if not abs_path.exists():
        raise FileNotFoundError(f"SQLite tools DB not found: {abs_path}")
    schema = _discover_sqlite_schema(str(abs_path))
    tools: list[RegisteredTool] = []

    for table, columns in schema.items():
        col_map = {c.lower(): c for c in columns}
        pat = re.compile(
            rf"\b(?:count|find|list|show|get|filter)\b.*?\b{re.escape(table)}\b(?:\s+where\s+(.+))?",
            re.IGNORECASE,
        )

        def make_handler(tbl: str, cols: dict[str, str], regex: re.Pattern[str]):
            def handler(prompt: str) -> ToolHit | None:
                m = regex.search(prompt)
                if not m:
                    return None
                where_text = (m.group(1) or "").strip()
                where_sql_parts: list[str] = []
                params: list[Any] = []
                if where_text:
                    for raw_col, op, raw_val in _CLAUSE_RE.findall(where_text):
                        real_col = cols.get(raw_col.lower())
                        sql_op = _OPS_SQL.get(op)
                        if not real_col or not sql_op:
                            return None  # Reject unknown columns cleanly (never interpolate!)
                        val: Any = raw_val.strip("\"'")
                        try:
                            val = int(val) if val.isdigit() else float(val)
                        except ValueError:
                            pass
                        where_sql_parts.append(f'"{real_col}" {sql_op} ?')
                        params.append(val)
                    if not where_sql_parts:
                        return None

                where_clause = f" WHERE {' AND '.join(where_sql_parts)}" if where_sql_parts else ""
                is_count = bool(re.search(r"\bcount\b", prompt, re.IGNORECASE))
                pm = _PICK_RE.search(prompt)
                limit = int(pm.group(1)) if pm else 5
                limit = max(1, min(limit, 25))

                uri = f"file:{urllib.parse.quote(str(abs_path))}?mode=ro"
                conn = sqlite3.connect(uri, uri=True)
                conn.row_factory = sqlite3.Row
                try:
                    total = int(
                        conn.execute(f'SELECT COUNT(*) FROM "{tbl}"{where_clause}', params).fetchone()[0]
                    )
                    if is_count:
                        rows = [
                            dict(r)
                            for r in conn.execute(
                                f'SELECT * FROM "{tbl}"{where_clause} LIMIT ?', [*params, min(limit, 3)]
                            ).fetchall()
                        ]
                        content = f"SQL exact count ({tbl}): {total}"
                        if rows:
                            content += f"\nSample: {json.dumps(rows)}"
                    else:
                        rows = [
                            dict(r)
                            for r in conn.execute(
                                f'SELECT * FROM "{tbl}"{where_clause} LIMIT ?', [*params, limit]
                            ).fetchall()
                        ]
                        content = f"SQL exact query ({tbl}): {total} match(es), showing {len(rows)}\nRows: {json.dumps(rows)}"
                    return ToolHit(
                        tool_name=f"sqlite:{tbl}",
                        content=content,
                        data={"table": tbl, "total_count": total, "rows": rows},
                    )
                finally:
                    conn.close()

            return handler

        tools.append(
            RegisteredTool(
                name=f"sqlite:{table}",
                description=f"Read-only parameterized SQL tool for '{table}' columns={columns}.",
                handler=make_handler(table, col_map, pat),
            )
        )
    return tools


def build_webhook_tools_from_json(config_path: str) -> list[RegisteredTool]:
    """Load declarative REST webhook tools from a JSON config file.

    Example item:
    {
      "name": "order_status",
      "description": "Look up live order status by ID",
      "pattern": "\\border\\s+(ORD-\\d+)\\b",
      "method": "GET",
      "url": "https://api.example.com/orders/{group1}",
      "auth_env": "SHOP_API_TOKEN",
      "timeout_s": 5
    }
    """
    specs = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(specs, list):
        raise ValueError("Webhook tools config must be a JSON list of tool objects")

    tools: list[RegisteredTool] = []
    for spec in specs:
        name = str(spec["name"])
        desc = str(spec.get("description", f"Webhook tool {name}"))
        regex = re.compile(str(spec["pattern"]), re.IGNORECASE)
        method = str(spec.get("method", "GET")).upper()
        if method not in ("GET", "POST"):
            raise ValueError(f"Unsupported webhook method '{method}' for tool '{name}'")
        url_tpl = str(spec["url"])
        parsed_u = urllib.parse.urlparse(url_tpl)
        if parsed_u.scheme not in ("http", "https"):
            raise ValueError(f"Webhook URL for '{name}' must use http or https")
        auth_env = spec.get("auth_env")
        timeout_s = float(spec.get("timeout_s", 5.0))

        def make_handler(
            t_name: str,
            pat: re.Pattern[str],
            mth: str,
            tpl: str,
            token_env: str | None,
            t_out: float,
        ):
            def handler(prompt: str) -> ToolHit | None:
                m = pat.search(prompt)
                if not m:
                    return None
                fmt_vars = {
                    "match": urllib.parse.quote(m.group(0), safe=""),
                    **{f"group{i + 1}": urllib.parse.quote(g or "", safe="") for i, g in enumerate(m.groups())},
                }
                url = tpl.format(**fmt_vars)
                headers = {"Accept": "application/json"}
                if token_env:
                    secret = os.environ.get(token_env)
                    if secret:
                        headers["Authorization"] = f"Bearer {secret}"
                data = None
                if mth == "POST":
                    headers["Content-Type"] = "application/json"
                    data = json.dumps({"prompt": prompt, "groups": list(m.groups())}).encode("utf-8")
                req = urllib.request.Request(url, data=data, headers=headers, method=mth)
                try:
                    with urllib.request.urlopen(req, timeout=t_out) as resp:
                        raw = resp.read().decode("utf-8", errors="replace")[:4000]
                    return ToolHit(
                        tool_name=f"webhook:{t_name}",
                        content=f"Live tool ({t_name}): {raw}",
                        data={"url": url, "response": raw},
                    )
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    return ToolHit(
                        tool_name=f"webhook:{t_name}",
                        content=f"Live tool ({t_name}) unavailable: {exc}",
                        data={"error": str(exc)},
                    )

            return handler

        tools.append(
            RegisteredTool(
                name=f"webhook:{name}",
                description=desc,
                handler=make_handler(name, regex, method, url_tpl, auth_env, timeout_s),
            )
        )
    return tools
