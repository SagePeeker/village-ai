"""Thread-safe stdlib SQLite persistence for tenant budgets and audit logs.

Prevents daily USD budget resets across container restarts without requiring Redis
or any external dependency. Uses WAL mode for concurrent reads/writes.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any


class SQLiteStateStore:
    """Persistent store for tenant daily spend and recent gateway audit events."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tenant_spend (
                    tenant TEXT NOT NULL,
                    day_bucket INTEGER NOT NULL,
                    spend_usd REAL NOT NULL DEFAULT 0.0,
                    PRIMARY KEY (tenant, day_bucket)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    tenant TEXT NOT NULL,
                    lane TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    complexity_score REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    baseline_deep_cost_usd REAL NOT NULL,
                    savings_usd REAL NOT NULL,
                    budget_downgraded INTEGER NOT NULL,
                    failover_used INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL,
                    ttft_ms REAL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            # Backwards-compatible migration for existing v0.6 audit tables
            cols = {row[1] for row in self._conn.execute("PRAGMA table_info(audit_log)").fetchall()}
            if "ttft_ms" not in cols:
                self._conn.execute("ALTER TABLE audit_log ADD COLUMN ttft_ms REAL")
            self._conn.commit()

    def get_tenant_spend(self, tenant: str, day_bucket: int) -> float:
        with self._lock:
            row = self._conn.execute(
                "SELECT spend_usd FROM tenant_spend WHERE tenant = ? AND day_bucket = ?",
                (tenant, day_bucket),
            ).fetchone()
            return float(row["spend_usd"]) if row else 0.0

    def add_tenant_spend(self, tenant: str, day_bucket: int, delta_usd: float) -> float:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tenant_spend (tenant, day_bucket, spend_usd)
                VALUES (?, ?, ?)
                ON CONFLICT(tenant, day_bucket)
                DO UPDATE SET spend_usd = spend_usd + excluded.spend_usd
                """,
                (tenant, day_bucket, float(delta_usd)),
            )
            row = self._conn.execute(
                "SELECT spend_usd FROM tenant_spend WHERE tenant = ? AND day_bucket = ?",
                (tenant, day_bucket),
            ).fetchone()
            self._conn.commit()
            return float(row["spend_usd"]) if row else 0.0

    def append_audit(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO audit_log (
                    request_id, timestamp, tenant, lane, model_used, mode,
                    complexity_score, prompt_tokens, completion_tokens,
                    estimated_cost_usd, baseline_deep_cost_usd, savings_usd,
                    budget_downgraded, failover_used, latency_ms, ttft_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["request_id"],
                    record["timestamp"],
                    record["tenant"],
                    record["lane"],
                    record["model_used"],
                    record["mode"],
                    record["complexity_score"],
                    record["prompt_tokens"],
                    record["completion_tokens"],
                    record["estimated_cost_usd"],
                    record["baseline_deep_cost_usd"],
                    record["savings_usd"],
                    int(bool(record.get("budget_downgraded", False))),
                    int(bool(record.get("failover_used", False))),
                    record["latency_ms"],
                    record.get("ttft_ms"),
                ),
            )
            self._conn.commit()

    def recent_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?",
                (max(1, min(limit, 1000)),),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d.pop("id", None)
            d["budget_downgraded"] = bool(d["budget_downgraded"])
            d["failover_used"] = bool(d["failover_used"])
            out.append(d)
        return out

    def save_router_state(self, state: dict[str, Any]) -> None:
        import json

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO kv_state (key, value) VALUES ('router_state', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (json.dumps(state),),
            )
            self._conn.commit()

    def load_router_state(self) -> dict[str, Any] | None:
        import json

        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM kv_state WHERE key = 'router_state'"
            ).fetchone()
        return json.loads(row["value"]) if row else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()
