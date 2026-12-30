"""Zero-dependency Redis-compatible RESP2 client for multi-replica fleets (`village_ai/redis_store.py`).

Lets multiple instances of Village AI Gateway share the exact same:
- Response cache (`cache_get` / `cache_set`)
- Daily per-tenant USD spend budgets (`get_tenant_spend` / `add_tenant_spend`)
- Audit event stream (`append_audit` / `recent_audit`)

Uses Python stdlib `socket` (and optional `ssl` for `rediss://`) — zero pip installs required.
"""

from __future__ import annotations

import json
import socket
import ssl
import threading
from typing import Any
from urllib.parse import urlparse


def _encode_cmd(*parts: str | int | float) -> bytes:
    out = [f"*{len(parts)}\r\n".encode("utf-8")]
    for part in parts:
        raw = str(part).encode("utf-8")
        out.append(f"${len(raw)}\r\n".encode("utf-8"))
        out.append(raw + b"\r\n")
    return b"".join(out)


def _read_line(buf: Any) -> bytes:
    line = buf.readline()
    if not line:
        raise ConnectionError("Redis server closed connection")
    return line.rstrip(b"\r\n")


def _read_resp(buf: Any) -> Any:
    line = _read_line(buf)
    prefix = chr(line[0])
    body = line[1:]
    if prefix == "+":
        return body.decode("utf-8", errors="replace")
    if prefix == "-":
        raise RuntimeError(f"Redis error: {body.decode('utf-8', errors='replace')}")
    if prefix == ":":
        return int(body)
    if prefix == "$":
        size = int(body)
        if size < 0:
            return None
        data = buf.read(size)
        _ = buf.read(2)  # trailing CRLF
        return data.decode("utf-8", errors="replace")
    if prefix == "*":
        count = int(body)
        if count < 0:
            return None
        return [_read_resp(buf) for _ in range(count)]
    raise RuntimeError(f"Unexpected RESP prefix: {prefix!r}")


class RedisSharedStore:
    """Thread-safe shared cache, budget ledger, and audit store backed by Redis RESP2."""

    def __init__(
        self,
        redis_url: str,
        key_prefix: str = "village",
        timeout_s: float = 3.0,
    ) -> None:
        parsed = urlparse(redis_url)
        if parsed.scheme not in ("redis", "rediss"):
            raise ValueError(f"Unsupported Redis URL scheme: {parsed.scheme!r} (use redis:// or rediss://)")
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 6379
        self.use_tls = parsed.scheme == "rediss"
        self.password = parsed.password
        self.db = int((parsed.path or "/0").lstrip("/") or "0")
        self.key_prefix = key_prefix.rstrip(":")
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._buf: Any = None

    def _connect_unlocked(self) -> None:
        raw_sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        raw_sock.settimeout(self.timeout_s)
        if self.use_tls:
            ctx = ssl.create_default_context()
            raw_sock = ctx.wrap_socket(raw_sock, server_hostname=self.host)
        self._sock = raw_sock
        self._buf = raw_sock.makefile("rb")
        if self.password:
            self._sock.sendall(_encode_cmd("AUTH", self.password))
            _read_resp(self._buf)
        if self.db:
            self._sock.sendall(_encode_cmd("SELECT", self.db))
            _read_resp(self._buf)

    def _close_unlocked(self) -> None:
        try:
            if self._buf is not None:
                self._buf.close()
        except OSError:
            pass
        try:
            if self._sock is not None:
                self._sock.close()
        except OSError:
            pass
        self._buf = None
        self._sock = None

    def command(self, *parts: str | int | float) -> Any:
        payload = _encode_cmd(*parts)
        with self._lock:
            for attempt in range(2):
                try:
                    if self._sock is None:
                        self._connect_unlocked()
                    assert self._sock is not None
                    self._sock.sendall(payload)
                    return _read_resp(self._buf)
                except (ConnectionError, OSError):
                    self._close_unlocked()
                    if attempt == 1:
                        raise

    def ping(self) -> bool:
        return str(self.command("PING")).upper() == "PONG"

    def _k(self, suffix: str) -> str:
        return f"{self.key_prefix}:{suffix}"

    def get_tenant_spend(self, tenant: str, day_bucket: int) -> float:
        val = self.command("GET", self._k(f"spend:{day_bucket}:{tenant}"))
        return float(val) if val is not None else 0.0

    def add_tenant_spend(self, tenant: str, day_bucket: int, delta_usd: float) -> float:
        key = self._k(f"spend:{day_bucket}:{tenant}")
        val = self.command("INCRBYFLOAT", key, f"{float(delta_usd):.10f}")
        self.command("EXPIRE", key, 172800)  # Retain 48h for clean rollover
        return float(val) if val is not None else 0.0

    def cache_get(self, cache_key: str) -> dict[str, Any] | None:
        raw = self.command("GET", self._k(f"cache:{cache_key}"))
        if raw is None:
            return None
        return json.loads(raw)

    def cache_set(self, cache_key: str, payload: dict[str, Any], ttl_seconds: float) -> None:
        ttl = max(1, int(ttl_seconds))
        self.command("SET", self._k(f"cache:{cache_key}"), json.dumps(payload), "EX", ttl)

    def append_audit(self, record: dict[str, Any], max_entries: int = 500) -> None:
        key = self._k("audit")
        self.command("LPUSH", key, json.dumps(record))
        self.command("LTRIM", key, 0, max(0, max_entries - 1))

    def recent_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.command("LRANGE", self._k("audit"), 0, max(0, limit - 1)) or []
        return [json.loads(r) for r in rows]

    def save_router_state(self, state: dict[str, Any]) -> None:
        self.command("SET", self._k("router_state"), json.dumps(state))

    def load_router_state(self) -> dict[str, Any] | None:
        raw = self.command("GET", self._k("router_state"))
        return json.loads(raw) if raw is not None else None

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()
