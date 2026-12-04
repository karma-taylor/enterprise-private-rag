"""Redis-backed security state (instant token revocation & rate limiting) and async ingest queue.

Includes zero-dependency in-memory fallbacks for unit tests and single-node dev.
"""
from __future__ import annotations

import json
from threading import Lock
from time import monotonic
from typing import Any, Protocol


class SecurityStateStore(Protocol):
    def is_rate_limited(self, key: str, max_failures: int, window_seconds: int) -> bool: ...
    def record_failure(self, key: str, window_seconds: int) -> int: ...
    def clear_failures(self, key: str) -> None: ...
    def revoke_jti(self, jti: str, ttl_seconds: int) -> None: ...
    def is_jti_revoked(self, jti: str) -> bool: ...
    def set_min_token_version(self, employee_id: str, version: int) -> None: ...
    def get_min_token_version(self, employee_id: str) -> int | None: ...


class InMemorySecurityState:
    def __init__(self) -> None:
        self._lock = Lock()
        self._failures: dict[str, list[float]] = {}
        self._revoked_jti: dict[str, float] = {}
        self._min_versions: dict[str, int] = {}

    def is_rate_limited(self, key: str, max_failures: int, window_seconds: int) -> bool:
        now = monotonic()
        with self._lock:
            items = [ts for ts in self._failures.get(key, []) if now - ts < window_seconds]
            self._failures[key] = items
            return len(items) >= max_failures

    def record_failure(self, key: str, window_seconds: int) -> int:
        now = monotonic()
        with self._lock:
            items = [ts for ts in self._failures.get(key, []) if now - ts < window_seconds]
            items.append(now)
            self._failures[key] = items
            return len(items)

    def clear_failures(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)

    def revoke_jti(self, jti: str, ttl_seconds: int) -> None:
        with self._lock:
            self._revoked_jti[jti] = monotonic() + max(1, ttl_seconds)

    def is_jti_revoked(self, jti: str) -> bool:
        now = monotonic()
        with self._lock:
            exp = self._revoked_jti.get(jti)
            if exp is None:
                return False
            if exp <= now:
                self._revoked_jti.pop(jti, None)
                return False
            return True

    def set_min_token_version(self, employee_id: str, version: int) -> None:
        with self._lock:
            self._min_versions[employee_id] = max(self._min_versions.get(employee_id, 0), version)

    def get_min_token_version(self, employee_id: str) -> int | None:
        with self._lock:
            return self._min_versions.get(employee_id)


class RedisSecurityState:
    def __init__(self, redis_url: str):
        import redis

        self.client = redis.Redis.from_url(redis_url, decode_responses=True)

    def is_rate_limited(self, key: str, max_failures: int, window_seconds: int) -> bool:
        val = self.client.get(f"rag:ratelimit:{key}")
        return int(val or 0) >= max_failures

    def record_failure(self, key: str, window_seconds: int) -> int:
        rkey = f"rag:ratelimit:{key}"
        pipe = self.client.pipeline()
        pipe.incr(rkey)
        pipe.expire(rkey, window_seconds)
        count, _ = pipe.execute()
        return int(count)

    def clear_failures(self, key: str) -> None:
        self.client.delete(f"rag:ratelimit:{key}")

    def revoke_jti(self, jti: str, ttl_seconds: int) -> None:
        self.client.setex(f"rag:revoked_jti:{jti}", max(1, ttl_seconds), "1")

    def is_jti_revoked(self, jti: str) -> bool:
        return bool(self.client.exists(f"rag:revoked_jti:{jti}"))

    def set_min_token_version(self, employee_id: str, version: int) -> None:
        self.client.set(f"rag:token_ver:{employee_id}", str(version))

    def get_min_token_version(self, employee_id: str) -> int | None:
        val = self.client.get(f"rag:token_ver:{employee_id}")
        return int(val) if val is not None else None


class IngestJobQueue(Protocol):
    def enqueue(self, payload: dict[str, Any]) -> None: ...
    def pop(self, timeout_seconds: int = 2) -> dict[str, Any] | None: ...


class InMemoryIngestQueue:
    def __init__(self) -> None:
        self._items: list[dict[str, Any]] = []
        self._lock = Lock()

    def enqueue(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self._items.append(payload)

    def pop(self, timeout_seconds: int = 0) -> dict[str, Any] | None:
        with self._lock:
            return self._items.pop(0) if self._items else None


class RedisIngestQueue:
    QUEUE_KEY = "rag:ingest:jobs"

    def __init__(self, redis_url: str):
        import redis

        self.client = redis.Redis.from_url(redis_url, decode_responses=True)

    def enqueue(self, payload: dict[str, Any]) -> None:
        self.client.rpush(self.QUEUE_KEY, json.dumps(payload, ensure_ascii=False))

    def pop(self, timeout_seconds: int = 2) -> dict[str, Any] | None:
        result = self.client.blpop(self.QUEUE_KEY, timeout=timeout_seconds)
        if not result:
            return None
        _, raw = result
        return json.loads(raw)
