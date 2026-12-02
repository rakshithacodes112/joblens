"""Pluggable query cache with Redis backend and thread-safe in-memory LRU+TTL fallback.

Uses a monotonic namespace version counter so any write/delete to the job corpus
immediately invalidates cached search/analysis responses in O(1) without scanning keys.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import Any


class BaseCache:
    backend_name: str = "base"

    def get(self, key: str) -> Any | None:
        raise NotImplementedError

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        raise NotImplementedError

    def invalidate_all(self) -> None:
        raise NotImplementedError

    def stats(self) -> dict[str, Any]:
        raise NotImplementedError

    def healthy(self) -> bool:
        return True

    @staticmethod
    def make_key(namespace: str, payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return f"joblens:{namespace}:{digest}"


class InMemoryTTLCache(BaseCache):
    """Thread-safe in-memory LRU + TTL cache."""

    backend_name = "memory"

    def __init__(self, max_entries: int = 2048, default_ttl: int = 300) -> None:
        self._max_entries = max(1, max_entries)
        self._default_ttl = max(1, default_ttl)
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._generation = 1

    def _full_key(self, key: str) -> str:
        return f"v{self._generation}:{key}"

    def get(self, key: str) -> Any | None:
        now = time.monotonic()
        with self._lock:
            fkey = self._full_key(key)
            entry = self._store.get(fkey)
            if entry is None:
                self._misses += 1
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[fkey]
                self._misses += 1
                return None
            self._store.move_to_end(fkey)
            self._hits += 1
            return value

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        ttl = ttl_seconds if ttl_seconds is not None else self._default_ttl
        expires_at = time.monotonic() + max(1, ttl)
        with self._lock:
            fkey = self._full_key(key)
            self._store[fkey] = (expires_at, value)
            self._store.move_to_end(fkey)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    def invalidate_all(self) -> None:
        with self._lock:
            self._generation += 1
            self._store.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "backend": self.backend_name,
                "entries": len(self._store),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total else 0.0,
                "generation": self._generation,
            }


class RedisCache(BaseCache):
    """Redis-backed cache with O(1) generation-key invalidation."""

    backend_name = "redis"

    def __init__(self, redis_url: str, default_ttl: int = 300) -> None:
        import redis  # type: ignore[import-not-found]

        self._client = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=1.5)
        self._default_ttl = max(1, default_ttl)
        self._gen_key = "joblens:cache:generation"
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()
        # Verify connection on init
        self._client.ping()
        if not self._client.exists(self._gen_key):
            self._client.set(self._gen_key, "1")

    def _generation(self) -> str:
        val = self._client.get(self._gen_key)
        return str(val) if val is not None else "1"

    def get(self, key: str) -> Any | None:
        try:
            fkey = f"v{self._generation()}:{key}"
            raw = self._client.get(fkey)
            with self._lock:
                if raw is None:
                    self._misses += 1
                    return None
                self._hits += 1
            return json.loads(raw)
        except Exception:
            with self._lock:
                self._misses += 1
            return None

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        ttl = ttl_seconds if ttl_seconds is not None else self._default_ttl
        try:
            fkey = f"v{self._generation()}:{key}"
            self._client.setex(fkey, max(1, ttl), json.dumps(value, default=str))
        except Exception:
            pass

    def invalidate_all(self) -> None:
        try:
            self._client.incr(self._gen_key)
        except Exception:
            pass

    def healthy(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "backend": self.backend_name,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total else 0.0,
                "healthy": self.healthy(),
            }


def create_cache(
    redis_url: str | None = None,
    max_entries: int = 2048,
    default_ttl: int = 300,
) -> BaseCache:
    if redis_url:
        try:
            return RedisCache(redis_url=redis_url, default_ttl=default_ttl)
        except Exception:
            # Graceful degradation to in-memory cache if Redis is temporarily unavailable
            return InMemoryTTLCache(max_entries=max_entries, default_ttl=default_ttl)
    return InMemoryTTLCache(max_entries=max_entries, default_ttl=default_ttl)
