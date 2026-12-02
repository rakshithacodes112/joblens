"""Prometheus metrics, token-bucket rate limiter, and API-key write authentication."""

from __future__ import annotations

import threading
import time
from collections import defaultdict

from fastapi import HTTPException, Request, status
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


class MetricsTracker:
    """Isolated Prometheus registry per app instance (safe across pytest runs)."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.http_requests = Counter(
            "joblens_http_requests_total",
            "Total HTTP requests served",
            ["method", "path", "status"],
            registry=self.registry,
        )
        self.http_latency = Histogram(
            "joblens_http_request_duration_seconds",
            "HTTP request latency in seconds",
            ["path"],
            buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
            registry=self.registry,
        )
        self.cpp_search_latency = Histogram(
            "joblens_cpp_search_duration_seconds",
            "C++ vector engine search latency in seconds",
            ["engine"],
            buckets=(0.0001, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1),
            registry=self.registry,
        )
        self.cache_events = Counter(
            "joblens_cache_events_total",
            "Cache lookup outcomes",
            ["outcome"],
            registry=self.registry,
        )
        self.indexed_vectors = Gauge(
            "joblens_indexed_vectors",
            "Active vectors stored in the C++ HNSW index",
            registry=self.registry,
        )
        self.index_memory_bytes = Gauge(
            "joblens_index_memory_bytes",
            "Memory footprint of the C++ HNSW index in bytes",
            registry=self.registry,
        )

    def render_prometheus(self) -> bytes:
        return generate_latest(self.registry)


class TokenBucketRateLimiter:
    """Thread-safe per-client IP token-bucket rate limiter."""

    def __init__(self, requests_per_minute: int = 240) -> None:
        self.rpm = max(1, requests_per_minute)
        self.refill_per_sec = self.rpm / 60.0
        self.capacity = float(self.rpm)
        self._buckets: dict[str, tuple[float, float]] = defaultdict(lambda: (self.capacity, time.monotonic()))
        self._lock = threading.Lock()

    def allow(self, client_id: str) -> tuple[bool, float]:
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets[client_id]
            elapsed = max(0.0, now - last)
            tokens = min(self.capacity, tokens + elapsed * self.refill_per_sec)
            if tokens >= 1.0:
                self._buckets[client_id] = (tokens - 1.0, now)
                return True, tokens - 1.0
            self._buckets[client_id] = (tokens, now)
            return False, 0.0


def verify_write_api_key(request: Request, configured_api_key: str | None) -> None:
    """Protect write endpoints when JOBLENS_API_KEY is configured."""
    if not configured_api_key:
        return
    provided = request.headers.get("X-API-Key")
    if provided != configured_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header for write endpoint.",
        )
