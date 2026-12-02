"""JobLens: C++17 HNSW Vector Search Engine + Extension-First Career Intelligence Backend."""

from __future__ import annotations

__version__ = "0.2.0"

try:
    from joblens._core import BruteForceIndex, HNSWIndex, simd_backend
except ImportError:  # pragma: no cover - before native extension is compiled
    BruteForceIndex = None  # type: ignore[assignment]
    HNSWIndex = None  # type: ignore[assignment]

    def simd_backend() -> str:
        return "uncompiled"


__all__ = ["__version__", "BruteForceIndex", "HNSWIndex", "simd_backend"]
