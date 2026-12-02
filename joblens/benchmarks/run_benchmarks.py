"""Comprehensive C++17 HNSW & Systems Benchmark Suite for JobLens.

Measures and plots:
1. Scale Benchmark (10k, 50k, 100k — configurable up to 500k+) at dim=384:
   - C++ HNSW (FP32) vs C++ HNSW (INT8 Quantized) vs C++ BruteForce (SIMD) vs NumPy vs FAISS (FlatIP & HNSWFlat)
   - Reports p50/p95 latency (ms), QPS, Recall@10, and Memory footprint (MB)
2. Diversity Heuristic (Algorithm 4) vs Naive Pruning (Algorithm 3) on tightly clustered data
3. In-Graph Filtered HNSW vs Naive Post-Filtering across filter selectivities (50%, 10%, 2%)
4. Multi-threaded GIL-released C++ Batch Search scaling (1, 2, 4, 8 threads)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblens._core import BruteForceIndex, HNSWIndex, simd_backend

try:
    import faiss  # type: ignore[import-not-found]
except ImportError:
    faiss = None


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (x / norms).astype(np.float32, copy=False)


def _generate_clustered_vectors(
    n: int,
    dim: int,
    n_clusters: int = 40,
    noise: float = 0.45,
    seed: int = 42,
) -> np.ndarray:
    """Generate unit vectors on a realistic low-intrinsic-dimension semantic manifold.

    Scales per-coordinate Gaussian noise by 1/sqrt(dim) so total noise norm stays ~`noise`
    regardless of embedding dimension (matching real 384-d sentence embeddings rather than
    isotropic curse-of-dimensionality noise).
    """
    rng = np.random.default_rng(seed)
    centers = _normalize_rows(rng.standard_normal((n_clusters, dim)).astype(np.float32))
    assign = rng.integers(0, n_clusters, size=n)
    per_coord_std = noise / float(np.sqrt(dim))
    vecs = centers[assign] + per_coord_std * rng.standard_normal((n, dim)).astype(np.float32)
    return _normalize_rows(vecs)


def _recall_at_k(truth: list[set[int]], approx: list[list[int]], k: int) -> float:
    hits = 0
    for gt, pred in zip(truth, approx, strict=True):
        hits += len(gt.intersection(pred[:k]))
    return hits / (len(truth) * k)


def benchmark_scale(
    scales: list[int],
    dim: int = 384,
    num_queries: int = 100,
    k: int = 10,
    ef_search: int = 64,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for n in scales:
        print(f"[scale] Running N={n:,} vectors (dim={dim}, queries={num_queries})...")
        vecs = _generate_clustered_vectors(n, dim, n_clusters=max(40, n // 400), noise=0.55, seed=100 + n)
        ids = np.arange(n, dtype=np.int64)
        rng = np.random.default_rng(999 + n)
        q_std = 0.25 / float(np.sqrt(dim))
        queries = _normalize_rows(
            vecs[rng.integers(0, n, size=num_queries)]
            + q_std * rng.standard_normal((num_queries, dim)).astype(np.float32)
        )

        # 1. NumPy exact baseline (also serves as ground-truth top-k)
        np_lat: list[float] = []
        gt_sets: list[set[int]] = []
        for q in queries:
            t0 = time.perf_counter()
            sims = vecs @ q
            top_idx = np.argpartition(sims, -k)[-k:]
            top_idx = top_idx[np.argsort(-sims[top_idx])]
            np_lat.append((time.perf_counter() - t0) * 1000.0)
            gt_sets.append({int(i) for i in top_idx})

        # 2. C++ BruteForce SIMD (FP32)
        bf = BruteForceIndex(dim, "fp32")
        bf.add_batch(ids, vecs)
        bf_lat: list[float] = []
        bf_preds: list[list[int]] = []
        for q in queries:
            t0 = time.perf_counter()
            res = bf.search(q, k)
            bf_lat.append((time.perf_counter() - t0) * 1000.0)
            bf_preds.append([r[0] for r in res])

        # 3. C++ HNSW (FP32)
        t_build0 = time.perf_counter()
        hnsw_fp32 = HNSWIndex(dim, m=16, ef_construction=120, ef_search=ef_search, use_heuristic=True, quantization="fp32")
        hnsw_fp32.add_batch(ids, vecs)
        build_fp32_s = time.perf_counter() - t_build0
        h32_lat: list[float] = []
        h32_preds: list[list[int]] = []
        for q in queries:
            t0 = time.perf_counter()
            res = hnsw_fp32.search(q, k, ef_search)
            h32_lat.append((time.perf_counter() - t0) * 1000.0)
            h32_preds.append([r[0] for r in res])

        # 4. C++ HNSW (INT8 Quantized)
        t_build1 = time.perf_counter()
        hnsw_i8 = HNSWIndex(dim, m=16, ef_construction=120, ef_search=ef_search, use_heuristic=True, quantization="int8")
        hnsw_i8.add_batch(ids, vecs)
        build_i8_s = time.perf_counter() - t_build1
        hi8_lat: list[float] = []
        hi8_preds: list[list[int]] = []
        for q in queries:
            t0 = time.perf_counter()
            res = hnsw_i8.search(q, k, ef_search)
            hi8_lat.append((time.perf_counter() - t0) * 1000.0)
            hi8_preds.append([r[0] for r in res])

        entry: dict[str, Any] = {
            "n_vectors": n,
            "dim": dim,
            "numpy_exact": {
                "p50_ms": round(float(np.percentile(np_lat, 50)), 3),
                "p95_ms": round(float(np.percentile(np_lat, 95)), 3),
                "qps": round(1000.0 / float(np.mean(np_lat)), 1),
                "recall@10": 1.0,
                "memory_mb": round(vecs.nbytes / (1024 * 1024), 2),
            },
            "cpp_bruteforce_fp32": {
                "p50_ms": round(float(np.percentile(bf_lat, 50)), 3),
                "p95_ms": round(float(np.percentile(bf_lat, 95)), 3),
                "qps": round(1000.0 / float(np.mean(bf_lat)), 1),
                "recall@10": round(_recall_at_k(gt_sets, bf_preds, k), 4),
                "memory_mb": round(bf.memory_bytes() / (1024 * 1024), 2),
            },
            "cpp_hnsw_fp32": {
                "build_s": round(build_fp32_s, 2),
                "p50_ms": round(float(np.percentile(h32_lat, 50)), 3),
                "p95_ms": round(float(np.percentile(h32_lat, 95)), 3),
                "qps": round(1000.0 / float(np.mean(h32_lat)), 1),
                "recall@10": round(_recall_at_k(gt_sets, h32_preds, k), 4),
                "memory_mb": round(hnsw_fp32.memory_bytes() / (1024 * 1024), 2),
            },
            "cpp_hnsw_int8": {
                "build_s": round(build_i8_s, 2),
                "p50_ms": round(float(np.percentile(hi8_lat, 50)), 3),
                "p95_ms": round(float(np.percentile(hi8_lat, 95)), 3),
                "qps": round(1000.0 / float(np.mean(hi8_lat)), 1),
                "recall@10": round(_recall_at_k(gt_sets, hi8_preds, k), 4),
                "memory_mb": round(hnsw_i8.memory_bytes() / (1024 * 1024), 2),
            },
        }

        # 5. Optional FAISS baselines (IndexFlatIP + IndexHNSWFlat)
        if faiss is not None:
            faiss.omp_set_num_threads(1)
            f_flat = faiss.IndexFlatIP(dim)
            f_flat.add(vecs)
            ff_lat: list[float] = []
            for q in queries:
                t0 = time.perf_counter()
                f_flat.search(q[None, :], k)
                ff_lat.append((time.perf_counter() - t0) * 1000.0)

            f_hnsw = faiss.IndexHNSWFlat(dim, 16, faiss.METRIC_INNER_PRODUCT)
            f_hnsw.hnsw.efConstruction = 120
            f_hnsw.hnsw.efSearch = ef_search
            f_hnsw.add(vecs)
            fh_lat: list[float] = []
            fh_preds: list[list[int]] = []
            for q in queries:
                t0 = time.perf_counter()
                _, indices = f_hnsw.search(q[None, :], k)
                fh_lat.append((time.perf_counter() - t0) * 1000.0)
                fh_preds.append([int(i) for i in indices[0]])

            entry["faiss_flat_ip"] = {
                "p50_ms": round(float(np.percentile(ff_lat, 50)), 3),
                "p95_ms": round(float(np.percentile(ff_lat, 95)), 3),
                "qps": round(1000.0 / float(np.mean(ff_lat)), 1),
                "recall@10": 1.0,
            }
            entry["faiss_hnsw_flat"] = {
                "p50_ms": round(float(np.percentile(fh_lat, 50)), 3),
                "p95_ms": round(float(np.percentile(fh_lat, 95)), 3),
                "qps": round(1000.0 / float(np.mean(fh_lat)), 1),
                "recall@10": round(_recall_at_k(gt_sets, fh_preds, k), 4),
            }

        rows.append(entry)
    return rows


def benchmark_heuristic_vs_naive(n: int = 8000, dim: int = 128, k: int = 10) -> dict[str, Any]:
    """Reproduce the classic HNSW clustered-data recall collapse without Algorithm 4 heuristic."""
    print(f"[heuristic] Comparing Algorithm 4 vs Naive Pruning on tightly clustered N={n:,}...")
    # Tightly separated clusters with sequential cluster insertion (worst-case for naive pruning!)
    rng = np.random.default_rng(7)
    n_clusters = 25
    per_cluster = n // n_clusters
    centers = _normalize_rows(rng.standard_normal((n_clusters, dim)).astype(np.float32))
    blocks = []
    for c in range(n_clusters):
        pts = centers[c] + 0.08 * rng.standard_normal((per_cluster, dim)).astype(np.float32)
        blocks.append(pts)
    vecs = _normalize_rows(np.vstack(blocks))
    ids = np.arange(len(vecs), dtype=np.int64)

    q_idx = rng.integers(0, len(vecs), size=150)
    queries = _normalize_rows(vecs[q_idx] + 0.06 * rng.standard_normal((150, dim)).astype(np.float32))

    bf = BruteForceIndex(dim)
    bf.add_batch(ids, vecs)
    gt = [{r[0] for r in bf.search(q, k)} for q in queries]

    naive = HNSWIndex(dim, m=8, ef_construction=40, ef_search=32, use_heuristic=False, quantization="fp32", seed=42)
    naive.add_batch(ids, vecs)
    naive_preds = [[r[0] for r in naive.search(q, k, 32)] for q in queries]

    heur = HNSWIndex(dim, m=8, ef_construction=40, ef_search=32, use_heuristic=True, quantization="fp32", seed=42)
    heur.add_batch(ids, vecs)
    heur_preds = [[r[0] for r in heur.search(q, k, 32)] for q in queries]

    return {
        "n_vectors": len(vecs),
        "n_clusters": n_clusters,
        "m": 8,
        "ef_construction": 40,
        "ef_search": 32,
        "naive_pruning_recall@10": round(_recall_at_k(gt, naive_preds, k), 4),
        "diversity_heuristic_recall@10": round(_recall_at_k(gt, heur_preds, k), 4),
    }


def benchmark_filtered_search(n: int = 20000, dim: int = 128, k: int = 10) -> list[dict[str, Any]]:
    """Compare In-Graph Filtered HNSW vs Naive Post-Filtering across filter selectivities."""
    print(f"[filtered] Comparing In-Graph Filtered HNSW vs Post-Filtering on N={n:,}...")
    vecs = _generate_clustered_vectors(n, dim, n_clusters=40, noise=0.55, seed=55)
    ids = np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(77)
    q_std = 0.25 / float(np.sqrt(dim))
    queries = _normalize_rows(vecs[rng.integers(0, n, size=80)] + q_std * rng.standard_normal((80, dim)).astype(np.float32))

    bf = BruteForceIndex(dim)
    bf.add_batch(ids, vecs)
    hnsw = HNSWIndex(dim, m=16, ef_construction=120, ef_search=64, use_heuristic=True, quantization="fp32")
    hnsw.add_batch(ids, vecs)

    results: list[dict[str, Any]] = []
    for selectivity in [0.50, 0.10, 0.02]:
        allowed_count = max(k, int(n * selectivity))
        allowed_ids = rng.choice(ids, size=allowed_count, replace=False).tolist()

        gt = [{r[0] for r in bf.search_filtered(q, k, allowed_ids)} for q in queries]

        # Post-filtering baseline (oversample=4)
        pf_lat: list[float] = []
        pf_preds: list[list[int]] = []
        for q in queries:
            t0 = time.perf_counter()
            res = hnsw.search_post_filtered(q, k, allowed_ids, oversample=4)
            pf_lat.append((time.perf_counter() - t0) * 1000.0)
            pf_preds.append([r[0] for r in res])

        # In-graph filtered HNSW
        ig_lat: list[float] = []
        ig_preds: list[list[int]] = []
        for q in queries:
            t0 = time.perf_counter()
            res = hnsw.search_filtered(q, k, allowed_ids)
            ig_lat.append((time.perf_counter() - t0) * 1000.0)
            ig_preds.append([r[0] for r in res])

        results.append(
            {
                "selectivity_pct": round(selectivity * 100.0, 1),
                "allowed_count": allowed_count,
                "post_filter_recall@10": round(_recall_at_k(gt, pf_preds, k), 4),
                "post_filter_p50_ms": round(float(np.percentile(pf_lat, 50)), 3),
                "in_graph_recall@10": round(_recall_at_k(gt, ig_preds, k), 4),
                "in_graph_p50_ms": round(float(np.percentile(ig_lat, 50)), 3),
            }
        )
    return results


def benchmark_multithreading(n: int = 30000, dim: int = 384, num_queries: int = 600, k: int = 10) -> list[dict[str, Any]]:
    """Measure QPS scaling of C++ GIL-released `search_batch` across thread counts."""
    print(f"[threads] Benchmarking GIL-released C++ search_batch (N={n:,}, Q={num_queries})...")
    vecs = _generate_clustered_vectors(n, dim, n_clusters=40, noise=0.35, seed=88)
    ids = np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(123)
    queries = _normalize_rows(vecs[rng.integers(0, n, size=num_queries)] + 0.1 * rng.standard_normal((num_queries, dim)).astype(np.float32))

    hnsw = HNSWIndex(dim, m=16, ef_construction=100, ef_search=64, use_heuristic=True, quantization="fp32")
    hnsw.add_batch(ids, vecs)

    max_cpu = os.cpu_count() or 4
    thread_counts = [t for t in [1, 2, 4, 8] if t <= max(max_cpu, 4)]
    rows: list[dict[str, Any]] = []
    base_qps = None
    for t in thread_counts:
        # Warmup
        hnsw.search_batch(queries[:32], k, 64, t)
        t0 = time.perf_counter()
        hnsw.search_batch(queries, k, 64, t)
        elapsed = time.perf_counter() - t0
        qps = num_queries / elapsed
        if base_qps is None:
            base_qps = qps
        rows.append(
            {
                "threads": t,
                "batch_ms": round(elapsed * 1000.0, 2),
                "qps": round(qps, 1),
                "speedup": round(qps / base_qps, 2),
            }
        )
    return rows


def render_charts(report: dict[str, Any], charts_dir: Path) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")

    # 1. Scale Latency Chart
    scale_rows = report["scale_benchmark"]
    xs = [f"{r['n_vectors'] // 1000}k" for r in scale_rows]
    x_pos = np.arange(len(xs))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x_pos, [r["numpy_exact"]["p95_ms"] for r in scale_rows], "o-", label="NumPy Exact", linewidth=2, color="#f87171")
    ax.plot(x_pos, [r["cpp_bruteforce_fp32"]["p95_ms"] for r in scale_rows], "s-", label="C++ BruteForce (SIMD)", linewidth=2, color="#fbbf24")
    ax.plot(x_pos, [r["cpp_hnsw_fp32"]["p95_ms"] for r in scale_rows], "^-", label="C++ HNSW (FP32)", linewidth=2.5, color="#38bdf8")
    ax.plot(x_pos, [r["cpp_hnsw_int8"]["p95_ms"] for r in scale_rows], "d-", label="C++ HNSW (INT8 Quantized)", linewidth=2.5, color="#34d399")
    if "faiss_hnsw_flat" in scale_rows[0]:
        ax.plot(x_pos, [r["faiss_hnsw_flat"]["p95_ms"] for r in scale_rows], "x--", label="FAISS HNSWFlat", linewidth=2, color="#c084fc")
    ax.set_yscale("log")
    ax.set_xticks(x_pos, xs)
    ax.set_xlabel("Indexed Vectors (dim=384)")
    ax.set_ylabel("p95 Query Latency (ms, log scale)")
    ax.set_title(f"JobLens Search Latency Scaling ({report['simd_backend']})")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(charts_dir / "scale_latency.png", dpi=150)
    plt.close(fig)

    # 2. Memory Footprint FP32 vs INT8
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.25
    ax.bar(x_pos - width, [r["cpp_bruteforce_fp32"]["memory_mb"] for r in scale_rows], width, label="BruteForce FP32", color="#fbbf24")
    ax.bar(x_pos, [r["cpp_hnsw_fp32"]["memory_mb"] for r in scale_rows], width, label="HNSW FP32", color="#38bdf8")
    ax.bar(x_pos + width, [r["cpp_hnsw_int8"]["memory_mb"] for r in scale_rows], width, label="HNSW INT8 Quantized", color="#34d399")
    ax.set_xticks(x_pos, xs)
    ax.set_xlabel("Indexed Vectors (dim=384)")
    ax.set_ylabel("Index Memory (MB)")
    ax.set_title("Memory Footprint: FP32 vs INT8 Scalar Quantization")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(charts_dir / "memory_quantization.png", dpi=150)
    plt.close(fig)

    # 3. In-Graph Filtered HNSW vs Post-Filtering Recall
    flt_rows = report["filtered_search"]
    fx = np.arange(len(flt_rows))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(fx - 0.18, [r["post_filter_recall@10"] for r in flt_rows], 0.35, label="Naive Post-Filtering (4x oversample)", color="#f87171")
    ax.bar(fx + 0.18, [r["in_graph_recall@10"] for r in flt_rows], 0.35, label="In-Graph Filtered HNSW", color="#34d399")
    ax.set_xticks(fx, [f"{r['selectivity_pct']}%" for r in flt_rows])
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Filter Selectivity (% of corpus matching metadata predicate)")
    ax.set_ylabel("Recall@10")
    ax.set_title("Filtered Vector Search: In-Graph Traversal vs Naive Post-Filtering")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(charts_dir / "filtered_search_recall.png", dpi=150)
    plt.close(fig)

    # 4. Multi-threaded GIL-released QPS Scaling
    th_rows = report["multithreaded_batch"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([str(r["threads"]) for r in th_rows], [r["qps"] for r in th_rows], color="#38bdf8", width=0.5)
    for i, r in enumerate(th_rows):
        ax.text(i, r["qps"] * 1.02, f"{r['qps']:.0f} QPS\n({r['speedup']}x)", ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("C++ Worker Threads (Python GIL Released)")
    ax.set_ylabel("Throughput (Queries / sec)")
    ax.set_title("GIL-Released Multi-Threaded Batch Search Scaling (30k x 384d)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(charts_dir / "thread_scaling.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JobLens C++17 HNSW benchmark suite.")
    parser.add_argument("--scales", type=int, nargs="+", default=[10000, 50000, 100000])
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--out", type=str, default="benchmarks/results.json")
    parser.add_argument("--charts-dir", type=str, default="benchmarks/charts")
    args = parser.parse_args()

    report: dict[str, Any] = {
        "simd_backend": simd_backend(),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "faiss_installed": faiss is not None,
        "scale_benchmark": benchmark_scale(args.scales, dim=args.dim, num_queries=args.queries),
        "heuristic_vs_naive": benchmark_heuristic_vs_naive(),
        "filtered_search": benchmark_filtered_search(),
        "multithreaded_batch": benchmark_multithreading(),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    render_charts(report, Path(args.charts_dir))
    print(f"\nSaved benchmark results -> {out_path}")
    print(f"Saved charts -> {args.charts_dir}/")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
