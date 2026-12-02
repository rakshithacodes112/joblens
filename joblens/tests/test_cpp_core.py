"""Unit & systems invariant tests for the C++17 JobLens vector search core (`joblens._core`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from joblens._core import BruteForceIndex, HNSWIndex, simd_backend


def _norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


def test_simd_backend_reported():
    backend = simd_backend()
    assert backend in {"AVX2+FMA", "AVX2", "ARM-NEON", "Scalar"}


def test_bruteforce_matches_numpy_exact():
    rng = np.random.default_rng(1)
    vecs = _norm(rng.standard_normal((400, 128)).astype(np.float32))
    ids = np.arange(1000, 1400, dtype=np.int64)
    q = _norm(rng.standard_normal(128).astype(np.float32))

    idx = BruteForceIndex(128, "fp32")
    idx.add_batch(ids, vecs)
    assert idx.size == 400
    assert idx.active_count == 400

    res = idx.search(q, 10)
    sims = vecs @ q
    expected_pos = np.argsort(-sims)[:10]

    assert [r[0] for r in res] == [int(ids[p]) for p in expected_pos]
    for (_, score), p in zip(res, expected_pos, strict=True):
        assert abs(score - float(sims[p])) < 1e-4


def test_hnsw_fp32_high_recall_and_int8_memory_savings():
    rng = np.random.default_rng(2)
    n, dim = 1500, 128
    vecs = _norm(rng.standard_normal((n, dim)).astype(np.float32))
    ids = np.arange(n, dtype=np.int64)
    queries = _norm(vecs[rng.integers(0, n, size=40)] + 0.1 * rng.standard_normal((40, dim)).astype(np.float32))

    exact = BruteForceIndex(dim, "fp32")
    exact.add_batch(ids, vecs)

    hnsw_fp32 = HNSWIndex(dim, m=16, ef_construction=150, ef_search=80, use_heuristic=True, quantization="fp32")
    hnsw_fp32.add_batch(ids, vecs)

    hnsw_i8 = HNSWIndex(dim, m=16, ef_construction=150, ef_search=80, use_heuristic=True, quantization="int8")
    hnsw_i8.add_batch(ids, vecs)

    fp32_hits = 0
    i8_hits = 0
    k = 10
    for q in queries:
        gt = {r[0] for r in exact.search(q, k)}
        fp32_hits += len(gt.intersection(r[0] for r in hnsw_fp32.search(q, k)))
        i8_hits += len(gt.intersection(r[0] for r in hnsw_i8.search(q, k)))

    fp32_recall = fp32_hits / (len(queries) * k)
    i8_recall = i8_hits / (len(queries) * k)

    assert fp32_recall >= 0.95
    assert i8_recall >= 0.90
    # INT8 quantization should significantly reduce total memory vs FP32
    assert hnsw_i8.memory_bytes() < hnsw_fp32.memory_bytes() * 0.65


def test_diversity_heuristic_outperforms_naive_on_clustered_data():
    rng = np.random.default_rng(7)
    dim = 64
    n_clusters = 20
    per_cluster = 150
    centers = _norm(rng.standard_normal((n_clusters, dim)).astype(np.float32))
    blocks = [centers[c] + 0.06 * rng.standard_normal((per_cluster, dim)).astype(np.float32) for c in range(n_clusters)]
    vecs = _norm(np.vstack(blocks))
    ids = np.arange(len(vecs), dtype=np.int64)
    queries = _norm(vecs[rng.integers(0, len(vecs), size=80)] + 0.05 * rng.standard_normal((80, dim)).astype(np.float32))

    exact = BruteForceIndex(dim)
    exact.add_batch(ids, vecs)
    gt = [{r[0] for r in exact.search(q, 10)} for q in queries]

    naive = HNSWIndex(dim, m=6, ef_construction=30, ef_search=24, use_heuristic=False, seed=42)
    naive.add_batch(ids, vecs)
    heur = HNSWIndex(dim, m=6, ef_construction=30, ef_search=24, use_heuristic=True, seed=42)
    heur.add_batch(ids, vecs)

    naive_recall = sum(len(g.intersection(r[0] for r in naive.search(q, 10))) for g, q in zip(gt, queries, strict=True)) / (len(queries) * 10)
    heur_recall = sum(len(g.intersection(r[0] for r in heur.search(q, 10))) for g, q in zip(gt, queries, strict=True)) / (len(queries) * 10)

    assert heur_recall > naive_recall + 0.10


def test_in_graph_filtered_search_beats_post_filtering_at_low_selectivity():
    rng = np.random.default_rng(9)
    n, dim = 3000, 64
    vecs = _norm(rng.standard_normal((n, dim)).astype(np.float32))
    ids = np.arange(n, dtype=np.int64)
    queries = _norm(rng.standard_normal((30, dim)).astype(np.float32))

    exact = BruteForceIndex(dim)
    exact.add_batch(ids, vecs)
    hnsw = HNSWIndex(dim, m=16, ef_construction=120, ef_search=64, use_heuristic=True)
    hnsw.add_batch(ids, vecs)

    # 2% selectivity (only 60 allowed vectors out of 3,000)
    allowed = rng.choice(ids, size=60, replace=False).tolist()
    allowed_set = set(allowed)

    ig_hits = 0
    pf_hits = 0
    for q in queries:
        gt = {r[0] for r in exact.search_filtered(q, 10, allowed)}
        ig_res = hnsw.search_filtered(q, 10, allowed)
        pf_res = hnsw.search_post_filtered(q, 10, allowed, oversample=4)
        assert all(r[0] in allowed_set for r in ig_res)
        ig_hits += len(gt.intersection(r[0] for r in ig_res))
        pf_hits += len(gt.intersection(r[0] for r in pf_res))

    ig_recall = ig_hits / (len(queries) * 10)
    pf_recall = pf_hits / (len(queries) * 10)
    assert ig_recall >= 0.95
    assert ig_recall > pf_recall + 0.30


def test_soft_deletes_and_binary_persistence(tmp_path: Path):
    rng = np.random.default_rng(11)
    vecs = _norm(rng.standard_normal((300, 64)).astype(np.float32))
    ids = np.arange(1, 301, dtype=np.int64)

    for quant in ("fp32", "int8"):
        idx = HNSWIndex(64, m=12, ef_construction=100, ef_search=64, use_heuristic=True, quantization=quant)
        idx.add_batch(ids, vecs)
        assert idx.mark_deleted(1) is True
        assert idx.mark_deleted(1) is False
        assert idx.is_deleted(1) is True
        assert idx.active_count == 299

        before = idx.search(vecs[0], 5)
        assert all(r[0] != 1 for r in before)

        save_file = tmp_path / f"index_{quant}.jbln"
        idx.save(str(save_file))

        loaded = HNSWIndex.load(str(save_file))
        assert loaded.active_count == 299
        assert loaded.is_deleted(1) is True
        after = loaded.search(vecs[0], 5)
        assert [r[0] for r in before] == [r[0] for r in after]


def test_multithreaded_batch_search_matches_single_threaded():
    rng = np.random.default_rng(13)
    vecs = _norm(rng.standard_normal((500, 64)).astype(np.float32))
    ids = np.arange(500, dtype=np.int64)
    queries = _norm(rng.standard_normal((24, 64)).astype(np.float32))

    hnsw = HNSWIndex(64, m=12, ef_construction=80, ef_search=48)
    hnsw.add_batch(ids, vecs)

    single = hnsw.search_batch(queries, 5, 48, 1)
    multi = hnsw.search_batch(queries, 5, 48, 4)

    assert len(single) == len(multi) == 24
    for s_row, m_row in zip(single, multi, strict=True):
        assert [r[0] for r in s_row] == [r[0] for r in m_row]


def test_input_validation_errors():
    hnsw = HNSWIndex(8)
    assert hnsw.search(np.ones(8, dtype=np.float32), 5) == []

    with pytest.raises(ValueError):
        hnsw.add(1, np.ones(4, dtype=np.float32))  # wrong dim

    with pytest.raises(ValueError):
        bad = np.ones(8, dtype=np.float32)
        bad[2] = np.nan
        hnsw.add(1, bad)

    with pytest.raises(ValueError):
        bad = np.ones(8, dtype=np.float32)
        bad[0] = np.inf
        hnsw.add(1, bad)

    with pytest.raises(ValueError):
        hnsw.search(np.ones(8, dtype=np.float32), 0)

    with pytest.raises(ValueError):
        HNSWIndex(8, quantization="invalid_mode")
