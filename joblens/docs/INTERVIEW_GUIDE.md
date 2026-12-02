# JobLens — Technical Architecture & Backend Interview Guide

This guide prepares you to walk through every engineering decision, algorithm, systems optimization, and tradeoff in **JobLens** during C++, Backend, Systems, or Applied ML interviews.

---

## 1. Elevator Pitch (30 Seconds)

> "I built **JobLens**, a Manifest V3 Chrome Extension that analyzes job postings right inside LinkedIn, Naukri, and Indeed—giving instant resume match scores, Apply-or-Skip triage, grounded resume tailoring, and cross-job skill gap intelligence. Under the hood, instead of wrapping a hosted vector database, I wrote a **custom C++17 HNSW vector search engine** exposed to Python via `pybind11`, with **AVX2+FMA SIMD kernels**, **INT8 scalar quantization**, **in-graph metadata-filtered traversal**, and **GIL-released multi-threaded batch search**, served by a FastAPI + PostgreSQL/SQLite + Redis backend."

---

## 2. Deep-Dive Interview Q&A

### Q1: Why did you build your own C++ HNSW engine instead of calling FAISS or Pinecone?
- **Product reason:** JobLens runs locally alongside a user's browser with zero external SaaS cost, zero resume data leaving the user's machine, and sub-millisecond vector lookup.
- **Engineering reason:** Implementing HNSW from scratch in C++17 forced me to solve the real systems problems hidden behind managed vector DBs:
  1. Contiguous vector layout for CPU cache locality (`cpp/vector_store.hpp`)
  2. SIMD distance kernels (`cpp/simd_ops.hpp`: AVX2+FMA / ARM NEON / Scalar fallback)
  3. The Algorithm 4 diversity heuristic to prevent clustered-data recall collapse (`cpp/hnsw_index.hpp`)
  4. In-graph metadata filtering (`search_filtered`) vs. naive post-filtering
  5. Crossing the C++/Python boundary efficiently without holding the Python GIL (`cpp/bindings.cpp`)

---

### Q2: Why did your first HNSW fail on clustered data, and how did Algorithm 4 fix it?
- **The bug (Algorithm 3 / Naive closest-M pruning):** Keeping only the `M` closest neighbors causes nodes inside a dense cluster to spend all `M` edges linking to neighbors inside the *same* cluster. Inter-cluster bridges get pruned away, creating disconnected or poorly connected islands. During greedy search, if you land in the wrong cluster, the graph has no bridge out—so recall collapses.
- **The fix (Malkov & Yashunin 2018 Algorithm 4 — Diversity Heuristic):** When selecting neighbors for node `q` from candidates sorted by distance to `q`, accept candidate `e` only if `dist(e, q) < dist(e, r)` for every already-selected neighbor `r` (a relative neighborhood graph criterion). This forces edges to fan out in *diverse angular directions*, preserving long-range inter-cluster bridges. With `keepPrunedConnections = true`, remaining slots are backfilled so minimum degree stays healthy.
- **Proof in this repo:** `HNSWIndex(..., use_heuristic=False)` vs `use_heuristic=True` is directly benchmarked in `benchmarks/run_benchmarks.py` and asserted in `tests/test_cpp_core.py`.

---

### Q3: How does your In-Graph Filtered HNSW work, and why does Naive Post-Filtering fail?
- **Why post-filtering fails:** If a user filters for `remote=True AND seniority=staff AND min_salary=200k` (say **2% selectivity**), fetching the top `4 * k = 40` unfiltered vectors from HNSW and discarding non-matches yields on average `40 * 0.02 = 0.8` results—recall collapses!
- **Why pre-filtering (rebuilding a subgraph) fails:** Building a separate HNSW per filter combination explodes memory and write cost.
- **JobLens's solution (`HNSWIndex::search_filtered`):**
  1. Convert allowed external IDs into an `O(1)` dense byte-mask indexed by internal node ID.
  2. **Adaptive selectivity switch:** If selectivity is tiny (`<= 2%` or `<= 256` matching vectors), run an exact SIMD scan directly over only the allowed internal IDs—faster than graph traversal AND guarantees **100% recall**.
  3. **In-graph traversal for moderate selectivity:** Traverse *through* non-matching nodes (so graph bridges stay intact!) while only inserting predicate-matching, non-deleted nodes into the top-`k` candidate heap, with adaptive `ef` scaling (`ef / selectivity`).

---

### Q4: How does INT8 Scalar Quantization work and what is the tradeoff?
- Normalized unit vectors have components in `[-1, 1]`. For each vector, we store `scale = max(|v_i|) / 127.0` (1 float = 4 bytes) and quantize each coordinate to `int8_t` in `[-127, 127]` (`cpp/simd_ops.hpp::quantize_i8`).
- **Memory savings:** For `dim = 384`, vector storage drops from `1,536 bytes` (FP32) to `388 bytes` (INT8 + 1 float scale) — a **~4x vector memory reduction** (and ~2.5–3x total index memory reduction including graph adjacency lists).
- **Speed & Accuracy:** `dot_i8` uses AVX2 `_mm256_cvtepi8_epi16` + `_mm256_madd_epi16` to process 16 int8 multiply-adds per instruction into `int32_t` accumulators, losing <1–2% Recall@10 in practice.

---

### Q5: What does the C++/Python boundary cost, and how do you handle concurrency?
- **Zero-copy input:** `py::array_t<float, py::array::c_style | py::array::forcecast>` reads directly from NumPy's contiguous `float32` buffer without copying each element into a `std::vector<float>`.
- **GIL release:** `py::gil_scoped_release` drops the Python Global Interpreter Lock before entering C++ `add_batch`, `search`, `search_filtered`, `search_batch`, `save`, and `load`.
- **Multi-threading:** `search_batch` spawns C++ `std::thread` workers over query slices. Each worker owns its own stack-allocated `VisitedTracker` (a generation-stamped `std::vector<uint32_t>` that avoids `std::unordered_set` hashing and heap allocation per query), so concurrent reads require **zero locks** inside C++.
- **Thread safety on writes:** `JobSearchEngine` wraps reads/writes with a Python `threading.RLock`, and soft deletes (`deleted_` tombstone array) avoid mutating adjacency lists mid-search.

---

### Q6: Why a Chrome Extension instead of a standalone job portal?
- Job seekers already live on LinkedIn, Naukri, and Indeed—forcing them to copy-paste JDs into another site adds friction.
- **Portal-agnostic design:** `extension/src/extractors/` isolates DOM selectors per portal (`linkedin.ts`, `naukri.ts`, `indeed.ts`, `generic.ts` with Schema.org JSON-LD fallback). The FastAPI backend knows nothing about LinkedIn's DOM.
- **CSP/CORS resilience:** The Shadow DOM content script isolates Tailwind CSS from LinkedIn's page styles, while the Manifest V3 service worker (`background.ts`) proxies API calls so page CSP headers never block `http://127.0.0.1:8000`.
- **1-to-1 + Corpus Hybrid:** Opening a new job computes direct 1-to-1 vector + skill alignment against the candidate's saved resume **and** queries the C++ HNSW index for similar roles in the indexed corpus.
