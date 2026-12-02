# JobLens — AI Career Intelligence Chrome Extension & C++17 HNSW Vector Search Engine

**JobLens** is a Manifest V3 Chrome Extension that acts as a local, privacy-preserving career intelligence assistant right inside **LinkedIn**, **Naukri**, and **Indeed**—powered by a **custom C++17 HNSW vector search engine** (`pybind11`) and a **FastAPI** backend.

Instead of building yet another standalone job portal or wrapping a hosted vector database, JobLens runs alongside the job boards you already use and brings real systems engineering under the hood: **AVX2+FMA / ARM NEON SIMD kernels**, **INT8 scalar quantization**, **Algorithm 4 diversity heuristic**, **in-graph metadata-filtered HNSW traversal**, and **GIL-released multi-threaded batch search**.

---

## Architecture

```text
  LinkedIn / Naukri / Indeed (SPA DOM)
                  │
                  ▼
  ┌──────────────────────────────────────────────┐
  │   JobLens Chrome Extension (Manifest V3)     │
  │   • Portal-agnostic extractors (TS)          │
  │   • Shadow DOM React + Tailwind Side Panel   │
  │   • Service Worker API proxy (CSP-safe)      │
  └──────────────────────┬───────────────────────┘
                         │ HTTPS / HTTP + optional X-API-Key
                         ▼
  ┌──────────────────────────────────────────────┐
  │       FastAPI Backend (Python 3.11)          │
  │   • 1-to-1 Job Analysis + Apply/Skip Triage  │
  │   • Skill Extraction & Gap Intelligence      │
  │   • Grounded Resume Tailoring (no hallu.)    │
  │   • Redis / In-Memory TTL Cache + /metrics   │
  │   • PostgreSQL / SQLite (SQLAlchemy 2.0)     │
  └──────────────────────┬───────────────────────┘
                         │ Zero-copy NumPy buffer (GIL released)
                         ▼
  ┌──────────────────────────────────────────────┐
  │     C++17 Vector Engine (joblens._core)      │
  │   • HNSWIndex + BruteForceIndex (pybind11)   │
  │   • AVX2+FMA / ARM NEON SIMD cosine kernels  │
  │   • FP32 & INT8 scalar quantization (~3-4x)  │
  │   • In-graph metadata-filtered traversal     │
  │   • Multi-threaded C++ std::thread batch API │
  │   • Versioned binary persistence (.jbln)     │
  └──────────────────────────────────────────────┘
```

---

## Chrome Extension Features

1. **Instant Job Analysis:** Automatically detects the open posting on LinkedIn, Naukri, or Indeed (plus Schema.org JSON-LD fallback on company career pages), compares it directly against your saved resume, and displays a calibrated **Match Score (0–100%)**, **Required Skills Table (Matched vs. Missing)**, experience alignment, and **Similar Indexed Roles** retrieved via C++ HNSW.
2. **Apply or Skip? Batch Triage:** Scans all visible job cards on a search results page and ranks them into **Strong match**, **Apply**, **Upskill first**, or **Skip** in one click.
3. **Grounded Resume Tailoring:** Highlights verified bullets and skills already in your resume that match the posting. **Never invents experience.** Includes an optional OpenAI-compatible LLM tailoring hook.
4. **Cross-Job Skill Gap & Career Transition Intelligence:** Aggregates across explored/saved jobs (optionally filtered by target role like `"AI Engineer"` or `"C++ Backend"`) to show which missing skills appear most frequently and your transition readiness %.
5. **Application Tracker & Funnel Analytics:** Save or mark jobs as Applied right from the side panel (which also indexes the posting into the C++ HNSW engine), track stages (`saved → applied → screening → interview → offer → rejected`), and monitor conversion rates.

---

## Measured Benchmark Results

All numbers below were measured locally on Windows 10 (12 logical cores, compiled with `g++ 13.2 -O3 -mavx2 -mfma`, **`AVX2+FMA`** active, `dim = 384`, `ef_construction = 120`, `ef_search = 64`, `M = 16`, 100 queries, comparing against NumPy and `faiss-cpu 1.16.0`):

### 1. Scale Benchmark: 10k → 50k → 100k Vectors (`dim = 384`)

| Scale | Engine | p50 (ms) | p95 (ms) | QPS | Recall@10 | Memory (MB) |
|---|---|---:|---:|---:|---:|---:|
| **10,000** | NumPy Exact | 2.681 | 4.414 | 359 | 1.000 | 14.65 |
| **10,000** | C++ BruteForce (AVX2+FMA) | 3.666 | 7.103 | 249 | 1.000 | 14.73 |
| **10,000** | **JobLens C++ HNSW (FP32)** | **0.185** | **0.298** | **5,223** | **1.000** | **16.28** |
| **10,000** | **JobLens C++ HNSW (INT8)** | **0.064** | **0.120** | **13,454** | **0.972** | **5.33** |
| **10,000** | FAISS `IndexHNSWFlat` | 0.116 | 0.181 | 7,889 | 1.000 | — |
| **50,000** | NumPy Exact | 5.295 | 6.507 | 186 | 1.000 | 73.24 |
| **50,000** | **JobLens C++ HNSW (FP32)** | **0.607** | **3.757** | **834** | **1.000** | **81.40** |
| **50,000** | **JobLens C++ HNSW (INT8)** | **0.201** | **0.297** | **4,819** | **0.968** | **26.66** |
| **50,000** | FAISS `IndexHNSWFlat` | 0.173 | 0.215 | 5,757 | 0.990 | — |
| **100,000** | FAISS `IndexFlatIP` (1-thread) | 42.822 | 64.173 | 23 | 1.000 | — |
| **100,000** | C++ BruteForce (AVX2+FMA) | 18.198 | 27.111 | 52 | 1.000 | 147.34 |
| **100,000** | NumPy Exact | 8.395 | 10.257 | 116 | 1.000 | 146.48 |
| **100,000** | **JobLens C++ HNSW (FP32)** | **0.498** | **1.021** | **1,917** | **1.000** | **162.80** |
| **100,000** | **JobLens C++ HNSW (INT8)** | **0.450** | **1.234** | **1,548** | **0.971** | **53.31** |
| **100,000** | FAISS `IndexHNSWFlat` | 0.211 | 0.686 | 3,366 | 0.998 | — |

> **Key takeaway:** At 100k vectors, JobLens HNSW FP32 is **36x faster than C++ BruteForce** and **17x faster than NumPy** at 100% Recall@10, while **INT8 quantization cuts total memory by 3.05x** (`162.8 MB → 53.3 MB`) at 97.1% Recall@10.

![Scale Latency](benchmarks/charts/scale_latency.png)
![Memory Quantization](benchmarks/charts/memory_quantization.png)

### 2. Engineering Design Decisions Validated by Benchmarks

- **HNSW Algorithm 4 Diversity Heuristic vs. Naive Pruning (`N = 8,000`, 25 tight clusters, `M = 8`):**
  - Naive closest-M pruning (`use_heuristic=False`): **`0.368` Recall@10** (edges trap search inside clusters)
  - Diversity heuristic (`use_heuristic=True`): **`0.919` Recall@10** (**+55.1 percentage points**)
- **In-Graph Filtered HNSW vs. Naive Post-Filtering (`N = 20,000`, `dim = 128`):**
  - At **10% selectivity**: Post-Filtering `0.430` Recall@10 vs. **In-Graph HNSW `1.000` Recall@10**
  - At **2% selectivity**: Post-Filtering **`0.094` Recall@10** (`0.145 ms`) vs. **In-Graph HNSW `1.000` Recall@10 (`0.136 ms`)**
- **GIL-Released Multi-Threaded Batch Search (`N = 30,000 × 384d`, 600 queries):**
  - 1 thread: `2,860 QPS` (`1.00x`) → 2 threads: `5,510 QPS` (`1.93x`) → **4 threads: `9,319 QPS` (`3.26x`)**
- **O(1) Generation-Stamped `VisitedTracker`:** Eliminated per-insert/per-query `std::vector` zero-fills (saving ~40 GB of transient allocations over 100k inserts and nearly doubling unit test speed).

![Filtered Search Recall](benchmarks/charts/filtered_search_recall.png)
![Thread Scaling](benchmarks/charts/thread_scaling.png)

### 3. Relevance Evaluation (`benchmarks/eval_harness.py`)

Evaluated on the curated 120-posting multi-track engineering corpus with 10 mixed-profile & metadata-filtered candidate queries (`graded relevance 0–3`):
- **Recall@5:** `0.90` | **Recall@10:** `0.90` | **MRR@10:** `0.80` | **NDCG@10:** `0.90`

> To evaluate on your own real job postings, import a Kaggle/LinkedIn CSV or JSONL file via `python scripts/load_dataset.py --dataset path/to/jobs.csv` and enable semantic embeddings with `JOBLENS_EMBEDDER=st`.

---

## Quickstart

### 1. Start the Backend (Local)

```bash
# 1. Install & compile the C++17 HNSW extension
pip install --no-build-isolation -e ".[dev]"

# 2. Seed the curated 120-job corpus + default resume + persist HNSW index
python scripts/load_dataset.py --count 120 --reset

# 3. Start the FastAPI server
uvicorn joblens.api:app --host 127.0.0.1 --port 8000
```

*(On Windows, you can also use `.\scripts\dev.ps1 seed`, `.\scripts\dev.ps1 run`, `.\scripts\dev.ps1 test`, `.\scripts\dev.ps1 bench`, `.\scripts\dev.ps1 ext`.)*

### 2. Load the Chrome Extension (Manifest V3)

The extension is pre-built into `extension/dist/` (or rebuild anytime with `cd extension && npm install && npm run build`):

1. Open Chrome and navigate to `chrome://extensions`
2. Enable **Developer mode** (top-right toggle)
3. Click **Load unpacked** and select the `joblens/extension/dist` folder
4. Open any job posting on **LinkedIn**, **Naukri**, or **Indeed** — the **JobLens** side panel appears automatically on the right edge!
5. Open the **Resume** tab in the panel (or click the JobLens toolbar icon) to paste/upload your resume and sync it to `http://127.0.0.1:8000`.

### 3. Production Stack with Docker Compose (PostgreSQL 16 + Redis 7)

```bash
docker compose up --build -d
```

---

## Testing, Linting & Benchmarks

```bash
pytest -v                                        # 14 C++17 + FastAPI + Extension API tests
ruff check src tests scripts benchmarks          # Zero lint warnings
python benchmarks/run_benchmarks.py --scales 10000 50000 100000
python benchmarks/eval_harness.py
cd extension && npm run typecheck && npm run build
```

---

## Suggested Resume Entry (Backed by Verified Measurements)

> **JobLens — AI Career Intelligence Chrome Extension & C++17 Vector Search Engine**  
> *C++17, pybind11, Python, FastAPI, PostgreSQL, Redis, React, TypeScript, Docker*
> - Built a Manifest V3 Chrome extension (React, TypeScript, Shadow DOM) that delivers instant resume match scores, Apply-or-Skip triage, grounded resume tailoring, and skill-gap analytics directly inside LinkedIn, Naukri, and Indeed.
> - Implemented a custom C++17 HNSW vector search engine exposed via `pybind11` featuring AVX2+FMA SIMD cosine kernels, INT8 scalar quantization (3.05x memory reduction at 0.971 Recall@10), Algorithm 4 diversity pruning (+55% recall on clustered data), and in-graph filtered search (1.000 vs. 0.094 Recall@10 over post-filtering at 2% selectivity).
> - Achieved 0.50 ms p50 / 1.02 ms p95 search latency at 100,000 × 384-d vectors (36x faster than exact C++ search, 1.000 Recall@10) and 9,319 QPS (3.26x speedup) using GIL-released multi-threaded batch search.
> - Engineered a production FastAPI backend with SQLAlchemy 2.0 (PostgreSQL/SQLite), Redis/in-memory TTL caching with O(1) generation invalidation, API-key write auth, rate limiting, Prometheus `/metrics`, Docker Compose, and GitHub Actions CI.

See [`docs/INTERVIEW_GUIDE.md`](docs/INTERVIEW_GUIDE.md) for a deep-dive Q&A walkthrough covering HNSW internals, SIMD, INT8 quantization, filtered search, and C++/Python FFI tradeoffs.
