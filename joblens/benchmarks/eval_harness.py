"""Hand-labeled graded relevance evaluation harness (Recall@K, MRR@10, NDCG@10).

Evaluates Vector-Only vs. Hybrid (Vector + Skill Overlap) ranking on realistic,
mixed-profile candidate resumes with explicit graded relevance judgments (0..3)
and metadata filter constraints.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from joblens.embedder import create_embedder  # noqa: E402
from joblens.engine import JobSearchEngine, SearchFilters  # noqa: E402
from joblens.models import JobPosting  # noqa: E402
from joblens.skills import extract_skills  # noqa: E402
from scripts.load_dataset import build_curated_corpus  # noqa: E402

# 12 diverse, realistic candidate resumes including tricky mixed-profile & transition queries
EVAL_QUERIES: list[dict[str, Any]] = [
    {
        "name": "cpp_systems_core",
        "resume": (
            "C++17 Systems Engineer with 4 years experience building low-latency storage engines, "
            "SIMD AVX2 kernels, multithreading, Linux profiling, pybind11, PostgreSQL, REST APIs, and gtest."
        ),
        "relevant_tracks": {"cpp_backend": 3, "ai_search": 1, "security_backend": 1},
        "filters": {},
    },
    {
        "name": "python_fastapi_backend",
        "resume": (
            "Backend Engineer specializing in Python, FastAPI, SQLAlchemy, PostgreSQL, Redis, Kafka, "
            "Docker, AWS, OAuth2 JWT authentication, Prometheus metrics, and pytest integration testing."
        ),
        "relevant_tracks": {"python_backend": 3, "security_backend": 1, "ai_search": 1},
        "filters": {},
    },
    {
        "name": "cpp_transitioning_to_ai_search",
        "resume": (
            "Mixed-profile C++17 & Python engineer who built an HNSW vector database with FAISS benchmarks, "
            "PyTorch embeddings, NumPy, FastAPI, RAG pipelines, and Kubernetes deployments."
        ),
        "relevant_tracks": {"ai_search": 3, "cpp_backend": 2, "python_backend": 1},
        "filters": {},
    },
    {
        "name": "remote_senior_cpp_filtered",
        "resume": (
            "Senior C++20 distributed storage engineer experienced in Linux, concurrency, gRPC, Docker, "
            "Kubernetes, PostgreSQL, and low-latency performance optimization."
        ),
        "relevant_tracks": {"cpp_backend": 3, "infra_sre": 1},
        "filters": {"remote": True, "seniority": "senior"},
    },
    {
        "name": "sre_k8s_platform",
        "resume": (
            "Site Reliability Engineer with 5 years running multi-region Kubernetes, Terraform, AWS, GCP, "
            "Linux, Go, Envoy load balancing, CI/CD GitHub Actions, Prometheus, and Grafana observability."
        ),
        "relevant_tracks": {"infra_sre": 3, "python_backend": 1},
        "filters": {},
    },
    {
        "name": "security_ml_hybrid",
        "resume": (
            "Security Backend Engineer experienced in OAuth2, JWT, RBAC, TLS cryptography, Python threat "
            "detection machine learning, Kafka telemetry streams, Elasticsearch, C++, and Docker."
        ),
        "relevant_tracks": {"security_backend": 3, "python_backend": 1, "cpp_backend": 1},
        "filters": {},
    },
    {
        "name": "frontend_react_ts",
        "resume": (
            "Frontend Software Engineer with 3 years building React, TypeScript, Next.js, Tailwind CSS, "
            "GraphQL, WebSockets, design systems, and Manifest V3 Chrome extensions."
        ),
        "relevant_tracks": {"frontend_ui": 3},
        "filters": {},
    },
    {
        "name": "junior_python_no_k8s",
        "resume": (
            "Junior Python developer with 1 year experience building FastAPI and Flask REST APIs, SQLite, "
            "PostgreSQL, SQL, Git, and unit testing with pytest. Learning Redis and Docker."
        ),
        "relevant_tracks": {"python_backend": 3},
        "filters": {"seniority": "junior"},
    },
    {
        "name": "ml_retrieval_rag",
        "resume": (
            "Applied ML Engineer focusing on NLP, semantic search, BM25 hybrid retrieval, HuggingFace "
            "Transformers, PyTorch, sentence-transformers embeddings, Qdrant vector databases, and Python."
        ),
        "relevant_tracks": {"ai_search": 3, "python_backend": 1},
        "filters": {},
    },
    {
        "name": "fullstack_to_backend_transition",
        "resume": (
            "Full-stack engineer shifting to backend: TypeScript, React, Node.js, Python, FastAPI, "
            "PostgreSQL, Redis, REST APIs, Docker, and GitHub Actions CI/CD."
        ),
        "relevant_tracks": {"python_backend": 3, "frontend_ui": 2},
        "filters": {},
    },
]


def dcg_at_k(rels: list[int], k: int) -> float:
    return sum((2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(rels[:k]))


def ndcg_at_k(retrieved_rels: list[int], ideal_rels: list[int], k: int) -> float:
    ideal = dcg_at_k(sorted(ideal_rels, reverse=True), k)
    if ideal == 0.0:
        return 0.0
    return dcg_at_k(retrieved_rels, k) / ideal


def run_evaluation(embedder_backend: str = "lexical") -> dict[str, Any]:
    corpus = build_curated_corpus(120)
    embedder = create_embedder(backend=embedder_backend, dim=384)
    engine = JobSearchEngine(embedder=embedder, index_path=None, quantization="fp32")

    orm_rows: list[JobPosting] = []
    track_by_id: dict[int, str] = {}
    for i, item in enumerate(corpus, start=1):
        skills = extract_skills(f"{item['title']}\n{item['description']}")
        row = JobPosting(
            id=i,
            title=item["title"],
            company=item["company"],
            location=item["location"],
            remote=item["remote"],
            seniority=item["seniority"],
            salary_min=item["salary_min"],
            salary_max=item["salary_max"],
            portal=item["portal"],
            source_url=item["source_url"],
            description=item["description"],
            skills_csv="|".join(skills),
        )
        orm_rows.append(row)
        track_by_id[i] = item["track"]

    engine.upsert_jobs_bulk(orm_rows, persist=False)

    def _eval_mode(alpha: float) -> dict[str, float]:
        recalls_5: list[float] = []
        recalls_10: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []

        for q in EVAL_QUERIES:
            flt = SearchFilters(**q["filters"])
            res = engine.search_jobs(
                resume_text=q["resume"],
                top_k=10,
                filters=flt,
                use_hnsw=True,
                alpha=alpha,
            )
            rel_map: dict[str, int] = q["relevant_tracks"]

            # Ideal pool respects metadata filters
            eligible_rels = [
                rel_map.get(track_by_id[m.id], 0)
                for m in engine._jobs.values()
                if flt.matches(m)
            ]
            total_strong = sum(1 for r in eligible_rels if r >= 2)
            retrieved_rels = [rel_map.get(track_by_id[m["job_id"]], 0) for m in res["matches"]]

            if total_strong > 0:
                hits_5 = sum(1 for r in retrieved_rels[:5] if r >= 2)
                hits_10 = sum(1 for r in retrieved_rels[:10] if r >= 2)
                recalls_5.append(hits_5 / min(5, total_strong))
                recalls_10.append(hits_10 / min(10, total_strong))
            else:
                recalls_5.append(1.0)
                recalls_10.append(1.0)

            rr = 0.0
            for idx, r in enumerate(retrieved_rels[:10]):
                if r >= 2:
                    rr = 1.0 / (idx + 1)
                    break
            mrrs.append(rr)
            ndcgs.append(ndcg_at_k(retrieved_rels, eligible_rels, 10))

        return {
            "recall@5": round(sum(recalls_5) / len(recalls_5), 4),
            "recall@10": round(sum(recalls_10) / len(recalls_10), 4),
            "mrr@10": round(sum(mrrs) / len(mrrs), 4),
            "ndcg@10": round(sum(ndcgs) / len(ndcgs), 4),
        }

    return {
        "embedder": embedder.name,
        "corpus_size": len(corpus),
        "queries": len(EVAL_QUERIES),
        "vector_only_alpha_1_0": _eval_mode(alpha=1.0),
        "hybrid_alpha_0_65": _eval_mode(alpha=0.65),
        "skill_heavy_alpha_0_35": _eval_mode(alpha=0.35),
        "note": (
            "Evaluated on curated multi-track engineering corpus with graded relevance labels (0-3) "
            "and mixed-profile + filtered queries. For production resume claims, also evaluate on "
            "your own hand-labeled real LinkedIn/Naukri postings via scripts/load_dataset.py --dataset."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JobLens relevance evaluation harness.")
    parser.add_argument("--embedder", default="lexical", choices=["lexical", "st"])
    parser.add_argument("--out", default="benchmarks/eval_results.json")
    args = parser.parse_args()

    results = run_evaluation(embedder_backend=args.embedder)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
