"""Dataset loader & realistic tech job corpus seeder for JobLens.

Supports:
1. Importing real job postings from CSV/JSONL files (e.g., Kaggle LinkedIn/SWE datasets)
2. Seeding a curated 120-posting realistic multi-domain engineering corpus + default resume profile
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from sqlalchemy import select

from joblens.config import get_settings
from joblens.db import Database
from joblens.embedder import create_embedder
from joblens.engine import JobSearchEngine
from joblens.models import CandidateProfile, JobPosting
from joblens.skills import extract_skills

DEFAULT_RESUME = """
Backend & Systems Software Engineer (3+ years experience)
Summary: Software Engineer specializing in C++17, Python, FastAPI, SQL, REST APIs, PostgreSQL, Linux, and low-latency search systems.

Experience & Projects:
- Built JobLens, a custom C++17 HNSW vector search engine with AVX2 SIMD distance kernels, int8 quantization, in-graph filtered search, and pybind11 Python bindings achieving sub-millisecond p95 query latency.
- Designed high-throughput FastAPI and PostgreSQL REST APIs with JWT authentication, RBAC security, SQLAlchemy ORM, and unit/integration testing using pytest.
- Implemented thread-safe in-memory caching, Prometheus metrics observability, and concurrent multi-threaded batch processing pipelines in C++ and Python.
- Built PhishGuard machine learning classification service using Python, scikit-learn, and NumPy; explored NLP and Transformers with PyTorch.

Skills: C++, Python, SQL, FastAPI, REST APIs, PostgreSQL, SQLite, Linux, Git, pybind11, SIMD, Concurrency, Authentication & Security, Testing, PyTorch, NumPy, Vector Databases.
""".strip()

# Curated realistic role archetypes across backend, C++ systems, AI/search, infra/SRE, security, frontend
_ROLE_TEMPLATES: list[dict[str, Any]] = [
    {
        "track": "cpp_backend",
        "titles": [
            "C++ Backend Engineer",
            "Senior C++ Systems Engineer",
            "Low-Latency C++ Software Engineer",
            "Database Storage Engine Engineer (C++)",
            "Vector Search Core Engineer (C++/Python)",
            "Distributed Storage C++ Developer",
        ],
        "companies": [
            "Microsoft", "Bloomberg", "Databricks", "Cloudflare", "ClickHouse",
            "NVIDIA", "Redis", "Snowflake", "MongoDB", "Uber", "Amazon", "Google",
        ],
        "locations": [
            ("Bengaluru, India", False), ("Hyderabad, India", False), ("Seattle, WA", False),
            ("Remote (Global)", True), ("London, UK", False), ("Remote (US/India)", True),
        ],
        "seniorities": ["mid", "senior", "staff"],
        "salary_range": (135000, 215000),
        "core_desc": (
            "Design and optimize high-throughput, low-latency backend services and storage engines in modern C++17/C++20 on Linux. "
            "Work closely on memory layout, multithreading, concurrency, SIMD vectorization (AVX2), profiling, and SQL/PostgreSQL persistence. "
            "Build clean REST APIs and gRPC interfaces, integrate C++ libraries with Python via pybind11, and deploy containerized workloads with Docker and Kubernetes. "
            "Strong foundation in data structures, algorithms, system design, authentication & security, and automated unit testing (gtest/pytest). 3+ years experience."
        ),
    },
    {
        "track": "python_backend",
        "titles": [
            "Backend Software Engineer (Python / FastAPI)",
            "Senior Python Distributed Systems Engineer",
            "API Platform Engineer (Python, PostgreSQL, Redis)",
            "Backend Engineer - Payments & Core APIs",
            "Software Engineer, Backend Services",
            "Platform Backend Engineer",
        ],
        "companies": [
            "Stripe", "Razorpay", "Atlassian", "DoorDash", "Airbnb",
            "Dropbox", "Swiggy", "Flipkart", "Postman", "Shopify", "PayPal", "Intuit",
        ],
        "locations": [
            ("Bengaluru, India", False), ("Remote", True), ("San Francisco, CA", False),
            ("Pune, India", False), ("New York, NY", False), ("Remote (India)", True),
        ],
        "seniorities": ["junior", "mid", "senior"],
        "salary_range": (110000, 185000),
        "core_desc": (
            "Own end-to-end backend microservices using Python, FastAPI, SQLAlchemy, PostgreSQL, and Redis caching. "
            "Architect fault-tolerant REST APIs and event-driven pipelines using Kafka and RabbitMQ. "
            "Implement OAuth2/JWT authentication & security, rate limiting, Prometheus observability, and CI/CD pipelines on AWS with Docker and Kubernetes. "
            "Write thorough pytest integration tests and collaborate on scalable system design. 2+ years experience."
        ),
    },
    {
        "track": "ai_search",
        "titles": [
            "AI Search & Vector Database Engineer",
            "Applied ML Engineer - Retrieval & RAG",
            "Search Ranking & Embeddings Engineer",
            "ML Infrastructure Engineer (C++ / PyTorch)",
            "NLP & Semantic Search Backend Engineer",
            "LLM Platform Backend Engineer",
        ],
        "companies": [
            "Qdrant", "Pinecone", "Cohere", "Perplexity", "Anthropic",
            "Hugging Face", "Scale AI", "Meta", "OpenAI", "Elasticsearch", "Weaviate", "Adobe",
        ],
        "locations": [
            ("Remote", True), ("San Francisco, CA", False), ("Bengaluru, India", False),
            ("New York, NY", False), ("Remote (Global)", True), ("Seattle, WA", False),
        ],
        "seniorities": ["mid", "senior", "staff"],
        "salary_range": (150000, 240000),
        "core_desc": (
            "Build production retrieval, semantic search, and RAG pipelines powered by dense embeddings, HNSW vector databases, FAISS, and hybrid BM25/vector ranking. "
            "Train and serve PyTorch and HuggingFace Transformers models with Python, FastAPI, NumPy, and C++ inference extensions (pybind11). "
            "Optimize recall@k, p95 query latency, quantization, and distributed sharding on Kubernetes and AWS with Prometheus monitoring. 3+ years experience."
        ),
    },
    {
        "track": "infra_sre",
        "titles": [
            "Site Reliability Engineer (Kubernetes & Go)",
            "Cloud Infrastructure Engineer",
            "Distributed Systems & DevOps Engineer",
            "Platform Reliability Engineer",
        ],
        "companies": [
            "Datadog", "HashiCorp", "Netflix", "GitHub", "Grafana Labs", "AWS", "Google Cloud", "Confluent",
        ],
        "locations": [
            ("Remote", True), ("Austin, TX", False), ("Bengaluru, India", False), ("Dublin, Ireland", False),
        ],
        "seniorities": ["mid", "senior"],
        "salary_range": (130000, 200000),
        "core_desc": (
            "Operate multi-region cloud infrastructure on AWS and GCP using Kubernetes, Terraform, Docker, Linux, Bash, and Go/Python automation. "
            "Design high-availability load balancing (Envoy/Nginx), CI/CD pipelines with GitHub Actions, Prometheus and Grafana observability, and incident response automation. "
            "Strong TCP/IP networking, PostgreSQL reliability, and security hardening. 4+ years experience."
        ),
    },
    {
        "track": "security_backend",
        "titles": [
            "Security Software Engineer (Backend & Auth)",
            "Application Security & Identity Engineer",
            "Threat Detection ML & Backend Engineer",
            "Cloud Security Platform Engineer",
        ],
        "companies": [
            "CrowdStrike", "Palo Alto Networks", "Okta", "Cloudflare", "Microsoft", "Zscaler", "SentinelOne", "Cisco",
        ],
        "locations": [
            ("Remote", True), ("Bengaluru, India", False), ("Hyderabad, India", False), ("Reston, VA", False),
        ],
        "seniorities": ["mid", "senior"],
        "salary_range": (125000, 195000),
        "core_desc": (
            "Build authentication, OAuth2/JWT authorization, RBAC, TLS security controls, and real-time threat classification pipelines in Python, C++, and Go. "
            "Analyze large telemetry streams with Kafka, PostgreSQL, Redis, Elasticsearch, and machine learning models. "
            "Deploy hardened Docker containers on Kubernetes with automated security testing and CI/CD. 3+ years experience."
        ),
    },
    {
        "track": "frontend_ui",
        "titles": [
            "Senior Frontend Engineer (React & TypeScript)",
            "UI Product Engineer (Next.js / Tailwind)",
            "Design Systems Frontend Developer",
            "Web Platform Engineer (React)",
        ],
        "companies": [
            "Figma", "Linear", "Vercel", "Canva", "Notion", "Atlassian", "Airbnb", "Shopify",
        ],
        "locations": [
            ("Remote", True), ("San Francisco, CA", False), ("Bengaluru, India", False), ("Sydney, Australia", False),
        ],
        "seniorities": ["junior", "mid", "senior"],
        "salary_range": (105000, 175000),
        "core_desc": (
            "Craft responsive web applications and design systems using React, TypeScript, JavaScript, Tailwind CSS, HTML/CSS, and GraphQL/REST APIs. "
            "Focus on accessibility, WebSockets state sync, frontend performance profiling, browser extensions, and component testing. 2+ years experience."
        ),
    },
]

_PORTALS = ["linkedin", "naukri", "indeed"]


def build_curated_corpus(count: int = 120) -> list[dict[str, Any]]:
    """Build a deterministic, realistic 120-posting corpus covering 6 distinct engineering tracks."""
    jobs: list[dict[str, Any]] = []
    idx = 0
    while len(jobs) < count:
        tmpl = _ROLE_TEMPLATES[idx % len(_ROLE_TEMPLATES)]
        t_idx = idx // len(_ROLE_TEMPLATES)
        title = tmpl["titles"][t_idx % len(tmpl["titles"])]
        company = tmpl["companies"][(t_idx * 3 + idx) % len(tmpl["companies"])]
        location, remote = tmpl["locations"][(t_idx + idx) % len(tmpl["locations"])]
        seniority = tmpl["seniorities"][t_idx % len(tmpl["seniorities"])]
        sal_lo, sal_hi = tmpl["salary_range"]
        bump = (t_idx % 4) * 8000
        portal = _PORTALS[idx % len(_PORTALS)]

        extra_focus = [
            "You will lead architecture reviews, optimize tail latency, and mentor peers.",
            "Hands-on ownership from schema design and benchmarking to production rollout.",
            "Collaborate across product and infrastructure teams to ship measurable reliability wins.",
            "Strong focus on clean abstractions, observability, and reproducible performance benchmarks.",
        ][t_idx % 4]

        slug = f"{company}-{title}".lower().replace(" ", "-").replace("/", "-").replace("+", "p")
        jobs.append(
            {
                "title": title,
                "company": company,
                "location": location,
                "remote": remote,
                "seniority": seniority,
                "salary_min": sal_lo + bump,
                "salary_max": sal_hi + bump,
                "portal": portal,
                "source_url": f"https://www.{portal}.com/jobs/view/{100000 + idx}-{slug[:40]}",
                "description": f"{title} at {company} ({location}). {tmpl['core_desc']} {extra_focus}",
                "track": tmpl["track"],
            }
        )
        idx += 1
    return jobs


def load_external_file(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Load real job postings from a CSV or JSONL dataset (e.g., Kaggle LinkedIn/SWE postings)."""
    records: list[dict[str, Any]] = []
    suffix = path.suffix.lower()

    def _normalize(raw: dict[str, Any], row_idx: int) -> dict[str, Any] | None:
        title = str(raw.get("title") or raw.get("job_title") or raw.get("position") or "").strip()
        desc = str(raw.get("description") or raw.get("job_description") or raw.get("summary") or "").strip()
        if len(title) < 2 or len(desc) < 20:
            return None
        company = str(raw.get("company") or raw.get("company_name") or raw.get("employer") or "Unknown").strip()
        location = str(raw.get("location") or raw.get("job_location") or "Remote").strip()
        remote_val = raw.get("remote")
        remote = (
            bool(remote_val)
            if isinstance(remote_val, bool)
            else ("remote" in location.lower() or "remote" in desc.lower())
        )
        seniority = str(raw.get("seniority") or raw.get("experience_level") or "mid").strip().lower()
        if seniority not in {"intern", "junior", "mid", "senior", "staff", "lead", "principal"}:
            seniority = "senior" if "senior" in title.lower() else ("junior" if "junior" in title.lower() else "mid")
        portal = str(raw.get("portal") or raw.get("source") or "linkedin").strip().lower()
        source_url = raw.get("source_url") or raw.get("url") or raw.get("job_posting_url")
        sal_min = None
        sal_max = None
        for k in ("salary_min", "min_salary"):
            if raw.get(k):
                try:
                    sal_min = int(float(raw[k]))
                except ValueError:
                    pass
        for k in ("salary_max", "max_salary"):
            if raw.get(k):
                try:
                    sal_max = int(float(raw[k]))
                except ValueError:
                    pass
        return {
            "title": title[:255],
            "company": company[:255],
            "location": location[:255],
            "remote": remote,
            "seniority": seniority,
            "salary_min": sal_min,
            "salary_max": sal_max,
            "portal": portal[:64],
            "source_url": str(source_url)[:1024] if source_url else f"https://dataset.local/job/{row_idx}",
            "description": desc,
        }

    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if not line.strip():
                    continue
                norm = _normalize(json.loads(line), i)
                if norm:
                    records.append(norm)
                if limit and len(records) >= limit:
                    break
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            reader = csv.DictReader(fh)
            for i, row in enumerate(reader):
                norm = _normalize(row, i)
                if norm:
                    records.append(norm)
                if limit and len(records) >= limit:
                    break
    else:
        raise ValueError(f"Unsupported dataset format: {path.suffix} (use .csv or .jsonl)")
    return records


def seed_database(
    dataset_path: str | None = None,
    count: int = 120,
    reset: bool = False,
) -> dict[str, Any]:
    cfg = get_settings()
    db = Database(cfg.database_url)
    db.create_tables()

    items = load_external_file(Path(dataset_path), limit=count) if dataset_path else build_curated_corpus(count)

    with db.session() as session:
        if reset:
            session.query(JobPosting).delete()
            session.commit()

        existing = session.scalar(select(JobPosting.id).limit(1))
        rows: list[JobPosting] = []
        if existing is None or reset:
            for item in items:
                skills = extract_skills(f"{item['title']}\n{item['description']}")
                row = JobPosting(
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
                session.add(row)
                rows.append(row)
            session.commit()
            for r in rows:
                session.refresh(r)

        # Ensure default candidate profile exists so the Chrome extension works immediately
        prof = session.scalar(select(CandidateProfile).where(CandidateProfile.profile_key == "default"))
        if prof is None:
            prof = CandidateProfile(
                profile_key="default",
                full_name="Backend & Systems Candidate",
                target_role="C++ & Python Backend Engineer",
                resume_text=DEFAULT_RESUME,
                skills_csv="|".join(extract_skills(DEFAULT_RESUME)),
            )
            session.add(prof)
            session.commit()

        # Build & persist the C++17 HNSW index
        embedder = create_embedder(cfg.embedder, cfg.vector_dim, cfg.st_model_name)
        engine = JobSearchEngine(
            embedder=embedder,
            index_path=cfg.index_path,
            quantization=cfg.quantization,
            m=cfg.hnsw_m,
            ef_construction=cfg.hnsw_ef_construction,
            ef_search=cfg.hnsw_ef_search,
            use_heuristic=cfg.hnsw_use_heuristic,
        )
        info = engine.load_or_rebuild(session)
        engine.save_index()
        return {
            "seeded_new_jobs": len(rows),
            "indexed_total": info["indexed_jobs"],
            "index_path": cfg.index_path,
            "database_url": cfg.database_url,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed JobLens DB and build C++17 HNSW index.")
    parser.add_argument("--dataset", type=str, default=None, help="Optional real CSV/JSONL job postings file")
    parser.add_argument("--count", type=int, default=120, help="Number of postings to load/seed")
    parser.add_argument("--reset", action="store_true", help="Clear existing job postings before seeding")
    args = parser.parse_args()
    out = seed_database(dataset_path=args.dataset, count=args.count, reset=args.reset)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
