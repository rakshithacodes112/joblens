"""End-to-end tests for the JobLens FastAPI backend and Chrome Extension workflows."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from joblens.api import create_app
from joblens.config import Settings

SAMPLE_RESUME = """
Backend Software Engineer (3+ years experience)
- Built custom C++17 HNSW vector search engine with pybind11, SIMD, and FastAPI REST APIs.
- Designed PostgreSQL and SQLAlchemy backend services with JWT authentication & security.
- Strong Python, C++, SQL, Linux, Git, and pytest experience.
""".strip()

CPP_JOB = {
    "title": "C++ Backend Engineer",
    "company": "Microsoft",
    "location": "Hyderabad, India",
    "remote": False,
    "seniority": "mid",
    "salary_min": 140000,
    "salary_max": 190000,
    "portal": "linkedin",
    "source_url": "https://www.linkedin.com/jobs/view/999001",
    "description": (
        "Build low-latency C++17 and Python backend services on Linux with SQL, PostgreSQL, "
        "REST APIs, authentication & security, Docker, and Kubernetes. 3+ years experience."
    ),
}

FRONTEND_JOB = {
    "title": "Senior Frontend Engineer (React)",
    "company": "DesignCo",
    "location": "Remote",
    "remote": True,
    "seniority": "senior",
    "salary_min": 150000,
    "salary_max": 200000,
    "portal": "linkedin",
    "source_url": "https://www.linkedin.com/jobs/view/999002",
    "description": (
        "Build design systems in React, TypeScript, JavaScript, Tailwind CSS, HTML/CSS, and GraphQL. "
        "5+ years frontend experience."
    ),
}

AI_SEARCH_JOB = {
    "title": "AI Search & Vector Database Engineer",
    "company": "VectorCorp",
    "location": "Remote",
    "remote": True,
    "seniority": "mid",
    "salary_min": 165000,
    "salary_max": 220000,
    "portal": "indeed",
    "source_url": "https://www.indeed.com/viewjob?jk=abc123",
    "description": (
        "Work on HNSW vector databases, RAG pipelines, PyTorch, Transformers, Embeddings, "
        "Python, FastAPI, C++, Docker, and Kubernetes. 2+ years experience."
    ),
}


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    defaults = {
        "database_url": f"sqlite:///{tmp_path / 'test.db'}",
        "index_path": str(tmp_path / "test_index.jbln"),
        "embedder": "lexical",
        "quantization": "fp32",
        "rate_limit_rpm": 500,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_health_stats_and_metrics(tmp_path: Path):
    app = create_app(settings=_make_settings(tmp_path))
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").json()["status"] == "ready"
        assert client.get("/").status_code == 200

        stats = client.get("/api/v1/stats").json()
        assert stats["database_healthy"] is True
        assert stats["engine"]["hnsw"]["quantization"] == "fp32"

        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert "joblens_indexed_vectors" in metrics_res.text


def test_extension_instant_analyze_and_apply_or_skip_triage(tmp_path: Path):
    app = create_app(settings=_make_settings(tmp_path))
    with TestClient(app) as client:
        # Save candidate resume profile
        prof = client.put(
            "/api/v1/profile",
            json={
                "profile_key": "default",
                "full_name": "Rakshitha",
                "target_role": "C++ Backend Engineer",
                "resume_text": SAMPLE_RESUME,
            },
        )
        assert prof.status_code == 200
        assert "C++" in prof.json()["extracted_skills"]

        # Seed corpus so similar-jobs C++ HNSW search returns results
        bulk = client.post("/api/v1/jobs/bulk", json={"jobs": [CPP_JOB, FRONTEND_JOB, AI_SEARCH_JOB]})
        assert bulk.status_code == 201
        assert bulk.json()["created"] == 3

        # 1. Extension instant single-job analysis (direct 1-to-1 + HNSW similar jobs)
        res = client.post(
            "/api/v1/analyze",
            json={
                "title": "C++ Systems Backend Engineer",
                "company": "Microsoft",
                "location": "Bengaluru",
                "portal": "linkedin",
                "description": (
                    "Seeking C++17 backend engineer with Python, SQL, PostgreSQL, REST APIs, "
                    "authentication & security, Docker, and Kubernetes. 3+ years experience."
                ),
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["match_score_pct"] >= 60.0
        assert data["verdict"] in {"Strong match", "Apply"}
        assert "C++" in data["skill_gap"]["matched_skills"]
        assert "Docker" in data["skill_gap"]["missing_skills"]
        assert "Kubernetes" in data["skill_gap"]["missing_skills"]
        assert "never invents experience" in data["tailoring"]["grounded_notice"].lower()
        assert len(data["tailoring"]["suggestions"]) >= 1
        assert len(data["similar_jobs"]) >= 1

        # Second identical analyze call should hit cache
        res2 = client.post(
            "/api/v1/analyze",
            json={
                "title": "C++ Systems Backend Engineer",
                "company": "Microsoft",
                "location": "Bengaluru",
                "portal": "linkedin",
                "description": (
                    "Seeking C++17 backend engineer with Python, SQL, PostgreSQL, REST APIs, "
                    "authentication & security, Docker, and Kubernetes. 3+ years experience."
                ),
            },
        )
        assert res2.json()["cached"] is True

        # 2. Extension "Apply or Skip?" batch triage
        triage = client.post(
            "/api/v1/analyze/batch",
            json={
                "jobs": [
                    {"title": FRONTEND_JOB["title"], "company": FRONTEND_JOB["company"], "description": FRONTEND_JOB["description"]},
                    {"title": CPP_JOB["title"], "company": CPP_JOB["company"], "description": CPP_JOB["description"]},
                ]
            },
        )
        assert triage.status_code == 200
        t_data = triage.json()
        assert t_data["items"][0]["title"] == "C++ Backend Engineer"
        assert t_data["items"][0]["match_score_pct"] > t_data["items"][1]["match_score_pct"]
        assert t_data["summary"]["total"] == 2


def test_cross_job_skill_gap_intelligence_and_tracker_funnel(tmp_path: Path):
    app = create_app(settings=_make_settings(tmp_path))
    with TestClient(app) as client:
        client.put("/api/v1/profile", json={"resume_text": SAMPLE_RESUME})
        client.post("/api/v1/jobs/bulk", json={"jobs": [CPP_JOB, AI_SEARCH_JOB]})

        # Skill gap intelligence for AI transition
        intel = client.get("/api/v1/intelligence/skill-gaps", params={"role": "AI"})
        assert intel.status_code == 200
        idata = intel.json()
        assert idata["analyzed_jobs"] >= 1
        missing_names = [m["skill"] for m in idata["top_missing_skills"]]
        assert "PyTorch" in missing_names or "RAG" in missing_names or "Kubernetes" in missing_names

        # Save job from extension -> auto-creates application & indexes job
        a1 = client.post(
            "/api/v1/applications",
            json={
                "job_title": "Distributed C++ Engineer",
                "company": "Cloudflare",
                "portal": "linkedin",
                "description": "C++20, Linux, networking, SIMD, gRPC, Kubernetes backend role.",
                "match_score": 84.0,
                "verdict": "Strong match",
                "status": "saved",
            },
        )
        assert a1.status_code == 201
        app_id = a1.json()["id"]
        assert a1.json()["job_id"] is not None  # indexed into DB & C++ HNSW

        a2 = client.post(
            "/api/v1/applications",
            json={
                "job_title": "Backend Engineer",
                "company": "Stripe",
                "portal": "linkedin",
                "match_score": 76.0,
                "verdict": "Apply",
                "status": "applied",
                "index_job": False,
            },
        )
        assert a2.status_code == 201

        # Update status saved -> interview
        patch = client.patch(f"/api/v1/applications/{app_id}", json={"status": "interview", "notes": "Tech screen passed"})
        assert patch.status_code == 200
        assert patch.json()["status"] == "interview"

        funnel = client.get("/api/v1/applications/funnel").json()
        assert funnel["total"] == 2
        assert funnel["stages"]["interview"] == 1
        assert funnel["stages"]["applied"] == 1
        assert funnel["conversion"]["interview_rate_pct"] == 50.0


def test_filtered_hnsw_match_and_cache_invalidation(tmp_path: Path):
    app = create_app(settings=_make_settings(tmp_path))
    with TestClient(app) as client:
        client.put("/api/v1/profile", json={"resume_text": SAMPLE_RESUME})
        client.post("/api/v1/jobs/bulk", json={"jobs": [CPP_JOB, FRONTEND_JOB, AI_SEARCH_JOB]})

        # Filter: remote=True, min_salary=160000
        m1 = client.post(
            "/api/v1/match",
            json={"remote": True, "min_salary": 160000, "top_k": 5, "use_hnsw": True},
        )
        assert m1.status_code == 200
        body1 = m1.json()
        assert body1["cached"] is False
        assert all(item["remote"] is True for item in body1["matches"])
        assert len(body1["matches"]) == 2  # FRONTEND_JOB (200k) and AI_SEARCH_JOB (220k)

        # Second identical query hits cache
        m2 = client.post(
            "/api/v1/match",
            json={"remote": True, "min_salary": 160000, "top_k": 5, "use_hnsw": True},
        )
        assert m2.json()["cached"] is True

        # Deleting a job invalidates cache automatically
        del_id = body1["matches"][0]["job_id"]
        assert client.delete(f"/api/v1/jobs/{del_id}").status_code == 200

        m3 = client.post(
            "/api/v1/match",
            json={"remote": True, "min_salary": 160000, "top_k": 5, "use_hnsw": True},
        )
        assert m3.json()["cached"] is False
        assert len(m3.json()["matches"]) == 1

        # Batch multi-threaded search endpoint
        batch = client.post("/api/v1/match/batch", json={"resumes": [SAMPLE_RESUME, "React TypeScript"], "top_k": 2})
        assert batch.status_code == 200
        assert len(batch.json()["results"]) == 2


def test_api_key_auth_and_rate_limit(tmp_path: Path):
    app = create_app(settings=_make_settings(tmp_path, api_key="super-secret", rate_limit_rpm=5))
    with TestClient(app) as client:
        # Write without API key rejected
        r_unauth = client.post("/api/v1/jobs", json=CPP_JOB)
        assert r_unauth.status_code == 401

        # Write with API key accepted
        r_auth = client.post("/api/v1/jobs", json=CPP_JOB, headers={"X-API-Key": "super-secret"})
        assert r_auth.status_code == 201

        # Exhaust rate limiter
        statuses = [client.get("/api/v1/jobs").status_code for _ in range(8)]
        assert 429 in statuses


def test_index_persists_across_server_restart(tmp_path: Path):
    cfg = _make_settings(tmp_path, quantization="int8")

    # First server lifecycle: insert jobs and persist C++ HNSW binary file
    app1 = create_app(settings=cfg)
    with TestClient(app1) as c1:
        c1.put("/api/v1/profile", json={"resume_text": SAMPLE_RESUME})
        c1.post("/api/v1/jobs/bulk", json={"jobs": [CPP_JOB, FRONTEND_JOB, AI_SEARCH_JOB]})
        before = c1.post("/api/v1/match", json={"top_k": 3}).json()["matches"]

    assert Path(cfg.index_path).is_file()

    # Second server lifecycle: loads persisted C++ HNSW index without rebuilding from scratch
    app2 = create_app(settings=cfg)
    with TestClient(app2) as c2:
        after = c2.post("/api/v1/match", json={"top_k": 3}).json()["matches"]
        assert [m["job_id"] for m in before] == [m["job_id"] for m in after]
        assert c2.get("/api/v1/stats").json()["engine"]["hnsw"]["quantization"] == "int8"
