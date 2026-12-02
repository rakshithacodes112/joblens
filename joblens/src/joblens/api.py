"""FastAPI application serving the JobLens Chrome Extension and C++17 vector search engine."""

from __future__ import annotations

import time
from collections import Counter
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from joblens import __version__
from joblens.cache import BaseCache, create_cache
from joblens.config import Settings, get_settings
from joblens.db import Database
from joblens.embedder import BaseEmbedder, create_embedder
from joblens.engine import JobSearchEngine, SearchFilters
from joblens.models import Application, CandidateProfile, JobPosting
from joblens.observability import MetricsTracker, TokenBucketRateLimiter, verify_write_api_key
from joblens.schemas import (
    AnalyzeBatchRequest,
    AnalyzeJobRequest,
    ApplicationCreate,
    ApplicationOut,
    ApplicationUpdate,
    JobBulkCreate,
    JobCreate,
    JobOut,
    MatchBatchRequest,
    MatchSearchRequest,
    ProfileOut,
    ProfileUpsert,
)
from joblens.skills import extract_skills

FUNNEL_STAGES = ["saved", "applied", "screening", "interview", "offer", "rejected"]


def _job_to_out(row: JobPosting) -> JobOut:
    skills = [s for s in row.skills_csv.split("|") if s] if row.skills_csv else []
    return JobOut(
        id=row.id,
        title=row.title,
        company=row.company,
        location=row.location,
        remote=bool(row.remote),
        seniority=row.seniority,
        salary_min=row.salary_min,
        salary_max=row.salary_max,
        portal=row.portal,
        source_url=row.source_url,
        description=row.description,
        skills=skills,
        created_at=row.created_at,
    )


def _profile_to_out(row: CandidateProfile) -> ProfileOut:
    skills = [s for s in row.skills_csv.split("|") if s] if row.skills_csv else extract_skills(row.resume_text)
    return ProfileOut(
        profile_key=row.profile_key,
        full_name=row.full_name,
        target_role=row.target_role,
        resume_text=row.resume_text,
        extracted_skills=skills,
        updated_at=row.updated_at,
    )


def _app_to_out(row: Application) -> ApplicationOut:
    return ApplicationOut(
        id=row.id,
        job_id=row.job_id,
        job_title=row.job_title,
        company=row.company,
        portal=row.portal,
        source_url=row.source_url,
        match_score=row.match_score,
        verdict=row.verdict,
        status=row.status,
        notes=row.notes,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def create_app(
    settings: Settings | None = None,
    embedder: BaseEmbedder | None = None,
    cache: BaseCache | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    db = Database(cfg.database_url)
    db.create_tables()

    emb = embedder or create_embedder(
        backend=cfg.embedder,
        dim=cfg.vector_dim,
        model_name=cfg.st_model_name,
    )
    query_cache = cache or create_cache(
        redis_url=cfg.redis_url,
        max_entries=cfg.cache_max_entries,
        default_ttl=cfg.cache_ttl_seconds,
    )
    engine = JobSearchEngine(
        embedder=emb,
        index_path=cfg.index_path,
        quantization=cfg.quantization,
        m=cfg.hnsw_m,
        ef_construction=cfg.hnsw_ef_construction,
        ef_search=cfg.hnsw_ef_search,
        use_heuristic=cfg.hnsw_use_heuristic,
        hybrid_alpha=cfg.hybrid_alpha,
        llm_api_key=cfg.llm_api_key,
        llm_base_url=cfg.llm_base_url,
        llm_model=cfg.llm_model,
    )
    metrics = MetricsTracker()
    limiter = TokenBucketRateLimiter(requests_per_minute=cfg.rate_limit_rpm)

    def _sync_gauges() -> None:
        st = engine.stats()
        metrics.indexed_vectors.set(st["indexed_jobs"])
        metrics.index_memory_bytes.set(st["hnsw"]["memory_bytes"])

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        with db.session() as session:
            engine.load_or_rebuild(session)
        _sync_gauges()
        yield
        engine.save_index()

    app = FastAPI(
        title=cfg.app_name,
        version=__version__,
        description=(
            "Extension-first career intelligence backend powered by a custom C++17 HNSW vector "
            "search engine (SIMD AVX2/NEON, int8 quantization, in-graph filtering, GIL-released batch search)."
        ),
        lifespan=lifespan,
    )

    # Expose internals on app.state for tests & diagnostics
    app.state.settings = cfg
    app.state.db = db
    app.state.engine = engine
    app.state.cache = query_cache
    app.state.metrics = metrics

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def observability_and_rate_limit(request: Request, call_next):
        path = request.url.path
        if path not in {"/healthz", "/readyz", "/metrics"}:
            client_ip = request.client.host if request.client else "unknown"
            allowed, remaining = limiter.allow(client_ip)
            if not allowed:
                metrics.http_requests.labels(request.method, path, "429").inc()
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": "Rate limit exceeded. Try again shortly."},
                )
        else:
            remaining = None

        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - t0
        metrics.http_requests.labels(request.method, path, str(response.status_code)).inc()
        metrics.http_latency.labels(path).observe(elapsed)
        if remaining is not None:
            response.headers["X-RateLimit-Remaining"] = str(int(remaining))
        return response

    def require_write_auth(request: Request) -> None:
        verify_write_api_key(request, cfg.api_key)

    def resolve_resume_text(session: Session, inline_resume: str | None, profile_key: str) -> str:
        if inline_resume and inline_resume.strip():
            return inline_resume.strip()
        profile = session.scalar(
            select(CandidateProfile).where(CandidateProfile.profile_key == profile_key)
        )
        if profile is None or not profile.resume_text.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"No resume provided and no saved profile found for '{profile_key}'. "
                    "Save your resume via POST /api/v1/profile or in the Chrome extension."
                ),
            )
        return profile.resume_text

    # ── Status & Observability Endpoints ────────────────────────────────────────

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def root_status_page() -> str:
        st = engine.stats()
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>JobLens Backend — Chrome Extension API</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background:#0b1120; color:#e2e8f0; margin:0; padding:40px; }}
    .card {{ max-width:760px; margin:0 auto; background:#111827; border:1px solid #1f2937; border-radius:16px; padding:32px; }}
    h1 {{ margin:0 0 8px; color:#38bdf8; font-size:26px; }}
    p {{ color:#94a3b8; line-height:1.6; }}
    .grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin:24px 0; }}
    .metric {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:14px; }}
    .metric .label {{ font-size:12px; color:#64748b; text-transform:uppercase; }}
    .metric .val {{ font-size:20px; font-weight:700; color:#f8fafc; margin-top:4px; }}
    a {{ color:#38bdf8; text-decoration:none; margin-right:16px; font-weight:600; }}
    code {{ background:#1e293b; padding:2px 6px; border-radius:4px; color:#7dd3fc; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>JobLens Backend v{__version__}</h1>
    <p>C++17 HNSW Vector Search Engine + FastAPI Career Intelligence Backend powering the <strong>JobLens Chrome Extension</strong> (LinkedIn, Naukri, Indeed).</p>
    <div class="grid">
      <div class="metric"><div class="label">SIMD Backend</div><div class="val">{st['hnsw']['simd_backend']}</div></div>
      <div class="metric"><div class="label">Quantization</div><div class="val">{st['hnsw']['quantization'].upper()}</div></div>
      <div class="metric"><div class="label">Indexed Jobs</div><div class="val">{st['indexed_jobs']}</div></div>
    </div>
    <p>Load the Manifest V3 Chrome extension from <code>extension/dist</code> via <code>chrome://extensions</code> (Developer Mode &rarr; Load unpacked) and connect it to this server.</p>
    <p>
      <a href="/docs">OpenAPI Docs (/docs)</a>
      <a href="/api/v1/stats">Engine Telemetry (/api/v1/stats)</a>
      <a href="/metrics">Prometheus (/metrics)</a>
      <a href="/healthz">Health (/healthz)</a>
    </p>
  </div>
</body>
</html>"""

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    def readyz() -> dict[str, Any]:
        db_ok = db.healthy()
        cache_ok = query_cache.healthy()
        if not db_ok:
            raise HTTPException(status_code=503, detail="Database unreachable")
        return {
            "status": "ready",
            "database": db_ok,
            "cache": {"backend": query_cache.backend_name, "healthy": cache_ok},
            "indexed_jobs": engine.stats()["indexed_jobs"],
        }

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        _sync_gauges()
        return Response(content=metrics.render_prometheus(), media_type="text/plain; version=0.0.4")

    @app.get("/api/v1/stats")
    def api_stats() -> dict[str, Any]:
        return {
            "version": __version__,
            "engine": engine.stats(),
            "cache": query_cache.stats(),
            "database_healthy": db.healthy(),
        }

    # ── Candidate Resume Profile ────────────────────────────────────────────────

    @app.put("/api/v1/profile", response_model=ProfileOut, dependencies=[Depends(require_write_auth)])
    @app.post("/api/v1/profile", response_model=ProfileOut, dependencies=[Depends(require_write_auth)])
    def upsert_profile(payload: ProfileUpsert, session: Session = Depends(db.session_dep)) -> ProfileOut:
        extracted = extract_skills(payload.resume_text)
        skills_csv = "|".join(extracted)
        row = session.scalar(
            select(CandidateProfile).where(CandidateProfile.profile_key == payload.profile_key)
        )
        if row is None:
            row = CandidateProfile(
                profile_key=payload.profile_key,
                full_name=payload.full_name,
                target_role=payload.target_role,
                resume_text=payload.resume_text,
                skills_csv=skills_csv,
            )
            session.add(row)
        else:
            row.full_name = payload.full_name
            row.target_role = payload.target_role
            row.resume_text = payload.resume_text
            row.skills_csv = skills_csv
        session.commit()
        session.refresh(row)
        query_cache.invalidate_all()
        return _profile_to_out(row)

    @app.get("/api/v1/profile", response_model=ProfileOut)
    def get_profile(
        profile_key: str = Query(default="default"),
        session: Session = Depends(db.session_dep),
    ) -> ProfileOut:
        row = session.scalar(select(CandidateProfile).where(CandidateProfile.profile_key == profile_key))
        if row is None:
            raise HTTPException(status_code=404, detail=f"Profile '{profile_key}' not found")
        return _profile_to_out(row)

    # ── Extension Primary Endpoints: Instant Analysis & Apply/Skip Triage ───────

    @app.post("/api/v1/analyze")
    def analyze_job(payload: AnalyzeJobRequest, session: Session = Depends(db.session_dep)) -> dict[str, Any]:
        resume_text = resolve_resume_text(session, payload.resume_text, payload.profile_key)

        saved_job_id: int | None = None
        if payload.save_to_index:
            skills = extract_skills(f"{payload.title}\n{payload.description}")
            row = JobPosting(
                title=payload.title,
                company=payload.company,
                location=payload.location,
                remote="remote" in payload.location.lower() or "remote" in payload.description.lower(),
                seniority="mid",
                portal=payload.portal,
                source_url=payload.source_url,
                description=payload.description,
                skills_csv="|".join(skills),
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            engine.upsert_job(row)
            query_cache.invalidate_all()
            _sync_gauges()
            saved_job_id = row.id

        cache_key = query_cache.make_key(
            "analyze",
            {
                "title": payload.title,
                "company": payload.company,
                "description": payload.description,
                "resume": resume_text,
                "similar_k": payload.similar_k,
                "llm": payload.use_llm_tailoring,
            },
        )
        cached = query_cache.get(cache_key)
        if cached is not None:
            metrics.cache_events.labels("hit").inc()
            cached["cached"] = True
            return cached

        metrics.cache_events.labels("miss").inc()
        result = engine.analyze_single_job(
            resume_text=resume_text,
            title=payload.title,
            company=payload.company,
            description=payload.description,
            location=payload.location,
            portal=payload.portal,
            source_url=payload.source_url,
            similar_k=payload.similar_k,
            use_llm_tailoring=payload.use_llm_tailoring,
        )
        if saved_job_id is not None:
            result["saved_job_id"] = saved_job_id
        result["cached"] = False
        metrics.cpp_search_latency.labels("hnsw").observe(result["telemetry"]["cpp_hnsw_ms"] / 1000.0)
        query_cache.set(cache_key, result)
        return result

    @app.post("/api/v1/analyze/batch")
    def analyze_batch_triage(
        payload: AnalyzeBatchRequest,
        session: Session = Depends(db.session_dep),
    ) -> dict[str, Any]:
        resume_text = resolve_resume_text(session, payload.resume_text, payload.profile_key)
        return engine.analyze_triage_batch(
            resume_text=resume_text,
            jobs=[j.model_dump() for j in payload.jobs],
        )

    # ── Cross-Job Skill Gap Intelligence & Career Transition Insights ───────────

    @app.get("/api/v1/intelligence/skill-gaps")
    def skill_gap_intelligence(
        role: str | None = Query(default=None, description="Optional target role filter, e.g. 'AI Engineer' or 'C++ Backend'"),
        profile_key: str = Query(default="default"),
        limit: int = Query(default=100, ge=1, le=500),
        session: Session = Depends(db.session_dep),
    ) -> dict[str, Any]:
        resume_text = resolve_resume_text(session, None, profile_key)
        return engine.compute_skill_gap_intelligence(
            resume_text=resume_text,
            role_query=role,
            limit_jobs=limit,
        )

    # ── Job Corpus CRUD + C++ HNSW Hybrid Filtered Search ───────────────────────

    @app.post("/api/v1/jobs", response_model=JobOut, status_code=201, dependencies=[Depends(require_write_auth)])
    def create_job(payload: JobCreate, session: Session = Depends(db.session_dep)) -> JobOut:
        skills = extract_skills(f"{payload.title}\n{payload.description}")
        row = JobPosting(
            title=payload.title,
            company=payload.company,
            location=payload.location,
            remote=payload.remote,
            seniority=payload.seniority.lower(),
            salary_min=payload.salary_min,
            salary_max=payload.salary_max,
            portal=payload.portal.lower(),
            source_url=payload.source_url,
            description=payload.description,
            skills_csv="|".join(skills),
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        engine.upsert_job(row)
        query_cache.invalidate_all()
        _sync_gauges()
        return _job_to_out(row)

    @app.post("/api/v1/jobs/bulk", status_code=201, dependencies=[Depends(require_write_auth)])
    def create_jobs_bulk(payload: JobBulkCreate, session: Session = Depends(db.session_dep)) -> dict[str, Any]:
        rows: list[JobPosting] = []
        for item in payload.jobs:
            skills = extract_skills(f"{item.title}\n{item.description}")
            row = JobPosting(
                title=item.title,
                company=item.company,
                location=item.location,
                remote=item.remote,
                seniority=item.seniority.lower(),
                salary_min=item.salary_min,
                salary_max=item.salary_max,
                portal=item.portal.lower(),
                source_url=item.source_url,
                description=item.description,
                skills_csv="|".join(skills),
            )
            session.add(row)
            rows.append(row)
        session.commit()
        for r in rows:
            session.refresh(r)
        count = engine.upsert_jobs_bulk(rows)
        query_cache.invalidate_all()
        _sync_gauges()
        return {"created": count, "ids": [r.id for r in rows]}

    @app.get("/api/v1/jobs", response_model=list[JobOut])
    def list_jobs(
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        portal: str | None = Query(default=None),
        session: Session = Depends(db.session_dep),
    ) -> list[JobOut]:
        stmt = select(JobPosting).order_by(JobPosting.id.desc())
        if portal:
            stmt = stmt.where(JobPosting.portal == portal.lower())
        rows = list(session.scalars(stmt.offset(offset).limit(limit)).all())
        return [_job_to_out(r) for r in rows]

    @app.delete("/api/v1/jobs/{job_id}", dependencies=[Depends(require_write_auth)])
    def delete_job(job_id: int, session: Session = Depends(db.session_dep)) -> dict[str, Any]:
        row = session.get(JobPosting, job_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        session.delete(row)
        session.commit()
        engine.delete_job(job_id)
        query_cache.invalidate_all()
        _sync_gauges()
        return {"deleted": True, "job_id": job_id}

    @app.post("/api/v1/match")
    def match_jobs(payload: MatchSearchRequest, session: Session = Depends(db.session_dep)) -> dict[str, Any]:
        resume_text = resolve_resume_text(session, payload.resume_text, payload.profile_key)
        cache_key = query_cache.make_key(
            "match",
            {
                "resume": resume_text,
                "top_k": payload.top_k,
                "use_hnsw": payload.use_hnsw,
                "alpha": payload.alpha,
                "ef_search": payload.ef_search,
                "remote": payload.remote,
                "seniority": payload.seniority,
                "min_salary": payload.min_salary,
                "location_contains": payload.location_contains,
                "portal": payload.portal,
                "required_skills": payload.required_skills,
                "include_tailoring": payload.include_tailoring,
            },
        )
        cached = query_cache.get(cache_key)
        if cached is not None:
            metrics.cache_events.labels("hit").inc()
            cached["cached"] = True
            return cached

        metrics.cache_events.labels("miss").inc()
        filters = SearchFilters(
            remote=payload.remote,
            seniority=payload.seniority,
            min_salary=payload.min_salary,
            location_contains=payload.location_contains,
            portal=payload.portal,
            required_skills=payload.required_skills,
        )
        result = engine.search_jobs(
            resume_text=resume_text,
            top_k=payload.top_k,
            filters=filters,
            use_hnsw=payload.use_hnsw,
            alpha=payload.alpha,
            ef_search=payload.ef_search,
            include_tailoring=payload.include_tailoring,
        )
        result["cached"] = False
        metrics.cpp_search_latency.labels(result["engine"]).observe(
            result.get("cpp_search_ms", 0.0) / 1000.0
        )
        query_cache.set(cache_key, result)
        return result

    @app.post("/api/v1/match/batch")
    def match_jobs_batch(payload: MatchBatchRequest) -> dict[str, Any]:
        return engine.search_jobs_batch(
            resumes=payload.resumes,
            top_k=payload.top_k,
            use_hnsw=payload.use_hnsw,
            num_threads=payload.num_threads,
        )

    # ── Application Tracker & Funnel Analytics ──────────────────────────────────

    @app.post(
        "/api/v1/applications",
        response_model=ApplicationOut,
        status_code=201,
        dependencies=[Depends(require_write_auth)],
    )
    def create_application(payload: ApplicationCreate, session: Session = Depends(db.session_dep)) -> ApplicationOut:
        job_id = payload.job_id
        # Optionally persist & index the scraped job into C++ HNSW when saved from extension
        if job_id is None and payload.index_job and payload.description and len(payload.description) >= 15:
            skills = extract_skills(f"{payload.job_title}\n{payload.description}")
            job_row = JobPosting(
                title=payload.job_title,
                company=payload.company,
                location=payload.location,
                remote=payload.remote,
                seniority=payload.seniority.lower(),
                portal=payload.portal.lower(),
                source_url=payload.source_url,
                description=payload.description,
                skills_csv="|".join(skills),
            )
            session.add(job_row)
            session.flush()
            job_id = job_row.id
            session.commit()
            session.refresh(job_row)
            engine.upsert_job(job_row)
            query_cache.invalidate_all()
            _sync_gauges()

        app_row = Application(
            job_id=job_id,
            job_title=payload.job_title,
            company=payload.company,
            portal=payload.portal.lower(),
            source_url=payload.source_url,
            match_score=payload.match_score,
            verdict=payload.verdict,
            status=payload.status,
            notes=payload.notes,
        )
        session.add(app_row)
        session.commit()
        session.refresh(app_row)
        return _app_to_out(app_row)

    @app.get("/api/v1/applications", response_model=list[ApplicationOut])
    def list_applications(
        status_filter: str | None = Query(default=None, alias="status"),
        session: Session = Depends(db.session_dep),
    ) -> list[ApplicationOut]:
        stmt = select(Application).order_by(Application.updated_at.desc(), Application.id.desc())
        if status_filter:
            stmt = stmt.where(Application.status == status_filter.lower())
        rows = list(session.scalars(stmt).all())
        return [_app_to_out(r) for r in rows]

    @app.patch(
        "/api/v1/applications/{application_id}",
        response_model=ApplicationOut,
        dependencies=[Depends(require_write_auth)],
    )
    def update_application(
        application_id: int,
        payload: ApplicationUpdate,
        session: Session = Depends(db.session_dep),
    ) -> ApplicationOut:
        row = session.get(Application, application_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Application {application_id} not found")
        if payload.status is not None:
            row.status = payload.status
        if payload.notes is not None:
            row.notes = payload.notes
        if payload.match_score is not None:
            row.match_score = payload.match_score
        if payload.verdict is not None:
            row.verdict = payload.verdict
        session.commit()
        session.refresh(row)
        return _app_to_out(row)

    @app.delete("/api/v1/applications/{application_id}", dependencies=[Depends(require_write_auth)])
    def delete_application(application_id: int, session: Session = Depends(db.session_dep)) -> dict[str, Any]:
        row = session.get(Application, application_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Application {application_id} not found")
        session.delete(row)
        session.commit()
        return {"deleted": True, "application_id": application_id}

    @app.get("/api/v1/applications/funnel")
    def application_funnel(session: Session = Depends(db.session_dep)) -> dict[str, Any]:
        rows = list(session.scalars(select(Application)).all())
        counts = Counter(r.status for r in rows)
        total = len(rows)
        applied_or_beyond = sum(counts[s] for s in ["applied", "screening", "interview", "offer", "rejected"])
        interviews_or_offer = counts["interview"] + counts["offer"]
        avg_match = (
            round(sum(r.match_score for r in rows if r.match_score is not None)
                  / sum(1 for r in rows if r.match_score is not None), 1)
            if any(r.match_score is not None for r in rows)
            else None
        )
        return {
            "total": total,
            "stages": {stage: counts.get(stage, 0) for stage in FUNNEL_STAGES},
            "conversion": {
                "apply_rate_pct": round((applied_or_beyond / total) * 100.0, 1) if total else 0.0,
                "interview_rate_pct": round((interviews_or_offer / applied_or_beyond) * 100.0, 1)
                if applied_or_beyond
                else 0.0,
                "offer_rate_pct": round((counts["offer"] / applied_or_beyond) * 100.0, 1)
                if applied_or_beyond
                else 0.0,
            },
            "avg_match_score_pct": avg_match,
        }

    return app


app = create_app()
