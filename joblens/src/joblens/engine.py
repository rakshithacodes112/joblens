"""Thread-safe hybrid vector search & job intelligence engine backed by C++17 HNSW."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from joblens._core import BruteForceIndex, HNSWIndex, simd_backend
from joblens.embedder import BaseEmbedder
from joblens.models import JobPosting
from joblens.skills import (
    TailoringOutput,
    TailoringSuggestion,
    analyze_skill_gap,
    compute_apply_verdict,
    extract_skills,
    generate_grounded_tailoring,
    serialize_skill_gap,
    skill_category,
)

logger = logging.getLogger("joblens.engine")


@dataclass
class JobMetadata:
    id: int
    title: str
    company: str
    location: str
    remote: bool
    seniority: str
    salary_min: int | None
    salary_max: int | None
    portal: str
    source_url: str | None
    description: str
    skills: list[str]

    @classmethod
    def from_orm(cls, row: JobPosting) -> JobMetadata:
        skills = [s for s in row.skills_csv.split("|") if s] if row.skills_csv else extract_skills(
            f"{row.title}\n{row.description}"
        )
        return cls(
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
        )


@dataclass
class SearchFilters:
    remote: bool | None = None
    seniority: str | None = None
    min_salary: int | None = None
    location_contains: str | None = None
    portal: str | None = None
    required_skills: list[str] | None = None

    def is_empty(self) -> bool:
        return (
            self.remote is None
            and not self.seniority
            and self.min_salary is None
            and not self.location_contains
            and not self.portal
            and not self.required_skills
        )

    def matches(self, job: JobMetadata) -> bool:
        if self.remote is not None and job.remote != self.remote:
            return False
        if self.seniority and job.seniority.lower() != self.seniority.strip().lower():
            return False
        if self.min_salary is not None:
            ceiling = job.salary_max if job.salary_max is not None else job.salary_min
            if ceiling is None or ceiling < self.min_salary:
                return False
        if self.location_contains:
            if self.location_contains.strip().lower() not in job.location.lower():
                return False
        if self.portal and job.portal.lower() != self.portal.strip().lower():
            return False
        if self.required_skills:
            job_sk_lower = {s.lower() for s in job.skills}
            for req in self.required_skills:
                if req.strip().lower() not in job_sk_lower:
                    return False
        return True


def _job_embedding_text(title: str, company: str, description: str, skills: list[str]) -> str:
    skill_line = ", ".join(skills)
    return f"{title} at {company}. Key skills: {skill_line}. {description}"


class JobSearchEngine:
    """Coordinates the C++17 HNSW/Exact indexes, metadata filtering, and hybrid ranking."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        index_path: str | Path | None = None,
        quantization: str = "fp32",
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
        use_heuristic: bool = True,
        hybrid_alpha: float = 0.65,
        llm_api_key: str | None = None,
        llm_base_url: str = "https://api.openai.com/v1",
        llm_model: str = "gpt-4o-mini",
    ) -> None:
        self.embedder = embedder
        self.index_path = Path(index_path) if index_path else None
        self.quantization = quantization
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.use_heuristic = use_heuristic
        self.hybrid_alpha = hybrid_alpha
        self.llm_api_key = llm_api_key
        self.llm_base_url = llm_base_url.rstrip("/")
        self.llm_model = llm_model

        self._lock = threading.RLock()
        self._jobs: dict[int, JobMetadata] = {}
        self._hnsw = self._new_hnsw()
        self._exact = BruteForceIndex(self.embedder.dim, quantization=self.quantization)

    def _new_hnsw(self) -> HNSWIndex:
        return HNSWIndex(
            dim=self.embedder.dim,
            m=self.m,
            ef_construction=self.ef_construction,
            ef_search=self.ef_search,
            use_heuristic=self.use_heuristic,
            quantization=self.quantization,
        )

    def load_or_rebuild(self, db: Session) -> dict[str, Any]:
        """Hydrate metadata from DB and load persisted C++ HNSW graph (or rebuild if out-of-sync)."""
        rows = list(db.scalars(select(JobPosting).order_by(JobPosting.id)).all())
        with self._lock:
            self._jobs = {r.id: JobMetadata.from_orm(r) for r in rows}

            if self.index_path and self.index_path.is_file() and rows:
                try:
                    loaded = HNSWIndex.load(str(self.index_path))
                    if (
                        loaded.dim == self.embedder.dim
                        and loaded.active_count == len(rows)
                        and loaded.stats()["quantization"] == self.quantization
                    ):
                        self._hnsw = loaded
                        # Rebuild compact exact index in background / memory for exact comparisons
                        self._rebuild_exact_locked(rows)
                        logger.info(
                            "Loaded persisted C++ HNSW index (%d active vectors) from %s",
                            loaded.active_count,
                            self.index_path,
                        )
                        return {"source": "persisted_index", "indexed_jobs": len(rows)}
                except Exception as exc:
                    logger.warning("Failed to load persisted index (%s); rebuilding from DB", exc)

            self._rebuild_all_locked(rows)
            if self.index_path and rows:
                self.save_index()
            return {"source": "rebuilt_from_db", "indexed_jobs": len(rows)}

    def _rebuild_exact_locked(self, rows: list[JobPosting]) -> None:
        self._exact = BruteForceIndex(self.embedder.dim, quantization=self.quantization)
        if not rows:
            return
        ids = np.array([r.id for r in rows], dtype=np.int64)
        texts = [
            _job_embedding_text(r.title, r.company, r.description, self._jobs[r.id].skills)
            for r in rows
        ]
        vecs = self.embedder.embed_batch(texts)
        self._exact.add_batch(ids, vecs)

    def _rebuild_all_locked(self, rows: list[JobPosting]) -> None:
        self._hnsw = self._new_hnsw()
        self._exact = BruteForceIndex(self.embedder.dim, quantization=self.quantization)
        if not rows:
            return
        ids = np.array([r.id for r in rows], dtype=np.int64)
        texts = [
            _job_embedding_text(r.title, r.company, r.description, self._jobs[r.id].skills)
            for r in rows
        ]
        vecs = self.embedder.embed_batch(texts)
        self._hnsw.add_batch(ids, vecs)
        self._exact.add_batch(ids, vecs)

    def save_index(self) -> None:
        if not self.index_path:
            return
        with self._lock:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = str(self.index_path) + ".tmp"
            self._hnsw.save(tmp_path)
            os.replace(tmp_path, self.index_path)

    def upsert_job(self, row: JobPosting, persist: bool = True) -> JobMetadata:
        meta = JobMetadata.from_orm(row)
        vec = self.embedder.embed(_job_embedding_text(meta.title, meta.company, meta.description, meta.skills))
        with self._lock:
            self._jobs[meta.id] = meta
            self._hnsw.add(meta.id, vec)
            self._exact.add(meta.id, vec)
        if persist and self.index_path:
            self.save_index()
        return meta

    def upsert_jobs_bulk(self, rows: list[JobPosting], persist: bool = True) -> int:
        if not rows:
            return 0
        metas = [JobMetadata.from_orm(r) for r in rows]
        texts = [_job_embedding_text(m.title, m.company, m.description, m.skills) for m in metas]
        vecs = self.embedder.embed_batch(texts)
        ids = np.array([m.id for m in metas], dtype=np.int64)
        with self._lock:
            for m in metas:
                self._jobs[m.id] = m
            self._hnsw.add_batch(ids, vecs)
            self._exact.add_batch(ids, vecs)
        if persist and self.index_path:
            self.save_index()
        return len(metas)

    def delete_job(self, job_id: int, persist: bool = True) -> bool:
        with self._lock:
            removed = self._jobs.pop(job_id, None) is not None
            self._hnsw.mark_deleted(job_id)
            self._exact.mark_deleted(job_id)
        if removed and persist and self.index_path:
            self.save_index()
        return removed

    def _allowed_ids_locked(self, filters: SearchFilters) -> list[int]:
        return [jid for jid, meta in self._jobs.items() if filters.matches(meta)]

    def search_jobs(
        self,
        resume_text: str,
        top_k: int = 10,
        filters: SearchFilters | None = None,
        use_hnsw: bool = True,
        alpha: float | None = None,
        ef_search: int = 0,
        include_tailoring: bool = False,
    ) -> dict[str, Any]:
        """Hybrid vector + skill-overlap ranked search with in-graph C++ metadata filtering."""
        t0 = time.perf_counter()
        eff_alpha = self.hybrid_alpha if alpha is None else float(alpha)
        query_vec = self.embedder.embed(resume_text)
        active_filters = filters or SearchFilters()

        with self._lock:
            total_indexed = len(self._jobs)
            if total_indexed == 0:
                return {
                    "matches": [],
                    "engine": "hnsw" if use_hnsw else "exact",
                    "simd_backend": simd_backend(),
                    "quantization": self.quantization,
                    "filtered_candidates": 0,
                    "total_indexed": 0,
                    "search_latency_ms": round((time.perf_counter() - t0) * 1000, 3),
                }

            # Oversample candidates for hybrid re-ranking
            fetch_k = min(total_indexed, max(top_k * 3, 25))
            c_t0 = time.perf_counter()
            if active_filters.is_empty():
                filtered_count = total_indexed
                if use_hnsw:
                    raw_hits = self._hnsw.search(query_vec, fetch_k, ef_search)
                else:
                    raw_hits = self._exact.search(query_vec, fetch_k)
            else:
                allowed = self._allowed_ids_locked(active_filters)
                filtered_count = len(allowed)
                if not allowed:
                    raw_hits = []
                elif use_hnsw:
                    raw_hits = self._hnsw.search_filtered(query_vec, min(fetch_k, len(allowed)), allowed, ef_search)
                else:
                    raw_hits = self._exact.search_filtered(query_vec, min(fetch_k, len(allowed)), allowed)
            cpp_ms = (time.perf_counter() - c_t0) * 1000.0

            candidates_snapshot: list[tuple[JobMetadata, float]] = []
            for jid, v_score in raw_hits:
                meta = self._jobs.get(int(jid))
                if meta is not None:
                    candidates_snapshot.append((meta, float(v_score)))

        ranked: list[dict[str, Any]] = []
        for meta, v_score in candidates_snapshot:
            norm_vec = max(0.0, min(1.0, (v_score + 1.0) * 0.5 if v_score < 0 else v_score))
            gap = analyze_skill_gap(
                resume_text=resume_text,
                job_text=f"{meta.title}\n{meta.description}",
                explicit_job_skills=meta.skills,
            )
            hybrid = eff_alpha * norm_vec + (1.0 - eff_alpha) * gap.coverage
            match_pct = round(max(0.0, min(100.0, hybrid * 100.0)), 1)
            verdict = compute_apply_verdict(match_pct, len(gap.matched_skills), len(gap.missing_skills))

            item: dict[str, Any] = {
                "job_id": meta.id,
                "title": meta.title,
                "company": meta.company,
                "location": meta.location,
                "remote": meta.remote,
                "seniority": meta.seniority,
                "salary_min": meta.salary_min,
                "salary_max": meta.salary_max,
                "portal": meta.portal,
                "source_url": meta.source_url,
                "match_score_pct": match_pct,
                "hybrid_score": round(hybrid, 4),
                "vector_score": round(v_score, 4),
                "skill_coverage": gap.coverage,
                "verdict": verdict.recommendation,
                "verdict_reason": verdict.reason,
                "explanation": {
                    "matched_skills": gap.matched_skills,
                    "missing_skills": gap.missing_skills,
                    "experience_alignment": gap.experience_alignment,
                    "weighting": {"vector_alpha": eff_alpha, "skill_beta": round(1.0 - eff_alpha, 3)},
                },
            }
            if include_tailoring:
                tailoring = generate_grounded_tailoring(resume_text, meta.title, meta.description, gap)
                item["tailoring"] = self._serialize_tailoring(tailoring)
            ranked.append(item)

        ranked.sort(key=lambda x: x["hybrid_score"], reverse=True)
        total_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "matches": ranked[:top_k],
            "engine": "hnsw" if use_hnsw else "exact",
            "simd_backend": simd_backend(),
            "quantization": self.quantization,
            "filtered_candidates": filtered_count,
            "total_indexed": total_indexed,
            "cpp_search_ms": round(cpp_ms, 3),
            "search_latency_ms": round(total_ms, 3),
        }

    def search_jobs_batch(
        self,
        resumes: list[str],
        top_k: int = 5,
        use_hnsw: bool = True,
        num_threads: int = 0,
    ) -> dict[str, Any]:
        """Demonstrates GIL-released C++ multi-threaded batch search across N resumes."""
        t0 = time.perf_counter()
        if not resumes:
            return {"results": [], "cpp_batch_ms": 0.0, "total_ms": 0.0}

        q_mat = self.embedder.embed_batch(resumes)
        with self._lock:
            c_t0 = time.perf_counter()
            if use_hnsw:
                batch_hits = self._hnsw.search_batch(q_mat, top_k, 0, num_threads)
            else:
                batch_hits = self._exact.search_batch(q_mat, top_k, num_threads)
            cpp_ms = (time.perf_counter() - c_t0) * 1000.0

            results = []
            for hits in batch_hits:
                row_items = []
                for jid, score in hits:
                    meta = self._jobs.get(int(jid))
                    if meta:
                        row_items.append(
                            {
                                "job_id": meta.id,
                                "title": meta.title,
                                "company": meta.company,
                                "vector_score": round(float(score), 4),
                            }
                        )
                results.append(row_items)

        return {
            "results": results,
            "engine": "hnsw" if use_hnsw else "exact",
            "simd_backend": simd_backend(),
            "queries": len(resumes),
            "cpp_batch_ms": round(cpp_ms, 3),
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def analyze_single_job(
        self,
        resume_text: str,
        title: str,
        company: str,
        description: str,
        location: str = "Remote",
        portal: str = "linkedin",
        source_url: str | None = None,
        similar_k: int = 4,
        use_llm_tailoring: bool = False,
    ) -> dict[str, Any]:
        """Extension primary workflow: directly compare a newly opened job against the user's resume
        AND query the C++ HNSW index for similar roles in the indexed corpus."""
        t0 = time.perf_counter()
        job_skills = extract_skills(f"{title}\n{description}")
        job_text = _job_embedding_text(title, company, description, job_skills)

        vecs = self.embedder.embed_batch([resume_text, job_text])
        resume_vec, job_vec = vecs[0], vecs[1]
        direct_cosine = float(np.clip(np.dot(resume_vec, job_vec), -1.0, 1.0))
        # Calibrate cosine similarity: in 384-d text embedding spaces, 0.65-0.75+ represents near-identical overlap
        cal_vec = max(0.0, min(1.0, direct_cosine / 0.70)) if direct_cosine > 0 else 0.0

        gap = analyze_skill_gap(
            resume_text=resume_text,
            job_text=f"{title}\n{description}",
            explicit_job_skills=job_skills,
        )

        # Hybrid score balances calibrated semantic alignment (40%) with concrete skill coverage (60%)
        hybrid_score = 0.40 * cal_vec + 0.60 * gap.coverage
        match_score_pct = round(max(0.0, min(100.0, hybrid_score * 100.0)), 1)
        verdict = compute_apply_verdict(match_score_pct, len(gap.matched_skills), len(gap.missing_skills))

        tailoring = self._build_tailoring(
            resume_text=resume_text,
            job_title=title,
            job_description=description,
            gap=gap,
            use_llm=use_llm_tailoring,
        )

        # Query C++ HNSW for similar jobs in the indexed database
        similar_jobs: list[dict[str, Any]] = []
        cpp_ms = 0.0
        with self._lock:
            if similar_k > 0 and self._hnsw.active_count > 0:
                c_t0 = time.perf_counter()
                raw_sim = self._hnsw.search(job_vec, min(similar_k + 1, self._hnsw.active_count), 0)
                cpp_ms = (time.perf_counter() - c_t0) * 1000.0
                for jid, sim_score in raw_sim:
                    meta = self._jobs.get(int(jid))
                    if not meta:
                        continue
                    # Avoid echoing the exact same posting if already saved
                    if source_url and meta.source_url and meta.source_url == source_url:
                        continue
                    if meta.title.lower() == title.lower() and meta.company.lower() == company.lower():
                        continue
                    similar_jobs.append(
                        {
                            "job_id": meta.id,
                            "title": meta.title,
                            "company": meta.company,
                            "location": meta.location,
                            "remote": meta.remote,
                            "portal": meta.portal,
                            "similarity_pct": round(max(0.0, min(100.0, float(sim_score) * 100.0)), 1),
                        }
                    )
                    if len(similar_jobs) >= similar_k:
                        break

        return {
            "job": {
                "title": title,
                "company": company,
                "location": location,
                "portal": portal,
                "source_url": source_url,
                "extracted_skills": job_skills,
            },
            "match_score_pct": match_score_pct,
            "vector_similarity": round(direct_cosine, 4),
            "skill_coverage": gap.coverage,
            "verdict": verdict.recommendation,
            "verdict_reason": verdict.reason,
            "skill_gap": serialize_skill_gap(gap),
            "tailoring": self._serialize_tailoring(tailoring),
            "similar_jobs": similar_jobs,
            "telemetry": {
                "embedder": self.embedder.name,
                "simd_backend": simd_backend(),
                "quantization": self.quantization,
                "cpp_hnsw_ms": round(cpp_ms, 3),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            },
        }

    def analyze_triage_batch(self, resume_text: str, jobs: list[dict[str, Any]]) -> dict[str, Any]:
        """'Apply or Skip?' batch triage across multiple postings scraped from a search list."""
        t0 = time.perf_counter()
        if not jobs:
            return {"items": [], "total_ms": 0.0}

        resume_vec = self.embedder.embed(resume_text)
        job_texts = []
        extracted_list = []
        for j in jobs:
            title = str(j.get("title", "Unknown Role"))
            company = str(j.get("company", "Unknown Company"))
            desc = str(j.get("description", ""))
            sk = extract_skills(f"{title}\n{desc}")
            extracted_list.append(sk)
            job_texts.append(_job_embedding_text(title, company, desc, sk))

        job_vecs = self.embedder.embed_batch(job_texts)
        cosines = np.clip(job_vecs @ resume_vec, -1.0, 1.0)

        items: list[dict[str, Any]] = []
        for idx, j in enumerate(jobs):
            title = str(j.get("title", "Unknown Role"))
            company = str(j.get("company", "Unknown Company"))
            desc = str(j.get("description", ""))
            v_sim = float(cosines[idx])
            cal_vec = max(0.0, min(1.0, v_sim / 0.70)) if v_sim > 0 else 0.0
            gap = analyze_skill_gap(resume_text, f"{title}\n{desc}", explicit_job_skills=extracted_list[idx])
            score_pct = round(max(0.0, min(100.0, (0.40 * cal_vec + 0.60 * gap.coverage) * 100.0)), 1)
            verdict = compute_apply_verdict(score_pct, len(gap.matched_skills), len(gap.missing_skills))
            items.append(
                {
                    "title": title,
                    "company": company,
                    "location": j.get("location", ""),
                    "source_url": j.get("source_url"),
                    "match_score_pct": score_pct,
                    "verdict": verdict.recommendation,
                    "verdict_reason": verdict.reason,
                    "matched_skills": gap.matched_skills[:6],
                    "missing_skills": gap.missing_skills[:5],
                }
            )

        items.sort(key=lambda x: x["match_score_pct"], reverse=True)
        return {
            "items": items,
            "summary": {
                "total": len(items),
                "strong_match": sum(1 for i in items if i["verdict"] == "Strong match"),
                "apply": sum(1 for i in items if i["verdict"] == "Apply"),
                "upskill_first": sum(1 for i in items if i["verdict"] == "Upskill first"),
                "skip": sum(1 for i in items if i["verdict"] == "Skip"),
            },
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def compute_skill_gap_intelligence(
        self,
        resume_text: str,
        role_query: str | None = None,
        limit_jobs: int = 100,
    ) -> dict[str, Any]:
        """Cross-job Skill Gap Intelligence & Career Transition Analyzer."""
        resume_skills = set(extract_skills(resume_text))
        with self._lock:
            all_jobs = list(self._jobs.values())

        if role_query and role_query.strip():
            # Use C++ HNSW to select the most relevant postings for the target career role!
            q_vec = self.embedder.embed(role_query)
            with self._lock:
                k = min(limit_jobs, self._hnsw.active_count)
                hits = self._hnsw.search(q_vec, k, 0) if k > 0 else []
                selected = [self._jobs[int(jid)] for jid, _ in hits if int(jid) in self._jobs]
            # Also prioritize title keyword matches
            rq = role_query.strip().lower()
            keyword_hits = [j for j in all_jobs if rq in j.title.lower() or rq in j.description.lower()]
            if len(keyword_hits) >= 3:
                selected = keyword_hits[:limit_jobs]
        else:
            selected = all_jobs[:limit_jobs]

        if not selected:
            return {
                "role_filter": role_query,
                "analyzed_jobs": 0,
                "resume_skills": sorted(resume_skills),
                "top_missing_skills": [],
                "top_market_skills": [],
                "transition_readiness_pct": 0.0,
                "insight_summary": "Save or index job postings to unlock cross-job skill gap intelligence.",
            }

        skill_counts: Counter[str] = Counter()
        missing_counts: Counter[str] = Counter()
        coverages: list[float] = []

        for job in selected:
            j_skills = set(job.skills)
            for sk in j_skills:
                skill_counts[sk] += 1
                if sk not in resume_skills:
                    missing_counts[sk] += 1
            if j_skills:
                coverages.append(len(j_skills & resume_skills) / len(j_skills))

        n_jobs = len(selected)
        top_missing = [
            {
                "skill": sk,
                "category": skill_category(sk),
                "job_count": cnt,
                "frequency_pct": round((cnt / n_jobs) * 100.0, 1),
            }
            for sk, cnt in missing_counts.most_common(12)
        ]
        top_market = [
            {
                "skill": sk,
                "category": skill_category(sk),
                "job_count": cnt,
                "frequency_pct": round((cnt / n_jobs) * 100.0, 1),
                "in_resume": sk in resume_skills,
            }
            for sk, cnt in skill_counts.most_common(15)
        ]

        readiness = round((sum(coverages) / len(coverages)) * 100.0, 1) if coverages else 0.0
        role_label = role_query.strip() if role_query and role_query.strip() else "your explored"
        if top_missing:
            top_names = ", ".join(m["skill"] for m in top_missing[:4])
            summary = (
                f"{top_names} frequently appear across the {n_jobs} {role_label} postings "
                f"you're exploring (current average skill coverage: {readiness:.0f}%)."
            )
        else:
            summary = f"Your resume already covers all tracked skills across these {n_jobs} {role_label} postings!"

        return {
            "role_filter": role_query,
            "analyzed_jobs": n_jobs,
            "resume_skills": sorted(resume_skills),
            "top_missing_skills": top_missing,
            "top_market_skills": top_market,
            "transition_readiness_pct": readiness,
            "insight_summary": summary,
        }

    def _build_tailoring(
        self,
        resume_text: str,
        job_title: str,
        job_description: str,
        gap: Any,
        use_llm: bool,
    ) -> TailoringOutput:
        base = generate_grounded_tailoring(resume_text, job_title, job_description, gap)
        if not use_llm or not self.llm_api_key:
            return base

        # Optional OpenAI-compatible LLM tailoring, strictly instructed never to fabricate experience
        try:
            prompt = (
                "You are an honest career coach. Given a candidate resume and target job, "
                "give 3 concise bullet recommendations on which EXISTING projects/skills from the resume "
                "to highlight. NEVER invent skills or experience not present in the resume.\n\n"
                f"Job Title: {job_title}\nMatched Skills: {', '.join(gap.matched_skills)}\n"
                f"Missing Skills: {', '.join(gap.missing_skills)}\n\n"
                f"Resume:\n{resume_text[:2500]}\n\nJob Description:\n{job_description[:2500]}"
            )
            resp = httpx.post(
                f"{self.llm_base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.llm_api_key}"},
                json={
                    "model": self.llm_model,
                    "temperature": 0.2,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=12.0,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"].strip()
            lines = [ln.strip("-•* \t") for ln in content.splitlines() if len(ln.strip()) > 15]
            if lines:
                llm_sugs = [
                    TailoringSuggestion(
                        category="highlight_experience",
                        title=f"AI Recommendation #{i + 1}",
                        detail=ln,
                    )
                    for i, ln in enumerate(lines[:4])
                ]
                return TailoringOutput(suggestions=llm_sugs, provider=f"llm:{self.llm_model}")
        except Exception as exc:
            logger.warning("LLM tailoring unavailable (%s); falling back to grounded rule engine", exc)
        return base

    @staticmethod
    def _serialize_tailoring(out: TailoringOutput) -> dict[str, Any]:
        return {
            "provider": out.provider,
            "grounded_notice": out.grounded_notice,
            "suggestions": [
                {
                    "category": s.category,
                    "title": s.title,
                    "detail": s.detail,
                    "evidence_from_resume": s.evidence_from_resume,
                }
                for s in out.suggestions
            ],
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            hnsw_stats = self._hnsw.stats()
            return {
                "embedder": self.embedder.name,
                "indexed_jobs": len(self._jobs),
                "hnsw": hnsw_stats,
                "exact_memory_bytes": self._exact.memory_bytes(),
                "index_path": str(self.index_path) if self.index_path else None,
            }
