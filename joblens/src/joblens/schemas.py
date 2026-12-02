"""Pydantic v2 API schemas for the JobLens Chrome Extension & Backend."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

ApplicationStatus = Literal["saved", "applied", "screening", "interview", "offer", "rejected"]
SeniorityLevel = Literal["intern", "junior", "mid", "senior", "staff", "lead", "principal"]


class JobCreate(BaseModel):
    title: str = Field(..., min_length=2, max_length=255)
    company: str = Field(..., min_length=1, max_length=255)
    location: str = Field(default="Remote", max_length=255)
    remote: bool = True
    seniority: str = Field(default="mid", max_length=64)
    salary_min: int | None = Field(default=None, ge=0)
    salary_max: int | None = Field(default=None, ge=0)
    portal: str = Field(default="linkedin", max_length=64)
    source_url: str | None = Field(default=None, max_length=1024)
    description: str = Field(..., min_length=15)


class JobBulkCreate(BaseModel):
    jobs: list[JobCreate] = Field(..., min_length=1, max_length=500)


class JobOut(BaseModel):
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
    created_at: datetime


class ProfileUpsert(BaseModel):
    profile_key: str = Field(default="default", max_length=64)
    full_name: str = Field(default="Candidate", max_length=255)
    target_role: str = Field(default="Backend Software Engineer", max_length=255)
    resume_text: str = Field(..., min_length=20)


class ProfileOut(BaseModel):
    profile_key: str
    full_name: str
    target_role: str
    resume_text: str
    extracted_skills: list[str]
    updated_at: datetime


class AnalyzeJobRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=255)
    company: str = Field(default="Unknown Company", max_length=255)
    location: str = Field(default="Remote", max_length=255)
    portal: str = Field(default="linkedin", max_length=64)
    source_url: str | None = Field(default=None, max_length=1024)
    description: str = Field(..., min_length=15)
    resume_text: str | None = None
    profile_key: str = "default"
    similar_k: int = Field(default=4, ge=0, le=20)
    use_llm_tailoring: bool = False
    save_to_index: bool = False


class TriageJobInput(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    company: str = Field(default="Unknown", max_length=255)
    location: str = Field(default="", max_length=255)
    source_url: str | None = Field(default=None, max_length=1024)
    description: str = Field(..., min_length=5)


class AnalyzeBatchRequest(BaseModel):
    jobs: list[TriageJobInput] = Field(..., min_length=1, max_length=100)
    resume_text: str | None = None
    profile_key: str = "default"


class MatchSearchRequest(BaseModel):
    resume_text: str | None = None
    profile_key: str = "default"
    top_k: int = Field(default=10, ge=1, le=100)
    use_hnsw: bool = True
    alpha: float = Field(default=0.65, ge=0.0, le=1.0)
    ef_search: int = Field(default=0, ge=0, le=2048)
    remote: bool | None = None
    seniority: str | None = None
    min_salary: int | None = Field(default=None, ge=0)
    location_contains: str | None = None
    portal: str | None = None
    required_skills: list[str] | None = None
    include_tailoring: bool = False


class MatchBatchRequest(BaseModel):
    resumes: list[str] = Field(..., min_length=1, max_length=256)
    top_k: int = Field(default=5, ge=1, le=50)
    use_hnsw: bool = True
    num_threads: int = Field(default=0, ge=0, le=32)


class ApplicationCreate(BaseModel):
    job_id: int | None = None
    job_title: str = Field(..., min_length=2, max_length=255)
    company: str = Field(..., min_length=1, max_length=255)
    portal: str = Field(default="linkedin", max_length=64)
    source_url: str | None = Field(default=None, max_length=1024)
    description: str | None = None
    location: str = Field(default="Remote", max_length=255)
    remote: bool = True
    seniority: str = Field(default="mid", max_length=64)
    match_score: float | None = Field(default=None, ge=0.0, le=100.0)
    verdict: str | None = Field(default=None, max_length=64)
    status: ApplicationStatus = "saved"
    notes: str = ""
    index_job: bool = True


class ApplicationUpdate(BaseModel):
    status: ApplicationStatus | None = None
    notes: str | None = None
    match_score: float | None = Field(default=None, ge=0.0, le=100.0)
    verdict: str | None = Field(default=None, max_length=64)


class ApplicationOut(BaseModel):
    id: int
    job_id: int | None
    job_title: str
    company: str
    portal: str
    source_url: str | None
    match_score: float | None
    verdict: str | None
    status: str
    notes: str
    created_at: datetime
    updated_at: datetime
