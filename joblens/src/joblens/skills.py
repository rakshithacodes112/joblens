"""Structured skill extraction, skill-gap analysis, grounded resume tailoring, and Apply/Skip verdicts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Canonical skill -> (category, aliases/patterns)
SKILL_CATALOG: dict[str, tuple[str, list[str]]] = {
    # Languages
    "C++": ("Languages", ["c++", "cpp", "c++17", "c++20", "c++14", "modern c++"]),
    "C": ("Languages", ["c language", "embedded c", "ansi c"]),
    "C#": ("Languages", ["c#", "csharp", ".net", "dotnet", "asp.net"]),
    "Python": ("Languages", ["python", "python3"]),
    "Go": ("Languages", ["golang", "go lang", " go "]),
    "Rust": ("Languages", ["rust", "rustlang"]),
    "Java": ("Languages", ["java", "jvm", "spring boot", "springboot"]),
    "TypeScript": ("Languages", ["typescript", "ts"]),
    "JavaScript": ("Languages", ["javascript", "es6", "ecmascript"]),
    "SQL": ("Languages", ["sql", "t-sql", "pl/sql"]),
    "Bash": ("Languages", ["bash", "shell scripting", "linux shell"]),
    # Backend & APIs
    "FastAPI": ("Backend & APIs", ["fastapi"]),
    "Django": ("Backend & APIs", ["django"]),
    "Flask": ("Backend & APIs", ["flask"]),
    "Node.js": ("Backend & APIs", ["node.js", "nodejs", "express.js", "expressjs"]),
    "REST APIs": ("Backend & APIs", ["rest api", "rest apis", "restful", "openapi", "swagger"]),
    "gRPC": ("Backend & APIs", ["grpc", "protobuf", "protocol buffers"]),
    "GraphQL": ("Backend & APIs", ["graphql"]),
    "Microservices": ("Backend & APIs", ["microservices", "microservice"]),
    "WebSockets": ("Backend & APIs", ["websocket", "websockets"]),
    "SQLAlchemy": ("Backend & APIs", ["sqlalchemy"]),
    # Databases & Storage
    "PostgreSQL": ("Databases", ["postgresql", "postgres", "psql"]),
    "MySQL": ("Databases", ["mysql", "mariadb"]),
    "SQLite": ("Databases", ["sqlite", "sqlite3"]),
    "Redis": ("Databases", ["redis"]),
    "MongoDB": ("Databases", ["mongodb", "mongo"]),
    "Elasticsearch": ("Databases", ["elasticsearch", "opensearch"]),
    "ClickHouse": ("Databases", ["clickhouse"]),
    "Cassandra": ("Databases", ["cassandra"]),
    "DynamoDB": ("Databases", ["dynamodb"]),
    # Distributed Systems & Messaging
    "Kafka": ("Distributed Systems", ["kafka", "apache kafka"]),
    "RabbitMQ": ("Distributed Systems", ["rabbitmq", "amqp"]),
    "Distributed Systems": ("Distributed Systems", ["distributed systems", "distributed computing", "raft", "consensus"]),
    "Caching": ("Distributed Systems", ["caching", "cache invalidation", "memcached"]),
    "Load Balancing": ("Distributed Systems", ["load balancing", "nginx", "envoy", "haproxy"]),
    "Concurrency": ("Distributed Systems", ["concurrency", "multithreading", "multi-threading", "async", "lock-free"]),
    # Systems & Low-Level
    "Linux": ("Systems", ["linux", "ubuntu", "posix", "unix"]),
    "SIMD": ("Systems", ["simd", "avx2", "avx-512", "neon", "intrinsics"]),
    "pybind11": ("Systems", ["pybind11", "cython", "ffi", "swig"]),
    "CMake": ("Systems", ["cmake", "bazel", "ninja"]),
    "Networking": ("Systems", ["tcp/ip", "http/2", "sockets", "networking"]),
    "Performance Optimization": ("Systems", ["profiling", "low latency", "low-latency", "performance optimization", "benchmarking"]),
    # Cloud & DevOps
    "Docker": ("Cloud & DevOps", ["docker", "dockerfile", "containers", "containerization"]),
    "Kubernetes": ("Cloud & DevOps", ["kubernetes", "k8s", "helm"]),
    "AWS": ("Cloud & DevOps", ["aws", "amazon web services", "ec2", "s3", "eks", "lambda"]),
    "GCP": ("Cloud & DevOps", ["gcp", "google cloud", "gke", "bigquery"]),
    "Azure": ("Cloud & DevOps", ["azure", "aks"]),
    "Terraform": ("Cloud & DevOps", ["terraform", "infrastructure as code", "iac"]),
    "CI/CD": ("Cloud & DevOps", ["ci/cd", "github actions", "gitlab ci", "jenkins"]),
    "Prometheus": ("Cloud & DevOps", ["prometheus", "grafana", "opentelemetry", "observability", "metrics"]),
    "Git": ("Cloud & DevOps", ["git", "github", "gitlab"]),
    # AI / ML & Search
    "Vector Databases": ("AI & Search", ["vector database", "vector databases", "vector search", "hnsw", "faiss", "milvus", "qdrant", "pinecone", "ann search"]),
    "Embeddings": ("AI & Search", ["embeddings", "sentence-transformers", "semantic search"]),
    "RAG": ("AI & Search", ["rag", "retrieval-augmented", "retrieval augmented"]),
    "PyTorch": ("AI & Search", ["pytorch", "torch"]),
    "TensorFlow": ("AI & Search", ["tensorflow"]),
    "Transformers": ("AI & Search", ["transformers", "huggingface", "llm", "llms", "large language models"]),
    "NLP": ("AI & Search", ["nlp", "natural language processing", "information retrieval", "bm25"]),
    "Machine Learning": ("AI & Search", ["machine learning", "scikit-learn", "xgboost", "deep learning"]),
    "NumPy": ("AI & Search", ["numpy", "scipy", "pandas"]),
    # Security & Auth
    "Authentication & Security": ("Security", ["oauth", "oauth2", "jwt", "authentication", "authorization", "rbac", "tls", "cryptography", "security"]),
    # Frontend & Extension
    "React": ("Frontend", ["react", "reactjs", "react.js", "next.js", "nextjs"]),
    "Tailwind CSS": ("Frontend", ["tailwind", "tailwindcss"]),
    "Chrome Extensions": ("Frontend", ["chrome extension", "manifest v3", "browser extension"]),
    "HTML/CSS": ("Frontend", ["html5", "css3", "html/css"]),
    # Testing & Engineering Practices
    "Testing": ("Engineering", ["pytest", "unit testing", "integration testing", "tdd", "gtest", "googletest"]),
    "System Design": ("Engineering", ["system design", "high availability", "scalability", "fault tolerance"]),
}

# Precompile regexes for fast deterministic matching
_COMPILED_SKILL_PATTERNS: list[tuple[str, str, list[re.Pattern[str]]]] = []
for _canonical, (_category, _aliases) in SKILL_CATALOG.items():
    _patterns: list[re.Pattern[str]] = []
    for _alias in _aliases:
        escaped = re.escape(_alias.strip())
        # Word-boundary aware matching that handles C++, C#, .NET, CI/CD properly
        pat = re.compile(rf"(?<![a-zA-Z0-9_]){escaped}(?![a-zA-Z0-9_])", re.IGNORECASE)
        _patterns.append(pat)
    _COMPILED_SKILL_PATTERNS.append((_canonical, _category, _patterns))

_EXP_RANGE_RE = re.compile(r"(\d{1,2})\s*(?:-|to)\s*(\d{1,2})\s*\+?\s*years?", re.IGNORECASE)
_EXP_MIN_RE = re.compile(r"(\d{1,2})\s*\+?\s*years?(?:\s+of)?\s+(?:experience|industry|software|backend|engineering)", re.IGNORECASE)
_EXP_SIMPLE_RE = re.compile(r"(\d{1,2})\+\s*years?", re.IGNORECASE)


@dataclass
class SkillRow:
    skill: str
    category: str
    status: str  # "matched" | "missing"
    required: bool = True


@dataclass
class SkillGapReport:
    matched_skills: list[str]
    missing_skills: list[str]
    bonus_skills: list[str]
    skill_table: list[SkillRow]
    coverage: float
    required_experience_years: int | None = None
    candidate_experience_years: int | None = None
    experience_alignment: str = "Not specified"


@dataclass
class ApplyVerdict:
    recommendation: str  # "Strong match" | "Apply" | "Upskill first" | "Skip"
    reason: str


@dataclass
class TailoringSuggestion:
    category: str  # "highlight_experience" | "emphasize_skills" | "close_gap"
    title: str
    detail: str
    evidence_from_resume: str | None = None


@dataclass
class TailoringOutput:
    suggestions: list[TailoringSuggestion] = field(default_factory=list)
    provider: str = "grounded-rule-engine"
    grounded_notice: str = (
        "All suggestions reference only verified skills and statements present in your resume; "
        "JobLens never invents experience."
    )


def extract_skills(text: str) -> list[str]:
    """Extract sorted canonical technical skills from free text."""
    if not text:
        return []
    found: list[str] = []
    for canonical, _cat, patterns in _COMPILED_SKILL_PATTERNS:
        if any(p.search(text) for p in patterns):
            found.append(canonical)
    return found


def skill_category(skill: str) -> str:
    entry = SKILL_CATALOG.get(skill)
    return entry[0] if entry else "General"


def extract_experience_years(text: str) -> int | None:
    """Extract minimum years of experience mentioned in a JD or resume."""
    if not text:
        return None
    m = _EXP_RANGE_RE.search(text)
    if m:
        return int(m.group(1))
    m = _EXP_MIN_RE.search(text)
    if m:
        return int(m.group(1))
    m = _EXP_SIMPLE_RE.search(text)
    if m:
        return int(m.group(1))
    return None


def analyze_skill_gap(
    resume_text: str,
    job_text: str,
    explicit_job_skills: list[str] | None = None,
) -> SkillGapReport:
    resume_skills = set(extract_skills(resume_text))
    job_skills_list = extract_skills(job_text)
    if explicit_job_skills:
        for s in explicit_job_skills:
            if s not in job_skills_list:
                job_skills_list.append(s)

    matched: list[str] = []
    missing: list[str] = []
    table: list[SkillRow] = []

    for sk in job_skills_list:
        cat = skill_category(sk)
        if sk in resume_skills:
            matched.append(sk)
            table.append(SkillRow(skill=sk, category=cat, status="matched", required=True))
        else:
            missing.append(sk)
            table.append(SkillRow(skill=sk, category=cat, status="missing", required=True))

    bonus = sorted(resume_skills - set(job_skills_list))
    coverage = (len(matched) / len(job_skills_list)) if job_skills_list else 0.5

    req_yrs = extract_experience_years(job_text)
    cand_yrs = extract_experience_years(resume_text)
    if req_yrs is None:
        exp_align = "No explicit years requirement detected"
    elif cand_yrs is None:
        exp_align = f"Role asks for ~{req_yrs}+ yrs; add explicit years of experience on resume"
    elif cand_yrs >= req_yrs:
        exp_align = f"Aligned ({cand_yrs} yrs vs {req_yrs}+ yrs required)"
    elif cand_yrs + 1 >= req_yrs:
        exp_align = f"Stretch fit ({cand_yrs} yrs vs {req_yrs}+ yrs required)"
    else:
        exp_align = f"Under experience bar ({cand_yrs} yrs vs {req_yrs}+ yrs required)"

    return SkillGapReport(
        matched_skills=matched,
        missing_skills=missing,
        bonus_skills=bonus,
        skill_table=table,
        coverage=round(coverage, 4),
        required_experience_years=req_yrs,
        candidate_experience_years=cand_yrs,
        experience_alignment=exp_align,
    )


def compute_apply_verdict(
    match_score_pct: float,
    matched_count: int,
    missing_count: int,
) -> ApplyVerdict:
    if match_score_pct >= 78.0:
        return ApplyVerdict(
            recommendation="Strong match",
            reason=f"High alignment ({match_score_pct:.0f}% match, {matched_count} core skills matched).",
        )
    if match_score_pct >= 62.0:
        return ApplyVerdict(
            recommendation="Apply",
            reason=f"Solid fit ({match_score_pct:.0f}% match); tailor highlights to address {missing_count} gap(s).",
        )
    if match_score_pct >= 45.0:
        return ApplyVerdict(
            recommendation="Upskill first",
            reason=f"Partial fit ({match_score_pct:.0f}% match, {missing_count} required skills missing).",
        )
    return ApplyVerdict(
        recommendation="Skip",
        reason=f"Low overlap ({match_score_pct:.0f}% match); focus effort on higher-alignment roles.",
    )


def _split_resume_bullets(resume_text: str) -> list[str]:
    lines = [ln.strip("•-* \t") for ln in resume_text.splitlines()]
    bullets: list[str] = []
    for ln in lines:
        if len(ln) >= 25:
            bullets.append(ln)
    if not bullets and resume_text.strip():
        bullets = [s.strip() for s in re.split(r"(?<=[.!?])\s+", resume_text.strip()) if len(s.strip()) >= 20]
    return bullets


def generate_grounded_tailoring(
    resume_text: str,
    job_title: str,
    job_description: str,
    gap: SkillGapReport,
) -> TailoringOutput:
    """Generate resume-tailoring guidance strictly grounded in the candidate's real resume."""
    suggestions: list[TailoringSuggestion] = []
    job_skill_set = set(gap.matched_skills) | set(gap.missing_skills)

    # 1. Rank actual resume bullets by overlap with matched job skills
    bullets = _split_resume_bullets(resume_text)
    scored_bullets: list[tuple[int, list[str], str]] = []
    for b in bullets:
        b_skills = [s for s in extract_skills(b) if s in job_skill_set]
        if b_skills:
            scored_bullets.append((len(b_skills), b_skills, b))
    scored_bullets.sort(key=lambda item: item[0], reverse=True)

    for _cnt, b_skills, bullet in scored_bullets[:2]:
        suggestions.append(
            TailoringSuggestion(
                category="highlight_experience",
                title=f"Lead with your {', '.join(b_skills[:3])} work",
                detail=(
                    f"Move this verified experience higher on your resume for {job_title} and "
                    "quantify latency, throughput, or scale impact if you measured it."
                ),
                evidence_from_resume=bullet[:220],
            )
        )

    # 2. Matched skills to emphasize in summary / top skills block
    if gap.matched_skills:
        top_matched = ", ".join(gap.matched_skills[:6])
        suggestions.append(
            TailoringSuggestion(
                category="emphasize_skills",
                title="Mirror verified skills in your top summary",
                detail=(
                    f"Explicitly surface your verified experience with {top_matched} near the top "
                    "of your resume so ATS and hiring managers spot immediate overlap."
                ),
            )
        )

    # 3. Honest gaps — advise upskilling or transferable framing (never fabricating)
    if gap.missing_skills:
        top_missing = ", ".join(gap.missing_skills[:4])
        suggestions.append(
            TailoringSuggestion(
                category="close_gap",
                title=f"Address missing skills honestly: {top_missing}",
                detail=(
                    f"These appeared in the posting ({top_missing}) but weren't detected in your resume. "
                    "Only add them if you've genuinely used them; otherwise prioritize a small hands-on "
                    "project or mention adjacent fundamentals during screening."
                ),
            )
        )

    if not suggestions:
        suggestions.append(
            TailoringSuggestion(
                category="emphasize_skills",
                title="Add concrete technical stack details",
                detail=(
                    "Your saved resume has very few detected technical keywords. Include specific "
                    "languages, frameworks, databases, and measurable systems outcomes."
                ),
            )
        )

    return TailoringOutput(suggestions=suggestions, provider="grounded-rule-engine")


def serialize_skill_gap(gap: SkillGapReport) -> dict[str, Any]:
    return {
        "matched_skills": gap.matched_skills,
        "missing_skills": gap.missing_skills,
        "bonus_skills": gap.bonus_skills,
        "skill_table": [
            {
                "skill": row.skill,
                "category": row.category,
                "status": row.status,
                "required": row.required,
            }
            for row in gap.skill_table
        ],
        "coverage": gap.coverage,
        "required_experience_years": gap.required_experience_years,
        "candidate_experience_years": gap.candidate_experience_years,
        "experience_alignment": gap.experience_alignment,
    }
