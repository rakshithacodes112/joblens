export type PortalName = "linkedin" | "naukri" | "indeed" | "generic";

export interface ExtractedJob {
  title: string;
  company: string;
  location: string;
  description: string;
  portal: PortalName;
  source_url: string;
}

export interface PortalExtractor {
  portal: PortalName;
  matchesHost(hostname: string): boolean;
  extractCurrentJob(doc: Document, url: string): ExtractedJob | null;
  extractJobList(doc: Document, url: string): ExtractedJob[];
}

export interface SkillRow {
  skill: string;
  category: string;
  status: "matched" | "missing";
  required: boolean;
}

export interface SkillGapData {
  matched_skills: string[];
  missing_skills: string[];
  bonus_skills: string[];
  skill_table: SkillRow[];
  coverage: number;
  required_experience_years: number | null;
  candidate_experience_years: number | null;
  experience_alignment: string;
}

export interface TailoringSuggestion {
  category: string;
  title: string;
  detail: string;
  evidence_from_resume?: string | null;
}

export interface SimilarJobItem {
  job_id: number;
  title: string;
  company: string;
  location: string;
  remote: boolean;
  portal: string;
  similarity_pct: number;
}

export interface AnalyzeResponse {
  job: {
    title: string;
    company: string;
    location: string;
    portal: string;
    source_url: string | null;
    extracted_skills: string[];
  };
  match_score_pct: number;
  vector_similarity: number;
  skill_coverage: number;
  verdict: "Strong match" | "Apply" | "Upskill first" | "Skip";
  verdict_reason: string;
  skill_gap: SkillGapData;
  tailoring: {
    provider: string;
    grounded_notice: string;
    suggestions: TailoringSuggestion[];
  };
  similar_jobs: SimilarJobItem[];
  telemetry: {
    embedder: string;
    simd_backend: string;
    quantization: string;
    cpp_hnsw_ms: number;
    total_ms: number;
  };
  cached?: boolean;
}

export interface TriageItem {
  title: string;
  company: string;
  location: string;
  source_url: string | null;
  match_score_pct: number;
  verdict: "Strong match" | "Apply" | "Upskill first" | "Skip";
  verdict_reason: string;
  matched_skills: string[];
  missing_skills: string[];
}

export interface TriageResponse {
  items: TriageItem[];
  summary: {
    total: number;
    strong_match: number;
    apply: number;
    upskill_first: number;
    skip: number;
  };
  total_ms: number;
}

export interface SkillGapIntelligence {
  role_filter: string | null;
  analyzed_jobs: number;
  resume_skills: string[];
  top_missing_skills: Array<{
    skill: string;
    category: string;
    job_count: number;
    frequency_pct: number;
  }>;
  top_market_skills: Array<{
    skill: string;
    category: string;
    job_count: number;
    frequency_pct: number;
    in_resume: boolean;
  }>;
  transition_readiness_pct: number;
  insight_summary: string;
}

export type ApplicationStatus =
  | "saved"
  | "applied"
  | "screening"
  | "interview"
  | "offer"
  | "rejected";

export interface ApplicationItem {
  id: number;
  job_id: number | null;
  job_title: string;
  company: string;
  portal: string;
  source_url: string | null;
  match_score: number | null;
  verdict: string | null;
  status: ApplicationStatus;
  notes: string;
  created_at: string;
  updated_at: string;
}

export interface FunnelStats {
  total: number;
  stages: Record<ApplicationStatus, number>;
  conversion: {
    apply_rate_pct: number;
    interview_rate_pct: number;
    offer_rate_pct: number;
  };
  avg_match_score_pct: number | null;
}

export interface ExtensionSettings {
  apiBaseUrl: string;
  apiKey: string;
  profileKey: string;
  resumeText: string;
  fullName: string;
  targetRole: string;
}
