import { loadSettings } from "./storage";
import type {
  AnalyzeResponse,
  ApplicationItem,
  ApplicationStatus,
  ExtractedJob,
  FunnelStats,
  SkillGapIntelligence,
  TriageResponse,
} from "./types";

interface ApiMessageResponse<T> {
  ok: boolean;
  status: number;
  data?: T;
  error?: string;
}

async function apiRequest<T>(
  path: string,
  method: "GET" | "POST" | "PUT" | "PATCH" | "DELETE" = "GET",
  body?: unknown
): Promise<T> {
  const settings = await loadSettings();
  const baseUrl = settings.apiBaseUrl.replace(/\/+$/, "");
  const url = `${baseUrl}${path}`;
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (settings.apiKey.trim()) {
    headers["X-API-Key"] = settings.apiKey.trim();
  }

  // Proxy through Manifest V3 service worker to avoid page CSP / CORS issues on LinkedIn
  if (typeof chrome !== "undefined" && chrome.runtime?.sendMessage) {
    const resp = (await chrome.runtime.sendMessage({
      type: "JOBLENS_API_REQUEST",
      url,
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    })) as ApiMessageResponse<T>;

    if (!resp) {
      throw new Error("JobLens background worker did not respond. Reload the extension.");
    }
    if (!resp.ok) {
      throw new Error(resp.error || `Backend request failed (${resp.status})`);
    }
    return resp.data as T;
  }

  const res = await fetch(url, {
    method,
    headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const text = await res.text();
  const parsed = text ? JSON.parse(text) : {};
  if (!res.ok) {
    throw new Error(parsed.detail || `Request failed (${res.status})`);
  }
  return parsed as T;
}

export async function analyzeJob(
  job: ExtractedJob,
  resumeText?: string,
  profileKey = "default"
): Promise<AnalyzeResponse> {
  return apiRequest<AnalyzeResponse>("/api/v1/analyze", "POST", {
    title: job.title,
    company: job.company,
    location: job.location,
    portal: job.portal,
    source_url: job.source_url,
    description: job.description,
    resume_text: resumeText && resumeText.trim().length > 20 ? resumeText : undefined,
    profile_key: profileKey,
    similar_k: 4,
  });
}

export async function analyzeBatchTriage(
  jobs: ExtractedJob[],
  resumeText?: string,
  profileKey = "default"
): Promise<TriageResponse> {
  return apiRequest<TriageResponse>("/api/v1/analyze/batch", "POST", {
    jobs: jobs.map((j) => ({
      title: j.title,
      company: j.company,
      location: j.location,
      source_url: j.source_url,
      description: j.description,
    })),
    resume_text: resumeText && resumeText.trim().length > 20 ? resumeText : undefined,
    profile_key: profileKey,
  });
}

export async function upsertProfile(payload: {
  profile_key: string;
  full_name: string;
  target_role: string;
  resume_text: string;
}) {
  return apiRequest("/api/v1/profile", "PUT", payload);
}

export async function fetchProfile(profileKey = "default") {
  return apiRequest<{
    profile_key: string;
    full_name: string;
    target_role: string;
    resume_text: string;
    extracted_skills: string[];
  }>(`/api/v1/profile?profile_key=${encodeURIComponent(profileKey)}`, "GET");
}

export async function fetchSkillGapIntelligence(role?: string, profileKey = "default") {
  const qs = new URLSearchParams({ profile_key: profileKey });
  if (role && role.trim()) qs.set("role", role.trim());
  return apiRequest<SkillGapIntelligence>(`/api/v1/intelligence/skill-gaps?${qs.toString()}`, "GET");
}

export async function saveApplication(payload: {
  job_title: string;
  company: string;
  portal: string;
  source_url?: string;
  description?: string;
  location?: string;
  match_score?: number;
  verdict?: string;
  status?: ApplicationStatus;
  notes?: string;
}) {
  return apiRequest<ApplicationItem>("/api/v1/applications", "POST", {
    ...payload,
    index_job: true,
  });
}

export async function listApplications(): Promise<ApplicationItem[]> {
  return apiRequest<ApplicationItem[]>("/api/v1/applications", "GET");
}

export async function updateApplicationStatus(id: number, status: ApplicationStatus) {
  return apiRequest<ApplicationItem>(`/api/v1/applications/${id}`, "PATCH", { status });
}

export async function deleteApplication(id: number) {
  return apiRequest(`/api/v1/applications/${id}`, "DELETE");
}

export async function fetchFunnel(): Promise<FunnelStats> {
  return apiRequest<FunnelStats>("/api/v1/applications/funnel", "GET");
}

export async function fetchEngineStats() {
  return apiRequest<{
    version: string;
    engine: {
      embedder: string;
      indexed_jobs: number;
      hnsw: {
        simd_backend: string;
        quantization: string;
        active_nodes: number;
        memory_bytes: number;
        avg_layer0_degree: number;
      };
    };
    cache: { backend: string; hit_rate: number; hits: number; misses: number };
    database_healthy: boolean;
  }>("/api/v1/stats", "GET");
}
