import React, { useCallback, useEffect, useState } from "react";
import {
  analyzeBatchTriage,
  analyzeJob,
  deleteApplication,
  fetchEngineStats,
  fetchProfile,
  fetchSkillGapIntelligence,
  listApplications,
  saveApplication,
  updateApplicationStatus,
  upsertProfile,
} from "../apiClient";
import { extractCurrentPageJob, extractPageJobList } from "../extractors";
import { loadSettings, saveSettings } from "../storage";
import type {
  AnalyzeResponse,
  ApplicationItem,
  ApplicationStatus,
  ExtensionSettings,
  ExtractedJob,
  SkillGapIntelligence,
  TriageResponse,
} from "../types";

type TabId = "analyze" | "triage" | "gaps" | "tracker" | "resume";

function verdictBadgeClass(verdict: string): string {
  switch (verdict) {
    case "Strong match":
      return "bg-emerald-500/20 text-emerald-300 border-emerald-500/40";
    case "Apply":
      return "bg-sky-500/20 text-sky-300 border-sky-500/40";
    case "Upskill first":
      return "bg-amber-500/20 text-amber-300 border-amber-500/40";
    default:
      return "bg-rose-500/20 text-rose-300 border-rose-500/40";
  }
}

function scoreColorClass(score: number): string {
  if (score >= 78) return "text-emerald-400";
  if (score >= 62) return "text-sky-400";
  if (score >= 45) return "text-amber-400";
  return "text-rose-400";
}

interface Props {
  onClose: () => void;
  pageUrl: string;
}

export const JobLensPanel: React.FC<Props> = ({ onClose, pageUrl }) => {
  const [tab, setTab] = useState<TabId>("analyze");
  const [settings, setSettings] = useState<ExtensionSettings | null>(null);
  const [detectedJob, setDetectedJob] = useState<ExtractedJob | null>(null);
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [triage, setTriage] = useState<TriageResponse | null>(null);
  const [gaps, setGaps] = useState<SkillGapIntelligence | null>(null);
  const [gapRoleQuery, setGapRoleQuery] = useState("");
  const [applications, setApplications] = useState<ApplicationItem[]>([]);
  const [engineStats, setEngineStats] = useState<Awaited<ReturnType<typeof fetchEngineStats>> | null>(null);

  const [loading, setLoading] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Sync settings and pull saved backend resume if local cache is empty
  useEffect(() => {
    (async () => {
      const cfg = await loadSettings();
      setSettings(cfg);
      if (!cfg.resumeText) {
        try {
          const prof = await fetchProfile(cfg.profileKey);
          const merged = await saveSettings({
            resumeText: prof.resume_text,
            fullName: prof.full_name,
            targetRole: prof.target_role,
          });
          setSettings(merged);
        } catch {
          // User hasn't saved a profile on backend yet
        }
      }
    })();
  }, []);

  const runAnalysis = useCallback(
    async (jobToAnalyze?: ExtractedJob | null) => {
      const job = jobToAnalyze ?? extractCurrentPageJob(document, window.location.href);
      setDetectedJob(job);
      if (!job) {
        setAnalysis(null);
        return;
      }
      setLoading(true);
      setErrorMsg(null);
      try {
        const cfg = await loadSettings();
        const res = await analyzeJob(job, cfg.resumeText, cfg.profileKey);
        setAnalysis(res);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      } finally {
        setLoading(false);
      }
    },
    []
  );

  // Re-detect & analyze whenever SPA URL changes (e.g. clicking another job on LinkedIn)
  useEffect(() => {
    const timer = window.setTimeout(() => {
      const job = extractCurrentPageJob(document, pageUrl);
      setDetectedJob(job);
      if (job) {
        void runAnalysis(job);
      }
    }, 450);
    return () => window.clearTimeout(timer);
  }, [pageUrl, runAnalysis]);

  const handleSaveJob = async (status: ApplicationStatus) => {
    if (!detectedJob) return;
    setErrorMsg(null);
    try {
      await saveApplication({
        job_title: detectedJob.title,
        company: detectedJob.company,
        portal: detectedJob.portal,
        source_url: detectedJob.source_url,
        description: detectedJob.description,
        location: detectedJob.location,
        match_score: analysis?.match_score_pct,
        verdict: analysis?.verdict,
        status,
      });
      setStatusMsg(status === "applied" ? "Marked as Applied & indexed!" : "Saved to Tracker & indexed!");
      window.setTimeout(() => setStatusMsg(null), 2500);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleRunTriage = async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const cards = extractPageJobList(document, window.location.href);
      if (cards.length === 0) {
        setErrorMsg("No job list cards detected on this page. Open a LinkedIn/Naukri/Indeed search list.");
        return;
      }
      const cfg = await loadSettings();
      const res = await analyzeBatchTriage(cards, cfg.resumeText, cfg.profileKey);
      setTriage(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const handleLoadGaps = async (roleOverride?: string) => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const cfg = await loadSettings();
      const res = await fetchSkillGapIntelligence(roleOverride ?? gapRoleQuery, cfg.profileKey);
      setGaps(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const handleLoadTracker = async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const rows = await listApplications();
      setApplications(rows);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const handleLoadEngineStats = async () => {
    try {
      const st = await fetchEngineStats();
      setEngineStats(st);
    } catch {
      setEngineStats(null);
    }
  };

  useEffect(() => {
    if (tab === "gaps") void handleLoadGaps();
    if (tab === "tracker") void handleLoadTracker();
    if (tab === "resume") void handleLoadEngineStats();
  }, [tab]);

  const handleSaveProfile = async () => {
    if (!settings) return;
    setLoading(true);
    setErrorMsg(null);
    try {
      await saveSettings(settings);
      if (settings.resumeText.trim().length >= 20) {
        await upsertProfile({
          profile_key: settings.profileKey,
          full_name: settings.fullName,
          target_role: settings.targetRole,
          resume_text: settings.resumeText,
        });
      }
      setStatusMsg("Profile & settings saved to JobLens backend!");
      await handleLoadEngineStats();
      window.setTimeout(() => setStatusMsg(null), 2500);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const handleResumeFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !settings) return;
    const text = await file.text();
    setSettings({ ...settings, resumeText: text });
  };

  return (
    <div className="flex flex-col h-full w-[400px] bg-slate-950 text-slate-100 border-l border-slate-800 shadow-2xl font-sans text-[13px] select-text">
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 bg-slate-900 border-b border-slate-800">
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-lg bg-sky-500/20 border border-sky-400/40 flex items-center justify-center font-bold text-sky-400 text-xs">
            JL
          </div>
          <div>
            <div className="font-bold text-sm text-white leading-tight">JobLens</div>
            <div className="text-[11px] text-slate-400">C++17 HNSW Career Assistant</div>
          </div>
        </div>
        <button
          onClick={onClose}
          className="text-slate-400 hover:text-white px-2 py-1 rounded hover:bg-slate-800 text-xs"
          title="Collapse panel"
        >
          ✕
        </button>
      </div>

      {/* Navigation Tabs */}
      <div className="grid grid-cols-5 bg-slate-900/70 border-b border-slate-800 text-[11px] font-medium">
        {(
          [
            ["analyze", "Analyze"],
            ["triage", "Apply/Skip"],
            ["gaps", "Skill Gaps"],
            ["tracker", "Tracker"],
            ["resume", "Resume"],
          ] as Array<[TabId, string]>
        ).map(([id, label]) => (
          <button
            key={id}
            onClick={() => setTab(id)}
            className={`py-2.5 border-b-2 transition-colors ${
              tab === id
                ? "border-sky-400 text-sky-300 bg-slate-900"
                : "border-transparent text-slate-400 hover:text-slate-200"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* Banners */}
      {statusMsg && (
        <div className="mx-3 mt-2 px-3 py-1.5 rounded-lg bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 text-xs">
          {statusMsg}
        </div>
      )}
      {errorMsg && (
        <div className="mx-3 mt-2 px-3 py-2 rounded-lg bg-rose-500/15 border border-rose-500/30 text-rose-300 text-xs">
          {errorMsg}
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 overflow-y-auto p-3.5 space-y-3.5">
        {/* TAB 1: ANALYZE CURRENT JOB */}
        {tab === "analyze" && (
          <>
            <div className="p-3 rounded-xl bg-slate-900 border border-slate-800">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="text-[11px] uppercase tracking-wider text-sky-400 font-semibold">
                    {detectedJob ? `${detectedJob.portal} Posting Detected` : "No Job Detected Yet"}
                  </div>
                  <div className="font-semibold text-white text-sm mt-0.5">
                    {detectedJob?.title || "Open a job description on LinkedIn, Naukri, or Indeed"}
                  </div>
                  {detectedJob && (
                    <div className="text-xs text-slate-400 mt-0.5">
                      {detectedJob.company} • {detectedJob.location}
                    </div>
                  )}
                </div>
                <button
                  onClick={() => void runAnalysis()}
                  disabled={loading}
                  className="shrink-0 px-2.5 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 font-semibold text-xs"
                >
                  {loading ? "..." : "Analyze"}
                </button>
              </div>
            </div>

            {analysis && (
              <>
                {/* Match Score & Verdict */}
                <div className="p-3.5 rounded-xl bg-slate-900 border border-slate-800 flex items-center justify-between gap-3">
                  <div>
                    <div className="text-xs text-slate-400">Your Match Score</div>
                    <div className={`text-3xl font-extrabold ${scoreColorClass(analysis.match_score_pct)}`}>
                      {analysis.match_score_pct.toFixed(0)}%
                    </div>
                    <div className="text-[11px] text-slate-400 mt-1">
                      Vector: {(analysis.vector_similarity * 100).toFixed(0)}% • Skills:{" "}
                      {(analysis.skill_coverage * 100).toFixed(0)}%
                    </div>
                  </div>
                  <div className="text-right">
                    <span
                      className={`inline-block px-2.5 py-1 rounded-full border text-xs font-semibold ${verdictBadgeClass(
                        analysis.verdict
                      )}`}
                    >
                      {analysis.verdict}
                    </span>
                    <div className="text-[11px] text-slate-400 mt-1.5 max-w-[190px]">
                      {analysis.verdict_reason}
                    </div>
                  </div>
                </div>

                {/* Action Bar */}
                <div className="grid grid-cols-2 gap-2">
                  <button
                    onClick={() => void handleSaveJob("saved")}
                    className="py-2 px-3 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-100 font-medium text-xs"
                  >
                    + Save Job
                  </button>
                  <button
                    onClick={() => void handleSaveJob("applied")}
                    className="py-2 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-semibold text-xs"
                  >
                    ✓ Mark Applied
                  </button>
                </div>

                {/* Required Skill Table */}
                <div className="rounded-xl bg-slate-900 border border-slate-800 overflow-hidden">
                  <div className="px-3 py-2 border-b border-slate-800 flex items-center justify-between">
                    <span className="font-semibold text-xs text-white">Required Skills</span>
                    <span className="text-[11px] text-slate-400">
                      {analysis.skill_gap.matched_skills.length} matched /{" "}
                      {analysis.skill_gap.missing_skills.length} missing
                    </span>
                  </div>
                  <div className="max-h-48 overflow-y-auto divide-y divide-slate-800/70">
                    {analysis.skill_gap.skill_table.map((row) => (
                      <div key={row.skill} className="px-3 py-1.5 flex items-center justify-between text-xs">
                        <div>
                          <span className="text-slate-100 font-medium">{row.skill}</span>
                          <span className="text-[10px] text-slate-500 ml-1.5">{row.category}</span>
                        </div>
                        <span
                          className={`px-2 py-0.5 rounded text-[11px] font-medium ${
                            row.status === "matched"
                              ? "bg-emerald-500/15 text-emerald-300"
                              : "bg-rose-500/15 text-rose-300"
                          }`}
                        >
                          {row.status === "matched" ? "Matched" : "Missing"}
                        </span>
                      </div>
                    ))}
                  </div>
                  <div className="px-3 py-1.5 bg-slate-950/60 border-t border-slate-800 text-[11px] text-slate-400">
                    Experience: {analysis.skill_gap.experience_alignment}
                  </div>
                </div>

                {/* Grounded Resume Tailoring */}
                <div className="p-3 rounded-xl bg-slate-900 border border-slate-800 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-xs text-white">Resume Tailoring</span>
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-sky-300">
                      Never invents experience
                    </span>
                  </div>
                  {analysis.tailoring.suggestions.map((s, idx) => (
                    <div key={idx} className="p-2.5 rounded-lg bg-slate-950/80 border border-slate-800/80 space-y-1">
                      <div className="font-medium text-xs text-sky-300">{s.title}</div>
                      <div className="text-xs text-slate-300 leading-relaxed">{s.detail}</div>
                      {s.evidence_from_resume && (
                        <div className="text-[11px] text-slate-400 italic border-l-2 border-sky-500/50 pl-2 mt-1">
                          “{s.evidence_from_resume}”
                        </div>
                      )}
                    </div>
                  ))}
                </div>

                {/* Similar Jobs from C++ HNSW */}
                {analysis.similar_jobs.length > 0 && (
                  <div className="p-3 rounded-xl bg-slate-900 border border-slate-800 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-xs text-white">Similar Indexed Roles (C++ HNSW)</span>
                      <span className="text-[10px] text-slate-400">
                        {analysis.telemetry.cpp_hnsw_ms.toFixed(2)} ms • {analysis.telemetry.simd_backend}
                      </span>
                    </div>
                    {analysis.similar_jobs.map((sim) => (
                      <div
                        key={sim.job_id}
                        className="flex items-center justify-between p-2 rounded-lg bg-slate-950/70 border border-slate-800/70"
                      >
                        <div className="min-w-0 pr-2">
                          <div className="text-xs font-medium text-slate-100 truncate">{sim.title}</div>
                          <div className="text-[11px] text-slate-400 truncate">
                            {sim.company} • {sim.location}
                          </div>
                        </div>
                        <span className="shrink-0 text-xs font-semibold text-sky-300">
                          {sim.similarity_pct.toFixed(0)}%
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}
          </>
        )}

        {/* TAB 2: APPLY OR SKIP TRIAGE */}
        {tab === "triage" && (
          <div className="space-y-3">
            <div className="p-3 rounded-xl bg-slate-900 border border-slate-800">
              <div className="font-semibold text-sm text-white">JobLens — Apply or Skip?</div>
              <p className="text-xs text-slate-400 mt-1">
                Batch-score all visible job postings on this LinkedIn, Naukri, or Indeed search page so you
                focus only on high-alignment roles.
              </p>
              <button
                onClick={() => void handleRunTriage()}
                disabled={loading}
                className="mt-2.5 w-full py-2 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 font-semibold text-xs"
              >
                {loading ? "Scoring visible jobs..." : "Scan Visible Jobs on Page"}
              </button>
            </div>

            {triage && (
              <>
                <div className="grid grid-cols-4 gap-1.5 text-center">
                  <div className="p-2 rounded-lg bg-emerald-500/10 border border-emerald-500/30">
                    <div className="text-lg font-bold text-emerald-300">{triage.summary.strong_match}</div>
                    <div className="text-[10px] text-slate-400">Strong</div>
                  </div>
                  <div className="p-2 rounded-lg bg-sky-500/10 border border-sky-500/30">
                    <div className="text-lg font-bold text-sky-300">{triage.summary.apply}</div>
                    <div className="text-[10px] text-slate-400">Apply</div>
                  </div>
                  <div className="p-2 rounded-lg bg-amber-500/10 border border-amber-500/30">
                    <div className="text-lg font-bold text-amber-300">{triage.summary.upskill_first}</div>
                    <div className="text-[10px] text-slate-400">Upskill</div>
                  </div>
                  <div className="p-2 rounded-lg bg-rose-500/10 border border-rose-500/30">
                    <div className="text-lg font-bold text-rose-300">{triage.summary.skip}</div>
                    <div className="text-[10px] text-slate-400">Skip</div>
                  </div>
                </div>

                <div className="space-y-2">
                  {triage.items.map((item, idx) => (
                    <div key={idx} className="p-2.5 rounded-xl bg-slate-900 border border-slate-800 space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <div className="font-medium text-xs text-white truncate">{item.title}</div>
                        <span
                          className={`shrink-0 px-2 py-0.5 rounded-full border text-[10px] font-semibold ${verdictBadgeClass(
                            item.verdict
                          )}`}
                        >
                          {item.match_score_pct.toFixed(0)}% • {item.verdict}
                        </span>
                      </div>
                      <div className="text-[11px] text-slate-400">{item.company}</div>
                      {item.missing_skills.length > 0 && (
                        <div className="text-[11px] text-rose-300/90">
                          Gaps: {item.missing_skills.join(", ")}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        )}

        {/* TAB 3: CROSS-JOB SKILL GAP INTELLIGENCE */}
        {tab === "gaps" && (
          <div className="space-y-3">
            <div className="p-3 rounded-xl bg-slate-900 border border-slate-800 space-y-2">
              <div className="font-semibold text-sm text-white">Skill Gap & Career Transition</div>
              <div className="flex gap-1.5">
                <input
                  value={gapRoleQuery}
                  onChange={(e) => setGapRoleQuery(e.target.value)}
                  placeholder="Target role (e.g. AI Engineer, C++ Backend)"
                  className="flex-1 px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-sky-400"
                />
                <button
                  onClick={() => void handleLoadGaps()}
                  className="px-3 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-xs"
                >
                  Go
                </button>
              </div>
            </div>

            {gaps && (
              <>
                <div className="p-3 rounded-xl bg-slate-900 border border-slate-800">
                  <div className="flex items-center justify-between">
                    <span className="text-xs text-slate-400">
                      Readiness across {gaps.analyzed_jobs} jobs
                    </span>
                    <span className="text-lg font-bold text-sky-400">
                      {gaps.transition_readiness_pct.toFixed(0)}%
                    </span>
                  </div>
                  <p className="text-xs text-slate-300 mt-1.5 leading-relaxed">{gaps.insight_summary}</p>
                </div>

                <div className="p-3 rounded-xl bg-slate-900 border border-slate-800 space-y-2">
                  <div className="font-semibold text-xs text-white">Most Frequent Missing Skills</div>
                  {gaps.top_missing_skills.length === 0 ? (
                    <div className="text-xs text-slate-400">No missing skills found in this role cohort.</div>
                  ) : (
                    gaps.top_missing_skills.map((item) => (
                      <div key={item.skill} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className="text-slate-200">{item.skill}</span>
                          <span className="text-amber-300 font-medium">
                            {item.frequency_pct.toFixed(0)}% ({item.job_count} jobs)
                          </span>
                        </div>
                        <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
                          <div
                            className="h-full bg-amber-400 rounded-full"
                            style={{ width: `${Math.min(100, item.frequency_pct)}%` }}
                          />
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </>
            )}
          </div>
        )}

        {/* TAB 4: APPLICATION TRACKER */}
        {tab === "tracker" && (
          <div className="space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-xs text-white">Saved & Applied Jobs ({applications.length})</span>
              <button
                onClick={() => void handleLoadTracker()}
                className="text-xs text-sky-400 hover:text-sky-300"
              >
                Refresh
              </button>
            </div>
            {applications.length === 0 ? (
              <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 text-xs text-slate-400 text-center">
                No tracked jobs yet. Click “Save Job” on any LinkedIn, Naukri, or Indeed posting.
              </div>
            ) : (
              applications.map((app) => (
                <div key={app.id} className="p-3 rounded-xl bg-slate-900 border border-slate-800 space-y-2">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="font-semibold text-xs text-white truncate">{app.job_title}</div>
                      <div className="text-[11px] text-slate-400 truncate">
                        {app.company} • {app.portal}
                        {app.match_score !== null ? ` • ${app.match_score.toFixed(0)}% match` : ""}
                      </div>
                    </div>
                    <button
                      onClick={async () => {
                        await deleteApplication(app.id);
                        await handleLoadTracker();
                      }}
                      className="text-[11px] text-slate-500 hover:text-rose-400"
                    >
                      Remove
                    </button>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <select
                      value={app.status}
                      onChange={async (e) => {
                        await updateApplicationStatus(app.id, e.target.value as ApplicationStatus);
                        await handleLoadTracker();
                      }}
                      className="px-2 py-1 rounded bg-slate-950 border border-slate-700 text-xs text-slate-100"
                    >
                      {(["saved", "applied", "screening", "interview", "offer", "rejected"] as ApplicationStatus[]).map(
                        (st) => (
                          <option key={st} value={st}>
                            {st.toUpperCase()}
                          </option>
                        )
                      )}
                    </select>
                    {app.source_url && (
                      <a
                        href={app.source_url}
                        target="_blank"
                        rel="noreferrer"
                        className="text-[11px] text-sky-400 hover:underline"
                      >
                        Open Posting ↗
                      </a>
                    )}
                  </div>
                </div>
              ))
            )}
          </div>
        )}

        {/* TAB 5: RESUME & C++ ENGINE TELEMETRY */}
        {tab === "resume" && settings && (
          <div className="space-y-3">
            <div className="p-3 rounded-xl bg-slate-900 border border-slate-800 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-xs text-white">Your Resume Profile</span>
                <label className="text-[11px] text-sky-400 hover:text-sky-300 cursor-pointer">
                  Upload .txt/.md
                  <input type="file" accept=".txt,.md" onChange={handleResumeFileUpload} className="hidden" />
                </label>
              </div>
              <textarea
                rows={7}
                value={settings.resumeText}
                onChange={(e) => setSettings({ ...settings, resumeText: e.target.value })}
                placeholder="Paste your resume text here (skills, projects, backend experience)..."
                className="w-full p-2.5 rounded-lg bg-slate-950 border border-slate-700 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-400"
              />
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="text-[10px] text-slate-400 block mb-1">Backend API URL</label>
                  <input
                    value={settings.apiBaseUrl}
                    onChange={(e) => setSettings({ ...settings, apiBaseUrl: e.target.value })}
                    className="w-full px-2 py-1.5 rounded bg-slate-950 border border-slate-700 text-xs text-slate-100"
                  />
                </div>
                <div>
                  <label className="text-[10px] text-slate-400 block mb-1">API Key (optional)</label>
                  <input
                    type="password"
                    value={settings.apiKey}
                    onChange={(e) => setSettings({ ...settings, apiKey: e.target.value })}
                    placeholder="X-API-Key"
                    className="w-full px-2 py-1.5 rounded bg-slate-950 border border-slate-700 text-xs text-slate-100"
                  />
                </div>
              </div>
              <button
                onClick={() => void handleSaveProfile()}
                disabled={loading}
                className="w-full py-2 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-xs"
              >
                Save Resume & Sync to Backend
              </button>
            </div>

            {engineStats && (
              <div className="p-3 rounded-xl bg-slate-900 border border-slate-800 space-y-1.5 text-xs">
                <div className="font-semibold text-white">C++17 Vector Engine Telemetry</div>
                <div className="flex justify-between text-slate-400">
                  <span>SIMD ISA</span>
                  <span className="text-emerald-300 font-mono">{engineStats.engine.hnsw.simd_backend}</span>
                </div>
                <div className="flex justify-between text-slate-400">
                  <span>Quantization</span>
                  <span className="text-sky-300 font-mono">
                    {engineStats.engine.hnsw.quantization.toUpperCase()}
                  </span>
                </div>
                <div className="flex justify-between text-slate-400">
                  <span>Indexed Jobs</span>
                  <span className="text-slate-100">{engineStats.engine.indexed_jobs}</span>
                </div>
                <div className="flex justify-between text-slate-400">
                  <span>Index Memory</span>
                  <span className="text-slate-100">
                    {(engineStats.engine.hnsw.memory_bytes / 1024).toFixed(1)} KB
                  </span>
                </div>
                <div className="flex justify-between text-slate-400">
                  <span>Cache ({engineStats.cache.backend})</span>
                  <span className="text-slate-100">
                    {(engineStats.cache.hit_rate * 100).toFixed(0)}% hit rate
                  </span>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
