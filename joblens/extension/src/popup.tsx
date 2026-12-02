import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { fetchEngineStats, upsertProfile } from "./apiClient";
import { loadSettings, saveSettings } from "./storage";
import type { ExtensionSettings } from "./types";

const PopupApp: React.FC = () => {
  const [settings, setSettings] = useState<ExtensionSettings | null>(null);
  const [backendStatus, setBackendStatus] = useState<"checking" | "online" | "offline">("checking");
  const [simd, setSimd] = useState("");
  const [indexed, setIndexed] = useState(0);
  const [savedToast, setSavedToast] = useState("");

  useEffect(() => {
    (async () => {
      const cfg = await loadSettings();
      setSettings(cfg);
      try {
        const st = await fetchEngineStats();
        setBackendStatus("online");
        setSimd(`${st.engine.hnsw.simd_backend} / ${st.engine.hnsw.quantization.toUpperCase()}`);
        setIndexed(st.engine.indexed_jobs);
      } catch {
        setBackendStatus("offline");
      }
    })();
  }, []);

  const toggleActiveTabPanel = async () => {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (tab?.id) {
      chrome.tabs.sendMessage(tab.id, { type: "JOBLENS_TOGGLE_PANEL" }).catch(() => {});
      window.close();
    }
  };

  const handleSave = async () => {
    if (!settings) return;
    await saveSettings(settings);
    if (settings.resumeText.trim().length >= 20) {
      try {
        await upsertProfile({
          profile_key: settings.profileKey,
          full_name: settings.fullName,
          target_role: settings.targetRole,
          resume_text: settings.resumeText,
        });
        setSavedToast("Saved & synced to backend!");
      } catch {
        setSavedToast("Saved locally (start backend to sync).");
      }
    } else {
      setSavedToast("Settings saved!");
    }
    window.setTimeout(() => setSavedToast(""), 2500);
  };

  return (
    <div className="w-[340px] bg-slate-950 text-slate-100 p-4 font-sans text-xs space-y-3">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="font-bold text-base text-sky-400">JobLens</h1>
          <p className="text-[11px] text-slate-400">C++17 HNSW Career Intelligence</p>
        </div>
        <span
          className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
            backendStatus === "online"
              ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/40"
              : backendStatus === "offline"
              ? "bg-rose-500/15 text-rose-300 border-rose-500/40"
              : "bg-slate-800 text-slate-400 border-slate-700"
          }`}
        >
          {backendStatus === "online" ? "API Online" : backendStatus === "offline" ? "API Offline" : "..."}
        </span>
      </div>

      {backendStatus === "online" && (
        <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800 flex justify-between text-[11px]">
          <span className="text-slate-400">Engine: {simd}</span>
          <span className="text-sky-300 font-semibold">{indexed} jobs indexed</span>
        </div>
      )}

      <button
        onClick={() => void toggleActiveTabPanel()}
        className="w-full py-2 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-xs"
      >
        Toggle Side Panel on Current Job Tab
      </button>

      {settings && (
        <div className="space-y-2 pt-1 border-t border-slate-800">
          <label className="block text-[11px] text-slate-400">Saved Resume (used on LinkedIn/Naukri/Indeed)</label>
          <textarea
            rows={5}
            value={settings.resumeText}
            onChange={(e) => setSettings({ ...settings, resumeText: e.target.value })}
            placeholder="Paste your resume text..."
            className="w-full p-2 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-100"
          />
          <button
            onClick={() => void handleSave()}
            className="w-full py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-100 font-medium"
          >
            Save Resume
          </button>
          {savedToast && <div className="text-emerald-300 text-[11px] text-center">{savedToast}</div>}
        </div>
      )}

      <div className="flex justify-between pt-2 border-t border-slate-800 text-[11px] text-slate-400">
        <a
          href={`${settings?.apiBaseUrl || "http://127.0.0.1:8000"}/docs`}
          target="_blank"
          rel="noreferrer"
          className="text-sky-400 hover:underline"
        >
          API Docs ↗
        </a>
        <span>LinkedIn • Naukri • Indeed</span>
      </div>
    </div>
  );
};

const rootEl = document.getElementById("root");
if (rootEl) {
  createRoot(rootEl).render(<PopupApp />);
}
