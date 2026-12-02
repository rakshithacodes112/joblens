import type { ExtensionSettings } from "./types";

export const DEFAULT_SETTINGS: ExtensionSettings = {
  apiBaseUrl: "http://127.0.0.1:8000",
  apiKey: "",
  profileKey: "default",
  fullName: "Backend Engineer",
  targetRole: "C++ & Python Backend Engineer",
  resumeText: "",
};

const STORAGE_KEY = "joblens_settings_v1";

export async function loadSettings(): Promise<ExtensionSettings> {
  try {
    if (typeof chrome !== "undefined" && chrome.storage?.local) {
      const data = await chrome.storage.local.get(STORAGE_KEY);
      return { ...DEFAULT_SETTINGS, ...(data[STORAGE_KEY] || {}) };
    }
  } catch {
    // fallback below
  }
  return { ...DEFAULT_SETTINGS };
}

export async function saveSettings(partial: Partial<ExtensionSettings>): Promise<ExtensionSettings> {
  const current = await loadSettings();
  const next = { ...current, ...partial };
  try {
    if (typeof chrome !== "undefined" && chrome.storage?.local) {
      await chrome.storage.local.set({ [STORAGE_KEY]: next });
    }
  } catch {
    // ignore storage errors outside extension context
  }
  return next;
}
