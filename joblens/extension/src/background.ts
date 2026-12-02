/**
 * JobLens Manifest V3 Background Service Worker.
 * Proxies API calls from LinkedIn/Naukri/Indeed content scripts to the FastAPI + C++17 backend
 * so page Content-Security-Policy rules never block local or remote backend requests.
 */

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.type === "JOBLENS_API_REQUEST") {
    (async () => {
      try {
        const res = await fetch(message.url, {
          method: message.method || "GET",
          headers: message.headers || {},
          body: message.body,
        });
        const text = await res.text();
        let parsed: unknown = {};
        try {
          parsed = text ? JSON.parse(text) : {};
        } catch {
          parsed = { detail: text };
        }
        if (!res.ok) {
          const detail =
            typeof parsed === "object" && parsed !== null && "detail" in parsed
              ? String((parsed as { detail: unknown }).detail)
              : `HTTP ${res.status}`;
          sendResponse({ ok: false, status: res.status, error: detail });
          return;
        }
        sendResponse({ ok: true, status: res.status, data: parsed });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        sendResponse({
          ok: false,
          status: 0,
          error: `Cannot reach JobLens backend (${msg}). Ensure 'uvicorn joblens.api:app' is running.`,
        });
      }
    })();
    return true; // keep message channel open for async response
  }

  return false;
});
