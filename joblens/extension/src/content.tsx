import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { JobLensPanel } from "./components/JobLensPanel";

const HOST_ID = "joblens-shadow-host";

const JobLensOverlay: React.FC = () => {
  const [open, setOpen] = useState(true);
  const [pageUrl, setPageUrl] = useState(window.location.href);

  // Detect LinkedIn / Naukri / Indeed SPA route changes
  useEffect(() => {
    let lastUrl = window.location.href;
    const interval = window.setInterval(() => {
      if (window.location.href !== lastUrl) {
        lastUrl = window.location.href;
        setPageUrl(lastUrl);
      }
    }, 800);

    const onMsg = (msg: { type?: string }) => {
      if (msg?.type === "JOBLENS_TOGGLE_PANEL") {
        setOpen((prev) => !prev);
      }
    };
    chrome.runtime.onMessage.addListener(onMsg);

    return () => {
      window.clearInterval(interval);
      chrome.runtime.onMessage.removeListener(onMsg);
    };
  }, []);

  if (!open) {
    return (
      <button
        onClick={() => setOpen(true)}
        className="fixed right-0 top-1/2 -translate-y-1/2 z-[2147483647] bg-slate-950 hover:bg-slate-900 text-sky-400 border border-r-0 border-sky-500/40 rounded-l-xl px-2.5 py-3 shadow-xl font-bold text-xs tracking-wide cursor-pointer"
        title="Open JobLens Assistant"
      >
        JobLens
      </button>
    );
  }

  return (
    <div className="fixed top-0 right-0 h-screen z-[2147483647]">
      <JobLensPanel onClose={() => setOpen(false)} pageUrl={pageUrl} />
    </div>
  );
};

function mountExtension(): void {
  if (document.getElementById(HOST_ID)) return;

  const host = document.createElement("div");
  host.id = HOST_ID;
  host.style.position = "fixed";
  host.style.top = "0";
  host.style.right = "0";
  host.style.zIndex = "2147483647";
  document.documentElement.appendChild(host);

  const shadow = host.attachShadow({ mode: "open" });

  // Inject compiled Tailwind CSS strictly inside Shadow DOM so host site CSS never conflicts
  const styleLink = document.createElement("link");
  styleLink.rel = "stylesheet";
  styleLink.href = chrome.runtime.getURL("panel.css");
  shadow.appendChild(styleLink);

  const appRoot = document.createElement("div");
  shadow.appendChild(appRoot);
  createRoot(appRoot).render(<JobLensOverlay />);
}

mountExtension();
