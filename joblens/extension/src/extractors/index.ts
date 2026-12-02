import type { ExtractedJob, PortalExtractor } from "../types";
import { genericExtractor } from "./generic";
import { indeedExtractor } from "./indeed";
import { linkedinExtractor } from "./linkedin";
import { naukriExtractor } from "./naukri";

const EXTRACTORS: PortalExtractor[] = [
  linkedinExtractor,
  naukriExtractor,
  indeedExtractor,
  genericExtractor,
];

export function selectExtractor(hostname: string): PortalExtractor {
  for (const ext of EXTRACTORS) {
    if (ext.matchesHost(hostname)) {
      return ext;
    }
  }
  return genericExtractor;
}

export function extractCurrentPageJob(doc: Document = document, url: string = window.location.href): ExtractedJob | null {
  const host = new URL(url).hostname;
  const primary = selectExtractor(host);
  return primary.extractCurrentJob(doc, url) || genericExtractor.extractCurrentJob(doc, url);
}

export function extractPageJobList(doc: Document = document, url: string = window.location.href): ExtractedJob[] {
  const host = new URL(url).hostname;
  return selectExtractor(host).extractJobList(doc, url);
}
