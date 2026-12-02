import type { ExtractedJob, PortalExtractor } from "../types";

export const genericExtractor: PortalExtractor = {
  portal: "generic",

  matchesHost(): boolean {
    return true;
  },

  extractCurrentJob(doc: Document, url: string): ExtractedJob | null {
    // Prefer Schema.org JSON-LD JobPosting metadata if available (Greenhouse, Lever, Ashby, etc.)
    const ldScripts = Array.from(doc.querySelectorAll("script[type='application/ld+json']"));
    for (const sc of ldScripts) {
      try {
        const parsed = JSON.parse(sc.textContent || "{}");
        const nodes = Array.isArray(parsed) ? parsed : [parsed];
        for (const node of nodes) {
          if (node && node["@type"] === "JobPosting") {
            const rawDesc = String(node.description || "").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
            return {
              title: String(node.title || doc.title || "Software Engineer"),
              company: String(node.hiringOrganization?.name || "Employer"),
              location: String(node.jobLocation?.address?.addressLocality || "Remote"),
              description: rawDesc,
              portal: "generic",
              source_url: url,
            };
          }
        }
      } catch {
        // ignore malformed json-ld
      }
    }

    const title = doc.querySelector("h1")?.textContent?.trim() || doc.title || "";
    const main = doc.querySelector("main, article, [role='main']") || doc.body;
    const description = main?.textContent?.replace(/\s+/g, " ").trim().slice(0, 6000) || "";
    if (!title || description.length < 40) return null;

    return {
      title,
      company: new URL(url).hostname.replace(/^www\./, ""),
      location: "Not specified",
      description,
      portal: "generic",
      source_url: url,
    };
  },

  extractJobList(): ExtractedJob[] {
    return [];
  },
};
