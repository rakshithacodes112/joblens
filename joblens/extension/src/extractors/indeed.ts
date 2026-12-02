import type { ExtractedJob, PortalExtractor } from "../types";

function firstText(doc: Document | Element, selectors: string[]): string {
  for (const sel of selectors) {
    const el = doc.querySelector(sel);
    const txt = el?.textContent?.replace(/\s+/g, " ").trim();
    if (txt && txt.length > 1) return txt;
  }
  return "";
}

export const indeedExtractor: PortalExtractor = {
  portal: "indeed",

  matchesHost(hostname: string): boolean {
    return hostname.includes("indeed.com");
  },

  extractCurrentJob(doc: Document, url: string): ExtractedJob | null {
    const title = firstText(doc, [
      "h1.jobsearch-JobInfoHeader-title",
      "h2.jobsearch-JobInfoHeader-title",
      "[data-testid='jobsearch-JobInfoHeader-title']",
      "h1",
    ]);
    const company = firstText(doc, [
      "[data-testid='inlineHeader-companyName'] a",
      "[data-testid='inlineHeader-companyName']",
      ".jobsearch-CompanyInfoWithoutHeaderImage a",
    ]);
    const location = firstText(doc, [
      "[data-testid='inlineHeader-companyLocation']",
      "[data-testid='job-location']",
    ]);
    const descEl = doc.querySelector("#jobDescriptionText") || doc.querySelector(".jobsearch-jobDescriptionText");
    const description = descEl?.textContent?.replace(/\s+/g, " ").trim() || "";
    if (!title || description.length < 25) return null;

    return {
      title,
      company: company || "Indeed Employer",
      location: location || "Not specified",
      description,
      portal: "indeed",
      source_url: url,
    };
  },

  extractJobList(doc: Document, url: string): ExtractedJob[] {
    const cards = Array.from(doc.querySelectorAll(".job_seen_beacon, .resultContent"));
    const items: ExtractedJob[] = [];
    for (const card of cards) {
      const link = card.querySelector("h2.jobTitle a") as HTMLAnchorElement | null;
      const title = firstText(card, ["h2.jobTitle span", "h2.jobTitle"]);
      const company = firstText(card, ["[data-testid='company-name']", ".companyName"]);
      const location = firstText(card, ["[data-testid='text-location']", ".companyLocation"]);
      const snippet = card.textContent?.replace(/\s+/g, " ").trim() || "";
      if (!title) continue;
      items.push({
        title,
        company: company || "Indeed Employer",
        location: location || "Not specified",
        description: `${title} at ${company}. ${snippet}`,
        portal: "indeed",
        source_url: link?.href || url,
      });
    }
    return items.slice(0, 30);
  },
};
