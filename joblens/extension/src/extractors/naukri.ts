import type { ExtractedJob, PortalExtractor } from "../types";

function firstText(doc: Document | Element, selectors: string[]): string {
  for (const sel of selectors) {
    const el = doc.querySelector(sel);
    const txt = el?.textContent?.replace(/\s+/g, " ").trim();
    if (txt && txt.length > 1) return txt;
  }
  return "";
}

export const naukriExtractor: PortalExtractor = {
  portal: "naukri",

  matchesHost(hostname: string): boolean {
    return hostname.includes("naukri.com");
  },

  extractCurrentJob(doc: Document, url: string): ExtractedJob | null {
    const title = firstText(doc, [
      "h1.styles_jd-header-title__rZwM1",
      "h1[class*='jd-header-title']",
      ".jd-header-title",
      "h1",
    ]);
    const company = firstText(doc, [
      "div[class*='jd-header-comp-name'] a",
      ".jd-header-comp-name a",
      "a[class*='comp-name']",
    ]);
    const location = firstText(doc, [
      "span[class*='jhc__location']",
      ".locWdth",
      "[class*='location']",
    ]);
    const descEl =
      doc.querySelector("section[class*='job-desc']") ||
      doc.querySelector("div[class*='dang-inner-html']") ||
      doc.querySelector(".job-desc");
    const skillsText = Array.from(doc.querySelectorAll("a[class*='chip'], .key-skill a"))
      .map((el) => el.textContent?.trim())
      .filter(Boolean)
      .join(", ");

    const rawDesc = descEl?.textContent?.replace(/\s+/g, " ").trim() || "";
    const description = skillsText ? `${rawDesc}\nKey skills: ${skillsText}` : rawDesc;
    if (!title || description.length < 25) return null;

    return {
      title,
      company: company || "Naukri Employer",
      location: location || "India",
      description,
      portal: "naukri",
      source_url: url,
    };
  },

  extractJobList(doc: Document, url: string): ExtractedJob[] {
    const cards = Array.from(doc.querySelectorAll(".srp-jobtuple-wrapper, article.jobTuple"));
    const items: ExtractedJob[] = [];
    for (const card of cards) {
      const titleEl = card.querySelector("a.title") as HTMLAnchorElement | null;
      const title = titleEl?.textContent?.trim() || "";
      const company = firstText(card, ["a.comp-name", ".subTitle"]);
      const location = firstText(card, [".locWdth", ".location"]);
      const snippet = card.textContent?.replace(/\s+/g, " ").trim() || "";
      if (!title) continue;
      items.push({
        title,
        company: company || "Naukri Employer",
        location: location || "India",
        description: `${title} at ${company}. ${snippet}`,
        portal: "naukri",
        source_url: titleEl?.href || url,
      });
    }
    return items.slice(0, 30);
  },
};
