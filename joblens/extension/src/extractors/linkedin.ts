import type { ExtractedJob, PortalExtractor } from "../types";

function firstText(doc: Document | Element, selectors: string[]): string {
  for (const sel of selectors) {
    const el = doc.querySelector(sel);
    const txt = el?.textContent?.replace(/\s+/g, " ").trim();
    if (txt && txt.length > 1) return txt;
  }
  return "";
}

export const linkedinExtractor: PortalExtractor = {
  portal: "linkedin",

  matchesHost(hostname: string): boolean {
    return hostname.includes("linkedin.com");
  },

  extractCurrentJob(doc: Document, url: string): ExtractedJob | null {
    const title = firstText(doc, [
      ".job-details-jobs-unified-top-card__job-title h1",
      ".job-details-jobs-unified-top-card__job-title",
      ".jobs-unified-top-card__job-title",
      "h1.t-24",
      "h1.top-card-layout__title",
      "h1",
    ]);

    const company = firstText(doc, [
      ".job-details-jobs-unified-top-card__company-name a",
      ".job-details-jobs-unified-top-card__company-name",
      ".jobs-unified-top-card__company-name a",
      ".topcard__org-name-link",
      ".jobs-details-top-card__company-url",
    ]);

    const location = firstText(doc, [
      ".job-details-jobs-unified-top-card__primary-description-container .tvm__text",
      ".jobs-unified-top-card__bullet",
      ".topcard__flavor--bullet",
    ]);

    const descEl =
      doc.querySelector("#job-details") ||
      doc.querySelector(".jobs-description__content") ||
      doc.querySelector(".jobs-description-content__text") ||
      doc.querySelector(".show-more-less-html__markup") ||
      doc.querySelector(".description__text");

    const description = descEl?.textContent?.replace(/\s+/g, " ").trim() || "";
    if (!title || description.length < 30) {
      return null;
    }

    return {
      title,
      company: company || "LinkedIn Employer",
      location: location || "Not specified",
      description,
      portal: "linkedin",
      source_url: url,
    };
  },

  extractJobList(doc: Document, url: string): ExtractedJob[] {
    const cards = Array.from(
      doc.querySelectorAll(
        ".jobs-search-results__list-item, .scaffold-layout__list-item, .base-card, li[data-occludable-job-id]"
      )
    );
    const items: ExtractedJob[] = [];
    const seen = new Set<string>();

    for (const card of cards) {
      const title = firstText(card, [
        ".job-card-list__title--link",
        ".job-card-container__link",
        ".base-search-card__title",
        "a strong",
      ]);
      const company = firstText(card, [
        ".artdeco-entity-lockup__subtitle",
        ".job-card-container__primary-description",
        ".base-search-card__subtitle",
      ]);
      const location = firstText(card, [
        ".artdeco-entity-lockup__caption",
        ".job-card-container__metadata-wrapper",
        ".job-search-card__location",
      ]);
      const linkEl = card.querySelector("a[href*='/jobs/view']") as HTMLAnchorElement | null;
      const snippet = card.textContent?.replace(/\s+/g, " ").trim() || "";
      const key = `${title}|${company}`;
      if (!title || seen.has(key)) continue;
      seen.add(key);

      items.push({
        title,
        company: company || "LinkedIn Employer",
        location: location || "Not specified",
        description: `${title} at ${company}. ${location}. ${snippet}`,
        portal: "linkedin",
        source_url: linkEl?.href || url,
      });
    }
    return items.slice(0, 30);
  },
};
