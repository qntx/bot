/// <reference types="node" />
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

export type OfflineViewerCheck = {
  htmlPath: string;
  requiredIds: string[];
  requiredFilters: string[];
  hasExternalRefs: boolean;
  usesInnerHtml: boolean;
};

const REQUIRED_IDS = [
  "hamburger",
  "sidebar",
  "sidebar-overlay",
  "tree-search",
  "tree-container",
  "tree-status",
  "content",
  "header-container",
  "messages",
  "image-modal",
  "modal-image",
  "session-data",
];

const REQUIRED_FILTERS = ["default", "no-tools", "user-only", "labeled-only", "all"];

/**
 * Static offline contract check for an exported session HTML file. Headless Chromium interaction
 * checks execute in CI when Playwright is installed.
 */
export function offlineViewer(htmlPath: string): OfflineViewerCheck {
  const html = readFileSync(resolve(htmlPath), "utf8");
  const missingIds = REQUIRED_IDS.filter((id) => !html.includes(`id="${id}"`));
  if (missingIds.length > 0) {
    throw new Error(`Missing viewer DOM ids: ${missingIds.join(", ")}`);
  }
  const missingFilters = REQUIRED_FILTERS.filter(
    (filter) => !html.includes(`data-filter="${filter}"`),
  );
  if (missingFilters.length > 0) {
    throw new Error(`Missing viewer filters: ${missingFilters.join(", ")}`);
  }
  const hasExternalRefs =
    html.includes("<link ") ||
    html.includes("<script src=") ||
    html.includes("https://") ||
    html.includes("http://");
  if (hasExternalRefs) {
    throw new Error("Exported HTML must not reference external assets or remote URLs");
  }
  const usesInnerHtml = html.includes(".innerHTML");
  if (usesInnerHtml) {
    throw new Error("Exported HTML viewer must not assign innerHTML");
  }
  return {
    htmlPath: resolve(htmlPath),
    requiredIds: [...REQUIRED_IDS],
    requiredFilters: [...REQUIRED_FILTERS],
    hasExternalRefs,
    usesInnerHtml,
  };
}

if (import.meta.main) {
  const target = process.argv.at(2);
  if (target === undefined || target === "") {
    throw new Error("Usage: check-export-viewer.ts <exported.html>");
  }
  const result = offlineViewer(target);
  console.log(`OK: ${result.htmlPath} (${result.requiredFilters.length} filters)`);
}
