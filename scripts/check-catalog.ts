/// <reference types="node" />
/**
 * `check-catalog.ts` — the embedded model catalog matches the upstream package pinned by
 * AI-CATALOG-EMBED: `PIN` equals the installed upstream version, and every
 * `crates/ovo-ai/catalog/<id>.json` is byte-identical to the package's
 * `dist/providers/data/<id>.json`. Refresh with `node scripts/sync-catalog.ts`.
 */
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

import { resolveUpstreamPackage } from "./upstream-package.ts";

const root = join(import.meta.dirname, "..");
const catalogDir = join(root, "crates/ovo-ai/catalog");
const upstream = resolveUpstreamPackage(root, "AI-CATALOG-EMBED");
const errors: string[] = [];

const pin = readFileSync(join(catalogDir, "PIN"), "utf8").trim();
const manifest: unknown = JSON.parse(
  readFileSync(join(upstream.directory, "package.json"), "utf8"),
);
const installed =
  typeof manifest === "object" && manifest !== null && "version" in manifest
    ? String(manifest.version)
    : undefined;
if (pin !== upstream.version) {
  errors.push(
    `crates/ovo-ai/catalog/PIN is ${pin}, parity.json pins ${upstream.name}@${upstream.version}`,
  );
}
if (pin !== installed) {
  errors.push(
    `crates/ovo-ai/catalog/PIN is ${pin}, the installed ${upstream.dependency} is ${String(installed)}`,
  );
}

const files = readdirSync(catalogDir).filter((file) => file.endsWith(".json"));
if (files.length === 0) {
  errors.push("crates/ovo-ai/catalog has no provider catalogs");
}
for (const file of files) {
  const source = join(upstream.directory, "dist/providers/data", file);
  if (!existsSync(source)) {
    errors.push(
      `crates/ovo-ai/catalog/${file}: ${upstream.name}@${String(installed)} has no such catalog`,
    );
  } else if (!readFileSync(join(catalogDir, file)).equals(readFileSync(source))) {
    errors.push(
      `crates/ovo-ai/catalog/${file} differs from ${upstream.name}@${upstream.version}; run node scripts/sync-catalog.ts`,
    );
  }
}

if (errors.length > 0) {
  throw new Error(`catalog check failed:\n${errors.join("\n")}`);
}
console.log(`catalog: ${files.length} providers match ${upstream.name}@${pin}`);
