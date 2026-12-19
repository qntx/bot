/// <reference types="node" />
/**
 * `check-catalog.ts` — the embedded model catalog matches the upstream pi-ai package at the parity
 * pin: `PIN` equals the installed upstream version, and every `crates/ovo-ai/catalog/<id>.json` is
 * byte-identical to the package's `dist/providers/data/<id>.json`. Refresh with `node
 * scripts/sync-catalog.ts`.
 */
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

import { resolvePiAiPackage } from "./upstream-package.ts";

const root = join(import.meta.dirname, "..");
const catalogDir = join(root, "crates/ovo-ai/catalog");
const upstream = resolvePiAiPackage(root);
const errors: string[] = [];

const pin = readFileSync(join(catalogDir, "PIN"), "utf8").trim();
if (pin !== upstream.version) {
  errors.push(
    `crates/ovo-ai/catalog/PIN is ${pin}, parity.json pins ${upstream.name}@${upstream.version}`,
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
      `crates/ovo-ai/catalog/${file}: ${upstream.name}@${upstream.version} has no such catalog`,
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
