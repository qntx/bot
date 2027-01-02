/// <reference types="node" />
/**
 * `sync-catalog.ts` — copy the built-in model catalog of the registered providers from the upstream
 * pi-ai package at the parity pin into `crates/ovo-ai/catalog/` and record the version in `PIN`.
 *
 * The registered providers are the `<id>.json` files already in the catalog directory; ids passed
 * as arguments are added. Files are copied byte for byte: `check-catalog.ts` compares them with the
 * package on every lint. Run with `node scripts/sync-catalog.ts [provider ...]`.
 */
import { copyFileSync, existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import { resolvePiAiPackage } from "./upstream-package.ts";

const root = join(import.meta.dirname, "..");
const catalogDir = join(root, "crates/ovo-ai/catalog");
const upstream = resolvePiAiPackage(root);
const dataDir = join(upstream.directory, "dist/providers/data");

const registered = readdirSync(catalogDir)
  .filter((file) => file.endsWith(".json"))
  .map((file) => file.slice(0, -".json".length));
const providers = [...new Set([...registered, ...process.argv.slice(2)])].toSorted();
for (const provider of providers) {
  const source = join(dataDir, `${provider}.json`);
  if (!existsSync(source)) {
    throw new Error(
      `${upstream.name}@${upstream.version} has no catalog for provider "${provider}"`,
    );
  }
  copyFileSync(source, join(catalogDir, `${provider}.json`));
}
writeFileSync(join(catalogDir, "PIN"), `${upstream.version}\n`);
// oxlint-disable-next-line no-unsafe-type-assertion -- manifest generatedAt is a string in upstream pi-ai
const manifest = JSON.parse(readFileSync(join(dataDir, ".manifest.json"), "utf8")) as {
  generatedAt?: string;
};
if (typeof manifest.generatedAt !== "string" || Number.isNaN(Date.parse(manifest.generatedAt))) {
  throw new TypeError(
    `${upstream.name}@${upstream.version} .manifest.json lacks valid generatedAt`,
  );
}
writeFileSync(join(catalogDir, "GENERATED_AT"), `${manifest.generatedAt}\n`);
console.log(
  `crates/ovo-ai/catalog: ${providers.length} providers from ${upstream.name}@${upstream.version}`,
);
