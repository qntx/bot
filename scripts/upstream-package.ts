/// <reference types="node" />
/**
 * Resolve the installed `@earendil-works/pi-ai` package at the upstream version pinned in
 * `parity.json`. The pi packages are versioned lockstep, so the root pin is the pi-ai pin.
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

type JsonObject = Record<string, unknown>;

function isRecord(value: unknown): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function readJson(path: string): JsonObject {
  const value: unknown = JSON.parse(readFileSync(path, "utf8"));
  return isRecord(value) ? value : {};
}

export type UpstreamPackage = {
  /** Upstream package name. */
  name: string;
  /** Version pinned by parity.json. */
  version: string;
  /** Installed package directory. */
  directory: string;
};

/** Resolve the installed pi-ai package and fail when it is not the pinned version. */
export function resolvePiAiPackage(root: string): UpstreamPackage {
  const parity = readJson(join(root, "parity.json"));
  const upstream = isRecord(parity["upstream"]) ? parity["upstream"] : {};
  const { version } = upstream;
  if (typeof version !== "string") {
    throw new TypeError("parity.json has no upstream.version");
  }
  const name = "@earendil-works/pi-ai";
  const directory = dirname(dirname(fileURLToPath(import.meta.resolve(name))));
  const manifest = readJson(join(directory, "package.json"));
  if (manifest["version"] !== version) {
    throw new Error(
      `${name} installs version ${String(manifest["version"])}, not pinned version ${version}`,
    );
  }
  return { name, version, directory };
}
