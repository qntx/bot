/// <reference types="node" />
/**
 * Resolve the installed dependency that provides a capability's upstream package pin. During a
 * re-pin the dependency can be either the package itself (`@earendil-works/pi-ai`) or an npm alias
 * (`pi-ai-1.10.0`); the capability pin in parity.json is the source of truth.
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
  /** Dependency key to import (`@earendil-works/pi-ai` or its alias). */
  dependency: string;
  /** Upstream package name the dependency provides. */
  name: string;
  /** Upstream package version the capability pins. */
  version: string;
  /** Installed package directory. */
  directory: string;
};

/**
 * Resolve the dependency providing `parity.json`'s pin for `capabilityId`: its `upstreamPackage`
 * override, or the default pin when it has none.
 */
export function resolveUpstreamPackage(root: string, capabilityId: string): UpstreamPackage {
  const parity = readJson(join(root, "parity.json"));
  const capabilities = Array.isArray(parity["capabilities"]) ? parity["capabilities"] : [];
  const capability = capabilities.filter(isRecord).find((entry) => entry["id"] === capabilityId);
  const fallback = isRecord(parity["upstream"]) ? parity["upstream"] : {};
  const pin =
    typeof capability?.["upstreamPackage"] === "string"
      ? capability["upstreamPackage"]
      : typeof fallback["package"] === "string" && typeof fallback["version"] === "string"
        ? `${fallback["package"]}@${fallback["version"]}`
        : undefined;
  if (pin === undefined) {
    throw new TypeError(
      `parity.json capability ${capabilityId} has no pin and there is no default`,
    );
  }
  const split = pin.lastIndexOf("@");
  if (split <= 0) {
    throw new Error(`parity.json capability ${capabilityId} has invalid upstreamPackage ${pin}`);
  }
  const name = pin.slice(0, split);
  const version = pin.slice(split + 1);
  const { devDependencies } = readJson(join(root, "package.json"));
  const entries = isRecord(devDependencies) ? Object.entries(devDependencies) : [];
  const direct = entries.find(([key, value]) => key === name && value === version);
  const alias = entries.find(([, value]) => value === `npm:${name}@${version}`);
  const dependency = direct?.[0] ?? alias?.[0];
  if (dependency === undefined) {
    throw new Error(`package.json has no dependency providing ${name}@${version}`);
  }
  const directory = dirname(dirname(fileURLToPath(import.meta.resolve(dependency))));
  return { dependency, name, version, directory };
}
