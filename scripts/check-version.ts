/// <reference types="node" />
import { readdirSync, readFileSync, realpathSync } from "node:fs";
import { join } from "node:path";

declare const Bun: {
  TOML: { parse: (text: string) => unknown };
  JSONC: { parse: (text: string) => unknown };
};

type Table = Record<string, unknown>;
type PackageEntry = { path: string; pkg: unknown };
type CrateEntry = { path: string; manifest: unknown };

function isTable(value: unknown): value is Table {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Narrow a required TOML table or JSON object without silently ignoring invalid data. */
export function table(value: unknown): Table {
  if (!isTable(value)) {
    throw new TypeError("invalid table");
  }
  return value;
}

const desktop = "apps/desktop/src-tauri";

/** Expand only the workspace's own manifests, before opening any member file. */
export function memberManifestPaths(cargoToml: unknown, root = "."): string[] {
  const { members } = table(table(cargoToml)["workspace"]);
  if (!Array.isArray(members)) {
    throw new TypeError("invalid workspace members");
  }
  const base = realpathSync(root);
  const crates = readdirSync(join(base, "crates"), { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => `crates/${entry.name}`)
    .toSorted();
  const remaining = new Set([desktop, ...crates]);
  const paths = members
    .flatMap((member: unknown) => {
      if (typeof member !== "string") {
        throw new TypeError("invalid workspace member");
      }
      return member === "crates/*" ? crates : [member];
    })
    .map((member) => {
      if (!remaining.delete(member)) {
        throw new Error("unknown or duplicate workspace member");
      }
      const path = `${member}/Cargo.toml`;
      const absolute = join(base, path);
      if (realpathSync(absolute) !== absolute) {
        throw new Error("linked workspace manifest");
      }
      return path;
    });
  if (remaining.size > 0) {
    throw new Error("missing workspace member");
  }
  return paths;
}

function validOptions(entry: Table, scope: "member" | "workspace"): boolean {
  return Object.entries(entry).every(([key, value]) => {
    if (key === "features") {
      return Array.isArray(value) && value.every((feature) => typeof feature === "string");
    }
    if (key === "default-features" || (scope === "member" && key === "optional")) {
      return typeof value === "boolean";
    }
    return scope === "member" ? key === "workspace" : ["path", "version", "package"].includes(key);
  });
}

function checkDependencies(
  section: unknown,
  members: Set<string>,
  internal: Set<string>,
  path: string,
  errors: string[],
): void {
  if (!isTable(section)) {
    errors.push(`${path}: invalid dependency section`);
    return;
  }
  for (const kind of ["dependencies", "dev-dependencies", "build-dependencies"]) {
    if (!(kind in section)) {
      continue;
    }
    const deps = section[kind];
    if (!isTable(deps)) {
      errors.push(`${path}: invalid ${kind}`);
      continue;
    }
    for (const [name, spec] of Object.entries(deps)) {
      const entry = typeof spec === "string" ? { version: spec } : spec;
      if (!isTable(entry)) {
        errors.push(`${path}: invalid dependency ${name}`);
        continue;
      }
      const pkg = entry["package"] ?? name;
      if (
        typeof pkg === "string" &&
        !("path" in entry) &&
        !members.has(name) &&
        !members.has(pkg) &&
        !internal.has(name)
      ) {
        continue;
      }
      if (!internal.has(name) || entry["workspace"] !== true || !validOptions(entry, "member")) {
        errors.push(`${path}: ${kind}.${name} must inherit its workspace pin`);
      }
    }
  }
}

/** Check published SDKs, inherited crate versions and the exact pins owned by bumpp. */
export function checkVersion(
  packages: PackageEntry[],
  cargoToml: unknown,
  cargoText: string,
  crates: CrateEntry[],
): string[] {
  const errors: string[] = [];
  const workspace = table(table(cargoToml)["workspace"]);
  const version = workspaceVersion(cargoToml);
  for (const { path, pkg } of packages) {
    if (isTable(pkg) && pkg["private"] === true) {
      continue;
    }
    if (!isTable(pkg) || typeof pkg["version"] !== "string") {
      errors.push(`${path}: missing string "version"`);
    } else if (pkg["version"] !== version) {
      errors.push(`version mismatch: ${path} has ${pkg["version"]}, Cargo.toml has ${version}`);
    }
  }

  const members = new Set<string>();
  for (const { path, manifest } of crates) {
    if (!isTable(manifest) || !isTable(manifest["package"])) {
      errors.push(`${path}: invalid package`);
      continue;
    }
    const { name, version: inherited } = manifest["package"];
    if (
      typeof name !== "string" ||
      path !== `${name === "ovo-desktop" ? desktop : `crates/${name}`}/Cargo.toml`
    ) {
      errors.push(`${path}: package name does not match member path`);
    } else {
      members.add(name);
    }
    if (
      !isTable(inherited) ||
      inherited["workspace"] !== true ||
      Object.keys(inherited).length !== 1
    ) {
      errors.push(`${path}: package version must be "version.workspace = true"`);
    }
  }

  const internal = new Set<string>();
  for (const [name, spec] of Object.entries(table(workspace["dependencies"]))) {
    const entry = typeof spec === "string" ? { version: spec } : table(spec);
    const pkg = entry["package"] ?? name;
    if (typeof pkg === "string" && !members.has(name) && !members.has(pkg) && !("path" in entry)) {
      continue;
    }
    internal.add(name);
    if (
      typeof pkg !== "string" ||
      !members.has(pkg) ||
      (members.has(name) && name !== pkg) ||
      pkg === "ovo-desktop" ||
      entry["path"] !== `crates/${pkg}` ||
      entry["version"] !== `=${version}` ||
      !validOptions(entry, "workspace")
    ) {
      errors.push(
        `Cargo.toml: internal dependency "${name}" must pin its member path at "=${version}"`,
      );
    }
  }
  for (const { manifest, path } of crates) {
    checkDependencies(manifest, members, internal, path, errors);
    if (isTable(manifest) && "target" in manifest) {
      if (!isTable(manifest["target"])) {
        errors.push(`${path}: invalid target table`);
        continue;
      }
      for (const target of Object.values(manifest["target"])) {
        checkDependencies(target, members, internal, path, errors);
      }
    }
  }

  // Match bumpp's non-JSON replacement, including v-prefixed versions.
  const escaped = version.replaceAll(/[.*+?^${}()|[\]\\]/g, String.raw`\$&`);
  const occurrences = cargoText.match(new RegExp(`(?:\\b|v)${escaped}\\b`, "g"))?.length ?? 0;
  const expected = 1 + internal.size;
  if (occurrences !== expected) {
    errors.push(
      `Cargo.toml: "${version}" appears ${occurrences} times, expected ${expected} ([workspace.package] plus internal path dependencies)`,
    );
  }
  return errors;
}

function readToml(path: string): Table {
  return table(Bun.TOML.parse(readFileSync(path, "utf8")));
}

/** The release tag and locked packages use the root workspace version. */
export function workspaceVersion(cargoToml: unknown = readToml("Cargo.toml")): string {
  const { version } = table(table(table(cargoToml)["workspace"])["package"]);
  if (typeof version !== "string") {
    throw new TypeError("invalid workspace version");
  }
  return version;
}

function checkLocks(crates: CrateEntry[], version: string): void {
  const workspaces = table(table(Bun.JSONC.parse(readFileSync("bun.lock", "utf8")))["workspaces"]);
  if (table(workspaces["packages/ovo"])["version"] !== version) {
    throw new Error("stale bun.lock");
  }
  const names = new Set(
    crates.map(({ manifest }) => {
      const { name } = table(table(manifest)["package"]);
      if (typeof name !== "string") {
        throw new TypeError("invalid package name");
      }
      return name;
    }),
  );
  const fuzz = table(readToml("fuzz/Cargo.toml")["dependencies"]);
  for (const path of ["Cargo.lock", "fuzz/Cargo.lock"]) {
    const entries = readToml(path)["package"];
    if (!Array.isArray(entries)) {
      throw new TypeError(`invalid ${path}`);
    }
    const required = new Set([...names].filter((name) => path === "Cargo.lock" || name in fuzz));
    const seen = new Set<string>();
    for (const entry of entries.map(table)) {
      const { name } = entry;
      if (typeof name !== "string" || !names.has(name)) {
        continue;
      }
      if (seen.has(name) || entry["version"] !== version || "source" in entry) {
        throw new Error(`stale ${path}`);
      }
      seen.add(name);
      required.delete(name);
    }
    if (required.size > 0) {
      throw new Error(`incomplete ${path}`);
    }
  }
}

function main(): void {
  const packages = readdirSync("packages", { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => {
      const path = join("packages", entry.name, "package.json");
      const pkg: unknown = JSON.parse(readFileSync(path, "utf8"));
      return { path, pkg };
    });
  const cargoText = readFileSync("Cargo.toml", "utf8");
  const cargoToml = Bun.TOML.parse(cargoText);
  const crates = memberManifestPaths(cargoToml).map((path) => ({
    path,
    manifest: readToml(path),
  }));
  const errors = checkVersion(packages, cargoToml, cargoText, crates);
  if (errors.length > 0) {
    for (const error of errors) {
      console.error(`check-version: ${error}`);
    }
    process.exitCode = 1;
    return;
  }
  checkLocks(crates, workspaceVersion(cargoToml));
}

if (import.meta.main) {
  try {
    main();
  } catch {
    console.error("check-version: invalid workspace versions, manifests or lockfiles");
    process.exitCode = 1;
  }
}
