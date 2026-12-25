/// <reference types="node" />
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

// Validates parity.json: capability ids, referenced files, difference
// classes, and that every vector case's classes are declared by its
// capability. `checkParity` is pure and takes an injected filesystem so the
// failure modes are testable; the CLI below wires it to node:fs.

type JsonObject = Record<string, unknown>;

export type ParityFs = {
  fileExists: (path: string) => boolean;
  fileText: (path: string) => string | undefined;
  /** All files under `dir`, as repo-relative paths including `dir`; optional in tests. */
  listFiles?: (dir: string) => string[];
};

function isRecord(value: unknown): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function asStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) {
    return [];
  }
  return value.filter((item): item is string => typeof item === "string");
}

function generatorMentionsVector(scriptText: string, path: string): boolean {
  if (scriptText.includes(path)) {
    return true;
  }
  if (!path.startsWith("vectors/config/")) {
    return false;
  }
  const file = path.slice("vectors/config/".length);
  return new RegExp(`writeVectors\\(\\s*"${file.replaceAll(".", String.raw`\.`)}"`).test(
    scriptText,
  );
}

function vectorCaseClasses(fs: ParityFs, path: string): string[][] {
  const text = fs.fileText(path);
  if (text === undefined) {
    return [];
  }
  let document: unknown;
  try {
    document = JSON.parse(text);
  } catch {
    return [];
  }
  const cases = isRecord(document) ? document["cases"] : undefined;
  if (!Array.isArray(cases)) {
    return [];
  }
  return cases.map((entry) => (isRecord(entry) ? asStringArray(entry["classes"]) : []));
}

const HELPER_CALL = /vector(?:_cases)?\(\s*"([^"]+)"\s*\)/g;

/** The only module allowed to define the vector loaders. */
const HELPER_MODULE = "crates/ovo-testkit/src/support.rs";
const LOADER_DEFINITION = /\bfn\s+vector(?:_cases)?\s*[(<]/;

/** The literal paths a rust file loads through vector()/vector_cases(). */
export function helperLoadedPaths(rustText: string): string[] {
  return [...rustText.matchAll(HELPER_CALL)].map((match) => match[1] ?? "");
}

/** `text` with every vector()/vector_cases() call removed. */
function withoutHelperCalls(text: string): string {
  return text.replaceAll(HELPER_CALL, "");
}

/** Validate one vector file's generator header, cases/files shape and node pin. */
function validateVectorHeader(
  fs: ParityFs,
  id: string,
  path: string,
  expectedNode: string | undefined,
  errors: string[],
): void {
  const text = fs.fileText(path) ?? "";
  let document: unknown;
  try {
    document = JSON.parse(text);
  } catch {
    errors.push(`${id}: vector ${path} is not valid JSON`);
    return;
  }
  if (!isRecord(document)) {
    errors.push(`${id}: vector ${path} is not an object with a generator header`);
    return;
  }
  const { generator } = document;
  if (isRecord(generator)) {
    const { script } = generator;
    const { node } = generator;
    if (typeof script !== "string" || !fs.fileExists(script)) {
      errors.push(`${id}: vector ${path} generator script missing: ${String(script)}`);
    } else if (!generatorMentionsVector(fs.fileText(script) ?? "", path)) {
      errors.push(
        `${id}: vector ${path} generator script does not mention the vector path: ${script}`,
      );
    }
    if (expectedNode !== undefined && node !== expectedNode) {
      errors.push(
        `${id}: vector ${path} generator node ${String(node)} does not match .node-version (${expectedNode})`,
      );
    }
  } else {
    errors.push(`${id}: vector ${path} lacks the generator header`);
  }
  if (path === "vectors/upstream/tests.json") {
    if (!isRecord(document["files"])) {
      errors.push(`${id}: vector ${path} lacks a files object`);
    }
  } else if (!Array.isArray(document["cases"])) {
    errors.push(`${id}: vector ${path} lacks a cases array`);
  } else if (document["cases"].length === 0) {
    errors.push(`${id}: vector ${path} has an empty cases array`);
  }
}

/** The `generator.upstream` field of a vector file, when a string. */
function vectorUpstream(fs: ParityFs, path: string): string | undefined {
  const text = fs.fileText(path);
  if (text === undefined) {
    return undefined;
  }
  try {
    const document: unknown = JSON.parse(text);
    if (isRecord(document) && isRecord(document["generator"])) {
      const { upstream } = document["generator"];
      return typeof upstream === "string" ? upstream : undefined;
    }
  } catch {
    return undefined;
  }
  return undefined;
}

const UPSTREAM_PACKAGE_PATTERN = /^(@[a-z0-9-]+\/)?[a-z0-9.-]+@\d+\.\d+\.\d+$/;

/** `name@x.y.z` → `x.y.z` (the part after the last `@`). */
function packageVersion(field: string): string {
  return field.slice(field.lastIndexOf("@") + 1);
}

/** Validate one capability's optional upstreamPackage pin. */
function checkUpstreamPackage(
  fs: ParityFs,
  id: string,
  capability: JsonObject,
  parityVersion: string | undefined,
  errors: string[],
): void {
  const field = capability["upstreamPackage"];
  const vectors = asStringArray(capability["vectors"]);
  if (typeof field === "string") {
    if (!UPSTREAM_PACKAGE_PATTERN.test(field)) {
      errors.push(
        `${id}: upstreamPackage "${field}" must match ${UPSTREAM_PACKAGE_PATTERN.source}`,
      );
    }
    let devDeps: JsonObject = {};
    try {
      const manifest: unknown = JSON.parse(fs.fileText("package.json") ?? "{}");
      if (isRecord(manifest) && isRecord(manifest["devDependencies"])) {
        devDeps = manifest["devDependencies"];
      }
    } catch {
      // A missing or malformed manifest fails the dependency check below.
    }
    const name = field.slice(0, field.lastIndexOf("@"));
    const version = packageVersion(field);
    const pinned = Object.entries(devDeps).some(
      ([key, value]) => value === `npm:${name}@${version}` || (key === name && value === version),
    );
    if (!pinned) {
      errors.push(
        `${id}: upstreamPackage ${field} is not pinned in package.json devDependencies (npm:${name}@${version} or "${name}": "${version}")`,
      );
    }
    for (const path of vectors) {
      if (!fs.fileExists(path)) {
        continue;
      }
      const upstream = vectorUpstream(fs, path);
      if (upstream !== field) {
        errors.push(
          `${id}: vector ${path} generator upstream ${String(upstream)} does not equal upstreamPackage ${field}`,
        );
      }
    }
    return;
  }
  if (field !== undefined) {
    errors.push(`${id}: upstreamPackage must be a string like "name@x.y.z"`);
    return;
  }
  // Without a per-capability pin a vector's generator upstream, when set,
  // must name the pinned upstream version.
  for (const path of vectors) {
    if (!fs.fileExists(path)) {
      continue;
    }
    const upstream = vectorUpstream(fs, path);
    if (upstream !== undefined && packageVersion(upstream) !== parityVersion) {
      errors.push(
        `${id}: vector ${path} generator upstream ${upstream} does not name the pinned version ${String(parityVersion)}`,
      );
    }
  }
}

const ID_PATTERN = /^[A-Z]+(-[A-Z0-9]+)+$/;

function positiveInteger(value: unknown): boolean {
  return typeof value === "number" && Number.isSafeInteger(value) && value > 0;
}

function auditError(audit: unknown): string | undefined {
  if (!isRecord(audit) || !positiveInteger(audit["round"])) {
    return "audit needs a positive integer round";
  }
  const { issues, status } = audit;
  if (
    status !== "proven" &&
    status !== "missing" &&
    status !== "divergent" &&
    status !== "partial"
  ) {
    return "audit status must be missing, divergent, partial or proven";
  }
  if (
    !Array.isArray(issues) ||
    !issues.every(positiveInteger) ||
    new Set(issues).size !== issues.length
  ) {
    return "audit issues must be unique positive integers";
  }
  if ((status === "proven") !== (issues.length === 0)) {
    return "audit issues must be empty for proven capabilities and nonempty for gaps";
  }
  return undefined;
}

/** Validate a parsed parity.json; returns one error string per violation. */
export function checkParity(parity: unknown, fs: ParityFs, upstream = false): string[] {
  const errors: string[] = [];
  const root = isRecord(parity) ? parity : {};
  const classes = isRecord(root["classes"]) ? root["classes"] : {};
  const definedClasses = new Set(Object.keys(classes));
  const usedClasses = new Set<string>();
  const capabilities = Array.isArray(root["capabilities"]) ? root["capabilities"] : [];
  const seenIds = new Set<string>();

  for (const capability of capabilities) {
    const entry = isRecord(capability) ? capability : {};
    const id = typeof entry["id"] === "string" ? entry["id"] : "<missing>";
    if (typeof entry["id"] === "string") {
      if (!ID_PATTERN.test(id)) {
        errors.push(`${id}: id must match ${ID_PATTERN.source}`);
      }
      if (seenIds.has(id)) {
        errors.push(`${id}: duplicate capability id`);
      }
      seenIds.add(id);
    } else {
      errors.push("capability: missing string id");
    }

    const error = auditError(entry["audit"]);
    if (error !== undefined) {
      errors.push(`${id}: ${error}`);
    }

    const capabilityClasses = asStringArray(entry["classes"]);
    for (const name of capabilityClasses) {
      usedClasses.add(name);
      if (!definedClasses.has(name)) {
        errors.push(`${id}: class "${name}" is not defined in parity.json classes`);
      }
    }
    const classSet = new Set(capabilityClasses);

    for (const path of asStringArray(entry["vectors"])) {
      if (!fs.fileExists(path)) {
        errors.push(`${id}: vector file missing: ${path}`);
        continue;
      }
      for (const caseClasses of vectorCaseClasses(fs, path)) {
        for (const name of caseClasses) {
          if (!classSet.has(name)) {
            errors.push(`${id}: vector ${path} case uses undeclared class "${name}"`);
          }
        }
      }
    }

    for (const path of asStringArray(entry["rust"])) {
      if (!fs.fileExists(path)) {
        errors.push(`${id}: rust file missing: ${path}`);
        continue;
      }
      const text = fs.fileText(path) ?? "";
      const escaped = id.replaceAll(/[.*+?^${}()|[\]\\]/g, String.raw`\$&`);
      const marker = new RegExp(`parity: ${escaped}(?![A-Z0-9-])`);
      if (!marker.test(text)) {
        errors.push(`${id}: rust file lacks "parity: ${id}" marker: ${path}`);
      }
    }

    if (upstream) {
      for (const path of asStringArray(entry["upstream"])) {
        if (!fs.fileExists(join("3rdparty", "pi", path))) {
          errors.push(`${id}: upstream file missing: ${path}`);
        }
      }
    }

    const parityVersion =
      isRecord(root["upstream"]) && typeof root["upstream"]["version"] === "string"
        ? root["upstream"]["version"]
        : undefined;
    checkUpstreamPackage(fs, id, entry, parityVersion, errors);
  }

  for (const name of definedClasses) {
    if (!usedClasses.has(name)) {
      errors.push(`class "${name}" is defined but never used`);
    }
  }

  // (1) Every listed vector carries the generator header: an existing script
  // whose text mentions the vector path, the node version of `.node-version`,
  // and a cases array (the upstream inventory holds a files object instead).
  const nodeText = fs.fileText(".node-version");
  const expectedNode = nodeText === undefined ? undefined : `v${nodeText.trim().replace(/^v/, "")}`;
  if (expectedNode === undefined) {
    errors.push(".node-version missing");
  }
  const vectorPaths = new Set<string>();
  const capabilityVectors = new Map<string, { vectors: string[]; rust: string[] }>();
  for (const capability of capabilities) {
    const entry = isRecord(capability) ? capability : {};
    const id = typeof entry["id"] === "string" ? entry["id"] : "<missing>";
    capabilityVectors.set(id, {
      vectors: asStringArray(entry["vectors"]),
      rust: asStringArray(entry["rust"]),
    });
    for (const path of asStringArray(entry["vectors"])) {
      vectorPaths.add(path);
      if (fs.fileExists(path)) {
        validateVectorHeader(fs, id, path, expectedNode, errors);
      }
    }
  }
  // The upstream inventory is not listed by any capability but carries the
  // same generator header.
  if (fs.fileExists("vectors/upstream/tests.json")) {
    validateVectorHeader(fs, "UPSTREAM-TESTS", "vectors/upstream/tests.json", expectedNode, errors);
  } else {
    errors.push("vector file missing: vectors/upstream/tests.json");
  }

  // (2) Each vector of a capability is loaded through vector()/vector_cases()
  // in at least one of the capability's rust files.
  const rustTextCache = new Map<string, string>();
  const rustText = (path: string): string => {
    let text = rustTextCache.get(path);
    if (text === undefined) {
      text = fs.fileText(path) ?? "";
      rustTextCache.set(path, text);
    }
    return text;
  };
  for (const capability of capabilities) {
    const entry = isRecord(capability) ? capability : {};
    const id = typeof entry["id"] === "string" ? entry["id"] : "<missing>";
    const vectors = asStringArray(entry["vectors"]);
    const rustFiles = asStringArray(entry["rust"]);
    for (const path of vectors) {
      const loaded = rustFiles.some((rust) => helperLoadedPaths(rustText(rust)).includes(path));
      if (!loaded) {
        errors.push(
          `${id}: vector ${path} is not loaded through vector()/vector_cases() in any rust file`,
        );
      }
    }
  }

  // (3)/(4) scan rust files: every file named by a capability plus every
  // source and test file of every crate, except the one helper module that
  // defines vector()/vector_cases(); a loader defined anywhere else could
  // skip a missing or empty vector silently.
  const rustPaths = new Set<string>();
  for (const capability of capabilities) {
    const entry = isRecord(capability) ? capability : {};
    for (const path of asStringArray(entry["rust"])) {
      rustPaths.add(path);
    }
  }
  const crateFile = /^crates\/[^/]+\/(?:tests|src)\/.*\.rs$/;
  for (const path of fs.listFiles?.("crates") ?? []) {
    if (crateFile.test(path)) {
      rustPaths.add(path);
    }
  }
  const vectorOwners = new Map<string, Array<{ id: string; rust: string[] }>>();
  for (const capability of capabilities) {
    const entry = isRecord(capability) ? capability : {};
    const id = typeof entry["id"] === "string" ? entry["id"] : "<missing>";
    for (const path of asStringArray(entry["vectors"])) {
      const owners = vectorOwners.get(path) ?? [];
      owners.push({ id, rust: asStringArray(entry["rust"]) });
      vectorOwners.set(path, owners);
    }
  }
  for (const rust of [...rustPaths].toSorted()) {
    if (!fs.fileExists(rust)) {
      continue;
    }
    if (rust === HELPER_MODULE) {
      continue;
    }
    const text = rustText(rust);
    if (LOADER_DEFINITION.test(text)) {
      errors.push(
        `${rust}: defines its own vector loader; load vectors through ovo_testkit::support`,
      );
    }
    if (withoutHelperCalls(text).includes("vectors/")) {
      errors.push(`${rust}: mentions vectors/ outside vector()/vector_cases() helper calls`);
    }
    for (const path of helperLoadedPaths(text)) {
      const owners = vectorOwners.get(path) ?? [];
      if (!owners.some((owner) => owner.rust.includes(rust))) {
        errors.push(
          `${rust}: loads ${path} but no capability covering this file lists that vector`,
        );
      }
    }
  }

  // (5) orphans: every file under vectors/ is listed by a capability, or is
  // the upstream inventory or the README.
  for (const path of fs.listFiles?.("vectors") ?? []) {
    if (
      path !== "vectors/README.md" &&
      path !== "vectors/upstream/tests.json" &&
      !vectorPaths.has(path)
    ) {
      errors.push(`orphan vector file not listed by any capability: ${path}`);
    }
  }

  return errors;
}

const MILESTONE_PATTERN = /^M[0-9]$/;

/** Why an owner entry is invalid, or `undefined` when it is valid. */
function ownerError(owner: unknown, capabilities: Set<string>): string | undefined {
  if (Array.isArray(owner)) {
    if (owner.length === 0) {
      return "lists no capability";
    }
    const unknown = owner.filter((id) => typeof id !== "string" || !capabilities.has(id));
    return unknown.length > 0
      ? `names capabilities not in parity.json: ${unknown.join(", ")}`
      : undefined;
  }
  if (!isRecord(owner)) {
    return "must be a capability list or an object";
  }
  if (typeof owner["e2e"] === "string" || typeof owner["excluded"] === "string") {
    return Object.keys(owner).length === 1 ? undefined : "takes no other fields";
  }
  const { milestone } = owner;
  if (typeof milestone !== "string" || !MILESTONE_PATTERN.test(milestone)) {
    return 'needs "e2e", "excluded" or a "milestone" like "M5"';
  }
  const { capability } = owner;
  if (
    capability !== undefined &&
    (typeof capability !== "string" || !ID_PATTERN.test(capability))
  ) {
    return `capability must match ${ID_PATTERN.source}`;
  }
  return undefined;
}

/**
 * Validate `parity.json` `upstreamTests` against the upstream test inventory: the inventory is of
 * the pinned commit, every listed file has an owner (its own entry, else the longest directory
 * entry ending in `/` above it), every entry owns a listed file, and every owner is valid. Exact
 * file entries may point outside the pinned inventory when every owned capability declares a
 * different upstreamPackage pin; that package's tests are not part of the root inventory.
 */
export function checkUpstreamTests(parity: unknown, inventory: unknown): string[] {
  const errors: string[] = [];
  const root = isRecord(parity) ? parity : {};
  const commit = isRecord(root["upstream"]) ? root["upstream"]["commit"] : undefined;
  const listed = isRecord(inventory) ? inventory : {};
  if (listed["commit"] !== commit) {
    errors.push(
      `upstream test inventory is of ${String(listed["commit"])}, parity.json pins ${String(commit)}`,
    );
  }
  const files = Object.keys(isRecord(listed["files"]) ? listed["files"] : {});
  const owners = isRecord(root["upstreamTests"]) ? root["upstreamTests"] : {};
  const capabilityEntries = Array.isArray(root["capabilities"]) ? root["capabilities"] : [];
  const capabilities = new Set(
    capabilityEntries
      .map((entry) => (isRecord(entry) ? entry["id"] : undefined))
      .filter((id): id is string => typeof id === "string"),
  );
  const upstream = isRecord(root["upstream"]) ? root["upstream"] : {};
  const rootPackage = `${String(upstream["package"])}@${String(upstream["version"])}`;
  const capabilityPackages = new Map(
    capabilityEntries.filter(isRecord).map((entry) => [entry["id"], entry["upstreamPackage"]]),
  );
  const outsidePinnedInventory = (owner: unknown): boolean =>
    Array.isArray(owner) &&
    owner.length > 0 &&
    owner.every(
      (id) =>
        typeof id === "string" &&
        typeof capabilityPackages.get(id) === "string" &&
        capabilityPackages.get(id) !== rootPackage,
    );
  const used = new Set<string>();
  for (const file of files) {
    const key =
      file in owners
        ? file
        : Object.keys(owners)
            .filter((entry) => entry.endsWith("/") && file.startsWith(entry))
            .toSorted((a, b) => b.length - a.length)[0];
    if (key === undefined) {
      errors.push(`upstream test ${file} has no owner in parity.json upstreamTests`);
    } else {
      used.add(key);
    }
  }
  for (const [key, owner] of Object.entries(owners)) {
    if (!used.has(key) && !outsidePinnedInventory(owner)) {
      errors.push(`upstreamTests entry ${key} owns no listed upstream test`);
    }
    const error = ownerError(owner, capabilities);
    if (error !== undefined) {
      errors.push(`upstreamTests entry ${key} ${error}`);
    }
  }
  return errors;
}

if (import.meta.main) {
  const upstream = process.argv.includes("--upstream");
  const parity = JSON.parse(readFileSync("parity.json", "utf8")) as unknown;
  const fs: ParityFs = {
    fileExists: (path) => existsSync(path),
    fileText: (path) => (existsSync(path) ? readFileSync(path, "utf8") : undefined),
    listFiles: (dir) =>
      readdirSync(dir, { recursive: true, withFileTypes: true })
        .filter((entry) => entry.isFile())
        .map((entry) => join(entry.parentPath, entry.name))
        .toSorted(),
  };
  const inventory = JSON.parse(readFileSync("vectors/upstream/tests.json", "utf8")) as unknown;
  const errors = [...checkParity(parity, fs, upstream), ...checkUpstreamTests(parity, inventory)];
  for (const error of errors) {
    console.error(`parity: ${error}`);
  }
  if (errors.length > 0) {
    process.exitCode = 1;
  }
}
