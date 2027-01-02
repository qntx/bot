/// <reference types="node" />
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, relative, resolve } from "node:path";

export type ExpectedNotices = {
  licenseMit: Buffer;
  licenseApache: Buffer;
  thirdParty: Buffer;
};

export type VerifyPublishedOptions = {
  packageName: string;
  version: string;
  tarballBytes: Uint8Array;
  registryUrl?: string;
  fetchImpl?: typeof fetch;
};

const EXPECTED_FILES = [
  "package/LICENSE-APACHE",
  "package/LICENSE-MIT",
  "package/README.md",
  "package/THIRD_PARTY.md",
  "package/dist/index.d.mts",
  "package/dist/index.mjs",
  "package/package.json",
] as const;

const REPO_ROOT = resolve(import.meta.dirname, "../..");

export function tarballIntegrity(bytes: Uint8Array): string {
  return `sha512-${createHash("sha512").update(bytes).digest("base64")}`;
}

export function readExpectedNotices(repoRoot: string = REPO_ROOT): ExpectedNotices {
  return {
    licenseMit: readFileSync(join(repoRoot, "LICENSE-MIT")),
    licenseApache: readFileSync(join(repoRoot, "LICENSE-APACHE")),
    thirdParty: readFileSync(join(repoRoot, "THIRD_PARTY.md")),
  };
}

function collectFiles(root: string, current: string, out: Map<string, Buffer>): void {
  for (const name of readdirSync(current)) {
    const fullPath = join(current, name);
    const stats = statSync(fullPath);
    if (stats.isDirectory()) {
      collectFiles(root, fullPath, out);
    } else if (stats.isFile()) {
      const key = relative(root, fullPath).replaceAll("\\", "/");
      out.set(key, readFileSync(fullPath));
    } else {
      throw new Error(`Unexpected non-regular tarball entry: ${relative(root, fullPath)}`);
    }
  }
}

export function inspectTarball(tarballPath: string): Map<string, Buffer> {
  const extractDir = mkdtempSync(join(tmpdir(), "ovo-tar-check-"));
  try {
    execFileSync("tar", ["-xzf", resolve(tarballPath), "-C", extractDir], {
      stdio: "pipe",
    });
    const entries = new Map<string, Buffer>();
    collectFiles(extractDir, extractDir, entries);
    return entries;
  } finally {
    rmSync(extractDir, { recursive: true, force: true });
  }
}

function assertNoticeMatches(entries: Map<string, Buffer>, key: string, expected: Buffer): void {
  const actual = entries.get(key);
  if (actual === undefined) {
    throw new Error(`Missing required tarball entry: ${key}`);
  }
  if (!actual.equals(expected)) {
    throw new Error(`Tarball notice mismatch: ${key}`);
  }
}

export function verifyTarballContents(
  entries: Map<string, Buffer>,
  expectedNotices: ExpectedNotices,
): void {
  const actualKeys = [...entries.keys()].toSorted();
  for (const expectedKey of EXPECTED_FILES) {
    if (!entries.has(expectedKey)) {
      throw new Error(`Missing required tarball entry: ${expectedKey}`);
    }
  }
  const expectedSet = new Set<string>(EXPECTED_FILES);
  const extras = actualKeys.filter((key) => !expectedSet.has(key));
  if (extras.length > 0) {
    throw new Error(`Unexpected tarball entries: ${extras.join(", ")}`);
  }
  assertNoticeMatches(entries, "package/LICENSE-MIT", expectedNotices.licenseMit);
  assertNoticeMatches(entries, "package/LICENSE-APACHE", expectedNotices.licenseApache);
  assertNoticeMatches(entries, "package/THIRD_PARTY.md", expectedNotices.thirdParty);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export async function verifyPublishedTarball(
  options: VerifyPublishedOptions,
): Promise<{ integrity: string }> {
  const integrity = tarballIntegrity(options.tarballBytes);
  const baseUrl = (options.registryUrl ?? "https://registry.npmjs.org").replace(/\/+$/, "");
  const encodedPkg = encodeURIComponent(options.packageName);
  const encodedVersion = encodeURIComponent(options.version);
  const url = `${baseUrl}/${encodedPkg}/${encodedVersion}`;
  const fetcher = options.fetchImpl ?? fetch;

  let response: Response;
  try {
    response = await fetcher(url, {
      headers: { Accept: "application/json" },
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new Error(`npm release unconfirmed: ${message}`, { cause: error });
  }
  if (!response.ok) {
    throw new Error(`npm release unconfirmed: HTTP ${String(response.status)}`);
  }

  let metadata: unknown;
  try {
    metadata = await response.json();
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new Error(`npm release unconfirmed: invalid JSON (${message})`, { cause: error });
  }

  const dist = isRecord(metadata) ? metadata["dist"] : undefined;
  const remoteIntegrity = isRecord(dist) ? dist["integrity"] : undefined;
  if (typeof remoteIntegrity !== "string" || remoteIntegrity.length === 0) {
    throw new Error("npm release unconfirmed: missing dist.integrity");
  }
  if (remoteIntegrity !== integrity) {
    throw new Error(`npm release mismatch: expected ${integrity}, registry has ${remoteIntegrity}`);
  }
  return { integrity };
}

function checkPackDirectory(pkgDir: string): void {
  const resolvedDir = resolve(pkgDir);
  const tempDir = mkdtempSync(join(tmpdir(), "ovo-check-pack-"));
  try {
    const tarballName = execFileSync("npm", ["pack", "--pack-destination", tempDir, "--silent"], {
      cwd: resolvedDir,
      encoding: "utf8",
    }).trim();
    const tarballPath = join(tempDir, tarballName);
    const entries = inspectTarball(tarballPath);
    verifyTarballContents(entries, readExpectedNotices(REPO_ROOT));
    console.log(`OK: ${tarballName} (${tarballIntegrity(readFileSync(tarballPath))})`);
  } finally {
    rmSync(tempDir, { recursive: true, force: true });
  }
}

async function runCli(args: string[]): Promise<void> {
  const command = args.at(0);
  if (command === "--stage-notices") {
    copyFileSync(join(REPO_ROOT, "THIRD_PARTY.md"), join(REPO_ROOT, "packages/ovo/THIRD_PARTY.md"));
    return;
  }
  if (command === "--check-pack") {
    const targetDir = args.at(1) ?? ".";
    checkPackDirectory(targetDir);
    return;
  }
  if (command === "--verify-published") {
    const tarballPath = args.at(1);
    if (tarballPath === undefined || tarballPath === "") {
      throw new Error("Usage: verify-npm.ts --verify-published <tarball.tgz> [--registry <url>]");
    }
    const resolvedTarball = resolve(tarballPath);
    const entries = inspectTarball(resolvedTarball);
    verifyTarballContents(entries, readExpectedNotices(REPO_ROOT));
    const rawPkg = entries.get("package/package.json");
    if (rawPkg === undefined) {
      throw new Error("Missing package/package.json in tarball");
    }
    const pkg: unknown = JSON.parse(rawPkg.toString("utf8"));
    const packageName = isRecord(pkg) ? pkg["name"] : undefined;
    const version = isRecord(pkg) ? pkg["version"] : undefined;
    if (typeof packageName !== "string" || typeof version !== "string") {
      throw new TypeError("Invalid package/package.json name or version");
    }
    const registryIndex = args.indexOf("--registry");
    const registryUrl = registryIndex === -1 ? undefined : args.at(registryIndex + 1);
    const tarballBytes = readFileSync(resolvedTarball);
    const { integrity } = await verifyPublishedTarball({
      packageName,
      version,
      tarballBytes,
      ...(registryUrl === undefined ? {} : { registryUrl }),
    });
    console.log(`OK: ${packageName}@${version} ${integrity}`);
    return;
  }
  throw new Error(
    "Usage: verify-npm.ts <--stage-notices | --check-pack <dir> | --verify-published <tarball> [--registry <url>]>",
  );
}

if (import.meta.main) {
  await runCli(process.argv.slice(2));
}
