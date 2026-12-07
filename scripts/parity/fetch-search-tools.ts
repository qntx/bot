/// <reference types="node" />
// Pinned ripgrep and fd for the grep/find vectors and their Rust replay: downloads the release
// archive for this platform, checks its SHA-256 and installs the binary as 3rdparty/tools/bin/{rg,fd}
// (gitignored). Upstream's tools manager downloads the latest release at run time; the vectors and
// ovo's replay use these exact versions instead. Run with `node scripts/parity/fetch-search-tools.ts`;
// an installed binary with the pinned version is kept.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  chmodSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

type Asset = { name: string; sha256: string };
type Tool = {
  binary: string;
  version: string;
  url: (asset: string) => string;
  assets: Record<string, Asset>;
};

export const RG_VERSION = "16.0.0";
export const FD_VERSION = "10.5.2";

const TOOLS: Tool[] = [
  {
    binary: "rg",
    version: RG_VERSION,
    url: (asset) =>
      `https://github.com/BurntSushi/ripgrep/releases/download/${RG_VERSION}/${asset}.tar.gz`,
    assets: {
      "darwin-arm64": {
        name: `ripgrep-${RG_VERSION}-aarch64-apple-darwin`,
        sha256: "5a145656d5067144001bfce6648767fd3254599aa736f1ffdb7fb907760b8ca1",
      },
      "darwin-x64": {
        name: `ripgrep-${RG_VERSION}-x86_64-apple-darwin`,
        sha256: "aa9183b0e0bfac03c5818895ad18b75001c402d230063898abfe5a58cd413caa",
      },
      "linux-arm64": {
        name: `ripgrep-${RG_VERSION}-aarch64-unknown-linux-musl`,
        sha256: "374f1886be881e8e8683d7107278f7af1b6017fda75eb97de71f5783f42b0110",
      },
      "linux-x64": {
        name: `ripgrep-${RG_VERSION}-x86_64-unknown-linux-musl`,
        sha256: "54268ab4643c00a290a29b0086066d64b3f56236dd805ec64629a86f9bd29fd0",
      },
    },
  },
  {
    binary: "fd",
    version: FD_VERSION,
    url: (asset) =>
      `https://github.com/sharkdp/fd/releases/download/v${FD_VERSION}/${asset}.tar.gz`,
    assets: {
      "darwin-arm64": {
        name: `fd-v${FD_VERSION}-aarch64-apple-darwin`,
        sha256: "81bf98a16d3d7230e4a9123fcede243d71ea31a577113476ed43f1cdf4773162",
      },
      "darwin-x64": {
        name: `fd-v${FD_VERSION}-x86_64-apple-darwin`,
        sha256: "0f02e6000a8c896cd254cf4dccc7da1e604e77a32c6783609eed5e4cb07785e3",
      },
      "linux-arm64": {
        name: `fd-v${FD_VERSION}-aarch64-unknown-linux-musl`,
        sha256: "63ea52cb31586e6d98efa2f06d73d542f16c7d0c4af0f07b579aaf9714cf907a",
      },
      "linux-x64": {
        name: `fd-v${FD_VERSION}-x86_64-unknown-linux-musl`,
        sha256: "7e2d07fa2b8807642aaec67b7e2972a9fbe4db26fcb340a7372392db42b26694",
      },
    },
  },
];

export const SEARCH_TOOLS_BIN: string = join(import.meta.dirname, "../../3rdparty/tools/bin");

/** `<binary> --version` first line, or undefined when it cannot run. */
export function installedVersion(path: string): string | undefined {
  try {
    return execFileSync(path, ["--version"], { encoding: "utf8" }).split("\n")[0];
  } catch {
    return undefined;
  }
}

async function install(tool: Tool): Promise<void> {
  const target = join(SEARCH_TOOLS_BIN, tool.binary);
  if (installedVersion(target)?.includes(tool.version) === true) {
    return;
  }
  const asset = tool.assets[`${process.platform}-${process.arch}`];
  if (asset === undefined) {
    throw new Error(
      `fetch-search-tools: no pinned ${tool.binary} for ${process.platform}-${process.arch}`,
    );
  }
  const response = await fetch(tool.url(asset.name));
  if (!response.ok) {
    throw new Error(`fetch-search-tools: ${tool.url(asset.name)}: HTTP ${response.status}`);
  }
  const archive = Buffer.from(await response.arrayBuffer());
  const digest = createHash("sha256").update(archive).digest("hex");
  if (digest !== asset.sha256) {
    throw new Error(`fetch-search-tools: ${asset.name} sha256 ${digest}, expected ${asset.sha256}`);
  }
  const work = mkdtempSync(join(tmpdir(), "ovo-search-tools-"));
  try {
    const archivePath = join(work, "archive.tar.gz");
    writeFileSync(archivePath, archive);
    execFileSync("tar", ["xzf", archivePath, "-C", work]);
    mkdirSync(SEARCH_TOOLS_BIN, { recursive: true });
    copyFileSync(join(work, asset.name, tool.binary), target);
    chmodSync(target, 0o755);
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
  if (installedVersion(target)?.includes(tool.version) !== true) {
    throw new Error(`fetch-search-tools: installed ${tool.binary} does not report ${tool.version}`);
  }
  console.log(`${target}: ${installedVersion(target) ?? ""}`);
}

if (import.meta.main) {
  await Promise.all(TOOLS.map(async (tool) => install(tool)));
  if (!existsSync(join(SEARCH_TOOLS_BIN, "rg")) || !existsSync(join(SEARCH_TOOLS_BIN, "fd"))) {
    process.exitCode = 1;
  }
}
