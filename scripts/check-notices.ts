import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync, realpathSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";

import { memberManifestPaths } from "./check-version.ts";

declare const Bun: {
  TOML: { parse: (text: string) => unknown };
  markdown: {
    render: (
      text: string,
      callbacks: {
        link?: (label: string, attributes: { href: string }) => string;
        codespan?: (text: string) => string;
      },
    ) => string;
  };
};

const ports = "scripts/ports.tsv";
const notices = "THIRD_PARTY.md";
const meta = "docs/meta.json";
const index = "docs/index.mdx";
const architecture = "docs/architecture.mdx";
const cargo = "Cargo.toml";
const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

class NoticeError extends Error {
  override name = "NoticeError";
}

function fail(path: string, reason: string): never {
  throw new NoticeError(`check-notices: ${path}: ${reason}`);
}

function command(path: string, program: string, args: string[]): string {
  try {
    return decoder.decode(
      execFileSync(program, args, { stdio: "pipe", maxBuffer: 16 * 1024 * 1024 }),
    );
  } catch {
    return fail(path, `cannot read ${program} metadata`);
  }
}

function trackedReader() {
  const tracked = new Set(command(ports, "git", ["ls-files", "-z"]).split("\0"));
  function read(path: string): string {
    if (!tracked.has(path)) {
      fail(path, "not tracked");
    }
    let text: string;
    try {
      if (realpathSync(path) !== resolve(path)) {
        throw new Error("symlink outside the tracked path");
      }
      text = decoder.decode(readFileSync(path));
    } catch {
      return fail(path, "unreadable or invalid UTF-8");
    }
    if (!text.trim()) {
      fail(path, "empty file");
    }
    return text;
  }
  return { tracked, read };
}

type Checkout = ReturnType<typeof trackedReader>;

function validPath(path: unknown): path is string {
  return (
    typeof path === "string" &&
    path.split("/").every((part) => /^[\w.-]+$/.test(part) && part !== "." && part !== "..")
  );
}

function source(path: string): boolean {
  return /\.(?:rs|[jt]sx?)$/.test(path) && !/^(?:vectors|3rdparty)\/|\.gen\.[^/]+$/.test(path);
}

function checkPorts({ tracked, read }: Checkout): void {
  const expected = new Map<string, string>();
  let previous = "";
  const rows = read(ports).replace(/\n$/, "").split("\n");
  for (const [i, row] of rows.entries()) {
    const [path, upstream, extra] = row.split("\t");
    if (extra !== undefined || !validPath(path) || !validPath(upstream)) {
      fail(ports, `row ${i + 1}: expected two relative paths separated by one tab`);
    }
    if (!tracked.has(path) || !source(path)) {
      fail(ports, `row ${i + 1}: expected a tracked source file`);
    }
    if (row <= previous) {
      fail(ports, `row ${i + 1}: rows must be unique and sorted`);
    }
    previous = row;
    const header = `// Ported from earendil-works/pi ${upstream} (MIT).\n`;
    expected.set(path, (expected.get(path) ?? "") + header);
  }
  for (const path of tracked) {
    if (!source(path)) {
      continue;
    }
    const text = read(path);
    const prefix = expected.get(path) ?? "";
    if (
      !text.startsWith(prefix) ||
      /^[^\S\r\n]*\/\/+!?[ \t]*Ported from earendil-works\/pi\b/im.test(text.slice(prefix.length))
    ) {
      fail(path, "leading notices do not match scripts/ports.tsv");
    }
  }
}

// SHA-256 of the release LICENSE files, LF with exactly one terminal newline.
const licenses = [
  "0567286d50b2c4b4afae9b98caa0824e38e68ea3bb9382782232e0af372cd1ef", // pi
  "dc2dc41c9fea2fd3c41c21c6f484844cab367800b88ff24781f980ad3a9d160a", // models.dev
  "eda81a415869e67809f6a9f3fd6056062cb83a462118e07eec5e92b2e0c40ce9", // jsdiff
  "baaa39822b65a39af558eb67b93f45513263902d7dd8ca1f48742f16ac332c80", // TypeBox
  "6c081431591d9df696c82dc598fe1423765b8a299b200ed00b281afd0f64c490", // highlight.js
  "8e3a3f82f59a60958f56ca08f445647c32a4733dc7ca6c2c46f6eb898471ab9c", // marked
  "e10f2bca78e49ccdad88766032efcb50d16f7ac898a975e20c8cbbe3e81e8599", // marked-cjk-friendly
];

function checkLicenses(text: string): void {
  const blocks = text.match(/(?<=^```text\n)[\s\S]*?(?=^```$)/gm) ?? [];
  if (blocks.length !== licenses.length) {
    fail(notices, "expected seven license blocks");
  }
  for (const [i, block] of blocks.entries()) {
    if (createHash("sha256").update(block).digest("hex") !== licenses[i]) {
      fail(notices, `license ${i + 1} differs from the original`);
    }
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parse(path: string, text: string): Record<string, unknown> {
  let data: unknown;
  try {
    data = path.endsWith(".toml") ? Bun.TOML.parse(text) : JSON.parse(text);
  } catch {
    return fail(path, "invalid metadata");
  }
  if (!isRecord(data)) {
    fail(path, "expected an object");
  }
  return data;
}

function checkLinks({ read }: Checkout): void {
  const { pages } = parse(meta, read(meta));
  if (!Array.isArray(pages) || !pages.every(validPath)) {
    fail(meta, "expected page names");
  }
  const required = ["architecture", "cli", "development"];
  for (const page of ["index", ...required]) {
    if (!pages.includes(page)) {
      fail(meta, `missing ${page} page`);
    }
  }
  for (const page of pages) {
    read(`docs/${page}.mdx`);
  }
  const links = new Set<string>();
  Bun.markdown.render(read(index), {
    link(label, { href }) {
      if (label.trim()) {
        links.add(href);
      }
      return label;
    },
  });
  for (const target of [
    ...required.map((page) => `./${page}.mdx`),
    "https://github.com/qntx/bot/blob/main/packages/ovo/README.md",
    "https://github.com/qntx/bot/blob/main/THIRD_PARTY.md",
  ]) {
    if (!links.has(target)) {
      fail(index, `missing link to ${target}`);
    }
  }
  read("packages/ovo/README.md");
}

function checkWorkspace({ read }: Checkout): void {
  const members = new Map<string, string>();
  for (const manifest of memberManifestPaths(parse(cargo, read(cargo)))) {
    members.set(manifest, read(manifest));
  }
  const raw = command(cargo, "cargo", [
    "metadata",
    "--offline",
    "--no-deps",
    "--format-version",
    "1",
  ]);
  const { packages } = parse("cargo metadata", raw);
  if (!Array.isArray(packages) || packages.length === 0 || !packages.every(isRecord)) {
    fail(cargo, "expected workspace packages");
  }
  const map = new Set<string>();
  Bun.markdown.render(read(architecture), {
    codespan(text) {
      map.add(text);
      return text;
    },
  });
  for (const value of packages) {
    const { name, manifest_path: absolute, readme, publish } = value;
    if (
      typeof name !== "string" ||
      typeof absolute !== "string" ||
      !(publish === null || Array.isArray(publish))
    ) {
      fail(cargo, "invalid package metadata");
    }
    const manifest = relative(process.cwd(), absolute);
    const text = members.get(manifest);
    if (text === undefined) {
      fail(cargo, "unexpected member manifest");
    }
    members.delete(manifest);
    if (!map.has(name) && !map.has(dirname(manifest))) {
      fail(architecture, `missing workspace member ${name}`);
    }
    if (publish?.length === 0) {
      continue;
    }
    const declaration = parse(manifest, text)["package"];
    if (!isRecord(declaration) || !validPath(readme) || declaration["readme"] !== readme) {
      fail(manifest, "declare a package-relative README");
    }
    read(`${dirname(manifest)}/${readme}`);
  }
  if (members.size > 0) {
    fail(cargo, "workspace member missing from metadata");
  }
}

try {
  const checkout = trackedReader();
  checkPorts(checkout);
  checkLicenses(checkout.read(notices));
  checkLinks(checkout);
  checkWorkspace(checkout);
} catch (error) {
  console.error(
    error instanceof NoticeError
      ? error.message
      : "check-notices: Cargo.toml: cannot inspect workspace",
  );
  process.exitCode = 1;
}
