// Ported from earendil-works/pi packages/coding-agent/test/find-abort-before-spawn.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/powershell-tool.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/12066-find-ancestor-glob.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/3302-find-path-glob.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/3303-find-nested-gitignore.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/tool-system-prompt-contributions.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/tools.test.ts (MIT).
/// <reference types="node" />
/* oxlint-disable no-await-in-loop -- scenarios run strictly in order, each in its own directory */
/* oxlint-disable no-restricted-types -- JSON data uses null for JS null */
/* oxlint-disable no-unsafe-type-assertion -- generator-authored specs and upstream tool definitions are narrowed to the shapes this file writes */
import { execFileSync } from "node:child_process";
import {
  chmodSync,
  copyFileSync,
  mkdirSync,
  mkdtempSync,
  realpathSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import {
  createFindToolDefinition,
  createGrepToolDefinition,
  createLsToolDefinition,
  createPowerShellToolDefinition,
} from "@earendil-works/pi-coding-agent";

import {
  FD_VERSION,
  RG_VERSION,
  SEARCH_TOOLS_BIN,
  installedVersion,
} from "./fetch-search-tools.ts";

// TOOLS-GREP, TOOLS-FIND, TOOLS-LS, TOOLS-POWERSHELL vectors: upstream's real `grep`, `find`, `ls`
// and `powershell` tools from `@earendil-works/pi-coding-agent@1.10.0`.
//
// grep and find run ripgrep 16.0.0 and fd 10.5.2, installed by fetch-search-tools.ts (run it first;
// this generator refuses other versions). Upstream's tools manager looks in the agent bin directory
// before PATH, so each case copies both binaries into `$ROOT/agent/bin` (PI_CODING_AGENT_DIR is
// `$ROOT/agent`); PI_OFFLINE=1 keeps it from downloading anything when a case removes them.
//
// Determinism (all listed):
// - Filesystem: one temporary root per case, `$ROOT` in inputs and outputs; HOME is `$ROOT/home`.
// - Order: ripgrep and fd search in parallel, so results from several files come in any order
//   (upstream's own tests sort them). Cases with `order: "sorted"` record the result lines sorted
//   (the notice after the listing stays last); cases with `order: "count"` (a limit cutting an
//   unordered listing) record the number of lines, the notice and `details` without
//   `truncation.content`. The Rust replay applies the same transformation.
// - ls sorts with `localeCompare`, which uses the process's ICU default locale; the generator
//   requires `en-US` (LANG unset, C.UTF-8 or en_US). Names that compare equal after lowercasing keep
//   readdir order upstream, so no case contains them.

process.env["TZ"] = "UTC";
process.env["PI_OFFLINE"] = "1";

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
type JsonObject = Record<string, Json>;
type Case = { name: string; input: JsonObject; expected: JsonObject; classes?: string[] };

const UPSTREAM = "@earendil-works/pi-coding-agent@1.10.0";
const SCRIPT = "scripts/parity/generate-search-tools.ts";
const BASE_TMP = realpathSync(tmpdir());

const RG = join(SEARCH_TOOLS_BIN, "rg");
const FD = join(SEARCH_TOOLS_BIN, "fd");
if (
  installedVersion(RG)?.includes(RG_VERSION) !== true ||
  installedVersion(FD)?.includes(FD_VERSION) !== true
) {
  throw new Error("generator: run `node scripts/parity/fetch-search-tools.ts` first");
}
const LOCALE = new Intl.Collator().resolvedOptions().locale;
if (LOCALE !== "en-US") {
  throw new Error(
    `generator: ICU default locale is ${LOCALE}, expected en-US (unset LANG or use C.UTF-8)`,
  );
}

function toJson(value: unknown): Json {
  // oxlint-disable-next-line unicorn/prefer-structured-clone -- a JSON round trip, not a clone
  return JSON.parse(JSON.stringify(value ?? null)) as Json;
}

function isObject(value: Json | undefined): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function mapStrings(value: Json, fn: (text: string) => string): Json {
  if (typeof value === "string") {
    return fn(value);
  }
  if (Array.isArray(value)) {
    return value.map((item) => mapStrings(item, fn));
  }
  if (isObject(value)) {
    const out: JsonObject = {};
    for (const [key, item] of Object.entries(value)) {
      out[fn(key)] = mapStrings(item, fn);
    }
    return out;
  }
  return value;
}

/**
 * A setup entry: `path` relative to `$ROOT`; `text` (UTF-8), `base64`, `utf16le` (text written as
 * UTF-16LE), `dir`, `symlink` (target as given, `$ROOT` expanded), `mode`.
 */
function setupFiles(root: string, setup: Json[]): void {
  for (const entry of setup) {
    if (!isObject(entry) || typeof entry["path"] !== "string") {
      throw new TypeError("generator: setup entry needs a path");
    }
    const path = join(root, entry["path"]);
    mkdirSync(dirname(path), { recursive: true });
    if (entry["dir"] === true) {
      mkdirSync(path, { recursive: true });
    } else if (typeof entry["symlink"] === "string") {
      symlinkSync(entry["symlink"].replaceAll("$ROOT", root), path);
    } else if (typeof entry["base64"] === "string") {
      writeFileSync(path, Buffer.from(entry["base64"], "base64"));
    } else if (typeof entry["utf16le"] === "string") {
      writeFileSync(path, Buffer.from(entry["utf16le"], "utf16le"));
    } else {
      writeFileSync(path, typeof entry["text"] === "string" ? entry["text"] : "");
    }
    if (typeof entry["mode"] === "number") {
      chmodSync(path, entry["mode"]);
    }
  }
}

/** Restore modes so the root can be removed. */
function unlock(root: string, setup: Json[]): void {
  for (const entry of setup) {
    if (isObject(entry) && typeof entry["path"] === "string" && typeof entry["mode"] === "number") {
      chmodSync(join(root, entry["path"]), 0o755);
    }
  }
}

type Scenario = {
  name: string;
  upstream: string[];
  tool: "grep" | "find" | "ls" | "powershell";
  setup?: Json[];
  cwd?: string;
  params: JsonObject;
  env?: Record<string, string>;
  /** Leave the search binaries out of the agent bin directory and PATH. */
  noBinaries?: boolean;
  abort?: "before";
  order?: "sorted" | "count" | undefined;
};

type DefinitionLike = {
  execute: (
    toolCallId: string,
    params: never,
    signal?: AbortSignal,
    onUpdate?: (update: unknown) => void,
    ctx?: never,
  ) => Promise<unknown>;
};

function definitionFor(tool: Scenario["tool"], cwd: string): DefinitionLike {
  if (tool === "grep") {
    return createGrepToolDefinition(cwd) as unknown as DefinitionLike;
  }
  if (tool === "find") {
    return createFindToolDefinition(cwd) as unknown as DefinitionLike;
  }
  if (tool === "ls") {
    return createLsToolDefinition(cwd) as unknown as DefinitionLike;
  }
  return createPowerShellToolDefinition(cwd) as unknown as DefinitionLike;
}

/** The result text split into the listing and the trailing notice (`\n\n[...]`), if any. */
function splitNotice(text: string): { listing: string; notice: string | null } {
  const index = text.lastIndexOf("\n\n[");
  return index === -1 || !text.endsWith("]")
    ? { listing: text, notice: null }
    : { listing: text.slice(0, index), notice: text.slice(index + 2) };
}

/** Apply the scenario's order mode to a recorded result. */
function ordered(result: Json, order: Scenario["order"]): Json {
  if (order === undefined || !isObject(result) || !Array.isArray(result["content"])) {
    return result;
  }
  const [first] = result["content"];
  if (!isObject(first) || typeof first["text"] !== "string") {
    return result;
  }
  const { listing, notice } = splitNotice(first["text"]);
  const lines = listing.split("\n");
  const details = isObject(result["details"]) ? { ...result["details"] } : result["details"];
  if (order === "count" && isObject(details) && isObject(details["truncation"])) {
    const { content: _content, ...truncation } = details["truncation"];
    details["truncation"] = truncation;
  }
  return {
    ...result,
    content: [
      order === "sorted"
        ? { type: "text", lines: lines.toSorted(), notice }
        : { type: "text", lineCount: lines.length, notice },
    ],
    details: details ?? null,
  };
}

async function runScenario(scenario: Scenario): Promise<Case> {
  const root = realpathSync(mkdtempSync(join(BASE_TMP, "ovo-search-")));
  const saved: Record<string, string | undefined> = {};
  const setEnv = (key: string, value: string): void => {
    if (!(key in saved)) {
      saved[key] = process.env[key];
    }
    process.env[key] = value;
  };
  try {
    for (const dir of ["work", "home", "agent/bin"]) {
      mkdirSync(join(root, dir), { recursive: true });
    }
    setEnv("HOME", join(root, "home"));
    setEnv("PI_CODING_AGENT_DIR", join(root, "agent"));
    if (scenario.noBinaries === true) {
      // PATH without rg and fd: the system directories only.
      setEnv("PATH", "/usr/bin:/bin");
    } else {
      copyFileSync(RG, join(root, "agent/bin/rg"));
      copyFileSync(FD, join(root, "agent/bin/fd"));
      chmodSync(join(root, "agent/bin/rg"), 0o755);
      chmodSync(join(root, "agent/bin/fd"), 0o755);
    }
    for (const [key, value] of Object.entries(scenario.env ?? {})) {
      setEnv(key, value.replaceAll("$ROOT", root));
    }
    setupFiles(root, scenario.setup ?? []);
    const cwd = join(root, scenario.cwd ?? "work");
    const params = mapStrings(scenario.params, (text) => text.replaceAll("$ROOT", root));
    const controller = new AbortController();
    if (scenario.abort === "before") {
      controller.abort();
    }
    const expected: JsonObject = {};
    try {
      const result = await definitionFor(scenario.tool, cwd).execute(
        "call-1",
        params as never,
        controller.signal,
        undefined,
        // The fields upstream's tools read from the extension context (bash/powershell expose
        // session metadata; this session has no file, model or thinking level).
        {
          cwd,
          sessionManager: { getSessionId: () => "session-1", getSessionFile: () => undefined },
        } as never,
      );
      expected["result"] = ordered(toJson(result), scenario.order);
    } catch (error) {
      expected["error"] = error instanceof Error ? error.message : String(error);
    }
    unlock(root, scenario.setup ?? []);
    return {
      name: scenario.name,
      input: {
        upstreamTests: scenario.upstream,
        tool: scenario.tool,
        ...(scenario.setup === undefined ? {} : { setup: scenario.setup }),
        ...(scenario.cwd === undefined ? {} : { cwd: scenario.cwd }),
        params: scenario.params,
        ...(scenario.env === undefined ? {} : { env: scenario.env }),
        ...(scenario.noBinaries === true ? { noBinaries: true } : {}),
        ...(scenario.abort === undefined ? {} : { abort: scenario.abort }),
        ...(scenario.order === undefined ? {} : { order: scenario.order }),
      },
      expected: mapStrings(expected, (text) => text.replaceAll(root, "$ROOT")) as JsonObject,
    };
  } finally {
    for (const [key, value] of Object.entries(saved)) {
      if (value === undefined) {
        Reflect.deleteProperty(process.env, key);
      } else {
        process.env[key] = value;
      }
    }
    rmSync(root, { recursive: true, force: true });
  }
}

const T = "tools.test.ts: ";
const W = "work/";

function file(path: string, text = ""): Json {
  return { path: `${W}${path}`, text };
}

function repeatLines(line: string, count: number): string {
  return Array.from({ length: count }, () => line).join("\n");
}

const GLOB_REPO: Json[] = [
  file("repo/migrations/main/a.js", "hello\n"),
  file("repo/nested/migrations/main/b.js", "hello\n"),
  { path: `${W}repo-link`, symlink: "$ROOT/work/repo" },
];

function grepScenarios(): Scenario[] {
  const grep = (
    name: string,
    upstream: string[],
    setup: Json[],
    params: JsonObject,
    extra: Partial<Scenario> = {},
  ): Scenario => ({
    name,
    upstream,
    tool: "grep",
    setup,
    params,
    ...extra,
  });
  const context = ["before", "match one", "after", "middle", "match two", "after two"].join("\n");
  const cases: Scenario[] = [
    grep(
      "single-file",
      [`${T}should include filename when searching a single file`],
      [file("example.txt", "first line\nmatch line\nlast line")],
      { pattern: "match", path: "example.txt" },
    ),
    grep(
      "limit-and-context",
      [`${T}should respect global limit and include context lines`],
      [file("context.txt", context)],
      { pattern: "match", path: "context.txt", limit: 1, context: 1 },
    ),
    grep(
      "lone-cr-context",
      [`${T}should keep context line numbers aligned with ripgrep when a file contains a lone CR`],
      [file("lone-cr.txt", "before\rprogress\nneedle\nafter")],
      { pattern: "needle", path: "lone-cr.txt", context: 1 },
    ),
    grep(
      "overlapping-context",
      [`${T}should print overlapping context once and keep the last match's trailing context`],
      [
        file(
          "rg-context.txt",
          ["a", "match one", "b", "match two", "match three", "c", "match four"].join("\n"),
        ),
      ],
      { pattern: "match", path: "rg-context.txt", context: 1, limit: 2 },
    ),
    grep(
      "byte-cap-counting",
      [`${T}should keep counting matches past the byte cap`],
      [file("byte-cap.txt", repeatLines(`match ${"x".repeat(400)}`, 200))],
      { pattern: "match", path: "byte-cap.txt", limit: 150 },
    ),
    grep(
      "byte-cap-boundary",
      [`${T}should report truncation when stored output ends exactly at the byte cap`],
      [
        file(
          "x",
          [...Array.from({ length: 103 }, () => "x".repeat(490)), "x".repeat(7), "extra x"].join(
            "\n",
          ),
        ),
      ],
      { pattern: "x", path: "x", limit: 1000 },
    ),
    grep(
      "huge-context",
      [`${T}should accept a huge context value`],
      [file("huge-context.txt", "before\nneedle\nafter")],
      { pattern: "needle", path: "huge-context.txt", context: 1e30 },
    ),
    grep("fractional-context", [], [file("c.txt", "a\nneedle\nb\nc")], {
      pattern: "needle",
      path: "c.txt",
      context: 1.9,
    }),
    grep("negative-context", [], [file("c.txt", "a\nneedle\nb")], {
      pattern: "needle",
      path: "c.txt",
      context: -3,
    }),
    grep(
      "utf16-context",
      [`${T}should decode UTF-16 files with context`],
      [{ path: `${W}utf16.txt`, utf16le: "\uFEFFbefore\nneedle 中文\nafter\n" }],
      { pattern: "needle", path: "utf16.txt", context: 1 },
    ),
    grep(
      "lone-cr-crlf",
      [`${T}should keep a lone CR inside a line and strip CRLF terminators`],
      [file("mixed-cr.txt", "one\rtwo needle\r\nnext\r\n")],
      { pattern: "needle", path: "mixed-cr.txt" },
    ),
    grep(
      "lone-cr-crlf-context",
      [`${T}should keep a lone CR inside a line and strip CRLF terminators`],
      [file("mixed-cr.txt", "one\rtwo needle\r\nnext\r\n")],
      { pattern: "needle", path: "mixed-cr.txt", context: 1 },
    ),
  ];
  for (const ctx of [0, 1]) {
    const exact = ["match one", "x", "match two", "y"].join("\n");
    cases.push(
      grep(
        `exact-limit-context-${ctx}`,
        [`${T}should not report the match limit when exactly limit matches exist`],
        [file("exact-limit.txt", exact)],
        { pattern: "match", path: "exact-limit.txt", limit: 2, context: ctx },
      ),
      grep(
        `over-limit-context-${ctx}`,
        [`${T}should not report the match limit when exactly limit matches exist`],
        [file("exact-limit.txt", exact)],
        { pattern: "match", path: "exact-limit.txt", limit: 1, context: ctx },
      ),
    );
  }
  cases.push(
    grep(
      "fractional-limit",
      [`${T}should not report the match limit when exactly limit matches exist`],
      [file("exact-limit.txt", ["match one", "x", "match two", "y"].join("\n"))],
      { pattern: "match", path: "exact-limit.txt", limit: 1.5 },
    ),
    grep("zero-limit", [], [file("l.txt", "match\nmatch\n")], {
      pattern: "match",
      path: "l.txt",
      limit: 0,
    }),
    grep(
      "ripgrep-config-ignored",
      [`${T}should ignore RIPGREP_CONFIG_PATH`],
      [file("rg-config", "--fixed-strings\n"), file("fixture.txt", "aXb\na.b\n")],
      { pattern: "a.b", path: "fixture.txt", literal: false },
      { env: { RIPGREP_CONFIG_PATH: "$ROOT/work/rg-config" } },
    ),
  );
  for (const base of ["repo", "repo-link"]) {
    cases.push(
      grep(
        `glob-anchored-${base}`,
        [`${T}should resolve folder globs relative to path`],
        GLOB_REPO,
        { pattern: "hello", path: base, glob: "migrations/main/*.js" },
      ),
      grep(
        `glob-any-depth-${base}`,
        [`${T}should resolve folder globs relative to path`],
        GLOB_REPO,
        { pattern: "hello", path: base, glob: "**/migrations/main/*.js" },
        { order: "sorted" },
      ),
      grep(
        `glob-dot-slash-${base}`,
        [`${T}should resolve folder globs relative to path`],
        GLOB_REPO,
        { pattern: "hello", path: base, glob: "./migrations/main/*.js" },
      ),
      grep(
        `glob-negated-dot-slash-${base}`,
        [`${T}should resolve folder globs relative to path`],
        GLOB_REPO,
        { pattern: "hello", path: base, glob: "!./migrations/**" },
      ),
    );
  }
  cases.push(
    grep(
      "flag-like-pattern",
      [`${T}should treat flag-like patterns as search text`],
      [file("payload.sh", "#!/bin/sh\necho executed > marker\n"), file("target.txt", "target\n")],
      { pattern: "--pre=./payload.sh" },
    ),
    grep("ignore-case", [], [file("a.txt", "Hello\nhello\nHELLO\n")], {
      pattern: "hello",
      path: "a.txt",
      ignoreCase: true,
    }),
    grep("case-sensitive", [], [file("a.txt", "Hello\nhello\nHELLO\n")], {
      pattern: "hello",
      path: "a.txt",
    }),
    grep("literal", [], [file("a.txt", "a.b\naxb\n(x)\n")], {
      pattern: "a.b",
      path: "a.txt",
      literal: true,
    }),
    grep("literal-parens", [], [file("a.txt", "a.b\naxb\n(x)\n")], {
      pattern: "(x)",
      path: "a.txt",
      literal: true,
    }),
    grep("regex", [], [file("a.txt", "foo1\nfoo22\nbar\n")], {
      pattern: String.raw`foo\d{2}`,
      path: "a.txt",
    }),
    grep("regex-error", [], [file("a.txt", "x\n")], { pattern: "(unclosed", path: "a.txt" }),
    grep("no-matches", [], [file("a.txt", "nothing here\n")], { pattern: "absent", path: "a.txt" }),
    grep("path-not-found", [], [], { pattern: "x", path: "missing" }),
    grep("directory-default-path", [], [file("one.txt", "needle\n")], { pattern: "needle" }),
    grep(
      "directory-sorted",
      [],
      [
        file("a/one.txt", "needle 1\n"),
        file("b/two.txt", "needle 2\n"),
        file("three.txt", "needle 3\n"),
      ],
      { pattern: "needle", path: "." },
      { order: "sorted" },
    ),
    grep(
      "hidden-files",
      [],
      [file(".hidden/secret.txt", "needle\n"), file(".dotfile", "needle\n")],
      { pattern: "needle" },
      { order: "sorted" },
    ),
    grep(
      "gitignore-outside-repo",
      [],
      [
        file(".gitignore", "ignored.txt\n"),
        file("ignored.txt", "needle\n"),
        file("kept.txt", "needle\n"),
      ],
      { pattern: "needle" },
      { order: "sorted" },
    ),
    grep(
      "gitignore-in-repo",
      [],
      [
        { path: `${W}.git`, dir: true },
        file(".gitignore", "ignored.txt\n"),
        file("ignored.txt", "needle\n"),
        file("kept.txt", "needle\n"),
      ],
      { pattern: "needle" },
      { order: "sorted" },
    ),
    grep(
      "glob-filter",
      [],
      [file("a.ts", "needle\n"), file("b.js", "needle\n"), file("sub/c.ts", "needle\n")],
      { pattern: "needle", glob: "*.ts" },
      { order: "sorted" },
    ),
    grep("long-line", [], [file("long.txt", `needle ${"y".repeat(600)}\nshort needle\n`)], {
      pattern: "needle",
      path: "long.txt",
    }),
    grep("long-line-surrogate", [], [file("long.txt", `${"x".repeat(499)}😀 needle\n`)], {
      pattern: "needle",
      path: "long.txt",
    }),
    grep(
      "invalid-utf8-line",
      [],
      [
        {
          path: `${W}bad.txt`,
          base64: Buffer.from([
            0x6e, 0x65, 0x65, 0x64, 0x6c, 0x65, 0x20, 0xff, 0xfe, 0x0a,
          ]).toString("base64"),
        },
      ],
      { pattern: "needle", path: "bad.txt" },
    ),
    grep("absolute-path", [], [file("a.txt", "needle\n")], {
      pattern: "needle",
      path: "$ROOT/work/a.txt",
    }),
    grep("tilde-path", [], [{ path: "home/notes.txt", text: "needle\n" }], {
      pattern: "needle",
      path: "~/notes.txt",
    }),
    grep(
      "no-binaries",
      [],
      [file("a.txt", "needle\n")],
      { pattern: "needle", path: "a.txt" },
      { noBinaries: true },
    ),
    grep(
      "abort-before",
      [],
      [file("a.txt", "needle\n")],
      { pattern: "needle", path: "a.txt" },
      { abort: "before" },
    ),
  );
  return cases;
}

const SPEC_TREE: Json[] = [
  file("some/parent/child/file.ext"),
  file("some/parent/child/test.spec.ts"),
  file("src/foo/bar/example.spec.ts"),
  file("src/direct.spec.ts"),
];

const PROJECT: Json[] = [
  file("src/app/src/a.ts"),
  file("src/app/lib/b.ts"),
  file("src/app/test/c.ts"),
  file("src/app/pkg/src/d.ts"),
];

function findScenarios(): Scenario[] {
  const find = (
    name: string,
    upstream: string[],
    setup: Json[],
    params: JsonObject,
    extra: Partial<Scenario> = {},
  ): Scenario => ({
    name,
    upstream,
    tool: "find",
    setup,
    params,
    order: "sorted",
    ...extra,
  });
  const P = "suite/regressions/3302-find-path-glob.test.ts: ";
  const A = "suite/regressions/12066-find-ancestor-glob.test.ts: ";
  const G = "suite/regressions/3303-find-nested-gitignore.test.ts: ";
  const abc = [file("a.txt", "a.txt"), file("b.txt", "b.txt"), file("c.txt", "c.txt")];
  const cases: Scenario[] = [
    find(
      "hidden",
      [`${T}should include hidden files that are not gitignored`],
      [file(".secret/hidden.txt", "hidden"), file("visible.txt", "visible")],
      { pattern: "**/*.txt" },
    ),
    find(
      "gitignore",
      [`${T}should respect .gitignore`],
      [
        file(".gitignore", "ignored.txt\n"),
        file("ignored.txt", "ignored"),
        file("kept.txt", "kept"),
      ],
      { pattern: "**/*.txt" },
    ),
    find(
      "gitignore-in-repo",
      [],
      [
        { path: `${W}.git`, dir: true },
        file(".gitignore", "ignored.txt\n"),
        file("ignored.txt", "ignored"),
        file("kept.txt", "kept"),
      ],
      { pattern: "*.txt" },
    ),
    find(
      "glob-parse-error",
      [`${T}should surface fd glob parse errors`],
      [],
      { pattern: "[" },
      { order: undefined },
    ),
    find("flag-like-pattern", [`${T}should treat flag-like patterns as search text`], [], {
      pattern: "--help",
    }),
    find(
      "dot-slash-src",
      [`${T}should ignore a leading ./ in the pattern`],
      [file("src/a.ts", "a"), file("package.json", "{}")],
      { pattern: "./src/*.ts" },
    ),
    find(
      "dot-slash-globstar",
      [`${T}should ignore a leading ./ in the pattern`],
      [file("src/a.ts", "a"), file("package.json", "{}")],
      { pattern: "./src/**/*.ts" },
    ),
    find(
      "dot-dot-slash",
      [`${T}should ignore a leading ./ in the pattern`],
      [file("src/a.ts", "a"), file("package.json", "{}")],
      { pattern: "././src/*.ts" },
    ),
    find(
      "dot-slash-basename",
      [`${T}should ignore a leading ./ in the pattern`],
      [file("src/a.ts", "a"), file("src/b.json", "{}"), file("package.json", "{}")],
      { pattern: "./*.json" },
    ),
    find("exact-limit", [`${T}should report the result limit only when more results exist`], abc, {
      pattern: "*.txt",
      limit: 3,
    }),
    find(
      "over-limit",
      [`${T}should report the result limit only when more results exist`],
      abc,
      { pattern: "*.txt", limit: 2 },
      { order: "count" },
    ),
  ];
  for (const limit of [0, -5, 0.5, 1.9]) {
    cases.push(
      find(
        `small-limit-${limit}`,
        [`${T}should treat limits below 1 as 1 and floor fractional limits`],
        abc,
        { pattern: "*.txt", limit },
        { order: "count" },
      ),
    );
  }
  cases.push(
    find(
      "byte-cap",
      [`${T}should report full output totals past the byte cap`],
      Array.from({ length: 300 }, (_, i) =>
        file(`${String(i).padStart(3, "0")}${"x".repeat(193)}.txt`),
      ),
      { pattern: "*.txt" },
      { order: "count" },
    ),
    find("basename", [`${P}basename pattern still matches (regression-safe)`], SPEC_TREE, {
      pattern: "*.spec.ts",
    }),
    find(
      "subtree-globstar",
      [`${P}directory-prefixed pattern with ** tail matches subtree`],
      SPEC_TREE,
      { pattern: "some/parent/child/**" },
    ),
    find("leading-globstar", [`${P}leading ** wildcard with path segments matches`], SPEC_TREE, {
      pattern: "**/parent/child/*",
    }),
    find("nested-spec", [`${P}src/**/*.spec.ts matches direct and nested spec files`], SPEC_TREE, {
      pattern: "src/**/*.spec.ts",
    }),
    find("no-cross", [`${P}src/*.spec.ts does not cross directories`], SPEC_TREE, {
      pattern: "src/*.spec.ts",
    }),
    find(
      "braces-classes",
      [`${P}path patterns support braces, classes, and literal regex characters`],
      [...SPEC_TREE, file("src/a&b (1).ts")],
      { pattern: "{src,some}/**/[et]*.spec.ts" },
    ),
    find(
      "negated-class",
      [`${P}path patterns support braces, classes, and literal regex characters`],
      [...SPEC_TREE, file("src/a&b (1).ts")],
      { pattern: "src/[!x]&b (1).ts" },
    ),
    find(
      "path-limit",
      [`${P}path patterns stop at the result limit`],
      SPEC_TREE,
      { pattern: "src/**/*.spec.ts", limit: 1 },
      { order: "count" },
    ),
    find(
      "posix-backslash",
      [`${P}POSIX backslash still escapes glob characters`],
      [file("src/*.ts"), file("src/other.ts")],
      { pattern: String.raw`src/\*.ts` },
    ),
    find(
      "ancestor-same-name",
      [`${A}does not match through an ancestor folder with the same name`],
      PROJECT,
      { pattern: "src/**/*.ts", path: "src/app" },
    ),
    find(
      "ancestor-app",
      [`${A}does not match through an ancestor folder with the same name`],
      PROJECT,
      { pattern: "app/**/*.ts", path: "src/app" },
    ),
  );
  for (const [index, pattern] of [
    "src/*.ts",
    "./src/*.ts",
    "pkg/src/*.ts",
    "**/src/*.ts",
    "**/src/**/*.ts",
    "*.ts",
    "$ROOT/work/src/app/lib/*.ts",
  ].entries()) {
    cases.push(
      find(
        `anchored-${index}`,
        [`${A}anchors path patterns at the search path; a leading **/ matches at any depth`],
        PROJECT,
        { pattern, path: "src/app" },
      ),
    );
  }
  cases.push(
    find(
      "glob-chars-in-search-path",
      [`${A}treats glob characters in the search path literally`],
      [file("w*?[1]{x,y}/src/src/a.ts"), file("w*?[1]{x,y}/src/lib/b.ts")],
      { pattern: "src/*.ts", path: "w*?[1]{x,y}/src" },
    ),
    find(
      "smart-case-lower",
      [`${A}keeps smart case when the search path has upper-case letters`],
      [file("Upper/src/A.ts"), file("Upper/src/b.ts")],
      { pattern: "src/a.ts", path: "Upper" },
    ),
    find(
      "smart-case-upper",
      [`${A}keeps smart case when the search path has upper-case letters`],
      [file("Upper/src/A.ts"), file("Upper/src/b.ts")],
      { pattern: "src/B.ts", path: "Upper" },
    ),
    find(
      "symlinked-search-path",
      [`${A}works through a symlinked search path`],
      [...PROJECT, { path: `${W}src/link`, symlink: "$ROOT/work/src/app" }],
      { pattern: "src/**/*.ts", path: "src/link" },
    ),
    find(
      "nested-gitignore-flat",
      [`${G}applies a/.gitignore only inside a/ and leaves b/ untouched`],
      [
        file("a/.gitignore", "ignored.txt\n"),
        file("a/ignored.txt"),
        file("a/kept.txt"),
        file("b/ignored.txt"),
        file("b/kept.txt"),
      ],
      { pattern: "*.txt" },
    ),
    find(
      "nested-gitignore-scoped",
      [`${G}scopes each .gitignore to its own subtree`],
      [
        file(".gitignore", "top.txt\n"),
        file("top.txt"),
        file("x/.gitignore", "inner.txt\n"),
        file("x/inner.txt"),
        file("x/top.txt"),
        file("y/inner.txt"),
      ],
      { pattern: "*.txt" },
    ),
    find("directories-trailing-slash", [], [file("dir/sub/x.txt"), file("dir2/y.txt")], {
      pattern: "dir*",
    }),
    find("no-results", [], [file("a.txt")], { pattern: "*.rs" }, { order: undefined }),
    find("path-not-found", [], [], { pattern: "*", path: "missing" }, { order: undefined }),
    find(
      "path-is-file",
      [],
      [file("a.txt")],
      { pattern: "*", path: "a.txt" },
      { order: undefined },
    ),
    find(
      "no-binaries",
      [],
      [file("a.txt")],
      { pattern: "*.txt" },
      { noBinaries: true, order: undefined },
    ),
    find(
      "abort-before",
      ["find-abort-before-spawn.test.ts: does not start fd after an abort during the .git lookup"],
      [file("a.txt")],
      { pattern: "*.txt" },
      { abort: "before", order: undefined },
    ),
  );
  return cases;
}

/** An ls scenario. */
function ls(name: string, upstream: string[], setup: Json[], params: JsonObject): Scenario {
  return { name, upstream, tool: "ls", setup, params };
}

function lsScenarios(): Scenario[] {
  const abc = [file("a.txt", "a.txt"), file("b.txt", "b.txt"), file("c.txt", "c.txt")];
  const cases: Scenario[] = [
    ls(
      "dotfiles-and-dirs",
      [`${T}should list dotfiles and directories`],
      [file(".hidden-file", "secret"), { path: `${W}.hidden-dir`, dir: true }],
      {},
    ),
    ls("exact-limit", [`${T}should report the entry limit only when more entries exist`], abc, {
      limit: 3,
    }),
  ];
  for (const limit of [0, -5, 0.5, 1.9]) {
    cases.push(
      ls(
        `small-limit-${limit}`,
        [`${T}should treat limits below 1 as 1 and floor fractional limits`],
        abc,
        { limit },
      ),
    );
  }
  const names = [
    "b",
    "_a",
    "Zed",
    "10",
    "9",
    ".x",
    "-y",
    "ä",
    "e",
    "é",
    "a b",
    "a-b",
    "a_b",
    "a.b",
    "Ω",
    "中文",
    "😀",
    "~tilde",
    "#hash",
    "@at",
  ];
  cases.push(
    ls(
      "collation",
      [],
      names.map((name) => file(`list/${name}`)),
      { path: "list" },
    ),
    ls(
      "directory-suffix",
      [],
      [
        file("d/sub/x"),
        file("d/file"),
        { path: `${W}d/link-to-sub`, symlink: "$ROOT/work/d/sub" },
        { path: `${W}d/broken`, symlink: "$ROOT/work/d/nowhere" },
      ],
      { path: "d" },
    ),
    ls("empty", [], [{ path: `${W}empty`, dir: true }], { path: "empty" }),
    ls("not-found", [], [], { path: "missing" }),
    ls("not-a-directory", [], [file("a.txt")], { path: "a.txt" }),
    ls("unreadable", [], [{ path: `${W}locked`, dir: true, mode: 0o000 }], { path: "locked" }),
    ls(
      "default-limit",
      [],
      Array.from({ length: 520 }, (_, i) => file(`many/f${String(i).padStart(4, "0")}`)),
      { path: "many" },
    ),
    ls(
      "byte-cap",
      [],
      Array.from({ length: 300 }, (_, i) =>
        file(`wide/${String(i).padStart(3, "0")}${"x".repeat(193)}`),
      ),
      { path: "wide", limit: 1000 },
    ),
    ls("tilde", [], [{ path: "home/h.txt", text: "" }], { path: "~" }),
  );
  return cases;
}

function powershellScenarios(): Scenario[] {
  return [
    {
      name: "non-windows",
      upstream: ["powershell-tool.test.ts: uses process-local execution policy bypass"],
      tool: "powershell",
      params: { command: "Get-ChildItem" },
    },
  ];
}

function schemaCases(): Case[] {
  return (["grep", "find", "ls", "powershell"] as const).map((tool) => {
    const definition = definitionFor(tool, "/") as unknown as Record<string, unknown>;
    return {
      name: tool,
      input: {
        upstreamTests: [
          "tool-system-prompt-contributions.test.ts: built-in tool system prompt contributions",
        ],
        tool,
      },
      expected: {
        name: toJson(definition["name"]),
        label: toJson(definition["label"]),
        description: toJson(definition["description"]),
        parameters: JSON.stringify(definition["parameters"]),
        promptSnippet: toJson(definition["promptSnippet"]),
        promptGuidelines: toJson(definition["promptGuidelines"]),
        constrainedSampling: toJson(definition["constrainedSampling"]),
        executionMode: toJson(definition["executionMode"]),
        // Codemode's result type; never part of a provider request. Upstream's
        // createShellToolDefinition serves bashOutputSchema for powershell as
        // well; grep, find and ls declare none.
        outputSchema:
          definition["outputSchema"] === undefined
            ? null
            : JSON.stringify(definition["outputSchema"]),
      },
    };
  });
}

const write = (path: string, entries: Case[]): void => {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(
    path,
    `${JSON.stringify(
      {
        generator: {
          script: SCRIPT,
          node: process.version,
          upstream: UPSTREAM,
          ripgrep: execFileSync(RG, ["--version"], { encoding: "utf8" }).split("\n")[0],
          fd: execFileSync(FD, ["--version"], { encoding: "utf8" }).split("\n")[0],
          locale: LOCALE,
        },
        cases: entries,
      },
      null,
      2,
    )}\n`,
  );
  console.log(`${path}: ${entries.length} cases`);
};

const run = async (scenarios: Scenario[]): Promise<Case[]> => {
  const cases: Case[] = [];
  for (const scenario of scenarios) {
    cases.push(await runScenario(scenario));
  }
  return cases;
};

write("vectors/tools/search-schema.json", schemaCases());
write("vectors/tools/grep.json", await run(grepScenarios()));
write("vectors/tools/find.json", await run(findScenarios()));
write("vectors/tools/ls.json", await run(lsScenarios()));
write("vectors/tools/powershell.json", await run(powershellScenarios()));
