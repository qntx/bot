/// <reference types="node" />
/* oxlint-disable no-await-in-loop -- scenarios run strictly in order, each in its own directory */
/* oxlint-disable no-restricted-types -- JSON data uses null for JS null */
/* oxlint-disable no-unsafe-type-assertion -- generator-authored specs and upstream tool definitions are narrowed to the shapes this file writes */
/* oxlint-disable no-template-curly-in-string -- shell commands use ${VAR-default} expansions */
import { createHash } from "node:crypto";
import {
  chmodSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  readlinkSync,
  realpathSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { crc32, deflateSync } from "node:zlib";

import {
  createBashToolDefinition,
  createEditToolDefinition,
  createReadToolDefinition,
  createWriteToolDefinition,
  formatSize,
  generateDiffString,
  generateUnifiedPatch,
  truncateHead,
  truncateLine,
  truncateTail,
} from "pi-coding-agent-1.10.0";
import type { BashOperations } from "pi-coding-agent-1.10.0";

import {
  applyEditsToNormalizedContent,
  applyReplacementsToOriginal,
  detectSupportedImageMimeType,
  generateEditDiff,
  normalizeForFuzzyMatch,
  normalizeToLF,
  sliceHead,
  sliceTail,
} from "./pi-internal-1.10.js";

// TOOLS-* vectors: upstream's real built-in tools (`read`, `write`, `edit`, `bash`) and their pure
// helpers (truncation, edit matching and diffs, image sniffing) from
// `@earendil-works/pi-coding-agent@1.10.0` (installed as alias `pi-coding-agent-1.10.0` during the
// re-pin transition).
//
// Determinism, by the least invasive means (all listed):
// - Filesystem: one temporary root per case, written as `$ROOT` in inputs and outputs. Before every
//   case HOME is `$ROOT/home` (tilde expansion), TMPDIR is `$ROOT/tmp` (bash full-output files) and
//   PI_CODING_AGENT_DIR is `$ROOT/agent` (the bin directory prepended to PATH). Tools run with cwd
//   `$ROOT/work` unless a case says otherwise. After a case every entry under `$ROOT` is recorded:
//   files up to 16 KiB as base64, larger ones as size and SHA-256.
// - Random output file names `pi-bash-<16 hex>.log` become `pi-bash-<random>.log`.
// - `structuredContent.wall_time_seconds` (wall clock) becomes 0 (class `wall-clock`).
// - Shell-specific text: cases with `normalizeShell` replace the `bash: ` / `bash: line N: ` prefix
//   bash puts before its own error messages (it differs between bash 3.2 and 5) with `<bash>: `.
// - Bash cases that run real processes avoid timing races: interleaving stdout and stderr is
//   separated by sleeps of 0.2 s, timeouts are at least 0.2 s against sleeps of 5 s. Cases whose
//   output depends on timing (background writers during a timeout, output between exit and the idle
//   grace) are Rust behaviour tests instead, asserted structurally.
// - Scripted bash cases replace upstream's process backend (`BashOperations`) with a script of output
//   chunks and an end (exit code, null exit code, or the `aborted` / `timeout:<s>` errors); the Rust
//   replay feeds the same script through a scripted `Executor`. Updates of scripted cases are
//   recorded with `Date.now` frozen: the chunks arrive synchronously, so the 100 ms throttle emits
//   the first chunk at once and coalesces the rest into the final update.
// - Images that need decoding or re-encoding (BMP conversion, images over the size limits, corrupt
//   bodies) record upstream's Photon results; ovo does not re-encode images (class `image-processing`).

process.env["TZ"] = "UTC";

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
type JsonObject = Record<string, Json>;
type Case = { name: string; input: JsonObject; expected: JsonObject; classes?: string[] };

const UPSTREAM = "@earendil-works/pi-coding-agent@1.10.0";
const SCRIPT = "scripts/parity/generate-tools.ts";
const BASE_TMP = realpathSync(tmpdir());

function toJson(value: unknown): Json {
  // A JSON round trip drops `undefined` exactly like upstream's JSON.stringify.
  // oxlint-disable-next-line unicorn/prefer-structured-clone -- a JSON round trip, not a clone
  return JSON.parse(JSON.stringify(value ?? null)) as Json;
}

function isObject(value: Json | undefined): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function asObject(value: Json): JsonObject {
  if (!isObject(value)) {
    throw new TypeError("generator: expected an object");
  }
  return value;
}

/** Replace the root and random file names in every string of `value`. */
function normalizeText(value: string, root: string, shell: boolean): string {
  let text = value
    .replaceAll(root, "$ROOT")
    .replaceAll(/pi-bash-[0-9a-f]{16}\.log/g, "pi-bash-<random>.log");
  if (shell) {
    text = text.replaceAll(/(?:^|(?<=\n))(?:\/[\w/]*)?bash: (?:line \d+: )?/g, "<bash>: ");
  }
  return text;
}

/** `normalizeText` applied to every string of `value`. */
function normalize(value: Json, root: string, shell: boolean): Json {
  if (typeof value === "string") {
    return normalizeText(value, root, shell);
  }
  if (Array.isArray(value)) {
    return value.map((item) => normalize(item, root, shell));
  }
  if (isObject(value)) {
    const out: JsonObject = {};
    for (const [key, item] of Object.entries(value)) {
      out[normalizeText(key, root, false)] = normalize(item, root, shell);
    }
    return out;
  }
  return value;
}

/** `$ROOT` in a string or JSON value becomes the case root. */
function expandRoot(value: Json, root: string): Json {
  if (typeof value === "string") {
    return value.replaceAll("$ROOT", root);
  }
  if (Array.isArray(value)) {
    return value.map((item) => expandRoot(item, root));
  }
  if (isObject(value)) {
    const out: JsonObject = {};
    for (const [key, item] of Object.entries(value)) {
      out[key] = expandRoot(item, root);
    }
    return out;
  }
  return value;
}

// ---------------------------------------------------------------------------------------------
// File setup and snapshots
// ---------------------------------------------------------------------------------------------

/**
 * Text generated from a template: `count` lines `template` with `{n}` replaced by the line number
 * (from `from`, zero-padded to `pad`), joined by `sep`, plus `suffix`.
 */
type LinesSpec = {
  template: string;
  count: number;
  from?: number;
  pad?: number;
  sep?: string;
  suffix?: string;
};

function linesText(spec: LinesSpec): string {
  const from = spec.from ?? 1;
  const parts: string[] = [];
  for (let index = 0; index < spec.count; index++) {
    parts.push(spec.template.replaceAll("{n}", String(from + index).padStart(spec.pad ?? 0, "0")));
  }
  return parts.join(spec.sep ?? "\n") + (spec.suffix ?? "");
}

/** Bytes of a setup entry or a scripted chunk: `text`, `base64`, `lines` or `repeat` (text × n). */
function specBytes(spec: JsonObject): Buffer {
  if (typeof spec["text"] === "string") {
    return Buffer.from(spec["text"], "utf8");
  }
  if (typeof spec["base64"] === "string") {
    return Buffer.from(spec["base64"], "base64");
  }
  if (isObject(spec["lines"])) {
    return Buffer.from(linesText(spec["lines"] as unknown as LinesSpec), "utf8");
  }
  if (isObject(spec["repeat"])) {
    const { repeat } = spec;
    const text = typeof repeat["text"] === "string" ? repeat["text"] : "";
    return Buffer.from(text.repeat(Number(repeat["count"])), "utf8");
  }
  throw new Error(`generator: no content in ${JSON.stringify(spec)}`);
}

function setupFiles(root: string, setup: Json[]): void {
  for (const entry of setup) {
    if (!isObject(entry) || typeof entry["path"] !== "string") {
      throw new Error("generator: setup entry needs a path");
    }
    const path = join(root, entry["path"]);
    mkdirSync(dirname(path), { recursive: true });
    if (entry["dir"] === true) {
      mkdirSync(path, { recursive: true });
    } else if (typeof entry["symlink"] === "string") {
      symlinkSync(entry["symlink"], path);
    } else {
      writeFileSync(path, specBytes(entry));
    }
    if (typeof entry["mode"] === "number") {
      chmodSync(path, entry["mode"]);
    }
  }
}

const INLINE_LIMIT = 16 * 1024;

/** Every entry under `root`, sorted by path: directories, symlinks and file contents. */
function snapshot(root: string): Json[] {
  const entries: Json[] = [];
  const walk = (dir: string, prefix: string): void => {
    for (const name of readdirSync(dir).toSorted()) {
      const path = join(dir, name);
      const rel = prefix ? `${prefix}/${name}` : name;
      const stat = lstatSync(path);
      if (stat.isSymbolicLink()) {
        entries.push({ path: rel, symlink: readlinkSync(path) });
      } else if (stat.isDirectory()) {
        entries.push({ path: rel, dir: true });
        // Make unreadable directories readable again so they can be listed and removed.
        chmodSync(path, 0o755);
        walk(path, rel);
      } else {
        chmodSync(path, 0o644);
        const bytes = readFileSync(path);
        entries.push(
          bytes.length <= INLINE_LIMIT
            ? { path: rel, base64: bytes.toString("base64") }
            : {
                path: rel,
                size: bytes.length,
                sha256: createHash("sha256").update(bytes).digest("hex"),
              },
        );
      }
    }
  };
  walk(root, "");
  return entries;
}

/** Large strings in results become `{ length, sha256, head, tail }` (UTF-8 bytes). */
const TEXT_LIMIT = 4096;

function compactLarge(value: Json): Json {
  if (typeof value === "string" && Buffer.byteLength(value, "utf8") > TEXT_LIMIT) {
    return {
      $large: {
        bytes: Buffer.byteLength(value, "utf8"),
        sha256: createHash("sha256").update(value, "utf8").digest("hex"),
        head: value.slice(0, 200),
        tail: value.slice(-200),
      },
    };
  }
  if (Array.isArray(value)) {
    return value.map((item) => compactLarge(item));
  }
  if (isObject(value)) {
    const out: JsonObject = {};
    for (const [key, item] of Object.entries(value)) {
      out[key] = compactLarge(item);
    }
    return out;
  }
  return value;
}

function newRoot(): string {
  const root = realpathSync(mkdtempSync(join(BASE_TMP, "ovo-tools-")));
  for (const dir of ["work", "home", "tmp", "agent"]) {
    mkdirSync(join(root, dir));
  }
  process.env["HOME"] = join(root, "home");
  process.env["TMPDIR"] = join(root, "tmp");
  process.env["PI_CODING_AGENT_DIR"] = join(root, "agent");
  return root;
}

// ---------------------------------------------------------------------------------------------
// Schemas, descriptions and prompt contributions
// ---------------------------------------------------------------------------------------------

function schemaCases(): Case[] {
  const definitions = [
    { name: "read", definition: createReadToolDefinition("/") },
    { name: "write", definition: createWriteToolDefinition("/") },
    { name: "edit", definition: createEditToolDefinition("/") },
    { name: "bash", definition: createBashToolDefinition("/") },
    {
      name: "bash/no-session-environment",
      definition: createBashToolDefinition("/", { exposeSessionEnvironment: false }),
    },
  ];
  return definitions.map(({ name, definition }) => ({
    name,
    input: {
      upstreamTests:
        name === "read" || name === "write" || name === "edit" || name.startsWith("bash")
          ? [
              "builtin-tool-strict-mode.test.ts: prefers strict sampling",
              "tool-system-prompt-contributions.test.ts: built-in tool system prompt contributions",
              "edit-tool-legacy-input.test.ts: keeps legacy fields out of the public schema",
            ]
          : [],
      tool: name.split("/")[0] ?? name,
      exposeSessionEnvironment: name !== "bash/no-session-environment",
    },
    expected: {
      name: definition.name,
      label: definition.label,
      description: definition.description,
      // The exact bytes a provider request carries for the parameter schema.
      parameters: JSON.stringify(definition.parameters),
      promptSnippet: toJson(definition.promptSnippet),
      promptGuidelines: toJson(definition.promptGuidelines),
      constrainedSampling: toJson(definition.constrainedSampling),
      executionMode: toJson(definition.executionMode),
      // Codemode's result type; never part of a provider request.
      outputSchema:
        definition.outputSchema === undefined ? null : JSON.stringify(definition.outputSchema),
    },
  }));
}

// ---------------------------------------------------------------------------------------------
// Truncation
// ---------------------------------------------------------------------------------------------

function truncateCorpus(): Array<{ text: Json; options?: JsonObject }> {
  const corpus: Array<{ text: Json; options?: JsonObject }> = [];
  const small = [
    "",
    "a",
    "a\n",
    "a\nb",
    "a\nb\n",
    "\n",
    "\n\n\n",
    "a\r\nb\r\nc\r\n",
    "line1\nline2\nline3\nline4\nline5",
    "line1\nline2\nline3\nline4\nline5\n",
    "é€😀\nßü\n😀😀😀\n",
    "0123456789abcdef\nshort\n",
    "short\n0123456789abcdefghij\n",
    "short\n0123456789abcdefghij\n\n\n",
    "short\n0123456789abcdefghij\n  \n\t\n",
    "x\n😀😀😀😀😀😀\n",
    "x\n€€€€€€€€\n\n",
    "aaaa\nbbbb\ncccc\ndddd\neeee\n",
    "\u00A0\n\u3000\nfoo",
  ];
  const options: JsonObject[] = [
    { maxLines: 2, maxBytes: 1000 },
    { maxLines: 100, maxBytes: 10 },
    { maxLines: 3, maxBytes: 12 },
    { maxLines: 1, maxBytes: 1 },
    { maxLines: 0, maxBytes: 5 },
    { maxLines: 4, maxBytes: 0 },
    { maxLines: 10, maxBytes: 7 },
  ];
  for (const text of small) {
    corpus.push({ text: { text } });
    for (const option of options) {
      corpus.push({ text: { text }, options: option });
    }
  }
  // Default limits: exact boundaries and both limits.
  corpus.push(
    { text: { lines: { template: "Line {n}", count: 2000 } } },
    { text: { lines: { template: "Line {n}", count: 2001 } } },
    { text: { lines: { template: "Line {n}", count: 2000, suffix: "\n" } } },
    { text: { lines: { template: "Line {n}", count: 2500 } } },
    { text: { lines: { template: "Line {n}: {n}", count: 500, suffix: "\n" } } },
    { text: { lines: { template: `{n}${"x".repeat(200)}`, count: 500 } } },
    { text: { repeat: { text: "y", count: 51_200 } } },
    { text: { repeat: { text: "y", count: 51_201 } } },
    { text: { repeat: { text: "€", count: 20_000 } } },
    { text: { lines: { template: "€€€€€€€€€€€€€€€€€€€€€€€€€€€€€€", count: 600 } } },
    {
      text: {
        lines: { template: "😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀", count: 600 },
      },
    },
  );
  return corpus;
}

function truncateCases(): Case[] {
  const cases: Case[] = [];
  const corpus = truncateCorpus();
  for (const [index, { text, options }] of corpus.entries()) {
    const content = specBytes(text as JsonObject).toString("utf8");
    for (const fn of ["truncateHead", "truncateTail"] as const) {
      const result =
        fn === "truncateHead" ? truncateHead(content, options) : truncateTail(content, options);
      cases.push({
        name: `${fn}/${index}`,
        input: {
          upstreamTests: [],
          fn,
          content: text,
          ...(options ? { options } : {}),
        },
        expected: asObject(compactLarge(toJson(result))),
      });
    }
  }
  const lines: Array<{ line: string; maxChars?: number }> = [
    { line: "" },
    { line: "short" },
    { line: "x".repeat(500) },
    { line: "x".repeat(501) },
    { line: `${"x".repeat(499)}😀tail` },
    { line: `${"x".repeat(498)}😀tail` },
    { line: "😀😀😀", maxChars: 3 },
    { line: "😀😀😀", maxChars: 4 },
    { line: "😀😀😀", maxChars: 0 },
    { line: "abcdef", maxChars: 3 },
    { line: "é".repeat(600) },
  ];
  for (const [index, { line, maxChars }] of lines.entries()) {
    cases.push({
      name: `truncateLine/${index}`,
      input: {
        upstreamTests: [
          "truncate-surrogates.test.ts: truncateLine does not cut an emoji in half at the limit",
          "truncate-surrogates.test.ts: truncateLine keeps an emoji that ends exactly at the limit",
        ],
        fn: "truncateLine",
        line,
        ...(maxChars === undefined ? {} : { maxChars }),
      },
      expected: toJson(
        maxChars === undefined ? truncateLine(line) : truncateLine(line, maxChars),
      ) as JsonObject,
    });
  }
  const slices = ["", "abc", "a😀b", "😀😀", "x😀", "😀x😀"];
  for (const [index, text] of slices.entries()) {
    const head: Json[] = [];
    const tail: Json[] = [];
    for (let units = -1; units <= text.length + 1; units++) {
      head.push(sliceHead(text, units));
      tail.push(sliceTail(text, units));
    }
    cases.push({
      name: `slice/${index}`,
      input: {
        upstreamTests: [
          "truncate-surrogates.test.ts: sliceHead and sliceTail never split a pair",
          "truncate-surrogates.test.ts: sliceHead and sliceTail match slice on text without surrogates",
        ],
        fn: "slice",
        text,
        from: -1,
        to: text.length + 1,
      },
      expected: { head, tail },
    });
  }
  const sizes = [
    0, 1, 1023, 1024, 1075, 1280, 1331, 1536, 10_240, 51_200, 51_250, 1_048_575, 1_048_576,
    1_310_720, 5_767_168, 1_073_741_824,
  ];
  cases.push({
    name: "formatSize",
    input: { upstreamTests: [], fn: "formatSize", sizes },
    expected: { sizes: sizes.map((size) => formatSize(size)) },
  });
  return cases;
}

// ---------------------------------------------------------------------------------------------
// Tool scenarios
// ---------------------------------------------------------------------------------------------

/**
 * One tool call in a fresh root. `setup` creates files (`path` relative to `$ROOT`, content as in
 * `specBytes`, optional `mode`, `dir`, `symlink`); `cwd` is relative to `$ROOT` (default `work`);
 * `params` may contain `$ROOT`; `ctx` is the per-call context (`model`, `session`,
 * `thinkingLevel`); `options` are the tool factory options; `script` replaces bash's process
 * backend; `abort` aborts `before` the call or on the first update with text (`firstOutput`); `env`
 * sets process environment variables for the call; `tmpMode` changes the mode of `$ROOT/tmp`;
 * `prepare` runs the tool's `prepareArguments` on `params` first.
 */
type Scenario = {
  name: string;
  upstream: string[];
  tool: "read" | "write" | "edit" | "bash";
  setup?: Json[];
  cwd?: string;
  params: JsonObject;
  ctx?: JsonObject;
  options?: JsonObject;
  script?: JsonObject;
  abort?: "before" | "firstOutput";
  env?: Record<string, string>;
  tmpMode?: number;
  prepare?: boolean;
  normalizeShell?: boolean;
  classes?: string[];
};

type ToolDefinitionLike = {
  execute: (
    toolCallId: string,
    params: never,
    signal?: AbortSignal,
    onUpdate?: (update: unknown) => void,
    ctx?: never,
  ) => Promise<unknown>;
  prepareArguments?: (args: unknown) => unknown;
};

function forEachScriptedWrite(script: JsonObject, write: (bytes: Buffer) => void): void {
  const chunks = Array.isArray(script["chunks"]) ? script["chunks"] : [];
  for (const chunk of chunks) {
    if (isObject(chunk) && isObject(chunk["split"])) {
      // `split`: the bytes of `split` cut into pieces of `size` bytes.
      const bytes = specBytes(chunk["split"]);
      const size = Number(chunk["size"]);
      for (let offset = 0; offset < bytes.length; offset += size) {
        write(bytes.subarray(offset, offset + size));
      }
    } else if (isObject(chunk) && isObject(chunk["each"])) {
      // `each`: one chunk per generated line, each with its separator.
      const spec = chunk["each"] as unknown as LinesSpec;
      for (let index = 0; index < spec.count; index++) {
        const n = String((spec.from ?? 1) + index).padStart(spec.pad ?? 0, "0");
        write(Buffer.from(spec.template.replaceAll("{n}", n), "utf8"));
      }
    } else if (isObject(chunk)) {
      write(specBytes(chunk));
    }
  }
}

function scriptedWriteCount(script: JsonObject): number {
  let count = 0;
  forEachScriptedWrite(script, () => {
    count += 1;
  });
  return count;
}

/** Run `fn` with the wall clock frozen, restoring `Date.now` even when it fails. */
async function withFrozenDateNow<T>(fn: () => Promise<T>): Promise<T> {
  const realDateNow = Date.now;
  const frozenNow = realDateNow();
  Date.now = () => frozenNow;
  try {
    return await fn();
  } finally {
    Date.now = realDateNow;
  }
}

function scriptedOperations(script: JsonObject): BashOperations {
  const end = isObject(script["end"]) ? script["end"] : { exitCode: 0 };
  const late = Array.isArray(script["late"]) ? script["late"] : [];
  return {
    // oxlint-disable-next-line require-await -- the scripted backend answers at once
    exec: async (_command, _cwd, { onData }) => {
      forEachScriptedWrite(script, onData);
      if (late.length > 0) {
        setImmediate(() => {
          for (const chunk of late) {
            if (isObject(chunk)) {
              onData(specBytes(chunk));
            }
          }
        });
      }
      if (typeof end["throw"] === "string") {
        throw new TypeError(end["throw"]);
      }
      return { exitCode: typeof end["exitCode"] === "number" ? end["exitCode"] : null };
    },
  };
}

function definitionFor(scenario: Scenario, cwd: string, root: string): ToolDefinitionLike {
  const options = (expandRoot(scenario.options ?? {}, root) ?? {}) as Record<string, unknown>;
  if (scenario.tool === "read") {
    return createReadToolDefinition(cwd, options) as unknown as ToolDefinitionLike;
  }
  if (scenario.tool === "write") {
    return createWriteToolDefinition(cwd) as unknown as ToolDefinitionLike;
  }
  if (scenario.tool === "edit") {
    return createEditToolDefinition(cwd) as unknown as ToolDefinitionLike;
  }
  return createBashToolDefinition(cwd, {
    ...options,
    ...(scenario.script === undefined ? {} : { operations: scriptedOperations(scenario.script) }),
  }) as unknown as ToolDefinitionLike;
}

function contextFor(scenario: Scenario, cwd: string, root: string): unknown {
  if (!scenario.ctx) {
    return undefined;
  }
  const ctx = expandRoot(scenario.ctx, root);
  if (!isObject(ctx)) {
    return undefined;
  }
  const session = isObject(ctx["session"]) ? ctx["session"] : undefined;
  return {
    cwd,
    model: ctx["model"] ?? undefined,
    thinkingLevel: ctx["thinkingLevel"] ?? undefined,
    sessionManager: {
      getSessionId: () => session?.["id"] ?? "",
      getSessionFile: () => session?.["file"] ?? undefined,
    },
  };
}

function maskResult(result: Json): Json {
  if (isObject(result) && isObject(result["structuredContent"])) {
    const structured = result["structuredContent"];
    if (typeof structured["wall_time_seconds"] === "number") {
      structured["wall_time_seconds"] = 0;
    }
  }
  return result;
}

async function runScenario(scenario: Scenario): Promise<Case> {
  const root = newRoot();
  const saved: Record<string, string | undefined> = {};
  try {
    setupFiles(root, scenario.setup ?? []);
    if (scenario.tmpMode !== undefined) {
      chmodSync(join(root, "tmp"), scenario.tmpMode);
    }
    for (const [key, value] of Object.entries(scenario.env ?? {})) {
      saved[key] = process.env[key];
      process.env[key] = value;
    }
    const cwd = join(root, scenario.cwd ?? "work");
    const definition = definitionFor(scenario, cwd, root);
    let params = expandRoot(scenario.params, root);
    const expected: JsonObject = {};
    if (scenario.prepare === true && definition.prepareArguments !== undefined) {
      params = toJson(definition.prepareArguments(params));
      expected["prepared"] = normalize(params, root, false);
    }
    const controller = new AbortController();
    if (scenario.abort === "before") {
      controller.abort();
    }
    const updates: Json[] = [];
    const onUpdate = (update: unknown): void => {
      if (scenario.script) {
        updates.push(toJson(update));
      }
      const text = JSON.stringify(update);
      if (
        scenario.abort === "firstOutput" &&
        !controller.signal.aborted &&
        /"text":"[^"]/.test(text)
      ) {
        controller.abort();
      }
    };
    try {
      const execute = async () =>
        definition.execute(
          "call-1",
          params as never,
          controller.signal,
          onUpdate,
          contextFor(scenario, cwd, root) as never,
        );
      const result = await (scenario.script === undefined ? execute() : withFrozenDateNow(execute));
      expected["result"] = maskResult(toJson(result));
    } catch (error) {
      expected["error"] = error instanceof Error ? error.message : String(error);
    }
    if (scenario.script) {
      // `lastUpdateAt` starts at zero while the frozen clock stays at the current positive epoch
      // time, so the first scripted write emits at once. Every later write only marks the dirty
      // flag, and `finishOutput` flushes it once; late writes are rejected before they can update.
      // Assert that exact upstream sequence instead of deleting timing-dependent snapshots.
      const writeCount = scriptedWriteCount(scenario.script);
      const expectedUpdateCount = writeCount === 0 ? 1 : writeCount === 1 ? 2 : 3;
      if (updates.length !== expectedUpdateCount) {
        throw new Error(
          `${scenario.name}: scripted bash emitted ${updates.length} updates; expected ${expectedUpdateCount} for ${writeCount} writes under the frozen clock`,
        );
      }
      const [initial] = updates;
      if (
        !isObject(initial) ||
        !Array.isArray(initial["content"]) ||
        initial["content"].length > 0
      ) {
        throw new Error(`${scenario.name}: scripted bash initial update is not the empty update`);
      }
      expected["updates"] = updates;
    }
    // Let late scripted output (and its rejection by the tool) happen before the snapshot.
    await new Promise((resolve) => {
      setImmediate(resolve);
    });
    expected["files"] = snapshot(root);
    const shell = scenario.normalizeShell === true;
    return {
      name: scenario.name,
      input: {
        upstreamTests: scenario.upstream,
        tool: scenario.tool,
        ...(scenario.setup ? { setup: scenario.setup } : {}),
        ...(scenario.cwd === undefined ? {} : { cwd: scenario.cwd }),
        params: scenario.params,
        ...(scenario.ctx ? { ctx: scenario.ctx } : {}),
        ...(scenario.options ? { options: scenario.options } : {}),
        ...(scenario.script ? { script: scenario.script } : {}),
        ...(scenario.abort ? { abort: scenario.abort } : {}),
        ...(scenario.env ? { env: scenario.env } : {}),
        ...(scenario.tmpMode === undefined ? {} : { tmpMode: scenario.tmpMode }),
        ...(scenario.prepare === true ? { prepare: true } : {}),
        ...(shell ? { normalizeShell: true } : {}),
      },
      expected: asObject(compactLarge(normalize(expected, root, shell))),
      ...(scenario.classes ? { classes: scenario.classes } : {}),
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

// ---------------------------------------------------------------------------------------------
// Image fixtures
// ---------------------------------------------------------------------------------------------

function pngChunk(type: string, data: Buffer): Buffer {
  const length = Buffer.alloc(4);
  length.writeUInt32BE(data.length);
  const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body));
  return Buffer.concat([length, body, crc]);
}

/**
 * An RGB PNG of `width` × `height` grey pixels; `animated` adds an `acTL` chunk, `corrupt` breaks
 * IDAT.
 */
function png(
  width: number,
  height: number,
  flags: { animated?: boolean; corrupt?: boolean } = {},
): string {
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header[8] = 8;
  header[9] = 2;
  const raw = Buffer.alloc((width * 3 + 1) * height, 0x80);
  for (let row = 0; row < height; row++) {
    raw[row * (width * 3 + 1)] = 0;
  }
  const data =
    flags.corrupt === true ? Buffer.from("not a zlib stream at all", "ascii") : deflateSync(raw);
  const chunks = [pngChunk("IHDR", header)];
  if (flags.animated === true) {
    const actl = Buffer.alloc(8);
    actl.writeUInt32BE(1, 0);
    chunks.push(pngChunk("acTL", actl));
  }
  chunks.push(pngChunk("IDAT", data), pngChunk("IEND", Buffer.alloc(0)));
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    ...chunks,
  ]).toString("base64");
}

/** The 1×1 PNG of upstream's tools.test.ts. */
const PNG_1X1 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAX+XDSwAAAABJRU5ErkJggg==";
/** A 3×2 baseline JPEG (macOS `sips` output, with an EXIF block without orientation). */
const JPEG_3X2 =
  "/9j/4AAQSkZJRgABAQAASABIAAD/4QBMRXhpZgAATU0AKgAAAAgAAYdpAAQAAAABAAAAGgAAAAAAA6ABAAMAAAABAAEAAKACAAQAAAABAAAAA6ADAAQAAAABAAAAAgAAAAD/7QA4UGhvdG9zaG9wIDMuMAA4QklNBAQAAAAAAAA4QklNBCUAAAAAABDUHYzZjwCyBOmACZjs+EJ+/8AAEQgAAgADAwEiAAIRAQMRAf/EAB8AAAEFAQEBAQEBAAAAAAAAAAABAgMEBQYHCAkKC//EALUQAAIBAwMCBAMFBQQEAAABfQECAwAEEQUSITFBBhNRYQcicRQygZGhCCNCscEVUtHwJDNicoIJChYXGBkaJSYnKCkqNDU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6g4SFhoeIiYqSk5SVlpeYmZqio6Slpqeoqaqys7S1tre4ubrCw8TFxsfIycrS09TV1tfY2drh4uPk5ebn6Onq8fLz9PX29/j5+v/EAB8BAAMBAQEBAQEBAQEAAAAAAAABAgMEBQYHCAkKC//EALURAAIBAgQEAwQHBQQEAAECdwABAgMRBAUhMQYSQVEHYXETIjKBCBRCkaGxwQkjM1LwFWJy0QoWJDThJfEXGBkaJicoKSo1Njc4OTpDREVGR0hJSlNUVVZXWFlaY2RlZmdoaWpzdHV2d3h5eoKDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uLj5OXm5+jp6vLz9PX29/j5+v/bAEMAAgICAgICAwICAwUDAwMFBgUFBQUGCAYGBgYGCAoICAgICAgKCgoKCgoKCgwMDAwMDA4ODg4ODw8PDw8PDw8PD//bAEMBAgICBAQEBwQEBxALCQsQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEP/dAAQAAf/aAAwDAQACEQMRAD8A/n/ooooA/9k=";
const GIF_1X1 = "R0lGODlhAQABAIAAAP///wAAACH5BAEAAAAALAAAAAABAAEAAAICRAEAOw==";
const WEBP_1X1 = "UklGRiQAAABXRUJQVlA4IBgAAAAwAQCdASoBAAEAAwA0JaQAA3AA/vuUAAA=";

/** The 1×1 24-bit BMP of upstream's tools.test.ts (`createTinyBmp1x1Red24bpp`). */
function bmp1x1(): string {
  const buffer = Buffer.alloc(58);
  buffer.write("BM", 0, "ascii");
  buffer.writeUInt32LE(buffer.length, 2);
  buffer.writeUInt32LE(54, 10);
  buffer.writeUInt32LE(40, 14);
  buffer.writeInt32LE(1, 18);
  buffer.writeInt32LE(1, 22);
  buffer.writeUInt16LE(1, 26);
  buffer.writeUInt16LE(24, 28);
  buffer.writeUInt32LE(0, 30);
  buffer.writeUInt32LE(4, 34);
  buffer[56] = 0xff;
  return buffer.toString("base64");
}

function mimeCases(): Case[] {
  const samples: Array<{ name: string; base64: string }> = [
    { name: "png", base64: PNG_1X1 },
    { name: "png-animated", base64: png(2, 2, { animated: true }) },
    {
      name: "png-truncated-header",
      base64: Buffer.from(PNG_1X1, "base64").subarray(0, 15).toString("base64"),
    },
    { name: "jpeg", base64: JPEG_3X2 },
    { name: "jpeg-f7", base64: Buffer.from([0xff, 0xd8, 0xff, 0xf7, 0, 0]).toString("base64") },
    { name: "jpeg-3-bytes", base64: Buffer.from([0xff, 0xd8, 0xff]).toString("base64") },
    {
      name: "gif87a",
      base64: Buffer.from("GIF87a\u0001\u0000\u0001\u0000", "latin1").toString("base64"),
    },
    { name: "gif89a", base64: GIF_1X1 },
    { name: "gif-short", base64: Buffer.from("GIF8", "ascii").toString("base64") },
    { name: "webp", base64: WEBP_1X1 },
    {
      name: "riff-not-webp",
      base64: Buffer.from("RIFF\u0000\u0000\u0000\u0000WAVE", "latin1").toString("base64"),
    },
    { name: "bmp", base64: bmp1x1() },
    {
      name: "bmp-short",
      base64: Buffer.from(bmp1x1(), "base64").subarray(0, 25).toString("base64"),
    },
    { name: "bmp-core-header", base64: bmpVariant({ dib: 12, planesAt: 22, bppAt: 24 }) },
    { name: "bmp-bad-bpp", base64: bmpVariant({ dib: 40, planesAt: 26, bppAt: 28, bpp: 7 }) },
    {
      name: "bmp-bad-offset",
      base64: bmpVariant({ dib: 40, planesAt: 26, bppAt: 28, offset: 20 }),
    },
    { name: "bmp-zero-size", base64: bmpVariant({ dib: 40, planesAt: 26, bppAt: 28, size: 0 }) },
    { name: "bmp-dib-200", base64: bmpVariant({ dib: 200, planesAt: 26, bppAt: 28 }) },
    { name: "text", base64: Buffer.from("definitely not a png", "ascii").toString("base64") },
    { name: "empty", base64: "" },
  ];
  return samples.map(({ name, base64 }) => ({
    name: `mime/${name}`,
    input: {
      upstreamTests: name.startsWith("gif8")
        ? ["image-process.test.ts: detects the complete %s signature"]
        : name === "bmp"
          ? ["image-process.test.ts: detects BMP files from magic bytes"]
          : [],
      fn: "detectSupportedImageMimeType",
      base64,
    },
    expected: { mimeType: toJson(detectSupportedImageMimeType(Buffer.from(base64, "base64"))) },
  }));
}

function bmpVariant(spec: {
  dib: number;
  planesAt: number;
  bppAt: number;
  bpp?: number;
  offset?: number;
  size?: number;
}): string {
  const buffer = Buffer.alloc(60);
  buffer.write("BM", 0, "ascii");
  buffer.writeUInt32LE(spec.size ?? buffer.length, 2);
  buffer.writeUInt32LE(spec.offset ?? 14 + spec.dib, 10);
  buffer.writeUInt32LE(spec.dib, 14);
  buffer.writeUInt16LE(1, spec.planesAt);
  buffer.writeUInt16LE(spec.bpp ?? 24, spec.bppAt);
  return buffer.toString("base64");
}

// ---------------------------------------------------------------------------------------------
// read
// ---------------------------------------------------------------------------------------------

const T = "tools.test.ts: ";
const W = "work/";

/** A setup entry under `$ROOT/work`. */
function file(path: string, spec: JsonObject): Json {
  return { path: `${W}${path}`, ...spec };
}

function readScenarios(): Scenario[] {
  const lines100 = { lines: { template: "Line {n}", count: 100 } };
  const read = (
    name: string,
    upstream: string[],
    setup: Json[],
    params: JsonObject,
    extra: Partial<Scenario> = {},
  ): Scenario => ({ name, upstream, tool: "read", setup, params, ...extra });
  return [
    read(
      "fits",
      [`${T}should read file contents that fit within limits`],
      [file("test.txt", { text: "Hello, world!\nLine 2\nLine 3" })],
      { path: "$ROOT/work/test.txt" },
    ),
    read("missing", [`${T}should handle non-existent files`], [], {
      path: "$ROOT/work/nonexistent.txt",
    }),
    read("missing-relative", [], [], { path: "nope/missing.txt" }),
    read(
      "line-limit",
      [
        `${T}should truncate files exceeding line limit`,
        `${T}should include truncation details when truncated`,
      ],
      [file("large.txt", { lines: { template: "Line {n}", count: 2500 } })],
      { path: "large.txt" },
    ),
    read(
      "byte-limit",
      [`${T}should truncate when byte limit exceeded`],
      [
        file("large-bytes.txt", {
          lines: { template: `Line {n}: ${"x".repeat(200)}`, count: 500 },
        }),
      ],
      { path: "large-bytes.txt" },
    ),
    read("offset", [`${T}should handle offset parameter`], [file("o.txt", lines100)], {
      path: "o.txt",
      offset: 51,
    }),
    read("limit", [`${T}should handle limit parameter`], [file("o.txt", lines100)], {
      path: "o.txt",
      limit: 10,
    }),
    read(
      "offset-limit",
      [
        `${T}should handle offset + limit together`,
        "read-line-range-display.test.ts: formats raw read arguments",
      ],
      [file("o.txt", lines100)],
      { path: "o.txt", offset: 41, limit: 20 },
    ),
    read(
      "offset-beyond",
      [`${T}should show error when offset is beyond file length`],
      [file("short.txt", { text: "Line 1\nLine 2\nLine 3" })],
      { path: "short.txt", offset: 100 },
    ),
    read("offset-last-empty-line", [], [file("t.txt", { text: "a\nb\n" })], {
      path: "t.txt",
      offset: 3,
    }),
    read("offset-one-past", [], [file("t.txt", { text: "a\nb\n" })], { path: "t.txt", offset: 4 }),
    read("offset-zero", [], [file("t.txt", { text: "a\nb" })], { path: "t.txt", offset: 0 }),
    read("offset-negative", [], [file("t.txt", { text: "a\nb" })], { path: "t.txt", offset: -5 }),
    read("offset-huge", [], [file("t.txt", { text: "a\nb\nc" })], { path: "t.txt", offset: 1e21 }),
    read(
      "offset-fractional",
      [
        "read-streaming.test.ts: uses readFile for operations without createReadStream and for fractional or negative ranges",
      ],
      [file("o.txt", { lines: { template: "Line {n}", count: 10 } })],
      { path: "o.txt", offset: 2.5, limit: 2 },
    ),
    read("limit-fractional", [], [file("o.txt", { lines: { template: "Line {n}", count: 10 } })], {
      path: "o.txt",
      limit: 2.5,
    }),
    read("limit-negative", [], [file("o.txt", { lines: { template: "Line {n}", count: 10 } })], {
      path: "o.txt",
      limit: -1,
    }),
    read("limit-zero", [], [file("o.txt", { lines: { template: "Line {n}", count: 10 } })], {
      path: "o.txt",
      limit: 0,
    }),
    read("limit-exact", [], [file("o.txt", { lines: { template: "Line {n}", count: 10 } })], {
      path: "o.txt",
      limit: 10,
    }),
    read(
      "limit-past-end",
      [],
      [file("o.txt", { lines: { template: "Line {n}", count: 10, suffix: "\n" } })],
      { path: "o.txt", offset: 8, limit: 50 },
    ),
    read(
      "limit-before-truncation",
      [],
      [file("big.txt", { lines: { template: "Line {n}", count: 5000 } })],
      { path: "big.txt", offset: 10, limit: 3000 },
    ),
    read("trailing-newline", [], [file("t.txt", { text: "a\nb\n" })], { path: "t.txt" }),
    read("trailing-newline-limit", [], [file("t.txt", { text: "a\nb\n" })], {
      path: "t.txt",
      limit: 1,
    }),
    read(
      "line-limit-trailing-newline",
      [],
      [file("l.txt", { lines: { template: "Line {n}", count: 2000, suffix: "\n" } })],
      { path: "l.txt" },
    ),
    read(
      "line-limit-plus-one",
      [],
      [file("l.txt", { lines: { template: "Line {n}", count: 2001 } })],
      { path: "l.txt" },
    ),
    read("empty-file", [], [file("empty.txt", { text: "" })], { path: "empty.txt" }),
    read("empty-file-offset", [], [file("empty.txt", { text: "" })], {
      path: "empty.txt",
      offset: 2,
    }),
    read("first-line-too-long", [], [file("big.txt", { repeat: { text: "x", count: 60_000 } })], {
      path: "big.txt",
    }),
    read(
      "offset-line-too-long",
      [],
      [file("big.txt", { text: `short\n${"€".repeat(20_000)}\nafter` })],
      { path: "big.txt", offset: 2 },
    ),
    read("long-line-after-short", [], [file("big.txt", { text: `a\n${"x".repeat(60_000)}\nc` })], {
      path: "big.txt",
    }),
    read("crlf", [], [file("crlf.txt", { text: "one\r\ntwo\r\nthree\r\n" })], { path: "crlf.txt" }),
    read("bom", [], [file("bom.txt", { text: "\uFEFFhello\nworld" })], { path: "bom.txt" }),
    read(
      "invalid-utf8",
      [
        "read-streaming.test.ts: decodes multi-byte characters split across chunks and invalid UTF-8 like Buffer.toString",
      ],
      [
        file("bad.txt", {
          base64: Buffer.from([
            0x61, 0xff, 0xfe, 0x62, 0x0a, 0xe2, 0x82, 0x0a, 0xf0, 0x9f, 0x98, 0x0a, 0xc3,
          ]).toString("base64"),
        }),
      ],
      { path: "bad.txt" },
    ),
    read(
      "multibyte-across-chunks",
      [
        "read-streaming.test.ts: gives the same output as the whole-file algorithm",
        "read-streaming.test.ts: keeps details key order, which session files serialize",
      ],
      [file("euro.txt", { lines: { template: "€€€€€€€€€€€€€€€€€€€€€€€€€€€€€€{n}", count: 1000 } })],
      { path: "euro.txt" },
    ),
    read(
      "multibyte-across-chunks-offset",
      [],
      [file("euro.txt", { lines: { template: "€€€€€€€€€€€€€€€€€€€€€€€€€€€€€€{n}", count: 1000 } })],
      { path: "euro.txt", offset: 700, limit: 100 },
    ),
    read("directory", [], [file("dir", { dir: true })], { path: "dir" }),
    read("unreadable", [], [file("secret.txt", { text: "secret", mode: 0o000 })], {
      path: "secret.txt",
    }),
    read(
      "symlink",
      [],
      [file("target.txt", { text: "via link" }), file("link.txt", { symlink: "target.txt" })],
      { path: "link.txt" },
    ),
    read("dangling-symlink", [], [file("link.txt", { symlink: "missing.txt" })], {
      path: "link.txt",
    }),
    read(
      "tilde",
      ["path-utils.test.ts: should expand ~/path to home directory"],
      [{ path: "home/notes.txt", text: "home notes" }],
      { path: "~/notes.txt" },
    ),
    read("tilde-alone", ["path-utils.test.ts: should expand ~ to home directory"], [], {
      path: "~",
    }),
    read(
      "tilde-literal",
      [
        "path-utils.test.ts: should keep tilde-prefixed filenames literal",
        "path-utils.test.ts: should resolve tilde-prefixed filenames against cwd",
      ],
      [file("~notes.txt", { text: "literal tilde" })],
      { path: "~notes.txt" },
    ),
    read("at-prefix", [], [file("a.txt", { text: "at prefix" })], { path: "@a.txt" }),
    read("at-prefix-absolute", [], [file("a.txt", { text: "at prefix" })], {
      path: "@$ROOT/work/a.txt",
    }),
    read(
      "relative-dotdot",
      ["path-utils.test.ts: should resolve relative paths against cwd"],
      [{ path: "other/b.txt", text: "sibling" }],
      { path: "../other/./b.txt" },
    ),
    read(
      "absolute-unnormalized",
      ["path-utils.test.ts: should resolve absolute paths as-is"],
      [file("a.txt", { text: "normalized" })],
      { path: "$ROOT//work/../work/./a.txt" },
    ),
    read(
      "unicode-space",
      ["path-utils.test.ts: should normalize Unicode spaces"],
      [file("my file.txt", { text: "spaces" })],
      { path: "my\u00A0file.txt" },
    ),
    read("unicode-spaces-all", [], [file("a b c d e.txt", { text: "spaces" })], {
      path: "a\u2000b\u200Ac\u205Fd\u3000e.txt",
    }),
    read(
      "ampm-variant",
      [
        "path-utils.test.ts: should handle macOS screenshot AM/PM variant with narrow no-break space",
      ],
      [file("Screenshot 2024-01-01 at 10.00.00\u202FAM.png", { text: "screenshot" })],
      { path: "Screenshot 2024-01-01 at 10.00.00 AM.png" },
    ),
    read(
      "ampm-lowercase",
      ["path-utils.test.ts: should handle macOS screenshot lowercase am/pm variant (en_AU locale)"],
      [file("Screenshot 2024-01-01 at 10.00.00\u202Fpm.png", { text: "screenshot" })],
      { path: "Screenshot 2024-01-01 at 10.00.00 pm.png" },
    ),
    read(
      "nfd-variant",
      [
        "path-utils.test.ts: should handle NFC vs NFD Unicode normalization (macOS filenames with accents)",
      ],
      [file("cafe\u0301.txt", { text: "nfd" })],
      { path: "caf\u00E9.txt" },
    ),
    read(
      "curly-quote-variant",
      ["path-utils.test.ts: should handle curly quotes vs straight quotes (macOS filenames)"],
      [file("Capture d\u2019ecran.txt", { text: "curly" })],
      { path: "Capture d'ecran.txt" },
    ),
    read(
      "nfd-curly-variant",
      ["path-utils.test.ts: should handle combined NFC + curly quote (French macOS screenshots)"],
      [file("Capture d\u2019e\u0301cran.txt", { text: "nfd curly" })],
      { path: "Capture d'\u00E9cran.txt" },
    ),
    read(
      "existing-path",
      ["path-utils.test.ts: should resolve existing file path"],
      [file("plain.txt", { text: "plain" })],
      { path: "plain.txt" },
    ),
    read("file-url", [], [file("u.txt", { text: "url" })], { path: "file://$ROOT/work/u.txt" }),
    read("file-url-escaped", [], [file("a b.txt", { text: "escaped url" })], {
      path: "file://$ROOT/work/a%20b.txt",
    }),
    read("file-url-encoded-slash", [], [], { path: "file://$ROOT/work/a%2Fb.txt" }),
    read(
      "cwd-relative",
      [`tools.test.ts: read uses ctx.cwd when provided`],
      [file("ctx-cwd-read.txt", { text: "hello from ctx.cwd" })],
      { path: "ctx-cwd-read.txt" },
    ),
    // Images.
    read(
      "image-png-magic",
      [`${T}should detect image MIME type from file magic (not extension)`],
      [file("image.txt", { base64: PNG_1X1 })],
      { path: "image.txt" },
    ),
    read(
      "image-text-only-model",
      [`${T}should keep a text-only model's image warning out of what the model gets`],
      [file("text-model.png", { base64: PNG_1X1 })],
      { path: "text-model.png" },
      { ctx: { model: { id: "text-only", provider: "faux", input: ["text"] } } },
    ),
    read(
      "image-vision-model",
      [],
      [file("v.png", { base64: PNG_1X1 })],
      { path: "v.png" },
      { ctx: { model: { id: "vision", provider: "faux", input: ["text", "image"] } } },
    ),
    read("image-jpeg", [], [file("photo.jpg", { base64: JPEG_3X2 })], { path: "photo.jpg" }),
    read("image-gif", [], [file("anim.gif", { base64: GIF_1X1 })], { path: "anim.gif" }),
    read("image-webp", [], [file("pic.webp", { base64: WEBP_1X1 })], { path: "pic.webp" }),
    read("image-png-2000", [], [file("edge.png", { base64: png(2000, 1) })], { path: "edge.png" }),
    read(
      "image-model-limits-within",
      [],
      [file("small.png", { base64: png(40, 30) })],
      { path: "small.png" },
      {
        ctx: {
          model: {
            id: "m",
            provider: "faux",
            input: ["text", "image"],
            inputLimits: { images: { resize: { maxWidth: 40, maxHeight: 30 } } },
          },
        },
      },
    ),
    read(
      "image-auto-resize-off",
      [],
      [file("i.png", { base64: PNG_1X1 })],
      { path: "i.png" },
      { options: { autoResizeImages: false } },
    ),
    read(
      "image-auto-resize-off-corrupt",
      [],
      [file("c.png", { base64: png(4, 4, { corrupt: true }) })],
      { path: "c.png" },
      { options: { autoResizeImages: false } },
    ),
    read(
      "image-animated-png-is-text",
      [],
      [file("a.png", { base64: png(2, 2, { animated: true }) })],
      { path: "a.png" },
    ),
    read(
      "image-jpeg-f7-is-text",
      [],
      [
        file("x.jpg", {
          base64: Buffer.from([0xff, 0xd8, 0xff, 0xf7, 0x41, 0x42]).toString("base64"),
        }),
      ],
      { path: "x.jpg" },
    ),
    read(
      "image-extension-not-image",
      [`${T}should treat files with image extension but non-image content as text`],
      [file("not-an-image.png", { text: "definitely not a png" })],
      { path: "not-an-image.png" },
    ),
    read(
      "image-bmp",
      [`${T}should read BMP files from disk as PNG image attachments`],
      [file("image.bmp", { base64: bmp1x1() })],
      { path: "image.bmp" },
      { classes: ["image-processing"] },
    ),
    read(
      "image-bmp-auto-resize-off",
      ["image-process.test.ts: converts BMP files to PNG attachments when auto-resize is disabled"],
      [file("image.bmp", { base64: bmp1x1() })],
      { path: "image.bmp" },
      { options: { autoResizeImages: false }, classes: ["image-processing"] },
    ),
    read(
      "image-too-wide",
      [],
      [file("wide.png", { base64: png(2100, 2) })],
      { path: "wide.png" },
      { classes: ["image-processing"] },
    ),
    read(
      "image-over-model-limits",
      [],
      [file("m.png", { base64: png(80, 40) })],
      { path: "m.png" },
      {
        ctx: {
          model: {
            id: "m",
            provider: "faux",
            input: ["text", "image"],
            inputLimits: { images: { resize: { maxWidth: 40, maxHeight: 40 } } },
          },
        },
        classes: ["image-processing"],
      },
    ),
    read(
      "image-corrupt-png",
      [],
      [file("c.png", { base64: png(4, 4, { corrupt: true }) })],
      { path: "c.png" },
      { classes: ["image-processing"] },
    ),
  ];
}

// ---------------------------------------------------------------------------------------------
// write
// ---------------------------------------------------------------------------------------------

function writeCase(name: string, upstream: string[], setup: Json[], params: JsonObject): Scenario {
  return {
    name,
    upstream,
    tool: "write",
    setup,
    params,
  };
}

function writeScenarios(): Scenario[] {
  return [
    writeCase("new-file", [`${T}should write file contents`], [], {
      path: "$ROOT/work/write-test.txt",
      content: "Test content",
    }),
    writeCase("nested-dirs", [`${T}should create parent directories`], [], {
      path: "$ROOT/work/nested/dir/test.txt",
      content: "Nested content",
    }),
    writeCase("relative", [`tools.test.ts: write uses ctx.cwd when provided`], [], {
      path: "ctx-cwd-write.txt",
      content: "written via ctx.cwd",
    }),
    writeCase("overwrite", [], [{ path: "work/a.txt", text: "old content that is longer" }], {
      path: "a.txt",
      content: "new",
    }),
    writeCase("empty-content", [], [], { path: "empty.txt", content: "" }),
    writeCase("unicode-content", [], [], { path: "u.txt", content: "é€😀\r\nline2\n\uFEFFx" }),
    writeCase("tilde", [], [], { path: "~/from-tool.txt", content: "home" }),
    writeCase("at-prefix", [], [], { path: "@at.txt", content: "at" }),
    writeCase("unicode-space-path", [], [], { path: "my\u00A0file.txt", content: "space" }),
    writeCase("directory-target", [], [{ path: "work/dir", dir: true }], {
      path: "dir",
      content: "x",
    }),
    writeCase("parent-is-file", [], [{ path: "work/file.txt", text: "plain" }], {
      path: "file.txt/sub/x.txt",
      content: "x",
    }),
    writeCase("parent-exists-as-file", [], [{ path: "work/file.txt", text: "plain" }], {
      path: "file.txt/x.txt",
      content: "x",
    }),
    writeCase("read-only-file", [], [{ path: "work/ro.txt", text: "keep", mode: 0o444 }], {
      path: "ro.txt",
      content: "changed",
    }),
    writeCase("read-only-dir", [], [{ path: "work/locked", dir: true, mode: 0o555 }], {
      path: "locked/new.txt",
      content: "x",
    }),
    writeCase(
      "through-symlink",
      [],
      [
        { path: "work/target.txt", text: "old" },
        { path: "work/link.txt", symlink: "target.txt" },
      ],
      { path: "link.txt", content: "via link" },
    ),
    writeCase("dangling-symlink", [], [{ path: "work/link.txt", symlink: "made.txt" }], {
      path: "link.txt",
      content: "created",
    }),
  ];
}

// ---------------------------------------------------------------------------------------------
// edit
// ---------------------------------------------------------------------------------------------

const F = "tools.test.ts (edit tool fuzzy matching): ";
const C = "tools.test.ts (edit tool CRLF handling): ";

/** A single-edit `edits` array. */
function one(oldText: string, newText: string): Json {
  return [{ oldText, newText }];
}

function editScenarios(): Scenario[] {
  const edit = (
    name: string,
    upstream: string[],
    content: JsonObject | undefined,
    edits: Json,
    extra: Partial<Scenario> = {},
  ): Scenario => ({
    name,
    upstream,
    tool: "edit",
    setup: content ? [{ path: "work/f.txt", ...content }] : [],
    params: { path: "f.txt", edits },
    ...extra,
  });
  const lines600 = { lines: { template: "line {n}", count: 600, pad: 3, suffix: "\n" } };
  return [
    edit(
      "replace",
      [`${T}should replace text in file`],
      { text: "Hello, world!" },
      one("world", "testing"),
    ),
    edit("absolute-path", [], { text: "Hello, world!" }, one("world", "there"), {
      params: { path: "$ROOT/work/f.txt", edits: one("world", "there") },
    }),
    edit(
      "not-found",
      [`${T}should fail if text not found`],
      { text: "Hello, world!" },
      one("nonexistent", "testing"),
    ),
    edit(
      "missing-file",
      [`${T}should include ENOENT when the edit target does not exist`],
      undefined,
      one("hello", "world"),
    ),
    edit(
      "duplicate",
      [`${T}should fail if text appears multiple times`],
      { text: "foo foo foo" },
      one("foo", "bar"),
    ),
    edit(
      "multi-disjoint",
      [`${T}should replace multiple disjoint regions in one call`],
      { text: "alpha\nbeta\ngamma\ndelta\n" },
      [
        { oldText: "alpha\n", newText: "ALPHA\n" },
        { oldText: "gamma\n", newText: "GAMMA\n" },
      ],
    ),
    edit(
      "multi-large-gap",
      [`${T}should collapse large unchanged gaps in multi-edit diffs`],
      lines600,
      [
        { oldText: "line 100\n", newText: "LINE 100\n" },
        { oldText: "line 300\n", newText: "LINE 300\n" },
        { oldText: "line 500\n", newText: "LINE 500\n" },
      ],
    ),
    edit("multi-close-windows", [], lines600, [
      { oldText: "line 100\n", newText: "LINE 100\n" },
      { oldText: "line 140\n", newText: "LINE 140\n" },
      { oldText: "line 150\n", newText: "" },
    ]),
    edit(
      "not-incremental",
      [`${T}should match edits against the original file, not incrementally`],
      { text: "foo\nbar\nbaz\n" },
      [
        { oldText: "foo\n", newText: "foo bar\n" },
        { oldText: "bar\n", newText: "BAR\n" },
      ],
    ),
    edit("empty-edits", [`${T}should fail when edits is empty`], { text: "hello\nworld\n" }, []),
    edit(
      "overlap",
      [`${T}should fail when multi-edit regions overlap`],
      { text: "one\ntwo\nthree\n" },
      [
        { oldText: "one\ntwo\n", newText: "ONE\nTWO\n" },
        { oldText: "two\nthree\n", newText: "TWO\nTHREE\n" },
      ],
    ),
    edit("overlap-reversed", [], { text: "one\ntwo\nthree\n" }, [
      { oldText: "two\nthree\n", newText: "X" },
      { oldText: "one\ntwo", newText: "Y" },
    ]),
    edit("nested", [], { text: "abcdef\n" }, [
      { oldText: "abcdef", newText: "X" },
      { oldText: "cd", newText: "Y" },
    ]),
    edit("adjacent", [], { text: "abcdef\n" }, [
      { oldText: "abc", newText: "1" },
      { oldText: "def", newText: "2" },
    ]),
    edit(
      "no-partial",
      [`${T}should not partially apply edits when one edit fails`],
      { text: "alpha\nbeta\ngamma\n" },
      [
        { oldText: "alpha\n", newText: "ALPHA\n" },
        { oldText: "missing\n", newText: "MISSING\n" },
      ],
    ),
    edit("duplicate-multi", [], { text: "x\ny\nx\n" }, [
      { oldText: "y", newText: "Y" },
      { oldText: "x", newText: "X" },
    ]),
    edit("empty-old-text", [], { text: "abc" }, one("", "x")),
    edit("empty-old-text-multi", [], { text: "abc" }, [
      { oldText: "a", newText: "b" },
      { oldText: "", newText: "x" },
    ]),
    edit("no-change", [], { text: "abc" }, one("b", "b")),
    edit("no-change-multi", [], { text: "abc" }, [
      { oldText: "a", newText: "a" },
      { oldText: "c", newText: "c" },
    ]),
    edit(
      "read-only",
      [`${T}should include EACCES for read-only files`],
      { text: "hello\n", mode: 0o444 },
      one("hello", "world"),
    ),
    edit(
      "write-only",
      [`${T}should include EACCES in diff preview for unreadable files`],
      { text: "hello\n", mode: 0o222 },
      one("hello", "world"),
    ),
    edit("directory", [], undefined, one("a", "b"), { setup: [{ path: "work/f.txt", dir: true }] }),
    edit("delete-all", [], { text: "only\n" }, one("only\n", "")),
    edit("insert-lines", [], { text: "a\nb\n" }, one("a\n", "a\nx\ny\n")),
    edit("no-trailing-newline", [], { text: "a\nb" }, one("b", "c\nd")),
    edit("add-trailing-newline", [], { text: "a\nb" }, one("b", "b\n")),
    edit("utf16-indices", [], { text: "😀😀 é one\n😀 two\n" }, [
      { oldText: "one", newText: "1" },
      { oldText: "two", newText: "2" },
    ]),
    edit(
      "invalid-utf8",
      [],
      { base64: Buffer.from([0x61, 0xff, 0x0a, 0x62, 0x0a]).toString("base64") },
      one("b", "c"),
    ),
    edit(
      "many-lines-replacement",
      ["edit-diff-window.test.ts: handles a replacement of many lines"],
      { lines: { template: "row {n}", count: 300, suffix: "\n" } },
      one("row 10\n", linesText({ template: "new {n}", count: 120, suffix: "\n" })),
    ),
    edit(
      "repeated-lines",
      ["edit-diff-window.test.ts: produces a patch that applies when lines repeat"],
      { lines: { template: "same", count: 80, suffix: "\nunique\n" } },
      one("unique", "changed"),
    ),
    edit(
      "relative-cwd",
      [`tools.test.ts: edit uses ctx.cwd when provided`],
      { text: "old text" },
      one("old text", "new text"),
    ),
    // Fuzzy matching.
    edit(
      "fuzzy-trailing-whitespace",
      [`${F}should match text with trailing whitespace stripped`],
      { text: "line one   \nline two  \nline three\n" },
      one("line one\nline two\n", "replaced\n"),
    ),
    edit(
      "fuzzy-fullwidth",
      [`${F}should match fullwidth punctuation in Chinese text`],
      { text: "你好\uFF0C世界\uFF01\n" },
      one("你好,世界!", "再见"),
    ),
    edit(
      "fuzzy-nfkc",
      [`${F}should match compatibility-equivalent Unicode forms`],
      { text: "ﬁle \u2460 x\u00B2\n" },
      one("file 1 x2", "done"),
    ),
    edit(
      "fuzzy-single-quotes",
      [`${F}should match smart single quotes to ASCII quotes`],
      { text: "console.log(\u2018hello\u2019);\n" },
      one("console.log('hello');", "console.log('world');"),
    ),
    edit(
      "fuzzy-double-quotes",
      [`${F}should match smart double quotes to ASCII quotes`],
      { text: "const s = \u201Chello\u201D;\n" },
      one('const s = "hello";', 'const s = "world";'),
    ),
    edit(
      "fuzzy-dashes",
      [`${F}should match Unicode dashes to ASCII hyphen`],
      { text: "range: 1\u20135 \u2014 a\u2212b\n" },
      one("range: 1-5 - a-b", "range: 1-9"),
    ),
    edit(
      "fuzzy-nbsp",
      [`${F}should match non-breaking space to regular space`],
      { text: "hello\u00A0world\n" },
      one("hello world", "hello universe"),
    ),
    edit(
      "fuzzy-prefer-exact",
      [`${F}should prefer exact match over fuzzy match`],
      { text: "const x = 'exact';\nconst y = \u2018fuzzy\u2019;\n" },
      one("const x = 'exact';", "const x = 'changed';"),
    ),
    edit(
      "fuzzy-not-found",
      [`${F}should still fail when text is not found even with fuzzy matching`],
      { text: "completely different content\n" },
      one("this does not exist", "replacement"),
    ),
    edit(
      "fuzzy-duplicate",
      [`${F}should detect duplicates after fuzzy normalization`],
      { text: "hello world   \nhello world\n" },
      one("hello world", "replaced"),
    ),
    edit(
      "fuzzy-multi",
      [`${F}should support fuzzy matching in multi-edit mode`],
      { text: "console.log(\u2018hello\u2019);\nhello\u00A0world\n" },
      [
        { oldText: "console.log('hello');\n", newText: "console.log('world');\n" },
        { oldText: "hello world\n", newText: "hello universe\n" },
      ],
    ),
    edit(
      "fuzzy-preserve-duplicate-line",
      [`${F}should preserve the correct occurrence when fuzzy replacement equals a nearby line`],
      { text: "replace me   \nafter   \n" },
      one("replace me\n", "after\n"),
    ),
    edit(
      "fuzzy-preserve-multi",
      [`${F}should preserve untouched lines and produce an applicable patch for fuzzy multi-edits`],
      {
        text: "keep before  \nfirst target  \nfirst after\nkeep middle   \nsecond target  \nsecond after\nkeep after  \n",
      },
      [
        { oldText: "first target\nfirst after", newText: "FIRST\nFIRST2" },
        { oldText: "second target\nsecond after", newText: "SECOND\nSECOND2" },
      ],
    ),
    edit("fuzzy-mixed-with-exact", [], { text: "exact line\nsmart \u201Cq\u201D  \ntail\n" }, [
      { oldText: "exact line", newText: "EXACT" },
      { oldText: 'smart "q"', newText: "SMART" },
    ]),
    edit("fuzzy-bom-trim", [], { text: "a\uFEFF\nb\n" }, one("a\nb", "c")),
    edit("fuzzy-trailing-tab", [], { text: "x\t\t\ny\n" }, one("x\ny", "z")),
    // Line endings and BOM.
    edit(
      "crlf-match-lf",
      [`${C}should match LF oldText against CRLF file content`],
      { text: "line one\r\nline two\r\nline three\r\n" },
      one("line two\n", "replaced line\n"),
    ),
    edit(
      "crlf-preserve",
      [`${C}should preserve CRLF line endings after edit`],
      { text: "first\r\nsecond\r\nthird\r\n" },
      one("second\n", "REPLACED\n"),
    ),
    edit(
      "lf-preserve",
      [`${C}should preserve LF line endings for LF files`],
      { text: "first\nsecond\nthird\n" },
      one("second\n", "REPLACED\n"),
    ),
    edit(
      "crlf-duplicate",
      [`${C}should detect duplicates across CRLF/LF variants`],
      { text: "hello\r\nworld\r\n---\r\nhello\nworld\n" },
      one("hello\nworld\n", "replaced\n"),
    ),
    edit(
      "bom-preserve",
      [`${C}should preserve UTF-8 BOM after edit`],
      { text: "\uFEFFfirst\r\nsecond\r\nthird\r\n" },
      one("second\n", "REPLACED\n"),
    ),
    edit(
      "bom-crlf-multi",
      [`${C}should preserve CRLF line endings and BOM in multi-edit mode`],
      { text: "\uFEFFfirst\r\nsecond\r\nthird\r\nfourth\r\n" },
      [
        { oldText: "second\n", newText: "SECOND\n" },
        { oldText: "fourth\n", newText: "FOURTH\n" },
      ],
    ),
    edit("bom-lf", [], { text: "\uFEFFa\nb\n" }, one("a", "A")),
    edit(
      "crlf-inserted",
      [`${C}should write CRLF for inserted lines in CRLF files`],
      { text: "first\r\nsecond\r\nthird" },
      one("second\nthird", "2a\r\n2b\nthird!"),
    ),
    edit(
      "lf-inserted",
      [`${C}should write LF for inserted lines in LF files`],
      { text: "first\nsecond\nthird" },
      one("second\nthird", "2a\r\n2b\nthird!"),
    ),
    edit(
      "mixed-lf-first",
      [`${C}should keep CRLF lines when the first line ends with LF`],
      { text: "a\nb\r\nX = 1\r\n" },
      one("X = 1", "X = 2"),
    ),
    edit(
      "mixed-crlf-first",
      [`${C}should keep LF lines when the first line ends with CRLF`],
      { text: "a\r\nb\nc" },
      one("c", "C"),
    ),
    edit(
      "lone-cr-untouched",
      [`${C}should keep a lone CR in an untouched line`],
      { text: "a\rb\nX = 1\n" },
      one("X = 1", "X = 2"),
    ),
    edit(
      "mixed-multi",
      [
        `${C}should give inserted lines the line ending of the line they replace in multi-edit mode`,
      ],
      { text: "lf1\nlf2\ncr1\r\ncr2\r\n" },
      [
        { oldText: "lf1\n", newText: "A\nB\n" },
        { oldText: "cr1\n", newText: "C\nD\n" },
      ],
    ),
    edit(
      "mixed-fuzzy",
      [`${C}should keep untouched line endings when fuzzy matching widens the edit to whole lines`],
      { text: "a\r\nfoo   \r\nb\n" },
      one("foo\n", "FOO\n"),
    ),
    edit(
      "cr-seam-insert",
      [`${C}should not merge a kept lone CR with a line feed after it`],
      { text: "a\rb\nc" },
      one("b", "\nB"),
    ),
    edit(
      "cr-seam-delete",
      [`${C}should not merge a kept lone CR with a line feed after it`],
      { text: "a\rb\nc" },
      one("b", ""),
    ),
    edit("classic-mac", [], { text: "a\rb\rc" }, one("b\nc", "B\nC")),
    // prepareArguments repairs (legacy and stringified input).
    {
      name: "prepare-legacy-fields",
      upstream: [
        "edit-tool-legacy-input.test.ts: folds top-level oldText/newText into edits",
        "edit-tool-legacy-input.test.ts: prepared args execute correctly",
      ],
      tool: "edit",
      setup: [{ path: "work/f.txt", text: "hello world\n" }],
      params: { path: "f.txt", oldText: "hello", newText: "goodbye" },
      prepare: true,
    },
    {
      name: "prepare-legacy-appended",
      upstream: ["edit-tool-legacy-input.test.ts: appends legacy replacement to existing edits"],
      tool: "edit",
      setup: [{ path: "work/f.txt", text: "one two\n" }],
      params: {
        path: "f.txt",
        edits: [{ oldText: "one", newText: "1" }],
        oldText: "two",
        newText: "2",
      },
      prepare: true,
    },
    {
      // `{ ...rest, edits }`: the kept keys stay in order, `edits` keeps its slot.
      name: "prepare-legacy-key-order",
      upstream: [],
      tool: "edit",
      setup: [{ path: "work/f.txt", text: "hello world\n" }],
      params: { oldText: "hello", newText: "goodbye", path: "f.txt", edits: [] },
      prepare: true,
    },
    {
      name: "prepare-valid-unchanged",
      upstream: ["edit-tool-legacy-input.test.ts: passes through valid input unchanged"],
      tool: "edit",
      setup: [{ path: "work/f.txt", text: "abc\n" }],
      params: { path: "f.txt", edits: [{ oldText: "b", newText: "B" }] },
      prepare: true,
    },
    {
      name: "prepare-stringified",
      upstream: ["edit-tool-legacy-input.test.ts: parses edits from a JSON string"],
      tool: "edit",
      setup: [{ path: "work/f.txt", text: "abc\n" }],
      params: { path: "f.txt", edits: '[{"oldText":"b","newText":"B"}]' },
      prepare: true,
    },
    {
      name: "prepare-stringified-single",
      upstream: [],
      tool: "edit",
      setup: [{ path: "work/f.txt", text: "abc\n" }],
      params: { path: "f.txt", edits: '{"oldText":"c","newText":"C"}' },
      prepare: true,
    },
    {
      name: "prepare-invalid-json",
      upstream: [
        "edit-tool-legacy-input.test.ts: leaves edits alone when the string is not valid JSON",
      ],
      tool: "edit",
      setup: [{ path: "work/f.txt", text: "abc\n" }],
      params: { path: "f.txt", edits: "[{oldText" },
      prepare: true,
    },
    {
      name: "prepare-single-object",
      upstream: [],
      tool: "edit",
      setup: [{ path: "work/f.txt", text: "abc\n" }],
      params: { path: "f.txt", edits: { oldText: "a", newText: "A" } },
      prepare: true,
    },
    {
      name: "prepare-legacy-non-string",
      upstream: [],
      tool: "edit",
      setup: [{ path: "work/f.txt", text: "abc\n" }],
      params: { path: "f.txt", edits: [{ oldText: "a", newText: "A" }], oldText: 1, newText: "x" },
      prepare: true,
    },
  ];
}

// ---------------------------------------------------------------------------------------------
// bash
// ---------------------------------------------------------------------------------------------

const O = "output-file-failures.test.ts: ";

/** One over-long line: `length` times `y`, then `END`. */
function long(length: number): string {
  return `${"y".repeat(length)}END`;
}

function bashScenarios(): Scenario[] {
  const bash = (
    name: string,
    upstream: string[],
    command: string,
    extra: Partial<Scenario> = {},
  ): Scenario => ({
    name,
    upstream,
    tool: "bash",
    params: { command },
    ...extra,
  });
  const scripted = (
    name: string,
    upstream: string[],
    script: JsonObject,
    extra: Partial<Scenario> = {},
  ): Scenario => bash(name, upstream, "scripted", { script, ...extra });
  return [
    bash("echo", [`${T}should execute simple commands`], "echo 'test output'"),
    bash(
      "exit-code",
      [`${T}should report non-zero exit codes as error results with structured content`],
      "echo out; exit 3",
    ),
    bash(
      "exit-zero-structured",
      [`${T}should report non-zero exit codes as error results with structured content`],
      "echo fine",
    ),
    bash(
      "no-output",
      [`${T}should report non-zero exit codes as error results with structured content`],
      "true",
    ),
    bash("no-output-nonzero", [], "exit 7"),
    bash("stderr-only", [], "echo boom >&2; exit 1"),
    bash(
      "stderr-interleaved",
      [],
      "echo out1; sleep 0.2; echo err1 >&2; sleep 0.2; echo out2; sleep 0.2; printf 'err2' >&2",
    ),
    bash("command-not-found", [], "nonexistent_command_ovo_xyz", { normalizeShell: true }),
    bash(
      "signal-kill",
      [
        `${T}should report signal-killed commands as errors while preserving partial output`,
        `${T}should map signal-killed commands to 128 plus the signal number`,
      ],
      String.raw`printf 'before-kill\n'; kill -KILL $$`,
    ),
    bash(
      "signal-term",
      [
        `${T}should report signal-killed commands as errors while preserving partial output`,
        `${T}should map signal-killed commands to 128 plus the signal number`,
      ],
      String.raw`printf 'before-kill\n'; kill -TERM $$`,
    ),
    bash(
      "seq-3000",
      [
        `${T}should return up to 1 MiB of output in structured content`,
        `${T}should persist full output when truncation happens by line count only`,
      ],
      "seq 1 3000",
    ),
    bash(
      "seq-300000",
      [`${T}should return up to 1 MiB of output in structured content`],
      "seq 1 300000",
    ),
    bash(
      "byte-limit",
      [],
      "i=0; while [ $i -lt 1500 ]; do echo 0123456789abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz; i=$((i+1)); done",
    ),
    bash("long-line", [], String.raw`head -c 120000 /dev/zero | tr '\0' 'y'; echo END`),
    bash("invalid-utf8", [], String.raw`printf 'a\377\376b\n\342\202\n'`),
    bash("bom", [], String.raw`printf '\357\273\277hi\n'`),
    bash(
      "ansi",
      ["tools.test.ts: should preserve executeBash sanitization when using local bash operations"],
      String.raw`printf '\033[31mred\033[0m\r\n'`,
    ),
    bash("control-chars", [], String.raw`printf 'a\001b\033c\177d\n'`),
    bash("stdin-is-null", [], "cat; echo done"),
    bash("pwd", [`tools.test.ts: bash uses ctx.cwd when provided`], "pwd"),
    bash("cwd-subdir", [], "pwd", { setup: [{ path: "work/sub", dir: true }], cwd: "work/sub" }),
    bash("timeout", [`${T}should respect timeout`], "echo hi; sleep 5", {
      params: { command: "echo hi; sleep 5", timeout: 0.3 },
    }),
    bash("timeout-no-output", [`${T}should respect timeout`], "sleep 5", {
      params: { command: "sleep 5", timeout: 0.2 },
    }),
    bash("timeout-negative", [], "echo x", { params: { command: "echo x", timeout: -1 } }),
    bash("timeout-zero", [], "echo x", { params: { command: "echo x", timeout: 0 } }),
    bash("timeout-too-large", [], "echo x", { params: { command: "echo x", timeout: 3_000_000 } }),
    bash("timeout-max", [], "echo x", { params: { command: "echo x", timeout: 2_147_483.647 } }),
    bash("timeout-not-hit", [], "echo quick", { params: { command: "echo quick", timeout: 30 } }),
    bash("abort-first-output", [], "echo started; sleep 10", { abort: "firstOutput" }),
    bash("abort-before", [], "echo never", { abort: "before" }),
    bash("prefix-export", [`${T}should prepend command prefix when configured`], "echo $TEST_VAR", {
      options: { commandPrefix: "export TEST_VAR=hello" },
    }),
    bash(
      "prefix-output",
      [`${T}should include output from both prefix and command`],
      "echo command-output",
      { options: { commandPrefix: "echo prefix-output" } },
    ),
    bash("no-prefix", [`${T}should work without command prefix`], "echo no-prefix", {
      options: {},
    }),
    bash(
      "session-environment",
      [],
      'printf \'%s|%s|%s|%s|%s\' "$PI_SESSION_ID" "$PI_SESSION_FILE" "$PI_PROVIDER" "$PI_MODEL" "$PI_REASONING_LEVEL"',
      {
        ctx: {
          session: { id: "session-1", file: "$ROOT/sessions/s.jsonl" },
          model: { id: "model-1", provider: "faux", input: ["text"] },
          thinkingLevel: "high",
        },
      },
    ),
    bash(
      "session-environment-no-file",
      [],
      'printf \'%s|%s|%s\' "$PI_SESSION_ID" "${PI_SESSION_FILE-unset}" "${PI_MODEL-unset}"',
      { ctx: { session: { id: "session-2" } } },
    ),
    bash(
      "session-environment-disabled",
      [],
      'printf \'%s|%s\' "${PI_SESSION_ID-unset}" "${PI_MODEL-unset}"',
      {
        ctx: {
          session: { id: "session-3" },
          model: { id: "m", provider: "faux", input: ["text"] },
        },
        options: { exposeSessionEnvironment: false },
        env: { PI_MODEL: "inherited" },
      },
    ),
    bash("session-environment-removed", [], "printf '%s' \"${PI_MODEL-unset}\"", {
      env: { PI_MODEL: "inherited" },
    }),
    bash("bin-dir-on-path", [], "printf '%s' \"${PATH%%:*}\""),
    bash("cwd-missing", [`${T}should throw error when cwd does not exist`], "echo test", {
      cwd: "missing-dir",
    }),
    bash(
      "shell-path-missing",
      [`${T}should pass shellPath through to shell resolution`],
      "echo test",
      { options: { shellPath: "/custom/bash" } },
    ),
    bash("shell-path-not-executable", [`${T}should handle process spawn errors`], "echo test", {
      options: { shellPath: "$ROOT/notexec.sh" },
      setup: [{ path: "notexec.sh", text: "#!/bin/sh\n" }],
    }),
    bash("shell-path-custom", [], "echo $0", { options: { shellPath: "/bin/sh" } }),
    bash("late-background-output-dropped", [], "(sleep 0.4; echo late) & echo early"),
    bash(
      "temp-file-unwritable",
      [`${O}shows why the full output is missing once, below the output`],
      "seq 1 3000",
      { tmpMode: 0o555 },
    ),
    // Scripted process backends.
    scripted(
      "scripted-chatty-updates",
      [`${T}should coalesce streaming updates for chatty output`],
      {
        chunks: [{ each: { template: "line {n}\n", count: 5000, from: 0 } }],
        end: { exitCode: 0 },
      },
    ),
    scripted(
      "scripted-trailing-newline-count",
      [`${T}should not count a trailing newline as an extra truncated bash output line`],
      { chunks: [{ each: { template: "line-{n}\n", count: 4000, pad: 4 } }], end: { exitCode: 0 } },
    ),
    scripted(
      "scripted-long-last-line",
      [`${T}should show the end of an over-long last line after a short line`],
      {
        chunks: [{ split: { text: `first line\n${long(219_000)}\n` }, size: 8192 }],
        end: { exitCode: 0 },
      },
    ),
    scripted(
      "scripted-long-line-blank-60000",
      [`${T}should show the end of an over-long line followed by a blank line (%i bytes, %j)`],
      {
        chunks: [{ split: { text: `first line\n${long(60_000)}\n\n` }, size: 8192 }],
        end: { exitCode: 0 },
      },
    ),
    scripted(
      "scripted-long-line-blank-219000",
      [`${T}should show the end of an over-long line followed by a blank line (%i bytes, %j)`],
      {
        chunks: [{ split: { text: `first line\n${long(219_000)}\n\n` }, size: 8192 }],
        end: { exitCode: 0 },
      },
    ),
    scripted(
      "scripted-long-line-blank-crlf",
      [`${T}should show the end of an over-long line followed by a blank line (%i bytes, %j)`],
      {
        chunks: [{ split: { text: `first line\r\n${long(219_000)}\r\n\r\n` }, size: 8192 }],
        end: { exitCode: 0 },
      },
    ),
    scripted("scripted-long-only-line", [`${O}keeps the end of one over-long line for scripts`], {
      chunks: [{ split: { text: long(70_000) }, size: 8192 }],
      end: { exitCode: 0 },
    }),
    scripted(
      "scripted-split-utf8",
      [`${T}should decode UTF-8 characters split across output chunks`],
      {
        chunks: [
          { base64: Buffer.from([0xe2]).toString("base64") },
          { base64: Buffer.from([0x82, 0xac, 0x0a]).toString("base64") },
        ],
        end: { exitCode: 0 },
      },
    ),
    scripted("scripted-split-invalid-utf8", [], {
      chunks: [
        { base64: Buffer.from([0x61, 0xe2, 0x82]).toString("base64") },
        { base64: Buffer.from([0x41, 0xf0, 0x9f]).toString("base64") },
        { base64: Buffer.from([0x98, 0x80, 0xc3]).toString("base64") },
      ],
      end: { exitCode: 0 },
    }),
    scripted("scripted-bom-split", [], {
      chunks: [
        { base64: Buffer.from([0xef, 0xbb]).toString("base64") },
        { base64: Buffer.from([0xbf, 0x68, 0x69]).toString("base64") },
      ],
      end: { exitCode: 0 },
    }),
    scripted("scripted-null-exit", [`${T}should reject a null exit code from custom operations`], {
      chunks: [{ text: "partial\n" }],
      end: { exitCode: null },
    }),
    scripted(
      "scripted-timeout-truncated",
      [`${T}should include full output path for truncated timeout and abort errors`],
      { chunks: [{ each: { template: "{n}\n", count: 3000 } }], end: { throw: "timeout:5" } },
    ),
    scripted(
      "scripted-aborted-truncated",
      [`${T}should include full output path for truncated timeout and abort errors`],
      { chunks: [{ each: { template: "{n}\n", count: 3000 } }], end: { throw: "aborted" } },
    ),
    scripted("scripted-timeout-empty", [], { chunks: [], end: { throw: "timeout:0.5" } }),
    scripted("scripted-other-error", [], {
      chunks: [{ text: "x\n" }],
      end: { throw: "backend exploded" },
    }),
    scripted(
      "scripted-late-output",
      [
        "suite/regressions/5208-late-bash-output.test.ts: ignores output callbacks after bash operations resolve",
      ],
      { chunks: [{ text: "early\n" }], end: { exitCode: 0 }, late: [{ text: "late\n" }] },
    ),
    scripted("scripted-nonzero-truncated", [], {
      chunks: [{ each: { template: "row {n}\n", count: 2500 } }],
      end: { exitCode: 2 },
    }),
    scripted("scripted-exactly-limits", [], {
      chunks: [{ each: { template: "{n}\n", count: 2000 } }],
      end: { exitCode: 0 },
    }),
    scripted("scripted-multibyte-tail", [], {
      chunks: [{ split: { repeat: { text: "€\n", count: 30_000 } }, size: 4096 }],
      end: { exitCode: 0 },
    }),
    scripted(
      "scripted-structured-over-1mib",
      [`${O}gives scripts the whole output when it all fits in memory`],
      {
        chunks: [
          { split: { repeat: { text: `${"z€".repeat(100)}\n`, count: 4000 } }, size: 65_536 },
        ],
        end: { exitCode: 0 },
      },
    ),
  ];
}

// ---------------------------------------------------------------------------------------------
// Edit matching and diffs (pure functions)
// ---------------------------------------------------------------------------------------------

/** The linear congruential generator of upstream's random line-ending test (high bits). */
function lcg(seed: number): (n: number) => number {
  let state = seed;
  return (n) => {
    // oxlint-disable-next-line no-bitwise -- upstream's generator formula
    state = (state * 1_103_515_245 + 12_345) & 0x7f_ff_ff_ff;
    return Math.floor((state / 0x80_00_00_00) * n);
  };
}

function editDiffCases(): Case[] {
  const cases: Case[] = [];
  const pairs: Array<[string, string]> = [
    ["", ""],
    ["", "a\n"],
    ["a\n", ""],
    ["a", "b"],
    ["a\nb\nc\n", "a\nB\nc\n"],
    ["a\nb\nc", "a\nb\nc\n"],
    ["a\nb\nc\n", "a\nb\nc"],
    [
      "one\ntwo\nthree\nfour\nfive\nsix\nseven\neight\nnine\nten\neleven\ntwelve\n",
      "one\ntwo\nTHREE\nfour\nfive\nsix\nseven\neight\nnine\nTEN\neleven\ntwelve\n",
    ],
    [
      linesText({ template: "l{n}", count: 40, suffix: "\n" }),
      linesText({ template: "l{n}", count: 40, suffix: "\n" }).replace("l20\n", "L20\nextra\n"),
    ],
    ["x\nx\nx\ny\nx\nx\n", "x\ny\nx\nx\nx\nx\n"],
    ["a\r\nb\r\n", "a\r\nc\r\n"],
    ["\n\n\n", "\n\nz\n"],
    ["same\n", "same\n"],
  ];
  for (const [index, [oldContent, newContent]] of pairs.entries()) {
    cases.push({
      name: `diff/${index}`,
      input: { upstreamTests: [], fn: "diff", path: "src/a b.ts", oldContent, newContent },
      expected: {
        diffString: toJson(generateDiffString(oldContent, newContent)),
        diffString1: toJson(generateDiffString(oldContent, newContent, 1)),
        patch: generateUnifiedPatch("src/a b.ts", oldContent, newContent),
        patch0: generateUnifiedPatch("src/a b.ts", oldContent, newContent, 0),
      },
    });
  }

  // Random edits over texts with repeated lines (diff alignment) and fuzzy-only differences.
  const random = lcg(7);
  const vocabulary = ["a", "b", "c", "x", "", "  y", "z  ", "\u201Cq\u201D", "long line here", "a"];
  for (let run = 0; run < 400; run++) {
    const lineCount = random(60) + 1;
    const lines: string[] = [];
    for (let line = 0; line < lineCount; line++) {
      lines.push(vocabulary[random(vocabulary.length)] ?? "");
    }
    const content = lines.join("\n") + (random(2) === 0 ? "\n" : "");
    const edits: Array<{ oldText: string; newText: string }> = [];
    const editCount = random(3) + 1;
    for (let index = 0; index < editCount; index++) {
      const start = random(content.length + 1);
      let oldText = content.slice(start, start + 1 + random(14));
      if (random(4) === 0) {
        oldText = oldText
          .replaceAll("\u201C", '"')
          .replaceAll("\u201D", '"')
          .replaceAll(/ +\n/g, "\n");
      }
      edits.push({
        oldText,
        newText: ["", "\n", "N\n", "\nM", "Q", "two\nlines\n"][random(6)] ?? "",
      });
    }
    let expected: JsonObject;
    try {
      const applied = applyEditsToNormalizedContent(content, edits, "f.txt");
      expected = {
        newContent: applied.newContent,
        replacements: toJson(applied.replacements),
        editDiff: toJson(
          generateEditDiff("f.txt", applied.baseContent, applied.newContent, applied.replacements),
        ),
        diffString: toJson(generateDiffString(applied.baseContent, applied.newContent)),
        patch: generateUnifiedPatch("f.txt", applied.baseContent, applied.newContent),
      };
    } catch (error) {
      expected = { error: error instanceof Error ? error.message : String(error) };
    }
    cases.push({
      name: `apply/${run}`,
      input: {
        upstreamTests:
          run === 0
            ? [
                "edit-diff-window.test.ts: matches the whole-file diff and patch when lines are distinct",
                "edit-tool-diff-before-write.test.ts: should compute the diff before writing, so a diff failure leaves the file unchanged",
              ]
            : [],
        fn: "applyEdits",
        content,
        edits,
      },
      expected,
    });
  }

  // applyReplacementsToOriginal over random mixed line endings (upstream's own generator, seed 1).
  const mixed = lcg(1);
  const endings = ["\n", "\r\n", "\r", ""];
  for (let run = 0; run < 600; run++) {
    let original = "";
    for (let line = mixed(12) + 1; line > 0; line--) {
      original += `w${mixed(100)}${mixed(5) === 0 ? "  " : ""}${endings[mixed(4)] ?? ""}`;
    }
    const normalized = normalizeToLF(original);
    const start = mixed(normalized.length);
    const oldText = normalized.slice(start, start + 1 + mixed(12));
    const newText = ["", "\n", "X\n", "\nY", "\r", "Z"][mixed(6)] ?? "";
    let expected: JsonObject;
    try {
      const applied = applyEditsToNormalizedContent(normalized, [{ oldText, newText }], "f.txt");
      expected = {
        newContent: applied.newContent,
        replacements: toJson(applied.replacements),
        written: applyReplacementsToOriginal(original, applied.replacements),
      };
    } catch (error) {
      expected = { error: error instanceof Error ? error.message : String(error) };
    }
    cases.push({
      name: `line-endings/${run}`,
      input: {
        upstreamTests:
          run === 0
            ? [
                `${C}should write content that normalizes to the diffed content for random mixed line endings`,
              ]
            : [],
        fn: "lineEndings",
        original,
        oldText,
        newText,
      },
      expected,
    });
  }
  cases.push({
    name: "line-endings/inserted-cr-seam",
    input: {
      upstreamTests: [
        `${C}should not merge an inserted CR line ending with a kept line feed after it`,
      ],
      fn: "applyReplacementsToOriginal",
      original: "a\rb\nc",
      replacements: [{ matchIndex: 2, matchLength: 1, newText: "\r" }],
    },
    expected: {
      written: applyReplacementsToOriginal("a\rb\nc", [
        { matchIndex: 2, matchLength: 1, newText: "\r" },
      ]),
    },
  });

  const fuzzy = [
    "plain",
    "trailing   \nspaces\t\n",
    "\u2018single\u2019 \u201Cdouble\u201D \u201A\u201B\u201E\u201F",
    "dash\u2010\u2011\u2012\u2013\u2014\u2015\u2212",
    "space\u00A0\u2002\u2003\u2009\u200A\u202F\u205F\u3000end",
    "\u2000\u2001 keep",
    "ﬁ ① ² ｶ ｱ ½ Ⅸ \uFF21",
    "cafe\u0301 \u00E9",
    "line\uFEFF\nnext\u180E\nnel\u0085\nls\u2028x",
    "tabs\t \t\n\n  \n",
    "\uFF0C\uFF01\uFF1F",
    "Å Ω K ẛ̣",
  ];
  cases.push({
    name: "normalizeForFuzzyMatch",
    input: { upstreamTests: [], fn: "normalizeForFuzzyMatch", texts: fuzzy },
    expected: { texts: fuzzy.map((text) => normalizeForFuzzyMatch(text)) },
  });
  return cases;
}

// ---------------------------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------------------------

const write = (path: string, entries: Case[]): void => {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(
    path,
    `${JSON.stringify({ generator: { script: SCRIPT, node: process.version, upstream: UPSTREAM }, cases: entries }, null, 2)}\n`,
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

write("vectors/tools/schema.json", schemaCases());
write("vectors/tools/truncate.json", truncateCases());
write("vectors/tools/mime.json", mimeCases());
write("vectors/tools/edit-diff.json", editDiffCases());
write("vectors/tools/read.json", await run(readScenarios()));
write("vectors/tools/write.json", await run(writeScenarios()));
write("vectors/tools/edit.json", await run(editScenarios()));
write("vectors/tools/bash.json", await run(bashScenarios()));
