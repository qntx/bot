// Ported from earendil-works/pi packages/coding-agent/test/sdk-session-manager.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-context-edit.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-cwd.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-file-invalid.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-id-readonly.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-info-modified-timestamp.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-manager/build-context.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-manager/custom-session-id.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-manager/file-operations.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-manager/labels.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-manager/load-entries.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-manager/migration.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-manager/save-entry.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-manager/tree-traversal.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/7497-session-discovery-symlink.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/8989-fork-compaction-label-boundary.test.ts (MIT).
/// <reference types="node" />
/* oxlint-disable no-await-in-loop -- scenarios and their steps run strictly in order */
/* oxlint-disable no-restricted-types -- JSON data uses null for JS null and "no leaf" */
import { execFileSync } from "node:child_process";
import crypto from "node:crypto";
import {
  appendFileSync,
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from "node:fs";
import { syncBuiltinESMExports } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import {
  buildContextEntries,
  buildSessionContext,
  buildSessionProjection,
  SessionManager,
} from "@earendil-works/pi-coding-agent";
import type { SessionEntry, SessionInfo, SessionTreeNode } from "@earendil-works/pi-coding-agent";

// SESSION-* vectors: declarative scenarios driven through upstream's real `SessionManager` (in
// memory and on a temporary directory) and its exported projection functions, from
// `@earendil-works/pi-coding-agent@1.10.0`. The session-directory selection
// (`getSessionDir`/`getCustomSessionDir`/`usesDefaultSessionDir`) and the lazy creation of the
// directory at the first session-file write are covered by the `session-dir/*` scenarios.
//
// Determinism, by the least invasive means (all listed):
// - `Date`: a subclass whose zero-argument constructor and `Date.now()` return the step's `at`
//   (every step carries an explicit `at`); `new Date(x)` and `Date.parse` are untouched; TZ=UTC.
// - `crypto.randomUUID` (entry ids): replaced through `syncBuiltinESMExports()`; returns the
//   scenario's `uuids` queue first, then `${hex8(n)}-0000-4000-8000-${hex12(n)}` for n = 1, 2, …
//   (counter reset per scenario).
// - `crypto.getRandomValues` (pi-ai's `uuidv7`): fills zeros, so UUIDv7 session ids are a function
//   of the clock and pi-ai's process-wide sequence; each step records the UUIDv7 values it consumed
//   (`uuidv7`), and the Rust replay feeds the same values to its injected id source.
// - Filesystem: one temporary root per scenario, written as `$ROOT` in inputs and outputs; file
//   modification times are set explicitly (`utimes`) wherever upstream orders by them; listings
//   record progress counts and only the final partial list (upstream loads 10 files concurrently).

process.env["TZ"] = "UTC";

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
type JsonObject = Record<string, Json>;
type Step = JsonObject & { op: string; at?: number };
type Scenario = { uuids?: string[]; steps: Step[] };
type Case = { name: string; input: JsonObject; expected: JsonObject; classes: string[] };

const T0 = Date.UTC(2026, 0, 2, 3, 4, 5, 678);

let now = T0;
const RealDate = Date;
class FakeDate extends RealDate {
  constructor(...args: unknown[]) {
    if (args.length === 0) {
      super(now);
    } else {
      // oxlint-disable-next-line no-unsafe-type-assertion -- forwards the caller's own arguments
      super(...(args as [string]));
    }
  }

  static override now(): number {
    return now;
  }
}
// oxlint-disable-next-line no-unsafe-type-assertion -- the fake clock must satisfy the Date constructor shape
globalThis.Date = FakeDate as DateConstructor;

let uuidQueue: string[] = [];
let uuidCounter = 0;
const hex = (value: number, width: number): string => value.toString(16).padStart(width, "0");
// oxlint-disable-next-line no-unsafe-type-assertion -- the queued implementation must satisfy the randomUUID shape
crypto.randomUUID = (() => {
  const queued = uuidQueue.shift();
  if (queued !== undefined) {
    return queued;
  }
  uuidCounter += 1;
  return `${hex(uuidCounter, 8)}-0000-4000-8000-${hex(uuidCounter, 12)}`;
}) as typeof crypto.randomUUID;
syncBuiltinESMExports();
let randomValueCalls = 0;
globalThis.crypto.getRandomValues = <T extends ArrayBufferView | null>(array: T): T => {
  randomValueCalls += 1;
  if (array !== null) {
    new Uint8Array(array.buffer, array.byteOffset, array.byteLength).fill(0);
  }
  return array;
};

type Context = {
  root: string;
  managers: Map<string, SessionManager>;
  refs: Map<string, string>;
};

function toJson(value: unknown): Json {
  // A JSON round trip drops `undefined` exactly like upstream's JSON.stringify.
  // oxlint-disable-next-line unicorn/prefer-structured-clone, no-unsafe-type-assertion -- JSON.parse yields Json
  return JSON.parse(JSON.stringify(value ?? null)) as Json;
}

/** `root` as it appears inside an encoded session directory name (`--<encoded cwd>--`). */
function encodedRoot(root: string): string {
  return root.replace(/^[/\\]/, "").replaceAll(/[/\\:]/g, "-");
}

function scrub(value: Json, root: string): Json {
  if (typeof value === "string") {
    return value.replaceAll(root, "$ROOT").replaceAll(encodedRoot(root), "$ENCODED_ROOT");
  }
  if (Array.isArray(value)) {
    return value.map((item) => scrub(item, root));
  }
  if (value !== null && typeof value === "object") {
    const out: JsonObject = {};
    for (const [key, child] of Object.entries(value)) {
      out[key] = scrub(child, root);
    }
    return out;
  }
  return value;
}

function manager(ctx: Context, name: Json): SessionManager {
  const found = typeof name === "string" ? ctx.managers.get(name) : undefined;
  if (found === undefined) {
    throw new Error(`generator: unknown manager ${JSON.stringify(name)}`);
  }
  return found;
}

/** Resolve `$ROOT`, `{$ref}`, `{$file}`, `{$entries}`, `{$header}` and `{$repeat}` placeholders. */
function resolve(value: Json, ctx: Context): Json {
  if (typeof value === "string") {
    return value.replaceAll("$ENCODED_ROOT", encodedRoot(ctx.root)).replaceAll("$ROOT", ctx.root);
  }
  if (Array.isArray(value)) {
    return value.map((item) => resolve(item, ctx));
  }
  if (value === null || typeof value !== "object") {
    return value;
  }
  if (typeof value["$ref"] === "string") {
    const id = ctx.refs.get(value["$ref"]);
    if (id === undefined) {
      throw new Error(`generator: unknown ref ${value["$ref"]}`);
    }
    return id;
  }
  if (typeof value["$file"] === "string") {
    return manager(ctx, value["$file"]).getSessionFile() ?? null;
  }
  if (typeof value["$entries"] === "string") {
    return toJson(manager(ctx, value["$entries"]).getEntries());
  }
  if (typeof value["$header"] === "string") {
    return toJson(manager(ctx, value["$header"]).getHeader());
  }
  if (typeof value["$repeat"] === "string" && typeof value["count"] === "number") {
    return value["$repeat"].repeat(value["count"]);
  }
  const out: JsonObject = {};
  for (const [key, child] of Object.entries(value)) {
    out[key] = resolve(child, ctx);
  }
  return out;
}

/** File content: a string, or an array of strings and `{$repeat, count}` parts, concatenated. */
function content(value: Json, ctx: Context): string {
  const resolved = resolve(value, ctx);
  if (typeof resolved === "string") {
    return resolved;
  }
  if (Array.isArray(resolved)) {
    return resolved.map((part) => (typeof part === "string" ? part : "")).join("");
  }
  throw new Error("generator: file content must be a string or an array of parts");
}

function str(value: Json | undefined): string {
  if (typeof value !== "string") {
    throw new TypeError(`generator: expected a string, got ${JSON.stringify(value)}`);
  }
  return value;
}

function optStr(value: Json | undefined): string | undefined {
  return value === undefined ? undefined : str(value);
}

/** `leafId` absent → upstream `undefined`, null → `null`, string → that id. */
function leafArg(step: Step, ctx: Context): string | null | undefined {
  if (!("leafId" in step)) {
    return undefined;
  }
  const leaf = resolve(step["leafId"] ?? null, ctx);
  return leaf === null ? null : str(leaf);
}

function treeJson(nodes: SessionTreeNode[]): Json {
  // Iterative: upstream trees in the scenarios are small, but keep the shape stack-safe anyway.
  const out: Json[] = [];
  const stack: Array<{ node: SessionTreeNode; into: Json[] }> = nodes
    .map((node) => ({ node, into: out }))
    .toReversed();
  while (stack.length > 0) {
    const item = stack.pop();
    if (item === undefined) {
      break;
    }
    const children: Json[] = [];
    const json: JsonObject = { id: item.node.entry.id, children };
    if (item.node.label !== undefined) {
      json["label"] = item.node.label;
    }
    if (item.node.labelTimestamp !== undefined) {
      json["labelTimestamp"] = item.node.labelTimestamp;
    }
    item.into.push(json);
    for (const child of item.node.children.toReversed()) {
      stack.push({ node: child, into: children });
    }
  }
  return out;
}

function snapshot(sm: SessionManager): Json {
  const entries = sm.getEntries();
  const labels: JsonObject = {};
  const children: JsonObject = {};
  for (const entry of entries) {
    const label = sm.getLabel(entry.id);
    if (label !== undefined) {
      labels[entry.id] = label;
    }
    children[entry.id] = sm.getChildren(entry.id).map((child) => child.id);
  }
  const file = sm.getSessionFile();
  const projection = sm.buildSessionProjection();
  return toJson({
    sessionId: sm.getSessionId(),
    cwd: sm.getCwd(),
    header: sm.getHeader(),
    isPersisted: sm.isPersisted(),
    sessionFile: file ?? null,
    file: file !== undefined && existsSync(file) ? readFileSync(file, "utf8") : null,
    leafId: sm.getLeafId(),
    entryCount: sm.getEntryCount(),
    entries,
    tree: treeJson(sm.getTree()),
    labels,
    children,
    sessionName: sm.getSessionName() ?? null,
    branch: sm.getBranch().map((entry) => entry.id),
    contextEntries: sm.buildContextEntries().map((entry) => entry.id),
    projection: projection.entries.map((entry) => ({
      entry: entry.sourceEntry.id,
      messages: entry.messages,
    })),
    context: sm.buildSessionContext(),
  });
}

function infoJson(info: SessionInfo): Json {
  return toJson({
    path: info.path,
    id: info.id,
    cwd: info.cwd,
    name: info.name ?? null,
    parentSessionPath: info.parentSessionPath ?? null,
    created: Number.isNaN(info.created.getTime()) ? null : info.created.getTime(),
    modified: info.modified.getTime(),
    messageCount: info.messageCount,
    firstMessage: info.firstMessage,
    allMessagesText: info.allMessagesText,
  });
}

type Progress = { loaded: number; total: number; partial: boolean };

function listingJson(
  sessions: SessionInfo[],
  progress: Progress[],
  last: SessionInfo[] | undefined,
): Json {
  return {
    sessions: sessions.map(infoJson),
    progress: progress.map((call) => toJson(call)),
    finalPartial: last === undefined ? null : last.map((info) => info.path),
  };
}

function track(): {
  progress: Progress[];
  onProgress: (loaded: number, total: number, partial?: ReadonlyArray<SessionInfo>) => void;
  last: () => SessionInfo[] | undefined;
} {
  const progress: Progress[] = [];
  let lastPartial: SessionInfo[] | undefined;
  return {
    progress,
    onProgress: (loaded, total, partial) => {
      progress.push({ loaded, total, partial: partial !== undefined });
      if (partial !== undefined && loaded === total) {
        lastPartial = [...partial];
      }
    },
    last: () => lastPartial,
  };
}

function entryArgs(step: Step, ctx: Context): JsonObject {
  const resolved = resolve(step, ctx);
  if (resolved === null || typeof resolved !== "object" || Array.isArray(resolved)) {
    throw new Error("generator: step must be an object");
  }
  return resolved;
}

/** Run one step; returns the JSON result (`undefined` maps to null). */
async function runStep(step: Step, ctx: Context): Promise<Json> {
  const a = entryArgs(step, ctx);
  const on = (): SessionManager => manager(ctx, step["on"] ?? null);
  const keep = (id: string): string => {
    if (typeof step["ref"] === "string") {
      ctx.refs.set(step["ref"], id);
    }
    return id;
  };
  const store = (sm: SessionManager): Json => {
    ctx.managers.set(str(step["as"]), sm);
    return null;
  };
  const sessionDir = optStr(a["sessionDir"]);
  // oxlint-disable-next-line no-unsafe-type-assertion, no-unnecessary-type-parameters -- cast helper: scenario data is upstream-shaped by construction
  const any = <T>(value: Json | undefined): T => value as T;
  switch (step.op) {
    case "inMemory":
      return store(SessionManager.inMemory(str(a["cwd"]), any(a["options"]), any(a["entries"])));
    case "create":
      return store(SessionManager.create(str(a["cwd"]), sessionDir, any(a["options"])));
    case "open":
      return store(SessionManager.open(str(a["path"]), sessionDir, optStr(a["cwd"])));
    case "continueRecent":
      return store(SessionManager.continueRecent(str(a["cwd"]), sessionDir));
    case "forkFrom":
      return store(
        SessionManager.forkFrom(
          str(a["source"]),
          str(a["targetCwd"]),
          sessionDir,
          any(a["options"]),
        ),
      );
    case "findById":
      return SessionManager.findById(str(a["cwd"]), str(a["id"]), sessionDir) ?? null;
    case "list": {
      const t = track();
      const sessions = await SessionManager.list(str(a["cwd"]), sessionDir, t.onProgress);
      return listingJson(sessions, t.progress, t.last());
    }
    case "listAll": {
      const t = track();
      const sessions =
        sessionDir === undefined
          ? await SessionManager.listAll(t.onProgress)
          : await SessionManager.listAll(sessionDir, t.onProgress);
      // listAll publishes partial lists by candidate index, which depends on load completion order
      // (10 concurrent loads): only the counts and the final list are deterministic.
      return listingJson(
        sessions,
        t.progress.map((call) => ({ ...call, partial: call.loaded === call.total })),
        t.last(),
      );
    }
    case "appendMessage":
      return keep(on().appendMessage(any(a["message"])));
    case "appendThinkingLevelChange":
      return keep(on().appendThinkingLevelChange(str(a["thinkingLevel"])));
    case "appendModelChange":
      return keep(on().appendModelChange(str(a["provider"]), str(a["modelId"])));
    case "appendUsage":
      return keep(
        on().appendUsage(
          str(a["kind"]),
          str(a["provider"]),
          str(a["model"]),
          any(a["usage"]),
          optStr(a["note"]),
        ).id,
      );
    case "appendCompaction":
      return keep(
        on().appendCompaction(
          str(a["summary"]),
          any(a["firstKeptEntryId"] ?? null),
          any(a["tokensBefore"]),
          a["details"],
          any(a["fromHook"]),
          any(a["usage"]),
        ),
      );
    case "appendCustomEntry":
      return keep(on().appendCustomEntry(str(a["customType"]), any(a["data"])));
    case "appendSessionInfo":
      return keep(on().appendSessionInfo(str(a["name"])));
    case "appendCustomMessageEntry":
      return keep(
        on().appendCustomMessageEntry(
          str(a["customType"]),
          any(a["content"]),
          any(a["display"]),
          a["details"],
        ),
      );
    case "appendContextEdit":
      return keep(on().appendContextEdit(str(a["targetId"]), any(a["replacement"] ?? null)));
    case "appendLabelChange":
      return keep(on().appendLabelChange(str(a["targetId"]), optStr(a["label"])));
    case "branch":
      on().branch(str(a["id"]));
      return null;
    case "resetLeaf":
      on().resetLeaf();
      return null;
    case "branchWithSummary":
      return keep(
        on().branchWithSummary(
          any(a["branchFromId"] ?? null),
          str(a["summary"]),
          any(a["details"]),
          any(a["fromHook"]),
          any(a["usage"]),
        ),
      );
    case "createBranchedSession":
      return on().createBranchedSession(str(a["leafId"])) ?? null;
    case "newSession":
      return on().newSession(any(a["options"])) ?? null;
    case "getSessionDir":
      return on().getSessionDir();
    case "getCustomSessionDir":
      return on().getCustomSessionDir() ?? null;
    case "usesDefaultSessionDir":
      return on().usesDefaultSessionDir();
    case "snapshot":
      return snapshot(on());
    case "identity": {
      const sm = on();
      return {
        cwd: sm.getCwd(),
        sessionIdLength: sm.getSessionId().length,
        sessionIdStart: sm.getSessionId().slice(0, 16),
        entryCount: sm.getEntryCount(),
        leafId: sm.getLeafId(),
      };
    }
    case "buildSessionContext":
      return toJson(buildSessionContext(any<SessionEntry[]>(a["entries"]), leafArg(step, ctx)));
    case "buildContextEntries":
      return buildContextEntries(any<SessionEntry[]>(a["entries"]), leafArg(step, ctx)).map(
        (entry) => entry.id,
      );
    case "buildSessionProjection": {
      const projection = buildSessionProjection(
        any<SessionEntry[]>(a["entries"]),
        leafArg(step, ctx),
      );
      return toJson({
        entries: projection.entries.map((entry) => ({
          entry: entry.sourceEntry.id,
          messages: entry.messages,
        })),
        messages: projection.messages,
        thinkingLevel: projection.thinkingLevel,
        model: projection.model,
      });
    }
    case "writeFile": {
      const path = str(a["path"]);
      mkdirSync(dirname(path), { recursive: true });
      writeFileSync(path, content(step["content"] ?? "", ctx));
      return null;
    }
    case "appendFile":
      appendFileSync(str(a["path"]), content(step["content"] ?? "", ctx));
      return null;
    case "readFile": {
      const path = str(a["path"]);
      return existsSync(path) ? readFileSync(path, "utf8") : null;
    }
    case "exists":
      return existsSync(str(a["path"]));
    case "mkdir":
      mkdirSync(str(a["path"]), { recursive: true });
      return null;
    case "rm":
      rmSync(str(a["path"]), { recursive: true, force: true });
      return null;
    case "symlink":
      symlinkSync(str(a["target"]), str(a["path"]));
      return null;
    case "utimes": {
      const seconds = any<number>(a["ms"]) / 1000;
      utimesSync(str(a["path"]), seconds, seconds);
      return null;
    }
    case "chmod":
      chmodSync(str(a["path"]), any<number>(a["mode"]));
      return null;
    default:
      throw new Error(`generator: unknown op ${step.op}`);
  }
}

async function runScenario(scenario: Scenario): Promise<JsonObject> {
  const root = realpathSync(mkdtempSync(join(tmpdir(), "ovo-session-vectors-")));
  process.env["PI_CODING_AGENT_DIR"] = join(root, "agent");
  uuidQueue = [...(scenario.uuids ?? [])];
  uuidCounter = 0;
  const ctx: Context = { root, managers: new Map(), refs: new Map() };
  const results: Json[] = [];
  try {
    for (const step of scenario.steps) {
      now = step.at ?? now;
      const before = randomValueCalls;
      const sessionsBefore = new Map(
        [...ctx.managers].map(([name, sm]) => [name, sm.getSessionId()]),
      );
      let result: JsonObject;
      try {
        result = { ok: scrub(await runStep(step, ctx), root) };
      } catch (error) {
        result = { error: scrub(error instanceof Error ? error.message : String(error), root) };
      }
      const consumed = randomValueCalls - before;
      if (consumed > 1) {
        throw new Error(`generator: step ${step.op} consumed ${consumed} UUIDv7 values`);
      }
      if (consumed === 1) {
        // The only UUIDv7 a step mints is the session id of the manager it created or changed.
        const name = typeof step["as"] === "string" ? step["as"] : str(step["on"]);
        const sm = ctx.managers.get(name);
        const id = sm?.getSessionId();
        if (id === undefined || (step["as"] === undefined && sessionsBefore.get(name) === id)) {
          throw new Error(`generator: cannot attribute the UUIDv7 of step ${step.op}`);
        }
        result["uuidv7"] = [id];
      }
      results.push(result);
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
  return { steps: results };
}

/** Assign `at` (T0 + 1 s per step unless given) so the input fully specifies the clock. */
function timed(steps: Step[]): Step[] {
  let at = T0;
  return steps.map((step) => {
    if (step.at === undefined) {
      at += 1000;
      return { ...step, at };
    }
    ({ at } = step);
    return step;
  });
}

function scenario(steps: Step[], uuids?: string[]): Scenario {
  return uuids === undefined ? { steps: timed(steps) } : { uuids, steps: timed(steps) };
}

const usage = (input = 1, output = 1): JsonObject => ({
  input,
  output,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: input + output,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
});
const usage4 = (): JsonObject => ({
  input: 10,
  output: 20,
  cacheRead: 30,
  cacheWrite: 40,
  totalTokens: 100,
  cost: { input: 0.1, output: 0.2, cacheRead: 0.3, cacheWrite: 0.4, total: 1 },
});
const user = (text: string, timestamp = 1): JsonObject => ({
  role: "user",
  content: text,
  timestamp,
});
const assistant = (text: string, extra: JsonObject = {}, timestamp = 2): JsonObject => ({
  role: "assistant",
  content: [{ type: "text", text }],
  api: "anthropic-messages",
  provider: "anthropic",
  model: "claude-test",
  usage: usage(),
  stopReason: "stop",
  timestamp,
  ...extra,
});
const toolResult = (text: string, extra: JsonObject = {}): JsonObject => ({
  role: "toolResult",
  toolCallId: "call-1",
  toolName: "read",
  content: [{ type: "text", text }],
  ...extra,
  isError: false,
  timestamp: 3,
});
const system = (fields: JsonObject, timestamp = 0): JsonObject => ({
  role: "system",
  content: "",
  ...fields,
  timestamp,
});
const tool = (name: string): JsonObject => ({
  name,
  description: `${name} tool`,
  parameters: { type: "object", properties: {} },
});
const ref = (name: string): JsonObject => ({ $ref: name });

const mem = (as = "s", cwd = "/project"): Step => ({ op: "inMemory", as, cwd });
const msg = (message: JsonObject, refName?: string, on = "s"): Step =>
  refName === undefined
    ? { op: "appendMessage", on, message }
    : { op: "appendMessage", on, message, ref: refName };
const snap = (on = "s"): Step => ({ op: "snapshot", on });
const op = (name: string, args: JsonObject = {}, on = "s"): Step => ({ op: name, on, ...args });

/** Literal entries for the free projection functions (`build-context.test.ts` helpers). */
const TS = "2025-01-01T00:00:00Z";
const eMsg = (
  id: string,
  parentId: string | null,
  role: "user" | "assistant",
  text: string,
): JsonObject =>
  role === "user"
    ? {
        type: "message",
        id,
        parentId,
        timestamp: TS,
        message: { role, content: text, timestamp: 1 },
      }
    : {
        type: "message",
        id,
        parentId,
        timestamp: TS,
        message: {
          role,
          content: [{ type: "text", text }],
          api: "anthropic-messages",
          provider: "anthropic",
          model: "claude-test",
          usage: usage(),
          stopReason: "stop",
          timestamp: 1,
        },
      };
const eCompaction = (
  id: string,
  parentId: string | null,
  summary: string,
  firstKept: string,
): JsonObject => ({
  type: "compaction",
  id,
  parentId,
  timestamp: TS,
  summary,
  firstKeptEntryId: firstKept,
  tokensBefore: 1000,
});
const eBranchSummary = (
  id: string,
  parentId: string | null,
  summary: string,
  fromId: string,
): JsonObject => ({
  type: "branch_summary",
  id,
  parentId,
  timestamp: TS,
  summary,
  fromId,
});
const eCustom = (
  id: string,
  parentId: string | null,
  customType: string,
  data?: Json,
): JsonObject =>
  data === undefined
    ? { type: "custom", id, parentId, timestamp: TS, customType }
    : { type: "custom", id, parentId, timestamp: TS, customType, data };
const eThinking = (id: string, parentId: string | null, level: string): JsonObject => ({
  type: "thinking_level_change",
  id,
  parentId,
  timestamp: TS,
  thinkingLevel: level,
});
const eModel = (
  id: string,
  parentId: string | null,
  provider: string,
  modelId: string,
): JsonObject => ({
  type: "model_change",
  id,
  parentId,
  timestamp: TS,
  provider,
  modelId,
});
const ctxOf = (entries: JsonObject[], leafId?: string | null): Step =>
  leafId === undefined
    ? { op: "buildSessionContext", entries }
    : { op: "buildSessionContext", entries, leafId };

const line = (value: JsonObject): string => `${JSON.stringify(value)}\n`;
const header = (fields: JsonObject = {}): JsonObject => ({
  type: "session",
  version: 3,
  id: "stored-session",
  timestamp: "2026-01-01T00:00:00.000Z",
  cwd: "$ROOT/project",
  ...fields,
});
const fileUser = (id: string, parentId: string | null, text: string): JsonObject => ({
  type: "message",
  id,
  parentId,
  timestamp: "2026-01-01T00:00:01.000Z",
  message: { role: "user", content: text, timestamp: 1 },
});

// Scenarios. `upstream` names the upstream test (23b38e60) each scenario reproduces; scenarios
// without one are required by the work order. `deviation` marks steps where ovo deliberately differs
// (the Rust replay asserts the documented ovo behaviour for them instead of upstream's result).

type Spec = { name: string; upstream: string[]; scenario: Scenario };
const specs: Spec[] = [];
const add = (name: string, upstream: string[], s: Scenario): void => {
  specs.push({ name, upstream, scenario: s });
};

// build-context.test.ts — free functions over literal entries.
const BC = "session-manager/build-context.test.ts";
add(
  "build-context/trivial",
  [
    `${BC}: empty entries returns empty context`,
    `${BC}: single user message`,
    `${BC}: simple conversation`,
    `${BC}: tracks thinking level changes`,
    `${BC}: tracks model from assistant message`,
    `${BC}: tracks model from model change entry`,
  ],
  scenario([
    ctxOf([]),
    ctxOf([eMsg("1", null, "user", "hello")]),
    ctxOf([
      eMsg("1", null, "user", "hello"),
      eMsg("2", "1", "assistant", "hi there"),
      eMsg("3", "2", "user", "how are you"),
      eMsg("4", "3", "assistant", "great"),
    ]),
    ctxOf([
      eMsg("1", null, "user", "hello"),
      eThinking("2", "1", "high"),
      eMsg("3", "2", "assistant", "thinking hard"),
    ]),
    ctxOf([eMsg("1", null, "user", "hello"), eMsg("2", "1", "assistant", "hi")]),
    ctxOf([
      eMsg("1", null, "user", "hello"),
      eModel("2", "1", "openai", "gpt-4"),
      eMsg("3", "2", "assistant", "hi"),
    ]),
    ctxOf([eModel("1", null, "openai", "gpt-4"), eThinking("2", "1", "low")]),
  ]),
);
add(
  "build-context/compaction",
  [
    `${BC}: includes summary before kept messages`,
    `${BC}: handles compaction keeping from first message`,
    `${BC}: multiple compactions uses latest`,
    `${BC}: buildContextEntries returns compaction-aware entries including custom entries`,
    `${BC}: keeps settings from the full path after compaction`,
  ],
  scenario([
    ctxOf([
      eMsg("1", null, "user", "first"),
      eMsg("2", "1", "assistant", "response1"),
      eMsg("3", "2", "user", "second"),
      eMsg("4", "3", "assistant", "response2"),
      eCompaction("5", "4", "Summary of first two turns", "3"),
      eMsg("6", "5", "user", "third"),
      eMsg("7", "6", "assistant", "response3"),
    ]),
    ctxOf([
      eMsg("1", null, "user", "first"),
      eMsg("2", "1", "assistant", "response"),
      eCompaction("3", "2", "Empty summary", "1"),
      eMsg("4", "3", "user", "second"),
    ]),
    ctxOf([
      eMsg("1", null, "user", "a"),
      eMsg("2", "1", "assistant", "b"),
      eCompaction("3", "2", "First summary", "1"),
      eMsg("4", "3", "user", "c"),
      eMsg("5", "4", "assistant", "d"),
      eCompaction("6", "5", "Second summary", "4"),
      eMsg("7", "6", "user", "e"),
    ]),
    {
      op: "buildContextEntries",
      entries: [
        eMsg("1", null, "user", "first"),
        eCustom("2", "1", "old-state", { hidden: true }),
        eMsg("3", "2", "assistant", "response1"),
        eCustom("4", "3", "kept-card", { title: "Kept" }),
        eMsg("5", "4", "user", "second"),
        eCompaction("6", "5", "Summary", "4"),
        eCustom("7", "6", "after-card", { title: "After" }),
        eMsg("8", "7", "assistant", "response2"),
      ],
    },
    ctxOf([
      eMsg("1", null, "user", "first"),
      eCustom("2", "1", "old-state", { hidden: true }),
      eMsg("3", "2", "assistant", "response1"),
      eCustom("4", "3", "kept-card", { title: "Kept" }),
      eMsg("5", "4", "user", "second"),
      eCompaction("6", "5", "Summary", "4"),
      eCustom("7", "6", "after-card", { title: "After" }),
      eMsg("8", "7", "assistant", "response2"),
    ]),
    ctxOf([
      eMsg("1", null, "user", "first"),
      eThinking("2", "1", "high"),
      eMsg("3", "2", "assistant", "response1"),
      eMsg("4", "3", "user", "second"),
      eCompaction("5", "4", "Summary", "4"),
    ]),
    {
      op: "buildSessionProjection",
      entries: [
        eMsg("1", null, "user", "first"),
        eMsg("2", "1", "assistant", "response"),
        eCompaction("3", "2", "Summary", "1"),
        eMsg("4", "3", "user", "second"),
      ],
    },
  ]),
);
const complexTree = [
  eMsg("1", null, "user", "start"),
  eMsg("2", "1", "assistant", "r1"),
  eMsg("3", "2", "user", "q2"),
  eMsg("4", "3", "assistant", "r2"),
  eCompaction("5", "4", "Compacted history", "3"),
  eMsg("6", "5", "user", "q3"),
  eMsg("7", "6", "assistant", "r3"),
  eMsg("8", "3", "user", "wrong path"),
  eMsg("9", "8", "assistant", "wrong response"),
  eBranchSummary("10", "3", "Tried wrong approach", "9"),
  eMsg("11", "10", "user", "better approach"),
];
add(
  "build-context/branches",
  [
    `${BC}: follows path to specified leaf`,
    `${BC}: includes branch summary in path`,
    `${BC}: complex tree with multiple branches and compaction`,
    `${BC}: uses last entry when leafId not found`,
    `${BC}: handles orphaned entries gracefully`,
  ],
  scenario([
    ...["3", "4"].map((leaf) =>
      ctxOf(
        [
          eMsg("1", null, "user", "start"),
          eMsg("2", "1", "assistant", "response"),
          eMsg("3", "2", "user", "branch A"),
          eMsg("4", "2", "user", "branch B"),
        ],
        leaf,
      ),
    ),
    ctxOf(
      [
        eMsg("1", null, "user", "start"),
        eMsg("2", "1", "assistant", "response"),
        eMsg("3", "2", "user", "abandoned path"),
        eBranchSummary("4", "2", "Summary of abandoned work", "3"),
        eMsg("5", "4", "user", "new direction"),
      ],
      "5",
    ),
    ctxOf(complexTree, "7"),
    ctxOf(complexTree, "11"),
    ctxOf(complexTree, null),
    ctxOf([eMsg("1", null, "user", "hello"), eMsg("2", "1", "assistant", "hi")], "nonexistent"),
    ctxOf([eMsg("1", null, "user", "hello"), eMsg("2", "missing", "assistant", "orphan")], "2"),
    ctxOf([
      eMsg("1", null, "user", "hello"),
      { ...eBranchSummary("2", "1", "", "1") },
      eMsg("3", "2", "user", "x"),
    ]),
  ]),
);

// tree-traversal.test.ts
const TT = "session-manager/tree-traversal.test.ts";
add(
  "tree-traversal/append-operations",
  [
    `${TT}: appendMessage creates entry with correct parentId chain`,
    `${TT}: appendThinkingLevelChange integrates into tree`,
    `${TT}: appendModelChange integrates into tree`,
    `${TT}: appendCompaction integrates into tree`,
    `${TT}: appendCustomEntry integrates into tree`,
    `${TT}: leaf pointer advances after each append`,
    `${TT}: returns empty array for empty session`,
    `${TT}: returns single entry path`,
    `${TT}: returns full path from root to leaf`,
    `${TT}: returns path from specified entry to root`,
    "session-manager/save-entry.test.ts: saves custom entries and includes them in tree traversal",
  ],
  scenario([
    mem(),
    snap(),
    msg(user("first"), "u1"),
    snap(),
    msg(assistant("second"), "a1"),
    op("appendThinkingLevelChange", { thinkingLevel: "high", ref: "t1" }),
    op("appendModelChange", { provider: "openai", modelId: "gpt-4", ref: "m1" }),
    msg(user("third"), "u2"),
    op("appendCompaction", {
      summary: "summary",
      firstKeptEntryId: ref("u1"),
      tokensBefore: 1000,
      fromHook: false,
      usage: usage4(),
    }),
    op("appendCustomEntry", { customType: "my_data", data: { key: "value" } }),
    op("appendCustomEntry", { customType: "no-data" }),
    msg(assistant("response")),
    snap(),
  ]),
);
add(
  "tree-traversal/branching",
  [
    `${TT}: returns single root for linear session`,
    `${TT}: returns tree with branches after branch`,
    `${TT}: handles multiple branches at same point`,
    `${TT}: handles deep branching`,
    `${TT}: moves leaf pointer to specified entry`,
    `${TT}: throws for non-existent entry`,
    `${TT}: new appends become children of branch point`,
    `${TT}: returns messages from current branch only`,
    `${TT}: returns undefined for empty session`,
    `${TT}: returns current leaf entry`,
    `${TT}: returns undefined for non-existent id`,
    `${TT}: returns entry by id`,
  ],
  scenario([
    mem(),
    msg(user("1"), "e1"),
    msg(assistant("2"), "e2"),
    msg(user("3"), "e3"),
    msg(assistant("4")),
    op("branch", { id: ref("e2") }),
    msg(user("5"), "e5"),
    msg(assistant("6")),
    op("branch", { id: ref("e5") }),
    msg(user("7")),
    op("branch", { id: ref("e2") }),
    msg(user("branch-A")),
    op("branch", { id: ref("e2") }),
    msg(user("branch-B")),
    snap(),
    op("branch", { id: "nonexistent" }),
    op("branch", { id: ref("e1") }),
    snap(),
    op("resetLeaf"),
    snap(),
    msg(user("second root")),
    snap(),
  ]),
);
add(
  "tree-traversal/branch-with-summary",
  [
    `${TT}: inserts branch summary with the source and destination and advances leaf`,
    `${TT}: throws for non-existent entry`,
  ],
  scenario([
    mem(),
    op("branchWithSummary", { branchFromId: null, summary: "from empty session" }),
    msg(user("1"), "e1"),
    msg(assistant("2")),
    msg(user("3")),
    op("branchWithSummary", {
      branchFromId: ref("e1"),
      summary: "Summary of abandoned work",
      fromHook: false,
      usage: usage4(),
    }),
    op("branchWithSummary", { branchFromId: "nonexistent", summary: "summary" }),
    op("branchWithSummary", {
      branchFromId: ref("e1"),
      summary: "with details",
      details: { readFiles: ["a"] },
    }),
    op("branchWithSummary", { branchFromId: null, summary: "new root" }),
    msg(user("after root summary")),
    snap(),
  ]),
);
add(
  "tree-traversal/create-branched-session-in-memory",
  [
    `${TT}: throws for non-existent entry`,
    `${TT}: creates new session with path to specified leaf (in-memory)`,
    `${TT}: extracts correct path from branched tree`,
    "session-manager/custom-session-id.test.ts: generates a UUIDv7 id when creating a branched session",
  ],
  scenario([
    mem(),
    msg(user("1")),
    msg(assistant("2"), "e2"),
    msg(user("3"), "e3"),
    msg(assistant("4")),
    op("branch", { id: ref("e3") }),
    msg(user("5")),
    op("createBranchedSession", { leafId: "nonexistent" }),
    op("branch", { id: ref("e2") }),
    msg(user("4b"), "e4"),
    msg(assistant("5b"), "e5"),
    op("createBranchedSession", { leafId: ref("e5") }),
    snap(),
    op("createBranchedSession", { leafId: ref("e2") }),
    snap(),
  ]),
);
add(
  "tree-traversal/create-branched-session-persisted",
  [
    `${TT}: does not duplicate entries when forking from before the first user message`,
    `${TT}: preserves tool and summary usage across a file-backed reload`,
    `${TT}: writes file immediately when forking at a user message`,
  ],
  scenario([
    { op: "create", as: "s", cwd: "$ROOT/project", sessionDir: "$ROOT/sessions" },
    op("appendModelChange", { provider: "anthropic", modelId: "claude-sonnet-4-5", ref: "mc" }),
    msg(user("first question"), "q1"),
    msg(assistant("first answer")),
    op("createBranchedSession", { leafId: ref("mc") }),
    snap(),
    msg(user("new question")),
    op("appendCustomEntry", { customType: "preset-state", data: { name: "plan" } }),
    msg(assistant("new answer")),
    snap(),
    { op: "create", as: "u", cwd: "$ROOT/project", sessionDir: "$ROOT/sessions" },
    msg(user("question"), "root", "u"),
    msg(assistant("answer"), undefined, "u"),
    msg(toolResult("result", { usage: usage4() }), undefined, "u"),
    op(
      "appendCompaction",
      {
        summary: "summary",
        firstKeptEntryId: ref("root"),
        tokensBefore: 100,
        fromHook: false,
        usage: usage4(),
      },
      "u",
    ),
    op(
      "branchWithSummary",
      { branchFromId: ref("root"), summary: "branch summary", fromHook: false, usage: usage4() },
      "u",
    ),
    { op: "open", as: "u2", path: { $file: "u" }, sessionDir: "$ROOT/sessions" },
    snap("u2"),
    { op: "create", as: "w", cwd: "$ROOT/project", sessionDir: "$ROOT/sessions" },
    msg(user("first question"), "w1", "w"),
    msg(assistant("first answer"), undefined, "w"),
    op("createBranchedSession", { leafId: ref("w1") }, "w"),
    snap("w"),
    msg(assistant("new answer"), undefined, "w"),
    snap("w"),
  ]),
);

// labels.test.ts and regression #8989
const LB = "session-manager/labels.test.ts";
add(
  "labels/set-clear-tree",
  [
    `${LB}: sets and gets labels`,
    `${LB}: clears labels with undefined`,
    `${LB}: last label wins`,
    `${LB}: labels are included in tree nodes`,
    `${LB}: labels are not included in buildSessionContext`,
    `${LB}: throws when labeling non-existent entry`,
  ],
  scenario([
    mem(),
    op("appendLabelChange", { targetId: "non-existent", label: "label" }),
    msg(user("hello"), "m1"),
    msg(assistant("hi"), "m2"),
    snap(),
    op("appendLabelChange", { targetId: ref("m1"), label: "checkpoint" }),
    snap(),
    op("appendLabelChange", { targetId: ref("m1") }),
    snap(),
    op("appendLabelChange", { targetId: ref("m1"), label: "first" }),
    op("appendLabelChange", { targetId: ref("m1"), label: "second" }),
    op("appendLabelChange", { targetId: ref("m1"), label: "third" }),
    op("appendLabelChange", { targetId: ref("m2"), label: "response" }),
    op("appendLabelChange", { targetId: ref("m2"), label: "" }),
    op("appendLabelChange", { targetId: ref("m2"), label: "again" }),
    snap(),
  ]),
);
add(
  "labels/branched-session",
  [
    `${LB}: labels are preserved in createBranchedSession`,
    `${LB}: rewires children of removed labels when forking`,
    `${LB}: labels not on path are not preserved in createBranchedSession`,
  ],
  scenario([
    mem(),
    msg(user("hello"), "m1"),
    msg(assistant("hi"), "m2"),
    op("appendLabelChange", { targetId: ref("m1"), label: "important" }),
    op("appendLabelChange", { targetId: ref("m2"), label: "also-important" }),
    op("appendModelChange", { provider: "anthropic", modelId: "claude-test" }),
    msg(user("followup"), "m3"),
    op("appendLabelChange", { targetId: ref("m3"), label: "third" }),
    op("branch", { id: ref("m1") }),
    op("appendLabelChange", { targetId: ref("m1"), label: "set-on-other-branch" }),
    op("branch", { id: ref("m3") }),
    snap(),
    op("createBranchedSession", { leafId: ref("m3") }),
    snap(),
    mem("b"),
    msg(user("hello"), "b1", "b"),
    msg(assistant("hi"), "b2", "b"),
    msg(user("followup"), "b3", "b"),
    op("appendLabelChange", { targetId: ref("b1"), label: "first" }, "b"),
    op("appendLabelChange", { targetId: ref("b2"), label: "second" }, "b"),
    op("appendLabelChange", { targetId: ref("b3"), label: "third" }, "b"),
    op("createBranchedSession", { leafId: ref("b2") }, "b"),
    snap("b"),
  ]),
);
add(
  "regression/8989-fork-compaction-label-boundary",
  [
    "suite/regressions/8989-fork-compaction-label-boundary.test.ts: preserves compaction context when a fork removes the boundary label",
  ],
  scenario([
    mem(),
    msg(user("old"), "old"),
    op("appendLabelChange", { targetId: ref("old"), label: "checkpoint", ref: "label" }),
    msg(user("kept"), "kept"),
    op("appendCompaction", {
      summary: "summary",
      firstKeptEntryId: ref("label"),
      tokensBefore: 100,
      ref: "compaction",
    }),
    msg(user("after"), "after"),
    snap(),
    op("createBranchedSession", { leafId: ref("after") }),
    snap(),
  ]),
);
add(
  "labels/trailing-label-and-self-kept-compaction",
  [],
  scenario([
    mem(),
    msg(user("a"), "a"),
    op("appendCompaction", { summary: "retain none", tokensBefore: 5, ref: "c1" }),
    msg(user("b"), "b"),
    op("appendLabelChange", { targetId: ref("a"), label: "tail-label", ref: "l1" }),
    op("appendLabelChange", { targetId: ref("b"), label: "tail-label-2" }),
    op("createBranchedSession", { leafId: ref("l1") }),
    snap(),
  ]),
);

// session-manager/file-operations.test.ts — session directory selection and lazy creation
const FO = "session-manager/file-operations.test.ts";
add(
  "session-dir/default-per-open-cwd",
  [
    `${FO}: creates new sessions in the default directory of the cwd a session is opened with`,
    `${FO}: creates the session directory only when the first session file is written`,
  ],
  scenario([
    op("mkdir", { path: "$ROOT/project-a" }),
    op("mkdir", { path: "$ROOT/project-b" }),
    { op: "create", as: "s", cwd: "$ROOT/project-a" },
    op("getSessionDir", {}, "s"),
    op("usesDefaultSessionDir", {}, "s"),
    op("getCustomSessionDir", {}, "s"),
    op("exists", { path: "$ROOT/agent/sessions/--$ENCODED_ROOT-project-a--" }),
    msg(user("from a"), undefined, "s"),
    op("exists", { path: "$ROOT/agent/sessions/--$ENCODED_ROOT-project-a--" }),
    { op: "open", as: "r", path: { $file: "s" }, cwd: "$ROOT/project-b" },
    op("getSessionDir", {}, "r"),
    op("usesDefaultSessionDir", {}, "r"),
    op("getCustomSessionDir", {}, "r"),
    op("newSession", {}, "r"),
    op("exists", { path: "$ROOT/agent/sessions/--$ENCODED_ROOT-project-b--" }),
    msg(user("new"), undefined, "r"),
    op("exists", { path: "$ROOT/agent/sessions/--$ENCODED_ROOT-project-b--" }),
  ]),
);
add(
  "session-dir/custom-kept",
  [`${FO}: keeps a custom session directory`],
  scenario([
    op("mkdir", { path: "$ROOT/project-a" }),
    op("mkdir", { path: "$ROOT/project-b" }),
    { op: "create", as: "s", cwd: "$ROOT/project-a", sessionDir: "$ROOT/custom" },
    msg(user("from a"), undefined, "s"),
    {
      op: "open",
      as: "r",
      path: { $file: "s" },
      sessionDir: "$ROOT/custom",
      cwd: "$ROOT/project-b",
    },
    op("getSessionDir", {}, "r"),
    op("getCustomSessionDir", {}, "r"),
    op("usesDefaultSessionDir", {}, "r"),
  ]),
);
add(
  "session-dir/explicit-default-is-default",
  [`${FO}: treats the cwd's default directory passed as session directory as default storage`],
  scenario([
    op("mkdir", { path: "$ROOT/project-a" }),
    {
      op: "create",
      as: "s",
      cwd: "$ROOT/project-a",
      sessionDir: "$ROOT/agent/sessions/--$ENCODED_ROOT-project-a--",
    },
    op("getSessionDir", {}, "s"),
    op("usesDefaultSessionDir", {}, "s"),
    op("getCustomSessionDir", {}, "s"),
  ]),
);

// load-entries.test.ts (inMemory with preloaded entries)
const LE = "session-manager/load-entries.test.ts";
add(
  "load-entries/preloaded",
  [
    `${LE}: adopts entries verbatim`,
    `${LE}: keeps the loaded leaf so appends continue the conversation`,
    `${LE}: never mints an id that collides with a loaded entry`,
    `${LE}: rebuilds the branch structure rather than a flat chain`,
    `${LE}: rebuilds labels`,
    `${LE}: resolves a compaction against the entry it was written against`,
    `${LE}: creates a header from the options when the entries carry none`,
    `${LE}: generates a session id when the options carry none`,
    `${LE}: stays off the filesystem`,
    `${LE}: starts an empty session when the entries are empty`,
    `${LE}: takes the session identity from a header among the entries`,
    `${LE}: adopts headerless entries as current-version without migrating them`,
  ],
  scenario([
    { op: "inMemory", as: "src", cwd: "/project" },
    msg(user("hello"), "h1", "src"),
    op("appendModelChange", { provider: "anthropic", modelId: "claude-opus-4-5" }, "src"),
    msg(user("abandoned"), undefined, "src"),
    op("branch", { id: ref("h1") }, "src"),
    msg(user("kept"), "kept", "src"),
    op("appendLabelChange", { targetId: ref("h1"), label: "checkpoint" }, "src"),
    op(
      "appendCompaction",
      { summary: "summary so far", firstKeptEntryId: ref("kept"), tokensBefore: 1000 },
      "src",
    ),
    { op: "inMemory", as: "s", cwd: "/project", entries: { $entries: "src" } },
    snap(),
    msg(user("continued")),
    snap(),
    {
      op: "inMemory",
      as: "named",
      cwd: "/project",
      options: { id: "restored-session" },
      entries: { $entries: "src" },
    },
    snap("named"),
    { op: "inMemory", as: "empty", cwd: "/project", options: { id: "empty-session" }, entries: [] },
    snap("empty"),
    {
      op: "inMemory",
      as: "withHeader",
      cwd: "/project",
      options: { id: "ignored" },
      entries: [
        {
          type: "session",
          version: 3,
          id: "stored-session",
          timestamp: "2026-01-01T00:00:00Z",
          cwd: "/stored",
        },
        {
          type: "message",
          id: "abc12345",
          parentId: null,
          timestamp: "2026-01-01T00:00:01Z",
          message: { role: "user", content: "hello", timestamp: 1 },
        },
      ],
    },
    snap("withHeader"),
    {
      op: "inMemory",
      as: "headerless",
      cwd: "/project",
      entries: [
        {
          type: "message",
          id: "abc12345",
          parentId: null,
          timestamp: "2026-01-01T00:00:01Z",
          message: { role: "hookMessage", content: "from a hook", timestamp: 1 },
        },
      ],
    },
    snap("headerless"),
  ]),
);
add(
  "load-entries/collision",
  [`${LE}: never mints an id that collides with a loaded entry`],
  scenario(
    [
      {
        op: "inMemory",
        as: "s",
        cwd: "/project",
        options: { id: "collide" },
        entries: [
          {
            type: "message",
            id: "aaaaaaaa",
            parentId: null,
            timestamp: "2026-01-01T00:00:01Z",
            message: { role: "user", content: "x", timestamp: 1 },
          },
        ],
      },
      msg(user("continued")),
      msg(user("fallback to full uuid")),
      snap(),
    ],
    [
      "aaaaaaaa-1111-4111-8111-111111111111",
      "bbbbbbbb-1111-4111-8111-111111111111",
      ...Array.from({ length: 100 }, () => "bbbbbbbb-2222-4222-8222-222222222222"),
      "cccccccc-3333-4333-8333-333333333333",
    ],
  ),
);
add(
  "load-entries/older-header-rejected",
  [
    `${LE}: migrates entries restored with an older header`,
    "session-manager/migration.test.ts: should add id/parentId to v1 entries",
    "session-manager/migration.test.ts: should be idempotent (skip already migrated)",
  ],
  scenario([
    {
      op: "inMemory",
      as: "v2",
      cwd: "/project",
      deviation: "no-migrations",
      entries: [
        {
          type: "session",
          version: 2,
          id: "v2-session",
          timestamp: "2026-01-01T00:00:00Z",
          cwd: "/project",
        },
        {
          type: "message",
          id: "abc12345",
          parentId: null,
          timestamp: "2026-01-01T00:00:01Z",
          message: { role: "hookMessage", content: "from a hook", timestamp: 1 },
        },
      ],
    },
    {
      op: "writeFile",
      path: "$ROOT/v1.jsonl",
      content: [
        line({
          type: "session",
          id: "sess-1",
          timestamp: "2025-01-01T00:00:00Z",
          cwd: "$ROOT/project",
        }),
        line({
          type: "message",
          timestamp: "2025-01-01T00:00:01Z",
          message: { role: "user", content: "hi", timestamp: 1 },
        }),
      ],
    },
    {
      op: "open",
      as: "v1",
      path: "$ROOT/v1.jsonl",
      sessionDir: "$ROOT/sessions",
      deviation: "no-migrations",
    },
    {
      op: "writeFile",
      path: "$ROOT/v2.jsonl",
      content: [
        line({
          type: "session",
          version: 2,
          id: "sess-2",
          timestamp: "2025-01-01T00:00:00Z",
          cwd: "$ROOT/project",
        }),
        line(fileUser("abc12345", null, "hi")),
      ],
    },
    {
      op: "open",
      as: "v2f",
      path: "$ROOT/v2.jsonl",
      sessionDir: "$ROOT/sessions",
      deviation: "no-migrations",
    },
    {
      op: "forkFrom",
      as: "f",
      source: "$ROOT/v2.jsonl",
      targetCwd: "$ROOT/other",
      sessionDir: "$ROOT/sessions",
      deviation: "no-migrations",
    },
    // Upstream rewrote the file as version 3 when it migrated it; ovo leaves it untouched.
    { op: "readFile", path: "$ROOT/v2.jsonl", deviation: "no-migrations" },
  ]),
);

// custom-session-id.test.ts
const CS = "session-manager/custom-session-id.test.ts";
add(
  "custom-session-id/in-memory",
  [
    `${CS}: uses the provided id instead of generating one`,
    `${CS}: uses the provided id when creating an in-memory session`,
    `${CS}: allows alphanumeric session ids with interior punctuation`,
    `${CS}: rejects invalid custom session ids`,
    `${CS}: generates a UUIDv7 id when no id is provided`,
    `${CS}: generates a UUIDv7 id when options is provided without id`,
    `${CS}: includes the custom id in the session header`,
    `${CS}: generates a UUIDv7 id when constructed without an explicit id`,
  ],
  scenario([
    mem(),
    snap(),
    op("newSession", { options: { id: "my-custom-id" } }),
    snap(),
    { op: "inMemory", as: "m", cwd: "/project", options: { id: "memory-session-id" } },
    snap("m"),
    op("newSession", { options: { id: "abc-123_def.456" } }),
    op("newSession", { options: { id: "A" } }),
    ...[
      "",
      "-abc",
      "abc-",
      "_abc",
      "abc_",
      ".abc",
      "abc.",
      "abc/def",
      String.raw`abc\def`,
      "abc def",
      "é",
    ].map((id): Step => op("newSession", { options: { id } })),
    op("newSession", { options: { parentSession: "parent.jsonl" } }),
    snap(),
    op("newSession"),
    snap(),
    { op: "inMemory", as: "bad", cwd: "/project", options: { id: "bad id" } },
  ]),
);
add(
  "custom-session-id/persisted-and-fork",
  [
    `${CS}: uses the provided id when creating a persisted session`,
    `${CS}: generates a UUIDv7 id when forking from another session file`,
    `${CS}: uses the provided id when forking from another session file`,
    "session-manager/custom-session-id.test.ts: copies all entries unchanged into the forked session",
  ],
  scenario([
    {
      op: "create",
      as: "c",
      cwd: "$ROOT/project",
      sessionDir: "$ROOT/project",
      options: { id: "created-session-id" },
    },
    snap("c"),
    {
      op: "create",
      as: "bad",
      cwd: "$ROOT/project",
      sessionDir: "$ROOT/project",
      options: { id: "bad/id" },
    },
    {
      op: "writeFile",
      path: "$ROOT/source.jsonl",
      content: [
        line(header({ id: "legacy-session-id" })),
        line({
          type: "message",
          id: "entry-1",
          parentId: null,
          timestamp: "2026-01-01T00:00:01.000Z",
          message: {
            ...assistant("hello"),
            api: "openai-responses",
            provider: "openai",
            model: "gpt-5.4",
          },
        }),
      ],
    },
    {
      op: "forkFrom",
      as: "f1",
      source: "$ROOT/source.jsonl",
      targetCwd: "$ROOT/project",
      sessionDir: "$ROOT/project",
    },
    snap("f1"),
    {
      op: "forkFrom",
      as: "f2",
      source: "$ROOT/source.jsonl",
      targetCwd: "$ROOT/project",
      sessionDir: "$ROOT/project",
      options: { id: "forked-session-id" },
    },
    snap("f2"),
    {
      op: "forkFrom",
      as: "f3",
      source: "$ROOT/source.jsonl",
      targetCwd: "$ROOT/project",
      sessionDir: "$ROOT/project",
      options: { id: "bad id" },
    },
    {
      op: "writeFile",
      path: "$ROOT/fifty.jsonl",
      content: [
        line(header({ id: "source-id" })),
        ...Array.from({ length: 50 }, (_, i) =>
          line({
            type: "message",
            id: `e${i}`,
            parentId: i === 0 ? null : `e${i - 1}`,
            timestamp: "2026-01-01T00:00:01.000Z",
            message: { role: "user", content: `message ${i}`, timestamp: 0 },
          }),
        ),
      ],
    },
    {
      op: "forkFrom",
      as: "f4",
      source: "$ROOT/fifty.jsonl",
      targetCwd: "$ROOT/project",
      sessionDir: "$ROOT/sessions",
    },
    snap("f4"),
    {
      op: "forkFrom",
      as: "f5",
      source: "$ROOT/missing.jsonl",
      targetCwd: "$ROOT/project",
      sessionDir: "$ROOT/sessions",
    },
  ]),
);

// file-operations.test.ts
const validHeaderLine = line({
  type: "session",
  version: 3,
  id: "abc",
  timestamp: "2025-01-01T00:00:00Z",
  cwd: "$ROOT/project",
});
const validEntryLine = line({
  type: "message",
  id: "1",
  parentId: null,
  timestamp: "2025-01-01T00:00:01Z",
  message: { role: "user", content: "hi", timestamp: 1 },
});
add(
  "file-operations/load",
  [
    `${FO}: returns empty array for non-existent file`,
    `${FO}: returns empty array for empty file`,
    `${FO}: returns empty array for file without valid session header`,
    `${FO}: returns empty array for malformed JSON`,
    `${FO}: loads valid session file`,
    `${FO}: skips malformed lines but keeps valid ones`,
    `${FO}: adds a newline after an unterminated valid record`,
    `${FO}: adds a newline after an unterminated malformed final fragment`,
    `${FO}: does not modify an unterminated non-session file`,
    `${FO}: truncates and rewrites empty file with valid header`,
    `${FO}: throws and preserves non-empty file without valid header`,
    `${FO}: throws and preserves non-session JSONL files`,
    `${FO}: preserves explicit session file path when recovering from corrupted file`,
    `${FO}: subsequent loads of initialized empty file work correctly`,
    "session-file-invalid.test.ts: prints a friendly error and preserves non-session file content",
  ],
  scenario([
    {
      op: "open",
      as: "missing",
      path: "$ROOT/sessions/missing.jsonl",
      sessionDir: "$ROOT/sessions",
      cwd: "$ROOT/project",
    },
    snap("missing"),
    { op: "exists", path: "$ROOT/sessions/missing.jsonl" },
    msg(user("creates it"), undefined, "missing"),
    { op: "readFile", path: "$ROOT/sessions/missing.jsonl" },
    { op: "writeFile", path: "$ROOT/empty.jsonl", content: "" },
    {
      op: "open",
      as: "empty",
      path: "$ROOT/empty.jsonl",
      sessionDir: "$ROOT/sessions",
      cwd: "$ROOT/project",
    },
    snap("empty"),
    { op: "open", as: "empty2", path: "$ROOT/empty.jsonl", sessionDir: "$ROOT/sessions" },
    snap("empty2"),
    { op: "writeFile", path: "$ROOT/no-header.jsonl", content: '{"type":"message","id":"1"}\n' },
    { op: "open", as: "x1", path: "$ROOT/no-header.jsonl", sessionDir: "$ROOT/sessions" },
    { op: "readFile", path: "$ROOT/no-header.jsonl" },
    { op: "writeFile", path: "$ROOT/malformed.jsonl", content: "not json\n" },
    { op: "open", as: "x2", path: "$ROOT/malformed.jsonl", sessionDir: "$ROOT/sessions" },
    {
      op: "writeFile",
      path: "$ROOT/not-a-session.log",
      content: '{"type":"event","data":"not a session"}\n',
    },
    { op: "open", as: "x3", path: "$ROOT/not-a-session.log", sessionDir: "$ROOT/sessions" },
    { op: "readFile", path: "$ROOT/not-a-session.log" },
    {
      op: "writeFile",
      path: "$ROOT/orphan.jsonl",
      content:
        '{"type":"message","id":"abc","parentId":"orphaned","timestamp":"2025-01-01T00:00:00Z","message":{"role":"assistant","content":"test"}}\n',
    },
    { op: "open", as: "x4", path: "$ROOT/orphan.jsonl", sessionDir: "$ROOT/sessions" },
    { op: "writeFile", path: "$ROOT/valid.jsonl", content: [validHeaderLine, validEntryLine] },
    { op: "open", as: "valid", path: "$ROOT/valid.jsonl", sessionDir: "$ROOT/sessions" },
    snap("valid"),
    {
      op: "writeFile",
      path: "$ROOT/mixed.jsonl",
      content: [
        validHeaderLine,
        "not valid json\n",
        "\n",
        "   \n",
        "null\n",
        "0\n",
        validEntryLine,
      ],
    },
    { op: "open", as: "mixed", path: "$ROOT/mixed.jsonl", sessionDir: "$ROOT/sessions" },
    snap("mixed"),
    {
      op: "writeFile",
      path: "$ROOT/unterminated.jsonl",
      content: [validHeaderLine, validEntryLine.trimEnd()],
    },
    { op: "open", as: "u1", path: "$ROOT/unterminated.jsonl", sessionDir: "$ROOT/sessions" },
    { op: "readFile", path: "$ROOT/unterminated.jsonl" },
    msg(assistant("appended after repair"), undefined, "u1"),
    { op: "readFile", path: "$ROOT/unterminated.jsonl" },
    {
      op: "writeFile",
      path: "$ROOT/malformed-tail.jsonl",
      content: [validHeaderLine, '{"type":"message"'],
    },
    { op: "open", as: "u2", path: "$ROOT/malformed-tail.jsonl", sessionDir: "$ROOT/sessions" },
    { op: "readFile", path: "$ROOT/malformed-tail.jsonl" },
    snap("u2"),
    {
      op: "writeFile",
      path: "$ROOT/invalid-unterminated.jsonl",
      content: '{"type":"message","id":"1"}',
    },
    {
      op: "open",
      as: "x5",
      path: "$ROOT/invalid-unterminated.jsonl",
      sessionDir: "$ROOT/sessions",
    },
    { op: "readFile", path: "$ROOT/invalid-unterminated.jsonl" },
    {
      op: "writeFile",
      path: "$ROOT/crlf.jsonl",
      content: [validHeaderLine.replace("\n", "\r\n"), validEntryLine.replace("\n", "\r\n")],
    },
    { op: "open", as: "crlf", path: "$ROOT/crlf.jsonl", sessionDir: "$ROOT/sessions" },
    snap("crlf"),
    { op: "writeFile", path: "$ROOT/truthy-first.jsonl", content: ["5\n", validHeaderLine] },
    { op: "open", as: "x6", path: "$ROOT/truthy-first.jsonl", sessionDir: "$ROOT/sessions" },
    {
      op: "writeFile",
      path: "$ROOT/bom.jsonl",
      content: ["\uFEFF", validHeaderLine, validEntryLine],
    },
    { op: "open", as: "bom", path: "$ROOT/bom.jsonl", sessionDir: "$ROOT/sessions" },
  ]),
);
add(
  "file-operations/header-scan",
  [
    `${FO}: reads cwd from a session with leading blank lines`,
    `${FO}: reads cwd from a session with leading malformed lines`,
    `${FO}: reads cwd from a session with a multi-buffer header`,
    `${FO}: opens compatible sessions beyond the discovery scan limit`,
  ],
  scenario([
    {
      op: "writeFile",
      path: "$ROOT/h1.jsonl",
      content: ["\n  \n", line(header({ id: "leading-blank", cwd: "$ROOT/stored-project" }))],
    },
    { op: "open", as: "h1", path: "$ROOT/h1.jsonl", sessionDir: "$ROOT/sessions" },
    snap("h1"),
    {
      op: "writeFile",
      path: "$ROOT/h2.jsonl",
      content: [
        "not json\n{broken json\n",
        line(header({ id: "leading-malformed", cwd: "$ROOT/stored-project" })),
      ],
    },
    { op: "open", as: "h2", path: "$ROOT/h2.jsonl", sessionDir: "$ROOT/sessions" },
    snap("h2"),
    {
      op: "writeFile",
      path: "$ROOT/h3.jsonl",
      content: [line(header({ id: "a".repeat(8192), cwd: "$ROOT/stored-project" }))],
    },
    { op: "open", as: "h3", path: "$ROOT/h3.jsonl", sessionDir: "$ROOT/sessions" },
    op("identity", {}, "h3"),
    {
      op: "writeFile",
      path: "$ROOT/large-header.jsonl",
      content: [
        '{"type":"session","version":3,"id":"',
        { $repeat: "a", count: 1048577 },
        '","timestamp":"2026-01-01T00:00:00.000Z","cwd":"$ROOT/stored-project"}\n',
      ],
    },
    { op: "open", as: "lh", path: "$ROOT/large-header.jsonl", sessionDir: "$ROOT/sessions" },
    op("identity", {}, "lh"),
    {
      op: "open",
      as: "lh2",
      path: "$ROOT/large-header.jsonl",
      sessionDir: "$ROOT/sessions",
      cwd: "$ROOT/override-project",
    },
    op("identity", {}, "lh2"),
    { op: "findById", cwd: "$ROOT/stored-project", id: "large-prefix", sessionDir: "$ROOT" },
    {
      op: "writeFile",
      path: "$ROOT/large-prefix.jsonl",
      content: [
        { $repeat: "x", count: 1048577 },
        "\n",
        line(header({ id: "large-prefix", cwd: "$ROOT/stored-project" })),
      ],
    },
    { op: "open", as: "lp", path: "$ROOT/large-prefix.jsonl", sessionDir: "$ROOT/sessions" },
    op("identity", {}, "lp"),
    {
      op: "open",
      as: "lp2",
      path: "$ROOT/large-prefix.jsonl",
      sessionDir: "$ROOT/sessions",
      cwd: "$ROOT/override-project",
    },
    op("identity", {}, "lp2"),
    { op: "findById", cwd: "$ROOT/stored-project", id: "large-prefix", sessionDir: "$ROOT" },
    { op: "findById", cwd: "$ROOT/stored-project", id: "leading-blank", sessionDir: "$ROOT" },
  ]),
);
add(
  "file-operations/most-recent",
  [
    `${FO}: returns null for empty directory`,
    `${FO}: returns null for non-existent directory`,
    `${FO}: ignores non-jsonl files`,
    `${FO}: ignores jsonl files without valid session header`,
    `${FO}: returns single valid session file`,
    `${FO}: returns most recently modified session`,
    `${FO}: skips invalid files and returns valid one`,
    `${FO}: skips oversized corrupt files and returns a valid session`,
    `${FO}: filters most recent session by cwd`,
  ],
  scenario([
    { op: "mkdir", path: "$ROOT/d0" },
    { op: "continueRecent", as: "c0", cwd: "$ROOT/project", sessionDir: "$ROOT/d0" },
    snap("c0"),
    { op: "continueRecent", as: "c1", cwd: "$ROOT/project", sessionDir: "$ROOT/nonexistent" },
    snap("c1"),
    { op: "writeFile", path: "$ROOT/d2/file.txt", content: "hello" },
    { op: "writeFile", path: "$ROOT/d2/file.json", content: "{}" },
    { op: "writeFile", path: "$ROOT/d2/invalid.jsonl", content: '{"type":"message"}\n' },
    { op: "continueRecent", as: "c2", cwd: "$ROOT/project", sessionDir: "$ROOT/d2" },
    snap("c2"),
    {
      op: "writeFile",
      path: "$ROOT/d3/older.jsonl",
      content: line({
        type: "session",
        version: 3,
        id: "old",
        timestamp: "2025-01-01T00:00:00Z",
        cwd: "$ROOT/project",
      }),
    },
    { op: "utimes", path: "$ROOT/d3/older.jsonl", ms: 1_700_000_000_000 },
    { op: "continueRecent", as: "c3", cwd: "$ROOT/project", sessionDir: "$ROOT/d3" },
    snap("c3"),
    {
      op: "writeFile",
      path: "$ROOT/d3/newer.jsonl",
      content: line({
        type: "session",
        version: 3,
        id: "new",
        timestamp: "2025-01-01T00:00:00Z",
        cwd: "$ROOT/project",
      }),
    },
    { op: "utimes", path: "$ROOT/d3/newer.jsonl", ms: 1_700_000_100_000 },
    { op: "writeFile", path: "$ROOT/d3/zinvalid.jsonl", content: '{"type":"not-session"}\n' },
    { op: "utimes", path: "$ROOT/d3/zinvalid.jsonl", ms: 1_700_000_200_000 },
    {
      op: "writeFile",
      path: "$ROOT/d3/oversized.jsonl",
      content: [{ $repeat: "x", count: 1048577 }],
    },
    { op: "utimes", path: "$ROOT/d3/oversized.jsonl", ms: 1_700_000_300_000 },
    { op: "continueRecent", as: "c4", cwd: "$ROOT/project", sessionDir: "$ROOT/d3" },
    snap("c4"),
    {
      op: "writeFile",
      path: "$ROOT/d5/a.jsonl",
      content: line({
        type: "session",
        version: 3,
        id: "a",
        timestamp: "2025-01-01T00:00:00Z",
        cwd: "$ROOT/project-a",
      }),
    },
    { op: "utimes", path: "$ROOT/d5/a.jsonl", ms: 1_700_000_000_000 },
    {
      op: "writeFile",
      path: "$ROOT/d5/b.jsonl",
      content: line({
        type: "session",
        version: 3,
        id: "b",
        timestamp: "2025-01-01T00:00:00Z",
        cwd: "$ROOT/project-b",
      }),
    },
    { op: "utimes", path: "$ROOT/d5/b.jsonl", ms: 1_700_000_100_000 },
    { op: "continueRecent", as: "ca", cwd: "$ROOT/project-a", sessionDir: "$ROOT/d5" },
    snap("ca"),
    { op: "continueRecent", as: "cb", cwd: "$ROOT/project-b", sessionDir: "$ROOT/d5" },
    snap("cb"),
    { op: "continueRecent", as: "cdef", cwd: "$ROOT/project-a" },
    snap("cdef"),
  ]),
);
add(
  "file-operations/custom-flat-directory",
  [`${FO}: scopes current-folder APIs by cwd while listing all flat sessions`],
  scenario([
    { op: "create", as: "a", cwd: "$ROOT/project-a", sessionDir: "$ROOT/flat" },
    msg(user("from A", 1_700_000_000_000), undefined, "a"),
    msg(assistant("reply to from A", {}, 1_700_000_001_000), undefined, "a"),
    { op: "utimes", path: { $file: "a" }, ms: 1_700_000_000_000 },
    { op: "create", as: "b", cwd: "$ROOT/project-b", sessionDir: "$ROOT/flat" },
    msg(user("from B", 1_700_000_010_000), undefined, "b"),
    msg(assistant("reply to from B", {}, 1_700_000_011_000), undefined, "b"),
    { op: "utimes", path: { $file: "b" }, ms: 1_700_000_100_000 },
    { op: "list", cwd: "$ROOT/project-a", sessionDir: "$ROOT/flat" },
    { op: "listAll", sessionDir: "$ROOT/flat" },
    { op: "continueRecent", as: "ca", cwd: "$ROOT/project-a", sessionDir: "$ROOT/flat" },
    snap("ca"),
  ]),
);
add(
  "file-operations/session-file-creation",
  [
    `${FO}: does not create a file for a session with only setup entries`,
    `${FO}: creates the file when the first user message is appended`,
    `${FO}: appends later entries to the file without rewriting earlier ones`,
    `${FO}: does not keep an entry in memory when writing it fails`,
    `${FO}: does not keep an entry in memory when creating the file fails`,
  ],
  scenario([
    { op: "create", as: "s", cwd: "$ROOT/project", sessionDir: "$ROOT/sessions" },
    op("appendModelChange", { provider: "anthropic", modelId: "claude-sonnet-4-5" }),
    op("appendThinkingLevelChange", { thinkingLevel: "off" }),
    op("appendMessage", {
      message: system({ sections: { preamble: "You are a test." }, toolsAdded: [tool("read")] }),
    }),
    snap(),
    msg(user("first question")),
    snap(),
    op("appendCustomEntry", { customType: "preset-state", data: { name: "plan" } }),
    msg(assistant("first answer")),
    snap(),
    { op: "open", as: "re", path: { $file: "s" }, sessionDir: "$ROOT/sessions" },
    snap("re"),
    { op: "create", as: "w", cwd: "$ROOT/project", sessionDir: "$ROOT/sessions" },
    msg(user("first question"), "first", "w"),
    { op: "chmod", path: { $file: "w" }, mode: 0o444 },
    msg(assistant("lost answer"), undefined, "w"),
    snap("w"),
    { op: "chmod", path: { $file: "w" }, mode: 0o644 },
    msg(assistant("second answer"), undefined, "w"),
    snap("w"),
    { op: "mkdir", path: "$ROOT/locked" },
    { op: "create", as: "l", cwd: "$ROOT/project", sessionDir: "$ROOT/locked" },
    op("appendModelChange", { provider: "anthropic", modelId: "claude-sonnet-4-5" }, "l"),
    { op: "chmod", path: "$ROOT/locked", mode: 0o555 },
    msg(user("first question"), undefined, "l"),
    { op: "chmod", path: "$ROOT/locked", mode: 0o755 },
    snap("l"),
    msg(user("second question"), undefined, "l"),
    snap("l"),
  ]),
);

// session-context-edit.test.ts — projection parts (compaction preparation is out of scope).
const CE = "session-context-edit.test.ts";
add(
  "context-edit/projection",
  [
    `${CE}: omits a target only from model projection`,
    `${CE}: replaces only content and lets the latest edit win`,
    `${CE}: normalizes string replacements for array-only assistant and tool-result roles`,
    `${CE}: keeps edits branch-relative`,
    `${CE}: uses a self-referencing compaction to retain no preceding entries`,
    `${CE}: applies post-compaction edits to retained pre-compaction entries`,
    `${CE}: uses only the newest summary when a repeated compaction retains entries before the older compaction`,
    `${CE}: supports repeated retain-none compactions`,
  ],
  scenario([
    mem(),
    msg(user("request"), "req"),
    msg(assistant("partial"), "asst"),
    msg(toolResult("raw output", { details: { path: "large.txt" } }), "res"),
    op("appendContextEdit", { targetId: ref("asst"), replacement: null }),
    op("appendContextEdit", { targetId: ref("res"), replacement: null }),
    snap(),
    op("appendContextEdit", {
      targetId: ref("asst"),
      replacement: { content: [{ type: "text", text: "first" }] },
    }),
    op("appendContextEdit", { targetId: ref("asst"), replacement: null }),
    op("appendContextEdit", {
      targetId: ref("asst"),
      replacement: { content: [{ type: "text", text: "restored" }] },
    }),
    op("appendContextEdit", {
      targetId: ref("res"),
      replacement: { content: "result replacement" },
    }),
    op("appendContextEdit", {
      targetId: ref("asst"),
      replacement: { content: "assistant replacement" },
    }),
    op("appendContextEdit", { targetId: ref("req"), replacement: { content: "edited" } }),
    snap(),
    op("appendContextEdit", { targetId: "missing", replacement: null }),
    op("appendThinkingLevelChange", { thinkingLevel: "high", ref: "think" }),
    op("appendContextEdit", { targetId: ref("think"), replacement: null }),
    op("appendContextEdit", { targetId: ref("req"), replacement: { content: 42 } }),
    op("appendContextEdit", { targetId: ref("req"), replacement: { other: "x" } }),
    op("branch", { id: ref("req") }),
    snap(),
    op("appendContextEdit", { targetId: ref("asst"), replacement: null }),
    mem("c"),
    msg(user("discarded"), undefined, "c"),
    op("appendCompaction", { summary: "exact handoff", tokensBefore: 100 }, "c"),
    msg(user("after"), undefined, "c"),
    snap("c"),
    mem("r"),
    msg(user("summarized"), undefined, "r"),
    msg(user("original retained"), "retained", "r"),
    op(
      "appendCompaction",
      { summary: "summary", firstKeptEntryId: ref("retained"), tokensBefore: 100 },
      "r",
    ),
    op(
      "appendContextEdit",
      { targetId: ref("retained"), replacement: { content: "edited retained" } },
      "r",
    ),
    snap("r"),
    mem("rr"),
    msg(user("summarized first"), undefined, "rr"),
    msg(user("retained"), "kept2", "rr"),
    op(
      "appendCompaction",
      { summary: "first summary", firstKeptEntryId: ref("kept2"), tokensBefore: 100 },
      "rr",
    ),
    msg(assistant("after first compaction"), undefined, "rr"),
    op(
      "appendCompaction",
      { summary: "second summary", firstKeptEntryId: ref("kept2"), tokensBefore: 80 },
      "rr",
    ),
    msg(user("new tail"), undefined, "rr"),
    snap("rr"),
    mem("n"),
    msg(user("discarded"), undefined, "n"),
    op("appendCompaction", { summary: "first handoff", tokensBefore: 100 }, "n"),
    msg(user("also discarded"), undefined, "n"),
    op("appendCompaction", { summary: "second handoff", tokensBefore: 50 }, "n"),
    snap("n"),
  ]),
);
add(
  "context-edit/custom-message-and-imported",
  [
    `${CE}: normalizes imported string replacements while projecting array-only roles`,
    `${CE}: does not treat an omitted custom message as a recovery attempt`,
  ],
  scenario([
    mem(),
    op("appendCustomMessageEntry", {
      customType: "temporary",
      content: "temporary context",
      display: false,
      ref: "cm",
    }),
    op("appendCustomMessageEntry", {
      customType: "blocks",
      content: [{ type: "text", text: "block" }],
      display: true,
      details: { k: 1 },
      ref: "cm2",
    }),
    op("appendContextEdit", { targetId: ref("cm"), replacement: null }),
    op("appendContextEdit", {
      targetId: ref("cm2"),
      replacement: { content: "custom replacement" },
    }),
    snap(),
    {
      op: "writeFile",
      path: "$ROOT/imported.jsonl",
      content: [
        line(header()),
        line({
          type: "message",
          id: "a1",
          parentId: null,
          timestamp: "2026-01-01T00:00:01.000Z",
          message: assistant("original"),
        }),
        line({
          type: "context_edit",
          id: "e1",
          parentId: "a1",
          timestamp: "2026-01-01T00:00:02.000Z",
          targetId: "a1",
          replacement: { content: "imported replacement" },
        }),
        line({
          type: "message",
          id: "t1",
          parentId: "e1",
          timestamp: "2026-01-01T00:00:03.000Z",
          message: toolResult("tool"),
        }),
        line({
          type: "context_edit",
          id: "e2",
          parentId: "t1",
          timestamp: "2026-01-01T00:00:04.000Z",
          targetId: "t1",
          replacement: { content: [{ type: "text", text: "blocks stay" }] },
        }),
        line({
          type: "message",
          id: "u1",
          parentId: "e2",
          timestamp: "2026-01-01T00:00:05.000Z",
          message: user("u"),
        }),
        line({
          type: "context_edit",
          id: "e3",
          parentId: "u1",
          timestamp: "2026-01-01T00:00:06.000Z",
          targetId: "u1",
          replacement: "not an object",
        }),
        line({
          type: "custom_message",
          customType: "c",
          content: "c",
          display: true,
          id: "c1",
          parentId: "e3",
          timestamp: "2026-01-01T00:00:07.000Z",
        }),
        line({
          type: "context_edit",
          id: "e4",
          parentId: "c1",
          timestamp: "2026-01-01T00:00:08.000Z",
          targetId: "c1",
          replacement: { content: [{ type: "image", data: "AA==", mimeType: "image/png" }] },
        }),
      ],
    },
    { op: "open", as: "imp", path: "$ROOT/imported.jsonl", sessionDir: "$ROOT/sessions" },
    snap("imp"),
  ]),
);

// session-id-readonly.test.ts (findById / fork target), session-info-modified-timestamp, sdk default path.
add(
  "discovery/find-by-id-and-fork-target",
  [
    "session-id-readonly.test.ts: filters exact IDs by cwd in a custom session directory",
    "session-id-readonly.test.ts: reopens an exact ID from a renamed session file",
    "session-id-readonly.test.ts: rejects an existing fork target in process",
  ],
  scenario([
    {
      op: "create",
      as: "foreign",
      cwd: "$ROOT/project-b",
      sessionDir: "$ROOT/sessions",
      options: { id: "foreign-id" },
    },
    msg(user("foreign session"), undefined, "foreign"),
    { op: "findById", cwd: "$ROOT/project-a", id: "foreign-id", sessionDir: "$ROOT/sessions" },
    { op: "findById", cwd: "$ROOT/project-b", id: "foreign-id", sessionDir: "$ROOT/sessions" },
    { op: "findById", cwd: "$ROOT/project-b", id: "foreign", sessionDir: "$ROOT/sessions" },
    {
      op: "writeFile",
      path: "$ROOT/sessions/imported-session.jsonl",
      content: [line(header({ id: "renamed-id", cwd: "$ROOT/project-b" })), validEntryLine],
    },
    { op: "findById", cwd: "$ROOT/project-b", id: "renamed-id", sessionDir: "$ROOT/sessions" },
    { op: "create", as: "src", cwd: "$ROOT/project-a", options: { id: "source-id" } },
    msg(user("source"), undefined, "src"),
    { op: "findById", cwd: "$ROOT/project-a", id: "source-id" },
    {
      op: "forkFrom",
      as: "fork1",
      source: { $file: "src" },
      targetCwd: "$ROOT/project-a",
      options: { id: "existing-id" },
      at: T0 + 60_000,
    },
    {
      op: "forkFrom",
      as: "fork2",
      source: { $file: "src" },
      targetCwd: "$ROOT/project-a",
      options: { id: "existing-id" },
      at: T0 + 60_000,
    },
    snap("fork1"),
  ]),
);
add(
  "list/modified-and-ordering",
  [
    "session-info-modified-timestamp.test.ts: uses last user/assistant message timestamp instead of file mtime",
  ],
  scenario([
    {
      op: "writeFile",
      path: "$ROOT/sessions/a.jsonl",
      content: [
        line(header({ id: "with-messages", timestamp: "1970-01-01T00:00:00.000Z", cwd: "/tmp" })),
      ],
    },
    { op: "open", as: "a", path: "$ROOT/sessions/a.jsonl", sessionDir: "$ROOT/sessions" },
    msg(assistant("hi", {}, 1_700_000_000_000), undefined, "a"),
    msg(assistant("later", {}, 1_700_000_500_000), undefined, "a"),
    { op: "utimes", path: "$ROOT/sessions/a.jsonl", ms: 1_600_000_000_000 },
    {
      op: "writeFile",
      path: "$ROOT/sessions/b.jsonl",
      content: [
        line(
          header({
            id: "header-time",
            timestamp: "2026-01-01T00:00:00.000Z",
            cwd: "/tmp",
            parentSession: "/tmp/parent.jsonl",
          }),
        ),
        line({
          type: "session_info",
          id: "i1",
          parentId: null,
          timestamp: "2026-01-01T00:00:01.000Z",
          name: "  Named  ",
        }),
        line({
          type: "message",
          id: "m1",
          parentId: "i1",
          timestamp: "2026-01-01T00:00:02.000Z",
          message: {
            role: "toolResult",
            toolCallId: "c",
            toolName: "t",
            content: [{ type: "text", text: "tool text" }],
            isError: false,
          },
        }),
        line({
          type: "message",
          id: "m2",
          parentId: "m1",
          timestamp: "2026-01-01T00:00:03.000Z",
          message: {
            role: "user",
            content: [
              { type: "text", text: "first" },
              { type: "image", data: "AA==", mimeType: "image/png" },
              { type: "text", text: "second" },
            ],
          },
        }),
        line({
          type: "message",
          id: "m3",
          parentId: "m2",
          timestamp: "not a date",
          message: { role: "user", content: "" },
        }),
      ],
    },
    { op: "utimes", path: "$ROOT/sessions/b.jsonl", ms: 1_600_000_000_000 },
    {
      op: "writeFile",
      path: "$ROOT/sessions/c.jsonl",
      content: [
        line(header({ id: "mtime-only", timestamp: "garbage", cwd: "/tmp" })),
        line({ type: "session_info", id: "i1", parentId: null, timestamp: "x", name: "first" }),
        line({ type: "session_info", id: "i2", parentId: "i1", timestamp: "x" }),
      ],
    },
    { op: "utimes", path: "$ROOT/sessions/c.jsonl", ms: 1_650_000_000_000 },
    {
      op: "writeFile",
      path: "$ROOT/sessions/d.jsonl",
      content: [
        line(header({ id: "throws", cwd: "/tmp" })),
        line({
          type: "message",
          id: "m1",
          parentId: null,
          timestamp: "2026-01-01T00:00:02.000Z",
          message: { role: "user", content: null },
        }),
      ],
    },
    { op: "writeFile", path: "$ROOT/sessions/e.jsonl", content: '{"type":"other"}\n' },
    {
      op: "writeFile",
      path: "$ROOT/sessions/f.jsonl",
      content: [line(header({ id: "other-cwd", cwd: "/elsewhere" }))],
    },
    { op: "utimes", path: "$ROOT/sessions/f.jsonl", ms: 1_640_000_000_000 },
    { op: "writeFile", path: "$ROOT/sessions/notes.txt", content: "x" },
    { op: "list", cwd: "/tmp", sessionDir: "$ROOT/sessions" },
    { op: "listAll", sessionDir: "$ROOT/sessions" },
  ]),
);
add(
  "list/all-projects-and-symlinks",
  [
    "suite/regressions/7497-session-discovery-symlink.test.ts: discovers a session through a directory link and preserves the alias path",
    "suite/regressions/7497-session-discovery-symlink.test.ts: ignores a broken directory link without hiding valid sessions",
    "suite/regressions/7497-session-discovery-symlink.test.ts: ignores links to files",
  ],
  scenario([
    { op: "listAll" },
    {
      op: "writeFile",
      path: "$ROOT/linked-sessions/linked.jsonl",
      content: [
        line(header({ id: "linked", timestamp: "2026-08-03T00:00:00.000Z", cwd: "$ROOT/project" })),
      ],
    },
    { op: "mkdir", path: "$ROOT/agent/sessions" },
    { op: "symlink", target: "$ROOT/linked-sessions", path: "$ROOT/agent/sessions/--linked--" },
    { op: "listAll" },
    {
      op: "writeFile",
      path: "$ROOT/agent/sessions/--regular--/regular.jsonl",
      content: [
        line(
          header({ id: "regular", timestamp: "2026-08-04T00:00:00.000Z", cwd: "$ROOT/project" }),
        ),
      ],
    },
    { op: "mkdir", path: "$ROOT/removed-sessions" },
    { op: "symlink", target: "$ROOT/removed-sessions", path: "$ROOT/agent/sessions/--broken--" },
    { op: "rm", path: "$ROOT/removed-sessions" },
    { op: "writeFile", path: "$ROOT/not-a-directory", content: "" },
    { op: "symlink", target: "$ROOT/not-a-directory", path: "$ROOT/agent/sessions/--file--" },
    {
      op: "writeFile",
      path: "$ROOT/agent/sessions/stray.jsonl",
      content: [line(header({ id: "stray" }))],
    },
    { op: "listAll" },
    { op: "create", as: "p", cwd: "$ROOT/project" },
    msg(user("hello from project", 1_800_000_000_000), undefined, "p"),
    { op: "list", cwd: "$ROOT/project" },
    { op: "listAll" },
  ]),
);
add(
  "paths/default-session-dir-and-cwd-encoding",
  [
    "sdk-session-manager.test.ts: uses agentDir for the default persisted session path",
    "session-cwd.test.ts: supports overriding the effective cwd when opening a session",
    "session-cwd.test.ts: detects missing session cwd from persisted sessions",
  ],
  scenario([
    ...[
      "$ROOT/project",
      "$ROOT/a b/c",
      "$ROOT/a:b",
      String.raw`$ROOT/a\b`,
      "$ROOT/a-b",
      "$ROOT/a/b",
      "$ROOT/x/../y/./z/",
    ].map((cwd, i): Step => ({ op: "create", as: `p${i}`, cwd, options: { id: `cwd-${i}` } })),
    ...Array.from({ length: 7 }, (_, i): Step => snap(`p${i}`)),
    {
      op: "writeFile",
      path: "$ROOT/elsewhere/session.jsonl",
      content: [line(header({ id: "session-id", cwd: "$ROOT/does-not-exist" }))],
    },
    { op: "open", as: "o1", path: "$ROOT/elsewhere/session.jsonl", sessionDir: "$ROOT/sessions" },
    snap("o1"),
    {
      op: "open",
      as: "o2",
      path: "$ROOT/elsewhere/session.jsonl",
      sessionDir: "$ROOT/sessions",
      cwd: "$ROOT/fallback",
    },
    snap("o2"),
    {
      op: "writeFile",
      path: "$ROOT/elsewhere/no-cwd.jsonl",
      content: [
        line({ type: "session", version: 3, id: "no-cwd", timestamp: "2026-01-01T00:00:00.000Z" }),
      ],
    },
    {
      op: "open",
      as: "o3",
      path: "$ROOT/elsewhere/no-cwd.jsonl",
      sessionDir: "$ROOT/sessions",
      deviation: "missing-cwd",
    },
    {
      op: "open",
      as: "o4",
      path: "$ROOT/elsewhere/no-cwd.jsonl",
      sessionDir: "$ROOT/sessions",
      cwd: "$ROOT/given",
    },
    snap("o4"),
  ]),
);

// Work-order scenarios without a single upstream test.
add(
  "entries/every-type-persisted",
  [],
  scenario([
    {
      op: "create",
      as: "s",
      cwd: "$ROOT/project",
      sessionDir: "$ROOT/sessions",
      options: { id: "every-type", parentSession: "/parent.jsonl" },
    },
    op("appendMessage", {
      message: system({
        content: "Base prompt.",
        sections: {
          preamble: "You are helpful.",
          tools: "<tools/>",
          "2": "integer-like key",
          cwd: "/project",
        },
        toolsAdded: [tool("read"), tool("write")],
      }),
      ref: "sys",
    }),
    op("appendThinkingLevelChange", { thinkingLevel: "medium" }),
    op("appendModelChange", { provider: "openai", modelId: "gpt-4o" }),
    msg(user("hello"), "u1"),
    msg(assistant("hi", { responseId: "resp_1" }), "a1"),
    msg(toolResult("output")),
    msg({
      role: "bashExecution",
      command: "ls",
      output: "a\nb",
      exitCode: 0,
      cancelled: false,
      truncated: false,
      timestamp: 4,
    }),
    msg({
      role: "bashExecution",
      command: "make",
      output: "",
      exitCode: 2,
      cancelled: false,
      truncated: true,
      fullOutputPath: "/tmp/out",
      timestamp: 5,
      excludeFromContext: true,
    }),
    msg({
      role: "custom",
      customType: "note",
      content: "custom role",
      display: true,
      timestamp: 6,
    }),
    msg({ role: "notification", text: "unknown role", timestamp: 7 }),
    op("appendUsage", {
      kind: "cache_warm",
      provider: "anthropic",
      model: "claude-sonnet-4-5",
      usage: usage(0, 0),
      note: "warming",
    }),
    op("appendUsage", {
      kind: "other",
      provider: "anthropic",
      model: "claude-sonnet-4-5",
      usage: usage(5, 0),
      note: "",
    }),
    op("appendCustomEntry", {
      customType: "pi.virtual-model-state",
      data: { provider: "p", modelId: "m", state: null },
    }),
    op("appendCustomEntry", { customType: "null-data", data: null }),
    op("appendCustomMessageEntry", {
      customType: "injected",
      content: "Injected context...",
      display: true,
    }),
    op("appendCustomMessageEntry", {
      customType: "hidden",
      content: [
        { type: "text", text: "hidden" },
        { type: "image", data: "AA==", mimeType: "image/png" },
      ],
      display: false,
      details: { source: "ext" },
    }),
    op("appendSessionInfo", { name: "  Refactor\r\n auth\n\nmodule \r" }),
    op("appendLabelChange", { targetId: ref("u1"), label: "checkpoint-1" }),
    op("appendContextEdit", { targetId: ref("a1"), replacement: { content: "short" } }),
    op("appendCompaction", {
      summary: "User discussed X, Y, Z...",
      firstKeptEntryId: ref("u1"),
      tokensBefore: 50000,
      details: { readFiles: ["a.ts"], modifiedFiles: [] },
      fromHook: true,
      usage: usage4(),
    }),
    op("branchWithSummary", {
      branchFromId: ref("u1"),
      summary: "Branch explored approach A...",
      details: { readFiles: [], modifiedFiles: ["b.ts"] },
      fromHook: false,
    }),
    msg(user("after the branch summary")),
    op("appendSessionInfo", { name: "\n\r" }),
    snap(),
  ]),
);
add(
  "system-message/sections-tools-and-compaction",
  [],
  scenario([
    mem(),
    op("appendCompaction", { summary: "no system yet", tokensBefore: 1 }),
    op("appendMessage", {
      message: system(
        {
          content: "Base.",
          sections: { a: "A1", b: "B1", c: "C1" },
          toolsAdded: [tool("read"), tool("write"), tool("bash")],
        },
        10,
      ),
    }),
    msg(user("q1")),
    op("appendMessage", {
      message: system(
        {
          sections: { a: null, d: "D1", b: "B2" },
          toolsAdded: [tool("edit")],
          toolsRemoved: [{ name: "write" }],
        },
        20,
      ),
    }),
    op("appendMessage", {
      message: system(
        {
          content: [{ type: "text", text: "Extra instruction." }],
          sections: { a: "A2", "10": "ten", "2": "two" },
          toolsAdded: [
            tool("read"),
            { name: "bash", description: "redefined", parameters: { type: "object" } },
          ],
          toolsRemoved: [{ name: "read" }],
        },
        30,
      ),
    }),
    msg(user("q2"), "q2"),
    op("appendCompaction", {
      summary: "with system message",
      firstKeptEntryId: ref("q2"),
      tokensBefore: 100,
    }),
    msg(user("q3")),
    op("appendMessage", { message: system({ sections: { e: "E1" } }, 40) }),
    op("appendCompaction", { summary: "second compaction", tokensBefore: 200 }),
    msg(user("q4")),
    snap(),
    mem("t"),
    op(
      "appendMessage",
      { message: system({ content: "", toolsAdded: [tool("only-tools")] }) },
      "t",
    ),
    op("appendCompaction", { summary: "tools only", tokensBefore: 1 }, "t"),
    snap("t"),
  ]),
);
add(
  "context-edit/edited-then-branched",
  [],
  scenario([
    mem(),
    msg(user("one"), "one"),
    msg(assistant("two"), "two"),
    op("appendContextEdit", {
      targetId: ref("two"),
      replacement: { content: "two edited" },
      ref: "edit",
    }),
    msg(user("three"), "three"),
    op("appendLabelChange", { targetId: ref("one"), label: "start" }),
    op("createBranchedSession", { leafId: ref("three") }),
    snap(),
    op("branch", { id: ref("two") }),
    msg(user("alt")),
    snap(),
  ]),
);
add(
  "tree/orphans-self-parent-and-ties",
  [],
  scenario([
    {
      op: "writeFile",
      path: "$ROOT/tree.jsonl",
      content: [
        line(header()),
        line({
          type: "message",
          id: "r1",
          parentId: null,
          timestamp: "2026-01-01T00:00:05.000Z",
          message: user("root"),
        }),
        line({
          type: "message",
          id: "c3",
          parentId: "r1",
          timestamp: "2026-01-01T00:00:09.000Z",
          message: user("late"),
        }),
        line({
          type: "message",
          id: "c1",
          parentId: "r1",
          timestamp: "2026-01-01T00:00:07.000Z",
          message: user("tie a"),
        }),
        line({
          type: "message",
          id: "c2",
          parentId: "r1",
          timestamp: "2026-01-01T00:00:07.000Z",
          message: user("tie b"),
        }),
        line({
          type: "message",
          id: "c0",
          parentId: "r1",
          timestamp: "2026-01-01T00:00:06Z",
          message: user("early, no millis"),
        }),
        line({
          type: "message",
          id: "self",
          parentId: "self",
          timestamp: "2026-01-01T00:00:01.000Z",
          message: user("self parent"),
        }),
        line({
          type: "message",
          id: "s1",
          parentId: "self",
          timestamp: "2026-01-01T00:00:02.000Z",
          message: user("child of self"),
        }),
        line({
          type: "message",
          id: "o1",
          parentId: "missing",
          timestamp: "2026-01-01T00:00:03.000Z",
          message: user("orphan"),
        }),
        line({
          type: "message",
          id: "nop",
          timestamp: "2026-01-01T00:00:04.000Z",
          message: user("no parentId key"),
        }),
        line({
          type: "message",
          id: "c4",
          parentId: "r1",
          timestamp: "2026-01-01T00:00:08.000Z",
          message: user("leaf"),
        }),
      ],
    },
    { op: "open", as: "s", path: "$ROOT/tree.jsonl", sessionDir: "$ROOT/sessions" },
    snap(),
    op("branch", { id: "o1" }),
    snap(),
    op("createBranchedSession", { leafId: "o1" }),
    snap(),
  ]),
);
add(
  "tree/children-ties-by-append-time",
  [],
  scenario([
    mem(),
    msg(user("root"), "root"),
    { ...msg(user("first child")), at: T0 + 100_000 },
    { ...op("branch", { id: ref("root") }), at: T0 + 100_000 },
    { ...msg(user("second child, same ms")), at: T0 + 100_000 },
    { ...op("branch", { id: ref("root") }), at: T0 + 50_000 },
    { ...msg(user("third child, earlier")), at: T0 + 50_000 },
    snap(),
  ]),
);
add(
  "unknown-data/survives-copies",
  [],
  scenario([
    {
      op: "writeFile",
      path: "$ROOT/unknown.jsonl",
      content: [
        line(header({ extraHeader: { nested: [1, 2] } })),
        line({
          type: "message",
          id: "u1",
          parentId: null,
          timestamp: "2026-01-01T00:00:01.000Z",
          message: { role: "user", content: "hi", timestamp: 1, extraMessageField: true },
          extraEntryField: "kept",
        }),
        line({
          type: "future_entry",
          id: "f1",
          parentId: "u1",
          timestamp: "2026-01-01T00:00:02.000Z",
          payload: { "1": "one", a: "a" },
        }),
        line({
          type: "message",
          id: "x1",
          parentId: "f1",
          timestamp: "2026-01-01T00:00:03.000Z",
          message: { role: "notification", text: "unknown role", timestamp: 3 },
        }),
        line({
          type: "label",
          id: "l1",
          parentId: "x1",
          timestamp: "2026-01-01T00:00:04.000Z",
          targetId: "u1",
          label: "bookmark",
          extraLabel: 1,
        }),
        line({
          type: "compaction",
          id: "k1",
          parentId: "l1",
          timestamp: "2026-01-01T00:00:05.000Z",
          summary: "s",
          firstKeptEntryId: "l1",
          tokensBefore: 3,
          estimatedTokensAfter: 1,
        }),
        line({ type: "session", id: "second-header", note: "kept as a line, not an entry" }),
        line({
          id: "nt1",
          parentId: "k1",
          timestamp: "2026-01-01T00:00:06.000Z",
          note: "no type field",
        }),
        line({
          type: "message",
          id: "a1",
          parentId: "k1",
          timestamp: "2026-01-01T00:00:07.000Z",
          message: { ...assistant("answer"), futureAssistantField: { x: 1 } },
        }),
      ],
    },
    { op: "open", as: "s", path: "$ROOT/unknown.jsonl", sessionDir: "$ROOT/sessions" },
    snap(),
    msg(user("appended")),
    { op: "readFile", path: "$ROOT/unknown.jsonl" },
    {
      op: "forkFrom",
      as: "f",
      source: "$ROOT/unknown.jsonl",
      targetCwd: "$ROOT/other-project",
      sessionDir: "$ROOT/forks",
    },
    snap("f"),
    op("createBranchedSession", { leafId: "a1" }),
    snap(),
  ]),
);
add(
  "malformed/known-entries",
  [],
  scenario([
    {
      op: "writeFile",
      path: "$ROOT/malformed.jsonl",
      content: [
        line(header()),
        line({
          type: "message",
          id: "u1",
          parentId: null,
          timestamp: "2026-01-01T00:00:01.000Z",
          message: { role: "user", content: null, timestamp: 1 },
        }),
        line({
          type: "message",
          id: "u2",
          parentId: "u1",
          timestamp: "2026-01-01T00:00:02.000Z",
          message: {
            role: "assistant",
            api: "a",
            provider: "p",
            model: "m",
            usage: usage(),
            stopReason: "stop",
            timestamp: 2,
          },
        }),
        line({
          type: "message",
          id: "u3",
          parentId: "u2",
          timestamp: "2026-01-01T00:00:03.000Z",
          message: { role: "system", timestamp: 3 },
        }),
        line({
          type: "custom_message",
          id: "c1",
          parentId: "u3",
          timestamp: "bad time",
          customType: "x",
        }),
        line({
          type: "branch_summary",
          id: "b1",
          parentId: "c1",
          timestamp: "2026-01-01T00:00:04.000Z",
          summary: "",
        }),
        line({
          type: "branch_summary",
          id: "b2",
          parentId: "b1",
          timestamp: "2026-01-01T00:00:05.000Z",
          summary: "kept",
          fromId: null,
        }),
        line({
          type: "label",
          id: "l1",
          parentId: "b2",
          timestamp: "2026-01-01T00:00:06.000Z",
          targetId: "u1",
          label: "",
        }),
        line({
          type: "label",
          id: "l2",
          parentId: "l1",
          timestamp: "2026-01-01T00:00:07.000Z",
          targetId: "missing-target",
          label: "dangling",
        }),
        line({
          type: "session_info",
          id: "i1",
          parentId: "l2",
          timestamp: "2026-01-01T00:00:08.000Z",
        }),
        line({
          type: "usage",
          id: "us1",
          parentId: "i1",
          timestamp: "2026-01-01T00:00:09.000Z",
          kind: "k",
          provider: "p",
          model: "m",
        }),
        line({
          type: "compaction",
          id: "k1",
          parentId: "us1",
          timestamp: "2026-01-01T00:00:10.000Z",
          summary: "",
          tokensBefore: 1,
          firstKeptEntryId: "u2",
        }),
        line({
          type: "message",
          id: "u4",
          parentId: "k1",
          timestamp: "2026-01-01T00:00:11.000Z",
          message: {
            role: "toolResult",
            toolCallId: "c",
            toolName: "t",
            isError: false,
            timestamp: 4,
          },
        }),
      ],
    },
    { op: "open", as: "s", path: "$ROOT/malformed.jsonl", sessionDir: "$ROOT/sessions" },
    snap(),
  ]),
);
add(
  "fork-from/another-cwd",
  [],
  scenario([
    {
      op: "create",
      as: "src",
      cwd: "$ROOT/project-a",
      sessionDir: "$ROOT/sessions-a",
      options: { id: "source" },
    },
    msg(user("one"), "one", "src"),
    msg(assistant("two"), undefined, "src"),
    op("branch", { id: ref("one") }, "src"),
    msg(user("alternative"), undefined, "src"),
    op("appendLabelChange", { targetId: ref("one"), label: "start" }, "src"),
    { op: "appendFile", path: { $file: "src" }, content: "garbage line\n" },
    { op: "forkFrom", as: "f", source: { $file: "src" }, targetCwd: "$ROOT/project-b" },
    snap("f"),
    msg(user("continued in b"), undefined, "f"),
    snap("f"),
    { op: "list", cwd: "$ROOT/project-b" },
  ]),
);
add(
  "session-name/newlines",
  [],
  scenario([
    mem(),
    op("appendSessionInfo", { name: "line one\nline two" }),
    snap(),
    op("appendSessionInfo", { name: "\r\n\r\n  padded  \n" }),
    snap(),
    op("appendSessionInfo", { name: "   " }),
    snap(),
    op("appendSessionInfo", { name: "a\u2028b\u00A0" }),
    snap(),
  ]),
);
add(
  "new-session/persisted",
  [],
  scenario([
    { op: "create", as: "s", cwd: "$ROOT/project", sessionDir: "$ROOT/sessions" },
    msg(user("first")),
    op("newSession", { options: { parentSession: "/prev.jsonl" } }),
    snap(),
    msg(user("second session")),
    snap(),
    op("newSession", { options: { id: "named-next" } }),
    snap(),
  ]),
);

const DATE_STRINGS: Array<[string, boolean]> = [
  ["2025-01-01T00:00:00Z", false],
  ["2025-01-01T00:00:00.000Z", false],
  ["2025-01-01T00:00:00.1Z", false],
  ["2025-01-01T00:00:00.12345Z", false],
  ["2025-01-01", false],
  ["2025-01", false],
  ["2025", false],
  ["+002025-01-01T00:00:00Z", false],
  ["-000001-01-01T00:00:00Z", false],
  ["-000000-01-01T00:00:00Z", false],
  ["2025-02-30", false],
  ["2025-02-29", false],
  ["2024-02-29", false],
  ["2025-04-31", false],
  ["2025-13-01", false],
  ["2025-00-01", false],
  ["2025-01-00", false],
  ["2025-01-32", false],
  ["2025-01-01T24:00:00Z", false],
  ["2025-01-01T24:00:00.000Z", false],
  ["2025-01-01T24:00:01Z", false],
  ["2025-01-01T23:59:60Z", false],
  ["2025-01-01T00:00Z", false],
  ["2025-01-01T00Z", false],
  ["2025-01-01T00:00:00+01:00", false],
  ["2025-01-01T00:00:00+0100", false],
  ["2025-01-01T00:00:00-00:00", false],
  ["2025-01-01T00:00:00+23:59", false],
  ["2025-01-01T00:00:00+24:00", false],
  ["2025-01-01t00:00:00z", false],
  ["2025-01-01 00:00:00Z", false],
  ["2025-01-01T00:00:00", false],
  ["2025-01-01T00:00", false],
  ["", false],
  ["garbage", false],
  ["20250101", false],
  ["2025-01-01T00:00:00.Z", false],
  ["2025-01-01T00:00:00,123Z", false],
  [" 2025-01-01T00:00:00Z", false],
  ["2025-01-01T00:00:00Z ", false],
  ["275760-09-13T00:00:00Z", false],
  ["+275760-09-13T00:00:00.000Z", false],
  ["+275760-09-13T00:00:00.001Z", false],
  ["-271821-04-20T00:00:00.000Z", false],
  ["-271821-04-19T23:59:59.999Z", false],
  ["2026-12-06T10:13:16.123456789Z", false],
  ["Jan 1 2025", true],
  ["2025/01/01", true],
  ["2025-1-1", true],
  ["2025 00:00:00", true],
  ["2025-07 12:00:00", true],
  ["Thu, 01 Jan 2025 00:00:00 GMT", true],
];
const DATE_VALUES: Json[] = [0, -1, 1.9, -1.9, 8.64e15, 8.64e15 + 1, null, true, false, [], {}];
const ISO_VALUES = [
  0,
  -1,
  1_733_234_400_000,
  T0,
  -62_198_755_200_000,
  -62_167_219_200_001,
  253_402_300_799_999,
  253_402_300_800_000,
  8.64e15,
  -8.64e15,
  951_782_400_000,
  4_107_542_400_000,
];

const TZ_DATE_ZONES = ["UTC", "America/New_York", "Asia/Kolkata", "Etc/GMT+4", "Asia/Tokyo"];
const TZ_DATE_STRINGS = [
  "2025",
  "2025-01",
  "2025-01-01",
  "2025-07-01",
  "2025T00:00:00",
  "2025-07T12:00:00",
  "2025T00:00Z",
  "2025-07T12:00:00+02:00",
  "2025-01-01T00:00:00Z",
  "2025-07-01T12:30:00+02:00",
  "2025-01-01T00:00:00-0500",
  "2025-01-01T00:00:00",
  "2025-01-01T00:00",
  "2025-01-01 00:00:00",
  "2025-01-01t00:00:00.123",
  "2025-07-01T12:00:00",
  "2025-03-09T01:30:00",
  "2025-03-09T02:00:00",
  "2025-03-09T02:30:00",
  "2025-03-09T03:00:00",
  "2025-11-02T00:30:00",
  "2025-11-02T01:00:00",
  "2025-11-02T01:30:00",
  "2025-11-02T02:00:00",
  "9999-03-14T02:30:00",
  "9999-03-14T03:00:00",
  "9999-11-07T01:30:00",
  "2025-02-30T12:00:00",
  "2025-01-01T24:00:00",
  "+275760-09-13T00:00:00",
  "+275760-09-13T00:00:00.001",
  "-271821-04-20T00:00:00",
  "-271821-04-20T00:00:00.000",
];

function parseDatesInTz(tz: string, strings: ReadonlyArray<string>): Array<number | null> {
  const script =
    "const xs = JSON.parse(process.argv[1]); console.log(JSON.stringify(xs.map((s) => { const v = Date.parse(s); return Number.isNaN(v) ? null : v; })));";
  const stdout = execFileSync(process.execPath, ["-e", script, JSON.stringify(strings)], {
    encoding: "utf8",
    env: { ...process.env, TZ: tz },
  });
  const parsed: unknown = JSON.parse(stdout);
  if (!Array.isArray(parsed)) {
    throw new TypeError(`unexpected Date.parse output for TZ=${tz}`);
  }
  const out: Array<number | null> = [];
  for (const item of parsed as unknown[]) {
    if (item === null || typeof item === "number") {
      out.push(item);
    } else {
      throw new TypeError(`unexpected Date.parse element for TZ=${tz}`);
    }
  }
  return out;
}

function dateCases(): Case[] {
  const parseStrings = DATE_STRINGS.map(([text]) => text);
  const legacyStrings = DATE_STRINGS.filter(([, legacy]) => legacy).map(([text]) => text);
  return [
    {
      name: "parse",
      input: { strings: parseStrings },
      expected: { values: parseDatesInTz("UTC", parseStrings) },
      classes: [],
    },
    {
      name: "parse-legacy",
      input: { strings: legacyStrings },
      expected: { values: parseDatesInTz("UTC", legacyStrings) },
      classes: ["js-date-legacy"],
    },
    ...TZ_DATE_ZONES.map((tz) => ({
      name: `parse-tz/${tz}`,
      input: { tz, strings: TZ_DATE_STRINGS },
      expected: { values: parseDatesInTz(tz, TZ_DATE_STRINGS) },
      classes: [],
    })),
    {
      name: "date-value",
      input: { values: DATE_VALUES },
      expected: {
        values: DATE_VALUES.map((value) => {
          // oxlint-disable-next-line no-unsafe-type-assertion -- `new Date(x)` coerces any value
          const time = new RealDate(value as number).getTime();
          return Number.isNaN(time) ? null : time;
        }),
      },
      classes: [],
    },
    {
      name: "to-iso-string",
      input: { values: ISO_VALUES },
      expected: { values: ISO_VALUES.map((value) => new RealDate(value).toISOString()) },
      classes: [],
    },
  ];
}

const UPSTREAM = "@earendil-works/pi-coding-agent@1.10.0";

const write = (path: string, entries: Case[]): void => {
  writeFileSync(
    path,
    `${JSON.stringify(
      {
        generator: {
          script: "scripts/parity/generate-session.ts",
          node: process.version,
          upstream: UPSTREAM,
        },
        cases: entries,
      },
      null,
      2,
    )}\n`,
  );
  console.log(`${path}: ${entries.length} cases`);
};

const cases: Case[] = [];
for (const spec of specs) {
  const expected = await runScenario(spec.scenario);
  const deviations = new Set<string>();
  for (const step of spec.scenario.steps) {
    if (typeof step["deviation"] === "string") {
      deviations.add(step["deviation"]);
    }
  }
  cases.push({
    name: spec.name,
    input: { upstreamTests: spec.upstream, ...spec.scenario },
    expected,
    classes: [...deviations].toSorted(),
  });
}

// Interoperability (SESSION-INTEROP), both directions, executed by CI:
// - rust-to-pi: every file in FIXTURES/rust-written (written by ovo-session, kept current by the Rust
//   test `rust_written_fixtures_are_current`) is opened by upstream, appended to through upstream,
//   and snapshotted; the Rust replay re-opens every snapshotted file text with ovo-session.
// - pi-to-rust: upstream writes a session (`piSteps`); the Rust test opens that text, appends
//   `rustSteps` through ovo-session and keeps the result in FIXTURES/rust-appended/<name>.jsonl;
//   upstream opens that file here (`piReadsRust`).
// Regeneration is two-step when the pi side or the Rust writer changes: run this generator, then
// `OVO_UPDATE_FIXTURES=1 cargo test -p ovo-session --test it interop`, then this generator again.

const FIXTURES = "crates/ovo-session/tests/fixtures/interop";

const piAppendSteps = (): Step[] => [
  msg(user("appended by pi", 100), "p1"),
  op("appendLabelChange", { targetId: ref("p1"), label: "pi-label" }),
  op("appendCustomEntry", { customType: "pi-state", data: { from: "pi" } }),
  op("appendCompaction", {
    summary: "pi compaction",
    firstKeptEntryId: ref("p1"),
    tokensBefore: 7,
  }),
  op("branchWithSummary", { branchFromId: ref("p1"), summary: "pi branch summary" }),
  msg(assistant("pi answer", {}, 101)),
  snap(),
];

const interopCases: Case[] = [];
const rustWritten = existsSync(join(FIXTURES, "rust-written"))
  ? readdirSync(join(FIXTURES, "rust-written"))
      .filter((file) => file.endsWith(".jsonl"))
      .toSorted()
  : [];
for (const file of rustWritten) {
  const text = readFileSync(join(FIXTURES, "rust-written", file), "utf8");
  const input = scenario([
    { op: "writeFile", path: `$ROOT/sessions/${file}`, content: text },
    { op: "open", as: "s", path: `$ROOT/sessions/${file}`, sessionDir: "$ROOT/sessions" },
    snap(),
    ...piAppendSteps(),
  ]);
  interopCases.push({
    name: `rust-to-pi/${file.replace(/\.jsonl$/, "")}`,
    input: { fixture: `${FIXTURES}/rust-written/${file}`, ...input },
    expected: await runScenario(input),
    classes: [],
  });
}

type PiToRust = { name: string; piSteps: Step[]; rustSteps: Step[] };
const piToRust: PiToRust[] = [
  {
    name: "every-type",
    piSteps: [
      {
        op: "create",
        as: "s",
        cwd: "$ROOT/project",
        sessionDir: "$ROOT/sessions",
        options: { id: "pi-every-type" },
      },
      op("appendMessage", {
        message: system(
          { content: "Base.", sections: { preamble: "P", tools: "T" }, toolsAdded: [tool("read")] },
          5,
        ),
      }),
      op("appendModelChange", { provider: "anthropic", modelId: "claude-test" }),
      op("appendThinkingLevelChange", { thinkingLevel: "high" }),
      msg(user("hello"), "u1"),
      msg(assistant("hi", { responseId: "r1" }), "a1"),
      msg(toolResult("tool output", { details: { lines: 3 } })),
      msg({
        role: "bashExecution",
        command: "pwd",
        output: "/p",
        exitCode: 0,
        cancelled: false,
        truncated: false,
        timestamp: 9,
      }),
      op("appendCustomMessageEntry", {
        customType: "ext",
        content: "from ext",
        display: true,
        details: { a: 1 },
      }),
      op("appendCustomEntry", { customType: "state", data: [1, 2] }),
      op("appendUsage", {
        kind: "cache_warm",
        provider: "anthropic",
        model: "claude-test",
        usage: usage(3, 0),
        note: "n",
      }),
      op("appendLabelChange", { targetId: ref("u1"), label: "start" }),
      op("appendContextEdit", { targetId: ref("a1"), replacement: { content: "hi (edited)" } }),
      op("appendSessionInfo", { name: "pi named" }),
      op("appendCompaction", {
        summary: "pi summary",
        firstKeptEntryId: ref("a1"),
        tokensBefore: 42,
        details: { readFiles: [] },
      }),
      op("branchWithSummary", {
        branchFromId: ref("u1"),
        summary: "left a branch",
        fromHook: false,
      }),
      msg(user("on the new branch")),
      snap(),
    ],
    rustSteps: [
      msg(user("appended by ovo", 200), "o1", "r"),
      op("appendLabelChange", { targetId: "00000001", label: "ovo-label" }, "r"),
      op(
        "appendCustomMessageEntry",
        { customType: "ovo", content: [{ type: "text", text: "ovo context" }], display: false },
        "r",
      ),
      op(
        "appendCompaction",
        { summary: "ovo compaction", firstKeptEntryId: ref("o1"), tokensBefore: 9 },
        "r",
      ),
      op("branchWithSummary", { branchFromId: "00000001", summary: "ovo branch summary" }, "r"),
      msg(assistant("ovo answer", {}, 201), undefined, "r"),
    ],
  },
  {
    name: "unknown-data",
    piSteps: [
      {
        op: "writeFile",
        path: "$ROOT/sessions/unknown.jsonl",
        content: [
          line(header({ futureHeaderField: 1 })),
          line({
            type: "message",
            id: "u1",
            parentId: null,
            timestamp: "2026-01-01T00:00:01.000Z",
            message: { role: "user", content: "hi", timestamp: 1, extra: true },
            extraEntry: "x",
          }),
          line({
            type: "future_entry",
            id: "f1",
            parentId: "u1",
            timestamp: "2026-01-01T00:00:02.000Z",
            payload: { a: 1 },
          }),
        ],
      },
      { op: "open", as: "s", path: "$ROOT/sessions/unknown.jsonl", sessionDir: "$ROOT/sessions" },
      msg(assistant("pi appended"), undefined, "s"),
      snap(),
    ],
    rustSteps: [
      msg(user("ovo appended", 300), undefined, "r"),
      op("appendLabelChange", { targetId: "f1", label: "future" }, "r"),
    ],
  },
  {
    name: "branched-labelled",
    piSteps: [
      {
        op: "create",
        as: "s",
        cwd: "$ROOT/project",
        sessionDir: "$ROOT/sessions",
        options: { id: "pi-branched-labelled" },
      },
      msg(user("root question"), "u1"),
      msg(assistant("first answer"), "a1"),
      msg(user("mainline follow-up"), "u2"),
      msg(assistant("mainline answer"), "a2"),
      op("appendLabelChange", { targetId: ref("u1"), label: "root-label" }),
      op("appendLabelChange", { targetId: ref("a2"), label: "main-leaf" }),
      op("branch", { id: ref("a1") }),
      msg(user("alt branch question"), "u3"),
      msg(assistant("alt branch answer"), "a3"),
      op("appendLabelChange", { targetId: ref("u3"), label: "alt-branch" }),
      op("appendSessionInfo", { name: "pi branched" }),
      snap(),
    ],
    rustSteps: [
      msg(user("ovo follow-up", 400), "u4", "r"),
      op("appendLabelChange", { targetId: ref("u4"), label: "ovo-follow" }, "r"),
      op("branch", { id: "00000001" }, "r"),
      msg(user("third branch question", 401), undefined, "r"),
      msg(assistant("third branch answer", {}, 402), "a5", "r"),
      op("appendLabelChange", { targetId: ref("a5"), label: "third-leaf" }, "r"),
      op("appendSessionInfo", { name: "ovo resumed" }, "r"),
    ],
  },
];
for (const spec of piToRust) {
  const input = scenario(spec.piSteps);
  const expected = await runScenario(input);
  const fixture = `${FIXTURES}/rust-appended/${spec.name}.jsonl`;
  let piReadsRust: Json = null;
  if (existsSync(fixture)) {
    const read = scenario([
      {
        op: "writeFile",
        path: `$ROOT/sessions/${spec.name}.jsonl`,
        content: readFileSync(fixture, "utf8"),
      },
      {
        op: "open",
        as: "s",
        path: `$ROOT/sessions/${spec.name}.jsonl`,
        sessionDir: "$ROOT/sessions",
      },
      snap(),
    ]);
    piReadsRust = { input: read, expected: await runScenario(read) };
  }
  interopCases.push({
    name: `pi-to-rust/${spec.name}`,
    input: { fixture, piSteps: input.steps, rustSteps: timed(spec.rustSteps) },
    expected: { pi: expected, piReadsRust },
    classes: [],
  });
}

mkdirSync("vectors/session", { recursive: true });
write("vectors/session/manager.json", cases);
write("vectors/session/js-date.json", dateCases());
write("vectors/session/interop.json", interopCases);
