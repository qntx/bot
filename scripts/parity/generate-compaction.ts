/// <reference types="node" />
/* oxlint-disable no-await-in-loop -- summarization cases run strictly in order */
/* oxlint-disable no-restricted-types -- JSON data uses null for JS null and upstream's -1 / undefined */
/* oxlint-disable no-unsafe-type-assertion -- generator-authored entries and messages are narrowed to the upstream parameter types */
import crypto from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { findPackageJSON, syncBuiltinESMExports } from "node:module";
import { dirname, join } from "node:path";
import { pathToFileURL } from "node:url";

import {
  buildSessionProjection,
  calculateContextTokens,
  collectEntriesForBranchSummary,
  compact,
  convertToLlm,
  estimateTokens,
  findCutPoint,
  findTurnStartIndex,
  generateBranchSummary,
  getLastAssistantUsage,
  prepareBranchEntries,
  serializeConversation,
  SessionManager,
  shouldCompact,
} from "@earendil-works/pi-coding-agent";
import type { SessionEntry } from "@earendil-works/pi-coding-agent";

import {
  completeSummarization,
  computeFileLists,
  createFileOps,
  estimateCompactionContextTokens,
  estimateProjectedContextTokens,
  extractFileOpsFromMessage,
  formatFileOperations,
  getSummarizationFailure,
  prepareCompaction,
} from "./pi-internal.js";
import type { FileOps } from "./pi-internal.js";

// HARNESS-COMPACTION vectors: upstream's compaction and branch-summarization functions
// (`core/compaction/{compaction,utils,branch-summarization}.ts`) of
// `@earendil-works/pi-coding-agent@1.10.0`, called on constructed
// sessions and messages; every input is recorded by value and every output is recorded as upstream
// returns it. 1.8.0 is younger than the 7-day dependency cooldown; between v1.7.0 and fc505649
// `compaction.ts`, `utils.ts`, `messages.ts`, `usage-totals.ts` and `tools/truncate.ts` are
// identical and `branch-summarization.ts` differs only in `collectEntriesForBranchSummary` accepting
// `null` for the root (1.8.0; covered by a Rust test, not by these vectors).
//
// Model calls go through a recording `streamFn` (upstream's `StreamFn` parameter): it records the
// model id, the transcript context and the request options, then answers with the case's scripted
// assistant messages in order; `error` and `aborted` responses are delivered as stream errors like a
// provider does.
//
// Determinism: `Date` without arguments and `Date.now()` return T0 (TZ=UTC); `crypto.randomUUID`
// counts `${hex8(n)}-0000-4000-8000-${hex12(n)}` from n = 1 per case; `crypto.getRandomValues` fills
// zeros, so pi-ai's `uuidv7()` (fresh routing ids of summarization requests) is a function of T0 and
// its process-wide sequence; the ids appear in the recorded request options and the Rust replay
// feeds them to its injected id source. Retry policies in these cases use `baseDelayMs: 0`.

process.env["TZ"] = "UTC";

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
type JsonObject = Record<string, Json>;
type Case = { name: string; input: JsonObject; expected: JsonObject; classes: string[] };

const UPSTREAM = "@earendil-works/pi-coding-agent@1.10.0";
const SCRIPT = "scripts/parity/generate-compaction.ts";
const T0 = Date.UTC(2026, 0, 2, 3, 4, 5, 678);
const RealDate = Date;

class FakeDate extends RealDate {
  constructor(...args: unknown[]) {
    if (args.length === 0) {
      super(T0);
    } else {
      super(...(args as [string]));
    }
  }

  static override now(): number {
    return T0;
  }
}
globalThis.Date = FakeDate as DateConstructor;

let uuidCounter = 0;
const hex = (value: number, width: number): string => value.toString(16).padStart(width, "0");
crypto.randomUUID = () => {
  uuidCounter += 1;
  return `${hex(uuidCounter, 8)}-0000-4000-8000-${hex(uuidCounter, 12)}`;
};
syncBuiltinESMExports();
globalThis.crypto.getRandomValues = <T extends ArrayBufferView | null>(array: T): T => {
  if (array !== null) {
    new Uint8Array(array.buffer, array.byteOffset, array.byteLength).fill(0);
  }
  return array;
};

// The stream helpers must come from the pi-ai instance @earendil-works/pi-coding-agent resolves.
const codingAgentEntry = import.meta.resolve("@earendil-works/pi-coding-agent");
const piAiPackageJson = findPackageJSON("@earendil-works/pi-ai", codingAgentEntry);
if (piAiPackageJson === undefined) {
  throw new Error(
    "generator: @earendil-works/pi-ai is not resolvable from @earendil-works/pi-coding-agent",
  );
}
const piAiPackage = JSON.parse(readFileSync(piAiPackageJson, "utf8")) as {
  version: string;
  exports: Record<string, { import?: string }>;
};
if (piAiPackage.version !== "1.10.0") {
  throw new Error(`generator: pi-ai ${piAiPackage.version} resolved, expected 1.10.0`);
}
type EventStream = { push: (event: unknown) => void };
const piAi = (await import(
  pathToFileURL(join(dirname(piAiPackageJson), piAiPackage.exports["."]?.import ?? "")).href
)) as { createAssistantMessageEventStream: () => EventStream };

function toJson(value: unknown): Json {
  // A JSON round trip drops `undefined` exactly like upstream's JSON.stringify.
  // oxlint-disable-next-line unicorn/prefer-structured-clone -- JSON.parse yields Json
  return JSON.parse(JSON.stringify(value ?? null)) as Json;
}

function asObject(value: Json): JsonObject {
  if (typeof value === "object" && value !== null && !Array.isArray(value)) {
    return value;
  }
  throw new Error("generator: expected a JSON object");
}

// ---------------------------------------------------------------------------------------------
// Builders (the shapes of upstream's own test fixtures)
// ---------------------------------------------------------------------------------------------

const ZERO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 };

function usage(input: number, output: number, cacheRead = 0, cacheWrite = 0): JsonObject {
  return {
    input,
    output,
    cacheRead,
    cacheWrite,
    totalTokens: input + output + cacheRead + cacheWrite,
    cost: ZERO_COST,
  };
}

function user(text: string): JsonObject {
  return { role: "user", content: text, timestamp: T0 };
}

function userBlocks(...content: JsonObject[]): JsonObject {
  return { role: "user", content, timestamp: T0 };
}

function assistantMessage(content: Json[], options: JsonObject = {}): JsonObject {
  return {
    role: "assistant",
    content,
    api: "anthropic-messages",
    provider: "anthropic",
    model: "claude-sonnet-4-5",
    usage: usage(100, 50),
    stopReason: "stop",
    timestamp: T0,
    ...options,
  };
}

function assistant(text: string, options: JsonObject = {}): JsonObject {
  return assistantMessage([{ type: "text", text }], options);
}

function toolCall(name: string, args: JsonObject, id: string): JsonObject {
  return { type: "toolCall", id, name, arguments: args };
}

function toolResult(id: string, name: string, content: Json[], extra: JsonObject = {}): JsonObject {
  return {
    role: "toolResult",
    toolCallId: id,
    toolName: name,
    content,
    isError: false,
    timestamp: T0,
    ...extra,
  };
}

function bash(command: string, output: string, extra: JsonObject = {}): JsonObject {
  return {
    role: "bashExecution",
    command,
    output,
    exitCode: 0,
    cancelled: false,
    truncated: false,
    timestamp: T0,
    ...extra,
  };
}

const IMAGE = { type: "image", data: "aGVsbG8=", mimeType: "image/png" };
const UNICODE = "naïve 日本語 😀 \u2028 é".repeat(3);

/** The string `id` of a builder-made object. */
function idOf(value: JsonObject): string {
  const { id } = value;
  if (typeof id !== "string") {
    throw new TypeError("generator: object without a string id");
  }
  return id;
}

/**
 * Raw entries with `test-id-N` ids and a linear parent chain, as `test/compaction.test.ts` builds
 * them.
 */
class Chain {
  entries: JsonObject[] = [];
  private counter = 0;
  private last: string | null = null;

  private add(fields: JsonObject): JsonObject {
    const id = `test-id-${String(this.counter)}`;
    this.counter += 1;
    const entry: JsonObject = {
      id,
      parentId: this.last,
      timestamp: new Date().toISOString(),
      ...fields,
    };
    this.last = id;
    this.entries.push(entry);
    return entry;
  }

  message(message: JsonObject): JsonObject {
    return this.add({ type: "message", message });
  }

  compaction(summary: string, firstKeptEntryId: string, extra: JsonObject = {}): JsonObject {
    return this.add({
      type: "compaction",
      summary,
      firstKeptEntryId,
      tokensBefore: 10_000,
      ...extra,
    });
  }

  custom(content: Json, extra: JsonObject = {}): JsonObject {
    return this.add({
      type: "custom_message",
      customType: "test",
      content,
      display: true,
      ...extra,
    });
  }

  other(fields: JsonObject): JsonObject {
    return this.add(fields);
  }

  /** Entry ids, keyed for use in assertions. */
  id(index: number): string {
    const id = this.entries[index]?.["id"];
    if (typeof id !== "string") {
      throw new TypeError(`generator: no entry ${String(index)}`);
    }
    return id;
  }
}

function branchOf(session: SessionManager): JsonObject[] {
  return session.getBranch().map((entry) => asObject(toJson(entry)));
}

const asEntries = (entries: JsonObject[]): SessionEntry[] => entries as unknown as SessionEntry[];

// ---------------------------------------------------------------------------------------------
// Pure functions
// ---------------------------------------------------------------------------------------------

const cases: Case[] = [];

function push(name: string, upstreamTests: string[], input: JsonObject, expected: Json): void {
  cases.push({
    name,
    input: { upstreamTests, ...input },
    expected: asObject(toJson({ result: expected })),
    classes: [],
  });
}

const COMPACTION_TEST = "packages/coding-agent/test/compaction.test.ts";
const CONTEXT_EDIT_TEST = "packages/coding-agent/test/session-context-edit.test.ts";
const SERIALIZATION_TEST = "packages/coding-agent/test/compaction-serialization.test.ts";
const NESTED_CALLS_TEST = "packages/coding-agent/test/compaction-nested-calls.test.ts";
const REASONING_TEST = "packages/coding-agent/test/compaction-summary-reasoning.test.ts";
const BRANCH_TEST = "packages/coding-agent/test/branch-summarization.test.ts";

function estimateCases(): void {
  const messages: JsonObject[] = [
    user("Hello"),
    user(UNICODE),
    userBlocks({ type: "text", text: "look" }, IMAGE, { type: "text", text: "" }),
    assistant("Hi there"),
    assistantMessage([
      { type: "thinking", thinking: "deliberating 🤔", thinkingSignature: "sig" },
      { type: "text", text: "answer" },
      toolCall("read", { path: "a.ts", nested: { list: [1, 2, "é"], flag: true } }, "c1"),
    ]),
    assistantMessage([]),
    toolResult("c1", "read", [{ type: "text", text: "file body" }, IMAGE]),
    toolResult("c2", "bash", []),
    { role: "custom", customType: "note", content: "custom text", display: true, timestamp: T0 },
    {
      role: "custom",
      customType: "note",
      content: [{ type: "text", text: "block" }, IMAGE],
      display: false,
      timestamp: T0,
    },
    bash("git diff", "x".repeat(800)),
    bash("git diff", "x".repeat(800), { excludeFromContext: true }),
    { role: "branchSummary", summary: "branch summary text", fromId: "abc", timestamp: T0 },
    { role: "compactionSummary", summary: "compaction summary", tokensBefore: 5, timestamp: T0 },
    {
      role: "system",
      content: "system prompt",
      sections: { preamble: "be helpful", removed: null, empty: "" },
      toolsAdded: [{ name: "read", description: "Read a file", parameters: { type: "object" } }],
      timestamp: T0,
    },
    { role: "system", content: [{ type: "text", text: "block system" }], timestamp: T0 },
    { role: "unknownRole", content: "ignored", timestamp: T0 },
  ];
  push(
    "estimate-tokens/every-role",
    [COMPACTION_TEST],
    { op: "estimateTokens", messages },
    messages.map((message) => estimateTokens(message as never)),
  );

  const usages = [
    usage(1000, 500, 200, 100),
    usage(0, 0, 0, 0),
    { ...usage(10, 20, 30, 40), totalTokens: 0 },
  ];
  push(
    "calculate-context-tokens",
    [COMPACTION_TEST],
    { op: "calculateContextTokens", usages },
    usages.map((value) => calculateContextTokens(value as never)),
  );

  const lastUsage = (name: string, build: (chain: Chain) => void): void => {
    const chain = new Chain();
    build(chain);
    push(
      `last-assistant-usage/${name}`,
      [COMPACTION_TEST],
      { op: "getLastAssistantUsage", entries: chain.entries },
      toJson(getLastAssistantUsage(asEntries(chain.entries)) ?? null),
    );
  };
  lastUsage("latest", (chain) => {
    chain.message(user("Hello"));
    chain.message(assistant("Hi", { usage: usage(100, 50) }));
    chain.message(user("How are you?"));
    chain.message(assistant("Good", { usage: usage(200, 100) }));
  });
  lastUsage("skips-aborted", (chain) => {
    chain.message(user("Hello"));
    chain.message(assistant("Hi", { usage: usage(100, 50) }));
    chain.message(user("How are you?"));
    chain.message(assistant("Aborted", { usage: usage(300, 150), stopReason: "aborted" }));
  });
  lastUsage("skips-error-and-zero", (chain) => {
    chain.message(user("Hello"));
    chain.message(assistant("Hi", { usage: usage(100, 50) }));
    chain.message(user("continue"));
    chain.message(assistant("Partial", { usage: usage(0, 0) }));
    chain.message(assistant("", { usage: usage(900, 1), stopReason: "error", errorMessage: "x" }));
  });
  lastUsage("none", (chain) => {
    chain.message(user("Hello"));
  });

  const contextEstimate = (name: string, list: JsonObject[]): void => {
    push(
      `estimate-context-tokens/${name}`,
      [COMPACTION_TEST],
      { op: "estimateContextTokens", messages: list },
      toJson(estimateCompactionContextTokens(list)),
    );
  };
  const anchor = [user("Hello"), assistant("Hi", { usage: usage(100, 50) })];
  contextEstimate("zero-usage-anchor", [
    ...anchor,
    user("continue"),
    assistant("Partial thinking", { usage: usage(0, 0) }),
  ]);
  contextEstimate("excluded-bash", [
    ...anchor,
    bash("git diff", "x".repeat(800), { excludeFromContext: true }),
  ]);
  contextEstimate("included-bash", [...anchor, bash("git diff", "x".repeat(800))]);
  contextEstimate("no-usage", [
    user("x".repeat(400)),
    assistant("response", { usage: usage(0, 0) }),
  ]);

  const thresholds = [
    {
      tokens: 95_000,
      window: 100_000,
      settings: { enabled: true, reserveTokens: 10_000, keepRecentTokens: 20_000 },
    },
    {
      tokens: 89_000,
      window: 100_000,
      settings: { enabled: true, reserveTokens: 10_000, keepRecentTokens: 20_000 },
    },
    {
      tokens: 90_000,
      window: 100_000,
      settings: { enabled: true, reserveTokens: 10_000, keepRecentTokens: 20_000 },
    },
    {
      tokens: 95_000,
      window: 100_000,
      settings: { enabled: false, reserveTokens: 10_000, keepRecentTokens: 20_000 },
    },
    { tokens: 1, window: 0, settings: { enabled: true, reserveTokens: 0, keepRecentTokens: 1 } },
  ];
  push(
    "should-compact",
    [COMPACTION_TEST],
    { op: "shouldCompact", cases: thresholds },
    thresholds.map(({ tokens, window, settings }) => shouldCompact(tokens, window, settings)),
  );
}

const BUDGETS = [0, 1, 2, 3, 10, 25, 50, 100, 250, 1000, 2500, 3000, 10_000, 50_000];

function cutPointCase(name: string, tests: string[], chain: Chain, budgets = BUDGETS): void {
  const end = chain.entries.length;
  push(
    `find-cut-point/${name}`,
    tests,
    { op: "findCutPoint", entries: chain.entries, budgets },
    toJson(budgets.map((budget) => findCutPoint(asEntries(chain.entries), 0, end, budget))),
  );
  const queries = chain.entries.map((_, index) => ({ entryIndex: index, startIndex: 0 }));
  push(
    `find-turn-start-index/${name}`,
    tests,
    { op: "findTurnStartIndex", entries: chain.entries, queries },
    queries.map(({ entryIndex, startIndex }) =>
      findTurnStartIndex(asEntries(chain.entries), entryIndex, startIndex),
    ),
  );
}

function cutPointCases(): void {
  const turns = new Chain();
  for (let i = 0; i < 10; i += 1) {
    turns.message(user(`User ${String(i)}`));
    turns.message(assistant(`Assistant ${String(i)}`, { usage: usage(0, 100, (i + 1) * 1000, 0) }));
  }
  cutPointCase("ten-turns", [COMPACTION_TEST], turns);

  const single = new Chain();
  single.message(assistant("a"));
  cutPointCase("no-valid-cut-point", [COMPACTION_TEST], single);

  const split = new Chain();
  split.message(user("Turn 1"));
  split.message(assistant("A1"));
  split.message(user("Turn 2"));
  split.message(assistant("A2-1"));
  split.message(assistant("A2-2"));
  split.message(assistant("A2-3"));
  cutPointCase("split-turn", [COMPACTION_TEST], split);

  const custom = new Chain();
  custom.message(user("hi"));
  custom.message(assistant("hello"));
  custom.custom("x".repeat(4000));
  custom.message(assistant("ok"));
  cutPointCase("custom-message-budget", [COMPACTION_TEST], custom);

  // Regression #9740: oversized trailing tool results keep their tool call.
  const oversized = new Chain();
  oversized.message(user("old history"));
  oversized.message(assistant("old answer"));
  oversized.message(user("read the large file"));
  oversized.message(
    assistantMessage([toolCall("read", { path: "big.txt" }, "call-1")], { stopReason: "toolUse" }),
  );
  oversized.message(toolResult("call-1", "read", [{ type: "text", text: "x".repeat(8000) }]));
  cutPointCase("oversized-tool-result", [COMPACTION_TEST], oversized);

  // Every entry shape around the cut: metadata entries, bash executions, summaries, images, a
  // previous compaction and tool calls whose results follow them.
  const mixed = new Chain();
  mixed.other({ type: "model_change", provider: "anthropic", modelId: "claude-sonnet-4-5" });
  mixed.other({ type: "thinking_level_change", thinkingLevel: "high" });
  mixed.message(user("start ".repeat(30)));
  mixed.message(
    assistantMessage(
      [
        { type: "thinking", thinking: "plan ".repeat(40) },
        toolCall("read", { path: "src/a.ts" }, "r1"),
        toolCall("bash", { command: "ls" }, "b1"),
      ],
      { stopReason: "toolUse" },
    ),
  );
  mixed.message(toolResult("r1", "read", [{ type: "text", text: "content ".repeat(50) }, IMAGE]));
  mixed.message(toolResult("b1", "bash", [{ type: "text", text: "a\nb\n" }]));
  mixed.other({ type: "label", targetId: mixed.id(3), label: "checkpoint" });
  mixed.message(bash("make", "built ".repeat(60)));
  mixed.other({ type: "branch_summary", fromId: "elsewhere", summary: "explored ".repeat(20) });
  mixed.message(assistant("summary of work ".repeat(10)));
  mixed.other({ type: "custom", customType: "state", data: { n: 1 } });
  mixed.custom([{ type: "text", text: "injected context ".repeat(10) }]);
  mixed.message(user("next step"));
  mixed.message(
    assistantMessage([toolCall("edit", { path: "src/a.ts", edits: [] }, "e1")], {
      stopReason: "toolUse",
    }),
  );
  mixed.message(toolResult("e1", "edit", [{ type: "text", text: "edited" }]));
  mixed.other({ type: "session_info", name: "named" });
  mixed.message(assistant("done ".repeat(20)));
  cutPointCase("mixed-shapes", [COMPACTION_TEST], mixed);
}

/** A preparation as JSON: upstream's file-operation sets become arrays in insertion order. */
function preparationJson(prepared: unknown): Json {
  if (prepared === undefined) {
    return null;
  }
  const value = prepared as Record<string, unknown> & { fileOps: FileOps };
  return toJson({
    ...value,
    fileOps: {
      read: [...value.fileOps.read],
      written: [...value.fileOps.written],
      edited: [...value.fileOps.edited],
    },
  });
}

function preparation(
  name: string,
  tests: string[],
  entries: JsonObject[],
  settings: JsonObject,
): void {
  push(
    `prepare-compaction/${name}`,
    tests,
    { op: "prepareCompaction", entries, settings },
    preparationJson(prepareCompaction(entries, settings)),
  );
}

const DEFAULT_SETTINGS = { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 };
const keep = (keepRecentTokens: number): JsonObject => ({ ...DEFAULT_SETTINGS, keepRecentTokens });

function prepareCases(): void {
  const oversized = new Chain();
  oversized.message(user("old history"));
  oversized.message(assistant("old answer"));
  oversized.message(user("read the large file"));
  oversized.message(
    assistantMessage([toolCall("read", { path: "big.txt" }, "call-1")], { stopReason: "toolUse" }),
  );
  oversized.message(toolResult("call-1", "read", [{ type: "text", text: "x".repeat(8000) }]));
  preparation("oversized-tool-result", [COMPACTION_TEST], oversized.entries, keep(1000));

  const system = new Chain();
  system.message({
    role: "system",
    content: "",
    sections: { preamble: "current prompt" },
    timestamp: T0,
  });
  system.message(user("one long turn"));
  system.message(assistant("assistant suffix"));
  preparation("system-messages-are-not-history", [COMPACTION_TEST], system.entries, keep(1));

  const fit = new Chain();
  fit.message(user("user msg 1 (summarized by compaction1)"));
  fit.message(assistant("assistant msg 1"));
  const u2 = fit.message(user("user msg 2 - kept by compaction1"));
  fit.message(assistant("assistant msg 2"));
  fit.message(user("user msg 3 - kept by compaction1"));
  fit.message(assistant("assistant msg 3", { usage: usage(5000, 1000) }));
  fit.compaction("First summary", idOf(u2));
  fit.message(user("user msg 4 (new after compaction1)"));
  fit.message(assistant("assistant msg 4", { usage: usage(8000, 2000) }));
  preparation("repeated-compaction-still-fits", [COMPACTION_TEST], fit.entries, DEFAULT_SETTINGS);

  const moved = new Chain();
  moved.message(user("user msg 1 (summarized by compaction1)".repeat(4)));
  moved.message(assistant("assistant msg 1".repeat(4)));
  const m2 = moved.message(user("user msg 2 - kept by compaction1 ".repeat(12)));
  moved.message(assistant("assistant msg 2 ".repeat(12)));
  moved.message(user("user msg 3 - kept by compaction1 ".repeat(12)));
  moved.message(assistant("assistant msg 3 ".repeat(12), { usage: usage(5000, 1000) }));
  moved.compaction("First summary", idOf(m2), {
    details: { readFiles: ["docs/a.md", "src/x.ts"], modifiedFiles: ["src/y.ts"] },
  });
  moved.message(user("user msg 4 (new after compaction1) ".repeat(12)));
  moved.message(assistant("assistant msg 4 ".repeat(12), { usage: usage(8000, 2000) }));
  preparation("window-moves-past-kept-messages", [COMPACTION_TEST], moved.entries, keep(100));

  const hooked = new Chain();
  hooked.message(user("first ".repeat(40)));
  const h2 = hooked.message(user("second ".repeat(40)));
  hooked.compaction("extension summary", idOf(h2), {
    fromHook: true,
    details: { readFiles: ["ignored.ts"], modifiedFiles: ["ignored2.ts"] },
  });
  hooked.message(assistant("reply ".repeat(40)));
  hooked.message(user("third ".repeat(40)));
  hooked.message(assistant("final"));
  preparation(
    "previous-extension-compaction-files-ignored",
    [COMPACTION_TEST],
    hooked.entries,
    keep(1),
  );

  const compacted = new Chain();
  compacted.message(user("hello"));
  compacted.message(assistant("hi"));
  compacted.compaction("summary", compacted.id(0));
  preparation("already-compacted", [COMPACTION_TEST], compacted.entries, keep(1));

  preparation("empty-session", [COMPACTION_TEST], [], keep(1));

  const tools = new Chain();
  tools.message(user("Refactor the parser"));
  tools.message(
    assistantMessage(
      [
        { type: "text", text: "Reading files." },
        toolCall("read", { path: "src/parser.ts" }, "t1"),
        toolCall("read", { path: "src/lexer.ts" }, "t2"),
      ],
      { stopReason: "toolUse" },
    ),
  );
  tools.message(toolResult("t1", "read", [{ type: "text", text: "parser ".repeat(200) }]));
  tools.message(toolResult("t2", "read", [{ type: "text", text: "lexer ".repeat(200) }]));
  tools.message(
    assistantMessage(
      [
        toolCall("edit", { path: "src/parser.ts", edits: [{ oldText: "a", newText: "b" }] }, "t3"),
        toolCall("write", { path: "src/new.ts", content: "export {};\n" }, "t4"),
        toolCall("bash", { command: "npm test" }, "t5"),
        toolCall("read", { path: 42 }, "t6"),
      ],
      { stopReason: "toolUse" },
    ),
  );
  tools.message(toolResult("t3", "edit", [{ type: "text", text: "ok" }]));
  tools.message(toolResult("t4", "write", [{ type: "text", text: "ok" }]));
  tools.message(toolResult("t5", "bash", [{ type: "text", text: "pass ".repeat(100) }]));
  tools.message(toolResult("t6", "read", [{ type: "text", text: "bad path" }], { isError: true }));
  tools.message(
    toolResult("t7", "codemode", [{ type: "text", text: "script done" }], {
      nestedCalls: {
        calls: [
          { id: "t7/1", name: "read", arguments: { path: "src/nested.ts" }, status: "ok" },
          {
            id: "t7/2",
            name: "edit",
            arguments: { path: "src/lexer.ts", edits: [] },
            status: "ok",
          },
          { id: "t7/3", name: "write", argumentsBytes: 40_000, status: "ok" },
        ],
        complete: false,
      },
    }),
  );
  tools.message(assistant("Refactor done. ".repeat(20)));
  tools.message(user("Now document it"));
  tools.message(assistant("Documented. ".repeat(20)));
  for (const budget of [1, 50, 200, 400, 800, 1000, 100_000]) {
    preparation(
      `tool-calls-and-results/keep-${String(budget)}`,
      [COMPACTION_TEST],
      tools.entries,
      keep(budget),
    );
  }

  const mixed = new Chain();
  mixed.message(user("start ".repeat(30)));
  mixed.message(bash("make", "built ".repeat(60)));
  mixed.message(bash("secret", "hidden ".repeat(60), { excludeFromContext: true }));
  mixed.other({ type: "branch_summary", fromId: "elsewhere", summary: "explored ".repeat(20) });
  mixed.custom([{ type: "text", text: "injected ".repeat(20) }, IMAGE]);
  mixed.message(userBlocks({ type: "text", text: "see image" }, IMAGE));
  mixed.message(
    assistantMessage([
      { type: "thinking", thinking: "hmm ".repeat(50) },
      { type: "text", text: "seen" },
    ]),
  );
  mixed.other({ type: "custom", customType: "state", data: { n: 1 } });
  mixed.message(user(UNICODE));
  mixed.message(assistant("ok"));
  for (const budget of [1, 30, 100, 300, 1500, 100_000]) {
    preparation(
      `mixed-shapes/keep-${String(budget)}`,
      [COMPACTION_TEST],
      mixed.entries,
      keep(budget),
    );
  }

  // session-context-edit.test.ts L129-L364 (compaction-related cases), built with upstream's
  // in-memory SessionManager.
  const contextEdits = (
    name: string,
    build: (session: SessionManager) => void,
    settings: JsonObject,
  ): void => {
    uuidCounter = 0;
    const session = SessionManager.inMemory();
    build(session);
    const entries = branchOf(session);
    preparation(`context-edit/${name}`, [CONTEXT_EDIT_TEST], entries, settings);
    push(
      `estimate-projected/${name}`,
      [CONTEXT_EDIT_TEST],
      { op: "estimateProjectedContextTokens", entries },
      toJson(estimateProjectedContextTokens(buildSessionProjection(asEntries(entries)), entries)),
    );
  };
  const faux = (text: string, total = 11, input = 10): JsonObject => ({
    ...assistant(text),
    api: "faux",
    provider: "faux",
    model: "faux",
    usage: { ...usage(input, 1), totalTokens: total },
  });
  contextEdits(
    "repeated-compaction-before-older",
    (session) => {
      session.appendMessage({ role: "user", content: "summarized first", timestamp: T0 });
      const retained = session.appendMessage({ role: "user", content: "retained", timestamp: T0 });
      session.appendCompaction("first summary", retained, 100);
      session.appendMessage(faux("after first compaction") as never);
      session.appendCompaction("second summary", retained, 80);
      session.appendMessage({ role: "user", content: "new tail ".repeat(100), timestamp: T0 });
    },
    keep(1),
  );
  contextEdits(
    "pre-edit-usage-not-trusted",
    (session) => {
      const large = session.appendMessage({
        role: "user",
        content: "discarded input ".repeat(2000),
        timestamp: T0,
      });
      session.appendMessage(faux("small answer", 10_001, 10_000) as never);
      session.appendContextEdit(large, null);
    },
    keep(1),
  );
  contextEdits(
    "pre-edit-usage-all-omitted",
    (session) => {
      const large = session.appendMessage({
        role: "user",
        content: "discarded input ".repeat(2000),
        timestamp: T0,
      });
      const answer = session.appendMessage(faux("small answer", 10_001, 10_000) as never);
      session.appendContextEdit(large, null);
      session.appendContextEdit(answer, null);
    },
    keep(1),
  );
  contextEdits(
    "post-edit-usage-trusted",
    (session) => {
      const id = session.appendMessage({ role: "user", content: "original", timestamp: T0 });
      session.appendContextEdit(id, { content: "edited" });
      session.appendMessage(faux("answer", 4100, 4000) as never);
      session.appendMessage({ role: "user", content: "next", timestamp: T0 });
    },
    keep(1),
  );
  contextEdits(
    "post-edit-usage-after-compaction",
    (session) => {
      const id = session.appendMessage({ role: "user", content: "small input", timestamp: T0 });
      session.appendContextEdit(id, { content: "edited input" });
      session.appendMessage(faux("answer", 50_001, 50_000) as never);
      session.appendCompaction("small summary", id, 50_001);
    },
    keep(1),
  );
  contextEdits(
    "system-and-tools-in-edited-estimate",
    (session) => {
      session.appendMessage({
        role: "system",
        content: "system prompt ".repeat(3000),
        toolsAdded: [
          {
            name: "example",
            description: "tool declaration ".repeat(100),
            parameters: { type: "object", properties: {} },
          },
        ],
        timestamp: T0,
      } as never);
      const id = session.appendMessage({ role: "user", content: "ask", timestamp: T0 });
      session.appendMessage(faux("done") as never);
      session.appendContextEdit(id, { content: "ask" });
    },
    keep(1),
  );
  contextEdits(
    "boundary-replacement-not-advanced",
    (session) => {
      session.appendMessage({ role: "user", content: "old request", timestamp: T0 });
      session.appendMessage(faux("old answer") as never);
      const replaced = session.appendMessage({
        role: "user",
        content: "original input",
        timestamp: T0,
      });
      const answer = session.appendMessage(faux("answered original input") as never);
      session.appendContextEdit(replaced, { content: "NEW-INSTRUCTION ".repeat(100) });
      session.appendContextEdit(answer, null);
      session.appendCustomEntry("bookkeeping", { source: "test" });
    },
    keep(1),
  );
  contextEdits(
    "metadata-does-not-move-cut",
    (session) => {
      session.appendMessage({ role: "user", content: "old request", timestamp: T0 });
      session.appendMessage(faux("old answer") as never);
      session.appendCustomMessageEntry("next-work", "UNSENT-INSTRUCTION ".repeat(100), false);
      session.appendCustomEntry("bookkeeping", { source: "test" });
    },
    keep(1),
  );
  contextEdits(
    "omitted-custom-is-not-recovery",
    (session) => {
      session.appendMessage({
        role: "user",
        content: "unanswered input ".repeat(100),
        timestamp: T0,
      });
      const custom = session.appendCustomMessageEntry("temporary", "temporary context", false);
      session.appendContextEdit(custom, null);
    },
    keep(1),
  );
  contextEdits(
    "omitted-assistant-recovery-suffix",
    (session) => {
      session.appendMessage({
        role: "user",
        content: "recovery input ".repeat(100),
        timestamp: T0,
      });
      const attempt = session.appendMessage(faux("failed attempt") as never);
      session.appendContextEdit(attempt, null);
      session.appendCustomEntry("bookkeeping", { source: "test" });
    },
    keep(1),
  );
  contextEdits(
    "edited-model-content",
    (session) => {
      const omitted = session.appendMessage({
        role: "user",
        content: "OMIT-ME ".repeat(100),
        timestamp: T0,
      });
      session.appendMessage(faux("old answer ".repeat(100)) as never);
      session.appendContextEdit(omitted, null);
      session.appendMessage({ role: "user", content: "keep", timestamp: T0 });
      session.appendMessage(faux("suffix") as never);
    },
    keep(1),
  );
  contextEdits(
    "self-referencing-compaction",
    (session) => {
      session.appendMessage({ role: "user", content: "discarded", timestamp: T0 });
      session.appendCompaction("exact handoff", null, 100);
      session.appendMessage({ role: "user", content: "after ".repeat(30), timestamp: T0 });
      session.appendMessage(faux("reply ".repeat(30)) as never);
    },
    keep(1),
  );
  contextEdits(
    "compaction-across-branch-point",
    (session) => {
      session.appendMessage({ role: "user", content: "shared root ".repeat(20), timestamp: T0 });
      const fork = session.appendMessage(faux("shared answer ".repeat(20)) as never);
      session.appendMessage({
        role: "user",
        content: "abandoned branch ".repeat(20),
        timestamp: T0,
      });
      session.appendMessage(faux("abandoned answer") as never);
      session.branch(fork);
      session.appendMessage({ role: "user", content: "active branch ".repeat(20), timestamp: T0 });
      session.appendMessage(faux("active answer ".repeat(20)) as never);
      session.appendMessage({ role: "user", content: "latest", timestamp: T0 });
      session.appendMessage(faux("latest answer") as never);
    },
    keep(30),
  );
}

function largeSessionCases(): void {
  // Upstream's "Large session fixture" cases read test/fixtures/large-session.jsonl, a version-1
  // file (ovo rejects pre-v3 files) that CI does not check out. The same properties are exercised on
  // a synthetic long session built here: 60 tool-using turns with reads, edits and bash runs of
  // varying size, then every operation of those cases on it.
  uuidCounter = 0;
  const session = SessionManager.inMemory();
  for (let turn = 0; turn < 60; turn += 1) {
    const n = String(turn);
    session.appendMessage({
      role: "user",
      content: `Task ${n}: ${"describe the change ".repeat(turn % 7)}`,
      timestamp: T0,
    });
    const calls = [
      toolCall("read", { path: `src/module${String(turn % 9)}.ts` }, `r${n}`),
      ...(turn % 3 === 0
        ? [toolCall("edit", { path: `src/module${String(turn % 5)}.ts`, edits: [] }, `e${n}`)]
        : []),
      ...(turn % 4 === 0 ? [toolCall("bash", { command: `npm test -- ${n}` }, `b${n}`)] : []),
    ];
    session.appendMessage(
      assistantMessage([{ type: "text", text: `Working on ${n}.` }, ...calls], {
        stopReason: "toolUse",
        usage: usage(1000 * (turn + 1), 100),
      }) as never,
    );
    for (const call of calls) {
      const id = idOf(call);
      const name = typeof call["name"] === "string" ? call["name"] : "";
      session.appendMessage(
        toolResult(id, name, [
          { type: "text", text: `${name} output ${n} `.repeat(10 + ((turn * 37) % 120)) },
        ]) as never,
      );
    }
    session.appendMessage(
      assistant(`Done with task ${n}. ${"Notes. ".repeat(turn % 11)}`, {
        usage: usage(1000 * (turn + 1) + 500, 80),
      }) as never,
    );
    if (turn % 20 === 19) {
      session.appendThinkingLevelChange("high");
    }
  }
  const entries = branchOf(session);
  const end = entries.length;
  const budgets = [20_000, 5000, 1000, 100];
  const settings = [DEFAULT_SETTINGS, keep(5000), keep(1000)];
  cases.push({
    name: "large-session",
    input: { upstreamTests: [COMPACTION_TEST], op: "largeSession", entries, budgets, settings },
    expected: asObject(
      toJson({
        cutPoints: budgets.map((budget) => findCutPoint(asEntries(entries), 0, end, budget)),
        preparations: settings.map((value) => preparationJson(prepareCompaction(entries, value))),
      }),
    ),
    classes: [],
  });
}

const serialize = (name: string, tests: string[], messages: JsonObject[]): void => {
  const llm = convertToLlm(messages as never);
  push(
    `serialize-conversation/${name}`,
    tests,
    { op: "serializeConversation", messages },
    { llm: toJson(llm), text: serializeConversation(llm) },
  );
};

function serializationCases(): void {
  serialize(
    "long-tool-result",
    [SERIALIZATION_TEST],
    [toolResult("tc1", "read", [{ type: "text", text: "x".repeat(5000) }])],
  );
  serialize(
    "short-tool-result",
    [SERIALIZATION_TEST],
    [toolResult("tc1", "read", [{ type: "text", text: "x".repeat(1500) }])],
  );
  serialize(
    "long-user-and-assistant",
    [SERIALIZATION_TEST],
    [userBlocks({ type: "text", text: "y".repeat(5000) }), assistant("y".repeat(5000))],
  );
  serialize(
    "thinking-omitted",
    [SERIALIZATION_TEST],
    [
      assistantMessage(
        [
          { type: "thinking", thinking: "private reasoning", thinkingSignature: "sig" },
          { type: "text", text: "visible reply" },
          toolCall("read", { path: "a.ts" }, "tc1"),
        ],
        { stopReason: "toolUse" },
      ),
    ],
  );
  // 1999 ASCII characters then an astral character: the 2000-unit cut falls inside the surrogate
  // pair (sliceHead keeps whole pairs).
  serialize(
    "surrogate-at-truncation",
    [SERIALIZATION_TEST],
    [
      toolResult("tc1", "read", [{ type: "text", text: `${"a".repeat(1999)}😀${"b".repeat(10)}` }]),
      toolResult("tc2", "read", [{ type: "text", text: `${"a".repeat(1999)}😀` }]),
    ],
  );
  serialize(
    "every-role",
    [SERIALIZATION_TEST],
    [
      user("plain string"),
      userBlocks({ type: "text", text: "first" }, IMAGE, { type: "text", text: "second" }),
      user(""),
      assistantMessage([
        { type: "text", text: "one" },
        { type: "text", text: "two" },
        toolCall("bash", { command: 'echo "hi"\n', timeout: 5 }, "b1"),
        toolCall(
          "edit",
          { path: "ü.ts", edits: [{ oldText: "a\tb", newText: "c" }], extra: null },
          "e1",
        ),
        toolCall("noargs", {}, "n1"),
      ]),
      assistantMessage([{ type: "thinking", thinking: "only thinking" }]),
      assistantMessage([]),
      toolResult("b1", "bash", [
        { type: "text", text: "hi" },
        IMAGE,
        { type: "text", text: "tail" },
      ]),
      toolResult("e1", "edit", [IMAGE]),
      bash("ls -la", "total 0\n"),
      bash("make", "", { exitCode: 2 }),
      bash("sleep 9", "partial", { cancelled: true, exitCode: null }),
      bash("cat big", "head", { truncated: true, fullOutputPath: "/tmp/out.txt" }),
      bash("secret", "hidden", { excludeFromContext: true }),
      {
        role: "custom",
        customType: "note",
        content: "custom string",
        display: true,
        timestamp: T0,
      },
      {
        role: "custom",
        customType: "note",
        content: [{ type: "text", text: "custom block" }],
        display: false,
        timestamp: T0,
      },
      { role: "branchSummary", summary: "branch work", fromId: "x", timestamp: T0 },
      { role: "compactionSummary", summary: "old work", tokensBefore: 9, timestamp: T0 },
      { role: "system", content: "system text", timestamp: T0 },
      user(UNICODE),
    ],
  );
}

const ops = (name: string, tests: string[], messages: JsonObject[]): void => {
  const fileOps = createFileOps();
  for (const message of messages) {
    extractFileOpsFromMessage(message, fileOps);
  }
  const lists = computeFileLists(fileOps);
  push(
    `file-ops/${name}`,
    tests,
    { op: "fileOps", messages },
    {
      fileOps: {
        read: [...fileOps.read],
        written: [...fileOps.written],
        edited: [...fileOps.edited],
      },
      lists,
      formatted: formatFileOperations(lists.readFiles, lists.modifiedFiles),
    },
  );
};

function fileOpsCases(): void {
  ops(
    "nested-calls",
    [NESTED_CALLS_TEST],
    [
      toolResult("codemode-1", "codemode", [], {
        nestedCalls: {
          calls: [
            { id: "codemode-1/1", name: "read", arguments: { path: "a.ts" }, status: "ok" },
            {
              id: "codemode-1/2",
              name: "edit",
              arguments: { path: "b.ts", edits: [] },
              status: "ok",
            },
            { id: "codemode-1/3", name: "write", argumentsBytes: 40_000, status: "ok" },
          ],
          complete: false,
        },
      }),
    ],
  );
  ops(
    "sorting-and-dedup",
    [NESTED_CALLS_TEST],
    [
      assistantMessage([
        toolCall("read", { path: "z.ts" }, "1"),
        toolCall("read", { path: "a.ts" }, "2"),
        toolCall("read", { path: "Z.ts" }, "3"),
        toolCall("read", { path: "\uFF61wide.ts" }, "4"),
        toolCall("read", { path: "😀astral.ts" }, "5"),
        toolCall("read", { path: "a.ts" }, "6"),
        toolCall("write", { path: "a.ts", content: "" }, "7"),
        toolCall("edit", { path: "m.ts", edits: [] }, "8"),
        toolCall("write", { path: "m.ts", content: "" }, "9"),
        toolCall("read", { path: "" }, "10"),
        toolCall("read", { file: "nopath.ts" }, "11"),
        toolCall("grep", { path: "src" }, "12"),
        toolCall("read", { path: ["array"] }, "13"),
      ]),
      user("not a tool"),
      toolResult("1", "read", [{ type: "text", text: "no nested calls" }]),
    ],
  );
  ops("no-operations", [NESTED_CALLS_TEST], [user("hello"), assistant("hi")]);

  const responses = [
    assistant("fine"),
    assistant("", { stopReason: "error", errorMessage: "boom" }),
    assistant("", { stopReason: "error", errorMessage: "" }),
    assistant("", { stopReason: "error" }),
    assistant("partial", { stopReason: "length" }),
    assistant("", { stopReason: "aborted" }),
    assistantMessage([toolCall("read", {}, "x")], { stopReason: "toolUse" }),
  ];
  for (const label of ["Summarization", "Turn prefix summarization", "Branch summarization"]) {
    push(
      `summarization-failure/${label}`,
      [REASONING_TEST],
      { op: "getSummarizationFailure", label, responses },
      responses.map((response) => getSummarizationFailure(response, label) ?? null),
    );
  }
}

// ---------------------------------------------------------------------------------------------
// Summarization calls through a recording stream function
// ---------------------------------------------------------------------------------------------

type Recorder = {
  requests: Json[];
  callbacks: Json[];
  streamFn: (
    model: { id: string },
    context: unknown,
    options?: Record<string, unknown>,
  ) => EventStream;
  retryCallbacks: Record<string, (...args: unknown[]) => void>;
};

function recorder(responses: JsonObject[]): Recorder {
  const requests: Json[] = [];
  const callbacks: Json[] = [];
  let index = 0;
  return {
    requests,
    callbacks,
    streamFn: (model, context, options) => {
      requests.push(
        toJson({
          model: model.id,
          context,
          options: {
            reasoning: options?.["reasoning"],
            sessionId: options?.["sessionId"],
            cacheRetention: options?.["cacheRetention"],
            apiKey: options?.["apiKey"],
            toolChoice: options?.["toolChoice"],
          },
        }),
      );
      const scripted = responses[index] ?? responses.at(-1);
      index += 1;
      if (scripted === undefined) {
        throw new Error("generator: no scripted summarization response");
      }
      const message = structuredClone(scripted);
      const stream = piAi.createAssistantMessageEventStream();
      queueMicrotask(() => {
        const reason = message["stopReason"];
        if (reason === "error" || reason === "aborted") {
          stream.push({ type: "error", reason, error: message });
        } else {
          stream.push({ type: "done", reason, message });
        }
      });
      return stream;
    },
    retryCallbacks: {
      onRetryScheduled: (attempt, maxAttempts, delayMs, errorMessage) => {
        callbacks.push(toJson({ type: "scheduled", attempt, maxAttempts, delayMs, errorMessage }));
      },
      onRetryAttemptStart: () => {
        callbacks.push({ type: "attemptStart" });
      },
      onRetryFinished: (success, attempt, finalError) => {
        callbacks.push(toJson({ type: "finished", success, attempt, finalError }));
      },
    },
  };
}

function model(options: JsonObject = {}): JsonObject {
  return {
    id: "summary-model",
    name: "Summary Model",
    api: "anthropic-messages",
    provider: "anthropic",
    baseUrl: "https://api.anthropic.com",
    reasoning: false,
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 200_000,
    maxTokens: 8192,
    ...options,
  };
}

function summaryResponse(text: string, options: JsonObject = {}): JsonObject {
  return assistant(text, { usage: usage(10, 10), ...options });
}

type CompactCase = {
  name: string;
  tests: string[];
  preparation: JsonObject;
  model?: JsonObject;
  customInstructions?: string;
  thinkingLevel?: string;
  sessionId?: string;
  retry?: JsonObject;
  responses: JsonObject[];
};

const NO_FILE_OPS = { read: [], written: [], edited: [] };
const SPLIT_SETTINGS = { enabled: true, reserveTokens: 2000, keepRecentTokens: 20 };
const summarize = [user("Summarize this.")];

async function compactCase(spec: CompactCase): Promise<void> {
  uuidCounter = 0;
  const record = recorder(spec.responses);
  const prepared = spec.preparation;
  const fileOps = asObject(prepared["fileOps"] ?? NO_FILE_OPS);
  const set = (key: string): Set<string> =>
    new Set(
      ((fileOps[key] as Json[] | undefined) ?? []).filter(
        (item): item is string => typeof item === "string",
      ),
    );
  const upstreamPreparation = {
    ...prepared,
    fileOps: { read: set("read"), written: set("written"), edited: set("edited") },
  };
  let result: Json = null;
  let error: Json = null;
  try {
    result = toJson(
      await compact(
        upstreamPreparation as never,
        (spec.model ?? model()) as never,
        "test-key",
        undefined,
        spec.customInstructions,
        new AbortController().signal,
        spec.thinkingLevel as never,
        record.streamFn as never,
        undefined,
        spec.retry as never,
        record.retryCallbacks,
        spec.sessionId,
      ),
    );
  } catch (error_: unknown) {
    error = error_ instanceof Error ? error_.message : String(error_);
  }
  cases.push({
    name: `compact/${spec.name}`,
    input: {
      upstreamTests: spec.tests,
      op: "compact",
      preparation: prepared,
      model: spec.model ?? model(),
      apiKey: "test-key",
      customInstructions: spec.customInstructions ?? null,
      thinkingLevel: spec.thinkingLevel ?? null,
      sessionId: spec.sessionId ?? null,
      retry: spec.retry ?? null,
      responses: spec.responses,
      t0: T0,
    },
    expected: asObject(
      toJson({ requests: record.requests, callbacks: record.callbacks, result, error }),
    ),
    classes: [],
  });
}

function splitPreparation(extra: JsonObject = {}): JsonObject {
  return {
    firstKeptEntryId: "entry-keep",
    messagesToSummarize: [],
    turnPrefixMessages: summarize,
    isSplitTurn: true,
    tokensBefore: 100,
    fileOps: NO_FILE_OPS,
    settings: SPLIT_SETTINGS,
    ...extra,
  };
}

function historyPreparation(extra: JsonObject = {}): JsonObject {
  return {
    firstKeptEntryId: "entry-keep",
    messagesToSummarize: [
      user("Please add logging"),
      assistantMessage(
        [{ type: "text", text: "Reading." }, toolCall("read", { path: "src/log.ts" }, "r1")],
        { stopReason: "toolUse" },
      ),
      toolResult("r1", "read", [{ type: "text", text: "export const log = () => {};" }]),
      { role: "compactionSummary", summary: "older", tokensBefore: 3, timestamp: T0 },
      bash("npm test", "ok"),
    ],
    turnPrefixMessages: [],
    isSplitTurn: false,
    tokensBefore: 600,
    fileOps: {
      read: ["src/log.ts", "src/util.ts"],
      written: ["src/new.ts"],
      edited: ["src/util.ts"],
    },
    settings: DEFAULT_SETTINGS,
    ...extra,
  };
}

const retry = (maxRetries: number, enabled = true): JsonObject => ({
  enabled,
  maxRetries,
  baseDelayMs: 0,
});

async function compactCases(): Promise<void> {
  const ok = [summaryResponse("## Goal\nTest summary")];
  await compactCase({
    name: "history",
    tests: [REASONING_TEST],
    preparation: historyPreparation(),
    responses: ok,
  });
  await compactCase({
    name: "history-update-with-previous-summary",
    tests: [REASONING_TEST],
    preparation: historyPreparation({ previousSummary: "## Goal\nEarlier goal" }),
    customInstructions: "focus on tests",
    responses: ok,
  });
  await compactCase({
    name: "split-turn-previous-summary-no-history",
    tests: [REASONING_TEST],
    preparation: splitPreparation({ previousSummary: "previous checkpoint" }),
    responses: ok,
  });
  await compactCase({
    name: "split-turn-custom-instructions",
    tests: [REASONING_TEST],
    preparation: splitPreparation({ previousSummary: "previous checkpoint" }),
    customInstructions: "keep migration decisions",
    responses: ok,
  });
  await compactCase({
    name: "split-turn-no-prior-history",
    tests: [REASONING_TEST],
    preparation: splitPreparation(),
    responses: ok,
  });
  await compactCase({
    name: "split-turn-with-history-combines-usage",
    tests: [REASONING_TEST],
    preparation: splitPreparation({
      messagesToSummarize: summarize,
      tokensBefore: 600_000,
      settings: DEFAULT_SETTINGS,
      fileOps: { read: ["b.ts"], written: [], edited: ["a.ts"] },
    }),
    customInstructions: "be brief",
    responses: [
      summaryResponse("history text", {
        usage: { ...usage(10, 10), cost: { ...ZERO_COST, totalFromProvider: true } },
      }),
      summaryResponse("prefix text", {
        usage: { ...usage(7, 3, 2, 1), cacheWrite1h: 1, reasoning: 2 },
      }),
    ],
  });
  for (const [level, reasoning] of [
    ["medium", true],
    ["off", true],
    ["xhigh", true],
    ["medium", false],
  ] as const) {
    await compactCase({
      name: `reasoning-${level}-${reasoning ? "reasoning-model" : "plain-model"}`,
      tests: [REASONING_TEST],
      preparation: historyPreparation(),
      model: model({ reasoning, id: reasoning ? "reasoning-model" : "non-reasoning-model" }),
      thinkingLevel: level,
      responses: ok,
    });
  }
  await compactCase({
    name: "caller-session-id",
    tests: [REASONING_TEST],
    preparation: splitPreparation({ messagesToSummarize: summarize }),
    sessionId: "current-routing-session",
    responses: ok,
  });
  await compactCase({
    name: "history-tool-call-rejected",
    tests: [REASONING_TEST],
    preparation: historyPreparation(),
    responses: [
      assistantMessage([toolCall("read", { path: "README.md" }, "tool-call-1")], {
        stopReason: "toolUse",
      }),
    ],
  });
  await compactCase({
    name: "turn-prefix-tool-call-rejected",
    tests: [REASONING_TEST],
    preparation: splitPreparation(),
    responses: [
      assistantMessage([toolCall("read", { path: "README.md" }, "tool-call-1")], {
        stopReason: "toolUse",
      }),
    ],
  });
  await compactCase({
    name: "history-length-rejected",
    tests: [
      REASONING_TEST,
      "packages/coding-agent/test/suite/regressions/7048-compaction-truncated-summary.test.ts",
    ],
    preparation: historyPreparation(),
    responses: [summaryResponse("partial", { stopReason: "length" })],
  });
  await compactCase({
    name: "turn-prefix-length-rejected",
    tests: [REASONING_TEST],
    preparation: splitPreparation(),
    responses: [summaryResponse("partial", { stopReason: "length" })],
  });
  await compactCase({
    name: "history-error",
    tests: [REASONING_TEST],
    preparation: historyPreparation(),
    responses: [summaryResponse("", { stopReason: "error", errorMessage: "insufficient_quota" })],
  });
  await compactCase({
    name: "history-error-without-message",
    tests: [REASONING_TEST],
    preparation: historyPreparation(),
    responses: [summaryResponse("", { stopReason: "error" })],
  });
  await compactCase({
    name: "aborted-response-text-kept",
    tests: [REASONING_TEST],
    preparation: historyPreparation(),
    responses: [summaryResponse("partial before abort", { stopReason: "aborted" })],
  });
  const transient = summaryResponse("", { stopReason: "error", errorMessage: "terminated" });
  const retryTest =
    "packages/coding-agent/test/suite/regressions/6647-compaction-retries-transient-stream-drop.test.ts";
  await compactCase({
    name: "retry-transient-then-success",
    tests: [retryTest],
    preparation: splitPreparation(),
    retry: retry(3),
    responses: [transient, transient, summaryResponse("recovered summary")],
  });
  await compactCase({
    name: "retry-non-retryable",
    tests: [retryTest],
    preparation: splitPreparation(),
    retry: retry(3),
    responses: [summaryResponse("", { stopReason: "error", errorMessage: "insufficient_quota" })],
  });
  await compactCase({
    name: "retry-disabled",
    tests: [retryTest],
    preparation: splitPreparation(),
    retry: retry(3, false),
    responses: [transient],
  });
  await compactCase({
    name: "retry-exhausted",
    tests: [retryTest],
    preparation: splitPreparation(),
    retry: retry(2),
    responses: [transient, transient, transient],
  });
}

async function completeSummarizationCase(): Promise<void> {
  uuidCounter = 0;
  const record = recorder([summaryResponse("done")]);
  const context = {
    messages: [
      { role: "system", content: "Summarize", timestamp: T0 },
      { role: "user", content: [{ type: "text", text: "hello" }], timestamp: T0 },
    ],
  };
  const options = {
    sessionId: "current-routing-session",
    cacheRetention: "long",
    toolChoice: "auto",
  };
  const response = await completeSummarization(model(), context, options, record.streamFn);
  cases.push({
    name: "complete-summarization/caller-routing-and-tool-choice",
    input: {
      upstreamTests: [REASONING_TEST],
      op: "completeSummarization",
      model: model(),
      context,
      options,
      responses: [summaryResponse("done")],
    },
    expected: asObject(toJson({ requests: record.requests, result: response })),
    classes: [],
  });
}

// ---------------------------------------------------------------------------------------------
// Branch summarization
// ---------------------------------------------------------------------------------------------

function branchTree(): { session: SessionManager; ids: Record<string, string> } {
  uuidCounter = 0;
  const ids: Record<string, string> = {};
  const session = SessionManager.inMemory();
  ids["u1"] = session.appendMessage({ role: "user", content: "Investigate login", timestamp: T0 });
  ids["a1"] = session.appendMessage(
    assistantMessage(
      [{ type: "text", text: "Looking." }, toolCall("read", { path: "src/login.ts" }, "r1")],
      {
        stopReason: "toolUse",
      },
    ) as never,
  );
  ids["t1"] = session.appendMessage(
    toolResult("r1", "read", [{ type: "text", text: "login code" }]) as never,
  );
  ids["a2"] = session.appendMessage(assistant("Found the bug.") as never);
  // Branch A (abandoned): an edit, a label, a nested branch summary and a compaction.
  ids["uA"] = session.appendMessage({ role: "user", content: "Fix it in place", timestamp: T0 });
  ids["aA"] = session.appendMessage(
    assistantMessage([toolCall("edit", { path: "src/login.ts", edits: [] }, "e1")], {
      stopReason: "toolUse",
    }) as never,
  );
  ids["tA"] = session.appendMessage(
    toolResult("e1", "edit", [{ type: "text", text: "edited" }]) as never,
  );
  session.appendLabelChange(ids["aA"], "edit point");
  ids["cA"] = session.appendCustomMessageEntry("note", "custom note in branch", true, { k: 1 });
  ids["sA"] = session.appendCompaction("compacted part of branch A", ids["uA"], 500, {
    readFiles: ["docs/x.md"],
    modifiedFiles: ["src/old.ts"],
  });
  ids["lastA"] = session.appendMessage(assistant("Branch A done.") as never);
  // Branch B from a2.
  session.branch(ids["a2"]);
  ids["uB"] = session.appendMessage({ role: "user", content: "Rewrite instead", timestamp: T0 });
  ids["bsB"] = session.branchWithSummary(ids["uB"], "earlier branch summary", {
    readFiles: ["src/b.ts"],
    modifiedFiles: ["src/c.ts"],
  });
  ids["aB"] = session.appendMessage(assistant("Rewritten.") as never);
  ids["eB"] = session.appendContextEdit(ids["aB"], { content: "Rewritten (edited)." });
  ids["hB"] = session.branchWithSummary(
    ids["eB"],
    "extension summary",
    { readFiles: ["hook.ts"], modifiedFiles: [] },
    true,
  );
  ids["lastB"] = session.appendMessage(assistant("Branch B done.") as never);
  return { session, ids };
}

const ts = (n: number): string => new Date(n).toISOString();

function branchCases(): void {
  const { session, ids } = branchTree();
  const all = session.getEntries().map((entry) => asObject(toJson(entry)));
  const pairs: Array<[string | null, string]> = [
    [ids["lastA"] ?? null, ids["lastB"] ?? ""],
    [ids["lastB"] ?? null, ids["lastA"] ?? ""],
    [ids["lastA"] ?? null, ids["u1"] ?? ""],
    [ids["lastA"] ?? null, ids["lastA"] ?? ""],
    [ids["a2"] ?? null, ids["lastA"] ?? ""],
    [null, ids["lastA"] ?? ""],
  ];
  push(
    "collect-entries/tree",
    [BRANCH_TEST],
    {
      op: "collectEntriesForBranchSummary",
      entries: all,
      queries: pairs.map(([oldLeafId, targetId]) => ({ oldLeafId, targetId })),
    },
    pairs.map(([oldLeafId, targetId]) =>
      toJson(collectEntriesForBranchSummary(session, oldLeafId, targetId)),
    ),
  );

  const prepareBranch = (name: string, entries: JsonObject[], budgets: number[]): void => {
    push(
      `prepare-branch-entries/${name}`,
      [BRANCH_TEST],
      { op: "prepareBranchEntries", entries, budgets },
      budgets.map((budget) => {
        const prepared = prepareBranchEntries(asEntries(entries), budget) as unknown as {
          messages: unknown;
          fileOps: FileOps;
          totalTokens: number;
        };
        return toJson({
          messages: prepared.messages,
          fileOps: {
            read: [...prepared.fileOps.read],
            written: [...prepared.fileOps.written],
            edited: [...prepared.fileOps.edited],
          },
          totalTokens: prepared.totalTokens,
        });
      }),
    );
  };
  const branchA = collectEntriesForBranchSummary(
    session,
    ids["lastA"] ?? null,
    ids["lastB"] ?? "",
  ).entries.map((entry) => asObject(toJson(entry)));
  const branchB = collectEntriesForBranchSummary(
    session,
    ids["lastB"] ?? null,
    ids["lastA"] ?? "",
  ).entries.map((entry) => asObject(toJson(entry)));
  prepareBranch("branch-a", branchA, [0, 1, 5, 10, 20, 50, 1000]);
  prepareBranch("branch-b", branchB, [0, 3, 8, 1000]);
  const edited: JsonObject[] = [
    {
      type: "message",
      id: "u1",
      parentId: null,
      timestamp: ts(1),
      message: { role: "user", content: "Investigate login", timestamp: 1 },
    },
    {
      type: "message",
      id: "failed",
      parentId: "u1",
      timestamp: ts(2),
      message: assistant("FAILED_ATTEMPT", { stopReason: "error", errorMessage: "lost" }),
    },
    {
      type: "context_edit",
      id: "e1",
      parentId: "failed",
      timestamp: ts(3),
      targetId: "failed",
      replacement: null,
    },
    {
      type: "message",
      id: "ok",
      parentId: "e1",
      timestamp: ts(4),
      message: assistant("ORIGINAL_TEXT"),
    },
    {
      type: "context_edit",
      id: "e2",
      parentId: "ok",
      timestamp: ts(5),
      targetId: "ok",
      replacement: { content: "REPLACED_TEXT" },
    },
  ];
  prepareBranch("context-edits", edited, [0]);
}

type BranchCase = {
  name: string;
  entries: JsonObject[];
  model?: JsonObject;
  options?: JsonObject;
  responses: JsonObject[];
};

async function branchSummaryCase(spec: BranchCase): Promise<void> {
  uuidCounter = 0;
  const record = recorder(spec.responses);
  const result = await generateBranchSummary(asEntries(spec.entries), {
    model: (spec.model ?? model()) as never,
    signal: new AbortController().signal,
    streamFn: record.streamFn as never,
    ...spec.options,
  });
  cases.push({
    name: `generate-branch-summary/${spec.name}`,
    input: {
      upstreamTests: [BRANCH_TEST],
      op: "generateBranchSummary",
      entries: spec.entries,
      model: spec.model ?? model(),
      options: spec.options ?? {},
      responses: spec.responses,
      t0: T0,
    },
    expected: asObject(toJson({ requests: record.requests, result })),
    classes: [],
  });
}

async function branchSummaryCases(): Promise<void> {
  const { session, ids } = branchTree();
  const branchA = collectEntriesForBranchSummary(
    session,
    ids["lastA"] ?? null,
    ids["lastB"] ?? "",
  ).entries.map((entry) => asObject(toJson(entry)));
  const single: JsonObject[] = [
    {
      type: "message",
      id: "branch-user",
      parentId: null,
      timestamp: new Date(1).toISOString(),
      message: { role: "user", content: "Abandoned request", timestamp: 1 },
    },
  ];
  const ok = [summaryResponse("summary")];
  await branchSummaryCase({
    name: "branch-a",
    entries: branchA,
    responses: [summaryResponse("## Goal\nFix login")],
  });
  for (const [level, reasoning] of [
    ["xhigh", true],
    ["off", true],
    ["high", false],
  ] as const) {
    await branchSummaryCase({
      name: `reasoning-${level}-${reasoning ? "reasoning-model" : "plain-model"}`,
      entries: single,
      model: model({ reasoning }),
      options: { thinkingLevel: level },
      responses: ok,
    });
  }
  await branchSummaryCase({
    name: "custom-instructions",
    entries: single,
    options: { customInstructions: "focus on tests" },
    responses: ok,
  });
  await branchSummaryCase({
    name: "replace-instructions",
    entries: single,
    options: { customInstructions: "Only list files.", replaceInstructions: true },
    responses: ok,
  });
  await branchSummaryCase({
    name: "tool-call-rejected",
    entries: single,
    responses: [
      assistantMessage([toolCall("read", { path: "README.md" }, "tool-call-1")], {
        stopReason: "toolUse",
      }),
    ],
  });
  await branchSummaryCase({
    name: "length-rejected",
    entries: single,
    responses: [summaryResponse("partial", { stopReason: "length" })],
  });
  await branchSummaryCase({
    name: "error",
    entries: single,
    responses: [summaryResponse("", { stopReason: "error", errorMessage: "overloaded" })],
  });
  await branchSummaryCase({
    name: "aborted",
    entries: single,
    responses: [summaryResponse("", { stopReason: "aborted" })],
  });
  await branchSummaryCase({
    name: "empty-summary-text",
    entries: single,
    responses: [summaryResponse("")],
  });
  await branchSummaryCase({ name: "nothing-to-summarize", entries: [], responses: ok });
  await branchSummaryCase({
    name: "token-budget",
    entries: branchA,
    model: model({ contextWindow: 30 }),
    options: { reserveTokens: 10 },
    responses: ok,
  });
  await branchSummaryCase({
    name: "default-context-window",
    entries: single,
    model: model({ contextWindow: 0 }),
    responses: ok,
  });
}

// ---------------------------------------------------------------------------------------------

estimateCases();
cutPointCases();
prepareCases();
largeSessionCases();
serializationCases();
fileOpsCases();
await compactCases();
await completeSummarizationCase();
branchCases();
await branchSummaryCases();

const path = "vectors/harness/compaction.json";
writeFileSync(
  path,
  `${JSON.stringify({ generator: { script: SCRIPT, node: process.version, upstream: UPSTREAM }, cases }, null, 2)}\n`,
);
console.log(`${path}: ${String(cases.length)} cases`);
