/// <reference types="node" />
/* oxlint-disable no-await-in-loop -- scenarios and steps run strictly in order */
/* oxlint-disable no-restricted-types -- JSON data uses null for JS null */
/* oxlint-disable no-unsafe-type-assertion -- generator-authored entries and messages are narrowed to the upstream parameter types */
import crypto from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { findPackageJSON, syncBuiltinESMExports } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { pathToFileURL } from "node:url";

import {
  createAgentSession,
  createAgentSessionRuntime,
  DefaultResourceLoader,
  ModelRuntime,
  SessionManager,
  SettingsManager,
} from "pi-coding-agent-1.7.0";
import type {
  AgentSession,
  AgentSessionEvent,
  AgentSessionRuntime,
  CreateAgentSessionRuntimeFactory,
} from "pi-coding-agent-1.7.0";

// Session-runtime vectors: upstream's real `createAgentSessionRuntime` (`core/agent-session-runtime.ts`)
// over `createAgentSession` (`core/sdk.ts`) from `@earendil-works/pi-coding-agent@1.7.0` (alias
// `pi-coding-agent-1.7.0`), with upstream's faux provider and the real built-in tools in a temporary
// directory, set up as `generate-harness.ts` sets up a print-mode session (in-memory settings, no
// extensions, skills, prompt templates, themes or context files, a file-backed session in a custom
// session directory). Every step runs on `runtime.session` (tree navigation, session names, fork
// messages, prompts, manual compaction, retry cancellation).
//
// 1.8.0 is younger than the 7-day dependency cooldown. Between v1.7.0 and fc505649 the code these
// vectors exercise is identical except (a) `navigateTree` to a user or custom message: fc505649
// summarizes from the old leaf to the target's parent and treats only "target is the leaf and stays
// the leaf" as a no-op (#12576); (b) `collectEntriesForBranchSummary(…, null)`; (c) the runtime's
// custom session directory (#12702). No case navigates to a user or custom message on the old
// branch with a summary, or to a user message at the leaf; those paths are covered by Rust tests
// written from fc505649 (see the lane report).
//
// Determinism (as generate-harness.ts): `Date` frozen at `T0` (+`at` per step), TZ=UTC; counter
// `crypto.randomUUID` (entry ids); zero-filled `getRandomValues` (pi-ai `uuidv7`: session ids are
// recorded in creation order as `sessionIds` for the replay's id source); faux provider `faux`,
// api `faux-harness`, `tokenSize` 4..4, every scripted message built with timestamp `T0`; one
// temporary root of exactly 128 characters per scenario, written `$ROOT`; `durationMs` recorded
// as 0. Each scripted response is served by a factory that records its request (context and the
// `reasoning`/`sessionId` options); a step's `during` action runs inside the factory of the step's
// first scripted response, before it returns, so it observes the operation in flight.

process.env["TZ"] = "UTC";

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
type JsonObject = Record<string, Json>;
type Case = { name: string; input: JsonObject; expected: JsonObject; classes: string[] };

const UPSTREAM = "@earendil-works/pi-coding-agent@1.7.0";
const SCRIPT = "scripts/parity/generate-runtime.ts";
const PACKAGE_DIR = "/pi-package";
const T0 = Date.UTC(2026, 0, 2, 3, 4, 5, 678);
const RealDate = Date;
let now = T0;
const BASE_TMP = realpathSync(tmpdir());
const ROOT_LENGTH = 128;

function scenarioRoot(prefix: string): string {
  const dir = realpathSync(mkdtempSync(join(BASE_TMP, prefix)));
  const padding = ROOT_LENGTH - dir.length - 1;
  if (padding < 1) {
    throw new Error(`generator: temporary directory ${dir} is too long`);
  }
  const root = join(dir, "r".repeat(padding));
  mkdirSync(root);
  return root;
}

class FakeDate extends RealDate {
  constructor(...args: unknown[]) {
    if (args.length === 0) {
      super(now);
    } else {
      super(...(args as [string]));
    }
  }

  static override now(): number {
    return now;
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

for (const key of Object.keys(process.env)) {
  if (/API_KEY|_TOKEN|^AWS_|^GOOGLE_|^AZURE_|^ANTHROPIC_|^OPENAI_|^GCLOUD_/.test(key)) {
    Reflect.deleteProperty(process.env, key);
  }
}
process.env["PI_PACKAGE_DIR"] = PACKAGE_DIR;
process.env["PI_OFFLINE"] = "1";

const codingAgentEntry = import.meta.resolve("pi-coding-agent-1.7.0");
const piAiPackageJson = findPackageJSON("@earendil-works/pi-ai", codingAgentEntry);
if (piAiPackageJson === undefined) {
  throw new Error("generator: @earendil-works/pi-ai is not resolvable from pi-coding-agent-1.7.0");
}
type PackageJson = {
  version: string;
  exports: Record<string, { import?: string; default?: string }>;
};
const piAiPackage = JSON.parse(readFileSync(piAiPackageJson, "utf8")) as PackageJson;
if (piAiPackage.version !== "1.7.0") {
  throw new Error(`generator: pi-ai ${piAiPackage.version} resolved, expected 1.7.0`);
}
const compatPath =
  piAiPackage.exports["./compat"]?.import ?? piAiPackage.exports["./compat"]?.default;
if (compatPath === undefined) {
  throw new Error("generator: pi-ai has no ./compat export");
}
type ProviderConfigInput = Parameters<ModelRuntime["registerProvider"]>[1];
type FauxRegistration = {
  api: string;
  models: Array<{
    id: string;
    name: string;
    api: string;
    reasoning: boolean;
    input: string[];
    cost: unknown;
    contextWindow: number;
    maxTokens: number;
    baseUrl: string;
  }>;
  setResponses: (responses: unknown[]) => void;
  getPendingResponseCount: () => number;
  unregister: () => void;
};
type FauxModule = {
  registerFauxProvider: (options: JsonObject) => FauxRegistration;
  fauxAssistantMessage: (content: Json, options: JsonObject) => JsonObject;
  fauxText: (text: string) => Json;
  fauxToolCall: (name: string, args: JsonObject, options: { id: string }) => Json;
};
const faux = (await import(
  pathToFileURL(join(dirname(piAiPackageJson), compatPath)).href
)) as FauxModule;
const builders = (await import(
  pathToFileURL(join(dirname(piAiPackageJson), piAiPackage.exports["."]?.import ?? "")).href
)) as FauxModule;

// ---------------------------------------------------------------------------------------------
// Scenario model
// ---------------------------------------------------------------------------------------------

type FauxModel = { id: string; reasoning?: boolean; contextWindow?: number; maxTokens?: number };
type NavigateOptions = {
  summarize?: boolean;
  customInstructions?: string;
  replaceInstructions?: boolean;
  label?: string;
};
/** One operation on `runtime.session`. `target` names a seeded or recorded entry reference. */
type Step =
  | { op: "prompt"; text: string; refUser?: string; refAssistant?: string }
  | { op: "navigateTree"; target: string; options?: NavigateOptions }
  | { op: "setSessionName"; name: string }
  | { op: "setThinkingLevel"; level: "off" | "minimal" | "low" | "medium" | "high" }
  | { op: "getUserMessagesForForking" }
  | { op: "compact" }
  | { op: "abortBranchSummary" };
/** A step plus its scripted responses, clock offset and in-flight action. */
type Scripted = Step & {
  responses?: JsonObject[];
  at?: number;
  /** Runs inside the factory of the step's first scripted response. */
  during?: Step;
  /** Call `abortRetry()` this many ms after `auto_retry_start` (inside the backoff sleep). */
  abortRetryAfterMs?: number;
};
type Scenario = {
  name: string;
  upstreamTests: string[];
  models?: FauxModel[];
  settings?: JsonObject;
  /** Entries written with upstream's SessionManager into the session the runtime opens. */
  seed?: (manager: SessionManager, refs: Map<string, string>) => void;
  steps: Scripted[];
};

const text = (value: string): Json => builders.fauxText(value);
const reply = (content: Json[], options: JsonObject = {}): JsonObject =>
  builders.fauxAssistantMessage(content, { timestamp: T0, ...options });
const answer = (value: string, options: JsonObject = {}): JsonObject =>
  reply([text(value)], options);

function seedUser(manager: SessionManager, content: string | Json[], ms: number): string {
  now = T0 + ms;
  return manager.appendMessage({
    role: "user",
    content: typeof content === "string" ? content : (content as never),
    timestamp: now,
  });
}

function seedAssistant(manager: SessionManager, content: string, ms: number): string {
  now = T0 + ms;
  return manager.appendMessage({
    role: "assistant",
    content: [{ type: "text", text: content }],
    api: "faux-harness",
    provider: "faux",
    model: "faux-1",
    usage: {
      input: 90,
      output: 10,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 100,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    stopReason: "stop",
    timestamp: now,
  } as never);
}

/** `seed` helper: append `[ref, role, text]` messages in order at 1 s steps. */
function seedChain(
  manager: SessionManager,
  refs: Map<string, string>,
  chain: Array<[string, "user" | "assistant", string]>,
  startMs = 1000,
): void {
  for (const [index, [ref, role, content]] of chain.entries()) {
    const ms = startMs + 1000 * index;
    refs.set(
      ref,
      role === "user" ? seedUser(manager, content, ms) : seedAssistant(manager, content, ms),
    );
  }
}

const TREE = "packages/coding-agent/test/agent-session-tree-navigation.test.ts";
const BRANCHING = "packages/coding-agent/test/agent-session-branching.test.ts";
const R12576 =
  "packages/coding-agent/test/suite/regressions/12576-tree-summary-selected-user-message.test.ts";
const R9178 = "packages/coding-agent/test/suite/regressions/9178-tree-during-compaction.test.ts";
const R9154 =
  "packages/coding-agent/test/suite/regressions/9154-prompt-during-tree-navigation.test.ts";
const STREAMING = "packages/coding-agent/test/suite/regressions/tree-during-streaming.test.ts";
const R11451 =
  "packages/coding-agent/test/suite/regressions/11451-thinking-level-after-tree-navigation.test.ts";
const R3686 = "packages/coding-agent/test/suite/regressions/3686-session-name-event.test.ts";
const R5996 = "packages/coding-agent/test/suite/regressions/5996-session-name-newlines.test.ts";
const RETRY_EVENTS = "packages/coding-agent/test/suite/agent-session-retry-events.test.ts";
const CONTEXT_EDIT = "packages/coding-agent/test/session-context-edit.test.ts";
const BRANCH_SUMMARY = "packages/coding-agent/test/branch-summarization.test.ts";

const SUMMARY = "## Goal\nExplore the branch.";
const summary = (value = SUMMARY, options: JsonObject = {}): JsonObject => answer(value, options);
const mainChain: Array<[string, "user" | "assistant", string]> = [
  ["u1", "user", "First message"],
  ["a1", "assistant", "First answer"],
  ["u2", "user", "Second message"],
  ["a2", "assistant", "Second answer"],
];

function treeScenarios(): Scenario[] {
  return [
    {
      name: "navigate/root-user-without-summary",
      upstreamTests: [TREE],
      steps: [
        { op: "prompt", text: "First message", refUser: "u1", responses: [answer("One.")] },
        { op: "prompt", text: "Second message", responses: [answer("Two.")] },
        { op: "navigateTree", target: "u1", options: { summarize: false } },
        { op: "getUserMessagesForForking" },
      ],
    },
    {
      name: "navigate/assistant-without-summary",
      upstreamTests: [TREE],
      steps: [
        { op: "prompt", text: "Hello", refAssistant: "a1", responses: [answer("Hi.")] },
        { op: "prompt", text: "More", responses: [answer("Sure.")] },
        { op: "navigateTree", target: "a1", options: { summarize: false } },
        { op: "prompt", text: "Branch prompt", responses: [answer("Branch answer.")] },
      ],
    },
    {
      name: "navigate/summary-at-assistant",
      upstreamTests: [TREE, R12576, BRANCH_SUMMARY],
      seed: (manager, refs) => seedChain(manager, refs, mainChain),
      steps: [
        {
          op: "navigateTree",
          target: "a1",
          options: { summarize: true },
          responses: [summary()],
        },
        { op: "prompt", text: "Continue here", responses: [answer("Continuing.")] },
      ],
    },
    {
      name: "navigate/assistant-leaf-is-noop",
      upstreamTests: [TREE, R12576],
      steps: [
        { op: "prompt", text: "Hello", refAssistant: "leaf", responses: [answer("Hi.")] },
        { op: "navigateTree", target: "leaf", options: { summarize: true } },
      ],
    },
    {
      // Opening the seeded session appends a thinking_level_change at the leaf, so `a2` is the
      // leaf's parent: the abandoned "branch" holds no message and the summary is the fixed text.
      name: "navigate/metadata-only-branch",
      upstreamTests: [TREE],
      seed: (manager, refs) => seedChain(manager, refs, mainChain),
      steps: [{ op: "navigateTree", target: "a2", options: { summarize: true } }],
    },
    {
      name: "navigate/custom-instructions",
      upstreamTests: [TREE, BRANCH_SUMMARY],
      seed: (manager, refs) => seedChain(manager, refs, mainChain),
      steps: [
        {
          op: "navigateTree",
          target: "a1",
          options: { summarize: true, customInstructions: "Focus on the second message." },
          responses: [summary()],
        },
        {
          op: "navigateTree",
          target: "a2",
          options: {
            summarize: true,
            customInstructions: "Only list the files.",
            replaceInstructions: true,
          },
          responses: [summary("Files: none")],
        },
      ],
    },
    {
      name: "navigate/between-branches",
      upstreamTests: [TREE, R12576],
      seed: (manager, refs) => {
        seedChain(manager, refs, mainChain);
        manager.branch(refs.get("a1") ?? "");
        seedChain(
          manager,
          refs,
          [
            ["u3", "user", "Branch path"],
            ["a3", "assistant", "Branch answer"],
          ],
          5000,
        );
      },
      steps: [
        { op: "navigateTree", target: "a2", options: { summarize: true }, responses: [summary()] },
        { op: "navigateTree", target: "u3", options: { summarize: false } },
        { op: "navigateTree", target: "a3", options: { summarize: true } },
      ],
    },
    {
      // The current branch is written last: reopening the file puts the leaf on `d`, so the target
      // `e` is a sibling branch's user message and not on the abandoned branch (#12576 differs there).
      name: "navigate/sibling-user-target",
      upstreamTests: [R12576],
      seed: (manager, refs) => {
        seedChain(manager, refs, [
          ["a", "user", "hello"],
          ["b", "assistant", "hi"],
          ["e", "user", "other prompt"],
          ["f", "assistant", "other reply"],
        ]);
        manager.branch(refs.get("b") ?? "");
        seedChain(
          manager,
          refs,
          [
            ["c", "user", "Write the report."],
            ["d", "assistant", "Done."],
          ],
          5000,
        );
      },
      steps: [
        { op: "navigateTree", target: "e", options: { summarize: true }, responses: [summary()] },
      ],
    },
    {
      name: "navigate/labels",
      upstreamTests: [TREE],
      seed: (manager, refs) => seedChain(manager, refs, mainChain),
      steps: [
        { op: "navigateTree", target: "a1", options: { summarize: false, label: "checkpoint" } },
        { op: "navigateTree", target: "a2", options: { summarize: true, label: "explored" } },
      ],
    },
    {
      name: "navigate/abort-summary",
      upstreamTests: [TREE],
      seed: (manager, refs) => seedChain(manager, refs, mainChain),
      steps: [
        {
          op: "navigateTree",
          target: "a1",
          options: { summarize: true },
          responses: [summary()],
          during: { op: "abortBranchSummary" },
        },
      ],
    },
    {
      name: "navigate/summary-errors",
      upstreamTests: [TREE, BRANCH_SUMMARY],
      seed: (manager, refs) => seedChain(manager, refs, mainChain),
      settings: { retry: { enabled: false } },
      steps: [
        {
          op: "navigateTree",
          target: "a1",
          options: { summarize: true },
          responses: [reply([], { stopReason: "error", errorMessage: "summary backend failed" })],
        },
        {
          op: "navigateTree",
          target: "a1",
          options: { summarize: true },
          responses: [answer("partial summary", { stopReason: "length" })],
        },
        { op: "navigateTree", target: "missing", options: { summarize: false } },
      ],
    },
    {
      name: "navigate/summary-transient-retry",
      upstreamTests: [BRANCH_SUMMARY],
      seed: (manager, refs) => seedChain(manager, refs, mainChain),
      settings: { retry: { baseDelayMs: 10 } },
      steps: [
        {
          op: "navigateTree",
          target: "a1",
          options: { summarize: true },
          responses: [
            reply([], { stopReason: "error", errorMessage: "overloaded_error: try again" }),
            summary(),
          ],
        },
      ],
    },
    {
      name: "navigate/during-streaming",
      upstreamTests: [STREAMING],
      seed: (manager, refs) => seedChain(manager, refs, mainChain.slice(0, 2)),
      steps: [
        {
          op: "prompt",
          text: "second",
          responses: [answer("response")],
          during: { op: "navigateTree", target: "u1", options: { summarize: false } },
        },
      ],
    },
    {
      name: "navigate/prompt-during-summary",
      upstreamTests: [R9154],
      seed: (manager, refs) => seedChain(manager, refs, mainChain),
      steps: [
        {
          op: "navigateTree",
          target: "a1",
          options: { summarize: true },
          responses: [summary()],
          during: { op: "prompt", text: "prompt during summary" },
        },
      ],
    },
    {
      name: "navigate/second-during-first",
      upstreamTests: [R9178],
      seed: (manager, refs) => seedChain(manager, refs, mainChain),
      steps: [
        {
          op: "navigateTree",
          target: "a1",
          options: { summarize: true },
          responses: [summary()],
          during: { op: "navigateTree", target: "u1", options: { summarize: false } },
        },
      ],
    },
    {
      name: "navigate/during-compaction",
      upstreamTests: [R9178],
      settings: { compaction: { keepRecentTokens: 1 } },
      seed: (manager, refs) => seedChain(manager, refs, mainChain),
      steps: [
        {
          op: "compact",
          at: 10_000,
          responses: [summary("## Goal\nCompacted."), summary("## Prefix\nTurn prefix.")],
          during: { op: "navigateTree", target: "a1", options: { summarize: false } },
        },
      ],
    },
    {
      name: "navigate/thinking-level-on-new-branch",
      upstreamTests: [R11451],
      models: [{ id: "faux-reasoning", reasoning: true }],
      steps: [
        { op: "setThinkingLevel", level: "high" },
        { op: "prompt", text: "one", refAssistant: "first", responses: [answer("one")] },
        { op: "setThinkingLevel", level: "low" },
        { op: "prompt", text: "two", responses: [answer("two")] },
        { op: "navigateTree", target: "first" },
        { op: "prompt", text: "three", responses: [answer("three")] },
      ],
    },
    {
      name: "navigate/context-edits-are-branch-relative",
      upstreamTests: [CONTEXT_EDIT, BRANCH_SUMMARY],
      seed: (manager, refs) => {
        seedChain(manager, refs, mainChain);
        now = T0 + 5000;
        refs.set(
          "edit-a1",
          manager.appendContextEdit(refs.get("a1") ?? "", { content: "First answer (edited)" }),
        );
        now = T0 + 6000;
        refs.set("omit-u2", manager.appendContextEdit(refs.get("u2") ?? "", null));
      },
      steps: [
        { op: "navigateTree", target: "a1", options: { summarize: true }, responses: [summary()] },
        { op: "navigateTree", target: "omit-u2", options: { summarize: false } },
        { op: "prompt", text: "After the edits", responses: [answer("Edited context.")] },
      ],
    },
    {
      name: "navigate/abandoned-branch-with-compaction",
      upstreamTests: [BRANCH_SUMMARY],
      seed: (manager, refs) => {
        seedChain(manager, refs, mainChain);
        now = T0 + 5000;
        refs.set(
          "compaction",
          manager.appendCompaction("## Goal\nEarlier work.", refs.get("u2") ?? "", 400),
        );
        seedChain(
          manager,
          refs,
          [
            ["u3", "user", "After compaction"],
            ["a3", "assistant", "Post-compaction answer"],
          ],
          6000,
        );
      },
      steps: [
        { op: "navigateTree", target: "a1", options: { summarize: true }, responses: [summary()] },
      ],
    },
    {
      name: "session-name/set-and-sanitize",
      upstreamTests: [R3686, R5996],
      steps: [
        { op: "setSessionName", name: "hello world" },
        { op: "setSessionName", name: "hello\nworld\r\nagain" },
        { op: "setSessionName", name: "  padded name  " },
        { op: "prompt", text: "Named session", responses: [answer("Named.")] },
        { op: "setSessionName", name: "" },
      ],
    },
    {
      name: "fork-messages/all-branches",
      upstreamTests: [BRANCHING],
      seed: (manager, refs) => {
        seedChain(manager, refs, mainChain);
        manager.branch(refs.get("a1") ?? "");
        now = T0 + 5000;
        refs.set(
          "blocks",
          seedUser(
            manager,
            [
              { type: "text", text: "Block " },
              { type: "text", text: "text" },
            ],
            5000,
          ),
        );
        seedAssistant(manager, "Block answer", 6000);
        refs.set(
          "image",
          seedUser(manager, [{ type: "image", data: "iVBORw0KGgo=", mimeType: "image/png" }], 7000),
        );
        seedAssistant(manager, "Image answer", 8000);
        now = T0 + 9000;
        manager.appendCustomMessageEntry("note", "custom text", true);
      },
      steps: [{ op: "getUserMessagesForForking" }],
    },
    {
      name: "recovery/abort-retry-during-backoff",
      upstreamTests: [RETRY_EVENTS],
      steps: [
        {
          op: "prompt",
          text: "Retry me",
          abortRetryAfterMs: 100,
          responses: [
            reply([], { stopReason: "error", errorMessage: "overloaded_error: try again" }),
            answer("never served"),
          ],
        },
        { op: "prompt", text: "After cancel", responses: [answer("Back.")] },
      ],
    },
  ];
}

// ---------------------------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------------------------

function toJson(value: unknown): Json {
  // oxlint-disable-next-line unicorn/prefer-structured-clone -- a JSON round trip drops undefined like JSON.stringify
  return JSON.parse(JSON.stringify(value ?? null)) as Json;
}

function isObject(value: Json | undefined): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function encodedRoot(root: string): string {
  return root.replace(/^[/\\]/, "").replaceAll(/[/\\:]/g, "-");
}

function normalize(value: Json, root: string): Json {
  if (typeof value === "string") {
    return value.replaceAll(root, "$ROOT").replaceAll(encodedRoot(root), "$ENCODED_ROOT");
  }
  if (Array.isArray(value)) {
    return value.map((item) => normalize(item, root));
  }
  if (isObject(value)) {
    const out: JsonObject = {};
    for (const [key, item] of Object.entries(value)) {
      const name = key.replaceAll(root, "$ROOT").replaceAll(encodedRoot(root), "$ENCODED_ROOT");
      const wallClock = key === "durationMs" || key === "wall_time_seconds";
      out[name] = wallClock && typeof item === "number" ? 0 : normalize(item, root);
    }
    return out;
  }
  return value;
}

function recordEvent(event: AgentSessionEvent): Json | undefined {
  if (event.type === "tool_execution_update") {
    return undefined;
  }
  const json = toJson(event);
  if (event.type === "message_update" && isObject(json)) {
    const update = json["assistantMessageEvent"];
    if (isObject(update)) {
      const { partial: _partial, ...rest } = update;
      return { type: "message_update", assistantMessageEvent: rest };
    }
  }
  return json;
}

function parseJsonLines(textValue: string): Json[] {
  return textValue
    .split("\n")
    .filter((line) => line.length > 0)
    .map((line) => JSON.parse(line) as Json);
}

const errorText = (error: unknown): string =>
  error instanceof Error ? error.message : String(error);

/** Run one step on the session; the recorded `result` or `error`. */
async function runStep(
  session: AgentSession,
  step: Step,
  refs: Map<string, string>,
): Promise<JsonObject> {
  try {
    return await perform(session, step, refs);
  } catch (error: unknown) {
    return { error: errorText(error) };
  }
}

/** One step's upstream call and its recorded result. */
// oxlint-disable-next-line typescript/consistent-return -- the switch is exhaustive over Step["op"] (switch-exhaustiveness-check)
async function perform(
  session: AgentSession,
  step: Step,
  refs: Map<string, string>,
): Promise<JsonObject> {
  switch (step.op) {
    case "prompt":
      await session.prompt(step.text);
      return { result: null };
    case "navigateTree": {
      const targetId = refs.get(step.target) ?? step.target;
      return { targetId, result: toJson(await session.navigateTree(targetId, step.options)) };
    }
    case "setSessionName":
      session.setSessionName(step.name);
      return { result: null };
    case "setThinkingLevel":
      session.setThinkingLevel(step.level);
      return { result: null };
    case "getUserMessagesForForking":
      return { result: toJson(session.getUserMessagesForForking()) };
    case "compact":
      return { result: toJson(await session.compact()) };
    case "abortBranchSummary":
      session.abortBranchSummary();
      return { result: null };
  }
}

/** Run a `during` step inside a scripted response and record the operation state it saw. */
async function recordDuring(
  session: AgentSession,
  step: Step,
  refs: Map<string, string>,
): Promise<JsonObject> {
  const recorded = await runStep(session, step, refs);
  return { ...recorded, isCompacting: session.isCompacting, isStreaming: session.isStreaming };
}

/** The last user/assistant message entry ids appended since `from`. */
function lastMessageIds(
  session: AgentSession,
  from: number,
): { user?: string; assistant?: string } {
  const out: { user?: string; assistant?: string } = {};
  for (const entry of session.sessionManager.getEntries().slice(from)) {
    if (entry.type === "message" && entry.message.role === "user") {
      out.user = entry.id;
    }
    if (entry.type === "message" && entry.message.role === "assistant") {
      out.assistant = entry.id;
    }
  }
  return out;
}

async function runScenario(scenario: Scenario): Promise<Case> {
  uuidCounter = 0;
  now = T0;
  const root = scenarioRoot("ovo-runtime-");
  const cwd = join(root, "work");
  const agentDir = join(root, "agent");
  const sessionDir = join(root, "sessions");
  for (const dir of [cwd, agentDir, sessionDir, join(root, "home"), join(root, "tmp")]) {
    mkdirSync(dir, { recursive: true });
  }
  process.env["HOME"] = join(root, "home");
  process.env["TMPDIR"] = join(root, "tmp");
  process.env["PI_CODING_AGENT_DIR"] = agentDir;
  writeFileSync(
    join(agentDir, "auth.json"),
    JSON.stringify({ faux: { type: "api_key", key: "faux-key" } }),
  );

  const models = scenario.models ?? [{ id: "faux-1" }];
  const registration = faux.registerFauxProvider({
    api: "faux-harness",
    provider: "faux",
    models: toJson(models),
    tokenSize: { min: 4, max: 4 },
  });
  const modelRuntime = await ModelRuntime.create({
    authPath: join(agentDir, "auth.json"),
    modelsPath: null,
    allowModelNetwork: false,
  });
  modelRuntime.registerProvider("faux", {
    baseUrl: registration.models[0]?.baseUrl,
    apiKey: "faux-key",
    api: registration.api,
    models: registration.models.map((model) => ({
      id: model.id,
      name: model.name,
      api: model.api,
      reasoning: model.reasoning,
      input: model.input,
      cost: model.cost,
      contextWindow: model.contextWindow,
      maxTokens: model.maxTokens,
      baseUrl: model.baseUrl,
    })),
  } as ProviderConfigInput);

  const sessionIds: string[] = [];
  const createRuntime: CreateAgentSessionRuntimeFactory = async ({
    cwd: runtimeCwd,
    sessionManager,
  }) => {
    const settingsManager = SettingsManager.inMemory(scenario.settings ?? {});
    const resourceLoader = new DefaultResourceLoader({
      cwd: runtimeCwd,
      agentDir,
      settingsManager,
      noExtensions: true,
      noSkills: true,
      noPromptTemplates: true,
      noThemes: true,
      noContextFiles: true,
    });
    await resourceLoader.reload();
    const created = await createAgentSession({
      cwd: runtimeCwd,
      agentDir,
      modelRuntime,
      settingsManager,
      resourceLoader,
      sessionManager,
    });
    return {
      ...created,
      services: {
        cwd: runtimeCwd,
        agentDir,
        settingsManager,
        modelRuntime,
        resourceLoader,
        diagnostics: [],
      },
      diagnostics: [],
    };
  };

  const refs = new Map<string, string>();
  let seed: JsonObject | undefined;
  let initialManager: SessionManager;
  if (scenario.seed === undefined) {
    initialManager = SessionManager.create(cwd, sessionDir);
  } else {
    const writer = SessionManager.create(cwd, sessionDir);
    sessionIds.push(writer.getSessionId());
    scenario.seed(writer, refs);
    const file = writer.getSessionFile();
    if (file === undefined) {
      throw new Error(`generator: ${scenario.name} seed wrote no session file`);
    }
    now = T0;
    seed = {
      file: file.slice(sessionDir.length + 1),
      lines: parseJsonLines(readFileSync(file, "utf8")),
    };
    initialManager = SessionManager.open(file, sessionDir);
  }
  if (scenario.seed === undefined) {
    sessionIds.push(initialManager.getSessionId());
  }
  const runtime: AgentSessionRuntime = await createAgentSessionRuntime(createRuntime, {
    cwd,
    agentDir,
    sessionManager: initialManager,
  });

  const steps: Json[] = [];
  const inputSteps: Json[] = [];
  for (const step of scenario.steps) {
    const { session } = runtime;
    now = T0 + (step.at ?? 0);
    const requests: Json[] = [];
    let during: Promise<JsonObject> | undefined;
    registration.setResponses(
      (step.responses ?? []).map(
        (message, index) => async (context: unknown, options?: Record<string, unknown>) => {
          requests.push({
            context: toJson(context),
            options: toJson({
              reasoning: options?.["reasoning"],
              sessionId: options?.["sessionId"],
            }),
          });
          if (index === 0 && step.during !== undefined) {
            const inFlight = step.during;
            during = recordDuring(session, inFlight, refs);
            await during;
          }
          return structuredClone(message);
        },
      ),
    );
    const events: AgentSessionEvent[] = [];
    const unsubscribe = session.subscribe((event) => {
      events.push(event);
      if (step.abortRetryAfterMs !== undefined && event.type === "auto_retry_start") {
        setTimeout(() => session.abortRetry(), step.abortRetryAfterMs);
      }
    });
    const entriesBefore = session.sessionManager.getEntries().length;
    const recorded = await runStep(session, step, refs);
    await session.waitForIdle();
    unsubscribe();
    if (step.op === "prompt") {
      const ids = lastMessageIds(session, entriesBefore);
      if (step.refUser !== undefined && ids.user !== undefined) {
        refs.set(step.refUser, ids.user);
      }
      if (step.refAssistant !== undefined && ids.assistant !== undefined) {
        refs.set(step.refAssistant, ids.assistant);
      }
    }
    const { responses: _responses, ...plain } = step;
    inputSteps.push(toJson({ ...plain, responses: step.responses ?? [] }));
    steps.push({
      ...recorded,
      ...(during === undefined ? {} : { during: await during }),
      requests,
      events: events.flatMap((event) => {
        const json = recordEvent(event);
        return json === undefined ? [] : [json];
      }),
      newEntries: toJson(session.sessionManager.getEntries().slice(entriesBefore)),
      leafId: session.sessionManager.getLeafId(),
      sessionName: session.sessionName ?? null,
      thinkingLevel: session.thinkingLevel,
      isCompacting: session.isCompacting,
      messages: toJson(session.messages),
      pendingResponses: registration.getPendingResponseCount(),
    });
  }
  now = T0;
  const file = runtime.session.sessionFile;
  await runtime.dispose();
  registration.unregister();
  const lines = file === undefined ? null : parseJsonLines(readFileSync(file, "utf8"));
  rmSync(dirname(root), { recursive: true, force: true });
  const input: JsonObject = {
    upstreamTests: scenario.upstreamTests,
    t0: T0,
    packageDir: PACKAGE_DIR,
    models: toJson(models),
    ...(scenario.settings === undefined ? {} : { settings: scenario.settings }),
    ...(seed === undefined ? {} : { seed: normalize(seed, root) }),
    refs: toJson(Object.fromEntries(refs)),
    steps: inputSteps,
  };
  return {
    name: scenario.name,
    input,
    expected: normalize(
      {
        sessionIds,
        steps,
        sessionFile: file === undefined ? null : file.slice(sessionDir.length + 1),
        sessionLines: lines,
      },
      root,
    ) as JsonObject,
    classes: ["wall-clock"],
  };
}

const writeVectors = (path: string, entries: Case[]): void => {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(
    path,
    `${JSON.stringify({ generator: { script: SCRIPT, node: process.version, upstream: UPSTREAM }, cases: entries }, null, 2)}\n`,
  );
  console.log(`${path}: ${entries.length} cases`);
};

const treeCases: Case[] = [];
for (const scenario of treeScenarios()) {
  treeCases.push(await runScenario(scenario));
}
writeVectors("vectors/harness/tree.json", treeCases);
