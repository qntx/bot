// Ported from earendil-works/pi packages/coding-agent/test/agent-session-branching.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/agent-session-runtime-events.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/agent-session-stats.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/agent-session-tree-navigation.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/branch-summarization.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/interactive-mode-import-command.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/interactive-mode-resume-missing-cwd.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-context-edit.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/agent-session-retry-events.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/agent-session-runtime.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/11451-thinking-level-after-tree-navigation.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/12576-tree-summary-selected-user-message.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/3686-session-name-event.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/5996-session-name-newlines.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/8724-in-memory-fork-active-tool.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/9154-prompt-during-tree-navigation.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/9178-tree-during-compaction.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/tree-during-streaming.test.ts (MIT).
/// <reference types="node" />
/* oxlint-disable no-await-in-loop -- scenarios and steps run strictly in order */
/* oxlint-disable no-restricted-types -- JSON data uses null for JS null */
/* oxlint-disable no-unsafe-type-assertion -- generator-authored entries and messages are narrowed to the upstream parameter types */
import crypto from "node:crypto";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  writeFileSync,
} from "node:fs";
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
} from "@earendil-works/pi-coding-agent";
import type {
  AgentSession,
  AgentSessionEvent,
  AgentSessionRuntime,
  CreateAgentSessionRuntimeFactory,
} from "@earendil-works/pi-coding-agent";

// Session-runtime vectors: upstream's real `createAgentSessionRuntime` (`core/agent-session-runtime.ts`)
// over `createAgentSession` (`core/sdk.ts`) from `@earendil-works/pi-coding-agent@1.10.0`,
// with upstream's faux provider and the real built-in tools in a temporary
// directory, set up as `generate-harness.ts` sets up a print-mode session (in-memory settings, no
// extensions, skills, prompt templates, themes or context files, a file-backed session in a custom
// session directory). Every step runs on `runtime.session` (tree navigation, session names, fork
// messages, prompts, manual compaction, retry cancellation); the lifecycle scenarios
// (`vectors/harness/lifecycle.json`) also run `runtime.newSession`, `switchSession`, `fork`
// (before a user message, and at an entry: upstream's clone) and `importFromJsonl`, record the
// session identity and `getSessionStats()` after every step, and, at the end, every session file
// under the scenario root together with what upstream's `SessionManager.open(...)` projects from it.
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

const UPSTREAM = "@earendil-works/pi-coding-agent@1.10.0";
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

const codingAgentEntry = import.meta.resolve("@earendil-works/pi-coding-agent");
const piAiPackageJson = findPackageJSON("@earendil-works/pi-ai", codingAgentEntry);
if (piAiPackageJson === undefined) {
  throw new Error(
    "generator: @earendil-works/pi-ai is not resolvable from @earendil-works/pi-coding-agent",
  );
}
type PackageJson = {
  version: string;
  exports: Record<string, { import?: string; default?: string }>;
};
const piAiPackage = JSON.parse(readFileSync(piAiPackageJson, "utf8")) as PackageJson;
if (piAiPackage.version !== "1.10.0") {
  throw new Error(`generator: pi-ai ${piAiPackage.version} resolved, expected 1.10.0`);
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

type FauxModel = { id: string; reasoning?: boolean; contextWindow?: number; maxTokens?: number };
type NavigateOptions = {
  summarize?: boolean;
  customInstructions?: string;
  replaceInstructions?: boolean;
  label?: string;
};
/**
 * One operation on `runtime.session`, or for the lifecycle ops on `runtime`. `target` names a
 * seeded or recorded entry reference (`$leaf`: the current leaf); `parentSession`, `session`,
 * `source` and `cwdOverride` name a file reference or a `$ROOT`-based path.
 */
type Step =
  | { op: "prompt"; text: string; refUser?: string; refAssistant?: string }
  | { op: "navigateTree"; target: string; options?: NavigateOptions }
  | { op: "setSessionName"; name: string }
  | { op: "setThinkingLevel"; level: "off" | "minimal" | "low" | "medium" | "high" }
  | { op: "getUserMessagesForForking" }
  | { op: "compact" }
  | { op: "abortBranchSummary" }
  | { op: "newSession"; parentSession?: string }
  | { op: "switchSession"; session: string; cwdOverride?: string }
  | { op: "fork"; target: string; position?: "before" | "at" }
  | { op: "importFromJsonl"; source: string; cwdOverride?: string }
  | { op: "getSessionStats" };
/** A step plus its scripted responses, clock offset and in-flight action. */
type Scripted = Step & {
  responses?: JsonObject[];
  at?: number;
  /** Runs inside the factory of the step's first scripted response. */
  during?: Step;
  /** Call `abortRetry()` this many ms after `auto_retry_start` (inside the backoff sleep). */
  abortRetryAfterMs?: number;
  /** Record the runtime's session file after the step under this file reference. */
  refFile?: string;
};
type Scenario = {
  name: string;
  upstreamTests: string[];
  models?: FauxModel[];
  settings?: JsonObject;
  /** Entries written with upstream's SessionManager into the session the runtime opens. */
  seed?: (manager: SessionManager, refs: Map<string, string>) => void;
  /** Further session files written before the runtime starts (`sessionFile`). */
  files?: (root: string, refs: Map<string, string>) => void;
  /** Directories created before the runtime starts, recorded in the input for the replay. */
  dirs?: string[];
  /** Start from `SessionManager.inMemory` instead of a file-backed session. */
  inMemory?: boolean;
  /** Record the session identity and statistics per step and every session file at the end. */
  lifecycle?: boolean;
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

function seedAssistant(
  manager: SessionManager,
  content: string,
  ms: number,
  input = 90,
  output = 10,
): string {
  now = T0 + ms;
  return manager.appendMessage({
    role: "assistant",
    content: [{ type: "text", text: content }],
    api: "faux-harness",
    provider: "faux",
    model: "faux-1",
    usage: {
      input,
      output,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: input + output,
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
      // The target user message is on the abandoned branch itself: its parent becomes the leaf,
      // so the user message leaves the context and is summarized with the rest of the branch.
      name: "navigate/user-on-old-branch-with-summary",
      upstreamTests: [TREE, R12576, BRANCH_SUMMARY],
      seed: (manager, refs) => seedChain(manager, refs, mainChain),
      steps: [
        {
          op: "navigateTree",
          target: "u2",
          options: { summarize: true },
          responses: [summary()],
        },
        { op: "prompt", text: "Picked up", responses: [answer("Resumed.")] },
      ],
    },
    {
      // The first user message's parent is the root (`null`): everything on the branch,
      // the user message included, is summarized.
      name: "navigate/root-user-with-summary",
      upstreamTests: [TREE, R12576, BRANCH_SUMMARY],
      seed: (manager, refs) => seedChain(manager, refs, mainChain),
      steps: [
        {
          op: "navigateTree",
          target: "u1",
          options: { summarize: true },
          responses: [summary()],
        },
      ],
    },
    {
      // A custom message resolves like a user message: the leaf moves to its parent and the
      // custom message is summarized with the abandoned branch.
      name: "navigate/custom-on-old-branch-with-summary",
      upstreamTests: [TREE, R12576, BRANCH_SUMMARY],
      seed: (manager, refs) => {
        seedChain(manager, refs, [
          ["u1", "user", "First message"],
          ["a1", "assistant", "First answer"],
        ]);
        now = T0 + 3000;
        refs.set("c1", manager.appendCustomMessageEntry("note", "custom text", true));
        seedChain(
          manager,
          refs,
          [
            ["u2", "user", "Second message"],
            ["a2", "assistant", "Second answer"],
          ],
          4000,
        );
      },
      steps: [
        {
          op: "navigateTree",
          target: "c1",
          options: { summarize: true },
          responses: [summary()],
        },
      ],
    },
    {
      // The leaf user message is not a no-op: it moves to its parent and is summarized away,
      // its text returning for the editor (#12576).
      name: "navigate/user-at-leaf-with-summary",
      upstreamTests: [TREE, R12576, BRANCH_SUMMARY],
      // The seeded thinking entry keeps the leaf on `u2`: opening the session appends a
      // thinking_level_change only when the branch has none (core/sdk.ts).
      seed: (manager, refs) => {
        seedChain(manager, refs, [
          ["u1", "user", "First message"],
          ["a1", "assistant", "First answer"],
        ]);
        now = T0 + 3000;
        manager.appendThinkingLevelChange("off");
        seedChain(manager, refs, [["u2", "user", "Draft to revise"]], 4000);
      },
      steps: [
        {
          op: "navigateTree",
          target: "u2",
          options: { summarize: true },
          responses: [summary()],
        },
      ],
    },
    {
      name: "navigate/user-at-leaf-without-summary",
      upstreamTests: [TREE, R12576],
      seed: (manager, refs) => {
        seedChain(manager, refs, [
          ["u1", "user", "First message"],
          ["a1", "assistant", "First answer"],
        ]);
        now = T0 + 3000;
        manager.appendThinkingLevelChange("off");
        seedChain(manager, refs, [["u2", "user", "Draft to revise"]], 4000);
      },
      steps: [{ op: "navigateTree", target: "u2", options: { summarize: false } }],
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

const RUNTIME_SUITE = "packages/coding-agent/test/suite/agent-session-runtime.test.ts";
const RUNTIME_EVENTS = "packages/coding-agent/test/agent-session-runtime-events.test.ts";
const RESUME_MISSING_CWD = "packages/coding-agent/test/interactive-mode-resume-missing-cwd.test.ts";
const IMPORT_COMMAND = "packages/coding-agent/test/interactive-mode-import-command.test.ts";
const R8724 =
  "packages/coding-agent/test/suite/regressions/8724-in-memory-fork-active-tool.test.ts";
const STATS = "packages/coding-agent/test/agent-session-stats.test.ts";

/** `files` helper: a session for `cwd` written with upstream's SessionManager, saved as `dir/name`. */
function sessionFileAt(
  refs: Map<string, string>,
  ref: string,
  path: string,
  cwd: string,
  chain: Array<[string, "user" | "assistant", string]>,
  startMs: number,
): void {
  const manager = SessionManager.create(cwd, dirname(path));
  seedChain(manager, refs, chain, startMs);
  const written = manager.getSessionFile();
  if (written === undefined) {
    throw new Error(`generator: ${ref} wrote no session file`);
  }
  renameSync(written, path);
  refs.set(ref, path);
}

const usage = (input: number, output: number, total: number): JsonObject => ({
  input,
  output,
  cacheRead: 30,
  cacheWrite: 40,
  totalTokens: input + output + 70,
  cost: { input: 0.1, output: 0.2, cacheRead: 0.3, cacheWrite: 0.4, total },
});

function lifecycleScenarios(): Scenario[] {
  return [
    {
      name: "new-session/plain-and-with-parent",
      upstreamTests: [RUNTIME_SUITE, RUNTIME_EVENTS],
      steps: [
        { op: "prompt", text: "hello", refFile: "first", responses: [answer("one")] },
        { op: "newSession", at: 1000 },
        { op: "prompt", text: "second session", at: 2000, responses: [answer("two")] },
        { op: "newSession", parentSession: "first", at: 3000 },
        { op: "prompt", text: "child session", at: 4000, responses: [answer("three")] },
      ],
    },
    {
      name: "switch-session/back-and-forth",
      upstreamTests: [RUNTIME_SUITE, RUNTIME_EVENTS],
      files: (root, refs) =>
        sessionFileAt(
          refs,
          "other",
          join(root, "sessions", "other.jsonl"),
          join(root, "work"),
          mainChain,
          500,
        ),
      steps: [
        { op: "prompt", text: "hello", refFile: "first", at: 6000, responses: [answer("one")] },
        { op: "switchSession", session: "other", at: 7000 },
        { op: "prompt", text: "continue other", at: 8000, responses: [answer("continued")] },
        { op: "switchSession", session: "first", at: 9000 },
        { op: "newSession", at: 10_000 },
      ],
    },
    {
      name: "switch-session/missing-cwd",
      upstreamTests: [RUNTIME_SUITE, RESUME_MISSING_CWD],
      files: (root, refs) =>
        sessionFileAt(
          refs,
          "orphan",
          join(root, "sessions", "orphan.jsonl"),
          join(root, "removed"),
          mainChain,
          500,
        ),
      steps: [
        { op: "switchSession", session: "orphan", at: 6000 },
        { op: "switchSession", session: "orphan", cwdOverride: "$ROOT/work", at: 7000 },
        { op: "prompt", text: "continued here", at: 8000, responses: [answer("here")] },
      ],
    },
    {
      name: "switch-session/cross-cwd",
      upstreamTests: [RUNTIME_SUITE],
      // `dirs` declares the directory instead of hiding it in the `files`
      // side effect: the vector input is the replay's complete scenario
      // setup, and a directory that exists only in the generator cannot
      // be reproduced from it.
      dirs: ["$ROOT/elsewhere"],
      files: (root, refs) => {
        sessionFileAt(
          refs,
          "elsewhere",
          join(root, "sessions", "elsewhere.jsonl"),
          join(root, "elsewhere"),
          mainChain,
          500,
        );
      },
      steps: [
        { op: "switchSession", session: "elsewhere", at: 6000 },
        { op: "prompt", text: "in the other cwd", at: 7000, responses: [answer("there")] },
        { op: "newSession", at: 8000 },
      ],
    },
    {
      name: "fork/before-user-message",
      upstreamTests: [BRANCHING, RUNTIME_SUITE],
      seed: (manager, refs) => seedChain(manager, refs, mainChain),
      steps: [
        { op: "fork", target: "u2", at: 6000 },
        { op: "prompt", text: "Alternative second", at: 7000, responses: [answer("Alt.")] },
      ],
    },
    {
      name: "fork/before-first-user-message",
      upstreamTests: [BRANCHING],
      seed: (manager, refs) => seedChain(manager, refs, mainChain),
      steps: [
        { op: "fork", target: "u1", at: 6000 },
        { op: "prompt", text: "Fresh start", at: 7000, responses: [answer("Fresh.")] },
      ],
    },
    {
      name: "fork/at-entry-clones",
      upstreamTests: [RUNTIME_SUITE, BRANCHING],
      steps: [
        { op: "prompt", text: "hello", refAssistant: "a1", responses: [answer("one")] },
        { op: "prompt", text: "again", at: 1000, responses: [answer("two")] },
        { op: "fork", target: "$leaf", position: "at", at: 2000 },
        { op: "fork", target: "a1", position: "at", at: 3000 },
        { op: "prompt", text: "after the clone", at: 4000, responses: [answer("three")] },
      ],
    },
    {
      // The session file belongs to `work`; the runtime continues it in `other` (cwdOverride),
      // so the fork re-opens the current file with the runtime's cwd and the branched session
      // carries `other`, not the header's `work`.
      name: "fork/continued-in-another-cwd",
      upstreamTests: [RUNTIME_SUITE, BRANCHING],
      dirs: ["$ROOT/other"],
      files: (root, refs) => {
        sessionFileAt(
          refs,
          "worksession",
          join(root, "sessions", "worksession.jsonl"),
          join(root, "work"),
          mainChain,
          500,
        );
      },
      steps: [
        { op: "switchSession", session: "worksession", cwdOverride: "$ROOT/other", at: 6000 },
        { op: "prompt", text: "continued elsewhere", at: 7000, responses: [answer("elsewhere")] },
        { op: "fork", target: "u2", at: 8000 },
        { op: "prompt", text: "forked elsewhere", at: 9000, responses: [answer("forked")] },
      ],
    },
    {
      name: "fork/errors",
      upstreamTests: [RUNTIME_SUITE],
      steps: [
        { op: "fork", target: "$leaf", position: "at" },
        { op: "fork", target: "missing-entry" },
        { op: "prompt", text: "hello", refAssistant: "a1", at: 1000, responses: [answer("one")] },
        { op: "fork", target: "a1", at: 2000 },
      ],
    },
    {
      name: "fork/in-memory",
      upstreamTests: [BRANCHING, RUNTIME_SUITE, R8724],
      inMemory: true,
      steps: [
        { op: "prompt", text: "hello", refUser: "u1", responses: [answer("one")] },
        { op: "prompt", text: "again", refUser: "u2", at: 1000, responses: [answer("two")] },
        { op: "fork", target: "u2", at: 2000 },
        { op: "fork", target: "$leaf", position: "at", at: 3000 },
        { op: "fork", target: "u1", at: 4000 },
        { op: "newSession", at: 5000 },
      ],
    },
    {
      name: "import/copies-without-overwriting",
      upstreamTests: [RUNTIME_SUITE, IMPORT_COMMAND],
      files: (root, refs) => {
        mkdirSync(join(root, "import"));
        sessionFileAt(
          refs,
          "source",
          join(root, "import", "collision.jsonl"),
          join(root, "work"),
          mainChain,
          500,
        );
        sessionFileAt(
          refs,
          "stored",
          join(root, "sessions", "collision.jsonl"),
          join(root, "work"),
          [
            ["s1", "user", "Stored question"],
            ["s2", "assistant", "Stored answer"],
          ],
          5000,
        );
      },
      steps: [
        { op: "importFromJsonl", source: "source", at: 8000 },
        { op: "prompt", text: "after import", at: 9000, responses: [answer("imported")] },
        { op: "importFromJsonl", source: "source", at: 10_000 },
        { op: "importFromJsonl", source: "stored", at: 11_000 },
        { op: "importFromJsonl", source: "$ROOT/import/missing.jsonl", at: 12_000 },
      ],
    },
    {
      name: "import/missing-cwd-leaves-no-copy",
      upstreamTests: [RUNTIME_SUITE],
      files: (root, refs) => {
        mkdirSync(join(root, "import"));
        sessionFileAt(
          refs,
          "orphan",
          join(root, "import", "orphan.jsonl"),
          join(root, "renamed-away"),
          mainChain,
          500,
        );
      },
      steps: [
        { op: "importFromJsonl", source: "orphan", at: 6000 },
        { op: "importFromJsonl", source: "orphan", cwdOverride: "$ROOT/work", at: 7000 },
        { op: "prompt", text: "continued", at: 8000, responses: [answer("ok")] },
      ],
    },
    {
      name: "stats/usage-sources",
      upstreamTests: [STATS],
      seed: (manager, refs) => {
        seedChain(manager, refs, mainChain.slice(0, 2));
        now = T0 + 3000;
        manager.appendMessage({
          role: "assistant",
          content: [
            { type: "text", text: "Calling tools" },
            { type: "toolCall", id: "call-1", name: "read", arguments: { path: "a" } },
            { type: "toolCall", id: "call-2", name: "read", arguments: { path: "b" } },
          ],
          api: "faux-harness",
          provider: "faux",
          model: "faux-1",
          usage: usage(10, 20, 1),
          stopReason: "toolUse",
          timestamp: now,
        } as never);
        now = T0 + 4000;
        manager.appendMessage({
          role: "toolResult",
          toolCallId: "call-1",
          toolName: "read",
          content: [{ type: "text", text: "a" }],
          usage: usage(1, 2, 0.5),
          isError: false,
          timestamp: now,
        } as never);
        now = T0 + 5000;
        manager.appendMessage({
          role: "toolResult",
          toolCallId: "call-2",
          toolName: "read",
          content: [{ type: "text", text: "b" }],
          isError: false,
          timestamp: now,
        } as never);
        now = T0 + 6000;
        manager.appendUsage("cache_warm", "faux", "faux-1", usage(2, 1, 0.25) as never, "note");
        now = T0 + 7000;
        refs.set("u2", seedUser(manager, "Second message", 7000));
        now = T0 + 8000;
        manager.appendCompaction(
          "## Goal\nEarlier work.",
          refs.get("u2") ?? "",
          400,
          undefined,
          false,
          usage(5, 6, 2) as never,
        );
      },
      steps: [
        { op: "getSessionStats" },
        { op: "prompt", text: "After compaction", at: 9000, responses: [answer("Fresh usage.")] },
      ],
    },
    {
      name: "stats/branch-summary-usage",
      upstreamTests: [STATS],
      seed: (manager, refs) => {
        seedChain(manager, refs, mainChain);
        now = T0 + 5000;
        manager.branchWithSummary(
          refs.get("a1") ?? null,
          "## Goal\nBranch.",
          undefined,
          false,
          usage(10, 20, 1) as never,
        );
      },
      steps: [{ op: "getSessionStats" }],
    },
    {
      name: "stats/unknown-context-after-compaction",
      upstreamTests: [STATS],
      seed: (manager, refs) => {
        seedChain(manager, refs, [["u1", "user", "first"]]);
        seedAssistant(manager, "response1", 2000, 180_000, 0);
        refs.set("kept", seedUser(manager, "second", 3000));
        seedAssistant(manager, "response2", 4000, 195_000, 0);
        now = T0 + 5000;
        manager.appendCompaction("summary", refs.get("kept") ?? "", 195_000);
        seedUser(manager, "third", 6000);
      },
      steps: [{ op: "getSessionStats" }],
    },
    {
      name: "stats/post-compaction-usage-ignores-zero",
      upstreamTests: [STATS],
      seed: (manager, refs) => {
        seedChain(manager, refs, [["u1", "user", "first"]]);
        seedAssistant(manager, "response1", 2000, 180_000, 0);
        refs.set("kept", seedUser(manager, "second", 3000));
        seedAssistant(manager, "response2", 4000, 195_000, 0);
        now = T0 + 5000;
        manager.appendCompaction("summary", refs.get("kept") ?? "", 195_000);
        seedUser(manager, "third", 6000);
        seedAssistant(manager, "response3", 7000, 25_000, 0);
        seedUser(manager, "continue", 8000);
        seedAssistant(manager, "partial", 9000, 0, 0);
      },
      steps: [{ op: "getSessionStats" }],
    },
  ];
}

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

function normalize(value: Json, root: string, parentKey?: string, inToolArgs = false): Json {
  if (typeof value === "string") {
    return value.replaceAll(root, "$ROOT").replaceAll(encodedRoot(root), "$ENCODED_ROOT");
  }
  if (Array.isArray(value)) {
    return value.map((item) => normalize(item, root, parentKey, inToolArgs));
  }
  if (isObject(value)) {
    const role = typeof value["role"] === "string" ? value["role"] : undefined;
    const type = typeof value["type"] === "string" ? value["type"] : undefined;
    const durationOwner =
      !inToolArgs &&
      (role === "assistant" || role === "toolResult" || type === "tool_execution_end");
    const wallTimeOwner = !inToolArgs && parentKey === "structuredContent";
    const out: JsonObject = {};
    for (const [key, item] of Object.entries(value)) {
      const name = key.replaceAll(root, "$ROOT").replaceAll(encodedRoot(root), "$ENCODED_ROOT");
      const childInToolArgs =
        inToolArgs ||
        (type === "toolCall" && key === "arguments") ||
        ((type === "tool_execution_start" || type === "tool_execution_update") && key === "args");
      const wallClock =
        (durationOwner && key === "durationMs") || (wallTimeOwner && key === "wall_time_seconds");
      out[name] =
        wallClock && typeof item === "number" ? 0 : normalize(item, root, key, childInToolArgs);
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

/** Run one step on the runtime; the recorded `result` or `error`. */
async function runStep(
  runtime: AgentSessionRuntime,
  step: Step,
  refs: Map<string, string>,
  root: string,
): Promise<JsonObject> {
  try {
    return await perform(runtime, step, refs, root);
  } catch (error: unknown) {
    return { error: errorText(error) };
  }
}

/** A file reference, or a `$ROOT`-based path. */
const filePath = (value: string, refs: Map<string, string>, root: string): string =>
  refs.get(value) ?? value.replaceAll("$ROOT", root);

/** One step's upstream call and its recorded result. */
// oxlint-disable-next-line typescript/consistent-return -- the switch is exhaustive over Step["op"] (switch-exhaustiveness-check)
async function perform(
  runtime: AgentSessionRuntime,
  step: Step,
  refs: Map<string, string>,
  root: string,
): Promise<JsonObject> {
  const { session } = runtime;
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
    case "newSession":
      return {
        result: toJson(
          await runtime.newSession(
            step.parentSession === undefined
              ? undefined
              : { parentSession: filePath(step.parentSession, refs, root) },
          ),
        ),
      };
    case "switchSession":
      return {
        result: toJson(
          await runtime.switchSession(
            filePath(step.session, refs, root),
            step.cwdOverride === undefined
              ? undefined
              : { cwdOverride: filePath(step.cwdOverride, refs, root) },
          ),
        ),
      };
    case "fork": {
      const targetId =
        step.target === "$leaf"
          ? (session.sessionManager.getLeafId() ?? "")
          : (refs.get(step.target) ?? step.target);
      return {
        targetId,
        result: toJson(
          await runtime.fork(
            targetId,
            step.position === undefined ? undefined : { position: step.position },
          ),
        ),
      };
    }
    case "importFromJsonl":
      return {
        result: toJson(
          await runtime.importFromJsonl(
            filePath(step.source, refs, root),
            step.cwdOverride === undefined ? undefined : filePath(step.cwdOverride, refs, root),
          ),
        ),
      };
    case "getSessionStats":
      return { result: toJson(session.getSessionStats()) };
  }
}

/** Run a `during` step inside a scripted response and record the operation state it saw. */
async function recordDuring(
  runtime: AgentSessionRuntime,
  step: Step,
  refs: Map<string, string>,
  root: string,
): Promise<JsonObject> {
  const { session } = runtime;
  const recorded = await runStep(runtime, step, refs, root);
  return { ...recorded, isCompacting: session.isCompacting, isStreaming: session.isStreaming };
}

/** Every `.jsonl` file under `root`, sorted. */
const sessionFilesUnder = (root: string): string[] =>
  readdirSync(root, { recursive: true, encoding: "utf8" })
    .filter((name) => name.endsWith(".jsonl"))
    .map((name) => join(root, name))
    .toSorted();

/** The `id` of a session file's header line. */
function headerId(file: string): string {
  const header = JSON.parse(readFileSync(file, "utf8").split("\n")[0] ?? "null") as Json;
  return isObject(header) && typeof header["id"] === "string" ? header["id"] : "";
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
  for (const dir of scenario.dirs ?? []) {
    mkdirSync(dir.replaceAll("$ROOT", root), { recursive: true });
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
  if (scenario.inMemory === true) {
    initialManager = SessionManager.inMemory(cwd);
  } else if (scenario.seed === undefined) {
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
  // Lifecycle scenarios record the session ids the runtime itself creates, in order: the initial
  // session's unless it was seeded, then each new id a step leaves the runtime on.
  if (scenario.lifecycle === true && scenario.seed !== undefined) {
    sessionIds.length = 0;
  }
  scenario.files?.(root, refs);
  now = T0;
  const files = sessionFilesUnder(root)
    .filter((file) => file !== initialManager.getSessionFile())
    .map((file) => ({ path: file, lines: parseJsonLines(readFileSync(file, "utf8")) }));
  const knownIds = new Set<string>([
    initialManager.getSessionId(),
    ...files.map((file) => headerId(file.path)),
  ]);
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
            during = recordDuring(runtime, inFlight, refs, root);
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
    const recorded = await runStep(runtime, step, refs, root);
    await session.waitForIdle();
    unsubscribe();
    const current = runtime.session;
    // A replaced session's entries are all new to the step.
    const from = current === session ? entriesBefore : 0;
    if (scenario.lifecycle === true && !knownIds.has(current.sessionId)) {
      knownIds.add(current.sessionId);
      sessionIds.push(current.sessionId);
    }
    if (step.refFile !== undefined && current.sessionFile !== undefined) {
      refs.set(step.refFile, current.sessionFile);
    }
    if (step.op === "prompt") {
      const ids = lastMessageIds(current, from);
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
      newEntries: toJson(current.sessionManager.getEntries().slice(from)),
      leafId: current.sessionManager.getLeafId(),
      sessionName: current.sessionName ?? null,
      thinkingLevel: current.thinkingLevel,
      isCompacting: current.isCompacting,
      messages: toJson(current.messages),
      pendingResponses: registration.getPendingResponseCount(),
      ...(scenario.lifecycle === true
        ? {
            sessionFile: current.sessionFile ?? null,
            sessionId: current.sessionId,
            cwd: runtime.cwd,
            stats: toJson(current.getSessionStats()),
          }
        : {}),
    });
  }
  now = T0;
  const file = runtime.session.sessionFile;
  await runtime.dispose();
  registration.unregister();
  // A lifecycle step may leave the runtime on a session that has not been written yet.
  const lines =
    file === undefined || !existsSync(file) ? null : parseJsonLines(readFileSync(file, "utf8"));
  const sessionFiles =
    scenario.lifecycle === true
      ? sessionFilesUnder(root).map((path) => {
          const opened = SessionManager.open(path);
          const context = opened.buildSessionContext();
          return {
            path,
            lines: parseJsonLines(readFileSync(path, "utf8")),
            context: toJson({
              messages: context.messages,
              thinkingLevel: context.thinkingLevel,
              model: context.model ?? null,
            }),
            leafId: opened.getLeafId(),
          };
        })
      : undefined;
  rmSync(dirname(root), { recursive: true, force: true });
  const input: JsonObject = {
    upstreamTests: scenario.upstreamTests,
    t0: T0,
    packageDir: PACKAGE_DIR,
    models: toJson(models),
    ...(scenario.settings === undefined ? {} : { settings: scenario.settings }),
    ...(seed === undefined ? {} : { seed: normalize(seed, root) }),
    ...(scenario.inMemory === true ? { inMemory: true } : {}),
    ...(scenario.lifecycle === true ? { files: normalize(toJson(files), root) } : {}),
    ...(scenario.dirs === undefined ? {} : { dirs: scenario.dirs }),
    refs: normalize(toJson(Object.fromEntries(refs)), root),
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
        ...(sessionFiles === undefined ? {} : { sessionFiles: toJson(sessionFiles) }),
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
const lifecycleCases: Case[] = [];
for (const scenario of lifecycleScenarios()) {
  lifecycleCases.push(await runScenario({ ...scenario, lifecycle: true }));
}
writeVectors("vectors/harness/lifecycle.json", lifecycleCases);
