// Ported from earendil-works/pi packages/coding-agent/test/agent-session-auto-compaction-queue.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/agent-session-compaction.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/agent-session-dynamic-tools.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/agent-session-retry.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/args.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/compaction-summary-reasoning.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/initial-message.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/models-json-error-diagnostic.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/package-manager.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/print-mode.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/prompt-templates.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/resource-loader.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/sdk-session-manager.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/settings-diagnostics.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/skills.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/agent-session-bash-persistence.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/agent-session-compaction-model-overrides.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/agent-session-compaction.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/agent-session-prompt.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/agent-session-queue.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/agent-session-retry-events.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/agent-session-tool-orchestration.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/agent-session-tool-result-images.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/11227-recovery-omits-tool-results.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/5208-late-bash-output.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/5217-compaction-reason.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/5303-bash-output-truncation.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/6647-compaction-retries-transient-stream-drop.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/7048-compaction-truncated-summary.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/7253-manual-compact-during-response.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/7269-cli-end-of-options.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/7290-json-stream-linear.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/7911-json-stream-usage.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/9340-9777-auto-compaction-cancellation.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/pre-prompt-compaction-no-continue.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/request-size-overflow.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/system-prompt.test.ts (MIT).
import { execFileSync, spawn } from "node:child_process";
/// <reference types="node" />
/* oxlint-disable no-await-in-loop -- scenarios, phases and prompts run strictly in order */
/* oxlint-disable no-restricted-types -- JSON data uses null for JS null */
import crypto from "node:crypto";
import { once } from "node:events";
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { findPackageJSON, syncBuiltinESMExports } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath, pathToFileURL } from "node:url";

import {
  createAgentSession,
  DefaultResourceLoader,
  ModelRuntime,
  parseArgs,
  SessionManager,
  SettingsManager,
} from "@earendil-works/pi-coding-agent";
import type {
  AgentSession,
  AgentSessionEvent,
  CreateAgentSessionOptions,
} from "@earendil-works/pi-coding-agent";

type ThinkingLevel = NonNullable<CreateAgentSessionOptions["thinkingLevel"]>;
type ProviderConfigInput = Parameters<ModelRuntime["registerProvider"]>[1];
type ChatModelConfig = Extract<
  NonNullable<ProviderConfigInput["models"]>[number],
  { type?: "chat" }
>;

// HARNESS-* vectors: upstream's real `createAgentSession` (`core/sdk.ts`) and `AgentSession` from
// `@earendil-works/pi-coding-agent@1.10.0`, driven the way print mode
// drives them, with upstream's faux provider (`registerFauxProvider` of the pi-ai instance that
// package resolves) and the real built-in tools in a temporary directory. The session is set up as
// `ovo -p` sets it up: in-memory settings (no settings files: every default), no extensions, skills,
// prompt templates, themes or context files, a file-backed session in a custom session directory.
// Determinism, by the least invasive means (all listed):
// - `Date`: a subclass whose zero-argument constructor and `Date.now()` return the frozen `T0`;
//   `new Date(x)` and `Date.parse` are untouched; TZ=UTC. Durations come from `performance.now()`
//   and stay real: every `durationMs` is recorded as 0 and compared by presence only (class
//   `wall-clock`); session text is recorded as parsed lines for the same reason.
// - `crypto.randomUUID` (entry ids): replaced through `syncBuiltinESMExports()`; returns
//   `${hex8(n)}-0000-4000-8000-${hex12(n)}` for n = 1, 2, … (counter reset per scenario).
// - `crypto.getRandomValues` (pi-ai's `uuidv7`): fills zeros, so the session id is a function of the
//   frozen clock and pi-ai's process-wide sequence; it is recorded with the session file and the Rust
//   replay feeds it to its injected id source.
// - Faux: provider `faux`, api `faux-harness`, `tokenSize` 4..4 (fixed chunks), explicit tool-call
//   ids, every scripted message built by `fauxAssistantMessage` with timestamp `T0`. Each scripted
//   response is served by a factory that records the request it receives (transcript context and
//   the `reasoning` / `sessionId` options).
// - Environment: provider credentials are removed from `process.env`; HOME is `$ROOT/home`, TMPDIR
//   `$ROOT/tmp`, PI_CODING_AGENT_DIR `$ROOT/agent`, PI_PACKAGE_DIR the fixed `/pi-package` (the
//   docs paths of the system prompt and of the login help).
// - Filesystem: one temporary root per scenario, exactly ROOT_LENGTH (128) characters long on every
//   machine (faux usage counts prompt characters and the cwd is in the prompt), written as `$ROOT` in inputs and outputs (and as
//   `$ENCODED_ROOT` inside encoded session directory names); the
//   working directory is `$ROOT/work`, sessions live in `$ROOT/sessions`.
// - Events: `message_update` keeps only `assistantMessageEvent` without `partial` (the live partial
//   object is mutated after delivery); `tool_execution_update` is not recorded (bash output
//   throttling is timing-dependent; TOOLS-BASH covers updates).
// - Parallel tool calls finish in a fixed order (a 0.5 s bash call next to a read), since
//   `tool_execution_end` follows completion order.
// - Aborts fire from the event listener: on the first `text_delta` (mid-stream, with
//   `tokensPerSecond` pacing) or a fixed delay after `tool_execution_start` (mid-tool).

process.env["TZ"] = "UTC";

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
type JsonObject = Record<string, Json>;
type Case = { name: string; input: JsonObject; expected: JsonObject; classes: string[] };

const UPSTREAM = "@earendil-works/pi-coding-agent@1.10.0";
const SCRIPT = "scripts/parity/generate-harness.ts";
const PACKAGE_DIR = "/pi-package";
const T0 = Date.UTC(2026, 0, 2, 3, 4, 5, 678);
const RealDate = Date;
// The frozen clock: T0, or `T0 + at` while a prompt that sets `at` runs (compaction compares
// assistant timestamps with compaction entry timestamps, so later prompts need a later clock).
let now = T0;
const BASE_TMP = realpathSync(tmpdir());
// Faux usage counts the prompt's characters and the cwd is part of the prompt, so every scenario
// root has the same length on every machine: a fresh temporary directory, then a padding directory
// inside it so the root path is exactly ROOT_LENGTH characters long.
const ROOT_LENGTH = 128;

/** A fresh scenario root of exactly ROOT_LENGTH characters; remove it with `removeRoot`. */
function scenarioRoot(prefix: string): string {
  const dir = realpathSync(mkdtempSync(join(BASE_TMP, prefix)));
  const padding = ROOT_LENGTH - dir.length - 1;
  if (padding < 1) {
    throw new Error(
      `generator: temporary directory ${dir} is too long for ${String(ROOT_LENGTH)} characters`,
    );
  }
  const root = join(dir, "r".repeat(padding));
  mkdirSync(root);
  return root;
}

/** Remove a root made by `scenarioRoot` together with its temporary parent. */
function removeRoot(root: string): void {
  rmSync(dirname(root), { recursive: true, force: true });
}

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

// The faux provider must be the pi-ai instance @earendil-works/pi-coding-agent itself resolves.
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
// oxlint-disable-next-line no-unsafe-type-assertion -- package.json of an installed package
const piAiPackage = JSON.parse(readFileSync(piAiPackageJson, "utf8")) as PackageJson;
if (piAiPackage.version !== "1.10.0") {
  throw new Error(`generator: pi-ai ${piAiPackage.version} resolved, expected 1.10.0`);
}
const compatExport = piAiPackage.exports["./compat"];
const compatPath = compatExport?.import ?? compatExport?.default;
if (compatPath === undefined) {
  throw new Error("generator: pi-ai has no ./compat export");
}
type FauxCore = {
  api: NonNullable<ProviderConfigInput["api"]>;
  provider: string;
  models: Array<ChatModelConfig & { provider: string; baseUrl: string }>;
  stream: unknown;
  streamSimple: unknown;
  setResponses: (responses: unknown[]) => void;
  getPendingResponseCount: () => number;
  state: { callCount: number; deferredFetchCount: number; cancelledDeferred: unknown[] };
};
type FauxModule = {
  registerFauxProvider: (
    options: JsonObject & { api?: string; provider?: string },
  ) => FauxRegistration;
  createFauxCore: (options: JsonObject & { api?: string; provider?: string }) => FauxCore;
  registerApiProvider: (
    provider: {
      api: NonNullable<ProviderConfigInput["api"]>;
      stream: unknown;
      streamSimple: unknown;
    },
    sourceId: string,
  ) => void;
  unregisterApiProviders: (sourceId: string) => void;
  fauxAssistantMessage: (content: Json, options: JsonObject) => JsonObject;
  fauxText: (text: string) => Json;
  fauxThinking: (text: string) => Json;
  fauxToolCall: (name: string, args: JsonObject, options: { id: string }) => Json;
};
type FauxRegistration = {
  api: NonNullable<ProviderConfigInput["api"]>;
  models: Array<ChatModelConfig & { provider: string; baseUrl: string }>;
  setResponses: (responses: unknown[]) => void;
  getPendingResponseCount: () => number;
  unregister: () => void;
};
// oxlint-disable-next-line no-unsafe-type-assertion -- the module shape is checked by its use below
const faux = (await import(
  pathToFileURL(join(dirname(piAiPackageJson), compatPath)).href
)) as FauxModule;
const fauxIndexPath = join(dirname(piAiPackageJson), piAiPackage.exports["."]?.import ?? "");
// oxlint-disable-next-line no-unsafe-type-assertion -- builders live in the package entry
const builders = (await import(pathToFileURL(fauxIndexPath).href)) as FauxModule;

type FauxModel = {
  id: string;
  name?: string;
  reasoning?: boolean;
  input?: string[];
  contextWindow?: number;
  maxTokens?: number;
  rank?: number;
  label?: string;
};
type Create = {
  /** Faux model id passed as the explicit model (`--model`); absent: upstream's resolution. */
  model?: string;
  thinkingLevel?: ThinkingLevel;
  tools?: string[];
  excludeTools?: string[];
  noTools?: "all";
};
type Abort =
  | { on: "text_delta"; action?: "abort" | "compact" }
  | { on: "tool_execution_start"; delayMs: number }
  | { on: "compaction_start"; delayMs: number };
type Image = { type: "image"; data: string; mimeType: string };
/** One queued or executed operation fired from the event listener exactly once. */
type ActionOp =
  | { type: "steer"; text: string; images?: Image[] }
  | { type: "followUp"; text: string; images?: Image[] }
  | { type: "clearQueue" }
  | { type: "prompt"; text: string; streamingBehavior?: "steer" | "followUp" }
  | { type: "executeBash"; command: string; excludeFromContext?: boolean }
  | { type: "abortBash" }
  | { type: "setSteeringMode"; mode: "all" | "one-at-a-time" }
  | { type: "setFollowUpMode"; mode: "all" | "one-at-a-time" }
  | { type: "reload"; snapshotCommands?: true }
  | { type: "write"; path: string; content: string }
  | { type: "remove"; path: string };
type Action = {
  on:
    | "text_delta"
    | "tool_execution_start"
    | "agent_end"
    | "bash_execution_update"
    | "compaction_start";
  op: ActionOp;
};
type Prompt = {
  /** The prompt text; absent for a manual `compact` step. */
  text?: string;
  images?: Image[];
  /** `streamingBehavior` of the prompt call, for queue-into-run prompts. */
  streamingBehavior?: "steer" | "followUp";
  /** Run `session.compact(customInstructions)` instead of a prompt. */
  compact?: { customInstructions?: string };
  responses: JsonObject[];
  abort?: Abort;
  /** Queue and bash operations fired from the event listener, each exactly once. */
  actions?: Action[];
  /** Operations run in order after the run settles, each awaited (the idle execution path). */
  afterIdle?: ActionOp[];
  /**
   * Do not record `bash_execution_update` for this step. Pipe chunk segmentation of very large
   * output is kernel/reader scheduling, not upstream behavior portable enough to byte-freeze; small
   * chunk-boundary scenarios keep the events.
   */
  omitBashChunkEvents?: true;
  /** Clock offset from T0 (ms) while this step runs; scripted responses carry it as timestamp. */
  at?: number;
};
type Phase = { open?: true; create: Create; prompts: Prompt[] };
type Scenario = {
  name: string;
  upstreamTests: string[];
  files?: Record<string, string>;
  models?: FauxModel[];
  /** Register the faux provider without credentials. */
  noAuth?: true;
  tokensPerSecond?: number;
  /** Permission mode of the scenario TMPDIR, for deterministic output-spill failure cases. */
  tmpMode?: number;
  /** In-memory settings (`SettingsManager.inMemory`), e.g. `{ compaction: {...} }`. */
  settings?: JsonObject;
  /**
   * File-backed settings: written as the agent/project settings.json before session creation and
   * loaded through `SettingsManager.create`, so `reload` picks up external writes. Mutually
   * exclusive with `settings`.
   */
  settingsFiles?: { agent?: JsonObject; project?: JsonObject };
  /**
   * Record `maxRetries` and `maxRetryDelayMs` of every provider request in the case, on top of the
   * always-recorded keys. Off by default because pi sets the retry-delay cap on every ordinary
   * request, so recording it unconditionally would rewrite every case.
   */
  recordRetryOptions?: true;
  /**
   * Enable skills, prompt templates and context files in the resource loader (all disabled by
   * default).
   */
  resources?: true;
  /** Files written into the agent directory before the first phase, keys relative to it. */
  agentFiles?: Record<string, string>;
  /**
   * Entries written with upstream's SessionManager before the first phase, which then opens the
   * file; the resulting lines are recorded in the case input.
   */
  seed?: (manager: SessionManager) => void;
  /**
   * Upstream mints this many summarization routing ids (`sessionId ?? uuidv7()`) whose stream then
   * fails before dispatch, so no request records them. The replay feeds back explicit placeholders
   * to keep consumption strict.
   */
  unobservedRoutingIds?: number;
  phases: Phase[];
};

const text = (value: string): Json => builders.fauxText(value);
const thinking = (value: string): Json => builders.fauxThinking(value);
const call = (name: string, args: JsonObject, id: string): Json =>
  builders.fauxToolCall(name, args, { id });
const reply = (content: Json[], options: JsonObject = {}): JsonObject =>
  builders.fauxAssistantMessage(content, { timestamp: T0, ...options });
const toolUse = (...calls: Json[]): JsonObject => reply(calls, { stopReason: "toolUse" });

const PNG_1X1 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

function scenarios(): Scenario[] {
  return [
    {
      name: "plain-answer",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-prompt.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [{ text: "Say hello.", responses: [reply([text("Hello!")])] }],
        },
      ],
    },
    {
      name: "invalid-http-idle-timeout-prompt",
      upstreamTests: [],
      settings: { httpIdleTimeoutMs: -1 },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [{ text: "Say hello.", responses: [] }],
        },
      ],
    },
    {
      name: "invalid-websocket-connect-timeout-prompt",
      upstreamTests: [],
      settings: { websocketConnectTimeoutMs: -1 },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [{ text: "Say hello.", responses: [] }],
        },
      ],
    },
    {
      name: "invalid-http-idle-timeout-summary",
      upstreamTests: [],
      unobservedRoutingIds: 1,
      settings: { httpIdleTimeoutMs: -1, compaction: { keepRecentTokens: 1 } },
      seed: (manager) => {
        seedUser(manager, `Seed 0: ${lorem("context", 50)}`, 0);
        seedAssistant(manager, [text("Noted 0.")], 500);
        seedUser(manager, `Seed 1: ${lorem("context", 50)}`, 1000);
        seedAssistant(manager, [text("Noted 1.")], 1500);
      },
      phases: [
        {
          open: true,
          create: { model: "faux-1" },
          prompts: [{ compact: {}, at: 2000, responses: [] }],
        },
      ],
    },
    {
      name: "invalid-websocket-connect-timeout-summary",
      upstreamTests: [],
      unobservedRoutingIds: 1,
      settings: { websocketConnectTimeoutMs: -1, compaction: { keepRecentTokens: 1 } },
      seed: (manager) => {
        seedUser(manager, `Seed 0: ${lorem("context", 50)}`, 0);
        seedAssistant(manager, [text("Noted 0.")], 500);
        seedUser(manager, `Seed 1: ${lorem("context", 50)}`, 1000);
        seedAssistant(manager, [text("Noted 1.")], 1500);
      },
      phases: [
        {
          open: true,
          create: { model: "faux-1" },
          prompts: [{ compact: {}, at: 2000, responses: [] }],
        },
      ],
    },
    {
      name: "default-model-selection",
      upstreamTests: ["packages/coding-agent/test/sdk-session-manager.test.ts"],
      models: [{ id: "faux-1" }, { id: "faux-2" }],
      phases: [
        { create: {}, prompts: [{ text: "Which model?", responses: [reply([text("faux-1.")])] }] },
      ],
    },
    {
      name: "explicit-model-and-thinking",
      upstreamTests: [],
      models: [{ id: "faux-1" }, { id: "faux-think", reasoning: true }],
      phases: [
        {
          create: { model: "faux-think", thinkingLevel: "low" },
          prompts: [
            {
              text: "Think a little.",
              responses: [reply([thinking("Small thought."), text("Done.")])],
            },
          ],
        },
      ],
    },
    {
      name: "thinking-and-answer",
      upstreamTests: [],
      models: [{ id: "faux-think", reasoning: true }],
      phases: [
        {
          create: { model: "faux-think", thinkingLevel: "high" },
          prompts: [
            {
              text: "What is 6 times 7? Think first.",
              responses: [reply([thinking("Six sevens are forty-two."), text("42")])],
            },
          ],
        },
      ],
    },
    {
      name: "thinking-clamped-without-reasoning",
      upstreamTests: [],
      phases: [
        {
          create: { model: "faux-1", thinkingLevel: "high" },
          prompts: [{ text: "Hi.", responses: [reply([text("Hi.")])] }],
        },
      ],
    },
    {
      name: "read-edit-bash-task",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-tool-orchestration.test.ts"],
      files: { "greeting.txt": "hello world\n" },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Change world to pi in greeting.txt and show the file.",
              responses: [
                toolUse(call("read", { path: "greeting.txt" }, "call-read")),
                toolUse(
                  call(
                    "edit",
                    { path: "greeting.txt", edits: [{ oldText: "world", newText: "pi" }] },
                    "call-edit",
                  ),
                ),
                toolUse(call("bash", { command: "cat greeting.txt" }, "call-bash")),
                reply([text("greeting.txt now says hello pi.")]),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "write-then-run",
      upstreamTests: [],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Create hello.sh that prints hi and run it.",
              responses: [
                toolUse(call("write", { path: "hello.sh", content: "echo hi\n" }, "call-write")),
                toolUse(call("bash", { command: "sh hello.sh" }, "call-run")),
                reply([text("It printed hi.")]),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "failing-tool",
      upstreamTests: [],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Read missing.txt.",
              responses: [
                toolUse(call("read", { path: "missing.txt" }, "call-missing")),
                toolUse(call("bash", { command: "echo oops >&2; exit 3" }, "call-exit")),
                reply([text("The file does not exist and the command failed.")]),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "parallel-tool-calls",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-tool-orchestration.test.ts"],
      files: { "a.txt": "alpha\n", "b.txt": "beta\n" },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Run the slow command and read b.txt.",
              responses: [
                toolUse(
                  call("bash", { command: "sleep 0.5; echo slow" }, "call-a"),
                  call("read", { path: "b.txt" }, "call-b"),
                ),
                reply([text("slow and beta.")]),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "tools-allowlist",
      upstreamTests: ["packages/coding-agent/test/sdk-tools.test.ts"],
      phases: [
        {
          create: { model: "faux-1", tools: ["read"] },
          prompts: [{ text: "Only read is available.", responses: [reply([text("Understood.")])] }],
        },
      ],
    },
    {
      name: "tools-modifiers",
      upstreamTests: ["packages/coding-agent/test/sdk-tools.test.ts"],
      phases: [
        {
          create: { model: "faux-1", tools: ["-bash", "-edit"] },
          prompts: [{ text: "Without bash and edit.", responses: [reply([text("Understood.")])] }],
        },
      ],
    },
    {
      name: "tools-pattern",
      upstreamTests: [],
      phases: [
        {
          create: { model: "faux-1", tools: ["re*", "write"] },
          prompts: [{ text: "Pattern allowlist.", responses: [reply([text("Understood.")])] }],
        },
      ],
    },
    {
      name: "no-tools",
      upstreamTests: [],
      phases: [
        {
          create: { model: "faux-1", noTools: "all" },
          prompts: [{ text: "No tools at all.", responses: [reply([text("Understood.")])] }],
        },
      ],
    },
    {
      name: "resume-second-prompt",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-prompt.test.ts"],
      models: [{ id: "faux-think", reasoning: true }],
      phases: [
        {
          create: { model: "faux-think", thinkingLevel: "minimal" },
          prompts: [{ text: "Remember the word kiwi.", responses: [reply([text("Remembered.")])] }],
        },
        {
          open: true,
          create: {},
          prompts: [{ text: "Which word?", responses: [reply([text("kiwi")])] }],
        },
      ],
    },
    {
      name: "resume-with-tools-subset",
      upstreamTests: [],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [{ text: "First turn.", responses: [reply([text("One.")])] }],
        },
        {
          open: true,
          create: { tools: ["read", "write"] },
          prompts: [{ text: "Second turn.", responses: [reply([text("Two.")])] }],
        },
      ],
    },
    {
      name: "resume-with-tool-modifier",
      upstreamTests: [],
      phases: [
        {
          create: { model: "faux-1", tools: ["-bash"] },
          prompts: [{ text: "First turn.", responses: [reply([text("One.")])] }],
        },
        {
          open: true,
          create: { tools: ["+bash"] },
          prompts: [{ text: "Second turn.", responses: [reply([text("Two.")])] }],
        },
      ],
    },
    {
      name: "two-prompts-one-session",
      upstreamTests: [],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            { text: "First.", responses: [reply([text("A.")])] },
            { text: "Second.", responses: [reply([text("B.")])] },
          ],
        },
      ],
    },
    {
      name: "provider-error-retryable-then-success",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-retry-events.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Try again on overload.",
              responses: [
                reply([], {
                  stopReason: "error",
                  errorMessage: "529 overloaded_error: Overloaded",
                }),
                reply([text("Recovered.")]),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "provider-error-retryable-after-tool",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-retry-events.test.ts"],
      files: { "a.txt": "alpha\n" },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Read a.txt.",
              responses: [
                toolUse(call("read", { path: "a.txt" }, "call-a")),
                reply([text("partial")], { stopReason: "error", errorMessage: "terminated" }),
                reply([text("alpha.")]),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "provider-error-retries-exhausted",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-retry-events.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Keep failing.",
              responses: [1, 2, 3, 4].map(() =>
                reply([], { stopReason: "error", errorMessage: "503 Service Unavailable" }),
              ),
            },
          ],
        },
      ],
    },
    {
      name: "provider-error-not-retryable",
      upstreamTests: [],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Bad request.",
              responses: [
                reply([], {
                  stopReason: "error",
                  errorMessage: "400 invalid_request_error: bad input",
                }),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "length-stop",
      upstreamTests: [],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Write a lot.",
              responses: [reply([text("Cut off")], { stopReason: "length" })],
            },
          ],
        },
      ],
    },
    {
      name: "no-scripted-response",
      upstreamTests: [],
      phases: [
        { create: { model: "faux-1" }, prompts: [{ text: "Nobody answers.", responses: [] }] },
      ],
    },
    {
      name: "abort-mid-stream",
      upstreamTests: [],
      tokensPerSecond: 20,
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Write slowly.",
              responses: [reply([text("one two three four five six seven eight nine ten")])],
              abort: { on: "text_delta" },
            },
          ],
        },
      ],
    },
    {
      name: "abort-mid-tool",
      upstreamTests: [],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Run a long command.",
              responses: [
                toolUse(call("bash", { command: "sleep 30" }, "call-sleep")),
                reply([text("never")]),
              ],
              abort: { on: "tool_execution_start", delayMs: 300 },
            },
          ],
        },
      ],
    },
    {
      name: "image-attachment",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-tool-result-images.test.ts"],
      models: [{ id: "faux-1", input: ["text", "image"] }],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "What is in this image?",
              images: [{ type: "image", mimeType: "image/png", data: PNG_1X1 }],
              responses: [reply([text("A single pixel.")])],
            },
          ],
        },
      ],
    },
    {
      name: "no-api-key",
      upstreamTests: [],
      noAuth: true,
      phases: [{ create: { model: "faux-1" }, prompts: [{ text: "Hello?", responses: [] }] }],
    },
    // RUNTIME-QUEUE: steering and follow-up queue semantics. The delivery positions are proven
    // by the request contexts (a steered text sits at the end of the next call's messages) and by
    // the queue_update events (enqueue, delivery-time removal, and the empty arrays after clearQueue).
    {
      name: "queue-steer-mid-stream",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-queue.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Run the slow tool.",
              responses: [
                toolUse(call("bash", { command: "sleep 0.3; echo tool-done" }, "call-slow")),
                reply([text("Tool done, steering noted.")]),
              ],
              actions: [
                { on: "tool_execution_start", op: { type: "steer", text: "steering note" } },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "queue-follow-up",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-queue.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "First question.",
              responses: [
                toolUse(call("bash", { command: "sleep 0.3; echo tool-done" }, "call-slow")),
                reply([text("first answer")]),
                reply([text("follow-up answer")]),
              ],
              actions: [
                {
                  on: "tool_execution_start",
                  op: { type: "followUp", text: "follow-up question" },
                },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "queue-idle-before-prompt",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-queue.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "First question.",
              responses: [reply([text("first answer")])],
              afterIdle: [
                { type: "steer", text: "steer queued while idle" },
                { type: "followUp", text: "follow-up queued while idle" },
              ],
            },
            {
              text: "Second question.",
              responses: [reply([text("steer delivered")]), reply([text("follow-up delivered")])],
            },
          ],
        },
      ],
    },
    {
      name: "queue-batch-all",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-queue.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Run the slow tool.",
              responses: [
                toolUse(call("bash", { command: "sleep 0.3; echo tool-done" }, "call-slow")),
                reply([text("both notes")]),
              ],
              actions: [
                { on: "tool_execution_start", op: { type: "steer", text: "first note" } },
                { on: "tool_execution_start", op: { type: "setSteeringMode", mode: "all" } },
                { on: "tool_execution_start", op: { type: "steer", text: "second note" } },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "queue-one-at-a-time",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-queue.test.ts"],
      settings: { steeringMode: "one-at-a-time" },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Run the slow tool.",
              responses: [
                toolUse(call("bash", { command: "sleep 0.3; echo tool-done" }, "call-slow")),
                reply([text("after first note")]),
                reply([text("after second note")]),
              ],
              actions: [
                { on: "tool_execution_start", op: { type: "steer", text: "first note" } },
                { on: "tool_execution_start", op: { type: "steer", text: "second note" } },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "queue-followup-batch-all",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-queue.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Run the slow tool.",
              responses: [
                toolUse(call("bash", { command: "sleep 0.3; echo tool-done" }, "call-slow")),
                reply([text("original turn complete")]),
                reply([text("batched follow-ups")]),
              ],
              actions: [
                { on: "tool_execution_start", op: { type: "followUp", text: "first follow-up" } },
                { on: "tool_execution_start", op: { type: "setFollowUpMode", mode: "all" } },
                { on: "tool_execution_start", op: { type: "followUp", text: "second follow-up" } },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "queue-followup-one-at-a-time",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-queue.test.ts"],
      settings: { followUpMode: "one-at-a-time" },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Run the slow tool.",
              responses: [
                toolUse(call("bash", { command: "sleep 0.3; echo tool-done" }, "call-slow")),
                reply([text("original turn complete")]),
                reply([text("after first follow-up")]),
                reply([text("after second follow-up")]),
              ],
              actions: [
                { on: "tool_execution_start", op: { type: "followUp", text: "first follow-up" } },
                { on: "tool_execution_start", op: { type: "followUp", text: "second follow-up" } },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "queue-prompt-streaming-behavior",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-queue.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Run the slow tool.",
              responses: [
                toolUse(call("bash", { command: "sleep 0.3; echo tool-done" }, "call-slow")),
                reply([text("queued prompt answered")]),
              ],
              actions: [
                {
                  on: "tool_execution_start",
                  op: { type: "prompt", text: "queued through prompt", streamingBehavior: "steer" },
                },
                {
                  on: "tool_execution_start",
                  op: { type: "prompt", text: "rejected prompt" },
                },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "queue-clear",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-queue.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Run the slow tool.",
              responses: [
                toolUse(call("bash", { command: "sleep 0.3; echo tool-done" }, "call-slow")),
                reply([text("no notes arrive")]),
              ],
              actions: [
                { on: "tool_execution_start", op: { type: "steer", text: "first note" } },
                { on: "tool_execution_start", op: { type: "steer", text: "second note" } },
                { on: "tool_execution_start", op: { type: "clearQueue" } },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "queue-steer-images",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-queue.test.ts"],
      models: [{ id: "faux-1", input: ["text", "image"] }],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Run the slow tool.",
              responses: [
                toolUse(call("bash", { command: "sleep 0.3; echo tool-done" }, "call-slow")),
                reply([text("image noted")]),
              ],
              actions: [
                {
                  on: "tool_execution_start",
                  op: {
                    type: "steer",
                    text: "image note",
                    images: [
                      { type: "image", mimeType: "image/png", data: PNG_1X1 },
                      // Photon cannot decode this body either, so upstream and ovo both omit it;
                      // the appended hint proves delivery-time normalization substituted the message.
                      { type: "image", mimeType: "image/png", data: "corrupt" },
                    ],
                  },
                },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "queue-steer-images-auto-resize-off",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-queue.test.ts"],
      settings: { images: { autoResize: false } },
      models: [{ id: "faux-1", input: ["text", "image"] }],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Run the slow tool.",
              responses: [
                toolUse(call("bash", { command: "sleep 0.3; echo tool-done" }, "call-slow")),
                reply([text("image passed through")]),
              ],
              actions: [
                {
                  on: "tool_execution_start",
                  op: {
                    type: "steer",
                    text: "image note",
                    images: [
                      { type: "image", mimeType: "image/png", data: PNG_1X1 },
                      // With auto-resize disabled upstream never decodes supported MIME bodies:
                      // even this corrupt payload is normalized to base64 and delivered inline.
                      { type: "image", mimeType: "image/png", data: "corrupt" },
                      { type: "image", mimeType: "image/png", data: "AA==AA" },
                      { type: "image", mimeType: "image/png", data: "-_" },
                    ],
                  },
                },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "queue-followup-at-agent-end",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-queue.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Only question.",
              responses: [reply([text("only answer")]), reply([text("late follow-up answer")])],
              actions: [{ on: "agent_end", op: { type: "followUp", text: "too late follow-up" } }],
            },
          ],
        },
      ],
    },
    {
      name: "queue-slash-text-without-extensions",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-queue.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Run the slow tool.",
              responses: [
                toolUse(call("bash", { command: "sleep 0.3; echo tool-done" }, "call-slow")),
                reply([text("slash text delivered")]),
              ],
              actions: [
                { on: "tool_execution_start", op: { type: "steer", text: "/not-a-command here" } },
              ],
            },
          ],
        },
      ],
    },
    // RUNTIME-BASH: user shell execution. Idle executions record straight into the session;
    // executions finishing mid-stream defer to the agent_end flush, which the session line order
    // proves. Wall-clock-sensitive output (sleep pacing) never enters the vectors because every
    // command's bytes are deterministic.
    {
      name: "bash-basic",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-bash-persistence.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Hi.",
              responses: [reply([text("hello")])],
              afterIdle: [{ type: "executeBash", command: "echo bash-basic-output" }],
            },
          ],
        },
      ],
    },
    {
      name: "bash-exit-stderr",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-bash-persistence.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Hi.",
              responses: [reply([text("hello")])],
              afterIdle: [
                {
                  type: "executeBash",
                  command: "printf 'stdout-part\n'; sleep 0.1; printf 'stderr-part\n' >&2; exit 7",
                },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "bash-streaming-defer",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-bash-persistence.test.ts"],
      tokensPerSecond: 20,
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Write slowly.",
              responses: [reply([text("one two three four five six seven eight nine ten")])],
              actions: [
                {
                  on: "text_delta",
                  op: { type: "executeBash", command: "echo deferred-bash" },
                },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "bash-abort",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-bash-persistence.test.ts"],
      tokensPerSecond: 20,
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Write slowly.",
              responses: [reply([text("one two three four five six seven eight nine ten")])],
              actions: [
                {
                  on: "text_delta",
                  op: { type: "executeBash", command: "echo aborted-output; sleep 30" },
                },
                { on: "bash_execution_update", op: { type: "abortBash" } },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "bash-late-output",
      upstreamTests: ["packages/coding-agent/test/suite/regressions/5208-late-bash-output.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Hi.",
              responses: [reply([text("hello")])],
              afterIdle: [
                {
                  type: "executeBash",
                  command: "echo before-shell-exit; (sleep 0.5; echo late-output) & exit 0",
                },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "bash-ansi",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-bash-persistence.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Hi.",
              responses: [reply([text("hello")])],
              afterIdle: [
                {
                  type: "executeBash",
                  command: String.raw`printf '\x1b[31mERROR: file.py:1\x1b[0'; sleep 0.1; printf 'm\n'`,
                },
                {
                  type: "executeBash",
                  command: String.raw`printf 'before\x1b'; sleep 0.1; printf '[32mafter\n'`,
                },
                {
                  type: "executeBash",
                  command: String.raw`printf 'a\x1b]0;window '; sleep 0.1; printf 'title\x1b'; sleep 0.1; printf '%s\n' '\b'`,
                },
                {
                  type: "executeBash",
                  command: String.raw`printf 'a\x1b]0;first\nsecond'; sleep 0.1; printf '\x07rest\n'`,
                },
                {
                  type: "executeBash",
                  command: String.raw`printf 'x\x1b\\123\n'`,
                },
                {
                  type: "executeBash",
                  command: String.raw`printf 'ok'; sleep 0.1; printf '\xc3'`,
                },
                {
                  type: "executeBash",
                  command: String.raw`printf '\xe0'; sleep 0.1; printf '\x80'; sleep 0.1; printf 'end\n'`,
                },
                {
                  type: "executeBash",
                  command: `printf '\\x1b]${"x".repeat(300)}'; sleep 0.2; printf 'done\\n'`,
                },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "bash-truncation",
      upstreamTests: [
        "packages/coding-agent/test/suite/regressions/5303-bash-output-truncation.test.ts",
      ],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Hi.",
              responses: [reply([text("hello")])],
              afterIdle: [{ type: "executeBash", command: "seq 1 20000" }],
              omitBashChunkEvents: true,
            },
          ],
        },
      ],
    },
    {
      name: "bash-truncation-spill-error",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-bash-persistence.test.ts"],
      tmpMode: 0o555,
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Hi.",
              responses: [reply([text("hello")])],
              afterIdle: [{ type: "executeBash", command: "seq 1 20000" }],
              omitBashChunkEvents: true,
            },
          ],
        },
      ],
    },
    {
      name: "bash-exclude-from-context",
      upstreamTests: [],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Hi.",
              responses: [reply([text("hello")])],
              afterIdle: [
                {
                  type: "executeBash",
                  command: "echo hidden-from-model",
                  excludeFromContext: true,
                },
              ],
            },
            {
              text: "Second question.",
              responses: [reply([text("second answer")])],
            },
          ],
        },
      ],
    },
    {
      name: "bash-agent-bin-path",
      upstreamTests: [],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Hi.",
              responses: [reply([text("hello")])],
              afterIdle: [
                {
                  type: "executeBash",
                  command:
                    "mkdir -p ../agent/bin && { echo '#!/bin/sh'; echo 'echo agent-bin-ran'; } > ../agent/bin/ovo-vector-bin && chmod +x ../agent/bin/ovo-vector-bin",
                },
                { type: "executeBash", command: "ovo-vector-bin" },
              ],
            },
          ],
        },
      ],
    },
    {
      name: "bash-shell-path",
      upstreamTests: [],
      settings: { shellPath: "/bin/sh" },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Hi.",
              responses: [reply([text("hello")])],
              afterIdle: [{ type: "executeBash", command: "echo $0" }],
            },
          ],
        },
      ],
    },
    {
      name: "bash-prefix",
      upstreamTests: [],
      settings: { shellCommandPrefix: "echo prefix-ran" },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Hi.",
              responses: [reply([text("hello")])],
              afterIdle: [{ type: "executeBash", command: "echo command-ran" }],
              omitBashChunkEvents: true,
            },
          ],
        },
      ],
    },
  ];
}

// Small context windows and compaction settings make each path reachable with short prompts. Later
// prompts run with a later clock (`at`) and their scripted responses carry that timestamp, because
// upstream ignores assistant messages that are not newer than the latest compaction.
const SUITE_COMPACTION = "packages/coding-agent/test/suite/agent-session-compaction.test.ts";
const QUEUE_COMPACTION = "packages/coding-agent/test/agent-session-auto-compaction-queue.test.ts";
const RETRY_TRANSIENT =
  "packages/coding-agent/test/suite/regressions/6647-compaction-retries-transient-stream-drop.test.ts";
const lorem = (word: string, count: number): string => `${word} `.repeat(count);
const replyAt = (ms: number, content: Json[], options: JsonObject = {}): JsonObject =>
  reply(content, { timestamp: T0 + ms, ...options });
const summaryAt = (ms: number, summary: string, options: JsonObject = {}): JsonObject =>
  replyAt(ms, [text(summary)], options);
const toolUseAt = (ms: number, ...calls: Json[]): JsonObject =>
  replyAt(ms, calls, { stopReason: "toolUse" });
const BIG_FILE = Array.from(
  { length: 300 },
  (_, line) => `line ${String(line)} of the big file`,
).join("\n");
const SMALL_WINDOW: FauxModel[] = [{ id: "faux-1", contextWindow: 4000, maxTokens: 100 }];
const smallSettings = (reserveTokens: number, keepRecentTokens: number): JsonObject => ({
  compaction: { enabled: true, reserveTokens, keepRecentTokens },
});

/** Seed prompts: `count` turns of long user text and short answers at 1 s steps. */
function seedPrompts(count: number, words = 400): Prompt[] {
  return Array.from({ length: count }, (_, index) => ({
    text: `Seed ${String(index)}: ${lorem("context", words)}`,
    at: 1000 * (index + 1),
    responses: [replyAt(1000 * (index + 1), [text(`Noted ${String(index)}.`)])],
  }));
}

function seedUser(manager: SessionManager, content: string, ms: number): string {
  now = T0 + ms;
  return manager.appendMessage({
    role: "user",
    content: [{ type: "text", text: content }],
    timestamp: now,
  });
}
// A persisted faux assistant message with explicit usage, as upstream's tests seed them.
function seedAssistant(
  manager: SessionManager,
  content: Json[],
  ms: number,
  options: { stopReason?: string; totalTokens?: number; output?: number } = {},
): string {
  now = T0 + ms;
  const total = options.totalTokens ?? 100;
  const output = options.output ?? 0;
  // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- authored in the AssistantMessage shape
  return manager.appendMessage({
    role: "assistant",
    content,
    api: "faux-harness",
    provider: "faux",
    model: "faux-1",
    usage: {
      input: total - output,
      output,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: total,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    stopReason: options.stopReason ?? "stop",
    timestamp: now,
  } as never);
}

const invalidDecisionPrompts = (firstResponses: JsonObject[]): Prompt[] => [
  { text: "First turn.", at: 1000, responses: firstResponses },
  { text: "Second turn.", at: 2000, responses: [] },
];
const invalidBetweenTurnsPrompts = (): Prompt[] => [
  {
    text: "Read note.txt.",
    at: 1000,
    responses: [toolUseAt(1000, call("read", { path: "note.txt" }, "call-read"))],
  },
];

function compactionScenarios(): Scenario[] {
  const overflowError = (ms: number): JsonObject =>
    replyAt(ms, [], {
      stopReason: "error",
      errorMessage: "prompt is too long: 213462 tokens > 200000 maximum",
    });
  const smallThreshold = smallSettings(1500, 400);
  const invalidReserve = { compaction: { reserveTokens: -1 } };
  const invalidKeep = { compaction: { keepRecentTokens: -1 } };
  const invalidOverride = {
    compaction: { modelOverrides: { "faux/faux-1": -1 } },
  };
  const invalidCases = [
    ["reserve", invalidReserve],
    ["keep", invalidKeep],
    ["override", invalidOverride],
  ] as const;
  return [
    ...invalidCases.flatMap(([label, settings]): Scenario[] => [
      {
        name: `invalid-compaction-${label}-manual`,
        upstreamTests: [],
        settings,
        phases: [
          {
            create: { model: "faux-1" },
            prompts: [{ compact: {}, responses: [] }],
          },
        ],
      },
      {
        name: `invalid-compaction-${label}-after-and-before-prompt`,
        upstreamTests: [],
        settings,
        phases: [
          {
            create: { model: "faux-1" },
            prompts: invalidDecisionPrompts([replyAt(1000, [text("First answer.")])]),
          },
        ],
      },
      {
        name: `invalid-compaction-${label}-between-turns`,
        upstreamTests: [],
        settings,
        files: { "note.txt": "note\n" },
        phases: [
          {
            create: { model: "faux-1" },
            prompts: invalidBetweenTurnsPrompts(),
          },
        ],
      },
    ]),
    {
      name: "invalid-compaction-disabled-after-run",
      upstreamTests: [],
      settings: { compaction: { enabled: false, reserveTokens: -1 } },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            { text: "First turn.", at: 1000, responses: [replyAt(1000, [text("First answer.")])] },
          ],
        },
      ],
    },
    {
      // A valid first turn settles; the invalid value arrives through a
      // reload, so the next prompt is rejected before it starts; the
      // corrected file lets a third prompt dispatch in the same session.
      name: "invalid-compaction-reload-corrected",
      upstreamTests: [],
      settingsFiles: { project: {} },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Valid turn.",
              at: 1000,
              responses: [replyAt(1000, [text("Valid answer.")])],
              afterIdle: [
                {
                  type: "write",
                  path: "work/.pi/settings.json",
                  content: `${JSON.stringify({ compaction: { reserveTokens: -1 } })}\n`,
                },
                { type: "reload" },
              ],
            },
            {
              text: "Rejected turn.",
              at: 2000,
              responses: [],
              afterIdle: [
                { type: "write", path: "work/.pi/settings.json", content: "{}\n" },
                { type: "reload" },
              ],
            },
            {
              text: "Recovered turn.",
              at: 3000,
              responses: [replyAt(3000, [text("Recovered answer.")])],
            },
          ],
        },
      ],
    },
    {
      name: "threshold-after-run",
      upstreamTests: [SUITE_COMPACTION, QUEUE_COMPACTION],
      models: SMALL_WINDOW,
      settings: smallThreshold,
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1),
            {
              text: `Second: ${lorem("context", 400)}`,
              at: 2000,
              responses: [
                replyAt(2000, [text("Second noted.")]),
                summaryAt(2000, "## Goal\nSeeded context"),
              ],
            },
            {
              text: "What do you remember?",
              at: 3000,
              responses: [replyAt(3000, [text("The seeded context.")])],
            },
          ],
        },
      ],
    },
    {
      name: "threshold-model-override",
      upstreamTests: [
        "packages/coding-agent/test/suite/agent-session-compaction-model-overrides.test.ts",
      ],
      models: SMALL_WINDOW,
      settings: {
        compaction: {
          enabled: true,
          reserveTokens: 0,
          keepRecentTokens: 20_000,
          modelOverrides: { "faux/faux-1": { reserveTokens: 1500, keepRecentTokens: 400 } },
        },
      },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1),
            {
              text: `Second: ${lorem("context", 400)}`,
              at: 2000,
              responses: [
                replyAt(2000, [text("Second noted.")]),
                summaryAt(2000, "## Goal\nOverride"),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "repeated-compaction-with-file-ops",
      upstreamTests: [SUITE_COMPACTION],
      models: SMALL_WINDOW,
      settings: smallThreshold,
      files: { "notes.txt": "first note\n", "plan.txt": "the plan\n" },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: `Read notes.txt and update the plan. ${lorem("detail", 300)}`,
              at: 1000,
              responses: [
                toolUseAt(1000, call("read", { path: "notes.txt" }, "call-read")),
                toolUseAt(
                  1000,
                  call(
                    "edit",
                    { path: "plan.txt", edits: [{ oldText: "the plan", newText: "the new plan" }] },
                    "call-edit",
                  ),
                ),
                replyAt(1000, [text("Plan updated.")]),
              ],
            },
            {
              text: `Next: ${lorem("context", 400)}`,
              at: 2000,
              responses: [
                replyAt(2000, [text("Next noted.")]),
                summaryAt(2000, "## Goal\nFirst checkpoint"),
              ],
            },
            {
              text: `More: ${lorem("context", 450)}`,
              at: 3000,
              responses: [
                replyAt(3000, [text("More noted.")]),
                summaryAt(3000, "## Goal\nSecond checkpoint"),
              ],
            },
            {
              text: "Status?",
              at: 4000,
              responses: [replyAt(4000, [text("Two checkpoints.")])],
            },
          ],
        },
      ],
    },
    {
      name: "threshold-mid-run-after-tool-result",
      upstreamTests: [SUITE_COMPACTION],
      models: SMALL_WINDOW,
      settings: smallSettings(500, 1000),
      files: { "big.txt": BIG_FILE },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1),
            {
              text: "Read big.txt.",
              at: 2000,
              responses: [
                toolUseAt(2000, call("read", { path: "big.txt" }, "call-big")),
                summaryAt(2000, "## Goal\nHistory before the read"),
                summaryAt(2000, "## Original Request\nRead big.txt"),
                replyAt(2000, [text("Read it after compaction.")]),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "overflow-error-recovery",
      upstreamTests: [
        SUITE_COMPACTION,
        "packages/coding-agent/test/suite/regressions/5217-compaction-reason.test.ts",
      ],
      models: SMALL_WINDOW,
      settings: smallSettings(1500, 1),
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1, 200),
            {
              text: "Overflow now.",
              at: 2000,
              responses: [
                overflowError(2000),
                summaryAt(2000, "## Goal\nRecovered"),
                summaryAt(2000, "## Original Request\nOverflow now."),
                replyAt(2000, [text("Recovered answer.")]),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "overflow-recovery-exhausted",
      upstreamTests: [SUITE_COMPACTION, QUEUE_COMPACTION],
      models: SMALL_WINDOW,
      settings: smallSettings(1500, 1),
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1, 200),
            {
              text: "Overflow twice.",
              at: 2000,
              responses: [
                overflowError(2000),
                summaryAt(2000, "## Goal\nRecovered once"),
                summaryAt(2000, "## Original Request\nOverflow twice."),
                // Newer than the compaction, as upstream's test scripts it (Date.now() + 10_000).
                overflowError(2500),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "overflow-nothing-to-compact",
      upstreamTests: ["packages/coding-agent/test/suite/regressions/request-size-overflow.test.ts"],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [{ text: "Overflow at once.", responses: [overflowError(0)] }],
        },
      ],
    },
    {
      name: "overflow-summarization-error",
      upstreamTests: [SUITE_COMPACTION],
      models: SMALL_WINDOW,
      settings: smallSettings(1500, 1),
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1, 200),
            {
              text: "Overflow, then fail summarizing.",
              at: 2000,
              responses: [
                overflowError(2000),
                replyAt(2000, [], {
                  stopReason: "error",
                  errorMessage: "400 invalid_request_error: bad summary input",
                }),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "length-stop-recovery",
      upstreamTests: [SUITE_COMPACTION],
      models: SMALL_WINDOW,
      settings: smallSettings(1500, 1),
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1, 200),
            {
              text: "Write the long answer.",
              at: 2000,
              responses: [
                replyAt(2000, [text("partial response")], { stopReason: "length" }),
                summaryAt(2000, "## Goal\nLong answer"),
                summaryAt(2000, "## Original Request\nWrite the long answer."),
                replyAt(2000, [text("completed response")]),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "length-stop-recovery-exhausted",
      upstreamTests: [SUITE_COMPACTION],
      models: SMALL_WINDOW,
      settings: smallSettings(1500, 1),
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1, 200),
            {
              text: "Write the long answer twice.",
              at: 2000,
              responses: [
                replyAt(2000, [text("x".repeat(64))], { stopReason: "length" }),
                summaryAt(2000, "## Goal\nLong answer"),
                summaryAt(2000, "## Original Request\nWrite the long answer twice."),
                replyAt(2500, [text("y".repeat(64))], { stopReason: "length" }),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "length-stop-at-output-limit",
      upstreamTests: [SUITE_COMPACTION],
      models: [{ id: "faux-1", contextWindow: 1_000_000, maxTokens: 100 }],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "hello",
              responses: [reply([text("x".repeat(400))], { stopReason: "length" })],
            },
          ],
        },
      ],
    },
    {
      name: "summarization-error-threshold",
      upstreamTests: [SUITE_COMPACTION],
      models: SMALL_WINDOW,
      settings: smallThreshold,
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1),
            {
              text: `Second: ${lorem("context", 400)}`,
              at: 2000,
              responses: [
                replyAt(2000, [text("Second noted.")]),
                replyAt(2000, [], {
                  stopReason: "error",
                  errorMessage: "400 invalid_request_error: bad summary input",
                }),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "summarization-length-rejected",
      upstreamTests: [
        "packages/coding-agent/test/suite/regressions/7048-compaction-truncated-summary.test.ts",
      ],
      models: SMALL_WINDOW,
      settings: smallThreshold,
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1),
            {
              text: `Second: ${lorem("context", 400)}`,
              at: 2000,
              responses: [
                replyAt(2000, [text("Second noted.")]),
                summaryAt(2000, "partial summar", { stopReason: "length" }),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "summarization-tool-call-rejected",
      upstreamTests: ["packages/coding-agent/test/compaction-summary-reasoning.test.ts"],
      models: SMALL_WINDOW,
      settings: smallThreshold,
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1),
            {
              text: `Second: ${lorem("context", 400)}`,
              at: 2000,
              responses: [
                replyAt(2000, [text("Second noted.")]),
                toolUseAt(2000, call("read", { path: "README.md" }, "call-summary-tool")),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "summarization-transient-retry",
      upstreamTests: [RETRY_TRANSIENT],
      models: SMALL_WINDOW,
      settings: smallThreshold,
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1),
            {
              text: `Second: ${lorem("context", 400)}`,
              at: 2000,
              responses: [
                replyAt(2000, [text("Second noted.")]),
                replyAt(2000, [], { stopReason: "error", errorMessage: "terminated" }),
                summaryAt(2000, "## Goal\nRecovered summary"),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "abort-during-summarization",
      upstreamTests: [
        "packages/coding-agent/test/suite/regressions/9340-9777-auto-compaction-cancellation.test.ts",
      ],
      models: SMALL_WINDOW,
      settings: smallThreshold,
      tokensPerSecond: 20,
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1),
            {
              text: `Second: ${lorem("context", 400)}`,
              at: 2000,
              responses: [replyAt(2000, [text("Ok.")]), summaryAt(2000, lorem("summary", 60))],
              abort: { on: "compaction_start", delayMs: 300 },
            },
            {
              text: "Still there?",
              at: 3000,
              responses: [
                summaryAt(3000, "## Goal\nAfter the abort"),
                replyAt(3000, [text("Yes.")]),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "manual-compact",
      upstreamTests: [
        SUITE_COMPACTION,
        "packages/coding-agent/test/agent-session-compaction.test.ts",
      ],
      settings: { compaction: { keepRecentTokens: 1 } },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(2, 50),
            {
              compact: { customInstructions: "keep the seeds" },
              at: 3000,
              responses: [
                summaryAt(3000, "## Goal\nManual history"),
                summaryAt(3000, "## Original Request\nSeed 1"),
              ],
            },
            { compact: {}, at: 3500, responses: [] },
            {
              text: "After compaction.",
              at: 4000,
              responses: [replyAt(4000, [text("Continuing.")])],
            },
          ],
        },
      ],
    },
    {
      name: "manual-compact-nothing-to-compact",
      upstreamTests: [SUITE_COMPACTION],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            { compact: {}, responses: [] },
            ...seedPrompts(1, 10),
            { compact: {}, at: 2000, responses: [] },
          ],
        },
      ],
    },
    {
      name: "manual-compact-summarization-failure",
      upstreamTests: [RETRY_TRANSIENT],
      settings: { compaction: { keepRecentTokens: 1 } },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1, 50),
            {
              compact: {},
              at: 2000,
              responses: [
                replyAt(2000, [], { stopReason: "error", errorMessage: "insufficient_quota" }),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "manual-compact-during-response",
      upstreamTests: [
        "packages/coding-agent/test/suite/regressions/7253-manual-compact-during-response.test.ts",
      ],
      settings: { compaction: { keepRecentTokens: 2 } },
      tokensPerSecond: 40,
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1, 50),
            {
              text: "Respond at length.",
              at: 2000,
              responses: [
                replyAt(2000, [text(lorem("streaming", 40))]),
                summaryAt(2000, "## Goal\nManual during response"),
                summaryAt(2000, "## Original Request\nRespond at length."),
              ],
              abort: { on: "text_delta", action: "compact" },
            },
          ],
        },
      ],
    },
    {
      name: "manual-compact-aborted",
      upstreamTests: [SUITE_COMPACTION],
      settings: { compaction: { keepRecentTokens: 1 } },
      tokensPerSecond: 20,
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1, 50),
            {
              compact: {},
              at: 2000,
              responses: [summaryAt(2000, lorem("summary", 60))],
              abort: { on: "compaction_start", delayMs: 300 },
            },
            { text: "next prompt", at: 3000, responses: [replyAt(3000, [text("continued")])] },
          ],
        },
      ],
    },
    {
      name: "resumed-length-stop-omits-tool-result",
      upstreamTests: [
        "packages/coding-agent/test/suite/regressions/11227-recovery-omits-tool-results.test.ts",
      ],
      models: [{ id: "faux-1", contextWindow: 100_000, maxTokens: 1000 }],
      seed: (manager) => {
        seedUser(manager, "check status", 0);
        seedAssistant(manager, [call("bash", { command: "echo" }, "call_truncated")], 500, {
          stopReason: "length",
          totalTokens: 116,
          output: 16,
        });
        now = T0 + 600;
        manager.appendMessage({
          role: "toolResult",
          toolCallId: "call_truncated",
          toolName: "bash",
          isError: true,
          content: [{ type: "text", text: "Not executed: output token limit reached." }],
          timestamp: now,
        });
      },
      phases: [
        {
          open: true,
          create: { model: "faux-1" },
          prompts: [{ text: "continue", at: 1000, responses: [replyAt(1000, [text("done")])] }],
        },
      ],
    },
    {
      name: "pre-prompt-length-stop-compaction",
      upstreamTests: [
        "packages/coding-agent/test/suite/regressions/pre-prompt-compaction-no-continue.test.ts",
      ],
      models: [{ id: "faux-1", contextWindow: 4000, maxTokens: 100 }],
      settings: smallSettings(0, 1),
      seed: (manager) => {
        seedUser(manager, "previous prompt", 0);
        seedAssistant(manager, [text("length-stop assistant response")], 500, {
          stopReason: "length",
          totalTokens: 100,
        });
      },
      phases: [
        {
          open: true,
          create: { model: "faux-1" },
          prompts: [
            {
              text: "next prompt",
              at: 1000,
              responses: [
                summaryAt(1000, "## Goal\nPre-prompt summary"),
                replyAt(1000, [text("answered next prompt")]),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "stale-pre-compaction-usage",
      upstreamTests: [SUITE_COMPACTION, QUEUE_COMPACTION],
      seed: (manager) => {
        const first = seedUser(manager, "before compaction", 0);
        seedAssistant(manager, [text("big context")], 1000, { totalTokens: 610_000 });
        now = T0 + 2000;
        manager.appendCompaction("summary", first, 610_000, undefined, false);
        seedUser(manager, "after compaction", 2500);
      },
      phases: [
        {
          open: true,
          create: { model: "faux-1" },
          prompts: [{ text: "next", at: 3000, responses: [replyAt(3000, [text("fine")])] }],
        },
      ],
    },
    {
      name: "error-threshold-from-last-usage",
      upstreamTests: [SUITE_COMPACTION, QUEUE_COMPACTION],
      models: SMALL_WINDOW,
      settings: smallSettings(1500, 1),
      seed: (manager) => {
        seedUser(manager, "hello", 0);
        seedAssistant(manager, [text("answer")], 1000, { totalTokens: 2400 });
      },
      phases: [
        {
          open: true,
          create: { model: "faux-1" },
          prompts: [
            {
              text: `retry ${lorem("context", 400)}`,
              at: 2000,
              responses: [
                replyAt(2000, [], {
                  stopReason: "error",
                  errorMessage: "400 invalid_request_error: bad input",
                }),
                summaryAt(2000, "## Goal\nFrom last usage"),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "error-threshold-without-usage",
      upstreamTests: [SUITE_COMPACTION, QUEUE_COMPACTION],
      models: SMALL_WINDOW,
      settings: smallSettings(1500, 1),
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "hello",
              at: 1000,
              responses: [
                replyAt(1000, [], {
                  stopReason: "error",
                  errorMessage: "400 invalid_request_error: bad input",
                }),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "error-threshold-kept-pre-compaction-usage",
      upstreamTests: [SUITE_COMPACTION, QUEUE_COMPACTION],
      models: SMALL_WINDOW,
      settings: smallSettings(1500, 1),
      seed: (manager) => {
        const first = seedUser(manager, "before compaction", 0);
        seedAssistant(manager, [text("kept answer")], 1000, { totalTokens: 3500 });
        now = T0 + 1500;
        manager.appendCompaction("summary", first, 3500, undefined, false);
      },
      phases: [
        {
          open: true,
          create: { model: "faux-1" },
          prompts: [
            {
              text: "new prompt",
              at: 2000,
              responses: [
                replyAt(2000, [], {
                  stopReason: "error",
                  errorMessage: "400 invalid_request_error: bad input",
                }),
              ],
            },
          ],
        },
      ],
    },
    {
      name: "compaction-disabled",
      upstreamTests: [SUITE_COMPACTION],
      models: SMALL_WINDOW,
      settings: { compaction: { enabled: false, reserveTokens: 1500, keepRecentTokens: 1 } },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(2),
            { text: "Overflow now.", at: 3000, responses: [overflowError(3000)] },
          ],
        },
      ],
    },
    {
      name: "compaction-across-branch-point",
      upstreamTests: [SUITE_COMPACTION],
      models: SMALL_WINDOW,
      settings: smallThreshold,
      seed: (manager) => {
        seedUser(manager, `shared root ${lorem("shared", 100)}`, 0);
        const fork = seedAssistant(manager, [text("shared answer")], 100, { totalTokens: 1500 });
        seedUser(manager, `abandoned ${lorem("abandoned", 200)}`, 200);
        seedAssistant(manager, [text("abandoned answer")], 300, { totalTokens: 2000 });
        manager.branch(fork);
        seedUser(manager, `active ${lorem("active", 200)}`, 400);
        seedAssistant(manager, [text("active answer")], 500, { totalTokens: 2000 });
      },
      phases: [
        {
          open: true,
          create: { model: "faux-1" },
          prompts: [
            {
              text: `Continue the active branch. ${lorem("context", 400)}`,
              at: 1000,
              responses: [
                replyAt(1000, [text("Continued.")]),
                summaryAt(1000, "## Goal\nActive branch only"),
              ],
            },
          ],
        },
      ],
    },
  ];
}

function toJson(value: unknown): Json {
  // A JSON round trip drops `undefined` exactly like upstream's JSON.stringify.
  // oxlint-disable-next-line unicorn/prefer-structured-clone, no-unsafe-type-assertion -- JSON.parse yields Json
  return JSON.parse(JSON.stringify(value ?? null)) as Json;
}

function isObject(value: Json | undefined): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** `root` as it appears inside an encoded session directory name (`--<encoded cwd>--`). */
function encodedRoot(root: string): string {
  return root.replace(/^[/\\]/, "").replaceAll(/[/\\:]/g, "-");
}

/** Serialized JSONL stdout is normalized line by line so wall-clock fields are frozen inside events. */
function normalizeJsonLines(value: string, root: string): string | undefined {
  if (!value.endsWith("\n")) {
    return undefined;
  }
  const lines = value.slice(0, -1).split("\n");
  const normalized: string[] = [];
  for (const line of lines) {
    if (!line.startsWith("{")) {
      return undefined;
    }
    let parsed: Json;
    try {
      // oxlint-disable-next-line no-unsafe-type-assertion -- JSON.parse yields Json
      parsed = JSON.parse(line) as Json;
    } catch {
      return undefined;
    }
    if (!isObject(parsed)) {
      return undefined;
    }
    normalized.push(JSON.stringify(normalize(parsed, root)));
  }
  return `${normalized.join("\n")}\n`;
}

/**
 * Every occurrence of the scenario root in strings and keys becomes `$ROOT` (`$ENCODED_ROOT` inside
 * encoded session directory names).
 */
function normalize(value: Json, root: string, parentKey?: string, inToolArgs = false): Json {
  if (typeof value === "string") {
    return value
      .replaceAll(root, "$ROOT")
      .replaceAll(encodedRoot(root), "$ENCODED_ROOT")
      .replaceAll(/pi-bash-[0-9a-f]{16}\.log/g, "pi-bash-$HEX.log");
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
      // Wall-clock durations: scoped to actual timing owners, never tool arguments.
      const wallClock =
        (durationOwner && key === "durationMs") || (wallTimeOwner && key === "wall_time_seconds");
      out[name] =
        wallClock && typeof item === "number" ? 0 : normalize(item, root, key, childInToolArgs);
    }
    return out;
  }
  return value;
}

/** The recorded form of one session event (see the header). */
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

/** Print mode's text output for the final message (`modes/print-mode.ts` L145-L165). */
function printOutcome(session: AgentSession): JsonObject {
  const { messages } = session.state;
  const last = messages.at(-1);
  if (last?.role !== "assistant") {
    return { stdout: "", stderr: "", exitCode: 0 };
  }
  if (last.stopReason === "error" || last.stopReason === "aborted") {
    return {
      stdout: "",
      stderr: `${last.errorMessage !== undefined && last.errorMessage !== "" ? last.errorMessage : `Request ${last.stopReason}`}\n`,
      exitCode: 1,
    };
  }
  let stdout = "";
  for (const content of last.content) {
    if (content.type === "text") {
      stdout += `${content.text}\n`;
    }
  }
  if (last.stopReason === "length") {
    return {
      stdout,
      stderr: "Response was truncated: the model reached its output token limit.\n",
      exitCode: 1,
    };
  }
  return { stdout, stderr: "", exitCode: 0 };
}

function sessionFiles(dir: string): string[] {
  try {
    return readdirSync(dir)
      .filter((name) => name.endsWith(".jsonl"))
      .toSorted();
  } catch {
    return [];
  }
}

function assembleRpcCommands(session: AgentSession): Json {
  const commands: unknown[] = [];
  for (const command of session.extensionRunner.getRegisteredCommands()) {
    commands.push({
      name: command.invocationName,
      description: command.description,
      source: "extension",
      sourceInfo: command.sourceInfo,
    });
  }
  for (const template of session.promptTemplates) {
    commands.push({
      name: template.name,
      description: template.description,
      source: "prompt",
      sourceInfo: template.sourceInfo,
    });
  }
  for (const skill of session.resourceLoader.getSkills().skills) {
    commands.push({
      name: `skill:${skill.name}`,
      description: skill.description,
      source: "skill",
      sourceInfo: skill.sourceInfo,
    });
  }
  return toJson(commands);
}

async function runScenario(scenario: Scenario): Promise<Case> {
  uuidCounter = 0;
  now = T0;
  const root = scenarioRoot("ovo-harness-");
  const cwd = join(root, "work");
  const agentDir = join(root, "agent");
  const sessionDir = join(root, "sessions");
  for (const dir of [cwd, agentDir, sessionDir, join(root, "home"), join(root, "tmp")]) {
    mkdirSync(dir, { recursive: true });
  }
  if (scenario.tmpMode !== undefined) {
    chmodSync(join(root, "tmp"), scenario.tmpMode);
  }
  process.env["HOME"] = join(root, "home");
  process.env["TMPDIR"] = join(root, "tmp");
  process.env["PI_CODING_AGENT_DIR"] = agentDir;
  for (const [name, content] of Object.entries(scenario.files ?? {})) {
    mkdirSync(dirname(join(cwd, name)), { recursive: true });
    writeFileSync(join(cwd, name), content);
  }
  for (const [name, content] of Object.entries(scenario.agentFiles ?? {})) {
    mkdirSync(dirname(join(agentDir, name)), { recursive: true });
    writeFileSync(join(agentDir, name), content);
  }
  if (scenario.noAuth !== true) {
    writeFileSync(
      join(agentDir, "auth.json"),
      JSON.stringify({ faux: { type: "api_key", key: "faux-key" } }),
    );
  }

  const models = scenario.models ?? [{ id: "faux-1" }];
  // `createFauxCore` over `registerFauxProvider`: the same registration
  // (`registerApiProvider` is exactly what registerFauxProvider does
  // internally), but the core stays reachable so the reload scenarios can
  // re-register it after upstream's `resetApiProviders` clears the registry.
  const registration = faux.createFauxCore({
    api: "faux-harness",
    provider: "faux",
    models: toJson(models),
    tokenSize: { min: 4, max: 4 },
    ...(scenario.tokensPerSecond === undefined
      ? {}
      : { tokensPerSecond: scenario.tokensPerSecond }),
  });
  const registerFauxApi = (): void => {
    faux.registerApiProvider(
      {
        api: registration.api,
        stream: registration.stream,
        streamSimple: registration.streamSimple,
      },
      "faux-harness-generator",
    );
  };
  try {
    registerFauxApi();
    const modelRuntime = await ModelRuntime.create({
      authPath: join(agentDir, "auth.json"),
      modelsPath: null,
      allowModelNetwork: false,
    });
    // Keys stay present with `undefined` values exactly as the upstream runtime
    // objects carry them; `exactOptionalPropertyTypes` cannot express that, and
    // the facade types the fields by the config's own indexed types.
    // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- upstream registration objects satisfy the config shape at runtime
    const providerConfig = {
      baseUrl: registration.models[0]?.baseUrl,
      ...(scenario.noAuth === true ? {} : { apiKey: "faux-key" }),
      api: registration.api,
      models: registration.models.map((model) => ({
        id: model.id,
        name: model.name,
        api: model.api,
        reasoning: model.reasoning,
        input: model.input,
        inputLimits: model.inputLimits,
        cost: model.cost,
        contextWindow: model.contextWindow,
        maxTokens: model.maxTokens,
        baseUrl: model.baseUrl,
        rank: model.rank,
        label: model.label,
      })),
    } as ProviderConfigInput;
    modelRuntime.registerProvider("faux", providerConfig);

    const phases: Json[] = [];
    let sessionFile: string | undefined;
    let seed: JsonObject | undefined;
    if (scenario.seed !== undefined) {
      const manager = SessionManager.create(cwd, sessionDir);
      scenario.seed(manager);
      sessionFile = manager.getSessionFile();
      if (sessionFile === undefined || !existsSync(sessionFile)) {
        throw new Error(`generator: ${scenario.name} seed wrote no session file`);
      }
      // Seeds set their own entry times; the runtime starts again at T0.
      now = T0;
      seed = {
        file: sessionFile.slice(sessionDir.length + 1),
        lines: parseJsonLines(readFileSync(sessionFile, "utf8")),
      };
    }
    if (scenario.settingsFiles !== undefined) {
      if (scenario.settingsFiles.agent !== undefined) {
        writeFileSync(
          join(agentDir, "settings.json"),
          `${JSON.stringify(scenario.settingsFiles.agent, null, 2)}\n`,
        );
      }
      if (scenario.settingsFiles.project !== undefined) {
        mkdirSync(join(cwd, ".pi"), { recursive: true });
        writeFileSync(
          join(cwd, ".pi", "settings.json"),
          `${JSON.stringify(scenario.settingsFiles.project, null, 2)}\n`,
        );
      }
    }
    for (const phase of scenario.phases) {
      const settingsManager =
        scenario.settingsFiles === undefined
          ? SettingsManager.inMemory(scenario.settings ?? {})
          : SettingsManager.create(cwd, agentDir);
      const resourceLoader = new DefaultResourceLoader({
        cwd,
        agentDir,
        settingsManager,
        noExtensions: true,
        noSkills: scenario.resources !== true,
        noPromptTemplates: scenario.resources !== true,
        noThemes: true,
        noContextFiles: scenario.resources !== true,
      });
      await resourceLoader.reload();
      const sessionManager =
        phase.open === true && sessionFile !== undefined
          ? SessionManager.open(sessionFile, sessionDir)
          : SessionManager.create(cwd, sessionDir);
      const model =
        phase.create.model === undefined
          ? undefined
          : modelRuntime.getModel("faux", phase.create.model);
      const { session, modelFallbackMessage } = await createAgentSession({
        cwd,
        agentDir,
        modelRuntime,
        settingsManager,
        resourceLoader,
        sessionManager,
        ...(model === undefined ? {} : { model }),
        ...(phase.create.thinkingLevel === undefined
          ? {}
          : { thinkingLevel: phase.create.thinkingLevel }),
        ...(phase.create.tools === undefined ? {} : { tools: phase.create.tools }),
        ...(phase.create.excludeTools === undefined
          ? {}
          : { excludeTools: phase.create.excludeTools }),
        ...(phase.create.noTools === undefined ? {} : { noTools: phase.create.noTools }),
      });
      const events: AgentSessionEvent[] = [];
      const unsubscribe = session.subscribe((event) => {
        events.push(event);
      });
      const created = {
        model: session.model ? `${session.model.provider}/${session.model.id}` : null,
        thinkingLevel: session.thinkingLevel,
        activeTools: session.getActiveToolNames(),
        systemPrompt: session.systemPrompt,
        modelFallbackMessage: modelFallbackMessage ?? null,
      };
      const prompts: Json[] = [];
      for (const prompt of phase.prompts) {
        now = T0 + (prompt.at ?? 0);
        // Streams dispatched without a scripted response — or after the last
        // one — record no request; the provider call count is the only
        // observable of every dispatch, so the delta is part of the vector.
        const callCountBefore = registration.state.callCount;
        const requests: Json[] = [];
        registration.setResponses(
          prompt.responses.map(
            (message) => (context: unknown, options?: Record<string, unknown>) => {
              requests.push({
                context: toJson(context),
                options: toJson({
                  reasoning: options?.["reasoning"],
                  sessionId: options?.["sessionId"],
                  ...(scenario.recordRetryOptions === true
                    ? {
                        maxRetries: options?.["maxRetries"],
                        maxRetryDelayMs: options?.["maxRetryDelayMs"],
                      }
                    : {}),
                }),
              });
              return structuredClone(message);
            },
          ),
        );
        events.length = 0;
        let aborted = false;
        let compaction: Promise<Json> | undefined;
        const runCompact = async (customInstructions?: string): Promise<Json> => {
          try {
            return toJson({ result: await session.compact(customInstructions), error: null });
          } catch (error_: unknown) {
            return { error: error_ instanceof Error ? error_.message : String(error_) };
          }
        };
        const abortListener = session.subscribe((event) => {
          if (aborted || prompt.abort === undefined) {
            return;
          }
          if (
            prompt.abort.on === "text_delta" &&
            event.type === "message_update" &&
            event.assistantMessageEvent.type === "text_delta"
          ) {
            aborted = true;
            if (prompt.abort.action === "compact") {
              compaction = runCompact();
            } else {
              void session.abort();
            }
          } else if (prompt.abort.on === "compaction_start" && event.type === "compaction_start") {
            aborted = true;
            setTimeout(() => void session.abort(), prompt.abort.delayMs);
          } else if (
            prompt.abort.on === "tool_execution_start" &&
            event.type === "tool_execution_start"
          ) {
            aborted = true;
            setTimeout(() => void session.abort(), prompt.abort.delayMs);
          }
        });
        // Queue and bash actions: each fires exactly once, on its triggering event or immediately,
        // and its settled result is recorded in declaration order. Bash executions are awaited after
        // the run settles; everything else settles synchronously with its call.
        const actionResults: Array<Json | undefined> = (prompt.actions ?? []).map(() => undefined);
        const pendingBash: Array<{ index: number; promise: Promise<unknown> }> = [];
        const fired = new Set<number>();
        const runAction = async (index: number, action: Action): Promise<void> => {
          const { op } = action;
          try {
            switch (op.type) {
              case "steer":
                actionResults[index] = toJson({
                  disposition: await session.steer(op.text, op.images),
                });
                break;
              case "followUp":
                actionResults[index] = toJson({
                  disposition: await session.followUp(op.text, op.images),
                });
                break;
              case "clearQueue":
                actionResults[index] = toJson({ cleared: session.clearQueue() });
                break;
              case "prompt": {
                let promptError: string | null = null;
                try {
                  await session.prompt(
                    op.text,
                    op.streamingBehavior === undefined
                      ? undefined
                      : { streamingBehavior: op.streamingBehavior },
                  );
                } catch (error_: unknown) {
                  promptError = error_ instanceof Error ? error_.message : String(error_);
                }
                actionResults[index] = toJson({ error: promptError });
                break;
              }
              case "executeBash": {
                const promise = session.executeBash(
                  op.command,
                  undefined,
                  op.excludeFromContext === undefined
                    ? undefined
                    : { excludeFromContext: op.excludeFromContext },
                );
                pendingBash.push({ index, promise });
                break;
              }
              case "abortBash":
                session.abortBash();
                actionResults[index] = toJson({ aborted: true });
                break;
              case "setSteeringMode":
                session.setSteeringMode(op.mode);
                actionResults[index] = toJson({ steeringMode: session.steeringMode });
                break;
              case "setFollowUpMode":
                session.setFollowUpMode(op.mode);
                actionResults[index] = toJson({ followUpMode: session.followUpMode });
                break;
              case "reload": {
                let reloadError: string | null = null;
                try {
                  await session.reload();
                  // `resetApiProviders` clears the runtime-registered faux api;
                  // the same core re-registers, exactly as upstream's tests
                  // re-register after a reload.
                  registerFauxApi();
                } catch (error_: unknown) {
                  reloadError = error_ instanceof Error ? error_.message : String(error_);
                }
                const state: JsonObject = {
                  steeringMode: session.steeringMode,
                  followUpMode: session.followUpMode,
                  activeTools: session.getActiveToolNames(),
                  systemPrompt: session.systemPrompt,
                };
                if (op.snapshotCommands === true) {
                  state["commands"] = assembleRpcCommands(session);
                }
                actionResults[index] = toJson({
                  error: reloadError,
                  state,
                });
                break;
              }
              case "write": {
                const target = join(root, op.path);
                mkdirSync(dirname(target), { recursive: true });
                writeFileSync(target, op.content.replaceAll("$ROOT", root));
                actionResults[index] = toJson({ written: op.path });
                break;
              }
              case "remove":
                rmSync(join(root, op.path), { force: true });
                actionResults[index] = toJson({ removed: op.path });
                break;
            }
          } catch (error_: unknown) {
            actionResults[index] = toJson({
              error: error_ instanceof Error ? error_.message : String(error_),
            });
          }
        };
        const settlePendingBash = async (pending: {
          index: number;
          promise: Promise<unknown>;
        }): Promise<void> => {
          if (actionResults[pending.index] !== undefined) {
            return;
          }
          try {
            actionResults[pending.index] = toJson({ result: await pending.promise });
          } catch (error_: unknown) {
            actionResults[pending.index] = toJson({
              error: error_ instanceof Error ? error_.message : String(error_),
            });
          }
        };
        let actionChain: Promise<void> = Promise.resolve();
        const fireAction = (index: number, action: Action): void => {
          if (fired.has(index)) {
            return;
          }
          fired.add(index);
          const runActionStep = async (): Promise<void> => {
            await runAction(index, action);
          };
          // oxlint-disable-next-line promise/prefer-await-to-then -- the synchronous event listener must append to the ordered action chain
          actionChain = actionChain.then(runActionStep);
        };
        const actionListener = session.subscribe((event) => {
          for (const [index, action] of (prompt.actions ?? []).entries()) {
            const hit =
              (action.on === "text_delta" &&
                event.type === "message_update" &&
                event.assistantMessageEvent.type === "text_delta") ||
              (action.on === "tool_execution_start" && event.type === "tool_execution_start") ||
              (action.on === "agent_end" && event.type === "agent_end") ||
              (action.on === "bash_execution_update" && event.type === "bash_execution_update") ||
              (action.on === "compaction_start" && event.type === "compaction_start");
            if (hit) {
              fireAction(index, action);
            }
          }
        });
        let error: string | null = null;
        if (prompt.compact === undefined) {
          try {
            await session.prompt(prompt.text ?? "", {
              ...(prompt.images === undefined ? {} : { images: prompt.images }),
              ...(prompt.streamingBehavior === undefined
                ? {}
                : { streamingBehavior: prompt.streamingBehavior }),
            });
          } catch (error_: unknown) {
            error = error_ instanceof Error ? error_.message : String(error_);
          }
        } else {
          compaction = runCompact(prompt.compact.customInstructions);
        }
        const compacted = compaction === undefined ? undefined : await compaction;
        await session.waitForIdle();
        await actionChain;
        for (const pending of pendingBash.splice(0)) {
          await settlePendingBash(pending);
        }
        for (const op of prompt.afterIdle ?? []) {
          const index = actionResults.length;
          actionResults.push(undefined);
          await runAction(index, { on: "agent_end", op });
          // Idle steps are sequential orchestration: settle one shell execution
          // before starting the next so chunk boundaries cannot interleave.
          for (const pending of pendingBash.splice(0)) {
            await settlePendingBash(pending);
          }
        }
        await actionChain;
        // Delayed actions that never saw their event still fire nowhere; a scenario that ends with
        // unfired actions is a generator authoring bug.
        const unfired = (prompt.actions ?? []).filter((_, index) => !fired.has(index)).length;
        actionListener();
        abortListener();
        prompts.push({
          ...(compacted === undefined ? {} : { compact: compacted }),
          ...(prompt.actions === undefined && prompt.afterIdle === undefined
            ? {}
            : {
                actionResults: actionResults.map((result) => result ?? null),
                unfiredActions: unfired,
              }),
          requests,
          callCount: registration.state.callCount - callCountBefore,
          events: events.flatMap((event) => {
            if (prompt.omitBashChunkEvents === true && event.type === "bash_execution_update") {
              return [];
            }
            const recorded = recordEvent(event);
            return recorded === undefined ? [] : [recorded];
          }),
          error,
          print:
            error === null
              ? printOutcome(session)
              : { stdout: "", stderr: `${error}\n`, exitCode: 1 },
          systemPrompt: session.systemPrompt,
          activeTools: session.getActiveToolNames(),
          pendingResponses: registration.getPendingResponseCount(),
        });
      }
      now = T0;
      unsubscribe();
      await session.abort();
      session.dispose();
      sessionFile = sessionManager.getSessionFile();
      const files = sessionFiles(sessionDir);
      const written =
        sessionFile !== undefined && files.includes(sessionFile.slice(sessionDir.length + 1))
          ? readFileSync(sessionFile, "utf8")
          : null;
      phases.push({
        created,
        prompts,
        sessionFiles: files,
        sessionFile: sessionFile === undefined ? null : sessionFile.slice(sessionDir.length + 1),
        sessionLines: written === null ? null : parseJsonLines(written),
      });
    }
    const workFiles: JsonObject = {};
    for (const name of readdirSync(cwd).toSorted()) {
      // Directories (a project `.pi` of the reload scenarios) are not files;
      // nested mutations are observable through the reload state snapshots.
      if (statSync(join(cwd, name)).isFile()) {
        workFiles[name] = readFileSync(join(cwd, name), "utf8");
      }
    }
    const tmpDir = join(root, "tmp");
    const spillFiles: JsonObject = {};
    for (const name of readdirSync(tmpDir).toSorted()) {
      if (name.startsWith("pi-bash-") && name.endsWith(".log")) {
        // Exactly one spill file per scenario is ever written; a second one would overwrite the
        // key, which the vector diff would surface as a missing file.
        spillFiles["pi-bash-$HEX.log"] = readFileSync(join(tmpDir, name), "utf8");
      }
    }
    if (scenario.tmpMode !== undefined) {
      chmodSync(tmpDir, 0o755);
    }
    removeRoot(root);
    const input: JsonObject = {
      upstreamTests: scenario.upstreamTests,
      t0: T0,
      packageDir: PACKAGE_DIR,
      models: toJson(models),
      auth: scenario.noAuth !== true,
      ...(scenario.tokensPerSecond === undefined
        ? {}
        : { tokensPerSecond: scenario.tokensPerSecond }),
      ...(scenario.tmpMode === undefined ? {} : { tmpMode: scenario.tmpMode }),
      files: toJson(scenario.files ?? {}),
      ...(scenario.settings === undefined ? {} : { settings: scenario.settings }),
      ...(scenario.settingsFiles === undefined ? {} : { settingsFiles: scenario.settingsFiles }),
      ...(scenario.recordRetryOptions === undefined
        ? {}
        : { recordRetryOptions: scenario.recordRetryOptions }),
      ...(scenario.resources === undefined ? {} : { resources: scenario.resources }),
      ...(scenario.unobservedRoutingIds === undefined
        ? {}
        : { unobservedRoutingIds: scenario.unobservedRoutingIds }),
      ...(scenario.agentFiles === undefined ? {} : { agentFiles: scenario.agentFiles }),
      ...(seed === undefined ? {} : { seed: normalize(seed, root) }),
      phases: toJson(scenario.phases),
    };
    return {
      name: scenario.name,
      input,
      expected: asJsonObject(
        normalize(
          {
            phases,
            workFiles,
            ...(Object.keys(spillFiles).length === 0 ? {} : { spillFiles }),
          },
          root,
        ),
      ),
      classes: ["wall-clock"],
    };
  } finally {
    faux.unregisterApiProviders("faux-harness-generator");
  }
}

// The CLI cases run upstream's published `pi` binary (`dist/cli.js` of @earendil-works/pi-coding-agent) as a
// child process per step: `node --import harness-preload.js <cli> -e harness-faux-extension.js
// <argv>` in `$ROOT/work`, stdin piped (closed after `stdin`), stdout and stderr captured. The
// preload freezes the clock at `T0 + 1000 * step` and counts UUIDs from 1 per process; the extension
// registers the faux provider `faux` with an API key and logs every request. Environment: only
// PATH, HOME, TMPDIR, TZ, PI_CODING_AGENT_DIR (`$ROOT/agent`), PI_PACKAGE_DIR, PI_OFFLINE and the
// faux variables. Signal steps wait for a marker file the scripted bash command writes, then send
// the signal and record whether the command's process survived.

type CliStep = {
  argv: string[];
  stdin?: string;
  responses: JsonObject[];
  signal?: { name: "SIGTERM" | "SIGHUP" | "SIGINT"; delayMs: number };
};
type CliScenario = {
  name: string;
  upstreamTests: string[];
  /** Acceptance partition of the JSON vectors; absent outside `json.json`. */
  acceptance?: "events" | "mode";
  // Paths relative to the project directory; `/` creates subdirectories (`.pi/settings.json`).
  files?: Record<string, string>;
  binaryFiles?: Record<string, string>;
  executables?: string[];
  // Files of the agent directory (settings.json, auth.json, models.json, trust.json, ...).
  agentFiles?: Record<string, string>;
  // The faux extension's own provider `apiKey`; `null` registers the provider without one.
  fauxApiKey?: string | null;
  env?: Record<string, string>;
  // Files relative to the scenario root (ancestors of the project, `home/...`), and symbolic links
  // (link path → target, both relative to the root).
  tree?: Record<string, string>;
  links?: Record<string, string>;
  models?: FauxModel[];
  steps: CliStep[];
};

const CLI = join(dirname(fileURLToPath(codingAgentEntry)), "cli.js");
const PRELOAD = fileURLToPath(new URL("harness-preload.js", import.meta.url));
const EXTENSION = fileURLToPath(new URL("harness-faux-extension.js", import.meta.url));
// The tool shell records its pid, which is also its process group id (the bash tool starts every
// command in a group of its own), so the survival check observes that exact group.
const SIGNAL_COMMAND = "echo $$ > tool.pid; echo started > started.txt; sleep 31";

function cliScenarios(): CliScenario[] {
  const answer = (value: string): JsonObject => reply([text(value)]);
  const faux1 = ["--provider", "faux", "--model", "faux-1"];
  return [
    {
      name: "print-plain",
      upstreamTests: [],
      steps: [{ argv: [...faux1, "-p", "Say hello."], responses: [answer("Hello!")] }],
    },
    {
      name: "print-multiple-messages",
      upstreamTests: [],
      steps: [
        {
          argv: [...faux1, "-p", "First.", "Second."],
          responses: [answer("One."), answer("Two.")],
        },
      ],
    },
    {
      name: "print-stdin-and-argument",
      upstreamTests: ["packages/coding-agent/test/initial-message.test.ts"],
      steps: [
        {
          argv: [...faux1, "-p", "Summarize."],
          stdin: "  piped notes\n\n",
          responses: [answer("Summary.")],
        },
      ],
    },
    {
      name: "print-stdin-without-print-flag",
      upstreamTests: [],
      steps: [{ argv: faux1, stdin: "only stdin\n", responses: [answer("From stdin.")] }],
    },
    {
      name: "print-dash-dash-message",
      upstreamTests: [],
      steps: [{ argv: [...faux1, "-p", "--", "- a dash prompt"], responses: [answer("Dash.")] }],
    },
    {
      name: "print-tool-task",
      upstreamTests: [],
      files: { "greeting.txt": "hello world\n" },
      steps: [
        {
          argv: [...faux1, "-p", "Change world to pi."],
          responses: [
            toolUse(
              call(
                "edit",
                { path: "greeting.txt", edits: [{ oldText: "world", newText: "pi" }] },
                "call-edit",
              ),
            ),
            toolUse(call("bash", { command: "cat greeting.txt" }, "call-cat")),
            answer("Done: hello pi."),
          ],
        },
      ],
    },
    {
      name: "print-provider-error",
      upstreamTests: [],
      steps: [
        {
          argv: [...faux1, "-p", "Fail."],
          responses: [
            reply([], {
              stopReason: "error",
              errorMessage: "400 invalid_request_error: bad input",
            }),
          ],
        },
      ],
    },
    {
      name: "print-length-stop",
      upstreamTests: [],
      steps: [
        {
          argv: [...faux1, "-p", "Long."],
          responses: [reply([text("Cut")], { stopReason: "length" })],
        },
      ],
    },
    {
      name: "print-no-session",
      upstreamTests: [],
      steps: [
        { argv: [...faux1, "--no-session", "-p", "Ephemeral."], responses: [answer("Not saved.")] },
      ],
    },
    {
      name: "print-session-dir",
      upstreamTests: [],
      steps: [
        {
          argv: [...faux1, "--session-dir", "$ROOT/custom", "-p", "Custom dir."],
          responses: [answer("Saved.")],
        },
      ],
    },
    {
      name: "print-continue",
      upstreamTests: [],
      models: [{ id: "faux-1" }, { id: "faux-think", reasoning: true }],
      steps: [
        {
          argv: ["--model", "faux-think:low", "-p", "Remember kiwi."],
          responses: [answer("Remembered.")],
        },
        { argv: ["--continue", "-p", "Which word?"], responses: [answer("kiwi")] },
      ],
    },
    {
      name: "print-session-path",
      upstreamTests: [],
      steps: [
        { argv: [...faux1, "-p", "First."], responses: [answer("One.")] },
        { argv: ["--session", "$SESSION", "-p", "Second."], responses: [answer("Two.")] },
      ],
    },
    {
      name: "print-thinking-flag",
      upstreamTests: [],
      models: [{ id: "faux-think", reasoning: true }],
      steps: [
        {
          argv: [
            "--provider",
            "faux",
            "--model",
            "faux-think",
            "--thinking",
            "high",
            "-p",
            "Think.",
          ],
          responses: [reply([thinking("Hmm."), text("Thought.")])],
        },
      ],
    },
    {
      name: "print-tools-and-no-tools",
      upstreamTests: [],
      steps: [
        {
          argv: [...faux1, "--tools", "read,write", "-p", "Two tools."],
          responses: [answer("Ok.")],
        },
        {
          argv: [...faux1, "--no-tools", "--no-session", "-p", "No tools."],
          responses: [answer("Ok.")],
        },
      ],
    },
    {
      name: "print-file-arguments",
      upstreamTests: [],
      files: { "notes.txt": "\uFEFFline one\nline two\n" },
      binaryFiles: { "pixel.png": PNG_1X1 },
      models: [{ id: "faux-1", input: ["text", "image"] }],
      steps: [
        {
          argv: [...faux1, "-p", "@notes.txt", "@pixel.png", "Describe."],
          responses: [answer("Described.")],
        },
      ],
    },
    { name: "print-version", upstreamTests: [], steps: [{ argv: ["--version"], responses: [] }] },
    {
      name: "print-unknown-short-option",
      upstreamTests: [],
      steps: [{ argv: ["-x", "-p", "hi"], responses: [] }],
    },
    {
      name: "print-invalid-thinking-warning",
      upstreamTests: [],
      steps: [{ argv: [...faux1, "--thinking", "huge", "-p", "Hi."], responses: [answer("Hi.")] }],
    },
    {
      name: "print-provider-without-model",
      upstreamTests: [],
      steps: [{ argv: ["--provider", "faux", "-p", "Hi."], responses: [] }],
    },
    {
      name: "print-model-not-found",
      upstreamTests: [],
      steps: [{ argv: ["--model", "no-such-model-xyz", "-p", "Hi."], responses: [] }],
    },
    {
      name: "print-sigterm-mid-tool",
      upstreamTests: [],
      steps: [
        {
          argv: [...faux1, "-p", "Run it."],
          responses: [
            toolUse(call("bash", { command: SIGNAL_COMMAND }, "call-long")),
            answer("never"),
          ],
          signal: { name: "SIGTERM", delayMs: 300 },
        },
      ],
    },
    {
      name: "print-sigint-mid-tool",
      upstreamTests: [],
      steps: [
        {
          argv: [...faux1, "-p", "Run it."],
          responses: [
            toolUse(call("bash", { command: SIGNAL_COMMAND }, "call-long")),
            answer("never"),
          ],
          signal: { name: "SIGINT", delayMs: 300 },
        },
      ],
    },
  ];
}

/** A configuration file's text as pi writes it: two-space JSON and a final newline. */
const settings = (value: JsonObject): string => `${JSON.stringify(value, null, 2)}\n`;

// Print-mode scenarios with real configuration files: settings (global and project), auth.json,
// models.json and trust.json in the agent directory, run through the real `pi` binary.
function configScenarios(): CliScenario[] {
  const answer = (value: string): JsonObject => reply([text(value)]);
  const hi = (argv: string[] = []): CliStep => ({
    argv: [...argv, "-p", "Hi."],
    responses: [answer("Hello.")],
  });
  const two: FauxModel[] = [{ id: "faux-1" }, { id: "faux-2" }];
  const reasoning: FauxModel[] = [{ id: "faux-1" }, { id: "faux-r", reasoning: true }];
  const projectSettings = { ".pi/settings.json": settings({ defaultModel: "faux-2" }) };
  const projectDefault = { defaultProvider: "faux", defaultModel: "faux-1" };
  const trustWork = { "trust.json": settings({ "$ROOT/work": true }) };
  const runEcho = (command: string): CliStep => ({
    argv: ["--provider", "faux", "--model", "faux-1", "-p", "Run it."],
    responses: [toolUse(call("bash", { command }, "call-run")), answer("Ran.")],
  });
  const keyed = (name: string, agentFiles: Record<string, string>, argv: string[] = []) => ({
    name,
    upstreamTests: [],
    fauxApiKey: null,
    agentFiles,
    env: { FAUX_KEY_VAR: "env-key" },
    steps: [hi(["--provider", "faux", "--model", "faux-1", ...argv])],
  });
  return [
    {
      name: "config-default-model",
      upstreamTests: [],
      models: two,
      agentFiles: {
        "settings.json": settings({ defaultProvider: "faux", defaultModel: "faux-2" }),
      },
      steps: [hi()],
    },
    {
      name: "config-default-thinking",
      upstreamTests: [],
      models: reasoning,
      agentFiles: { "settings.json": settings({ defaultThinkingLevel: "high" }) },
      steps: [hi(["--provider", "faux", "--model", "faux-r"])],
    },
    {
      name: "config-model-thinking-levels",
      upstreamTests: [],
      models: reasoning,
      agentFiles: {
        "settings.json": settings({
          defaultThinkingLevel: "low",
          modelThinkingLevels: { "faux/faux-r": "minimal" },
        }),
      },
      steps: [hi(["--provider", "faux", "--model", "faux-r"])],
    },
    {
      name: "config-enabled-models",
      upstreamTests: [],
      models: two,
      agentFiles: { "settings.json": settings({ enabledModels: ["faux-2"] }) },
      steps: [hi()],
    },
    {
      name: "config-enabled-models-glob-thinking",
      upstreamTests: [],
      models: reasoning,
      agentFiles: { "settings.json": settings({ enabledModels: ["FAUX/*-r:high"] }) },
      steps: [hi()],
    },
    {
      name: "config-enabled-models-default-in-scope",
      upstreamTests: [],
      models: [{ id: "faux-1" }, { id: "faux-2" }, { id: "faux-3" }],
      agentFiles: {
        "settings.json": settings({
          enabledModels: ["faux-2", "faux-3"],
          defaultProvider: "faux",
          defaultModel: "faux-3",
        }),
      },
      steps: [hi()],
    },
    {
      name: "config-models-flag-overrides-settings",
      upstreamTests: [],
      models: two,
      agentFiles: { "settings.json": settings({ enabledModels: ["faux-2"] }) },
      steps: [hi(["--models", "faux-1"])],
    },
    {
      name: "config-enabled-models-no-match",
      upstreamTests: [],
      models: two,
      agentFiles: { "settings.json": settings({ enabledModels: ["nomatch-*", "faux-2:huge"] }) },
      steps: [hi()],
    },
    {
      name: "config-default-tools",
      upstreamTests: [],
      agentFiles: { "settings.json": settings({ defaultTools: ["read", "ls"] }) },
      steps: [hi(["--provider", "faux", "--model", "faux-1"])],
    },
    {
      name: "config-exclude-tools",
      upstreamTests: [],
      steps: [hi(["--provider", "faux", "--model", "faux-1", "--exclude-tools", "bash,edit"])],
      agentFiles: {},
    },
    {
      name: "config-retry-disabled",
      upstreamTests: [],
      agentFiles: { "settings.json": settings({ retry: { enabled: false } }) },
      steps: [
        {
          argv: ["--provider", "faux", "--model", "faux-1", "-p", "Hi."],
          responses: [
            reply([], { stopReason: "error", errorMessage: "503 Service Unavailable" }),
            answer("never"),
          ],
        },
      ],
    },
    {
      name: "config-retry-limits",
      upstreamTests: [],
      agentFiles: {
        "settings.json": settings({ retry: { enabled: true, maxRetries: 1, baseDelayMs: 1 } }),
      },
      steps: [
        {
          argv: ["--provider", "faux", "--model", "faux-1", "-p", "Hi."],
          responses: [
            reply([], { stopReason: "error", errorMessage: "503 Service Unavailable" }),
            reply([], { stopReason: "error", errorMessage: "503 Service Unavailable" }),
            answer("never"),
          ],
        },
      ],
    },
    {
      name: "config-shell-command-prefix",
      upstreamTests: [],
      agentFiles: { "settings.json": settings({ shellCommandPrefix: "GREETING=prefixed" }) },
      steps: [runEcho('echo "greeting=$GREETING"')],
    },
    {
      name: "config-shell-path",
      upstreamTests: [],
      files: { "shell.sh": '#!/bin/bash\necho "custom shell"\nexec /bin/bash "$@"\n' },
      executables: ["shell.sh"],
      agentFiles: { "settings.json": settings({ shellPath: "$ROOT/work/shell.sh" }) },
      steps: [runEcho("echo body")],
    },
    {
      name: "config-block-images",
      upstreamTests: [],
      binaryFiles: { "pixel.png": PNG_1X1 },
      models: [{ id: "faux-1", input: ["text", "image"] }],
      agentFiles: { "settings.json": settings({ images: { blockImages: true } }) },
      steps: [
        {
          argv: ["--provider", "faux", "--model", "faux-1", "-p", "@pixel.png", "Describe."],
          responses: [toolUse(call("read", { path: "pixel.png" }, "call-read")), answer("None.")],
        },
      ],
    },
    {
      name: "config-session-dir",
      upstreamTests: [],
      agentFiles: { "settings.json": settings({ sessionDir: "$ROOT/custom" }) },
      steps: [hi(["--provider", "faux", "--model", "faux-1"])],
    },
    {
      name: "config-invalid-settings",
      upstreamTests: ["packages/coding-agent/test/settings-diagnostics.test.ts"],
      agentFiles: { "settings.json": "{ not json" },
      steps: [hi(["--provider", "faux", "--model", "faux-1"])],
    },
    {
      name: "config-project-settings-untrusted",
      upstreamTests: [],
      models: two,
      files: projectSettings,
      agentFiles: { "settings.json": settings(projectDefault) },
      steps: [hi()],
    },
    {
      name: "config-project-settings-trusted",
      upstreamTests: [],
      models: two,
      files: projectSettings,
      agentFiles: { "settings.json": settings(projectDefault), ...trustWork },
      steps: [hi()],
    },
    {
      name: "config-project-settings-approve",
      upstreamTests: [],
      models: two,
      files: projectSettings,
      agentFiles: { "settings.json": settings(projectDefault) },
      steps: [hi(["--approve"])],
    },
    {
      name: "config-project-settings-no-approve",
      upstreamTests: [],
      models: two,
      files: projectSettings,
      agentFiles: { "settings.json": settings(projectDefault), ...trustWork },
      steps: [hi(["--no-approve"])],
    },
    {
      name: "config-project-default-trust-always",
      upstreamTests: [],
      models: two,
      files: projectSettings,
      agentFiles: {
        "settings.json": settings({ ...projectDefault, defaultProjectTrust: "always" }),
      },
      steps: [hi()],
    },
    {
      name: "config-project-invalid-settings-untrusted",
      upstreamTests: [],
      files: { ".pi/settings.json": "{ not json" },
      agentFiles: {},
      steps: [hi(["--provider", "faux", "--model", "faux-1"])],
    },
    keyed("config-auth-stored-key", {
      "auth.json": settings({ faux: { type: "api_key", key: "stored-key" } }),
    }),
    keyed(
      "config-auth-runtime-key-wins",
      { "auth.json": settings({ faux: { type: "api_key", key: "stored-key" } }) },
      ["--api-key", "runtime-key"],
    ),
    keyed("config-models-json-env-key", {
      "models.json": settings({ providers: { faux: { apiKey: "$FAUX_KEY_VAR" } } }),
    }),
    keyed("config-models-json-literal-key", {
      "models.json": settings({ providers: { faux: { apiKey: "FAUX_KEY_VAR" } } }),
    }),
    keyed("config-models-json-command-key", {
      "models.json": settings({ providers: { faux: { apiKey: "!printf command-key" } } }),
    }),
    keyed("config-auth-over-models-json", {
      "auth.json": settings({ faux: { type: "api_key", key: "stored-key" } }),
      "models.json": settings({ providers: { faux: { apiKey: "$FAUX_KEY_VAR" } } }),
    }),
    keyed("config-models-json-missing-env", {
      "models.json": settings({ providers: { faux: { apiKey: "$MISSING_FAUX_VAR" } } }),
    }),
    keyed("config-no-key", {}),
    keyed("config-auth-oauth-expired", {
      "auth.json": settings({
        faux: { type: "oauth", access: "old-access", refresh: "old-refresh", expires: 1 },
      }),
    }),
    keyed("config-auth-oauth-valid", {
      "auth.json": settings({
        faux: { type: "oauth", access: "live-access", refresh: "r", expires: 4_102_444_800_000 },
      }),
    }),
    {
      name: "config-models-json-invalid",
      upstreamTests: ["packages/coding-agent/test/models-json-error-diagnostic.test.ts"],
      agentFiles: { "models.json": "{ not json" },
      steps: [hi(["--provider", "faux", "--model", "faux-1"])],
    },
    {
      name: "config-models-json-schema-error",
      upstreamTests: ["packages/coding-agent/test/models-json-error-diagnostic.test.ts"],
      agentFiles: { "models.json": settings({ providers: { faux: { baseUrl: 5 } } }) },
      steps: [hi(["--provider", "faux", "--model", "faux-1"])],
    },
    {
      name: "config-models-json-model-override",
      upstreamTests: [],
      models: two,
      agentFiles: {
        "models.json": settings({
          providers: { faux: { modelOverrides: { "faux-2": { name: "Renamed Two" } } } },
        }),
      },
      steps: [
        { argv: ["--list-models"], responses: [] },
        { argv: ["--list-models", "two"], responses: [] },
      ],
    },
    {
      name: "config-list-models-auth",
      upstreamTests: [],
      fauxApiKey: null,
      models: two,
      agentFiles: { "auth.json": settings({ faux: { type: "api_key", key: "stored-key" } }) },
      steps: [
        { argv: ["--list-models"], responses: [] },
        { argv: ["--list-models", "faux-2"], responses: [] },
      ],
    },
    {
      name: "config-list-models-no-auth",
      upstreamTests: [],
      fauxApiKey: null,
      models: two,
      agentFiles: {},
      steps: [{ argv: ["--list-models"], responses: [] }],
    },
    {
      name: "config-list-models-rank",
      upstreamTests: [],
      fauxApiKey: "faux-key",
      models: [
        { id: "faux-z" },
        { id: "faux-y" },
        { id: "faux-b", rank: 1 },
        { id: "faux-a", rank: 1, label: "Vision Turbo" },
      ],
      steps: [
        { argv: ["--list-models"], responses: [] },
        { argv: ["--list-models", "vision"], responses: [] },
      ],
    },
    {
      name: "config-legacy-oauth-json",
      upstreamTests: [],
      fauxApiKey: null,
      agentFiles: { "oauth.json": settings({ faux: { access: "a", refresh: "r", expires: 1 } }) },
      steps: [hi(["--provider", "faux", "--model", "faux-1", "--api-key", "runtime-key"])],
    },
    {
      name: "config-continue-with-config",
      upstreamTests: [],
      fauxApiKey: null,
      models: reasoning,
      agentFiles: {
        "settings.json": settings({
          defaultProvider: "faux",
          defaultModel: "faux-r",
          defaultThinkingLevel: "low",
          defaultTools: ["read", "bash"],
        }),
        "auth.json": settings({ faux: { type: "api_key", key: "stored-key" } }),
        "models.json": settings({ providers: { faux: { apiKey: "!printf command-key" } } }),
      },
      steps: [hi(), { argv: ["--continue", "-p", "Again."], responses: [answer("Again.")] }],
    },
    {
      name: "config-agent-dir-flag",
      upstreamTests: [],
      models: two,
      files: {
        "other/settings.json": settings({ defaultProvider: "faux", defaultModel: "faux-2" }),
      },
      agentFiles: {},
      steps: [hi(["--agent-dir", "$ROOT/work/other"])],
    },
  ];
}

/** A skill or prompt-template file: YAML frontmatter fields, then the body. */
const markdown = (fields: Record<string, string>, body: string): string =>
  `---\n${Object.entries(fields)
    .map(([key, value]) => `${key}: ${value}\n`)
    .join("")}---\n${body}`;

// Print-mode scenarios with resources (context files, SYSTEM.md/APPEND_SYSTEM.md, skills, prompt
// templates) in the agent directory, the project, its ancestors and the home directory. The
// request's system message carries every resource section; prompts starting with `/` expand.
function resourceScenarios(): CliScenario[] {
  const faux1 = ["--provider", "faux", "--model", "faux-1"];
  const hi = (argv: string[] = [], prompt = "Hi."): CliStep => ({
    argv: [...faux1, ...argv, "-p", prompt],
    responses: [reply([text("Hello.")])],
  });
  const skill = (name: string, description: string, body = `Use ${name}.\n`): string =>
    markdown({ name, description }, body);
  const review = markdown(
    { description: "Review files", "argument-hint": "<file> [focus]" },
    // oxlint-disable-next-line no-template-curly-in-string -- upstream's template placeholder syntax
    "Review $1 focusing on ${@:2}. All: $ARGUMENTS. Default: ${3:-none}.\n",
  );
  const trust = { "trust.json": settings({ "$ROOT/work": true }) };
  return [
    {
      name: "resources-context-files",
      upstreamTests: ["packages/coding-agent/test/resource-loader.test.ts"],
      agentFiles: { "AGENTS.md": "Global rules.\n" },
      tree: { "AGENTS.md": "Ancestor rules.\n" },
      files: { "AGENTS.md": "\uFEFFProject rules.\n", "sub/CLAUDE.md": "Not an ancestor.\n" },
      steps: [hi()],
    },
    {
      name: "resources-context-claude-fallback-and-override",
      upstreamTests: ["packages/coding-agent/test/resource-loader.test.ts"],
      tree: { "CLAUDE.md": "Claude ancestor.\n" },
      files: { "AGENTS.override.md": "Override wins.\n", "AGENTS.md": "Shadowed by override.\n" },
      steps: [hi()],
    },
    {
      name: "resources-context-symlink-dedupe",
      upstreamTests: [],
      tree: { "shared/AGENTS.md": "Shared rules.\n" },
      links: { "agent/AGENTS.md": "shared/AGENTS.md", "work/AGENTS.md": "shared/AGENTS.md" },
      agentFiles: {},
      steps: [hi()],
    },
    {
      name: "resources-context-git-worktree-shadow",
      upstreamTests: ["packages/coding-agent/test/resource-loader.test.ts"],
      tree: {
        "AGENTS.md": "Main repo rules.\n",
        ".git/HEAD": "ref: refs/heads/main\n",
        ".git/worktrees/work/commondir": "../..\n",
        ".git/worktrees/work/gitdir": "$ROOT/work/.git\n",
        ".git/worktrees/work/HEAD": "ref: refs/heads/feature\n",
      },
      files: { ".git": "gitdir: $ROOT/.git/worktrees/work\n", "AGENTS.md": "Worktree rules.\n" },
      steps: [hi()],
    },
    {
      name: "resources-no-context-files",
      upstreamTests: [],
      agentFiles: { "AGENTS.md": "Global rules.\n" },
      files: { "AGENTS.md": "Project rules.\n" },
      steps: [hi(["--no-context-files"]), hi(["-nc"])],
    },
    {
      name: "resources-system-md-global",
      upstreamTests: ["packages/coding-agent/test/system-prompt.test.ts"],
      agentFiles: {
        "SYSTEM.md": "Custom global prompt.\n",
        "APPEND_SYSTEM.md": "Global addendum.\n",
      },
      files: { "AGENTS.md": "Project rules.\n" },
      steps: [hi()],
    },
    {
      name: "resources-system-md-project-untrusted",
      upstreamTests: [],
      agentFiles: { "SYSTEM.md": "Custom global prompt.\n" },
      files: {
        ".pi/SYSTEM.md": "Project prompt.\n",
        ".pi/APPEND_SYSTEM.md": "Project addendum.\n",
      },
      steps: [hi()],
    },
    {
      name: "resources-system-md-project-trusted",
      upstreamTests: [],
      agentFiles: { "SYSTEM.md": "Custom global prompt.\n", ...trust },
      files: {
        ".pi/SYSTEM.md": "Project prompt.\n",
        ".pi/APPEND_SYSTEM.md": "Project addendum.\n",
      },
      steps: [hi()],
    },
    {
      name: "resources-system-prompt-flags",
      upstreamTests: ["packages/coding-agent/test/system-prompt.test.ts"],
      agentFiles: {
        "SYSTEM.md": "Ignored global prompt.\n",
        "APPEND_SYSTEM.md": "Ignored addendum.\n",
      },
      files: { "prompt.txt": "Prompt from a file.\n", "extra.txt": "Addendum from a file.\n" },
      steps: [
        hi(["--system-prompt", "Inline prompt.", "--append-system-prompt", "First."]),
        hi([
          "--system-prompt",
          "prompt.txt",
          "--append-system-prompt",
          "extra.txt",
          "--append-system-prompt",
          "Second.",
        ]),
        hi(["--system-prompt", "", "--append-system-prompt", ""]),
      ],
    },
    {
      name: "resources-skills-discovery",
      upstreamTests: ["packages/coding-agent/test/skills.test.ts"],
      agentFiles: {
        "skills/alpha/SKILL.md": skill("alpha", 'Alpha <skill> & "quotes".'),
        "skills/loose.md": skill("loose", "A root markdown skill."),
        "skills/nested/deeper/gamma/SKILL.md": skill("gamma", "Nested skill."),
        "skills/bad/SKILL.md": skill("Bad_Name", "Invalid name still loads."),
        "skills/nodesc/SKILL.md": markdown({ name: "nodesc" }, "No description.\n"),
        "skills/ignored/SKILL.md": skill("ignored", "Ignored by .gitignore."),
        "skills/.gitignore": "ignored/\n",
      },
      tree: {
        "home/.agents/skills/delta/SKILL.md": skill("delta", "From ~/.agents."),
        ".agents/skills/epsilon/SKILL.md": skill(
          "epsilon",
          "From an ancestor .agents (untrusted).",
        ),
      },
      steps: [hi(), hi(["--no-skills"]), hi(["-ns", "--skill", "$ROOT/agent/skills/alpha"])],
    },
    {
      name: "resources-skills-project-trusted",
      upstreamTests: ["packages/coding-agent/test/skills.test.ts"],
      agentFiles: { "skills/alpha/SKILL.md": skill("alpha", "Global alpha."), ...trust },
      files: {
        ".pi/skills/alpha/SKILL.md": skill("alpha", "Project alpha wins."),
        ".pi/skills/beta/SKILL.md": skill("beta", "Project beta."),
        ".agents/skills/zeta/SKILL.md": skill("zeta", "From the project's .agents."),
      },
      steps: [hi()],
    },
    {
      name: "resources-skills-project-untrusted",
      upstreamTests: [],
      agentFiles: { "skills/alpha/SKILL.md": skill("alpha", "Global alpha.") },
      files: { ".pi/skills/beta/SKILL.md": skill("beta", "Project beta (untrusted).") },
      steps: [hi()],
    },
    {
      name: "resources-skills-settings-entries",
      upstreamTests: ["packages/coding-agent/test/package-manager.test.ts"],
      agentFiles: {
        "settings.json": settings({ skills: ["extra-skills", "!extra-skills/skip/**"] }),
        "extra-skills/keep/SKILL.md": skill("keep", "Kept by the settings entry."),
        "extra-skills/skip/SKILL.md": skill("skip", "Excluded by the pattern."),
      },
      steps: [hi()],
    },
    {
      name: "resources-skill-command",
      upstreamTests: ["packages/coding-agent/test/suite/agent-session-prompt.test.ts"],
      agentFiles: {
        "skills/alpha/SKILL.md": skill("alpha", "Alpha skill.", "Alpha body line.\n"),
      },
      steps: [
        hi([], "/skill:alpha  focus on tests "),
        hi([], "/skill:alpha"),
        hi([], "/skill:missing do it"),
      ],
    },
    {
      name: "resources-prompt-templates",
      upstreamTests: ["packages/coding-agent/test/prompt-templates.test.ts"],
      agentFiles: {
        "prompts/review.md": review,
        "prompts/plain.md": "First line describes it.\nBody of plain.\n",
      },
      files: { "local.md": markdown({ description: "Local" }, "Local $@.\n") },
      steps: [
        hi([], '/review src/main.rs "error handling" style'),
        hi([], "/plain ignored args"),
        hi([], "/unknown stays"),
        hi(["--prompt-template", "local.md"], "/local a b"),
        hi(["--no-prompt-templates"], "/review x"),
        hi(["-np", "--prompt-template", "local.md"], "/local c"),
      ],
    },
    {
      name: "resources-prompt-templates-project",
      upstreamTests: [],
      agentFiles: { "prompts/review.md": review, ...trust },
      files: {
        ".pi/prompts/review.md": markdown({ description: "Project" }, "Project review $1.\n"),
      },
      steps: [hi([], "/review a")],
    },
    {
      name: "resources-prompt-templates-project-untrusted",
      upstreamTests: [],
      agentFiles: { "prompts/review.md": review },
      files: {
        ".pi/prompts/review.md": markdown({ description: "Project" }, "Project review $1.\n"),
      },
      steps: [hi([], "/review a")],
    },
    {
      name: "resources-untrusted-project-context-files",
      upstreamTests: [],
      tree: { "AGENTS.md": "Ancestor rules.\n" },
      agentFiles: { "AGENTS.md": "Global rules.\n" },
      files: { "AGENTS.md": "Project rules.\n", ".pi/settings.json": "{}\n" },
      steps: [hi(), hi(["--approve"])],
    },
  ];
}

function parseJsonLines(text: string): Json[] {
  return text
    .split("\n")
    .filter((line) => line.length > 0)
    .map((line) => asJson(JSON.parse(line)));
}

/** Trust boundary: session/vector files written by the generator's own subjects. */
function asJson(value: unknown): Json {
  if (
    value === null ||
    typeof value === "boolean" ||
    typeof value === "number" ||
    typeof value === "string" ||
    Array.isArray(value) ||
    (typeof value === "object" && value !== null)
  ) {
    // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- checked by the shape test above
    return value as Json;
  }
  throw new Error("generator: not a JSON value");
}

function asJsonObject(value: Json): JsonObject {
  if (isObject(value)) {
    return value;
  }
  throw new Error("generator: expected a JSON object");
}

function walkJsonl(dir: string, base: string, out: Record<string, Json>): void {
  let entries: string[];
  try {
    entries = readdirSync(dir).toSorted();
  } catch {
    return;
  }
  for (const name of entries) {
    const path = join(dir, name);
    if (name.endsWith(".jsonl")) {
      const text = readFileSync(path, "utf8");
      out[path.slice(base.length + 1)] = parseJsonLines(text);
    } else if (!name.includes(".")) {
      walkJsonl(path, base, out);
    }
  }
}

const sleep = async (ms: number): Promise<void> =>
  new Promise((resolve) => {
    setTimeout(resolve, ms);
  });

// Whether the tool's process group outlives the CLI: its live (non-zombie) members are polled until
// none remain or a deadline far beyond any teardown latency, so machine load cannot turn "killed"
// into "survived". Zombies are dead: where the reaper of orphans does not wait for them, a killed
// group's processes linger as zombies, which `kill(-pgid, 0)` still reports. A surviving group is
// killed afterwards.
async function toolGroupSurvived(cwd: string): Promise<boolean> {
  const pidFile = join(cwd, "tool.pid");
  const group = Number(readFileSync(pidFile, "utf8").trim());
  rmSync(pidFile);
  const alive = (): boolean => {
    const listing = execFileSync("ps", ["-eo", "pid,pgid,stat"], { encoding: "utf8" });
    return listing
      .split("\n")
      .slice(1)
      .some((line) => {
        const [, pgid, stat] = line.trim().split(/\s+/);
        return Number(pgid) === group && stat !== undefined && !stat.startsWith("Z");
      });
  };
  const deadline = RealDate.now() + 10_000;
  while (alive() && RealDate.now() < deadline) {
    await sleep(50);
  }
  if (!alive()) {
    return false;
  }
  process.kill(-group, "SIGKILL");
  return true;
}

function cliEnvironment(root: string, index: number): Record<string, string> {
  return {
    PATH: process.env["PATH"] ?? "",
    HOME: join(root, "home"),
    TMPDIR: join(root, "tmp"),
    TZ: "UTC",
    PI_CODING_AGENT_DIR: join(root, "agent"),
    PI_PACKAGE_DIR: PACKAGE_DIR,
    PI_OFFLINE: "1",
    PI_FAUX_SCRIPT: join(root, "script.json"),
    PI_FAUX_LOG: join(root, "requests.jsonl"),
    HARNESS_T0: String(T0 + 1000 * index),
    ...(currentConfig === undefined
      ? {}
      : {
          PI_FAUX_LOG_API_KEY: "1",
          HARNESS_SORTED_READDIR: "1",
          PI_FAUX_API_KEY: currentConfig.fauxApiKey ?? "",
          ...currentConfig.env,
        }),
  };
}

async function runCliStep(
  step: CliStep,
  index: number,
  root: string,
  session: string | undefined,
  jsonStdout: boolean,
): Promise<JsonObject> {
  const cwd = join(root, "work");
  const script = join(root, "script.json");
  const log = join(root, "requests.jsonl");
  writeFileSync(script, JSON.stringify({ models: currentModels, responses: step.responses }));
  rmSync(log, { force: true });
  rmSync(join(cwd, "started.txt"), { force: true });
  const argv = step.argv.map((arg) =>
    arg.replaceAll("$ROOT", root).replaceAll("$SESSION", session ?? ""),
  );
  const env = cliEnvironment(root, index);
  const child = spawn(process.execPath, ["--import", PRELOAD, CLI, "-e", EXTENSION, ...argv], {
    cwd,
    env,
    stdio: ["pipe", "pipe", "pipe"],
  });
  let stdout = "";
  let stderr = "";
  child.stdout.setEncoding("utf8").on("data", (chunk: string) => {
    stdout += chunk;
  });
  child.stderr.setEncoding("utf8").on("data", (chunk: string) => {
    stderr += chunk;
  });
  child.stdin.end(step.stdin ?? "");
  const exited = new Promise<{ code: number | null; signal: string | null }>((resolve) => {
    child.on("exit", (code, signal) => {
      resolve({ code, signal });
    });
  });
  let alive: boolean | null = null;
  if (step.signal !== undefined) {
    const marker = join(cwd, "started.txt");
    for (let i = 0; i < 400 && !existsSync(marker); i += 1) {
      await sleep(25);
    }
    await sleep(step.signal.delayMs);
    child.kill(step.signal.name);
  }
  const { code, signal } = await exited;
  await sleep(200);
  if (step.signal !== undefined) {
    alive = await toolGroupSurvived(cwd);
  }
  const sessions: Record<string, Json> = {};
  walkJsonl(join(root, "agent"), root, sessions);
  walkJsonl(join(root, "custom"), root, sessions);
  walkJsonl(join(root, "work"), root, sessions);
  const requests = existsSync(log) ? parseJsonLines(readFileSync(log, "utf8")) : [];
  const config = currentConfig === undefined ? {} : { configFiles: configFiles(root) };
  return {
    argv: step.argv,
    stdin: step.stdin ?? "",
    responses: toJson(step.responses),
    ...(step.signal === undefined ? {} : { signal: step.signal }),
    stdout: jsonStdout ? (normalizeJsonLines(stdout, root) ?? stdout) : stdout,
    stderr,
    exitCode: code,
    killedBy: signal,
    ...(alive === null ? {} : { commandSurvived: alive }),
    requests,
    sessions,
    ...config,
  };
}

// The configuration files after a step: every regular file directly in the agent directory and in
// the project's `.pi` directory, so writes (or their absence) by the CLI are part of the vector.
function configFiles(root: string): JsonObject {
  const files: JsonObject = {};
  for (const dir of ["agent", "work/.pi"]) {
    const path = join(root, dir);
    if (!existsSync(path)) {
      continue;
    }
    for (const name of readdirSync(path).toSorted()) {
      if (statSync(join(path, name)).isFile()) {
        files[`${dir}/${name}`] = readFileSync(join(path, name), "utf8");
      }
    }
  }
  return files;
}

let currentModels: Json = [];
// The configuration inputs of the running scenario, `undefined` for the plain print scenarios.
let currentConfig: { fauxApiKey: string | null; env: Record<string, string> } | undefined;

async function runCliScenario(scenario: CliScenario): Promise<Case> {
  const root = scenarioRoot("ovo-print-");
  for (const dir of ["work", "agent", "home", "tmp"]) {
    mkdirSync(join(root, dir), { recursive: true });
  }
  const place = (path: string, content: string | Buffer): void => {
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, typeof content === "string" ? content.replaceAll("$ROOT", root) : content);
  };
  for (const [name, content] of Object.entries(scenario.files ?? {})) {
    place(join(root, "work", name), content);
  }
  for (const [name, content] of Object.entries(scenario.binaryFiles ?? {})) {
    place(join(root, "work", name), Buffer.from(content, "base64"));
  }
  for (const name of scenario.executables ?? []) {
    chmodSync(join(root, "work", name), 0o755);
  }
  for (const [name, content] of Object.entries(scenario.agentFiles ?? {})) {
    place(join(root, "agent", name), content);
  }
  for (const [name, content] of Object.entries(scenario.tree ?? {})) {
    place(join(root, name), content);
  }
  for (const [link, target] of Object.entries(scenario.links ?? {})) {
    mkdirSync(dirname(join(root, link)), { recursive: true });
    symlinkSync(join(root, target), join(root, link));
  }
  // The plain print scenarios (no configuration or resource inputs) keep their original runs.
  const plain = [scenario.agentFiles, scenario.fauxApiKey, scenario.tree, scenario.links].every(
    (field) => field === undefined,
  );
  currentConfig = plain
    ? undefined
    : {
        fauxApiKey: scenario.fauxApiKey === undefined ? "faux-key" : scenario.fauxApiKey,
        env: scenario.env ?? {},
      };
  currentModels = toJson(scenario.models ?? [{ id: "faux-1" }]);
  const steps: Json[] = [];
  let session: string | undefined;
  for (const [index, step] of scenario.steps.entries()) {
    const result = await runCliStep(step, index, root, session, scenario.acceptance !== undefined);
    const files = Object.keys(asJsonObject(result["sessions"] ?? {}));
    session = files.length > 0 ? join(root, files[0] ?? "") : undefined;
    steps.push(result);
  }
  const workFiles: JsonObject = {};
  for (const name of readdirSync(join(root, "work")).toSorted()) {
    if (scenario.binaryFiles?.[name] === undefined && statSync(join(root, "work", name)).isFile()) {
      workFiles[name] = readFileSync(join(root, "work", name), "utf8");
    }
  }
  removeRoot(root);
  const result: Case = {
    name: scenario.name,
    input: {
      upstreamTests: scenario.upstreamTests,
      t0: T0,
      packageDir: PACKAGE_DIR,
      models: currentModels,
      ...(scenario.acceptance === undefined ? {} : { acceptance: scenario.acceptance }),
      files: toJson(scenario.files ?? {}),
      binaryFiles: toJson(scenario.binaryFiles ?? {}),
      ...(scenario.executables === undefined ? {} : { executables: scenario.executables }),
      ...(scenario.tree === undefined ? {} : { tree: toJson(scenario.tree) }),
      ...(scenario.links === undefined ? {} : { links: toJson(scenario.links) }),
      ...(currentConfig === undefined
        ? {}
        : {
            agentFiles: toJson(scenario.agentFiles ?? {}),
            fauxApiKey: currentConfig.fauxApiKey,
            env: currentConfig.env,
          }),
      injectedArgs: ["-e", "<harness-faux-extension.js>"],
    },
    expected: asJsonObject(normalize({ steps, workFiles }, root)),
    classes: ["wall-clock"],
  };
  currentConfig = undefined;
  return result;
}

// Print-mode compaction through upstream's real CLI with default settings (reserve 16384, keep
// 20000): the faux model's 40000-token window and three 39 KB file reads cross the threshold
// mid-run, so upstream compacts before the next request; the second step continues the compacted
// session (`--continue`).
const LARGE_FILE = (name: string): string =>
  Array.from(
    { length: 1500 },
    (_, line) => `${name} line ${String(line).padStart(4, "0")} ${"=".repeat(12)}`,
  ).join("\n");

function compactionCliScenarios(): CliScenario[] {
  const answer = (value: string): JsonObject => reply([text(value)]);
  const faux1 = ["--provider", "faux", "--model", "faux-1"];
  const overflow = reply([], {
    stopReason: "error",
    errorMessage: "prompt is too long: 213462 tokens > 200000 maximum",
  });
  return [
    {
      name: "print-overflow-nothing-to-compact",
      upstreamTests: ["packages/coding-agent/test/print-mode.test.ts"],
      steps: [{ argv: [...faux1, "-p", "Overflow."], responses: [overflow] }],
    },
    {
      name: "print-threshold-compaction",
      upstreamTests: ["packages/coding-agent/test/print-mode.test.ts"],
      models: [{ id: "faux-1", contextWindow: 40_000 }],
      files: { "a.txt": LARGE_FILE("a"), "b.txt": LARGE_FILE("b"), "c.txt": LARGE_FILE("c") },
      steps: [
        {
          argv: [...faux1, "-p", "Read a.txt, b.txt and c.txt."],
          responses: [
            toolUse(call("read", { path: "a.txt" }, "call-a")),
            toolUse(call("read", { path: "b.txt" }, "call-b")),
            toolUse(call("read", { path: "c.txt" }, "call-c")),
            answer("## Original Request\nRead a.txt, b.txt and c.txt."),
            answer("All three files read."),
          ],
        },
        {
          argv: ["--continue", "-p", "What was in b.txt?"],
          responses: [answer("Numbered b lines.")],
        },
      ],
    },
  ];
}

// JSON print mode through upstream's real CLI. `acceptance` partitions the shared vectors between
// JSON-EVENTS (the event wire: stream updates, tools, compaction, retry, abort and settlement) and
// JSON-MODE (selection, lifecycle, stderr, status, signals and persistence); the replay parses every
// stdout line as JSON because transcript object key order is assignment-order dependent (`key-order`).
function jsonScenarios(): CliScenario[] {
  const answer = (value: string): JsonObject => reply([text(value)]);
  const faux1 = ["--provider", "faux", "--model", "faux-1"];
  const json1 = [...faux1, "--mode", "json"];
  const providerError = reply([], {
    stopReason: "error",
    errorMessage: "400 invalid_request_error: bad input",
  });
  const retryableError = reply([], {
    stopReason: "error",
    errorMessage: "503 Service Unavailable",
  });
  return [
    {
      name: "json-events-thinking-tools",
      acceptance: "events",
      upstreamTests: [
        "packages/coding-agent/test/suite/regressions/7290-json-stream-linear.test.ts",
        "packages/coding-agent/test/suite/regressions/7911-json-stream-usage.test.ts",
      ],
      files: { "greeting.txt": "hello world\n" },
      models: [{ id: "faux-think", reasoning: true }],
      steps: [
        {
          argv: [
            "--provider",
            "faux",
            "--model",
            "faux-think",
            "--thinking",
            "high",
            "--mode",
            "json",
            "-p",
            "Read greeting.txt, cat it, then report.",
          ],
          responses: [
            reply(
              [thinking("I need the file."), call("read", { path: "greeting.txt" }, "call-read")],
              {
                stopReason: "toolUse",
              },
            ),
            toolUse(call("bash", { command: "cat greeting.txt" }, "call-cat")),
            reply([thinking("The file is unchanged."), text("Done: hello world.")]),
          ],
        },
      ],
    },
    {
      name: "json-events-retry",
      acceptance: "events",
      upstreamTests: [
        "packages/coding-agent/test/agent-session-retry.test.ts",
        "packages/coding-agent/test/suite/agent-session-retry-events.test.ts",
      ],
      steps: [
        {
          argv: [...json1, "-p", "Retry once."],
          responses: [retryableError, answer("Recovered.")],
        },
      ],
    },
    {
      name: "json-events-compaction",
      acceptance: "events",
      upstreamTests: [
        "packages/coding-agent/test/agent-session-compaction.test.ts",
        "packages/coding-agent/test/print-mode.test.ts",
      ],
      models: [{ id: "faux-1", contextWindow: 40_000 }],
      files: { "a.txt": LARGE_FILE("a"), "b.txt": LARGE_FILE("b"), "c.txt": LARGE_FILE("c") },
      steps: [
        {
          argv: [...json1, "-p", "Read a.txt, b.txt and c.txt."],
          responses: [
            toolUse(call("read", { path: "a.txt" }, "call-a")),
            toolUse(call("read", { path: "b.txt" }, "call-b")),
            toolUse(call("read", { path: "c.txt" }, "call-c")),
            answer("## Original Request\nRead a.txt, b.txt and c.txt."),
            answer("All three files read."),
          ],
        },
      ],
    },
    {
      name: "json-events-abort-sigterm",
      acceptance: "events",
      upstreamTests: ["packages/coding-agent/test/print-mode.test.ts"],
      steps: [
        {
          argv: [...json1, "-p", "Run it."],
          responses: [
            toolUse(call("bash", { command: SIGNAL_COMMAND }, "call-long")),
            answer("never"),
          ],
          signal: { name: "SIGTERM", delayMs: 300 },
        },
      ],
    },
    {
      name: "json-mode-selection-empty-input",
      acceptance: "mode",
      upstreamTests: [],
      steps: [
        {
          argv: [...faux1, "--mode", "text", "--mode", "json"],
          responses: [],
        },
      ],
    },
    {
      name: "json-mode-multiple-prompts",
      acceptance: "mode",
      upstreamTests: ["packages/coding-agent/test/print-mode.test.ts"],
      steps: [
        {
          argv: [...json1, "-p", "First.", "Second."],
          responses: [answer("One."), answer("Two.")],
        },
      ],
    },
    {
      name: "json-mode-no-session",
      acceptance: "mode",
      upstreamTests: ["packages/coding-agent/test/print-mode.test.ts"],
      steps: [
        {
          argv: [...json1, "--no-session", "-p", "Ephemeral."],
          responses: [answer("Not saved.")],
        },
      ],
    },
    {
      name: "json-mode-host-failure",
      acceptance: "mode",
      upstreamTests: [],
      steps: [
        {
          argv: [...json1, "--session", "deadbeef", "-p", "Hi."],
          responses: [],
        },
      ],
    },
    {
      name: "json-mode-error",
      acceptance: "mode",
      upstreamTests: ["packages/coding-agent/test/print-mode.test.ts"],
      steps: [{ argv: [...json1, "-p", "Fail."], responses: [providerError] }],
    },
    {
      name: "json-mode-aborted",
      acceptance: "mode",
      upstreamTests: ["packages/coding-agent/test/print-mode.test.ts"],
      steps: [
        {
          argv: [...json1, "-p", "Abort."],
          responses: [
            reply([], { stopReason: "aborted", errorMessage: "This operation was aborted" }),
          ],
        },
      ],
    },
    {
      name: "json-mode-length",
      acceptance: "mode",
      upstreamTests: ["packages/coding-agent/test/print-mode.test.ts"],
      steps: [
        {
          argv: [...json1, "-p", "Long."],
          responses: [reply([text("Cut")], { stopReason: "length" })],
        },
      ],
    },
    {
      name: "json-mode-warning-stderr",
      acceptance: "mode",
      upstreamTests: [],
      steps: [
        {
          argv: [...json1, "--thinking", "huge", "-p", "Hi."],
          responses: [answer("Hi.")],
        },
      ],
    },
    {
      name: "json-mode-sighup",
      acceptance: "mode",
      upstreamTests: ["packages/coding-agent/test/print-mode.test.ts"],
      steps: [
        {
          argv: [...json1, "-p", "Run it."],
          responses: [
            toolUse(call("bash", { command: SIGNAL_COMMAND }, "call-long")),
            answer("never"),
          ],
          signal: { name: "SIGHUP", delayMs: 300 },
        },
      ],
    },
    {
      name: "json-mode-sigint",
      acceptance: "mode",
      upstreamTests: ["packages/coding-agent/test/print-mode.test.ts"],
      steps: [
        {
          argv: [...json1, "-p", "Run it."],
          responses: [
            toolUse(call("bash", { command: SIGNAL_COMMAND }, "call-long")),
            answer("never"),
          ],
          signal: { name: "SIGINT", delayMs: 300 },
        },
      ],
    },
  ];
}

// Each case records upstream's parse of one argv: the fields of the flags this slice supports, the
// unknown flags (upstream hands them to extensions; ovo rejects them) and the diagnostics. Flags
// upstream knows but this slice does not ship are listed in `input.unsupported` by the case.
function argsCases(): Case[] {
  const argvs: Array<{ name: string; argv: string[]; upstreamTests?: string[] }> = [
    { name: "print-with-message", argv: ["-p", "hello"] },
    { name: "print-long-flag", argv: ["--print", "hello", "world"] },
    { name: "print-without-message", argv: ["-p"] },
    { name: "print-does-not-take-file-arg", argv: ["-p", "@a.txt", "go"] },
    { name: "print-does-not-take-flag", argv: ["-p", "--model", "m"] },
    { name: "print-takes-triple-dash", argv: ["-p", "---x"] },
    { name: "messages-and-files", argv: ["@a.md", "first", "@b.png", "second"] },
    {
      name: "end-of-options",
      argv: ["-p", "--", "- summarize the following points for me"],
      upstreamTests: [
        "packages/coding-agent/test/suite/regressions/7269-cli-end-of-options.test.ts",
      ],
    },
    {
      name: "end-of-options-double-dash-message",
      argv: ["--", "--answer my question briefly"],
      upstreamTests: [
        "packages/coding-agent/test/suite/regressions/7269-cli-end-of-options.test.ts",
      ],
    },
    {
      name: "end-of-options-keeps-file-args",
      argv: ["--", "@notes.md", "-p"],
      upstreamTests: [
        "packages/coding-agent/test/suite/regressions/7269-cli-end-of-options.test.ts",
      ],
    },
    {
      name: "model-provider-key",
      argv: ["--provider", "openai", "--model", "gpt-x", "--api-key", "secret", "-p", "q"],
    },
    { name: "model-missing-value", argv: ["--model"] },
    { name: "model-equals-form", argv: ["--model=gpt-x", "-p", "q"] },
    { name: "thinking-valid", argv: ["--thinking", "high"] },
    { name: "thinking-invalid", argv: ["--thinking", "huge"] },
    { name: "tools-list", argv: ["--tools", "read, bash ,,edit"] },
    { name: "tools-short", argv: ["-t", "read"] },
    { name: "tools-modifiers", argv: ["--tools", "+read,-bash"] },
    { name: "tools-mixed-error", argv: ["--tools", "read,+bash"] },
    { name: "tools-pattern-modifier-error", argv: ["--tools", "+re*"] },
    { name: "no-tools-long-and-short", argv: ["--no-tools", "-nt"] },
    { name: "continue-short", argv: ["-c", "-p", "again"] },
    { name: "session-path", argv: ["--session", "/tmp/s.jsonl"] },
    { name: "no-session-and-dir", argv: ["--no-session", "--session-dir", "~/s"] },
    { name: "version-and-help", argv: ["-v", "-h", "--version", "--help"] },
    { name: "unknown-short-option", argv: ["-x"] },
    { name: "unknown-long-option-with-value", argv: ["--plan", "fast", "-p", "q"] },
    { name: "unknown-long-option-boolean", argv: ["--plan", "-p", "q"] },
    { name: "mode-json", argv: ["--mode", "json", "-p", "q"] },
    { name: "mode-rpc", argv: ["--mode", "rpc", "-p", "q"] },
    { name: "mode-missing-value", argv: ["--mode", "-p", "q"] },
    { name: "mode-invalid", argv: ["--mode", "yaml", "-p", "q"] },
    { name: "mode-last-valid-wins", argv: ["--mode", "json", "--mode", "text", "-p", "q"] },
    { name: "unsupported-resume", argv: ["-r"] },
    { name: "unsupported-no-extensions", argv: ["-ne", "-p", "q"] },
    { name: "unsupported-name", argv: ["--name", "x", "-p", "q"] },
    { name: "session-id-exact", argv: ["--session-id", "alpha-1", "-p", "q"] },
    { name: "fork-arg", argv: ["--fork", "alpha-1", "-p", "q"] },
    { name: "name-short", argv: ["-n", "  Demo  ", "-p", "q"] },
    { name: "name-missing-value", argv: ["-n"] },
    { name: "no-builtin-tools", argv: ["--no-builtin-tools", "-nbt", "-p", "q"] },
    { name: "approve-long", argv: ["--approve", "-p", "q"] },
    { name: "approve-short-then-no-approve", argv: ["-a", "-na"] },
    { name: "no-approve-then-approve", argv: ["--no-approve", "--approve"] },
    { name: "models-list", argv: ["--models", "faux-1, anthropic/*:high,,x"] },
    { name: "models-missing-value", argv: ["--models"] },
    { name: "list-models-plain", argv: ["--list-models"] },
    { name: "list-models-search", argv: ["--list-models", "son"] },
    { name: "list-models-before-flag", argv: ["--list-models", "-p", "q"] },
    { name: "list-models-before-file", argv: ["--list-models", "@a.txt"] },
    { name: "exclude-tools-list", argv: ["--exclude-tools", "bash, read,,"] },
    { name: "exclude-tools-short", argv: ["-xt", "bash"] },
    { name: "exclude-tools-missing-value", argv: ["-xt"] },
    {
      name: "system-prompt-and-appends",
      argv: ["--system-prompt", "S", "--append-system-prompt", "A", "--append-system-prompt", "B"],
    },
    { name: "system-prompt-missing-value", argv: ["--system-prompt"] },
    { name: "skills-flags", argv: ["--skill", "a", "--skill", "./b", "-ns"] },
    { name: "no-skills-long", argv: ["--no-skills"] },
    {
      name: "prompt-template-flags",
      argv: ["--prompt-template", "t.md", "-np", "--no-prompt-templates"],
    },
    { name: "no-context-files", argv: ["--no-context-files", "-nc", "-p", "q"] },
  ];
  return argvs.map(({ name, argv, upstreamTests }) => {
    const parsed = parseArgs(argv);
    return {
      name,
      input: { upstreamTests: upstreamTests ?? ["packages/coding-agent/test/args.test.ts"], argv },
      expected: asJsonObject(
        toJson({
          print: parsed.print ?? false,
          messages: parsed.messages,
          fileArgs: parsed.fileArgs,
          provider: parsed.provider ?? null,
          model: parsed.model ?? null,
          apiKey: parsed.apiKey ?? null,
          thinking: parsed.thinking ?? null,
          tools: parsed.tools ?? null,
          noTools: parsed.noTools ?? false,
          continue: parsed.continue ?? false,
          resume: parsed.resume ?? false,
          session: parsed.session ?? null,
          noSession: parsed.noSession ?? false,
          sessionDir: parsed.sessionDir ?? null,
          version: parsed.version ?? false,
          help: parsed.help ?? false,
          mode: parsed.mode ?? null,
          name: parsed.name ?? null,
          noExtensions: parsed.noExtensions ?? false,
          // Fields of the configuration flags, present only when the argv sets them so the
          // earlier cases keep their bytes.
          ...(parsed.projectTrustOverride === undefined
            ? {}
            : { projectTrustOverride: parsed.projectTrustOverride }),
          ...(parsed.models === undefined ? {} : { models: parsed.models }),
          ...(parsed.listModels === undefined ? {} : { listModels: parsed.listModels }),
          ...(parsed.excludeTools === undefined ? {} : { excludeTools: parsed.excludeTools }),
          ...(parsed.systemPrompt === undefined ? {} : { systemPrompt: parsed.systemPrompt }),
          ...(parsed.appendSystemPrompt === undefined
            ? {}
            : { appendSystemPrompt: parsed.appendSystemPrompt }),
          ...(parsed.skills === undefined ? {} : { skills: parsed.skills }),
          ...(parsed.noSkills === undefined ? {} : { noSkills: parsed.noSkills }),
          ...(parsed.promptTemplates === undefined
            ? {}
            : { promptTemplates: parsed.promptTemplates }),
          ...(parsed.noPromptTemplates === undefined
            ? {}
            : { noPromptTemplates: parsed.noPromptTemplates }),
          ...(parsed.noContextFiles === undefined ? {} : { noContextFiles: parsed.noContextFiles }),
          ...(parsed.sessionId === undefined ? {} : { sessionId: parsed.sessionId }),
          ...(parsed.fork === undefined ? {} : { fork: parsed.fork }),
          ...(parsed.noBuiltinTools === undefined ? {} : { noBuiltinTools: parsed.noBuiltinTools }),
          unknownFlags: [...parsed.unknownFlags.entries()],
          diagnostics: parsed.diagnostics,
        }),
      ),
      classes: [],
    };
  });
}

// `crates/ovo-cli/tests/fixtures/interop/ovo-written/<name>.jsonl` are session files the `ovo`
// binary wrote (test-faux build, frozen clock; its root written as `$ROOT` / `$ENCODED_ROOT`),
// `crates/ovo-harness/tests/fixtures/interop/ovo-runtime/<name>.jsonl` session files ovo's
// `AgentSessionRuntime` wrote by forking, cloning or starting a child session, and
// `<name>.next.json` the continuation (`prompt`, `models`, `responses`). Each case materialises the
// file in pi's default session directory for `$ROOT/work`, records what upstream's
// `SessionManager.open(...).buildSessionContext()` reports, then runs the real `pi --continue -p
// <prompt>` against it (same child-process setup as the print cases) and records the result.
// Regenerating after an ovo change is two steps: `OVO_UPDATE_FIXTURES=1 cargo test -p ovo-cli
// --all-features --test interop` (and `-p ovo-harness --test it runtime_interop`), then this
// generator.

const INTEROP_DIRS = [
  "crates/ovo-cli/tests/fixtures/interop/ovo-written",
  "crates/ovo-harness/tests/fixtures/interop/ovo-runtime",
];

async function interopCases(): Promise<Case[]> {
  const fixtures = INTEROP_DIRS.flatMap((dir) =>
    readdirSync(dir)
      .filter((name) => name.endsWith(".jsonl"))
      .map((name) => name.slice(0, -".jsonl".length))
      .toSorted()
      .map((name) => ({ dir, name })),
  );
  const cases: Case[] = [];
  for (const { dir, name } of fixtures) {
    const root = scenarioRoot("ovo-interop-");
    for (const dir of ["work", "agent", "home", "tmp"]) {
      mkdirSync(join(root, dir), { recursive: true });
    }
    const cwd = join(root, "work");
    const sessionDir = join(root, "agent", "sessions", `--${encodedRoot(cwd)}--`);
    mkdirSync(sessionDir, { recursive: true });
    const fixture = readFileSync(join(dir, `${name}.jsonl`), "utf8");
    // `agentFiles` (with `$ROOT`) and `fauxApiKey` are present for fixtures written by ovo with
    // configuration files in its agent directory; pi continues with the same files.
    // oxlint-disable-next-line no-unsafe-type-assertion -- committed fixture written by the Rust test
    const next = JSON.parse(readFileSync(join(dir, `${name}.next.json`), "utf8")) as {
      prompt: string;
      models: Json;
      responses: JsonObject[];
      agentFiles?: Record<string, string>;
      fauxApiKey?: string | null;
    };
    for (const [file, content] of Object.entries(next.agentFiles ?? {})) {
      writeFileSync(join(root, "agent", file), content.replaceAll("$ROOT", root));
    }
    currentConfig =
      next.agentFiles === undefined
        ? undefined
        : { fauxApiKey: next.fauxApiKey ?? "faux-key", env: {} };
    const file = join(sessionDir, `${name}.jsonl`);
    writeFileSync(
      file,
      fixture.replaceAll("$ENCODED_ROOT", encodedRoot(root)).replaceAll("$ROOT", root),
    );
    const opened = SessionManager.open(file, sessionDir);
    const context = opened.buildSessionContext();
    currentModels = next.models;
    const continuation = await runCliStep(
      { argv: ["--continue", "-p", next.prompt], responses: next.responses },
      0,
      root,
      undefined,
      false,
    );
    currentConfig = undefined;
    removeRoot(root);
    cases.push({
      name,
      input: {
        upstreamTests: [],
        fixture: `${dir}/${name}.jsonl`,
        next: toJson(next),
        t0: T0,
      },
      expected: asJsonObject(
        normalize(
          {
            piContext: toJson({
              messages: context.messages,
              thinkingLevel: context.thinkingLevel,
              model: context.model ?? null,
            }),
            leafId: opened.getLeafId(),
            continuation,
          },
          root,
        ),
      ),
      classes: ["wall-clock"],
    });
  }
  return cases;
}

const writeVectors = (path: string, entries: Case[]): void => {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(
    path,
    `${JSON.stringify({ generator: { script: SCRIPT, node: process.version, upstream: UPSTREAM }, cases: entries }, null, 2)}\n`,
  );
  console.log(`${path}: ${entries.length} cases`);
};

// pi-ai's uuidv7 sequence is process-wide and cannot be reset, so session ids of one in-process
// file used to shift with every case inserted into an earlier file (review C4). Each written file
// gets its own id sequence instead: every uuidv7-shaped string is rewritten to the file-local
// ordinal of its first appearance, consistently across file names, session lines, request options
// and seeds. The replay feeds the recorded ids back, so any well-formed shape replays.
const UUIDV7 = /[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}/g;

function renumberSessionIds(entries: Case[]): Case[] {
  const ids = new Map<string, string>();
  const scan = (value: Json): void => {
    if (typeof value === "string") {
      for (const match of value.matchAll(UUIDV7)) {
        if (!ids.has(match[0])) {
          ids.set(match[0], `00000000-0000-7000-8000-${hex(ids.size + 1, 12)}`);
        }
      }
    } else if (Array.isArray(value)) {
      for (const item of value) {
        scan(item);
      }
    } else if (isObject(value)) {
      for (const [key, item] of Object.entries(value)) {
        scan(key);
        scan(item);
      }
    }
  };
  const rewriteString = (value: string): string => {
    let out = value;
    for (const [original, replacement] of ids) {
      if (out.includes(original)) {
        out = out.replaceAll(original, replacement);
      }
    }
    return out;
  };
  const rewrite = (value: Json): Json => {
    if (typeof value === "string") {
      return rewriteString(value);
    }
    if (Array.isArray(value)) {
      return value.map(rewrite);
    }
    if (isObject(value)) {
      return rewriteObject(value);
    }
    return value;
  };
  const rewriteObject = (value: JsonObject): JsonObject => {
    const out: JsonObject = {};
    for (const [key, item] of Object.entries(value)) {
      out[rewriteString(key)] = rewrite(item);
    }
    return out;
  };
  for (const entry of entries) {
    scan(entry.input);
    scan(entry.expected);
  }
  if (ids.size === 0) {
    return entries;
  }
  return entries.map((entry) => ({
    ...entry,
    input: rewriteObject(entry.input),
    expected: rewriteObject(entry.expected),
  }));
}

function reloadScenarios(): Scenario[] {
  const settingsV1 = `${JSON.stringify(
    {
      steeringMode: "all",
      followUpMode: "all",
      defaultTools: ["read", "bash", "edit", "write", "grep"],
    },
    null,
    2,
  )}\n`;
  const settingsV2 = `${JSON.stringify({ defaultTools: ["read", "bash", "edit", "write"] }, null, 2)}\n`;
  const allowlistDefaultTools = `${JSON.stringify(
    { defaultTools: ["read", "bash", "edit", "write", "grep"] },
    null,
    2,
  )}\n`;
  return [
    {
      // Both timeouts invalid with an explicit provider timeout: the recorded
      // error names httpIdleTimeoutMs, proving the validation order. The
      // corrected file works on the next request of the same session.
      name: "invalid-timeouts-reload-corrected",
      upstreamTests: [],
      settingsFiles: {
        project: {
          httpIdleTimeoutMs: -1,
          websocketConnectTimeoutMs: -1,
          retry: { provider: { timeoutMs: 5000 } },
        },
      },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Rejected.",
              responses: [],
              afterIdle: [
                { type: "write", path: "work/.pi/settings.json", content: "{}\n" },
                { type: "reload" },
              ],
            },
            { text: "Corrected.", responses: [reply([text("Works.")])] },
          ],
        },
      ],
    },
    {
      // agent-session.ts L3907-L3949: settings reload syncs the queue modes and
      // newly added default tools activate, removed ones stay active.
      name: "reload-settings",
      upstreamTests: ["packages/coding-agent/test/agent-session-dynamic-tools.test.ts"],
      settingsFiles: {},
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Before reload.",
              responses: [reply([text("One.")])],
              afterIdle: [
                { type: "write", path: "work/.pi/settings.json", content: settingsV1 },
                { type: "reload" },
              ],
            },
            {
              text: "After first reload.",
              responses: [reply([text("Two.")])],
              afterIdle: [
                { type: "write", path: "work/.pi/settings.json", content: settingsV2 },
                { type: "reload" },
              ],
            },
            { text: "After second reload.", responses: [reply([text("Three.")])] },
          ],
        },
      ],
    },
    {
      // The validation errors are verbatim upstream: streaming first, then
      // compacting; a failed reload leaves the session state untouched.
      name: "reload-errors",
      upstreamTests: [],
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Stream a little.",
              responses: [reply([text("Streaming text.")])],
              actions: [{ on: "text_delta", op: { type: "reload" } }],
            },
          ],
        },
      ],
    },
    {
      name: "reload-errors-compacting",
      upstreamTests: [],
      settings: { compaction: { keepRecentTokens: 1 } },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(1, 50),
            {
              compact: {},
              at: 2000,
              responses: [summaryAt(2000, "## Goal\nReload during compaction")],
              actions: [{ on: "compaction_start", op: { type: "reload" } }],
            },
          ],
        },
      ],
    },
    {
      // resourceLoader.reload(): mutated context files and skills rebuild the
      // system prompt; the post-reload prompt proves the runtime still streams.
      name: "reload-resources",
      upstreamTests: [],
      resources: true,
      files: {
        "AGENTS.md": "baseline context file\n",
      },
      agentFiles: {
        "skills/reload-skill/SKILL.md":
          "---\nname: reload-skill\ndescription: Skill present at creation.\n---\n\nBaseline skill body.\n",
      },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Before reload.",
              responses: [reply([text("One.")])],
              afterIdle: [
                { type: "write", path: "work/AGENTS.md", content: "mutated context file\n" },
                {
                  type: "write",
                  path: "agent/skills/added-skill/SKILL.md",
                  content:
                    "---\nname: added-skill\ndescription: Skill added before the reload.\n---\n\nAdded skill body.\n",
                },
                { type: "reload", snapshotCommands: true },
              ],
            },
            { text: "After reload.", responses: [reply([text("Two.")])] },
          ],
        },
      ],
    },
    {
      // A wildcard in defaultTools is an exact, unregistered name for the
      // activation path: only explicit `--tools` allowlists expand patterns.
      name: "reload-tools-wildcard-exclusion",
      upstreamTests: [],
      settingsFiles: { project: { defaultTools: ["read"] } },
      phases: [
        {
          create: { model: "faux-1", excludeTools: ["bash"] },
          prompts: [
            {
              text: "Before reload.",
              responses: [reply([text("One.")])],
              afterIdle: [
                {
                  type: "write",
                  path: "work/.pi/settings.json",
                  content: `${JSON.stringify({ defaultTools: ["*"] }, null, 2)}\n`,
                },
                { type: "reload" },
              ],
            },
            { text: "After reload.", responses: [reply([text("Two.")])] },
          ],
        },
      ],
    },
    {
      // File-backed settings and file-backed resources meet in one reload:
      // the replacement settings entry names a template discovery never saw,
      // and the next slash prompt expands it.
      name: "reload-settings-resource-template",
      upstreamTests: [],
      settingsFiles: { project: { prompts: ["../templates/before-template.md"] } },
      resources: true,
      files: {
        "templates/before-template.md": markdown(
          { description: "Before template." },
          "Before template says $1.\n",
        ),
      },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "/before-template setup",
              responses: [reply([text("One.")])],
              afterIdle: [
                {
                  type: "write",
                  path: "work/templates/after-template.md",
                  content: markdown(
                    { description: "After template." },
                    "After template says $1.\n",
                  ),
                },
                {
                  type: "write",
                  path: "work/.pi/settings.json",
                  content: `${JSON.stringify({ prompts: ["../templates/after-template.md"] }, null, 2)}\n`,
                },
                { type: "reload", snapshotCommands: true },
              ],
            },
            { text: "/after-template hello", responses: [reply([text("Two.")])] },
          ],
        },
      ],
    },
    {
      // An explicit allowlist owns the session tools: project defaultTools do
      // not leak into it on reload, and excludeTools still wins over the list.
      name: "reload-tools-allowlist",
      upstreamTests: [],
      settingsFiles: {},
      phases: [
        {
          create: { model: "faux-1", tools: ["read", "grep"], excludeTools: ["grep"] },
          prompts: [
            {
              text: "Before reload.",
              responses: [reply([text("One.")])],
              afterIdle: [
                { type: "write", path: "work/.pi/settings.json", content: allowlistDefaultTools },
                { type: "reload" },
              ],
            },
            { text: "After reload.", responses: [reply([text("Two.")])] },
          ],
        },
      ],
    },
    {
      // Templates discovered between prompts join the expansion set only
      // through resourceLoader.reload(); the slash prompts prove both scopes.
      name: "reload-templates",
      upstreamTests: [],
      resources: true,
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            {
              text: "Before templates.",
              responses: [reply([text("One.")])],
              afterIdle: [
                {
                  type: "write",
                  path: "agent/prompts/agent-template.md",
                  content: markdown(
                    { description: "Agent template." },
                    "Agent template says $1.\n",
                  ),
                },
                {
                  type: "write",
                  path: "work/.pi/prompts/project-template.md",
                  content: markdown(
                    { description: "Project template." },
                    "Project template says $1.\n",
                  ),
                },
                { type: "reload" },
              ],
            },
            { text: "/agent-template hello", responses: [reply([text("Two.")])] },
            { text: "/project-template world", responses: [reply([text("Three.")])] },
          ],
        },
      ],
    },
    {
      // The agent keeps the retry-delay cap of its creation on every ordinary
      // request while `maxRetries` follows the current settings; a summary
      // request carries no creation override and reads both live.
      name: "reload-provider-retry",
      upstreamTests: [],
      recordRetryOptions: true,
      settingsFiles: {
        project: {
          retry: { provider: { maxRetryDelayMs: 11111, maxRetries: 2 } },
          compaction: { keepRecentTokens: 1 },
        },
      },
      phases: [
        {
          create: { model: "faux-1" },
          prompts: [
            ...seedPrompts(2, 50),
            { text: "Before reload.", at: 2500, responses: [replyAt(2500, [text("One.")])] },
            {
              text: "Trigger reload.",
              at: 3000,
              responses: [replyAt(3000, [text("Two.")])],
              afterIdle: [
                {
                  type: "write",
                  path: "work/.pi/settings.json",
                  content: `${JSON.stringify(
                    {
                      retry: { provider: { maxRetryDelayMs: 22222, maxRetries: 4 } },
                      compaction: { keepRecentTokens: 1 },
                    },
                    null,
                    2,
                  )}\n`,
                },
                { type: "reload" },
              ],
            },
            { text: "After reload.", at: 3500, responses: [replyAt(3500, [text("Three.")])] },
            {
              compact: {},
              at: 4000,
              responses: [
                summaryAt(4000, "## Goal\nRetry cap"),
                summaryAt(4000, "## Original Request\nBefore reload"),
              ],
            },
          ],
        },
      ],
    },
  ];
}

type Milestone =
  | { kind: "response" | "responseSuccess" | "responseError"; id?: string }
  | { kind: "event"; type: string }
  | { kind: "lines"; count: number }
  | { kind: "quiet" };
type RpcStep = { send: string[]; waitFor: Milestone };

function reached(wait: Milestone, record: JsonObject, count: number): boolean {
  switch (wait.kind) {
    case "lines":
      return count >= wait.count;
    case "event":
      return record["type"] === wait.type;
    case "quiet":
      return false;
    default:
      return (
        record["type"] === "response" &&
        record["id"] === wait.id &&
        (wait.kind === "response" || record["success"] === (wait.kind === "responseSuccess"))
      );
  }
}

type RpcScenarioOptions = {
  models?: JsonObject[];
  argv?: string[];
};

async function runRpcScenario(
  name: string,
  steps: RpcStep[],
  files: Record<string, string> = {},
  responses: JsonObject[] = [],
  options: RpcScenarioOptions = {},
): Promise<Case> {
  const root = scenarioRoot("ovo-rpc-");
  const session =
    files["work/history.jsonl"] === undefined ? ["--no-session"] : ["--session", "./history.jsonl"];
  const argv = ["--mode", "rpc", "--model", "faux/faux-1", ...session, ...(options.argv ?? [])];
  const script = { models: options.models ?? [{ id: "faux-1" }], responses };
  for (const dir of ["work", "home", "tmp", "agent"]) {
    mkdirSync(join(root, dir));
  }
  for (const [path, contents] of Object.entries(files)) {
    mkdirSync(dirname(join(root, path)), { recursive: true });
    writeFileSync(join(root, path), contents.replaceAll("$ROOT", root));
  }
  writeFileSync(join(root, "script.json"), JSON.stringify(script));
  const env = cliEnvironment(root, 0);
  if (name === "export") {
    // The HTML template must come from the actual installed package.
    delete env["PI_PACKAGE_DIR"];
  }
  const child = spawn(
    process.execPath,
    ["--import", PRELOAD, CLI, "--no-extensions", "-e", EXTENSION, ...argv],
    {
      cwd: join(root, "work"),
      env,
      detached: true,
    },
  );
  const closed = once(child, "close");
  const lines = createInterface({ input: child.stdout, crlfDelay: Number.POSITIVE_INFINITY })[
    Symbol.asyncIterator
  ]();
  const stdout: JsonObject[] = [];
  let stderr = "";
  child.stderr.setEncoding("utf8").on("data", (chunk: string) => {
    stderr += chunk;
  });
  const terminate = (): void => {
    if (child.pid !== undefined && child.exitCode === null && child.signalCode === null) {
      process.kill(-child.pid, "SIGKILL");
    }
  };
  const timer = setTimeout(terminate, 120_000);
  try {
    for (const { send, waitFor } of steps) {
      if (send.length > 0) {
        child.stdin.write(`${send.join("\n").replaceAll("$ROOT", root)}\n`);
      }
      if (waitFor.kind === "quiet") {
        child.stdin.end();
      }
      for (;;) {
        const next = await lines.next();
        if (next.done === true) {
          if (waitFor.kind !== "quiet") {
            throw new Error(`${name}: premature EOF: ${stderr}`);
          }
          break;
        }
        const record = asJsonObject(asJson(JSON.parse(next.value)));
        stdout.push(record);
        if (reached(waitFor, record, stdout.length)) {
          break;
        }
      }
    }
    await closed;
    if (child.exitCode !== 0) {
      throw new Error(`${name}: pi failed: ${stderr}`);
    }
    if (name === "export" && !existsSync(join(root, "work/branch.html"))) {
      throw new Error("pi did not produce the requested HTML file");
    }
    const sessions: JsonObject = {};
    walkJsonl(root, root, sessions);
    return {
      name,
      input: asJsonObject(toJson({ argv, script, t0: T0, files, steps })),
      expected: asJsonObject(
        normalize({ stdout, stderr, exitCode: child.exitCode, files: sessions }, root),
      ),
      classes: name === "responses" ? ["engine-error-text"] : [],
    };
  } finally {
    clearTimeout(timer);
    terminate();
    await closed;
    removeRoot(root);
  }
}

const quiet: RpcStep = { send: [], waitFor: { kind: "quiet" } };
function query(type: string, since?: string): RpcStep {
  const id = since ?? type;
  return { send: [JSON.stringify({ type, id, since })], waitFor: { kind: "response", id } };
}
function command(type: string, fields: JsonObject, id = type): RpcStep {
  return { send: [JSON.stringify({ type, id, ...fields })], waitFor: { kind: "response", id } };
}
const settled: RpcStep = { send: [], waitFor: { kind: "event", type: "agent_settled" } };
const queries = [
  "get_state",
  "get_messages",
  "get_session_stats",
  "get_fork_messages",
  "get_commands",
  "get_entries",
  "get_tree",
].map((name) => query(name));
const timestamp = new RealDate(T0).toISOString();
const initialEntries = [
  { type: "session", version: 3, id: "reopened", cwd: "$ROOT/work" },
  { type: "model_change", id: "model", parentId: null, provider: "faux", modelId: "faux-1" },
  { type: "thinking_level_change", id: "level", parentId: "model", thinkingLevel: "off" },
];
const seed = {
  "work/history.jsonl": initialEntries
    .map((entry) => `${JSON.stringify({ ...entry, timestamp })}\n`)
    .join(""),
};
const history = [
  ...initialEntries,
  {
    type: "message",
    id: "root",
    parentId: "level",
    message: { role: "user", content: "Start", timestamp: T0 },
    future: { keep: true },
  },
  {
    type: "message",
    id: "sibling",
    parentId: "root",
    message: { role: "user", content: "Other branch", timestamp: T0 },
  },
  {
    type: "message",
    id: "answer",
    parentId: "root",
    message: {
      ...reply([text("  hel"), thinking("private"), text("lo ")]),
      api: "faux-cli",
      provider: "faux",
      model: "faux-1",
    },
  },
  {
    type: "message",
    id: "aborted",
    parentId: "answer",
    message: {
      ...reply([text("  ")], { stopReason: "aborted" }),
      api: "faux-cli",
      provider: "faux",
      model: "faux-1",
    },
  },
  { type: "label", id: "mark", parentId: "aborted", targetId: "answer", label: "Selected" },
  { type: "session_info", id: "name", parentId: "mark", name: "Live queries" },
]
  .map((entry) => JSON.stringify({ ...entry, timestamp }))
  .join("\n");
const twoModels: JsonObject[] = [
  { id: "faux-1" },
  { id: "faux-2", reasoning: true, contextWindow: 64000 },
];
const compactionSummary = reply([text("Summary of the conversation so far.")]);
writeVectors("vectors/harness/rpc.json", [
  await runRpcScenario(
    "replacement",
    [
      command("fork", { entryId: "missing" }),
      command("fork", { entryId: "answer" }),
      command("set_session_name", { name: "\uFEFF\u2028 " }),
      command("set_session_name", { name: "\uFEFF Original\u00A0" }),
      query("get_state"),
      query("clone"),
      query("get_state"),
      query("get_entries"),
      command("set_session_name", { name: "Clone" }),
      command("switch_session", { sessionPath: "$ROOT/work/history.jsonl" }),
      query("get_state"),
      command("fork", { entryId: "sibling" }),
      query("get_state"),
      query("get_messages"),
      command("set_session_name", { name: "Fork" }),
      command("new_session", { parentSession: "$ROOT/work/history.jsonl" }),
      query("get_state"),
      command("prompt", { message: "New branch" }),
      settled,
      quiet,
    ],
    { "work/history.jsonl": `${history}\n` },
    [reply([text("New answer")])],
  ),
  await runRpcScenario("memory-replacement", [
    command("steer", { message: "do not transfer" }),
    command("new_session", { parentSession: "" }),
    query("get_state"),
    query("clone"),
    query("get_state"),
    command("set_session_name", { name: "Memory" }),
    quiet,
  ]),
  await runRpcScenario(
    "export",
    [command("export_html", { outputPath: "$ROOT/work/branch.html" }), quiet],
    seed,
  ),
  await runRpcScenario(
    "model-control",
    [
      query("get_available_models"),
      query("get_available_thinking_levels"),
      command("set_model", { provider: "faux", modelId: "faux-2" }, "set2"),
      query("get_state"),
      query("get_available_thinking_levels"),
      command("set_thinking_level", { level: "high" }, "think-high"),
      command("prompt", { message: "Which model?" }, "ask"),
      settled,
      query("get_session_stats"),
      // `xhigh` is unsupported without a thinkingLevelMap entry: the level
      // clamps down to high.
      command("set_thinking_level", { level: "xhigh" }, "clamp"),
      query("get_state"),
      command("cycle_thinking_level", {}, "cycle-think"),
      command("set_thinking_level", { level: "high" }, "think-high-again"),
      // Switching onto the non-reasoning model clamps the level to off and
      // emits the change event inside set_model.
      command("set_model", { provider: "faux", modelId: "faux-1" }, "set1"),
      query("get_state"),
      // Reselection still appends the model_change entry.
      command("set_model", { provider: "faux", modelId: "faux-1" }, "reselect"),
      command("set_model", { provider: "faux", modelId: "missing" }, "miss"),
      command("set_model", { provider: "other", modelId: "faux-1" }, "miss-provider"),
      command("cycle_thinking_level", {}, "cycle-plain"),
      query("get_available_thinking_levels"),
      command("set_thinking_level", { level: "off" }, "unchanged"),
      query("get_state"),
      quiet,
    ],
    {
      ...seed,
      "agent/settings.json": settings({
        defaultThinkingLevel: "low",
        modelThinkingLevels: { "faux/faux-2": "minimal" },
      }),
    },
    [reply([text("faux-2 here")])],
    { models: twoModels },
  ),
  await runRpcScenario(
    "model-cycling",
    [
      // Scoped pool [faux-1, faux-2:high]; the current model is the first
      // entry, so cycling advances to faux-2 with the scoped level.
      command("cycle_model", {}, "scoped-next"),
      query("get_state"),
      command("cycle_model", {}, "scoped-wrap"),
      command("cycle_model", {}, "scoped-high-again"),
      quiet,
    ],
    {
      ...seed,
      "agent/settings.json": settings({ modelThinkingLevels: { "faux/faux-2": "minimal" } }),
    },
    [],
    {
      models: twoModels,
      argv: ["--models", "faux/faux-1,faux/faux-2:high"],
    },
  ),
  await runRpcScenario(
    "model-cycling-edge",
    [
      // Only one scoped entry and the current model is outside it: the
      // missing-current rule still cycles onto the sole entry.
      command("cycle_model", {}, "onto-scope"),
      command("cycle_model", {}, "sole-nowhere"),
      quiet,
    ],
    { ...seed, "agent/settings.json": settings({ defaultThinkingLevel: "high" }) },
    [],
    {
      models: twoModels,
      argv: ["--models", "faux/faux-2:off"],
    },
  ),
  await runRpcScenario(
    "unscoped-cycling",
    [
      command("cycle_model", {}, "unscoped-next"),
      command("cycle_model", {}, "unscoped-wrap"),
      quiet,
    ],
    { ...seed, "agent/settings.json": settings({ defaultThinkingLevel: "low" }) },
    [],
    { models: twoModels },
  ),
  await runRpcScenario(
    "compaction-control",
    [
      command("prompt", { message: "First exchange" }, "one"),
      settled,
      command("prompt", { message: "Second exchange" }, "two"),
      settled,
      command("compact", { customInstructions: "Preserve both answers" }, "compact"),
      query("get_state"),
      // The branch now ends in the compaction entry.
      command("compact", {}, "again"),
      command("set_auto_compaction", { enabled: false }, "auto-off"),
      command("set_auto_retry", { enabled: false }, "retry-off"),
      query("get_state"),
      command("set_auto_compaction", { enabled: true }, "auto-on"),
      command("set_auto_retry", { enabled: true }, "retry-on"),
      quiet,
    ],
    {
      ...seed,
      "agent/settings.json": JSON.stringify({
        compaction: { reserveTokens: 8, keepRecentTokens: 8 },
      }),
    },
    [reply([text("First answer")]), reply([text("Second answer")]), compactionSummary],
  ),
  await runRpcScenario(
    "retry-control",
    [
      command("prompt", { message: "Trigger overload" }, "overload"),
      { send: [], waitFor: { kind: "event", type: "auto_retry_start" } },
      command("abort_retry", {}, "abort-retry"),
      settled,
      query("get_state"),
      // With retries disabled the provider error settles at once.
      command("set_auto_retry", { enabled: false }, "retry-off"),
      command("prompt", { message: "Again" }, "again"),
      settled,
      quiet,
    ],
    {
      ...seed,
      "agent/settings.json": JSON.stringify({ retry: { baseDelayMs: 30000 } }),
    },
    [
      reply([], { stopReason: "error", errorMessage: "529 overloaded_error: Overloaded" }),
      reply([], { stopReason: "error", errorMessage: "529 overloaded_error: Overloaded" }),
    ],
  ),
  await runRpcScenario("responses", [
    {
      send: [
        '{"type":"extension_ui_response","id":"ignored"}',
        '{"type":"get_state","extra":true}\r',
      ],
      waitFor: { kind: "responseSuccess" },
    },
    { send: ['{"type":"get_state","id":""}'], waitFor: { kind: "response", id: "" } },
    { send: ['{"type":"unknown","id":"雪"}'], waitFor: { kind: "responseError", id: "雪" } },
    { send: ["{"], waitFor: { kind: "lines", count: 4 } },
    { send: ['{"type":"unknown"}'], waitFor: { kind: "responseError" } },
    {
      send: ['{"type":"get_state","id":"after"}'],
      waitFor: { kind: "responseSuccess", id: "after" },
    },
    {
      send: ['{"type":"unknown","id":"repeat"}', '{"type":"unknown","id":"repeat"}'],
      waitFor: { kind: "lines", count: 8 },
    },
    quiet,
  ]),
  await runRpcScenario(
    "dispositions",
    [
      command("steer", { message: "/hello world" }),
      command("follow_up", { message: "later" }),
      query("get_state"),
      query("clear_queue"),
      query("get_state"),
      command("prompt", { message: "/hello pi" }),
      settled,
      command("prompt", { message: "offline" }, "failure"),
      settled,
      query("abort"),
      quiet,
    ],
    { "agent/prompts/hello.md": "Hello $1" },
    [reply([text("Hello!")]), reply([], { stopReason: "error", errorMessage: "offline" })],
  ),
  await runRpcScenario(
    "queue-and-bash",
    [
      command("set_steering_mode", { mode: "all" }),
      query("get_state"),
      command("set_follow_up_mode", { mode: "all" }),
      query("get_state"),
      command("set_steering_mode", { mode: "one-at-a-time" }),
      query("get_state"),
      command("bash", { command: "printf excluded", excludeFromContext: true }, "shell"),
      command("bash", { command: "printf included", excludeFromContext: false }, ""),
      {
        send: [JSON.stringify({ type: "bash", command: "printf anonymous" })],
        waitFor: { kind: "responseSuccess" },
      },
      query("get_messages"),
      command("prompt", {
        message: "Check context.",
        images: [{ type: "image", mimeType: "image/png", data: PNG_1X1 }],
      }),
      settled,
      query("abort_bash"),
      quiet,
    ],
    {},
    [reply([text("Checked.")])],
  ),
  await runRpcScenario("memory", [...queries, quiet]),
  await runRpcScenario(
    "persistent",
    [
      ...queries,
      query("get_last_assistant_text"),
      query("get_entries", "sibling"),
      query("get_entries", "name"),
      query("get_entries", "missing"),
      quiet,
    ],
    {
      "work/history.jsonl": `${history}\n`,
      "agent/prompts/query.md": "---\ndescription: Query template\n---\nTemplate.",
      "agent/skills/sample/SKILL.md": "---\nname: sample\ndescription: Sample skill\n---\nSample.",
      "agent/settings.json": JSON.stringify({
        steeringMode: "all",
        followUpMode: "all",
        compaction: { enabled: false },
      }),
    },
  ),
]);

const sessionCases: Case[] = [];
for (const scenario of scenarios()) {
  sessionCases.push(await runScenario(scenario));
}
writeVectors("vectors/harness/args.json", argsCases());
writeVectors("vectors/harness/session.json", renumberSessionIds(sessionCases));
const compactionCases: Case[] = [];
for (const scenario of compactionScenarios()) {
  compactionCases.push(await runScenario(scenario));
}
writeVectors("vectors/harness/compaction-session.json", renumberSessionIds(compactionCases));
const reloadCases: Case[] = [];
for (const scenario of reloadScenarios()) {
  reloadCases.push(await runScenario(scenario));
}
writeVectors("vectors/harness/reload.json", renumberSessionIds(reloadCases));
const printCases: Case[] = [];
for (const scenario of cliScenarios()) {
  printCases.push(await runCliScenario(scenario));
}
writeVectors("vectors/harness/print.json", printCases);
const jsonCases: Case[] = [];
for (const scenario of jsonScenarios()) {
  jsonCases.push(await runCliScenario(scenario));
}
writeVectors("vectors/harness/json.json", jsonCases);
const printConfigCases: Case[] = [];
for (const scenario of configScenarios()) {
  printConfigCases.push(await runCliScenario(scenario));
}
writeVectors("vectors/harness/print-config.json", printConfigCases);
const printResourceCases: Case[] = [];
for (const scenario of resourceScenarios()) {
  printResourceCases.push(await runCliScenario(scenario));
}
writeVectors("vectors/harness/print-resources.json", printResourceCases);
const compactionPrintCases: Case[] = [];
for (const scenario of compactionCliScenarios()) {
  compactionPrintCases.push(await runCliScenario(scenario));
}
writeVectors("vectors/harness/compaction-print.json", compactionPrintCases);
writeVectors("vectors/harness/interop.json", await interopCases());
