/**
 * `generate-google-interactions.ts` — request-shape vectors for the Google Interactions adapter.
 * Each case drives the published dist `stream`/`streamSimple` with a custom fetch that records the
 * outgoing method, URL, ordered headers object and exact JSON bytes, then answers one minimal
 * completed interaction.
 *
 * Headers are read from the plain object the adapter passes to fetch, before `Headers`
 * normalization, so `providerHeadersToRecord`'s casing, suppression and insertion order are part of
 * the vector.
 */
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { normalizeContext } from "@earendil-works/pi-ai";
import type { Context } from "@earendil-works/pi-ai";

const piAiDir = dirname(dirname(fileURLToPath(import.meta.resolve("@earendil-works/pi-ai"))));
type StreamFn = (
  model: unknown,
  context: unknown,
  options: Record<string, unknown>,
) => { result: () => Promise<unknown> };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isStreamModule(value: unknown): value is { stream: StreamFn; streamSimple: StreamFn } {
  return (
    typeof value === "object" &&
    value !== null &&
    "stream" in value &&
    typeof value.stream === "function" &&
    "streamSimple" in value &&
    typeof value.streamSimple === "function"
  );
}

const interactionsModule: unknown = await import(
  pathToFileURL(join(piAiDir, "dist/api/google-interactions.js")).href
);
if (!isStreamModule(interactionsModule)) {
  throw new Error("google-interactions dist module has no stream export");
}
const streamInteractions = interactionsModule.stream;
const streamInteractionsSimple = interactionsModule.streamSimple;
const ultraModelsModule: unknown = await import(
  pathToFileURL(join(piAiDir, "dist/providers/google-ai-ultra.models.js")).href
);
if (
  typeof ultraModelsModule !== "object" ||
  ultraModelsModule === null ||
  !("GOOGLE_AI_ULTRA_MODELS" in ultraModelsModule)
) {
  throw new Error("google-ai-ultra dist module has no model catalog");
}
const catalog: unknown = ultraModelsModule.GOOGLE_AI_ULTRA_MODELS;
if (!isRecord(catalog) || !isRecord(catalog["gemini-4-hydrogen"])) {
  throw new Error("gemini-4-hydrogen missing from the Ultra catalog");
}
const MODEL = catalog["gemini-4-hydrogen"];

const COMPLETED = [
  "event: interaction.completed",
  'data: {"event_type":"interaction.completed","interaction":{"status":"completed"}}',
  "",
  "",
].join("\n");

type CapturedRequest = {
  url: string;
  method: string;
  headers: Record<string, string>;
  headerOrder: string[];
  body: string;
};

function captureFetch(recorded: CapturedRequest[]): typeof globalThis.fetch {
  return async (url: string | URL | Request, init?: RequestInit) => {
    const headers: Record<string, string> = {};
    const headerOrder: string[] = [];
    const input = init?.headers;
    if (input !== undefined && !(input instanceof Headers) && !Array.isArray(input)) {
      for (const [key, value] of Object.entries(input)) {
        if (value !== undefined) {
          headers[key] = value;
          headerOrder.push(key);
        }
      }
    } else {
      for (const [key, value] of new Headers(input)) {
        headers[key] = value;
        headerOrder.push(key);
      }
    }
    recorded.push({
      url: url instanceof URL ? url.href : typeof url === "string" ? url : url.url,
      method: init?.method ?? "POST",
      headers,
      headerOrder,
      body: typeof init?.body === "string" ? init.body : await new Response(init?.body).text(),
    });
    return new Response(COMPLETED, {
      status: 200,
      headers: { "content-type": "text/event-stream" },
    });
  };
}

const BASE_OPTIONS: Record<string, unknown> = {
  headers: { Authorization: "Bearer interactions-test-token" },
  identity: { userAgent: { custom: "parity-agent/1.0" } },
  maxRetries: 0,
};

const user = (text: string) => ({ role: "user", content: text, timestamp: 0 });
const ctx = (messages: unknown[], systemPrompt?: string, tools?: unknown[]) => ({
  systemPrompt,
  messages,
  tools: tools ?? [],
});
const tool = (name: string) => ({
  name,
  description: `${name} tool`,
  parameters: {
    type: "object",
    properties: { path: { type: "string" }, limit: { type: "number", minimum: 1 } },
    required: ["path"],
  },
});
const usageZero = {
  input: 0,
  output: 0,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 0,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};
const assistant = (
  content: unknown[],
  source: Record<string, unknown> = {},
  extra: Record<string, unknown> = {},
) => ({
  role: "assistant",
  content,
  api: "google-interactions",
  provider: "google-ai-ultra",
  model: "gemini-4-hydrogen",
  usage: usageZero,
  stopReason: "stop",
  timestamp: 0,
  ...source,
  ...extra,
});
const toolResult = (content: unknown[], isError = false) => ({
  role: "toolResult",
  toolCallId: "call_1",
  toolName: "read_file",
  content,
  isError,
  timestamp: 0,
});

type PayloadPatch = { set?: Record<string, unknown>; delete?: string[] };
type TestCase = {
  name: string;
  simple?: boolean;
  model: unknown;
  context: unknown;
  options: Record<string, unknown>;
  payloadPatch?: PayloadPatch;
  payloadUndefined?: boolean;
  payloadNull?: boolean;
};

const signedThought = {
  type: "thinking",
  thinking: "Read the file first.",
  thinkingSignature: "c2ln",
};
const signedCall = {
  type: "toolCall",
  id: "call_1",
  name: "read_file",
  arguments: { path: "a.py" },
};

const CASES: TestCase[] = [
  {
    name: "basic-text",
    model: MODEL,
    context: ctx([user("Hi")]),
    options: BASE_OPTIONS,
  },
  {
    name: "system-tools-generation",
    model: MODEL,
    context: ctx([user("Hi")], "Be brief.", [tool("read_file")]),
    options: {
      ...BASE_OPTIONS,
      thinkingLevel: "high",
      toolChoice: "any",
      maxTokens: 55,
      temperature: 0.5,
      samplingParams: { topP: 0.2 },
    },
  },
  {
    name: "simple-reasoning-minimal-clamps-low",
    simple: true,
    model: MODEL,
    context: ctx([user("Hi")], "Be brief.", [tool("read_file")]),
    options: { ...BASE_OPTIONS, reasoning: "minimal", temperature: 0.5 },
  },
  {
    name: "simple-reasoning-absent-clamps-low",
    simple: true,
    model: MODEL,
    context: ctx([user("Hi")]),
    options: { ...BASE_OPTIONS, reasoning: undefined },
  },
  {
    name: "tool-choice-none",
    model: MODEL,
    context: ctx([user("Hi")], "system", [tool("read_file")]),
    options: { ...BASE_OPTIONS, toolChoice: "none" },
  },
  {
    name: "tool-choice-without-tools",
    model: MODEL,
    context: ctx([user("Hi")]),
    options: { ...BASE_OPTIONS, toolChoice: "any" },
  },
  {
    name: "signed-thought-replay",
    model: MODEL,
    context: ctx([
      user("Read a.py"),
      assistant([signedThought, signedCall], {}, { stopReason: "toolUse" }),
      toolResult([{ type: "text", text: "x = 1" }]),
    ]),
    options: BASE_OPTIONS,
  },
  {
    name: "foreign-model-skip-sentinel",
    model: MODEL,
    context: ctx([
      user("Read a.py"),
      assistant([signedThought, signedCall], {
        api: "anthropic-messages",
        provider: "anthropic",
        model: "claude-opus-5-5",
      }),
      toolResult([{ type: "text", text: "x = 1" }]),
    ]),
    options: BASE_OPTIONS,
  },
  {
    name: "image-and-error-tool-result",
    model: MODEL,
    context: ctx([
      user("look"),
      assistant([signedThought, signedCall], {}, { stopReason: "toolUse" }),
      toolResult(
        [
          { type: "text", text: "see" },
          { type: "image", data: "aGVsbG8=", mimeType: "image/png" },
        ],
        true,
      ),
    ]),
    options: BASE_OPTIONS,
  },
  {
    name: "user-image-input",
    model: MODEL,
    context: ctx([
      {
        role: "user",
        content: [
          { type: "text", text: "what is this" },
          { type: "image", data: "aGVsbG8=", mimeType: "image/png" },
        ],
        timestamp: 0,
      },
    ]),
    options: BASE_OPTIONS,
  },
  {
    name: "assistant-text-coalesces",
    model: MODEL,
    context: ctx([
      user("hi"),
      assistant([
        { type: "text", text: "first" },
        { type: "text", text: "" },
        { type: "text", text: "second" },
        { type: "thinking", thinking: "unsigned thought" },
        { type: "text", text: "third" },
      ]),
    ]),
    options: BASE_OPTIONS,
  },
  {
    name: "empty-user-content-skips-step",
    model: MODEL,
    context: ctx([{ role: "user", content: [], timestamp: 0 }, user("after")]),
    options: BASE_OPTIONS,
  },
  {
    name: "onPayload-patch",
    model: MODEL,
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
    payloadPatch: { set: { "x-ovo-probe": "interactions", store: true }, delete: ["stream"] },
  },
  {
    name: "onPayload-undefined",
    model: MODEL,
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
    payloadUndefined: true,
  },
  {
    name: "onPayload-null",
    model: MODEL,
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
    payloadNull: true,
  },
  {
    name: "custom-base-url-trailing-slashes",
    model: { ...MODEL, baseUrl: "https://proxy.example.com/v1beta////" },
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
  },
  {
    name: "header-order-and-null-suppression",
    model: MODEL,
    context: ctx([user("hello")]),
    options: {
      ...BASE_OPTIONS,
      headers: {
        Authorization: "Bearer interactions-test-token",
        "x-first": "one",
        "user-agent": "override-agent/2.0",
        accept: null,
        "X-Last": "two",
        "2": "two",
        "1": "one",
        "10": "ten",
      },
    },
  },
  {
    name: "authorization-null-still-counts-as-configured",
    model: MODEL,
    context: ctx([user("hello")]),
    options: { ...BASE_OPTIONS, headers: { authorization: null } },
  },
  {
    name: "missing-authorization",
    model: MODEL,
    context: ctx([user("hello")]),
    options: { ...BASE_OPTIONS, headers: {} },
  },
];

const results: Array<Record<string, unknown>> = [];
for (const testCase of CASES) {
  const recorded: CapturedRequest[] = [];
  let failure: string | undefined;
  const patch = testCase.payloadPatch;
  const onPayload = patch
    ? (params: Record<string, unknown>) => {
        const drop = new Set(patch.delete);
        const next = Object.fromEntries(Object.entries(params).filter(([key]) => !drop.has(key)));
        Object.assign(next, patch.set ?? {});
        return next;
      }
    : testCase.payloadUndefined === true
      ? () => undefined
      : testCase.payloadNull === true
        ? () => null
        : undefined;
  try {
    const run = testCase.simple === true ? streamInteractionsSimple : streamInteractions;
    // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- case contexts are handwritten Context literals
    const stream = run(testCase.model, normalizeContext(testCase.context as Context), {
      ...testCase.options,
      fetch: captureFetch(recorded),
      ...(onPayload ? { onPayload } : {}),
    });
    // oxlint-disable-next-line no-await-in-loop -- sequential by design
    const message = await stream.result();
    if (typeof message === "object" && message !== null && "errorMessage" in message) {
      failure = String(message.errorMessage);
    }
  } catch (error) {
    failure = error instanceof Error ? error.message : String(error);
  }
  results.push({
    name: testCase.name,
    ...(testCase.simple === true ? { simple: true } : {}),
    model: testCase.model,
    context: testCase.context,
    options: testCase.options,
    ...(patch === undefined ? {} : { payloadPatch: patch }),
    ...(testCase.payloadUndefined === true ? { payloadUndefined: true } : {}),
    ...(testCase.payloadNull === true ? { payloadNull: true } : {}),
    request: recorded[0] ?? { error: failure ?? "no request was sent" },
  });
}

const document = {
  generator: {
    script: "scripts/parity/generate-google-interactions.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  },
  cases: results,
};
writeFileSync(
  "vectors/ai/google-interactions-request.json",
  `${JSON.stringify(document, null, "\t")}\n`,
);
console.log(`vectors/ai/google-interactions-request.json: ${results.length} cases`);
