/**
 * `generate-google.ts` — vectors for `google-generative-ai`'s request shape. Each case drives the
 * real dist `stream`/`streamSimple` with a custom `fetch` that records the outgoing request
 * (method/url/headers/body) and answers with a minimal valid SSE payload.
 *
 * The `@google/genai` SDK's `x-goog-api-client` header embeds the Node version, and pi's default
 * `user-agent` embeds host platform and Node version, so both are stripped (an `sdk-headers`
 * divergence class in parity.json). The adapter-specific `thinking`/`toolChoice` options are
 * exercised through `stream`; `streamSimple` cases are marked.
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

const googleModule: unknown = await import(
  pathToFileURL(join(piAiDir, "dist/api/google-generative-ai.js")).href
);
if (!isStreamModule(googleModule)) {
  throw new Error("google-generative-ai dist module has no stream export");
}
const streamGoogle = googleModule.stream;
const streamGoogleSimple = googleModule.streamSimple;

const SSE = [
  'data: {"candidates":[{"content":{"parts":[{"text":"hi"}],"role":"model"},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":1,"totalTokenCount":6}}',
  "",
  "",
].join("\r\n");

type CapturedRequest = {
  url: string;
  method: string;
  headers: Record<string, string>;
  body: string;
};

function captureFetch(recorded: CapturedRequest[]): typeof globalThis.fetch {
  return async (url: string | URL | Request, init?: RequestInit) => {
    const headers: Record<string, string> = {};
    for (const [key, value] of new Headers(init?.headers)) {
      // `x-goog-api-client` embeds the Node version; pi's default `user-agent` embeds the host
      // platform and Node version. Freezing either would make the vectors machine-dependent.
      if (!(key === "x-goog-api-client") && !(key === "user-agent" && value.startsWith("pi/"))) {
        headers[key] = value;
      }
    }
    recorded.push({
      url: url instanceof URL ? url.href : typeof url === "string" ? url : url.url,
      method: init?.method ?? "POST",
      headers,
      body: typeof init?.body === "string" ? init.body : await new Response(init?.body).text(),
    });
    return new Response(SSE, { status: 200, headers: { "content-type": "text/event-stream" } });
  };
}

const BUDGET_MODEL = {
  id: "gemini-2.5-flash",
  name: "Flash",
  api: "google-generative-ai",
  provider: "google",
  baseUrl: "https://generativelanguage.googleapis.com",
  input: ["text", "image"],
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  reasoning: true,
  contextWindow: 1_000_000,
  maxTokens: 65_536,
};
const LEVEL_MODEL = { ...BUDGET_MODEL, id: "gemini-3-pro-preview", name: "Pro" };

const BASE_OPTIONS = {
  apiKey: "google-test-key",
  env: {},
  headers: {},
  identity: null,
  sessionId: null,
  signal: null,
  maxRetries: 0,
};

const user = (text: string) => ({ role: "user", content: text, timestamp: 0 });
const ctx = (messages: unknown[], systemPrompt?: string, tools?: unknown[]) => ({
  systemPrompt,
  messages,
  tools: tools ?? [],
});
const tool = (name: string, constrainedSampling?: unknown, parameters?: unknown) => ({
  name,
  description: `${name} tool`,
  parameters: parameters ?? {
    type: "object",
    properties: { path: { type: "string" }, limit: { type: "number", minimum: 1 } },
    required: ["path"],
  },
  ...(constrainedSampling === undefined ? {} : { constrainedSampling }),
});
const usageZero = {
  input: 0,
  output: 0,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 0,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};
const assistant = (content: unknown[], extra: Record<string, unknown> = {}) => ({
  role: "assistant",
  content,
  api: "google-generative-ai",
  provider: "google",
  model: "gemini-2.5-flash",
  usage: usageZero,
  stopReason: "stop",
  timestamp: 0,
  ...extra,
});
const toolResult = (name: string, content: unknown[]) => ({
  role: "toolResult",
  toolCallId: "read_1_1",
  toolName: name,
  content,
  isError: false,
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
};

const CASES: TestCase[] = [
  {
    name: "basic-text",
    model: BUDGET_MODEL,
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
  },
  {
    name: "system-instruction",
    model: BUDGET_MODEL,
    context: ctx([user("hello")], "You are helpful."),
    options: BASE_OPTIONS,
  },
  {
    name: "sampling-params",
    model: BUDGET_MODEL,
    context: ctx([user("hello")]),
    options: { ...BASE_OPTIONS, temperature: 0.3, maxTokens: 55 },
  },
  {
    name: "thinking-budget",
    model: BUDGET_MODEL,
    context: ctx([user("think")]),
    options: { ...BASE_OPTIONS, thinking: { enabled: true, budgetTokens: 2048 } },
  },
  {
    name: "thinking-disabled-budget-model",
    model: BUDGET_MODEL,
    context: ctx([user("no thinking")]),
    options: { ...BASE_OPTIONS, thinking: { enabled: false } },
  },
  {
    name: "thinking-level",
    model: LEVEL_MODEL,
    context: ctx([user("think")]),
    options: { ...BASE_OPTIONS, thinking: { enabled: true, level: "HIGH" } },
  },
  {
    name: "thinking-disabled-level-model",
    model: LEVEL_MODEL,
    context: ctx([user("no thinking")]),
    options: { ...BASE_OPTIONS, thinking: { enabled: false } },
  },
  {
    name: "simple-reasoning-low",
    simple: true,
    model: BUDGET_MODEL,
    context: ctx([user("simple")]),
    options: { ...BASE_OPTIONS, reasoning: "low" },
  },
  {
    name: "simple-reasoning-xhigh-level-model",
    simple: true,
    model: LEVEL_MODEL,
    context: ctx([user("simple")]),
    options: { ...BASE_OPTIONS, reasoning: "xhigh" },
  },
  {
    name: "simple-no-reasoning",
    simple: true,
    model: BUDGET_MODEL,
    context: ctx([user("simple")]),
    options: BASE_OPTIONS,
  },
  {
    name: "tools-basic",
    model: BUDGET_MODEL,
    context: ctx([user("read it")], "system", [tool("read")]),
    options: BASE_OPTIONS,
  },
  {
    name: "tools-strict-gemini3",
    model: LEVEL_MODEL,
    context: ctx([user("read it")], "system", [
      tool("read", { type: "json_schema", strict: "prefer" }),
    ]),
    options: BASE_OPTIONS,
  },
  {
    name: "tool-choice-none",
    model: BUDGET_MODEL,
    context: ctx([user("hi")], "system", [tool("read")]),
    options: { ...BASE_OPTIONS, toolChoice: "none" },
  },
  {
    name: "tool-choice-any",
    model: BUDGET_MODEL,
    context: ctx([user("hi")], "system", [tool("read")]),
    options: { ...BASE_OPTIONS, toolChoice: "any" },
  },
  {
    name: "const-schema-rewriting",
    model: BUDGET_MODEL,
    context: ctx([user("hi")], "system", [
      tool("read", undefined, {
        type: "object",
        properties: {
          mode: { const: "fast" },
          nested: { type: "object", properties: { level: { const: 3 } } },
        },
      }),
    ]),
    options: BASE_OPTIONS,
  },
  {
    name: "image-input",
    model: BUDGET_MODEL,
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
    name: "multi-turn-thought-signatures",
    model: BUDGET_MODEL,
    context: ctx([
      user("think"),
      assistant([
        { type: "thinking", thinking: "hmm", thinkingSignature: "c2ln" },
        { type: "text", text: "answer", textSignature: "dGV4dA" },
      ]),
      user("again"),
    ]),
    options: BASE_OPTIONS,
  },
  {
    name: "foreign-provider-signature-drop",
    model: BUDGET_MODEL,
    context: ctx([
      user("think"),
      assistant([{ type: "thinking", thinking: "hmm", thinkingSignature: "!!not base64url!!" }], {
        provider: "anthropic",
        model: "claude-test",
        api: "anthropic-messages",
      }),
      user("again"),
    ]),
    options: BASE_OPTIONS,
  },
  {
    name: "tool-call-roundtrip",
    model: BUDGET_MODEL,
    context: ctx(
      [
        user("read it"),
        assistant(
          [{ type: "toolCall", id: "read_1_1", name: "read", arguments: { path: "a.txt" } }],
          { stopReason: "toolUse" },
        ),
        toolResult("read", [{ type: "text", text: "contents" }]),
      ],
      "system",
      [tool("read")],
    ),
    options: BASE_OPTIONS,
  },
  {
    name: "image-tool-result-gemini2",
    model: BUDGET_MODEL,
    context: ctx(
      [
        user("look"),
        assistant([{ type: "toolCall", id: "read_1_1", name: "read", arguments: {} }], {
          stopReason: "toolUse",
        }),
        toolResult("read", [
          { type: "text", text: "see" },
          { type: "image", data: "aGVsbG8=", mimeType: "image/png" },
        ]),
      ],
      "system",
      [tool("read")],
    ),
    options: BASE_OPTIONS,
  },
  {
    name: "image-tool-result-gemini3",
    model: LEVEL_MODEL,
    context: ctx(
      [
        user("look"),
        assistant([{ type: "toolCall", id: "read_1_1", name: "read", arguments: {} }], {
          stopReason: "toolUse",
          model: "gemini-3-pro-preview",
        }),
        toolResult("read", [
          { type: "text", text: "see" },
          { type: "image", data: "aGVsbG8=", mimeType: "image/png" },
        ]),
      ],
      "system",
      [tool("read")],
    ),
    options: BASE_OPTIONS,
  },
  {
    name: "non-ascii-model-prefix",
    simple: true,
    model: { ...LEVEL_MODEL, id: "é-gemini-3-flash-custom" },
    context: ctx([user("simple")]),
    options: { ...BASE_OPTIONS, reasoning: "high" },
  },
  {
    name: "onPayload-merge",
    model: BUDGET_MODEL,
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
    payloadPatch: { set: { "x-ovo-probe": "google" }, delete: [] },
  },
  {
    name: "onPayload-contents-string",
    model: BUDGET_MODEL,
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
    payloadPatch: { set: { contents: "replacement" }, delete: [] },
  },
  {
    name: "onPayload-null-config-fields",
    model: BUDGET_MODEL,
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
    payloadPatch: {
      set: { config: { systemInstruction: null, temperature: null, toolConfig: null } },
      delete: [],
    },
  },
  {
    name: "onPayload-null-part-fields",
    model: BUDGET_MODEL,
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
    payloadPatch: {
      set: {
        contents: [
          {
            role: null,
            parts: [
              { text: "part", thoughtSignature: null, videoMetadata: null },
              { functionCall: { args: { q: "weather" }, id: null, name: "lookup" } },
              {
                functionResponse: {
                  id: null,
                  name: "lookup",
                  parts: [
                    {
                      inlineData: { data: "AA==", mimeType: "image/png" },
                      mediaResolution: null,
                      videoMetadata: null,
                    },
                  ],
                  response: { output: "sunny" },
                  scheduling: null,
                },
              },
            ],
          },
        ],
      },
      delete: [],
    },
  },
  {
    name: "onPayload-null-rejected-function-call-field",
    model: BUDGET_MODEL,
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
    payloadPatch: {
      set: {
        contents: [
          {
            role: "user",
            parts: [{ functionCall: { args: {}, name: "lookup", willContinue: null } }],
          },
        ],
      },
      delete: [],
    },
  },
  {
    name: "onPayload-null-config",
    model: BUDGET_MODEL,
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
    payloadPatch: { set: { config: null }, delete: [] },
  },
  {
    name: "onPayload-undefined",
    model: BUDGET_MODEL,
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
    payloadUndefined: true,
  },
  {
    name: "custom-base-url",
    model: { ...BUDGET_MODEL, baseUrl: "https://proxy.example.com/v1beta" },
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
  },
  {
    name: "user-agent-override",
    model: BUDGET_MODEL,
    context: ctx([user("hello")]),
    options: { ...BASE_OPTIONS, headers: { "user-agent": "custom-agent/1.0" } },
  },
];

const results: Array<Record<string, unknown>> = [];
for (const testCase of CASES) {
  const recorded: CapturedRequest[] = [];
  let failure: string | undefined;
  const fetch = captureFetch(recorded);
  const origFetch = globalThis.fetch;
  globalThis.fetch = fetch;
  const patch = testCase.payloadPatch;
  try {
    const run = testCase.simple === true ? streamGoogleSimple : streamGoogle;
    const onPayload = patch
      ? (params: Record<string, unknown>) => {
          const drop = new Set(patch.delete);
          const next = Object.fromEntries(Object.entries(params).filter(([key]) => !drop.has(key)));
          Object.assign(next, patch.set ?? {});
          return next;
        }
      : testCase.payloadUndefined === true
        ? () => undefined
        : undefined;
    // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- case contexts are handwritten Context literals
    const stream = run(testCase.model, normalizeContext(testCase.context as Context), {
      ...testCase.options,
      fetch,
      ...(onPayload ? { onPayload } : {}),
    });
    // oxlint-disable-next-line no-await-in-loop -- sequential by design (global fetch swap)
    const message = await stream.result();
    if (typeof message === "object" && message !== null && "errorMessage" in message) {
      failure = String(message.errorMessage);
    }
  } catch (error) {
    failure = error instanceof Error ? error.message : String(error);
  } finally {
    globalThis.fetch = origFetch;
  }
  results.push({
    name: testCase.name,
    ...(testCase.simple === true ? { simple: true } : {}),
    model: testCase.model,
    context: testCase.context,
    options: testCase.options,
    ...(patch === undefined ? {} : { payloadPatch: patch }),
    ...(testCase.payloadUndefined === true ? { payloadUndefined: true } : {}),
    request: recorded[0] ?? { error: failure ?? "no request was sent" },
  });
}
const generator = {
  script: "scripts/parity/generate-google.ts",
  node: process.version,
  upstream: "@earendil-works/pi-ai@1.10.0",
};
writeFileSync(
  join(import.meta.dirname, "../../vectors/ai/google-request.json"),
  `${JSON.stringify({ generator, cases: results }, null, "\t")}\n`,
);
console.log(`wrote ${results.length} cases`);
