/**
 * `generate-mistral.ts` — vectors for `mistral-conversations`' request shape. Each case drives the
 * real dist `stream`/`streamSimple` with a recording `fetch` that answers a minimal valid stream.
 * The recorded pre-hook payload proves the object `onPayload` sees; the recorded request proves
 * method, url, headers and the exact bytes after `onPayload` and the wire rename pass. pi's default
 * `user-agent` embeds host platform and Node version, so it is stripped unless a case overrides it
 * (the `sdk-headers` divergence class in parity.json).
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

const mistralModule: unknown = await import(
  pathToFileURL(join(piAiDir, "dist/api/mistral-conversations.js")).href
);
if (!isStreamModule(mistralModule)) {
  throw new Error("mistral-conversations dist module has no stream export");
}

const SSE = [
  'data: {"id":"m1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
  "",
  "data: [DONE]",
  "",
  "",
].join("\n");

type CapturedRequest = {
  method: string;
  url: string;
  headers: Record<string, string>;
  body: string;
};

function captureFetch(recorded: CapturedRequest[]): typeof globalThis.fetch {
  return async (url: string | URL | Request, init?: RequestInit) => {
    const headers: Record<string, string> = {};
    for (const [key, value] of new Headers(init?.headers)) {
      // pi's default user-agent embeds the host platform and Node version. Freezing it would
      // make the vectors machine-dependent; explicit overrides do not start with `pi/` and stay.
      if (!(key === "user-agent" && value.startsWith("pi/"))) {
        headers[key] = value;
      }
    }
    recorded.push({
      method: init?.method ?? "GET",
      url: url instanceof URL ? url.href : typeof url === "string" ? url : url.url,
      headers,
      body: typeof init?.body === "string" ? init.body : await new Response(init?.body).text(),
    });
    return new Response(SSE, { status: 200, headers: { "content-type": "text/event-stream" } });
  };
}

type Json = Record<string, unknown>;

const model = (overrides: Json = {}): Json => ({
  id: "mistral-large-4",
  name: "Mistral Large 4",
  api: "mistral-conversations",
  provider: "mistral",
  baseUrl: "https://api.mistral.ai",
  input: ["text", "image"],
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  reasoning: false,
  contextWindow: 128_000,
  maxTokens: 4096,
  ...overrides,
});
const reasoningModel = (overrides: Json = {}) => model({ reasoning: true, ...overrides });

const options = (extra: Json = {}): Json => ({ apiKey: "sk-test", maxRetries: 0, ...extra });

const USAGE = {
  input: 0,
  output: 0,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 0,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};
const user = (content: unknown) => ({ role: "user", content, timestamp: 0 });
const system = (content: string, extra: Json = {}) => ({
  role: "system",
  content,
  timestamp: 0,
  ...extra,
});
const assistant = (content: unknown[], extra: Json = {}) => ({
  role: "assistant",
  content,
  api: "mistral-conversations",
  provider: "mistral",
  model: "mistral-large-4",
  usage: USAGE,
  stopReason: content.some(
    (block) =>
      typeof block === "object" && block !== null && "type" in block && block.type === "toolCall",
  )
    ? "toolUse"
    : "stop",
  timestamp: 0,
  ...extra,
});
const foreignAssistant = (content: unknown[]) =>
  assistant(content, {
    api: "openai-responses",
    provider: "openai",
    model: "gpt-5",
  });
const toolResult = (toolCallId: string, content: unknown[], extra: Json = {}) => ({
  role: "toolResult",
  toolCallId,
  toolName: "read",
  content,
  isError: false,
  timestamp: 0,
  ...extra,
});
const text = (value: string) => ({ type: "text", text: value });
const image = { type: "image", data: "aGk=", mimeType: "image/png" };
const thinking = (value: string) => ({ type: "thinking", thinking: value });
const call = (id: string, name = "read", args?: Json) => ({
  type: "toolCall",
  id,
  name,
  arguments: args ?? { path: "a" },
});
const ctx = (messages: unknown[], systemPrompt?: string, tools?: unknown[]) => ({
  ...(systemPrompt === undefined ? {} : { systemPrompt }),
  messages,
  ...(tools === undefined ? {} : { tools }),
});

const tool = (name = "read", constrainedSampling?: unknown, parameters?: Json) => ({
  name,
  description: `${name} tool`,
  parameters: parameters ?? {
    type: "object",
    properties: { path: { type: "string" }, limit: { type: "number" } },
    required: ["path"],
  },
  ...(constrainedSampling === undefined ? {} : { constrainedSampling }),
});

type PayloadPatch = { set?: Record<string, unknown>; delete?: string[] };
type Case = {
  name: string;
  model: Json;
  context: unknown;
  options: Json;
  simple?: boolean;
  payloadPatch?: PayloadPatch;
  payloadUndefined?: boolean;
  payloadReplacement?: unknown;
};

const BASIC: Case[] = [
  {
    name: "basic-text",
    model: model(),
    context: ctx([user("hello")]),
    options: options(),
  },
  {
    name: "sampling-no-generic-spread",
    model: model({
      samplingParams: { top_p: 0.4, seed: 11 },
      samplingParamsByThinkingLevel: { high: { top_p: 0.2 } },
    }),
    context: ctx([user("hello")]),
    options: options({
      temperature: 0,
      maxTokens: 0,
      samplingParams: { top_p: 0.9, frequency_penalty: 0.5, seed: 12 },
    }),
  },
  {
    name: "base-url-trailing-slashes",
    model: model({ baseUrl: "https://mistral.example.com/base////" }),
    context: ctx([user("hello")]),
    options: options(),
  },
  {
    name: "custom-user-agent",
    model: model(),
    context: ctx([user("hello")]),
    options: options({ identity: { userAgent: { custom: "mistral-probe/1" } } }),
  },
];

const SYSTEM_AND_MESSAGES: Case[] = [
  {
    name: "system-collapsed-by-default",
    model: model(),
    context: ctx(
      [
        system("first", { sections: { one: "1", two: "2" } }),
        user("q"),
        system("later", { sections: { two: null, three: "3" } }),
        user("next"),
      ],
      "base",
    ),
    options: options(),
  },
  {
    name: "system-mid-conversation",
    model: model({ compat: { supportsMidConvoSystemMessages: true } }),
    context: ctx(
      [
        system("first", { sections: { one: "1", two: "2" } }),
        user("q"),
        system("later", { sections: { two: null, three: "3" } }),
        user("next"),
      ],
      "base",
    ),
    options: options(),
  },
  {
    name: "multimodal-user-and-tool-result",
    model: model(),
    context: ctx([
      user([text("what is this"), image]),
      assistant([call("callimage1")]),
      toolResult("callimage1", [text("seen"), image]),
    ]),
    options: options(),
  },
  {
    name: "user-image-text-only-model",
    model: model({ input: ["text"] }),
    context: ctx([user([image]), user([text("look"), image])]),
    options: options(),
  },
  {
    name: "tool-result-images-text-only-model",
    model: model({ input: ["text"] }),
    context: ctx([user("q"), assistant([call("c1")]), toolResult("c1", [text("see"), image])]),
    options: options(),
  },
  {
    name: "assistant-thinking-and-indexed-calls",
    model: reasoningModel(),
    context: ctx([
      user("q"),
      assistant([
        thinking("why"),
        thinking("   "),
        text("answer"),
        call("c1", "read", { path: "a", imageUrl: "unchanged", toolCallId: "unchanged" }),
        call("c2", "read", {}),
      ]),
      toolResult("c1", [text("one")]),
      toolResult("c2", [], { isError: true }),
      user("next"),
    ]),
    options: options(),
  },
  {
    name: "tool-error-captions",
    model: model(),
    context: ctx([
      user("q"),
      assistant([call("c1"), call("c2"), call("c3"), call("c4")]),
      toolResult("c1", []),
      toolResult("c2", [], { isError: true }),
      toolResult("c3", [image], { isError: true }),
      toolResult("c4", [text("failed"), image], { isError: true }),
    ]),
    options: options(),
  },
  {
    name: "orphan-tool-call-synthetic-error",
    model: model(),
    context: ctx([user("q"), assistant([call("orphan12")]), user("next")]),
    options: options(),
  },
  {
    name: "unicode-text",
    model: model(),
    context: ctx([
      system("系统 ✓"),
      user("héllo 😀 \u2028 end"),
      assistant([thinking("思考"), text("答")]),
      user("ok"),
    ]),
    options: options(),
  },
];

const TOOL_IDS: Case[] = [
  {
    name: "foreign-tool-call-id-collisions",
    model: model(),
    context: ctx([
      user("q"),
      foreignAssistant([call("abc123def"), call("abc123def!!!"), call("call-|_😀xx"), call("---")]),
      toolResult("abc123def", [text("preserved")]),
      toolResult("abc123def!!!", [text("collision")]),
      toolResult("call-|_😀xx", [text("hashed")]),
      toolResult("---", [text("empty-cleaned")]),
    ]),
    options: options(),
  },
  {
    name: "same-model-tool-ids-not-normalized",
    model: model(),
    context: ctx([
      user("q"),
      assistant([call("abc123def!!!")]),
      toolResult("abc123def!!!", [text("unchanged")]),
    ]),
    options: options(),
  },
];

const STRICT_SCHEMA: Case[] = [
  {
    name: "tools-default-strict-false",
    model: model(),
    context: ctx([user("read")], "system", [tool("read"), tool("grep")]),
    options: options(),
  },
  {
    name: "tools-strict-prefer-supported",
    model: model({ compat: { supportsStrictMode: true } }),
    context: ctx([user("read")], "system", [
      tool("read", { type: "json_schema", strict: "prefer" }),
    ]),
    options: options(),
  },
  {
    name: "tools-strict-prefer-unsupported-schema",
    model: model({ compat: { supportsStrictMode: true } }),
    context: ctx([user("read")], "system", [
      tool(
        "read",
        { type: "json_schema", strict: "prefer" },
        {
          type: "object",
          properties: { a: { oneOf: [{ type: "string" }] } },
        },
      ),
    ]),
    options: options(),
  },
  {
    name: "tools-strict-prefer-unsupported-provider",
    model: model(),
    context: ctx([user("read")], "system", [
      tool("read", { type: "json_schema", strict: "prefer" }),
    ]),
    options: options(),
  },
  {
    name: "tools-strict-require-unsupported-provider",
    model: model(),
    context: ctx([user("read")], "system", [
      tool("read", { type: "json_schema", strict: "require" }),
    ]),
    options: options(),
  },
  {
    name: "tools-strict-require-unsupported-schema",
    model: model({ compat: { supportsStrictMode: true } }),
    context: ctx([user("read")], "system", [
      tool(
        "read",
        { type: "json_schema", strict: "require" },
        {
          type: "object",
          properties: { a: { oneOf: [{ type: "string" }] } },
        },
      ),
    ]),
    options: options(),
  },
  {
    name: "schema-and-argument-keys-not-renamed",
    model: model({ compat: { supportsStrictMode: true } }),
    context: ctx(
      [
        user("q"),
        assistant([call("c1", "read", { jsonSchema: 1, schemaDefinition: 2, toolChoice: 3 })]),
        toolResult("c1", [text("ok")]),
      ],
      "system",
      [
        tool(
          "read",
          { type: "json_schema", strict: "prefer" },
          {
            type: "object",
            properties: {
              jsonSchema: { type: "string" },
              schemaDefinition: { type: "string" },
              nested: {
                type: "object",
                properties: { topP: { type: "number" }, toolCalls: { type: "string" } },
              },
            },
          },
        ),
      ],
    ),
    options: options(),
  },
];

const CHOICES_AND_REASONING: Case[] = [
  ...(["auto", "none", "any", "required"] as const).map((choice) => ({
    name: `tool-choice-${choice}`,
    model: model(),
    context: ctx([user("q")], "system", [tool()]),
    options: options({ toolChoice: choice }),
  })),
  {
    name: "tool-choice-named-function",
    model: model(),
    context: ctx([user("q")], "system", [tool()]),
    options: options({ toolChoice: { type: "function", function: { name: "read" } } }),
  },
  {
    name: "direct-reasoning-controls",
    model: reasoningModel(),
    context: ctx([user("q")]),
    options: options({ promptMode: "reasoning", reasoningEffort: "max" }),
  },
  {
    name: "simple-reasoning-prompt-mode",
    simple: true,
    model: reasoningModel(),
    context: ctx([user("q")]),
    options: options({ reasoning: "high" }),
  },
  {
    name: "simple-no-reasoning-prompt-mode",
    simple: true,
    model: reasoningModel(),
    context: ctx([user("q")]),
    options: options(),
  },
  {
    name: "simple-reasoning-mapped",
    simple: true,
    model: reasoningModel({
      thinkingLevelMap: { off: "none", low: "low", medium: "medium", high: "high", max: "max" },
    }),
    context: ctx([user("q")]),
    options: options({ reasoning: "low" }),
  },
  {
    name: "simple-reasoning-missing-level-defaults-high",
    simple: true,
    model: reasoningModel({ thinkingLevelMap: { off: "none", low: "low" } }),
    context: ctx([user("q")]),
    options: options({ reasoning: "medium" }),
  },
  {
    name: "simple-off-uses-map-off",
    simple: true,
    model: reasoningModel({ thinkingLevelMap: { off: "none", high: "high" } }),
    context: ctx([user("q")]),
    options: options(),
  },
  {
    name: "simple-off-null-map-sends-nothing",
    simple: true,
    model: reasoningModel({ thinkingLevelMap: { off: null, high: "high" } }),
    context: ctx([user("q")]),
    options: options(),
  },
  {
    name: "simple-reasoning-max-mapped",
    simple: true,
    model: reasoningModel({
      thinkingLevelMap: { off: "none", low: "low", medium: null, high: "high", max: "max" },
    }),
    context: ctx([user("q")]),
    options: options({ reasoning: "max" }),
  },
  {
    name: "simple-unsupported-medium-clamps-high",
    simple: true,
    model: reasoningModel({
      thinkingLevelMap: { off: "none", low: "low", medium: null, high: "high", max: "max" },
    }),
    context: ctx([user("q")]),
    options: options({ reasoning: "medium" }),
  },
  {
    name: "simple-clamps-unsupported-xhigh",
    simple: true,
    model: reasoningModel({
      thinkingLevelMap: { off: "none", high: "high", xhigh: null, max: "max" },
    }),
    context: ctx([user("q")]),
    options: options({ reasoning: "xhigh" }),
  },
  {
    name: "simple-nonreasoning-model",
    simple: true,
    model: model(),
    context: ctx([user("q")]),
    options: options({ reasoning: "high" }),
  },
];

const HEADERS_AND_CACHE: Case[] = [
  {
    name: "headers-merge-and-null-removal",
    model: model({
      headers: { "X-Model": "m", "X-Shared": "model", Accept: "text/plain", "X-Drop": "model" },
    }),
    context: ctx([user("q")]),
    options: options({
      headers: { "x-shared": "request", "X-Request": "r", accept: null, authorization: null },
    }),
  },
  {
    name: "session-cache-adds-key-and-affinity",
    model: model(),
    context: ctx([user("q")]),
    options: options({ sessionId: "session-1" }),
  },
  {
    name: "cache-none-omits-key-and-affinity",
    model: model(),
    context: ctx([user("q")]),
    options: options({ sessionId: "session-1", cacheRetention: "none" }),
  },
  {
    name: "explicit-affinity-wins",
    model: model(),
    context: ctx([user("q")]),
    options: options({ sessionId: "session-1", headers: { "X-Affinity": "explicit" } }),
  },
  {
    name: "explicit-null-affinity-suppresses-automatic",
    model: model({ headers: { "x-affinity": null } }),
    context: ctx([user("q")]),
    options: options({ sessionId: "session-1" }),
  },
];

const wireProbeMessages = [
  {
    role: "user",
    content: [
      {
        type: "text",
        text: "chunk probe",
        imageUrl: "not-renamed-input-was-already-camel",
      },
      {
        type: "image_url",
        imageUrl: "data:image/png;base64,aGk=",
        documentUrl: "https://example.test/doc",
        documentName: "doc",
        fileId: "file1",
        referenceIds: ["r1"],
        inputAudio: { data: "aa", format: "mp3" },
        unknownChunkKey: { jsonSchema: "kept" },
      },
    ],
    unknownMessageKey: { schemaDefinition: "kept" },
  },
  {
    role: "assistant",
    prefix: false,
    content: [{ type: "text", text: "call" }],
    toolCalls: [
      {
        id: "c1",
        type: "function",
        function: { name: "read", arguments: '{"imageUrl":"kept"}' },
        index: 0,
      },
    ],
  },
  {
    role: "tool",
    toolCallId: "c1",
    name: "read",
    content: [{ type: "text", text: "ok" }],
  },
];

const HOOKS: Case[] = [
  {
    name: "onPayload-patch-wire-renames",
    model: model(),
    context: ctx([user("q")]),
    options: options({ temperature: 0.3, maxTokens: 55, sessionId: "session-1" }),
    payloadPatch: {
      delete: ["stream"],
      set: {
        messages: wireProbeMessages,
        topP: 0.8,
        randomSeed: 7,
        presencePenalty: 0.1,
        frequencyPenalty: 0.2,
        parallelToolCalls: true,
        responseFormat: {
          type: "json_schema",
          jsonSchema: {
            name: "answer",
            schemaDefinition: {
              type: "object",
              properties: { toolChoice: { type: "string" } },
            },
            unknownJsonSchemaKey: "kept",
          },
          unknownResponseKey: "kept",
        },
        safePrompt: true,
        zUnknown: { jsonSchema: "kept" },
      },
    },
  },
  {
    name: "simple-onPayload-patch",
    simple: true,
    model: model(),
    context: ctx([user("q")]),
    options: options(),
    payloadPatch: {
      set: { safePrompt: true },
    },
  },
  {
    name: "onPayload-undefined-keeps-payload",
    model: model(),
    context: ctx([user("q")]),
    options: options(),
    payloadUndefined: true,
  },
  {
    name: "onPayload-null",
    model: model(),
    context: ctx([user("q")]),
    options: options(),
    payloadReplacement: null,
  },
  {
    name: "onPayload-empty-object-invalid-messages",
    model: model(),
    context: ctx([user("q")]),
    options: options(),
    payloadReplacement: {},
  },
  {
    name: "onPayload-nonarray-messages",
    model: model(),
    context: ctx([user("q")]),
    options: options(),
    payloadReplacement: { messages: {} },
  },
];

const FAILURES: Case[] = [
  {
    name: "missing-key-stream",
    model: model(),
    context: ctx([user("q")]),
    options: { maxRetries: 0 },
  },
  {
    name: "missing-key-simple",
    simple: true,
    model: model(),
    context: ctx([user("q")]),
    options: { maxRetries: 0 },
  },
  {
    name: "invalid-automatic-affinity-value",
    model: model(),
    context: ctx([user("q")]),
    options: options({ sessionId: "会话" }),
  },
  {
    name: "invalid-request-header-name",
    model: model(),
    context: ctx([user("q")]),
    options: options({ headers: { "Bad Name": "value" } }),
  },
  {
    name: "malformed-base-url",
    model: model({ baseUrl: "://bad" }),
    context: ctx([user("q")]),
    options: options(),
  },
];

const CASES: Case[] = [
  ...BASIC,
  ...SYSTEM_AND_MESSAGES,
  ...TOOL_IDS,
  ...STRICT_SCHEMA,
  ...CHOICES_AND_REASONING,
  ...HEADERS_AND_CACHE,
  ...HOOKS,
  ...FAILURES,
];

function errorOf(message: unknown): string | undefined {
  return typeof message === "object" && message !== null && "errorMessage" in message
    ? String(message.errorMessage)
    : undefined;
}

function applyPatch(params: Record<string, unknown>, patch: PayloadPatch) {
  const drop = new Set(patch.delete);
  const next = Object.fromEntries(Object.entries(params).filter(([key]) => !drop.has(key)));
  Object.assign(next, patch.set ?? {});
  return next;
}

function onPayloadOption(testCase: Case, hookSeen: unknown[]) {
  return {
    onPayload: (params: Record<string, unknown>) => {
      hookSeen.push(structuredClone(params));
      if (testCase.payloadPatch) {
        return applyPatch(params, testCase.payloadPatch);
      }
      if ("payloadReplacement" in testCase) {
        return testCase.payloadReplacement;
      }
      return undefined;
    },
  };
}

const results: Array<
  Case & { request: CapturedRequest | { error: string }; hookSeen?: unknown[] }
> = [];
for (const testCase of CASES) {
  const recorded: CapturedRequest[] = [];
  const hookSeen: unknown[] = [];
  const run = testCase.simple === true ? mistralModule.streamSimple : mistralModule.stream;
  let failure: string | undefined;
  try {
    // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- case contexts are handwritten Context literals
    const transcript = normalizeContext(testCase.context as Context);
    const stream = run(testCase.model, transcript, {
      ...testCase.options,
      fetch: captureFetch(recorded),
      ...onPayloadOption(testCase, hookSeen),
    });
    // oxlint-disable-next-line no-await-in-loop -- one recorded request per case, in order
    failure = errorOf(await stream.result());
  } catch (error) {
    failure = error instanceof Error ? error.message : String(error);
  }
  const [request] = recorded;
  if (request === undefined && failure === undefined) {
    throw new Error(`${testCase.name}: no request and no error`);
  }
  results.push({
    ...testCase,
    ...(hookSeen.length > 0 ? { hookSeen } : {}),
    request: request ?? { error: failure ?? "" },
  });
}
const generator = {
  script: "scripts/parity/generate-mistral.ts",
  node: process.version,
  upstream: "@earendil-works/pi-ai@1.10.0",
};
writeFileSync(
  join(import.meta.dirname, "../../vectors/ai/mistral-request.json"),
  `${JSON.stringify({ generator, cases: results }, null, "\t")}\n`,
);
console.log(`wrote ${results.length} cases`);
