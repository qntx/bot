/**
 * `generate-pi-messages.ts` — vectors for the Radius `pi-messages` request shape. Each case drives
 * the real dist `stream`/`streamSimple` with a recording `fetch` that answers one minimal terminal
 * stream. The recorded pre-hook payload proves the object `onPayload` sees; the recorded request
 * proves method, url, headers and the exact bytes after a replacement. pi's default user-agent
 * embeds host platform and Node version, so it is stripped unless a case overrides it (the
 * `sdk-headers` divergence class in parity.json). `ambientEnv` is installed in `process.env` for
 * the one upstream call, while `env` remains the request-scoped override.
 */
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { normalizeContext } from "@earendil-works/pi-ai";
import type { Context } from "@earendil-works/pi-ai";

for (const key of ["PI_CACHE_RETENTION"]) {
  Reflect.deleteProperty(process.env, key);
}

const piAiDir = dirname(dirname(fileURLToPath(import.meta.resolve("@earendil-works/pi-ai"))));
type StreamResult = { result: () => Promise<unknown> };
type StreamFn = (
  model: unknown,
  context: unknown,
  options: Record<string, unknown>,
) => StreamResult;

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

const piMessagesModule: unknown = await import(
  pathToFileURL(join(piAiDir, "dist/api/pi-messages.js")).href
);
if (!isStreamModule(piMessagesModule)) {
  throw new Error("pi-messages dist module has no stream export");
}

const SSE = [
  'data: {"type":"start"}',
  "",
  'data: {"type":"done","reason":"stop","usage":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}}}',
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
  id: "radius-large",
  name: "Radius Large",
  api: "pi-messages",
  provider: "radius",
  baseUrl: "https://radius.example.test",
  input: ["text", "image"],
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  reasoning: false,
  contextWindow: 128_000,
  maxTokens: 4096,
  ...overrides,
});

const options = (extra: Json = {}): Json => ({ apiKey: "radius-test-key", ...extra });

const USAGE = {
  input: 0,
  output: 0,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 0,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};
const user = (content: unknown, timestamp = 0) => ({ role: "user", content, timestamp });
const system = (content: string, extra: Json = {}) => ({
  role: "system",
  content,
  ...extra,
  timestamp: 0,
});
const assistant = (content: unknown[], extra: Json = {}) => ({
  role: "assistant",
  content,
  api: "pi-messages",
  provider: "radius",
  model: "radius-large",
  usage: USAGE,
  stopReason: "toolUse",
  timestamp: 0,
  ...extra,
});
const toolResult = (toolCallId: string, content: unknown[], extra: Json = {}) => ({
  role: "toolResult",
  toolCallId,
  toolName: "read",
  content,
  ...extra,
  isError: false,
  timestamp: 0,
});
const text = (value: string) => ({ type: "text", text: value });
const thinking = (value: string) => ({ type: "thinking", thinking: value });
const call = (id: string) => ({
  type: "toolCall",
  id,
  name: "read",
  arguments: { path: "a" },
});
const ctx = (messages: unknown[], systemPrompt?: string, tools?: unknown[]) => ({
  ...(systemPrompt === undefined ? {} : { systemPrompt }),
  messages,
  ...(tools === undefined ? {} : { tools }),
});
const tool = (name = "read") => ({
  name,
  description: `${name} tool`,
  parameters: {
    type: "object",
    properties: { path: { type: "string" } },
    required: ["path"],
  },
});

type Case = {
  name: string;
  simple?: boolean;
  model: Json;
  context: unknown;
  options: Json;
  ambientEnv?: Record<string, string>;
  captureHook?: boolean;
  payloadReplacement?: unknown;
  payloadUndefined?: boolean;
};

const BASIC: Case[] = [
  {
    name: "basic-empty-options",
    model: model(),
    context: ctx([user("hello")]),
    options: options(),
  },
  {
    name: "direct-full-order-debug-headers",
    model: model({ baseUrl: "https://radius.example.test/gateway////" }),
    context: ctx([user("hello")]),
    options: options({
      temperature: 0,
      maxTokens: 0,
      reasoning: "high",
      cacheRetention: "none",
      sessionId: "",
      toolChoice: { type: "function", function: { name: "read" } },
      debug: true,
      identity: { userAgent: { custom: "radius-probe/1" } },
      headers: { "x-client": "direct" },
    }),
  },
  {
    name: "debug-replaces-existing-query-parameter",
    model: model({ baseUrl: "https://radius.example.test/api?debug=0&keep=1" }),
    context: ctx([user("hello")]),
    options: options({ debug: true }),
  },
  {
    name: "headers-request-overrides-and-null-removal",
    model: model(),
    context: ctx([user("hello")]),
    options: options({
      headers: {
        accept: "application/x-ndjson",
        authorization: null,
        "content-type": null,
        "x-space": "  padded\t",
      },
    }),
  },
  {
    name: "model-headers-ignored",
    model: model({
      headers: { authorization: "model-key", "x-model": "must-not-send" },
    }),
    context: ctx([user("hello")]),
    options: options({ headers: { "x-request": "kept" } }),
  },
  {
    name: "normalized-context-preserved-verbatim",
    model: model(),
    context: ctx(
      [
        system("first", { sections: { one: "1", two: "2" } }),
        user("héllo 😀 \u2028"),
        assistant([thinking("思考"), text("答"), call("c1")]),
        toolResult("c1", [text("done")], { details: { nested: true } }),
        system("later", { sections: { two: null, three: "3" } }),
        user("again", 1),
      ],
      "base prompt",
      [tool()],
    ),
    options: options(),
  },
];

const CACHE_RETENTION: Case[] = [
  {
    name: "cache-retention-scoped-env-long",
    model: model(),
    context: ctx([user("hello")]),
    options: options({ env: { PI_CACHE_RETENTION: "long" } }),
  },
  {
    name: "cache-retention-ambient-env-long",
    model: model(),
    context: ctx([user("hello")]),
    options: options(),
    ambientEnv: { PI_CACHE_RETENTION: "long" },
  },
  {
    name: "cache-retention-option-wins-env",
    model: model(),
    context: ctx([user("hello")]),
    options: options({ cacheRetention: "short", env: { PI_CACHE_RETENTION: "long" } }),
    ambientEnv: { PI_CACHE_RETENTION: "long" },
  },
  {
    name: "cache-retention-non-long-env-omitted",
    model: model(),
    context: ctx([user("hello")]),
    options: options({ env: { PI_CACHE_RETENTION: "short" } }),
    ambientEnv: { PI_CACHE_RETENTION: "short" },
  },
];

const SIMPLE: Case[] = [
  {
    name: "simple-forwards-values-without-clamping",
    simple: true,
    model: model({ reasoning: false, maxTokens: 10 }),
    context: ctx([user("hello")]),
    options: options({
      temperature: 2,
      maxTokens: 999_999,
      reasoning: "xhigh",
      toolChoice: "auto",
    }),
  },
];

const HOOKS: Case[] = [
  {
    name: "payload-undefined-keeps-body",
    model: model(),
    context: ctx([user("hello")]),
    options: options({ temperature: 0.25 }),
    captureHook: true,
    payloadUndefined: true,
  },
  {
    name: "payload-replacement-direct",
    model: model(),
    context: ctx([user("hello")]),
    options: options({ temperature: 0.25 }),
    captureHook: true,
    payloadReplacement: {
      model: "hook-model",
      context: { messages: [] },
      options: { toolChoice: "none" },
    },
  },
  {
    name: "payload-null-replacement",
    model: model(),
    context: ctx([user("hello")]),
    options: options(),
    captureHook: true,
    payloadReplacement: null,
  },
];

const FAILURES: Case[] = [
  {
    name: "missing-key-stream",
    model: model(),
    context: ctx([user("hello")]),
    options: {},
  },
  {
    name: "missing-key-simple",
    simple: true,
    model: model(),
    context: ctx([user("hello")]),
    options: {},
  },
  {
    name: "invalid-header-name",
    model: model(),
    context: ctx([user("hello")]),
    options: options({ headers: { "bad name": "x" } }),
  },
  {
    name: "invalid-header-value-byte-string",
    model: model(),
    context: ctx([user("hello")]),
    options: options({ headers: { "x-wide": "Ā" } }),
  },
  {
    name: "malformed-base-url",
    model: model({ baseUrl: "://bad" }),
    context: ctx([user("hello")]),
    options: options(),
  },
];

const CASES: Case[] = [...BASIC, ...CACHE_RETENTION, ...SIMPLE, ...HOOKS, ...FAILURES];

function errorOf(message: unknown): string | undefined {
  return typeof message === "object" && message !== null && "errorMessage" in message
    ? String(message.errorMessage)
    : undefined;
}

function onPayloadOption(testCase: Case, hookSeen: unknown[]) {
  return {
    onPayload: (params: Record<string, unknown>) => {
      hookSeen.push(structuredClone(params));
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
  for (const key of ["PI_CACHE_RETENTION"]) {
    Reflect.deleteProperty(process.env, key);
  }
  Object.assign(process.env, testCase.ambientEnv ?? {});
  const recorded: CapturedRequest[] = [];
  const hookSeen: unknown[] = [];
  const run = testCase.simple === true ? piMessagesModule.streamSimple : piMessagesModule.stream;
  let failure: string | undefined;
  try {
    // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- case contexts are handwritten Context literals
    const transcript = normalizeContext(testCase.context as Context);
    const stream = run(testCase.model, transcript, {
      ...testCase.options,
      fetch: captureFetch(recorded),
      ...(testCase.captureHook === true ? onPayloadOption(testCase, hookSeen) : {}),
    });
    // oxlint-disable-next-line no-await-in-loop -- one recorded request per case, in order
    failure = errorOf(await stream.result());
  } catch (error) {
    failure = error instanceof Error ? error.message : String(error);
  }
  Reflect.deleteProperty(process.env, "PI_CACHE_RETENTION");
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
  script: "scripts/parity/generate-pi-messages.ts",
  node: process.version,
  upstream: "@earendil-works/pi-ai@1.10.0",
};
writeFileSync(
  join(import.meta.dirname, "../../vectors/ai/pi-messages-request.json"),
  `${JSON.stringify({ generator, cases: results }, null, "\t")}\n`,
);
console.log(`wrote ${results.length} cases`);
