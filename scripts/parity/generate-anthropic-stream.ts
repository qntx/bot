// Parity vectors for the anthropic-messages response side (AI-API-ANTHROPIC):
// scripted SSE bodies and error responses run through the published adapter's
// `stream`; each case records the events (without `partial`, except the
// push-time `partial` of `toolcall_start`), onResponse calls, request count
// and the final message. Run with `node scripts/parity/generate-anthropic-stream.ts`.
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { normalizeContext } from "@earendil-works/pi-ai";
import type { Context } from "@earendil-works/pi-ai";

type StreamResult = AsyncIterable<Record<string, unknown>> & {
  result: () => Promise<Record<string, unknown>>;
  push: (event: Record<string, unknown>) => void;
};
type StreamFn = (
  model: unknown,
  context: unknown,
  options: Record<string, unknown>,
) => StreamResult;

function isStreamModule(value: unknown): value is {
  stream: StreamFn;
  anthropicMessagesStreams: (settings: Record<string, unknown>) => { stream: StreamFn };
} {
  return (
    typeof value === "object" &&
    value !== null &&
    "stream" in value &&
    typeof value.stream === "function" &&
    "anthropicMessagesStreams" in value &&
    typeof value.anthropicMessagesStreams === "function"
  );
}

const piAiDir = dirname(dirname(fileURLToPath(import.meta.resolve("@earendil-works/pi-ai"))));
const anthropicModule: unknown = await import(
  pathToFileURL(join(piAiDir, "dist/api/anthropic-messages.js")).href
);
if (!isStreamModule(anthropicModule)) {
  throw new Error("anthropic-messages dist module has no stream export");
}
const streamAnthropic = anthropicModule.stream;
const withSettings = anthropicModule.anthropicMessagesStreams;

const MODEL = {
  id: "claude-test",
  name: "Claude Test",
  api: "anthropic-messages",
  provider: "anthropic",
  baseUrl: "https://api.anthropic.com",
  reasoning: true,
  input: ["text", "image"],
  cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
  contextWindow: 200_000,
  maxTokens: 8192,
};

const CONTEXT = { messages: [{ role: "user", content: "hi", timestamp: 0 }] };
const toolContext = (name = "read") => ({
  messages: [{ role: "user", content: "hi", timestamp: 0 }],
  tools: [
    {
      name,
      description: "read a file",
      parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
    },
  ],
});
const TOOL_CONTEXT = toolContext();

/** One SSE record. */
const record = (event: string, data: unknown): string =>
  `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;

const BASE_USAGE = { input_tokens: 10, output_tokens: 1 };
const DELTA_USAGE = { output_tokens: 5 };
const start = (usage: Record<string, unknown> = BASE_USAGE, model = "claude-test") =>
  record("message_start", {
    type: "message_start",
    message: { id: "msg_1", type: "message", role: "assistant", model, content: [], usage },
  });
const blockStart = (index: number, block: Record<string, unknown>) =>
  record("content_block_start", { type: "content_block_start", index, content_block: block });
const delta = (index: number, value: Record<string, unknown>) =>
  record("content_block_delta", { type: "content_block_delta", index, delta: value });
const blockStop = (index: number) =>
  record("content_block_stop", { type: "content_block_stop", index });
const messageDelta = (
  stopReason: string,
  usage: Record<string, unknown> = DELTA_USAGE,
  extra = {},
) =>
  record("message_delta", {
    type: "message_delta",
    delta: { stop_reason: stopReason, stop_sequence: null, ...extra },
    usage,
  });
const stop = record("message_stop", { type: "message_stop" });
const startWithTransformations = (transformations: unknown) =>
  record("message_start", {
    type: "message_start",
    message: {
      id: "msg_1",
      type: "message",
      role: "assistant",
      model: "claude-test",
      content: [],
      usage: BASE_USAGE,
      input_transformations: transformations,
    },
  });
const deltaWithTransformations = (transformations: unknown) =>
  record("message_delta", {
    type: "message_delta",
    delta: { stop_reason: "end_turn", stop_sequence: null },
    usage: DELTA_USAGE,
    input_transformations: transformations,
  });
const TRANSFORMATIONS = [
  { type: "cache_control", path: "messages[0].content", reason: "provider does not support ttl" },
  { type: "thinking" },
];
const DELTA_TRANSFORMATIONS = [{ path: "messages[1]", reason: "replaced by delta" }];
const ping = record("ping", { type: "ping" });

const text = (index: number, parts: string[]) => [
  blockStart(index, { type: "text", text: "" }),
  ...parts.map((part) => delta(index, { type: "text_delta", text: part })),
  blockStop(index),
];
const toolUse = (index: number, id: string, name: string, parts: string[]) => [
  blockStart(index, { type: "tool_use", id, name, input: {} }),
  ...parts.map((part) => delta(index, { type: "input_json_delta", partial_json: part })),
  blockStop(index),
];

type ScriptedResponse = {
  status?: number;
  body?: string;
  sse?: string;
  headers?: Record<string, string | string[]>;
};

type Case = ScriptedResponse & {
  name: string;
  provider?: string;
  apiKey?: string;
  claudeCodeToolNames?: boolean;
  /** Provider-wide `AnthropicMessagesSettings`; the request option wins. */
  settings?: { claudeCodeToolNames?: boolean };
  context?: unknown;
  responses?: ScriptedResponse[];
  maxRetries?: number;
  maxRetryDelayMs?: number | undefined;
  abort?: "before" | "on-response" | "on-success";
};

const limited = (headers: Record<string, string | string[]>) => ({
  status: 429,
  headers,
  body: JSON.stringify({ type: "error", error: { type: "rate_limit_error", message: "busy" } }),
});

const CASES: Case[] = [
  {
    name: "text",
    sse: [start(), ...text(0, ["Hel", "lo"]), messageDelta("end_turn"), stop].join(""),
  },
  {
    name: "thinking-signature",
    sse: [
      start(),
      blockStart(0, { type: "thinking", thinking: "", signature: "" }),
      delta(0, { type: "thinking_delta", thinking: "Let me " }),
      delta(0, { type: "thinking_delta", thinking: "think." }),
      delta(0, { type: "signature_delta", signature: "sig-" }),
      delta(0, { type: "signature_delta", signature: "abc" }),
      blockStop(0),
      ...text(1, ["Done."]),
      messageDelta("end_turn"),
      stop,
    ].join(""),
  },
  {
    name: "redacted-thinking",
    sse: [
      start(),
      blockStart(0, { type: "redacted_thinking", data: "opaque-data" }),
      blockStop(0),
      ...text(1, ["ok"]),
      messageDelta("end_turn"),
      stop,
    ].join(""),
  },
  {
    name: "tool-use-split-json",
    sse: [
      start(),
      ...toolUse(0, "toolu_1", "read", ['{"pa', 'th": "a.', 'txt"}']),
      messageDelta("tool_use"),
      stop,
    ].join(""),
  },
  {
    name: "oauth-tool-use-canonical-name",
    apiKey: "sk-ant-oat-oauth-token",
    context: TOOL_CONTEXT,
    sse: [
      start(),
      ...toolUse(0, "toolu_1", "Read", ['{"path":"a.txt"}']),
      messageDelta("tool_use"),
      stop,
    ].join(""),
  },
  {
    name: "oauth-tool-use-canonical-name-kelvin",
    apiKey: "sk-ant-oat-oauth-token",
    context: toolContext("\u212AillShell"),
    sse: [
      start(),
      ...toolUse(0, "toolu_1", "KillShell", ['{"path":"a.txt"}']),
      messageDelta("tool_use"),
      stop,
    ].join(""),
  },
  {
    name: "oauth-tool-use-canonical-name-disabled",
    apiKey: "sk-ant-oat-oauth-token",
    claudeCodeToolNames: false,
    context: TOOL_CONTEXT,
    sse: [
      start(),
      ...toolUse(0, "toolu_1", "Read", ['{"path":"a.txt"}']),
      messageDelta("tool_use"),
      stop,
    ].join(""),
  },
  {
    name: "api-key-tool-use-canonical-name-unchanged",
    context: TOOL_CONTEXT,
    sse: [
      start(),
      ...toolUse(0, "toolu_1", "Read", ['{"path":"a.txt"}']),
      messageDelta("tool_use"),
      stop,
    ].join(""),
  },
  {
    name: "oauth-tool-use-canonical-name-settings-disabled",
    apiKey: "sk-ant-oat-oauth-token",
    settings: { claudeCodeToolNames: false },
    context: TOOL_CONTEXT,
    sse: [
      start(),
      ...toolUse(0, "toolu_1", "Read", ['{"path":"a.txt"}']),
      messageDelta("tool_use"),
      stop,
    ].join(""),
  },
  {
    name: "oauth-tool-use-canonical-name-option-beats-settings",
    apiKey: "sk-ant-oat-oauth-token",
    settings: { claudeCodeToolNames: false },
    claudeCodeToolNames: true,
    context: TOOL_CONTEXT,
    sse: [
      start(),
      ...toolUse(0, "toolu_1", "Read", ['{"path":"a.txt"}']),
      messageDelta("tool_use"),
      stop,
    ].join(""),
  },
  {
    name: "two-tool-uses",
    sse: [
      start(),
      ...text(0, ["Reading."]),
      ...toolUse(1, "toolu_1", "read", ['{"path":"a"}']),
      ...toolUse(2, "toolu_2", "read", ['{"path":', '"b"}']),
      messageDelta("tool_use"),
      stop,
    ].join(""),
  },
  {
    name: "max-tokens",
    sse: [start(), ...text(0, ["cut"]), messageDelta("max_tokens"), stop].join(""),
  },
  {
    name: "refusal",
    sse: [
      start(),
      ...text(0, ["no"]),
      messageDelta(
        "refusal",
        { output_tokens: 2 },
        { stop_details: { explanation: "Declined for safety." } },
      ),
      stop,
    ].join(""),
  },
  {
    name: "error-event",
    sse: [
      start(),
      ...text(0, ["partial"]),
      `event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}\n\n`,
    ].join(""),
  },
  {
    name: "http-400",
    status: 400,
    body: JSON.stringify({
      type: "error",
      error: { type: "invalid_request_error", message: "max_tokens: too large" },
    }),
  },
  ...[
    { name: "asctime", date: "Sun Nov  6 08:49:37 2050" },
    { name: "rfc850", date: "Sunday, 06-Nov-44 08:49:37 GMT" },
    { name: "imf", date: "Sun, 06 Nov 2050 08:49:37 GMT" },
  ].map(({ name, date }) => ({
    name: `http-429-date-${name}`,
    status: 429,
    headers: { "retry-after": date },
    body: "busy",
    maxRetries: 1,
  })),
  ...[61, 120].map((seconds) => ({
    name: `http-429-retry-delay-over-cap-${seconds}`,
    responses: [limited({ "retry-after": String(seconds), "x-detail": ["first", "second"] })],
    maxRetries: 1,
  })),
  ...[
    { name: "bom", body: `\uFEFF${JSON.stringify({ message: "busy" })}` },
    { name: "falsy-body", body: " null " },
  ].map(({ name, body }) => ({
    name: `http-429-${name}`,
    status: 429,
    headers: { "retry-after": "61" },
    body,
    maxRetries: 1,
  })),
  ...["", 0, false, null].map((message) => ({
    name: `http-429-falsy-message-${message === "" ? "empty" : String(message)}`,
    status: 429,
    headers: { "retry-after": "61" },
    body: JSON.stringify({ message }),
    maxRetries: 1,
  })),
  ...[
    { name: "retry-after", values: ["61", "0"] },
    { name: "retry-after-ms", values: ["+6.1e4ms", "0"] },
    { name: "x-should-retry", values: ["true", "false"] },
    { name: "retry-after", values: ["2592000", "0"], cap: 0 },
    { name: "retry-after", values: ["1e20", "0"], cap: 0 },
    { name: "retry-after-ms", values: ["2147483648", "0"], cap: 0 },
    { name: "retry-after", values: ["2592000", "0"], cap: 60000 },
  ].map(({ name, values, cap }) => ({
    name: `http-429-repeated-${name}${cap === undefined ? "" : `-${values.join("-")}-cap-${cap}`}`,
    maxRetryDelayMs: cap,
    responses: [
      { status: 429, headers: { [name]: values }, body: JSON.stringify({ message: "busy" }) },
      { sse: [start(), messageDelta("end_turn"), stop].join("") },
    ],
    maxRetries: 1,
  })),
  {
    name: "http-429-repeated-headers",
    ...limited({ "x-detail": ["a", "b"], "set-cookie": ["first=1", "last=2"] }),
  },
  { name: "http-429-no-retries", ...limited({ "retry-after": "61" }) },
  {
    name: "http-429-cancel-on-response",
    ...limited({}),
    maxRetries: 1,
    abort: "on-response",
  },
  {
    name: "http-429-retry-then-success",
    responses: [
      limited({}),
      { sse: [start(), ...text(0, ["recovered"]), messageDelta("end_turn"), stop].join("") },
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-cancel-on-success",
    responses: [limited({}), { sse: [start(), messageDelta("end_turn"), stop].join("") }],
    maxRetries: 1,
    abort: "on-success",
  },
  { name: "truncated", sse: [start(), ...text(0, ["half"])].join("") },
  {
    name: "pings-interleaved",
    sse: [ping, start(), ping, ...text(0, ["a"]), ping, messageDelta("end_turn"), stop].join(""),
  },
  {
    name: "cache-usage",
    sse: [
      start({
        input_tokens: 100,
        output_tokens: 1,
        cache_read_input_tokens: 2000,
        cache_creation_input_tokens: 500,
        cache_creation: { ephemeral_1h_input_tokens: 200 },
      }),
      ...text(0, ["cached"]),
      messageDelta("end_turn", {
        output_tokens: 40,
        output_tokens_details: { thinking_tokens: 12 },
      }),
      stop,
    ].join(""),
  },
  {
    name: "response-model-differs",
    sse: [
      start(undefined, "claude-test-20260101"),
      ...text(0, ["hi"]),
      messageDelta("end_turn"),
      stop,
    ].join(""),
  },
  {
    name: "openrouter-billed-cost",
    provider: "openrouter",
    sse: [
      start(),
      ...text(0, ["hi"]),
      messageDelta("end_turn", { output_tokens: 5, cost: 0.0042, is_byok: false }),
      stop,
    ].join(""),
  },
  {
    name: "openrouter-byok-cost",
    provider: "openrouter",
    sse: [
      start(),
      ...text(0, ["hi"]),
      messageDelta("end_turn", {
        output_tokens: 5,
        cost: 0.0001,
        is_byok: true,
        cost_details: {
          upstream_inference_cost: null,
          upstream_inference_prompt_cost: 0.002,
          upstream_inference_completions_cost: 0.003,
        },
      }),
      stop,
    ].join(""),
  },
  {
    name: "abort-before-request",
    abort: "before",
    sse: [start(), ...text(0, ["hi"]), messageDelta("end_turn"), stop].join(""),
  },
  {
    name: "billed-cost-ignored-off-openrouter",
    sse: [
      start(),
      ...text(0, ["hi"]),
      messageDelta("end_turn", { output_tokens: 5, cost: 0.0042, is_byok: false }),
      stop,
    ].join(""),
  },
  {
    name: "input-transformations-message-start",
    sse: [
      startWithTransformations(TRANSFORMATIONS),
      ...text(0, ["ok"]),
      messageDelta("end_turn"),
      stop,
    ].join(""),
  },
  {
    name: "input-transformations-message-delta",
    sse: [start(), ...text(0, ["ok"]), deltaWithTransformations(DELTA_TRANSFORMATIONS), stop].join(
      "",
    ),
  },
  {
    name: "input-transformations-both",
    sse: [
      startWithTransformations(TRANSFORMATIONS),
      ...text(0, ["ok"]),
      deltaWithTransformations(DELTA_TRANSFORMATIONS),
      stop,
    ].join(""),
  },
  {
    name: "input-transformations-empty",
    sse: [
      startWithTransformations([]),
      ...text(0, ["ok"]),
      deltaWithTransformations([]),
      stop,
    ].join(""),
  },
];

function respond(script: ScriptedResponse): Response {
  if (script.status !== undefined) {
    const headers = new Headers({ "content-type": "application/json" });
    for (const [name, values] of Object.entries(script.headers ?? {})) {
      for (const value of Array.isArray(values) ? values : [values]) {
        headers.append(name, value);
      }
    }
    return new Response(script.body ?? "", { status: script.status, headers });
  }
  return new Response(script.sse ?? "", {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });
}

/**
 * Events without `partial`, except `toolcall_start` with its push-time snapshot; terminal events
 * keep only their type and reason.
 */
function recordEvent(event: Record<string, unknown>): Record<string, unknown> {
  if (event["type"] === "done" || event["type"] === "error") {
    return { type: event["type"], reason: event["reason"] };
  }
  if (event["type"] === "toolcall_start") {
    return event;
  }
  const { partial: _partial, ...rest } = event;
  return rest;
}

/** A deep copy of `partial` without its wall-clock `timestamp`. */
function snapshot(partial: unknown): unknown {
  if (typeof partial !== "object" || partial === null) {
    return partial;
  }
  const { timestamp: _timestamp, ...copy }: Record<string, unknown> = structuredClone({
    ...partial,
  });
  return copy;
}

/**
 * Snapshot `toolcall_start`'s partial when the adapter pushes it: the adapter keeps mutating the
 * same object, so a consumer reading it later would see later state.
 */
function snapshotToolcallStart(stream: StreamResult): void {
  const push = stream.push.bind(stream);
  stream.push = (event) => {
    push(
      event["type"] === "toolcall_start"
        ? { ...event, partial: snapshot(event["partial"]) }
        : event,
    );
  };
}

// Reproduce the same local clock on both sides of the cap. Keep real timers for retries.
const zone = "Asia/Shanghai";
process.env["TZ"] = zone;
const nowMs = Date.parse("2022-11-06T00:49:37Z");
Date.now = () => nowMs;
const retryDates: Case[] = [
  "Sun Nov  6 08:49:37 2022",
  "Sun Nov  6 08:50:38 2022",
  "Sun, 06 Nov 2022 08:49:37 GMT",
  ...["00", "49", "50", "68", "99"].map((year) => `Sunday, 06-Nov-${year} 08:49:37 GMT`),
].map((date) => ({
  name: date,
  maxRetries: 1,
  responses: Array.from({ length: 2 }, () => ({
    status: 429,
    body: "busy",
    headers: { "retry-after": date },
  })),
}));

const results: Array<Record<string, unknown>> = [];
const dateResults: Array<Record<string, unknown>> = [];
for (const testCase of [...CASES, ...retryDates]) {
  const scripts = testCase.responses ?? [testCase];
  let requestCount = 0;
  // oxlint-disable-next-line require-await -- fetch must return a promise; the response is ready
  const fetch: typeof globalThis.fetch = async () => {
    const script = scripts[requestCount];
    requestCount += 1;
    if (!script) {
      throw new Error(`Unexpected fetch for ${testCase.name}`);
    }
    return respond(script);
  };
  const model = testCase.provider === undefined ? MODEL : { ...MODEL, provider: testCase.provider };
  const controller = new AbortController();
  if (testCase.abort === "before") {
    controller.abort();
  }
  const providerEvents: Array<Record<string, unknown>> = [];
  const responseCalls: Array<Record<string, unknown>> = [];
  const streamFn = testCase.settings ? withSettings(testCase.settings).stream : streamAnthropic;
  const stream = streamFn(
    model,
    normalizeContext(
      // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- case contexts are handwritten Context literals
      (testCase.context ?? CONTEXT) as Context,
    ),
    {
      apiKey: testCase.apiKey ?? "sk-ant-api03-test",
      maxRetries: testCase.maxRetries ?? 0,
      ...(testCase.maxRetryDelayMs === undefined
        ? {}
        : { maxRetryDelayMs: testCase.maxRetryDelayMs }),
      fetch,
      signal: controller.signal,
      ...(testCase.claudeCodeToolNames === undefined
        ? {}
        : { claudeCodeToolNames: testCase.claudeCodeToolNames }),
      onResponse: (response: Record<string, unknown>) => {
        responseCalls.push(response);
        if (
          testCase.abort === "on-response" ||
          (testCase.abort === "on-success" && response["status"] === 200)
        ) {
          controller.abort();
        }
      },
      onProviderStreamEvent: (data: Record<string, unknown>) => {
        providerEvents.push(data);
      },
    },
  );
  snapshotToolcallStart(stream);
  const events: Array<Record<string, unknown>> = [];
  // Cases run one at a time so each records only its own events.
  // oxlint-disable-next-line no-await-in-loop -- sequential by design
  for await (const event of stream) {
    events.push(recordEvent(event));
  }
  // oxlint-disable-next-line no-await-in-loop -- sequential by design
  const { timestamp: _timestamp, durationMs: _durationMs, ...message } = await stream.result();
  // Only the remaining seconds to an absolute date depend on the wall clock.
  const error = message["errorMessage"];
  if (testCase.name.startsWith("http-429-date-") && typeof error === "string") {
    message["errorMessage"] = error.replace(
      /^Server requested \d+s retry delay/u,
      "Server requested <seconds>s retry delay",
    );
  }
  // Diagnostic timestamps are wall-clock, like `timestamp`/`durationMs`.
  const { diagnostics } = message as { diagnostics?: Array<Record<string, unknown>> };
  if (Array.isArray(diagnostics)) {
    for (const diagnostic of diagnostics) {
      delete diagnostic["timestamp"];
    }
  }
  if (retryDates.includes(testCase)) {
    dateResults.push({
      retryAfter: testCase.name,
      utc: new Date(testCase.name).toUTCString(),
      requestCount,
      error: message["errorMessage"],
    });
  } else {
    results.push({ ...testCase, events, providerEvents, responseCalls, requestCount, message });
  }
}

const document = {
  generator: {
    script: "scripts/parity/generate-anthropic-stream.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  },
  model: MODEL,
  context: CONTEXT,
  cases: results,
  retryDates: { zone, nowMs, cases: dateResults },
};
const target = "vectors/ai/anthropic-stream.json";
writeFileSync(target, `${JSON.stringify(document, null, 2)}\n`);
console.log(`${target}: ${results.length} stream cases, ${dateResults.length} retry dates`);
