// Parity vectors for the google-generative-ai response side (AI-API-GOOGLE):
// scripted SSE bodies and error responses run through the published adapter's
// `stream`; each case records the events (without `partial`, except the
// push-time `partial` of `toolcall_start`) and the final message. Run with
// `node scripts/parity/generate-google-stream.ts`.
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

function isStreamModule(value: unknown): value is { stream: StreamFn } {
  return (
    typeof value === "object" &&
    value !== null &&
    "stream" in value &&
    typeof value.stream === "function"
  );
}

const piAiDir = dirname(dirname(fileURLToPath(import.meta.resolve("@earendil-works/pi-ai"))));
const googleModule: unknown = await import(
  pathToFileURL(join(piAiDir, "dist/api/google-generative-ai.js")).href
);
if (!isStreamModule(googleModule)) {
  throw new Error("google-generative-ai dist module has no stream export");
}
const streamGoogle = googleModule.stream;

const MODEL = {
  id: "gemini-2.5-flash",
  name: "Flash",
  api: "google-generative-ai",
  provider: "google",
  baseUrl: "https://generativelanguage.googleapis.com",
  input: ["text", "image"],
  cost: { input: 0.3, output: 2.5, cacheRead: 0.03, cacheWrite: 0 },
  reasoning: true,
  contextWindow: 1_000_000,
  maxTokens: 65_536,
};

const CONTEXT = { messages: [{ role: "user", content: "hi", timestamp: 0 }] };
const TOOL_CONTEXT = {
  messages: [{ role: "user", content: "hi", timestamp: 0 }],
  tools: [
    {
      name: "read",
      description: "read a file",
      parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
    },
  ],
};

/** One SSE record in google's data-only format (`\r\n\r\n` terminated). */
const record = (data: unknown): string => `data: ${JSON.stringify(data)}\r\n\r\n`;

/** A `GenerateContentResponse` chunk. */
const chunk = (
  parts: Array<Record<string, unknown>> | undefined,
  finishReason?: string,
  extra: Record<string, unknown> = {},
): string =>
  record({
    candidates: [
      {
        ...(parts === undefined ? {} : { content: { parts, role: "model" } }),
        ...(finishReason === undefined ? {} : { finishReason }),
      },
    ],
    ...extra,
  });

const textPart = (text: string, extra: Record<string, unknown> = {}) => ({ text, ...extra });
const thinkingPart = (text: string, extra: Record<string, unknown> = {}) => ({
  text,
  thought: true,
  ...extra,
});

type ScriptedResponse = {
  status?: number;
  statusText?: string;
  body?: string;
  sse?: string;
  headers?: Array<[string, string]>;
  fetchError?: string;
};

type Case = {
  name: string;
  context?: unknown;
  sse?: string;
  status?: number;
  body?: string;
  responses?: ScriptedResponse[];
  maxRetries?: number;
  maxRetryDelayMs?: number;
  abort?: "before" | "on-response";
};

const CASES: Case[] = [
  {
    name: "text",
    sse: [
      chunk([textPart("Hel")]),
      chunk([textPart("lo")], "STOP", {
        usageMetadata: { promptTokenCount: 5, candidatesTokenCount: 2, totalTokenCount: 7 },
      }),
    ].join(""),
  },
  {
    name: "thinking-interleaved-signatures",
    sse: [
      chunk([thinkingPart("Let me ")]),
      chunk([thinkingPart("think.", { thoughtSignature: "c2ln" })]),
      chunk([textPart("Answer ")]),
      chunk([textPart("here.", { thoughtSignature: "dGV4dA" })]),
      chunk([thinkingPart("again")]),
      chunk([textPart("done")], "STOP"),
    ].join(""),
  },
  {
    name: "tool-call-with-id",
    context: TOOL_CONTEXT,
    sse: [
      chunk(
        [
          {
            functionCall: { id: "fc-1", name: "read", args: { path: "a.txt" } },
            thoughtSignature: "dG9vbA",
          },
        ],
        "STOP",
      ),
    ].join(""),
  },
  {
    name: "tool-call-without-id",
    context: TOOL_CONTEXT,
    sse: [chunk([{ functionCall: { name: "read", args: { path: "a.txt" } } }], "STOP")].join(""),
  },
  {
    name: "two-tool-calls-stop-becomes-tooluse",
    context: TOOL_CONTEXT,
    sse: [
      chunk(
        [
          { functionCall: { id: "fc-1", name: "read", args: { path: "a" } } },
          { functionCall: { id: "fc-2", name: "read", args: { path: "b" } } },
        ],
        "STOP",
      ),
    ].join(""),
  },
  {
    name: "continuation-maps-length",
    sse: [chunk([textPart("cut")], "CONTINUATION")].join(""),
  },
  {
    name: "max-tokens",
    sse: [chunk([textPart("cut")], "MAX_TOKENS")].join(""),
  },
  {
    name: "safety-stop",
    sse: [chunk([textPart("partial")], "SAFETY")].join(""),
  },
  {
    name: "usage-cached-and-thoughts",
    sse: [
      chunk([thinkingPart("hmm", { thoughtSignature: "c2ln" })]),
      chunk([textPart("answer")], "STOP", {
        usageMetadata: {
          promptTokenCount: 100,
          candidatesTokenCount: 10,
          thoughtsTokenCount: 20,
          cachedContentTokenCount: 60,
          totalTokenCount: 130,
        },
      }),
    ].join(""),
  },
  {
    name: "response-id-first-wins",
    sse: [
      chunk([textPart("a")], undefined, { responseId: "resp-1" }),
      chunk([textPart("b")], "STOP", { responseId: "resp-2" }),
    ].join(""),
  },
  {
    name: "no-finish-reason",
    sse: [chunk([textPart("half")])].join(""),
  },
  {
    name: "no-chunks-at-all",
    sse: "",
  },
  {
    name: "prompt-blocked",
    sse: [
      record({
        promptFeedback: { blockReason: "SAFETY", blockReasonMessage: "blocked for safety" },
      }),
    ].join(""),
  },
  {
    name: "prompt-blocked-other",
    sse: [record({ promptFeedback: { blockReason: "OTHER" } })].join(""),
  },
  {
    name: "malformed-json-chunk",
    sse: [`data: {invalid json\r\n\r\n`, chunk([textPart("x")], "STOP")].join(""),
  },
  {
    name: "signed-truncated-mid-segment",
    sse: [chunk([textPart("half", { thoughtSignature: "c2ln" })]), `data: {"candidates":[`].join(
      "",
    ),
  },
  {
    name: "truncated-mid-segment",
    sse: [chunk([textPart("half")]), `data: {"candidates":[`].join(""),
  },
  {
    name: "http-400",
    status: 400,
    body: JSON.stringify({
      error: { code: 400, message: "Invalid JSON payload", status: "INVALID_ARGUMENT" },
    }),
  },
  {
    name: "http-500-no-json",
    status: 500,
    body: "Internal error",
  },
  { name: "abort-before", abort: "before" },
  {
    name: "empty-candidates",
    sse: [record({ candidates: [] }), chunk([textPart("ok")], "STOP")].join(""),
  },
  {
    name: "thought-signature-on-toolcall-part",
    context: TOOL_CONTEXT,
    sse: [
      chunk([{ functionCall: { name: "read", args: {} }, thoughtSignature: "c2lnZWQ" }], "STOP"),
    ].join(""),
  },
  {
    name: "retry-429-over-cap-61",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["retry-after", "61"]],
        body: JSON.stringify({
          error: { code: 429, message: "first limit", status: "RESOURCE_EXHAUSTED" },
        }),
      },
      {
        status: 429,
        headers: [["retry-after", "61"]],
        body: JSON.stringify({
          error: { code: 429, message: "second limit", status: "RESOURCE_EXHAUSTED" },
        }),
      },
    ],
  },
  {
    name: "retry-429-over-cap-120",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["retry-after", "120"]],
        body: JSON.stringify({
          error: { code: 429, message: "first limit", status: "RESOURCE_EXHAUSTED" },
        }),
      },
      {
        status: 429,
        headers: [["retry-after", "120"]],
        body: JSON.stringify({
          error: { code: 429, message: "second limit", status: "RESOURCE_EXHAUSTED" },
        }),
      },
    ],
  },
  {
    name: "retry-429-no-retries",
    maxRetries: 0,
    responses: [
      {
        status: 429,
        headers: [["retry-after", "120"]],
        body: JSON.stringify({
          error: { code: 429, message: "limit", status: "RESOURCE_EXHAUSTED" },
        }),
      },
    ],
  },
  {
    name: "retry-429-then-success",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["retry-after", "120"]],
        body: JSON.stringify({
          error: { code: 429, message: "limit", status: "RESOURCE_EXHAUSTED" },
        }),
      },
      { sse: chunk([textPart("recovered")], "STOP") },
    ],
  },
  {
    name: "retry-429-cancel-on-response",
    maxRetries: 1,
    abort: "on-response",
    responses: [
      {
        status: 429,
        body: JSON.stringify({
          error: { code: 429, message: "limit", status: "RESOURCE_EXHAUSTED" },
        }),
      },
      { sse: chunk([textPart("ok")], "STOP") },
    ],
  },
  {
    name: "retry-status-408-then-success",
    maxRetries: 1,
    responses: [
      {
        status: 408,
        body: JSON.stringify({
          error: { code: 408, message: "timeout", status: "DEADLINE_EXCEEDED" },
        }),
      },
      { sse: chunk([textPart("ok")], "STOP") },
    ],
  },
  {
    name: "retry-status-409-then-success",
    maxRetries: 1,
    responses: [
      {
        status: 409,
        body: JSON.stringify({ error: { code: 409, message: "conflict", status: "ABORTED" } }),
      },
      { sse: chunk([textPart("ok")], "STOP") },
    ],
  },
  {
    name: "retry-status-500-then-success",
    maxRetries: 1,
    responses: [
      {
        status: 500,
        body: JSON.stringify({ error: { code: 500, message: "server error", status: "INTERNAL" } }),
      },
      { sse: chunk([textPart("ok")], "STOP") },
    ],
  },
  {
    name: "no-retry-status-400",
    maxRetries: 1,
    responses: [
      {
        status: 400,
        body: JSON.stringify({
          error: { code: 400, message: "bad request", status: "INVALID_ARGUMENT" },
        }),
      },
      { sse: chunk([textPart("ok")], "STOP") },
    ],
  },
  {
    name: "retry-429-ignores-x-should-retry-false",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["x-should-retry", "false"]],
        body: JSON.stringify({
          error: { code: 429, message: "limit", status: "RESOURCE_EXHAUSTED" },
        }),
      },
      { sse: chunk([textPart("ok")], "STOP") },
    ],
  },
  {
    name: "retry-429-malformed-json",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [
          ["content-type", "application/json"],
          ["retry-after", "1"],
        ],
        body: "not json",
      },
      { sse: chunk([textPart("ok")], "STOP") },
    ],
  },
  {
    name: "retry-429-malformed-json-repeated-content-type",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [
          ["content-type", "text/plain"],
          ["content-type", "application/json"],
          ["retry-after", "1"],
        ],
        body: "not json",
      },
      { sse: chunk([textPart("ok")], "STOP") },
    ],
  },
  {
    name: "retry-429-bom-0",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        body: JSON.stringify({
          error: { code: 429, message: "limit", status: "RESOURCE_EXHAUSTED" },
        }),
      },
      { sse: chunk([textPart("ok")], "STOP") },
    ],
  },
  {
    name: "retry-429-bom-1",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        body: `\uFEFF${JSON.stringify({ error: { code: 429, message: "limit", status: "RESOURCE_EXHAUSTED" } })}`,
      },
      { sse: chunk([textPart("ok")], "STOP") },
    ],
  },
  {
    name: "retry-429-bom-2",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        body: `\uFEFF\uFEFF${JSON.stringify({ error: { code: 429, message: "limit", status: "RESOURCE_EXHAUSTED" } })}`,
      },
      { sse: chunk([textPart("ok")], "STOP") },
    ],
  },
  {
    name: "retry-429-bom-3",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        body: `\uFEFF\uFEFF\uFEFF${JSON.stringify({ error: { code: 429, message: "limit", status: "RESOURCE_EXHAUSTED" } })}`,
      },
      { sse: chunk([textPart("ok")], "STOP") },
    ],
  },
  {
    name: "retry-429-text-no-retries",
    maxRetries: 0,
    responses: [
      {
        status: 429,
        statusText: "Too Many Requests",
        headers: [["content-type", "text/plain"]],
        body: "rate limited",
      },
    ],
  },
  {
    name: "retry-429-text-one-retry",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        statusText: "Too Many Requests",
        headers: [["content-type", "text/plain"]],
        body: "rate limited",
      },
      { sse: chunk([textPart("ok")], "STOP") },
    ],
  },
  {
    name: "sse-error-chunk-no-http-retry",
    maxRetries: 1,
    responses: [
      {
        sse: `data: ${JSON.stringify({ error: { code: 503, status: "UNAVAILABLE", message: "overloaded" } })}\r\n\r\n`,
      },
    ],
  },
  {
    name: "connection-failure-no-retry-even-with-budget",
    maxRetries: 1,
    responses: [{ fetchError: "fetch failed" }, { sse: chunk([textPart("ok")], "STOP") }],
  },
];

function respondEntry(entry: ScriptedResponse): Response {
  const headers = new Headers();
  if (entry.headers !== undefined) {
    for (const [name, value] of entry.headers) {
      headers.append(name, value);
    }
  }
  if (!headers.has("content-type")) {
    headers.set(
      "content-type",
      entry.status === undefined ? "text/event-stream" : "application/json",
    );
  }
  return new Response(entry.status === undefined ? (entry.sse ?? "") : (entry.body ?? ""), {
    status: entry.status ?? 200,
    ...(entry.statusText === undefined ? {} : { statusText: entry.statusText }),
    headers,
  });
}

function respond(testCase: Case): Response {
  if (testCase.status !== undefined) {
    return new Response(testCase.body ?? "", {
      status: testCase.status,
      headers: { "content-type": "application/json" },
    });
  }
  return new Response(testCase.sse ?? "", {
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

const results: Array<Record<string, unknown>> = [];
for (const testCase of CASES) {
  let requestCount = 0;
  // oxlint-disable-next-line require-await -- fetch must return a promise; the response is ready
  const fetch: typeof globalThis.fetch = async () => {
    const index = requestCount;
    requestCount += 1;
    if (testCase.responses !== undefined) {
      const entry = testCase.responses[Math.min(index, testCase.responses.length - 1)] ?? {};
      if (entry.fetchError !== undefined) {
        throw new TypeError(entry.fetchError);
      }
      return respondEntry(entry);
    }
    return respond(testCase);
  };
  const controller = new AbortController();
  if (testCase.abort === "before") {
    controller.abort();
  }
  const providerEvents: Array<Record<string, unknown>> = [];
  const responseCallbacks: Array<{ status: number; headers: Record<string, string> }> = [];
  const stream = streamGoogle(
    MODEL,
    normalizeContext(
      // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- case contexts are handwritten Context literals
      (testCase.context ?? CONTEXT) as Context,
    ),
    {
      apiKey: "google-test-key",
      maxRetries: testCase.maxRetries ?? 0,
      ...(testCase.maxRetryDelayMs === undefined
        ? {}
        : { maxRetryDelayMs: testCase.maxRetryDelayMs }),
      fetch,
      signal: controller.signal,
      onResponse: (metadata: { status: number; headers: Record<string, string> }) => {
        responseCallbacks.push({ status: metadata.status, headers: metadata.headers });
        if (testCase.abort === "on-response" && metadata.status >= 400) {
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
  const { diagnostics } = message as { diagnostics?: Array<Record<string, unknown>> };
  if (Array.isArray(diagnostics)) {
    for (const diagnostic of diagnostics) {
      delete diagnostic["timestamp"];
    }
  }
  // Tool-call ids the adapter generates embed the wall clock; normalize them.
  const scrub = (value: unknown): unknown => {
    if (Array.isArray(value)) {
      return value.map(scrub);
    }
    if (typeof value === "object" && value !== null) {
      const out: Record<string, unknown> = {};
      for (const [key, entry] of Object.entries(value)) {
        out[key] = scrub(entry);
      }
      return out;
    }
    if (typeof value === "string" && /^read_\d+_\d+$/.test(value)) {
      return "read_<ts>_<n>";
    }
    return value;
  };
  results.push(
    // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- scrub preserves the shape
    scrub({
      ...testCase,
      requestCount,
      responseCallbacks,
      events,
      providerEvents,
      message,
    }) as Record<string, unknown>,
  );
}

const document = {
  generator: {
    script: "scripts/parity/generate-google-stream.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  },
  model: MODEL,
  context: CONTEXT,
  cases: results,
};
const target = "vectors/ai/google-stream.json";
writeFileSync(target, `${JSON.stringify(document, null, 2)}\n`);
console.log(`${target}: ${results.length} cases`);
