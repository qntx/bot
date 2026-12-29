// Parity vectors for the google-generative-ai response side (AI-API-GOOGLE):
// scripted SSE bodies and error responses run through the published adapter's
// `stream`; each case records the events (without `partial`, except the
// push-time `partial` of `toolcall_start`), onResponse calls, request count
// and the final message. Run with `node scripts/parity/generate-google-stream.ts`.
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
  contentType?: string;
  body?: string;
  sse?: string;
  headers?: Record<string, string>;
};

type Case = ScriptedResponse & {
  name: string;
  context?: unknown;
  responses?: ScriptedResponse[];
  maxRetries?: number;
  abort?: "before" | "on-response" | "on-success";
};

const limited = (headers: Record<string, string>, message = "busy") => ({
  status: 429,
  headers,
  body: JSON.stringify({ error: { code: 429, message, status: "RESOURCE_EXHAUSTED" } }),
});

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
  {
    name: "http-429-malformed-json-with-retry",
    status: 429,
    headers: { "retry-after": "61" },
    body: "Internal error",
    maxRetries: 1,
  },
  {
    name: "http-429-malformed-json-repeated-content-type",
    status: 429,
    contentType: "text/plain",
    headers: { "content-type": "application/json" },
    body: "Internal error",
    maxRetries: 1,
  },
  ...[0, 1, 2, 3].map((count) => ({
    name: `http-429-leading-boms-${count}`,
    responses: [
      {
        status: 429,
        body: "\uFEFF".repeat(count) + JSON.stringify({ error: { message: "busy" } }),
      },
      { sse: chunk(undefined, "STOP") },
    ],
    maxRetries: 1,
  })),
  ...[0, 1].map((maxRetries) => ({
    name: `http-429-text-retries-${maxRetries}`,
    maxRetries,
    responses: Array.from({ length: maxRetries + 1 }, () => ({
      status: 429,
      statusText: "Too Many Requests",
      contentType: "text/plain",
      body: "\uFEFFbusy",
    })),
  })),
  ...[61, 120].map((seconds) => ({
    name: `http-429-retry-delay-over-cap-${seconds}`,
    responses: [limited({ "retry-after": String(seconds) }), limited({}, "still busy")],
    maxRetries: 1,
  })),
  {
    name: "http-429-abort-on-success",
    responses: [limited({}), { sse: "" }],
    maxRetries: 1,
    abort: "on-success",
  },
  { name: "http-429-no-retries", ...limited({ "retry-after": "61" }) },
  {
    name: "http-429-cancel-on-response",
    ...limited({}),
    maxRetries: 1,
    abort: "on-response",
  },
  ...[false, true].map((veto) => ({
    name: veto ? "http-429-x-should-retry-false" : "http-429-retry-then-success",
    responses: [
      limited(veto ? { "x-should-retry": "false" } : {}),
      { sse: chunk([textPart("recovered")], "STOP") },
    ],
    maxRetries: 1,
  })),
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
];

function respond(script: ScriptedResponse): Response {
  if (script.status !== undefined) {
    const headers = new Headers({ "content-type": script.contentType ?? "application/json" });
    for (const [name, value] of Object.entries(script.headers ?? {})) {
      headers.append(name, value);
    }
    return new Response(script.body ?? "", {
      status: script.status,
      statusText: script.statusText ?? "",
      headers,
    });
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

const results: unknown[] = [];
for (const testCase of CASES) {
  const scripts = testCase.responses ?? [testCase];
  let requestCount = 0;
  // oxlint-disable-next-line require-await -- fetch must return a promise; the response is ready
  const fetch: typeof globalThis.fetch = async () => {
    const script = scripts[requestCount];
    requestCount += 1;
    if (!script) {
      throw new Error(`Unexpected fetch for ${testCase.name}`);
    }
    const response = respond(script);
    // Google has no SDK success callback. Cancel at the transport boundary.
    if (testCase.abort === "on-success" && response.ok) {
      controller.abort();
    }
    return response;
  };
  const controller = new AbortController();
  if (testCase.abort === "before") {
    controller.abort();
  }
  const providerEvents: Array<Record<string, unknown>> = [];
  const responseCalls: Array<Record<string, unknown>> = [];
  const stream = streamGoogle(
    MODEL,
    normalizeContext(
      // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- case contexts are handwritten Context literals
      (testCase.context ?? CONTEXT) as Context,
    ),
    {
      apiKey: "google-test-key",
      maxRetries: testCase.maxRetries ?? 0,
      fetch,
      signal: controller.signal,
      onResponse: (response: Record<string, unknown>) => {
        responseCalls.push(response);
        if (testCase.abort === "on-response") {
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
    scrub({ ...testCase, events, providerEvents, responseCalls, requestCount, message }),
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
