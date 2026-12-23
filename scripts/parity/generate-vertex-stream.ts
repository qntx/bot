// Parity vectors for the google-vertex response side (AI-API-VERTEX): scripted
// SSE bodies and error responses run through the published adapter's `stream`
// on the vertex API-key auth path; each case records the events (without
// `partial`, except the push-time `partial` of `toolcall_start`) and the final
// message. Run with `node scripts/parity/generate-vertex-stream.ts`.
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
  pathToFileURL(join(piAiDir, "dist/api/google-vertex.js")).href
);
if (!isStreamModule(googleModule)) {
  throw new Error("google-vertex dist module has no stream export");
}
const streamVertex = googleModule.stream;

const MODEL = {
  id: "gemini-2.5-flash",
  name: "Flash",
  api: "google-vertex",
  provider: "google-vertex",
  baseUrl: "https://aiplatform.googleapis.com",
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

type Case = {
  name: string;
  context?: unknown;
  sse?: string;
  status?: number;
  body?: string;
  abort?: "before";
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
];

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
  // oxlint-disable-next-line require-await -- fetch must return a promise; the response is ready
  const fetch: typeof globalThis.fetch = async () => respond(testCase);
  const controller = new AbortController();
  if (testCase.abort === "before") {
    controller.abort();
  }
  const providerEvents: Array<Record<string, unknown>> = [];
  const stream = streamVertex(
    MODEL,
    normalizeContext(
      // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- case contexts are handwritten Context literals
      (testCase.context ?? CONTEXT) as Context,
    ),
    {
      apiKey: "google-test-key",
      maxRetries: 0,
      fetch,
      signal: controller.signal,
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
  // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- scrub preserves the shape
  results.push(scrub({ ...testCase, events, providerEvents, message }) as Record<string, unknown>);
}

const document = {
  generator: {
    script: "scripts/parity/generate-vertex-stream.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  },
  model: MODEL,
  context: CONTEXT,
  cases: results,
};
const target = "vectors/ai/vertex-stream.json";
writeFileSync(target, `${JSON.stringify(document, null, 2)}\n`);
console.log(`${target}: ${results.length} cases`);
