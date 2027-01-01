// Parity vectors for the anthropic-messages response side (AI-API-ANTHROPIC):
// scripted SSE bodies and error responses run through the published adapter's
// `stream`; each case records the events (without `partial`, except the
// push-time `partial` of `toolcall_start`) and the final message. Run with
// `node scripts/parity/generate-anthropic-stream.ts`.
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
  statusText?: string;
  body?: string;
  sse?: string;
  headers?: Array<[string, string]>;
  fetchError?: string;
};

type Case = {
  name: string;
  provider?: string;
  apiKey?: string;
  claudeCodeToolNames?: boolean;
  /** Provider-wide `AnthropicMessagesSettings`; the request option wins. */
  settings?: { claudeCodeToolNames?: boolean };
  context?: unknown;
  sse?: string;
  status?: number;
  body?: string;
  responses?: ScriptedResponse[];
  maxRetries?: number;
  maxRetryDelayMs?: number;
  abort?: "before" | "on-response" | "on-success";
};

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
  {
    name: "retry-429-over-cap-61",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["retry-after", "61"]],
        body: JSON.stringify({ message: "rate limited" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-429-over-cap-120",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["retry-after", "120"]],
        body: JSON.stringify({ message: "rate limited" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-429-no-retries",
    maxRetries: 0,
    responses: [
      {
        status: 429,
        headers: [["retry-after", "120"]],
        body: JSON.stringify({ message: "rate limited" }),
      },
    ],
  },
  {
    name: "retry-429-then-success",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["retry-after-ms", "1"]],
        body: JSON.stringify({ message: "rate limited" }),
      },
      { sse: [start(), ...text(0, ["recovered"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-429-exhausted",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["retry-after-ms", "1"]],
        body: JSON.stringify({ message: "first limit" }),
      },
      {
        status: 429,
        headers: [["retry-after-ms", "1"]],
        body: JSON.stringify({ message: "second limit" }),
      },
    ],
  },
  {
    name: "retry-429-cancel-on-response",
    maxRetries: 1,
    abort: "on-response",
    responses: [
      {
        status: 429,
        headers: [["retry-after-ms", "1"]],
        body: JSON.stringify({ message: "rate limited" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-429-then-success-cancel-on-success",
    maxRetries: 1,
    abort: "on-success",
    responses: [
      {
        status: 429,
        headers: [["retry-after-ms", "1"]],
        body: JSON.stringify({ message: "rate limited" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-status-408-then-success",
    maxRetries: 1,
    responses: [
      {
        status: 408,
        headers: [["retry-after-ms", "1"]],
        body: JSON.stringify({ message: "timeout" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-status-409-then-success",
    maxRetries: 1,
    responses: [
      {
        status: 409,
        headers: [["retry-after-ms", "1"]],
        body: JSON.stringify({ message: "conflict" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-status-500-then-success",
    maxRetries: 1,
    responses: [
      {
        status: 500,
        headers: [["retry-after-ms", "1"]],
        body: JSON.stringify({ message: "server error" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "no-retry-status-400",
    maxRetries: 1,
    responses: [
      {
        status: 400,
        body: JSON.stringify({
          type: "error",
          error: { type: "invalid_request_error", message: "bad request" },
        }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-x-should-retry-true-on-400",
    maxRetries: 1,
    responses: [
      {
        status: 400,
        headers: [
          ["x-should-retry", "true"],
          ["retry-after-ms", "1"],
        ],
        body: JSON.stringify({ message: "retry me" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-x-should-retry-false-on-429",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["x-should-retry", "false"]],
        body: JSON.stringify({ message: "stop retrying" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-repeated-headers-and-x-should-retry-false-true",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [
          ["x-should-retry", "false"],
          ["x-should-retry", "true"],
          ["x-repeat", "first"],
          ["x-repeat", "second"],
          ["set-cookie", "a=1"],
          ["set-cookie", "b=2"],
          ["retry-after-ms", "1"],
        ],
        body: JSON.stringify({ message: "rate limited" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "error-falsy-message-zero",
    maxRetries: 0,
    responses: [{ status: 400, body: JSON.stringify({ message: 0 }) }],
  },
  {
    name: "error-falsy-message-empty",
    maxRetries: 0,
    responses: [{ status: 400, body: JSON.stringify({ message: "" }) }],
  },
  {
    name: "error-falsy-message-false",
    maxRetries: 0,
    responses: [{ status: 400, body: JSON.stringify({ message: false }) }],
  },
  {
    name: "error-falsy-message-null",
    maxRetries: 0,
    responses: [{ status: 400, body: JSON.stringify({ message: null }) }],
  },
  {
    name: "error-truthy-message-string",
    maxRetries: 0,
    responses: [{ status: 400, body: JSON.stringify({ message: "quota exceeded", extra: 1 }) }],
  },
  {
    name: "retry-429-malformed-json",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["retry-after-ms", "1"]],
        body: "not json",
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-429-bom-0",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["retry-after-ms", "1"]],
        body: JSON.stringify({ message: "rate limited" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-429-bom-1",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["retry-after-ms", "1"]],
        body: `\uFEFF${JSON.stringify({ message: "rate limited" })}`,
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-429-bom-2",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["retry-after-ms", "1"]],
        body: `\uFEFF\uFEFF${JSON.stringify({ message: "rate limited" })}`,
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "error-bom-2-parsed",
    maxRetries: 0,
    responses: [
      {
        status: 429,
        body: `\uFEFF\uFEFF${JSON.stringify({ message: "rate limited" })}`,
      },
    ],
  },
  {
    name: "retry-429-bom-3",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["retry-after-ms", "1"]],
        body: `\uFEFF\uFEFF\uFEFF${JSON.stringify({ message: "rate limited" })}`,
      },
      {
        status: 429,
        headers: [["retry-after-ms", "1"]],
        body: `\uFEFF\uFEFF\uFEFF${JSON.stringify({ message: "rate limited" })}`,
      },
    ],
  },
  {
    name: "eof-error-lf-0",
    maxRetries: 1,
    responses: [{ sse: "event: error\ndata: overloaded" }],
  },
  {
    name: "eof-error-lf-1",
    maxRetries: 1,
    responses: [{ sse: "event: error\ndata: overloaded\n" }],
  },
  {
    name: "eof-error-lf-2",
    maxRetries: 1,
    responses: [{ sse: "event: error\ndata: overloaded\n\n" }],
  },
  {
    name: "connection-failure-no-retries",
    maxRetries: 0,
    responses: [{ fetchError: "fetch failed" }],
  },
  {
    name: "connection-failure-one-retry",
    maxRetries: 1,
    responses: [{ fetchError: "fetch failed" }, { fetchError: "fetch failed" }],
  },
  {
    name: "retry-429-repeated-retry-after-over-cap",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [
          ["retry-after", "120"],
          ["retry-after", "120"],
        ],
        body: JSON.stringify({ message: "rate limited" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-429-repeated-retry-after-ms-over-cap",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [
          ["retry-after-ms", "120000"],
          ["retry-after-ms", "120000"],
        ],
        body: JSON.stringify({ message: "rate limited" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-429-repeated-retry-after-within-cap-exceeds-custom-cap",
    maxRetries: 1,
    maxRetryDelayMs: 4000,
    responses: [
      {
        status: 429,
        headers: [
          ["retry-after", "5"],
          ["retry-after", "5"],
        ],
        body: JSON.stringify({ message: "rate limited" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-429-repeated-retry-after-ms-first-wins",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [
          ["retry-after-ms", "1"],
          ["retry-after-ms", "120000"],
        ],
        body: JSON.stringify({ message: "rate limited" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-429-nonfinite-retry-after-infinity",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["retry-after", "Infinity"]],
        body: JSON.stringify({ message: "rate limited" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-429-nonfinite-retry-after-inf",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["retry-after", "inf"]],
        body: JSON.stringify({ message: "rate limited" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-429-overflow-retry-after-uses-backoff",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [["retry-after", "1e308"]],
        body: JSON.stringify({ message: "rate limited" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
  },
  {
    name: "retry-429-nonfinite-retry-after-ms-falls-through",
    maxRetries: 1,
    responses: [
      {
        status: 429,
        headers: [
          ["retry-after-ms", "Infinity"],
          ["retry-after", "120"],
        ],
        body: JSON.stringify({ message: "rate limited" }),
      },
      { sse: [start(), ...text(0, ["ok"]), messageDelta("end_turn"), stop].join("") },
    ],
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
  const model = testCase.provider === undefined ? MODEL : { ...MODEL, provider: testCase.provider };
  const controller = new AbortController();
  if (testCase.abort === "before") {
    controller.abort();
  }
  const providerEvents: Array<Record<string, unknown>> = [];
  const responseCallbacks: Array<{ status: number; headers: Record<string, string> }> = [];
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
      onResponse: (metadata: { status: number; headers: Record<string, string> }) => {
        responseCallbacks.push({ status: metadata.status, headers: metadata.headers });
        if (testCase.abort === "on-response" && metadata.status >= 400) {
          controller.abort();
        } else if (
          testCase.abort === "on-success" &&
          metadata.status >= 200 &&
          metadata.status < 300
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
  // Diagnostic timestamps are wall-clock, like `timestamp`/`durationMs`.
  const { diagnostics } = message as { diagnostics?: Array<Record<string, unknown>> };
  if (Array.isArray(diagnostics)) {
    for (const diagnostic of diagnostics) {
      delete diagnostic["timestamp"];
    }
  }
  results.push({
    ...testCase,
    requestCount,
    responseCallbacks,
    events,
    providerEvents,
    message,
  });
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
};
const target = "vectors/ai/anthropic-stream.json";
writeFileSync(target, `${JSON.stringify(document, null, 2)}\n`);
console.log(`${target}: ${results.length} cases`);
