/**
 * `generate-codex-stream.ts` — response-side vectors for the Codex Responses SSE transport.
 * Scripted responses run through pi's real dist `stream`/`streamSimple`; each case records
 * normalized events, original provider events, callback metadata, decompressed requests, request
 * count and the final message. Retry cases script more than one response. Run with Node.
 */
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { zstdDecompressSync } from "node:zlib";

import { normalizeContext } from "@earendil-works/pi-ai";
import type { Context, UserMessage } from "@earendil-works/pi-ai";

type Json = Record<string, unknown>;
type StreamResult = AsyncIterable<Record<string, unknown>> & {
  result: () => Promise<Record<string, unknown>>;
  push: (event: Record<string, unknown>) => void;
};
type StreamFn = (
  model: unknown,
  context: unknown,
  options: Record<string, unknown>,
) => StreamResult;
type CodexModule = { stream: StreamFn; streamSimple: StreamFn };

function isCodexModule(value: unknown): value is CodexModule {
  return (
    typeof value === "object" &&
    value !== null &&
    "stream" in value &&
    typeof value.stream === "function" &&
    "streamSimple" in value &&
    typeof value.streamSimple === "function"
  );
}

const piAiDir = dirname(dirname(fileURLToPath(import.meta.resolve("@earendil-works/pi-ai"))));
const codexModule: unknown = await import(
  pathToFileURL(join(piAiDir, "dist/api/openai-codex-responses.js")).href
);
if (!isCodexModule(codexModule)) {
  throw new Error("openai-codex-responses dist module has no stream exports");
}

const account = "synthetic";
const payload = btoa(
  JSON.stringify({ "https://api.openai.com/auth": { chatgpt_account_id: account } }),
);
const apiKey = `header.${payload}.signature`;
const user: UserMessage = { role: "user", content: "hi", timestamp: 0 };
const CONTEXT: Context = { messages: [user] };
const TOOL_CONTEXT: Context = {
  messages: [user],
  tools: [
    {
      name: "read",
      description: "read a file",
      parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
    },
  ],
};

const model = (overrides: Json = {}): Json => ({
  id: "gpt-5.2-codex",
  name: "GPT-5.2 Codex",
  api: "openai-codex-responses",
  provider: "openai-codex",
  baseUrl: "https://chatgpt.invalid/backend-api",
  input: ["text"],
  cost: { input: 1, output: 2, cacheRead: 0.5, cacheWrite: 1.5 },
  reasoning: true,
  contextWindow: 400_000,
  maxTokens: 128_000,
  ...overrides,
});

/** One SSE record. Codex parses the data lines; an event line is not needed. */
const record = (data: Json): string => `data: ${JSON.stringify(data)}\n\n`;
/** One JSON record split over several SSE data lines. */
const multiLineRecord = (data: Json): string =>
  `${JSON.stringify(data, null, 2)
    .split("\n")
    .map((line) => `data: ${line}`)
    .join("\n")}\n\n`;
const sse = (...records: string[]) => records.join("");
const created = record({
  type: "response.created",
  response: { id: "resp_codex", status: "in_progress" },
});
const added = (outputIndex: number, item: Json) =>
  record({ type: "response.output_item.added", output_index: outputIndex, item });
const itemDone = (outputIndex: number, item: Json) =>
  record({ type: "response.output_item.done", output_index: outputIndex, item });
const delta = (type: string, outputIndex: number, value: string) =>
  record({ type, output_index: outputIndex, delta: value });
const USAGE = {
  input_tokens: 100,
  output_tokens: 20,
  total_tokens: 120,
  input_tokens_details: { cached_tokens: 10 },
};
const terminal = (type: string, response: Json = {}, endTurn?: boolean) =>
  record({
    type,
    response: {
      id: "resp_codex",
      status: "completed",
      output: [],
      usage: USAGE,
      ...response,
      ...(endTurn === undefined ? {} : { end_turn: endTurn }),
    },
  });
const completed = (response: Json = {}, endTurn?: boolean) =>
  terminal("response.completed", response, endTurn);
const done = (response: Json = {}, endTurn?: boolean) =>
  terminal("response.done", response, endTurn);
const emptyMessage = (id: string) => ({
  type: "message",
  id,
  role: "assistant",
  status: "in_progress",
  content: [],
});
const messageItem = (id: string, text: string) => ({
  ...emptyMessage(id),
  status: "completed",
  content: [{ type: "output_text", text, annotations: [] }],
});
const textReply = (text: string) =>
  sse(
    added(0, emptyMessage("msg_1")),
    delta("response.output_text.delta", 0, text),
    itemDone(0, messageItem("msg_1", text)),
  );
const functionCall = (extra: Json = {}) => ({
  type: "function_call",
  id: "fc_1",
  call_id: "call_1",
  name: "read",
  arguments: "",
  status: "in_progress",
  ...extra,
});
const reasoning = (id: string, extra: Json = {}) => ({
  type: "reasoning",
  id,
  summary: [],
  ...extra,
});

type ScriptedResponse = {
  status?: number;
  body?: string;
  sse?: string;
  headers?: Record<string, string | string[]>;
  delayMs?: number;
};
type Case = {
  name: string;
  model: Json;
  context?: Context;
  simple?: boolean;
  options?: Json;
  responses: ScriptedResponse[];
  abort?: "before" | "on-response" | "during-retry-sleep";
};
const responseCase = (
  name: string,
  responses: ScriptedResponse[],
  extra: Partial<Case> = {},
): Case => {
  const options =
    name === "default-zero-retries" ? extra.options : { maxRetries: 0, ...extra.options };
  return {
    name,
    model: model(),
    responses,
    ...extra,
    ...(options === undefined ? {} : { options }),
  };
};
const successResponses = (body: string): ScriptedResponse[] => [{ sse: body }];
const TEXT = successResponses(sse(created, textReply("Hello"), done({}, true)));
const SUCCESS = sse(created, textReply("recovered"), completed());

const CASES: Case[] = [
  responseCase("text-usage-end-turn", TEXT),
  responseCase("byte-string-header", TEXT, { options: { headers: { "x-latin": "latin-ÿ" } } }),
  ...[204, 205].map((status) =>
    responseCase(`no-body-${status}`, [{ status }], { options: { maxRetries: 1 } }),
  ),
  responseCase("empty-body-200", successResponses("")),
  responseCase("repeated-set-cookie", [
    { sse: completed(), headers: { "set-cookie": ["a=1", "b=2"], "x-list": ["a", "b"] } },
  ]),
  ...["done", "completed", "incomplete"].flatMap((kind) =>
    [undefined, null].flatMap((response) =>
      [false, true].map((withCall) =>
        responseCase(
          `terminal-${kind}-${String(response)}${withCall ? "-after-call" : ""}`,
          successResponses(
            sse(
              withCall ? itemDone(0, functionCall({ arguments: "{}", status: "completed" })) : "",
              record({ type: `response.${kind}`, response }),
              completed(),
            ),
          ),
          { options: { maxRetries: 1 } },
        ),
      ),
    ),
  ),
  ...[1, 2, 3, 4, 5].map((count) =>
    responseCase(
      `usage-limit-leading-bom-${count}`,
      [
        {
          status: 400,
          body: "\uFEFF".repeat(count) + JSON.stringify({ error: { code: "usage_limit_reached" } }),
        },
      ],
      { options: { maxRetries: 1 } },
    ),
  ),
  responseCase("denial-composite-message", [
    { status: 400, body: JSON.stringify({ error: { message: [null, ["invalid"], {}] } }) },
  ]),
  ...["code", "type"].map((key) =>
    responseCase(
      `usage-limit-array-${key}`,
      [
        {
          status: 400,
          body: JSON.stringify({ error: { [key]: ["usage_limit_reached"], message: "bad" } }),
        },
      ],
      { options: { maxRetries: 1 } },
    ),
  ),
  ...Object.entries({
    object: {},
    empty: [],
    nested: [[1], null],
    number: [1],
    throws: [{ toString: 1 }],
  }).map(([name, reset]) =>
    responseCase(`usage-limit-reset-${name}`, [
      { status: 429, body: JSON.stringify({ error: { resets_at: reset } }) },
    ]),
  ),
  responseCase("usage-limit-code-throws", [
    { status: 429, body: JSON.stringify({ error: { code: { toString: null } } }) },
  ]),
  responseCase("usage-limit-unicode-fold", [
    {
      status: 400,
      body: JSON.stringify({ error: { code: "uſage_limit_reached", message: "bad" } }),
    },
  ]),
  ...Object.entries({
    cr: "rate\rlimit",
    line: "rate\u2028limit",
    astral: "rate😀limit",
    fold: "ſervice unavailable",
  }).map(([name, body]) =>
    responseCase(`retry-js-${name}`, [{ status: 400, body, headers: { "retry-after": "61" } }], {
      options: { maxRetries: 1 },
    }),
  ),
  responseCase(
    "terminal-js-fold",
    [{ status: 429, body: "inſufficient_quota", headers: { "retry-after": "61" } }],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "repeated-retry-after-ms",
    [{ status: 503, headers: { "retry-after-ms": ["1", "2"], "retry-after": "61" } }],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "usage-limit-plan-echo",
    [{ status: 429, body: JSON.stringify({ error: { plan_type: "MiXeD-Marker" } }) }],
    { options: { headers: { "x-plan": "MiXeD-Marker" } } },
  ),
  responseCase(
    "usage-limit-plan-number",
    [
      {
        status: 400,
        body: JSON.stringify({
          error: { code: "usage_limit_reached", plan_type: 42, message: "not selected" },
        }),
      },
    ],
    { options: { maxRetries: 1 } },
  ),
  ...["", "q"].map((suffix) =>
    responseCase(`usage-limit-radix-overflow${suffix}`, [
      {
        status: 429,
        body: JSON.stringify({ error: { resets_at: `0x${"f".repeat(257)}${suffix}` } }),
      },
    ]),
  ),
  responseCase(
    "missing-type-blank-and-done-skipped",
    successResponses(
      sse(
        "\n\n",
        record({ output_index: 0, note: "no type" }),
        "data: [DONE]\n\n",
        textReply("hi"),
        completed(),
      ),
    ),
  ),
  responseCase(
    "multi-line-data-and-utf8",
    successResponses(
      sse(
        created,
        added(0, emptyMessage("msg_1")),
        multiLineRecord({ type: "response.output_text.delta", output_index: 0, delta: "héllo 🦀" }),
        itemDone(0, messageItem("msg_1", "héllo 🦀")),
        completed(),
      ),
    ),
  ),
  responseCase(
    "completed-unknown-status-normalized",
    successResponses(sse(completed({ status: "provider-specific" }))),
  ),
  responseCase(
    "incomplete-max-output-end-turn-false",
    successResponses(
      sse(
        textReply("cut"),
        terminal(
          "response.incomplete",
          { status: "incomplete", incomplete_details: { reason: "max_output_tokens" } },
          false,
        ),
      ),
    ),
  ),
  responseCase(
    "function-call",
    successResponses(
      sse(
        added(0, functionCall()),
        delta("response.function_call_arguments.delta", 0, '{"path":"a.txt"}'),
        itemDone(0, functionCall({ arguments: '{"path":"a.txt"}', status: "completed" })),
        completed(),
      ),
    ),
    { context: TOOL_CONTEXT },
  ),
  responseCase(
    "reasoning-encrypted-backfill",
    successResponses(
      sse(
        added(0, reasoning("rs_1")),
        itemDone(0, reasoning("rs_1")),
        completed({ output: [reasoning("rs_1", { encrypted_content: "encrypted" })] }),
      ),
    ),
  ),
  responseCase(
    "flex-response-default-preserves-request",
    successResponses(sse(completed({ service_tier: "default" }))),
    { options: { serviceTier: "flex" } },
  ),
  responseCase("priority-pricing", successResponses(sse(completed({ service_tier: "priority" }))), {
    options: { serviceTier: "flex" },
  }),
  responseCase(
    "priority-gpt55-pricing",
    successResponses(sse(completed({ service_tier: "priority" }))),
    { model: model({ id: "gpt-5.5" }) },
  ),
  responseCase(
    "fast-pricing-unchanged",
    successResponses(sse(completed({ service_tier: "fast" }))),
  ),
  responseCase("simple-reasoning", TEXT, {
    simple: true,
    model: model({ compat: { supportsMidConvoEffort: true } }),
    options: { reasoning: "high" },
  }),
  responseCase(
    "error-event",
    successResponses(
      sse(
        textReply("partial"),
        record({ type: "error", code: "rate_limit", message: "Slow down" }),
      ),
    ),
  ),
  responseCase(
    "error-event-empty-message-uses-code",
    successResponses(sse(record({ type: "error", code: "rate_limit", message: "" }))),
  ),
  responseCase(
    "error-event-empty-fields-json-fallback",
    successResponses(sse(record({ type: "error", code: "", message: "" }))),
  ),
  responseCase(
    "nested-error-event",
    successResponses(
      sse(
        record({
          type: "error",
          error: { code: "nested_code", message: "Nested failure" },
        }),
      ),
    ),
  ),
  responseCase(
    "response-failed",
    successResponses(
      sse(
        textReply("partial"),
        record({
          type: "response.failed",
          response: {
            id: "resp_codex",
            status: "failed",
            error: { code: "server_error", message: "It broke" },
          },
        }),
      ),
    ),
  ),
  responseCase(
    "response-failed-empty-message-uses-fallback",
    successResponses(
      sse(
        record({
          type: "response.failed",
          response: {
            id: "resp_codex",
            status: "failed",
            error: { code: "server_error", message: "" },
          },
        }),
      ),
    ),
  ),
  responseCase(
    "terminal-stops-reading",
    successResponses(sse(completed(), record({ type: "error", message: "must not be read" }))),
  ),
  responseCase("no-terminal-event", successResponses(sse(textReply("hi")))),
  responseCase(
    "unfinished-tool-call",
    successResponses(
      sse(
        added(0, functionCall()),
        delta("response.function_call_arguments.delta", 0, "{"),
        completed(),
      ),
    ),
    { context: TOOL_CONTEXT },
  ),
  responseCase("malformed-json-record", successResponses(sse(textReply("hi"), "data: {oops\n\n"))),
  responseCase("error-event-json-fallback", successResponses(sse(record({ type: "error" })))),
  responseCase(
    "response-failed-fallback",
    successResponses(
      sse(
        record({
          type: "response.failed",
          response: { id: "resp_codex", status: "failed" },
        }),
      ),
    ),
  ),
  responseCase("no-retry-streamed-output", successResponses(sse(textReply("partial"))), {
    options: { maxRetries: 1 },
  }),
  responseCase(
    "retryable-text-first-branch",
    [{ status: 400, body: "service unavailable" }, { sse: SUCCESS }],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "exact-abort-message-not-retried",
    [
      { status: 400, body: JSON.stringify({ error: { message: "Request was aborted" } }) },
      { sse: SUCCESS },
    ],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "terminal-usage-limit-no-retry",
    [{ status: 429, body: "Monthly usage limit reached" }],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "abort-during-retry-sleep",
    [
      {
        status: 429,
        body: "rate limit",
        headers: { "retry-after-ms": "1000" },
      },
      { sse: SUCCESS },
    ],
    { options: { maxRetries: 1 }, abort: "during-retry-sleep" },
  ),
  responseCase(
    "simple-reasoning-error",
    [{ status: 400, body: JSON.stringify({ error: { message: "bad input" } }) }],
    {
      simple: true,
      model: model({ compat: { supportsMidConvoEffort: true } }),
      options: { reasoning: "high" },
    },
  ),
  responseCase("denied-non-json", [{ status: 403, body: "denied by workspace" }]),
  responseCase(
    "usage-limit-empty-code-falls-back-to-type",
    [
      {
        status: 400,
        body: JSON.stringify({
          error: {
            code: "",
            type: "usage_limit_reached",
            message: "backend wording",
            plan_type: "PRO",
          },
        }),
      },
    ],
    { options: { maxRetries: 1 } },
  ),
  responseCase("usage-limit-truthy-nonobject-error", [
    { status: 429, body: JSON.stringify({ error: "denied" }) },
  ]),
  responseCase(
    "usage-limit-plan",
    [
      {
        status: 429,
        body: JSON.stringify({
          error: {
            code: "usage_limit_reached",
            type: "usage_limit_reached",
            message: "backend wording",
            plan_type: "PRO",
          },
        }),
      },
    ],
    { options: { maxRetries: 2 } },
  ),
  responseCase(
    "usage-limit-reset",
    [
      {
        status: 429,
        body: JSON.stringify({
          error: {
            code: "usage_limit_reached",
            message: "backend wording",
            plan_type: "TEAM",
            resets_at: 1,
          },
        }),
      },
    ],
    { options: { maxRetries: 2 } },
  ),
  responseCase("usage-limit-reset-numeric-string", [
    {
      status: 429,
      body: JSON.stringify({
        error: {
          code: "usage_limit_reached",
          message: "backend wording",
          resets_at: "1",
        },
      }),
    },
  ]),
  responseCase(
    "retry-429-ms-header-preferred",
    [
      {
        status: 429,
        body: JSON.stringify({ error: { message: "rate limit" } }),
        headers: { "retry-after-ms": "1", "retry-after": "10" },
      },
      { sse: SUCCESS },
    ],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "retry-after-malformed-huge-date",
    [
      {
        status: 500,
        body: "temporary",
        headers: { "retry-after": "Sun, 06 Nov 9223372036854775807 08:49:37 GMT" },
      },
      { sse: SUCCESS },
    ],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "retry-after-iso-date-over-cap",
    [
      {
        status: 429,
        body: JSON.stringify({ error: { message: "busy" } }),
        headers: { "retry-after": "2099-01-01T00:00:00Z" },
      },
    ],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "retry-after-seconds-and-date",
    [
      {
        status: 500,
        body: "temporary",
        headers: { "retry-after-ms": "not-a-number", "retry-after": "0" },
      },
      {
        status: 503,
        body: "temporary",
        headers: { "retry-after": "Sun, 06 Nov 1994 08:49:37 GMT" },
      },
      { sse: SUCCESS },
    ],
    { options: { maxRetries: 3 } },
  ),
  responseCase(
    "friendly-400-retried-by-catch",
    [{ status: 400, body: JSON.stringify({ error: { message: "bad input" } }) }, { sse: SUCCESS }],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "friendly-400-final",
    [
      { status: 400, body: JSON.stringify({ error: { message: "bad input" } }) },
      { status: 400, body: JSON.stringify({ error: { message: "bad input" } }) },
    ],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "quota-exceeded-terminal-classification",
    [{ status: 429, body: "quota exceeded" }, { sse: SUCCESS }],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "retry-after-ms-empty-wins",
    [
      {
        status: 429,
        body: "rate limit",
        headers: { "retry-after-ms": "", "retry-after": "61" },
      },
      { sse: SUCCESS },
    ],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "retry-after-infinity-uses-exponential",
    [
      {
        status: 429,
        body: "rate limit",
        headers: { "retry-after": "Infinity" },
      },
      { sse: SUCCESS },
    ],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "retry-after-hex-over-cap",
    [
      {
        status: 429,
        body: "rate limit",
        headers: { "retry-after": "0x3d" },
      },
    ],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "retry-after-large-hex-over-cap",
    [
      {
        status: 429,
        body: "rate limit",
        headers: { "retry-after": "0x10000000000000000" },
      },
    ],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "retry-after-overflow-zero-cap",
    [
      {
        status: 429,
        body: "rate limit",
        headers: { "retry-after": "2147484" },
      },
      { sse: SUCCESS },
    ],
    { options: { maxRetries: 1, maxRetryDelayMs: 0 } },
  ),
  responseCase(
    "retry-delay-over-cap",
    [
      {
        status: 429,
        body: JSON.stringify({ error: { message: "busy" } }),
        headers: { "retry-after": "61" },
      },
    ],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "retry-delay-overridden-cap",
    [
      {
        status: 429,
        body: JSON.stringify({ error: { message: "busy" } }),
        headers: { "retry-after-ms": "2000" },
      },
    ],
    { options: { maxRetries: 1, maxRetryDelayMs: 1 } },
  ),
  responseCase(
    "timeout-retried-by-catch",
    [{ status: 500, body: "slow", delayMs: 100 }, { sse: SUCCESS }],
    { options: { maxRetries: 1, timeoutMs: 10 } },
  ),
  responseCase("timeout-final", [{ status: 500, body: "slow", delayMs: 100 }], {
    options: { timeoutMs: 10 },
  }),
  responseCase("timeout-zero-disabled", [{ sse: SUCCESS, delayMs: 20 }], {
    options: { timeoutMs: 0 },
  }),
  responseCase("default-zero-retries", [{ status: 503, body: "unavailable" }]),
  responseCase("abort-before-request", TEXT, { abort: "before" }),
  responseCase("abort-on-response", TEXT, { abort: "on-response" }),
  ...["max", "output", "tokens"].map((mode) =>
    responseCase(
      `incomplete-header-${mode}`,
      successResponses(
        sse(
          terminal("response.incomplete", {
            status: "incomplete",
            incomplete_details: { reason: "max_output_tokens" },
          }),
        ),
      ),
      { options: { headers: { "x-mode": mode } } },
    ),
  ),
  ...[
    ...["1", "01"].map((day) => `Thu, ${day} Jan 2099 00:00:00 GMT`),
    "Thu, 01 jAn 2099 00:00:00 GMT",
    ...["gmt", "GmT"].map((zone) => `Thu, 01 Jan 2099 00:00:00 ${zone}`),
    ...["0001", "0000"].map((fraction) => `2099-01-01T24:00:00.${fraction}Z`),
    ...["", ":00"].flatMap((seconds) =>
      ["", ".5"].map((fraction) => `2099-01-01T00:00${seconds}${fraction}Z`),
    ),
  ].map((date) =>
    responseCase(
      `retry-after-date-${date}`,
      [{ status: 503, body: "temporary", headers: { "retry-after": date } }, { sse: SUCCESS }],
      { options: { maxRetries: 1 } },
    ),
  ),
];

type CapturedRequest = {
  method: string;
  path: string;
  headers: Record<string, string>;
  body: string;
};

function abortError(): DOMException {
  return new DOMException("This operation was aborted", "AbortError");
}

async function waitForDelay(delayMs: number | undefined, signal: AbortSignal | undefined) {
  if (delayMs === undefined) {
    return;
  }
  if (signal?.aborted === true) {
    throw abortError();
  }
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, delayMs);
    const onAbort = () => {
      clearTimeout(timer);
      reject(abortError());
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function respond(script: ScriptedResponse): Response {
  const headers = new Headers({
    "content-type": script.status === undefined ? "text/event-stream" : "application/json",
  });
  for (const [key, values] of Object.entries(script.headers ?? {})) {
    for (const value of [values].flat()) {
      headers.append(key, value);
    }
  }
  if (script.status !== undefined) {
    return new Response(script.body ?? null, { status: script.status, headers });
  }
  const bytes = new TextEncoder().encode(script.sse ?? "");
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      // Small chunks prove that records are folded independently of transport boundaries.
      for (let offset = 0; offset < bytes.length; offset += 17) {
        controller.enqueue(bytes.slice(offset, offset + 17));
      }
      controller.close();
    },
  });
  return new Response(body, { status: 200, headers });
}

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

function snapshot(partial: unknown): unknown {
  if (typeof partial !== "object" || partial === null) {
    return partial;
  }
  const { timestamp: _timestamp, ...copy }: Record<string, unknown> = structuredClone({
    ...partial,
  });
  return copy;
}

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
  const requests: CapturedRequest[] = [];
  let attempt = 0;
  const fetch: typeof globalThis.fetch = async (_url, init) => {
    const headers: Record<string, string> = {};
    for (const [key, value] of new Headers(init?.headers)) {
      headers[key] = value;
    }
    delete headers["authorization"];
    delete headers["chatgpt-account-id"];
    const raw = Buffer.from(await new Response(init?.body).arrayBuffer());
    const body =
      headers["content-encoding"] === "zstd"
        ? zstdDecompressSync(new Uint8Array(raw)).toString("utf8")
        : raw.toString("utf8");
    const href = _url instanceof URL ? _url.href : typeof _url === "string" ? _url : _url.url;
    const url = new URL(href);
    requests.push({
      method: init?.method ?? "GET",
      path: `${url.pathname}${url.search}`,
      headers,
      body,
    });
    const script = testCase.responses[Math.min(attempt, testCase.responses.length - 1)];
    attempt += 1;
    await waitForDelay(script?.delayMs, init?.signal ?? undefined);
    return respond(script ?? {});
  };
  const controller = new AbortController();
  if (testCase.abort === "before") {
    controller.abort();
  }
  const providerEvents: Array<Record<string, unknown>> = [];
  const providerEventModels: Array<Record<string, unknown>> = [];
  const responseMetadata: Json[] = [];
  let payloadCount = 0;
  const realDateNow = Date.now;
  if (
    testCase.name.startsWith("retry-after-date-") ||
    testCase.name === "retry-after-iso-date-over-cap"
  ) {
    Date.now = () => 0;
  }
  const run = testCase.simple === true ? codexModule.streamSimple : codexModule.stream;
  const stream = run(testCase.model, normalizeContext(testCase.context ?? CONTEXT), {
    apiKey,
    transport: "sse",
    identity: { userAgent: { custom: "example/1" } },
    ...testCase.options,
    fetch,
    signal: controller.signal,
    onPayload: () => {
      payloadCount += 1;
      return undefined;
    },
    onResponse: (response: Json) => {
      responseMetadata.push(response);
      if (testCase.abort === "on-response") {
        controller.abort();
      }
      if (testCase.abort === "during-retry-sleep" && response["status"] === 429) {
        setTimeout(() => controller.abort(), 1).unref();
      }
    },
    onProviderStreamEvent: (
      data: Record<string, unknown>,
      eventModel: { id?: unknown; provider?: unknown; api?: unknown },
    ) => {
      providerEvents.push(data);
      providerEventModels.push({
        id: eventModel.id,
        provider: eventModel.provider,
        api: eventModel.api,
      });
    },
  });
  snapshotToolcallStart(stream);
  const events: Array<Record<string, unknown>> = [];
  // oxlint-disable-next-line no-await-in-loop -- cases run one at a time
  for await (const event of stream) {
    events.push(recordEvent(event));
  }
  // oxlint-disable-next-line no-await-in-loop -- cases run one at a time
  const { timestamp: _timestamp, durationMs: _durationMs, ...message } = await stream.result();
  Date.now = realDateNow;
  results.push({
    ...testCase,
    context: testCase.context ?? CONTEXT,
    events,
    providerEvents,
    providerEventModels,
    responseMetadata,
    payloadCount,
    requests,
    requestCount: requests.length,
    message,
  });
}

const document = {
  generator: {
    script: "scripts/parity/generate-codex-stream.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  },
  transport: "sse",
  identity: { userAgent: { custom: "example/1" } },
  account,
  cases: results,
};
writeFileSync(
  join(import.meta.dirname, "../../vectors/ai/codex-stream.json"),
  `${JSON.stringify(document, null, "\t")}\n`,
);
console.log(`wrote ${results.length} cases`);
