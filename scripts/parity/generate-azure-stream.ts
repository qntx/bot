/**
 * `generate-azure-stream.ts` — response-side vectors for both Azure routes. Scripted SSE bodies and
 * error responses run through the real dist provider; each case records normalized events, the raw
 * provider events observed before normalization, response callback statuses, request count and
 * final message. Retry cases script more than one response.
 */
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { normalizeContext } from "@earendil-works/pi-ai";
import type { Context } from "@earendil-works/pi-ai";

for (const key of [
  "AZURE_OPENAI_API_VERSION",
  "AZURE_OPENAI_BASE_URL",
  "AZURE_OPENAI_DEPLOYMENT_NAME_MAP",
  "AZURE_OPENAI_RESOURCE_NAME",
  "OPENAI_BASE_URL",
  "OPENAI_CUSTOM_HEADERS",
  "OPENAI_ORG_ID",
  "OPENAI_PROJECT_ID",
]) {
  Reflect.deleteProperty(process.env, key);
}
process.env["AZURE_OPENAI_BASE_URL"] = "https://stream-resource.openai.azure.com";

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
type AzureProvider = {
  getModels: () => Array<Json & { id: string }>;
  stream: StreamFn;
  streamSimple: StreamFn;
};

function isAzureProvider(value: unknown): value is AzureProvider {
  return (
    typeof value === "object" &&
    value !== null &&
    "getModels" in value &&
    typeof value.getModels === "function" &&
    "stream" in value &&
    typeof value.stream === "function" &&
    "streamSimple" in value &&
    typeof value.streamSimple === "function"
  );
}

function isAzureModule(value: unknown): value is { azureProvider: () => unknown } {
  return (
    typeof value === "object" &&
    value !== null &&
    "azureProvider" in value &&
    typeof value.azureProvider === "function"
  );
}

const piAiDir = dirname(dirname(fileURLToPath(import.meta.resolve("@earendil-works/pi-ai"))));
const azureModule: unknown = await import(
  pathToFileURL(join(piAiDir, "dist/providers/azure.js")).href
);
if (!isAzureModule(azureModule)) {
  throw new Error("azure provider dist module has no azureProvider export");
}
const providerValue: unknown = azureModule.azureProvider();
if (!isAzureProvider(providerValue)) {
  throw new Error("azureProvider() did not return the provider shape");
}
const azure = providerValue;
const user = { role: "user", content: "hi", timestamp: 0 };
const CONTEXT = { messages: [user] };
const TOOL_CONTEXT = {
  messages: [user],
  tools: [
    {
      name: "read",
      description: "read a file",
      parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
    },
  ],
};

const responsesModel = (overrides: Json = {}): Json => ({
  id: "gpt-5-mini",
  name: "GPT-5 Mini",
  api: "azure-openai-responses",
  provider: "azure",
  baseUrl: "",
  input: ["text"],
  cost: { input: 1, output: 2, cacheRead: 0.5, cacheWrite: 1.5 },
  reasoning: true,
  contextWindow: 400_000,
  maxTokens: 128_000,
  ...overrides,
});
const completionsModel = (): Json => {
  const model = azure.getModels().find((candidate) => candidate.id === "deepseek-v4-pro");
  if (!model) {
    throw new Error("missing deepseek-v4-pro");
  }
  return structuredClone(model) as Json;
};

/** One Responses SSE record named after its event type. */
const record = (data: Json): string =>
  `event: ${String(data["type"])}\ndata: ${JSON.stringify(data)}\n\n`;
const unnamed = (data: Json): string => `data: ${JSON.stringify(data)}\n\n`;
const sse = (...records: string[]) => records.join("");
const created = record({
  type: "response.created",
  response: { id: "resp_azure", status: "in_progress" },
});
const added = (outputIndex: number, item: Json) =>
  record({ type: "response.output_item.added", output_index: outputIndex, item });
const itemDone = (outputIndex: number, item: Json) =>
  record({ type: "response.output_item.done", output_index: outputIndex, item });
const delta = (type: string, outputIndex: number, value: string) =>
  record({ type, output_index: outputIndex, delta: value });
const USAGE = { input_tokens: 100, output_tokens: 20, total_tokens: 120 };
const completed = (response: Json = {}) =>
  record({
    type: "response.completed",
    response: { id: "resp_azure", status: "completed", output: [], usage: USAGE, ...response },
  });
const messageItem = (id: string, text: string) => ({
  type: "message",
  id,
  role: "assistant",
  status: "completed",
  content: [{ type: "output_text", text, annotations: [] }],
});
const emptyMessage = (id: string) => ({
  type: "message",
  id,
  role: "assistant",
  status: "in_progress",
  content: [],
});
const textReply = (text: string) =>
  sse(
    added(0, emptyMessage("msg_1")),
    delta("response.output_text.delta", 0, text),
    itemDone(0, messageItem("msg_1", text)),
  );
const reasoning = (id: string, extra: Json = {}) => ({
  type: "reasoning",
  id,
  summary: [],
  ...extra,
});
const functionCall = (extra: Json = {}) => ({
  type: "function_call",
  id: "fc_1",
  call_id: "call_1",
  name: "read",
  arguments: "",
  status: "in_progress",
  ...extra,
});

/** One Chat Completions chunk record. */
const completionRecord = (data: Json): string => `data: ${JSON.stringify(data)}\n\n`;
const completionChunk = (deltaValue: Json, extra: Json = {}, choiceExtra: Json = {}) =>
  completionRecord({
    id: "chatcmpl-1",
    object: "chat.completion.chunk",
    created: 0,
    model: "deepseek-v4-pro",
    choices: [{ index: 0, delta: deltaValue, finish_reason: null, ...choiceExtra }],
    ...extra,
  });
const completionFinish = (reason: string, extra: Json = {}) =>
  completionRecord({
    id: "chatcmpl-1",
    object: "chat.completion.chunk",
    created: 0,
    model: "deepseek-v4-pro",
    choices: [{ index: 0, delta: {}, finish_reason: reason }],
    ...extra,
  });
const completionUsage = (usage: Json) =>
  completionRecord({
    id: "chatcmpl-1",
    object: "chat.completion.chunk",
    created: 0,
    model: "deepseek-v4-pro",
    choices: [],
    usage,
  });
const completionsDone = "data: [DONE]\n\n";

type ScriptedResponse = {
  status?: number;
  body?: string;
  sse?: string;
  headers?: Record<string, string>;
};
type Case = {
  name: string;
  model: Json;
  context?: Json;
  simple?: boolean;
  options?: Json;
  missingKey?: boolean;
  responses: ScriptedResponse[];
  abort?: "before" | "on-response";
};

const responseCase = (
  name: string,
  responses: ScriptedResponse[],
  extra: Partial<Case> = {},
): Case => ({
  name,
  model: responsesModel(),
  responses,
  ...extra,
});
const successResponses = (body: string): ScriptedResponse[] => [{ sse: body }];
const RESPONSE_TEXT = successResponses(sse(created, textReply("Hello"), completed()));

const CASES: Case[] = [
  responseCase("responses-text-usage", RESPONSE_TEXT),
  responseCase(
    "responses-provider-events-in-order",
    successResponses(sse(created, completed({ output: [] }))),
  ),
  responseCase(
    "responses-reasoning-encrypted-preserved",
    successResponses(
      sse(
        added(0, reasoning("rs_done")),
        itemDone(0, reasoning("rs_done", { encrypted_content: "from-output-item-done" })),
        completed({
          output: [reasoning("rs_done", { encrypted_content: "from-response-completed" })],
        }),
      ),
    ),
  ),
  responseCase(
    "responses-reasoning-encrypted-backfill",
    successResponses(
      sse(
        added(0, reasoning("rs_missing")),
        itemDone(0, reasoning("rs_missing")),
        completed({
          output: [reasoning("rs_missing", { encrypted_content: "from-response-completed" })],
        }),
      ),
    ),
  ),
  responseCase(
    "responses-service-tier-is-not-priced",
    successResponses(sse(completed({ service_tier: "priority" }))),
  ),
  responseCase(
    "responses-function-call",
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
    "responses-incomplete-max-output-tokens",
    successResponses(
      sse(
        textReply("cut"),
        record({
          type: "response.incomplete",
          response: {
            id: "resp_azure",
            status: "incomplete",
            output: [],
            usage: USAGE,
            incomplete_details: { reason: "max_output_tokens" },
          },
        }),
      ),
    ),
  ),
  responseCase(
    "responses-refusal",
    successResponses(
      sse(
        added(0, emptyMessage("msg_1")),
        delta("response.refusal.delta", 0, "No."),
        itemDone(0, {
          ...emptyMessage("msg_1"),
          content: [{ type: "refusal", refusal: "No." }],
        }),
        completed(),
      ),
    ),
  ),
  responseCase(
    "responses-incomplete-content-filter",
    successResponses(
      sse(
        textReply("cut"),
        record({
          type: "response.incomplete",
          response: {
            id: "resp_azure",
            status: "incomplete",
            output: [],
            usage: USAGE,
            incomplete_details: { reason: "content_filter" },
          },
        }),
      ),
    ),
  ),
  responseCase(
    "responses-failed-with-error",
    successResponses(
      sse(
        textReply("partial"),
        record({
          type: "response.failed",
          response: {
            id: "resp_azure",
            status: "failed",
            error: { code: "server_error", message: "It broke" },
          },
        }),
      ),
    ),
  ),
  responseCase(
    "responses-error-event",
    successResponses(
      sse(
        textReply("partial"),
        unnamed({ type: "error", code: "rate_limit", message: "Slow down" }),
      ),
    ),
  ),
  responseCase("responses-no-terminal-event", successResponses(sse(textReply("hi")))),
  responseCase(
    "responses-unfinished-tool-call",
    successResponses(
      sse(
        added(0, functionCall()),
        delta("response.function_call_arguments.delta", 0, "{"),
        completed(),
      ),
    ),
    { context: TOOL_CONTEXT },
  ),
  responseCase(
    "responses-malformed-json-record",
    successResponses(sse(textReply("hi"), "event: response.completed\ndata: {oops\n\n")),
  ),
  responseCase("responses-http-400", [
    {
      status: 400,
      body: JSON.stringify({
        error: { message: "Invalid input", type: "invalid_request_error", param: "input" },
      }),
    },
  ]),
  responseCase("responses-http-500-text", [{ status: 500, body: "Internal Server Error" }]),
  responseCase(
    "responses-retry-500-then-success",
    [
      { status: 500, body: JSON.stringify({ error: { message: "temporary" } }) },
      { sse: sse(created, textReply("recovered"), completed()) },
    ],
    { options: { maxRetries: 1 } },
  ),
  responseCase(
    "responses-retry-delay-over-cap",
    [
      {
        status: 429,
        body: JSON.stringify({ error: { message: "busy" } }),
        headers: { "retry-after": "61" },
      },
    ],
    { options: { maxRetries: 1 } },
  ),
  responseCase("responses-deployment-map-keeps-catalog-id", RESPONSE_TEXT, {
    options: {
      env: { AZURE_OPENAI_DEPLOYMENT_NAME_MAP: "gpt-5-mini=my-gpt" },
    },
  }),
  responseCase("responses-missing-key", RESPONSE_TEXT, { missingKey: true }),
  responseCase("responses-simple-reasoning", RESPONSE_TEXT, {
    simple: true,
    options: { reasoning: "high" },
  }),
  responseCase("responses-abort-before-request", RESPONSE_TEXT, { abort: "before" }),
  responseCase("responses-abort-on-response", RESPONSE_TEXT, { abort: "on-response" }),
  {
    name: "completions-text-usage",
    model: completionsModel(),
    responses: successResponses(
      sse(
        completionChunk({ content: "Hel" }),
        completionChunk({ content: "lo" }),
        completionFinish("stop"),
        completionUsage({
          prompt_tokens: 10,
          completion_tokens: 2,
          total_tokens: 12,
          prompt_tokens_details: { cached_tokens: 4 },
        }),
        completionsDone,
      ),
    ),
  },
  {
    name: "completions-reasoning-and-tool-call",
    model: completionsModel(),
    context: TOOL_CONTEXT,
    responses: successResponses(
      sse(
        completionChunk({ reasoning_content: "think" }),
        completionChunk({
          tool_calls: [
            {
              index: 0,
              id: "call_1",
              type: "function",
              function: { name: "read", arguments: "" },
            },
          ],
        }),
        completionChunk({
          tool_calls: [{ index: 0, function: { arguments: '{"path":"a.txt"}' } }],
        }),
        completionFinish("tool_calls"),
        completionUsage({ prompt_tokens: 10, completion_tokens: 3, total_tokens: 13 }),
        completionsDone,
      ),
    ),
  },
  {
    name: "completions-retry-500-then-success",
    model: completionsModel(),
    responses: [
      { status: 500, body: JSON.stringify({ error: { message: "temporary" } }) },
      {
        sse: sse(
          completionChunk({ content: "recovered" }),
          completionFinish("stop"),
          completionUsage({ prompt_tokens: 11, completion_tokens: 3, total_tokens: 14 }),
          completionsDone,
        ),
      },
    ],
    options: { maxRetries: 1 },
  },
  {
    name: "completions-retry-delay-over-cap",
    model: completionsModel(),
    responses: [
      {
        status: 429,
        body: JSON.stringify({ error: { message: "busy" } }),
        headers: { "retry-after": "61" },
      },
    ],
    options: { maxRetries: 1 },
  },
  {
    name: "completions-http-400",
    model: completionsModel(),
    responses: [
      { status: 400, body: JSON.stringify({ error: { message: "Bad deployment input" } }) },
    ],
  },
  {
    name: "completions-missing-key",
    model: completionsModel(),
    missingKey: true,
    responses: successResponses(sse(completionChunk({ content: "unused" }), completionsDone)),
  },
  {
    name: "completions-deployment-map-keeps-catalog-id",
    model: completionsModel(),
    responses: successResponses(
      sse(
        completionChunk({ content: "mapped" }),
        completionFinish("stop"),
        completionUsage({ prompt_tokens: 11, completion_tokens: 3, total_tokens: 14 }),
        completionsDone,
      ),
    ),
    options: {
      env: { AZURE_OPENAI_DEPLOYMENT_NAME_MAP: "deepseek-v4-pro=my-deepseek" },
    },
  },
  {
    name: "completions-malformed-json-chunk",
    model: completionsModel(),
    responses: successResponses(sse(completionChunk({ content: "hi" }), "data: {not json\n\n")),
  },
  {
    name: "completions-stream-error-object",
    model: completionsModel(),
    responses: successResponses(
      sse(
        completionChunk({ content: "partial" }),
        completionRecord({
          error: { message: "Upstream failed", code: 502, metadata: { raw: "provider said no" } },
        }),
      ),
    ),
  },
  {
    name: "completions-stream-error-event",
    model: completionsModel(),
    responses: successResponses(
      sse(
        completionChunk({ reasoning_content: "hm" }),
        completionRecord({ type: "error", error: { type: "server_error", message: "Overloaded" } }),
      ),
    ),
  },
  {
    name: "completions-no-done-sentinel",
    model: completionsModel(),
    responses: successResponses(sse(completionChunk({ content: "hi" }), completionFinish("stop"))),
  },
  {
    name: "completions-no-finish-reason",
    model: completionsModel(),
    responses: successResponses(sse(completionChunk({ content: "half" }), completionsDone)),
  },
  {
    name: "completions-abort-before-request",
    model: completionsModel(),
    responses: successResponses(sse(completionChunk({ content: "unused" }), completionsDone)),
    abort: "before",
  },
  {
    name: "completions-abort-on-response",
    model: completionsModel(),
    responses: successResponses(
      sse(
        completionChunk({ content: "hi" }),
        completionFinish("stop"),
        completionUsage({ prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 }),
        completionsDone,
      ),
    ),
    abort: "on-response",
  },
];

function respond(script: ScriptedResponse): Response {
  if (script.status !== undefined) {
    return new Response(script.body ?? "", {
      status: script.status,
      headers: { "content-type": "application/json", ...script.headers },
    });
  }
  return new Response(script.sse ?? "", {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });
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
  let requestCount = 0;
  let attempt = 0;
  // oxlint-disable-next-line require-await -- fetch must return a promise; the response is ready
  const fetch: typeof globalThis.fetch = async () => {
    requestCount += 1;
    const script = testCase.responses[Math.min(attempt, testCase.responses.length - 1)];
    attempt += 1;
    return respond(script ?? {});
  };
  const controller = new AbortController();
  if (testCase.abort === "before") {
    controller.abort();
  }
  const providerEvents: Array<Record<string, unknown>> = [];
  const providerEventModels: Array<Record<string, unknown>> = [];
  const responseStatuses: unknown[] = [];
  const run = testCase.simple === true ? azure.streamSimple : azure.stream;
  const stream = run(
    testCase.model,
    normalizeContext(
      // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- case contexts are handwritten Context literals
      (testCase.context ?? CONTEXT) as Context,
    ),
    {
      ...(testCase.missingKey === true ? {} : { apiKey: "azure-stream-key" }),
      maxRetries: 0,
      ...testCase.options,
      fetch,
      signal: controller.signal,
      onResponse: (response: { status?: unknown }) => {
        responseStatuses.push(response.status);
        if (testCase.abort === "on-response") {
          controller.abort();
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
    },
  );
  snapshotToolcallStart(stream);
  const events: Array<Record<string, unknown>> = [];
  // oxlint-disable-next-line no-await-in-loop -- cases run one at a time
  for await (const event of stream) {
    events.push(recordEvent(event));
  }
  // oxlint-disable-next-line no-await-in-loop -- cases run one at a time
  const { timestamp: _timestamp, durationMs: _durationMs, ...message } = await stream.result();
  results.push({
    ...testCase,
    context: testCase.context ?? CONTEXT,
    events,
    providerEvents,
    providerEventModels,
    responseStatuses,
    requestCount,
    message,
  });
}

const document = {
  generator: {
    script: "scripts/parity/generate-azure-stream.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  },
  ambientEnv: { AZURE_OPENAI_BASE_URL: "https://stream-resource.openai.azure.com" },
  cases: results,
};
writeFileSync(
  join(import.meta.dirname, "../../vectors/ai/azure-stream.json"),
  `${JSON.stringify(document, null, "\t")}\n`,
);
console.log(`wrote ${results.length} cases`);
