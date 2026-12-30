// Parity vectors for the google-interactions response side (AI-API-GOOGLE-ULTRA):
// scripted, byte-split SSE bodies and error responses run through the
// published adapter's `stream`; each case records events, provider events,
// response-hook statuses, call count and the final message. Run with
// `node scripts/parity/generate-google-interactions-stream.ts`.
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

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isStreamModule(value: unknown): value is { stream: StreamFn } {
  return (
    typeof value === "object" &&
    value !== null &&
    "stream" in value &&
    typeof value.stream === "function"
  );
}

const piAiDir = dirname(dirname(fileURLToPath(import.meta.resolve("@earendil-works/pi-ai"))));
const interactionsModule: unknown = await import(
  pathToFileURL(join(piAiDir, "dist/api/google-interactions.js")).href
);
if (!isStreamModule(interactionsModule)) {
  throw new Error("google-interactions dist module has no stream export");
}
const streamInteractions = interactionsModule.stream;
const ultraModelsModule: unknown = await import(
  pathToFileURL(join(piAiDir, "dist/providers/google-ai-ultra.models.js")).href
);
if (
  typeof ultraModelsModule !== "object" ||
  ultraModelsModule === null ||
  !("GOOGLE_AI_ULTRA_MODELS" in ultraModelsModule)
) {
  throw new Error("google-ai-ultra dist module has no model catalog");
}
const catalog: unknown = ultraModelsModule.GOOGLE_AI_ULTRA_MODELS;
if (!isRecord(catalog) || !isRecord(catalog["gemini-4-hydrogen"])) {
  throw new Error("gemini-4-hydrogen missing from the Ultra catalog");
}
const MODEL = {
  ...catalog["gemini-4-hydrogen"],
  cost: { input: 0.3, output: 2.5, cacheRead: 0.03, cacheWrite: 0 },
};
const CONTEXT: Context = { messages: [{ role: "user", content: "hi", timestamp: 0 }] };

const frame = (data: { event_type: string } & Record<string, unknown>): string =>
  `event: ${data.event_type}\ndata: ${JSON.stringify(data)}\n\n`;

const textFrames = (text: string, status: string): string =>
  [
    frame({ event_type: "step.start", index: 0, step: { type: "model_output" } }),
    frame({ event_type: "step.delta", index: 0, delta: { type: "text", text } }),
    frame({ event_type: "step.stop", index: 0 }),
    frame({ event_type: "interaction.completed", interaction: { status } }),
  ].join("");

const fullSteps = [
  frame({ event_type: "step.start", index: 0, step: { type: "thought" } }),
  frame({
    event_type: "step.delta",
    index: 0,
    delta: { type: "thought_summary", content: { type: "text", text: "Need the file." } },
  }),
  frame({
    event_type: "step.delta",
    index: 0,
    delta: { type: "thought_signature", signature: "c2" },
  }),
  frame({
    event_type: "step.delta",
    index: 0,
    delta: { type: "thought_signature", signature: "ln" },
  }),
  frame({ event_type: "step.stop", index: 0 }),
  frame({ event_type: "step.start", index: 1, step: { type: "model_output" } }),
  frame({ event_type: "step.delta", index: 1, delta: { type: "text", text: "Reading it." } }),
  frame({ event_type: "step.stop", index: 1 }),
  frame({
    event_type: "step.start",
    index: 2,
    step: { type: "function_call", id: "call_1", name: "read_file", arguments: { ignored: true } },
  }),
  frame({
    event_type: "step.delta",
    index: 2,
    delta: { type: "arguments_delta", arguments: '{"path":' },
  }),
  frame({
    event_type: "step.delta",
    index: 2,
    delta: { type: "arguments_delta", arguments: '"a.py"}' },
  }),
  frame({ event_type: "step.stop", index: 2 }),
  frame({
    event_type: "interaction.completed",
    interaction: {
      id: "interaction-1",
      status: "requires_action",
      usage: {
        total_tokens: 184,
        total_input_tokens: 114,
        total_cached_tokens: 10,
        total_output_tokens: 26,
        total_thought_tokens: 44,
      },
    },
  }),
  "event: done\ndata: [DONE]\n\n",
].join("");

const duplicateTerminal = [
  frame({ event_type: "interaction.completed", interaction: { id: "first", status: "completed" } }),
  frame({
    event_type: "interaction.completed",
    interaction: { id: "second", status: "incomplete" },
  }),
].join("");

const serverToolStep = [
  frame({ event_type: "step.start", index: 0, step: { type: "code_execution" } }),
  frame({ event_type: "step.delta", index: 0, delta: { type: "text", text: "ignored" } }),
  frame({ event_type: "step.stop", index: 0 }),
  frame({ event_type: "interaction.completed", interaction: { status: "completed" } }),
].join("");

const malformedArguments = [
  frame({
    event_type: "step.start",
    index: 0,
    step: { type: "function_call", id: "call_bad", name: "read_file", arguments: {} },
  }),
  frame({
    event_type: "step.delta",
    index: 0,
    delta: { type: "arguments_delta", arguments: "not json" },
  }),
  frame({ event_type: "step.stop", index: 0 }),
  frame({ event_type: "interaction.completed", interaction: { status: "requires_action" } }),
].join("");

const emptyArguments = [
  frame({
    event_type: "step.start",
    index: 0,
    step: {
      type: "function_call",
      id: "call_empty",
      name: "read_file",
      arguments: { ignored: true },
    },
  }),
  frame({ event_type: "step.stop", index: 0 }),
  frame({ event_type: "interaction.completed", interaction: { status: "requires_action" } }),
].join("");

const numericSpellings = [
  'event: step.start\ndata: {"event_type":"step.start","index":1,"step":{"type":"model_output"}}\n\n',
  'event: step.delta\ndata: {"event_type":"step.delta","index":1.0,"delta":{"type":"text","text":"one"}}\n\n',
  'event: step.stop\ndata: {"event_type":"step.stop","index":1.0}\n\n',
  'event: interaction.completed\ndata: {"event_type":"interaction.completed","interaction":{"status":"completed","usage":{"total_input_tokens":1e2,"total_output_tokens":50.0,"total_tokens":150.0}}}\n\n',
].join("");

const missingIndex = [
  frame({ event_type: "step.start", index: 0, step: { type: "model_output" } }),
  frame({ event_type: "step.delta", delta: { type: "text", text: "not zero" } }),
  frame({ event_type: "interaction.completed", interaction: { status: "completed" } }),
].join("");

const malformedNullTerminal = [
  frame({ event_type: "interaction.completed", interaction: { status: null } }),
  frame({ event_type: "interaction.completed", interaction: { status: "completed" } }),
].join("");

const malformedNestedArrayTerminal = [
  frame({
    event_type: "interaction.completed",
    interaction: { status: [["alpha", null], ["beta"]] },
  }),
  frame({ event_type: "interaction.completed", interaction: { status: "completed" } }),
].join("");

const malformedMissingInteraction = [
  frame({ event_type: "interaction.completed" }),
  frame({ event_type: "interaction.completed", interaction: { status: "completed" } }),
].join("");

const malformedMissingStep = [
  frame({ event_type: "step.start", index: 0 }),
  frame({ event_type: "interaction.completed", interaction: { status: "completed" } }),
].join("");

const malformedMissingDelta = [
  frame({ event_type: "step.start", index: 0, step: { type: "model_output" } }),
  frame({ event_type: "step.delta", index: 0 }),
  frame({ event_type: "interaction.completed", interaction: { status: "completed" } }),
].join("");
const malformedNullEvent = [
  "data: null\n\n",
  frame({ event_type: "interaction.completed", interaction: { status: "completed" } }),
].join("");
const missingStatusFirstResponseId = [
  frame({ event_type: "interaction.completed", interaction: { id: "first" } }),
  frame({
    event_type: "interaction.completed",
    interaction: { id: "second", status: "completed" },
  }),
].join("");
const missingStatusEmptyResponseId = [
  frame({ event_type: "interaction.completed", interaction: { id: "" } }),
  frame({
    event_type: "interaction.completed",
    interaction: { id: "second", status: "completed" },
  }),
].join("");

const signedSummary = [
  frame({ event_type: "step.start", index: 0, step: { type: "thought", signature: "ab" } }),
  frame({
    event_type: "step.delta",
    index: 0,
    delta: { type: "thought_signature", signature: "cd" },
  }),
  frame({
    event_type: "step.delta",
    index: 0,
    delta: { type: "thought_summary", content: { type: "text", text: "signed" } },
  }),
].join("");
const initialSignature = [
  signedSummary,
  frame({ event_type: "step.stop", index: 0 }),
  frame({
    event_type: "interaction.completed",
    interaction: {
      status: "completed",
      usage: { total_input_tokens: 5, total_output_tokens: 2 },
    },
  }),
].join("");

const quotaBody = (quotaId: string, quotaValue: string): string =>
  JSON.stringify({
    error: {
      message: "Resource exhausted.",
      details: [
        {
          "@type": "type.googleapis.com/google.rpc.QuotaFailure",
          violations: [{ quotaId, quotaValue }],
        },
      ],
    },
  });

const paddedQuotaBody = `{"error":{"message":"daily quota",${" ".repeat(65_536)}"details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"GenerateRequestsPerDayPerUserPerProject","quotaValue":"5"}]}]}}`;

const errorInfo403 = (reason: string): string =>
  JSON.stringify([
    {
      error: {
        code: 403,
        message: "Permission denied.",
        details: [{ "@type": "type.googleapis.com/google.rpc.ErrorInfo", reason }],
      },
    },
  ]);

const ALLOWANCE_MESSAGE =
  "You've reached your monthly Google AI Ultra allowance in third-party apps. Switch to a Gemini API key (https://aistudio.google.com/apikey) or wait for it to reset.";
const allowanceBody = JSON.stringify({
  error: { code: "too_many_requests", message: ALLOWANCE_MESSAGE },
});
const zeroLimitBody = JSON.stringify({
  error: { message: "Rate limit exceeded for model gemini-4-argon (limit: 0 tokens per day)" },
});
const array401 = JSON.stringify([
  {
    error: {
      code: 401,
      message: "Request had invalid authentication credentials.",
      status: "UNAUTHENTICATED",
    },
  },
]);
const scope403 = JSON.stringify({
  error: { message: "Request had insufficient authentication scopes." },
});
const disabled403 = JSON.stringify([
  {
    error: {
      code: 403,
      message: "Permission denied.",
      details: [
        { "@type": "type.googleapis.com/google.rpc.ErrorInfo", reason: "SERVICE_DISABLED" },
      ],
    },
  },
]);
const notOnPlan400 = JSON.stringify({
  error: {
    message: "Model gemini-4-hydrogen is not supported for per-user quota requests.",
    code: "invalid_request",
  },
});
const sseErrorBody =
  'event: error\ndata: {"error":{"message":"Function call is missing a thought_signature.","code":"invalid_request"},"event_type":"error"}\n\n';
const multiFrameSseErrorBody =
  'event: step.start\ndata: {"event_type":"step.start","index":0,"step":{"type":"model_output"}}\n\nevent: error\ndata: {"error":{"message":"Later SSE error frame.","code":"invalid_request"},"event_type":"error"}\n\n';
const errorInfoDetail = {
  "@type": "type.googleapis.com/google.rpc.ErrorInfo",
  reason: "API_KEY_INVALID",
};
const arraySecondErrorBody = JSON.stringify([
  {},
  {
    error: {
      code: 403,
      message: "Permission denied.",
      details: [errorInfoDetail],
    },
  },
]);
const sseErrorInfoBody = `event: error\ndata: ${JSON.stringify({
  error: {
    message: "Permission denied.",
    details: [errorInfoDetail],
  },
})}\n\n`;
const sseFirstDataOnlyBody = `event: step.start\ndata: {"event_type":"step.start","index":0}\n\nevent: error\ndata: ${JSON.stringify(
  {
    error: {
      message: "Permission denied.",
      details: [errorInfoDetail],
    },
  },
)}\n\n`;
const sseQuotaBody = `event: error\ndata: ${JSON.stringify({
  error: {
    message: "Too many requests.",
    details: [
      {
        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
        violations: [
          {
            quotaId: "GenerateRequestsPerDayPerUserPerProject",
            quotaValue: "5",
          },
        ],
      },
    ],
  },
})}\n\n`;
const largePadding = " ".repeat(65_536);
const largeSseErrorInfoBody = `event: error\ndata: {"error":${largePadding}{"message":"Permission denied.","details":[${JSON.stringify(
  errorInfoDetail,
)}]}}\n\n`;
const largeSseQuotaBody = `event: error\ndata: {"error":${largePadding}{"message":"Too many requests.","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"GenerateRequestsPerDayPerUserPerProject","quotaValue":"5"}]}]}}\n\n`;
const serviceDisabledErrorInfoDetail = { ...errorInfoDetail, reason: "SERVICE_DISABLED" };
const largeSseMixedErrorInfoBody = `event: error\ndata: {"error":${largePadding}{"message":"Permission denied.","details":[${JSON.stringify(
  { "@type": "type.googleapis.com/google.rpc.RetryInfo" },
)},${JSON.stringify(serviceDisabledErrorInfoDetail)}]}}\n\n`;
const largeSseMissingReasonErrorInfoBody = `event: error\ndata: {"error":${largePadding}{"message":"Permission denied.","details":[${JSON.stringify(
  { "@type": "type.googleapis.com/google.rpc.ErrorInfo" },
)},${JSON.stringify(serviceDisabledErrorInfoDetail)}]}}\n\n`;
const minuteViolation = (value: string): Record<string, string> => ({
  quotaId: "GenerateRequestsPerMinutePerUser",
  quotaValue: value,
});
const dailyViolation = {
  quotaId: "GenerateRequestsPerDayPerUserPerProject",
  quotaValue: "7",
};
const largeSseLateAllowanceViolationBody = `event: error\ndata: {"error":${largePadding}{"message":"Too many requests.","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[${[
  ...Array.from({ length: 17 }, (_, index) => minuteViolation(String(index))),
  dailyViolation,
]
  .map((violation) => JSON.stringify(violation))
  .join(",")}]}]}}\n\n`;
const largeSseFirstQuotaDetailWinsBody = `event: error\ndata: {"error":${largePadding}{"message":"Too many requests.","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[]},{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[${JSON.stringify(
  dailyViolation,
)}]}]}}\n\n`;
const largeUnicodeWhitespaceQuotaBody = `\uFEFF\u2000{"error":${largePadding}{"message":"Too many requests.","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"GenerateRequestsPerDayPerUserPerProject","quotaValue":"9"}]}]}}`;
const longAllowanceMessage = `${"x".repeat(9000)} reached your monthly Google AI Ultra allowance in third-party apps.`;
const largeLongMessageAllowanceBody = `{"error":${largePadding}{"message":${JSON.stringify(longAllowanceMessage)}}}`;
const quotaFailureDetails = `"details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"GenerateRequestsPerDayPerUserPerProject","quotaValue":"9"}]}]`;
const largeJsonTrailingWhitespaceQuotaBody = `{"error":${largePadding}{"message":"Too many requests.",${quotaFailureDetails}}}\uFEFF\u2028`;
const largeSseTrailingWhitespaceQuotaBody = `event: error\ndata: {"error":${largePadding}{"message":"Too many requests.",${quotaFailureDetails}}}\u2028\n\n`;
const largeJsonTrailingGarbageQuotaBody = `{"error":${largePadding}{"message":"Too many requests.",${quotaFailureDetails}}} trailing garbage`;
const unicodeWhitespaceModelMessage =
  "rate limit exceeded for model gemini-\u2028 (usage per month)";
const unicodeNonspaceModelMessage = "rate limit exceeded for model gemini-π (usage per month)";
const largeJsonUnicodeWhitespaceModelBody = `{"error":${largePadding}{"message":${JSON.stringify(unicodeWhitespaceModelMessage)}}}`;
const largeJsonUnicodeNonspaceModelBody = `{"error":${largePadding}{"message":${JSON.stringify(unicodeNonspaceModelMessage)}}}`;
const largeJsonDoubleZeroLimitBody = `{"error":${largePadding}{"message":"Rate limit exceeded for model gemini-4-argon (limit: 00 tokens per day)"}}`;
const longFactPadding = "x".repeat(1200);
const longDetailTypeQuotaBody = `{"error":${largePadding}{"message":"Too many requests.","details":[{"@type":"${longFactPadding}type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"GenerateRequestsPerDayPerUserPerProject","quotaValue":"9"}]}]}}`;
const longQuotaIdQuotaBody = `{"error":${largePadding}{"message":"Too many requests.","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"${longFactPadding}PerDay-suffix","quotaValue":"9"}]}]}}`;
const longQuotaValue = "0".repeat(1200);
const longNonzeroQuotaValue = `${"0".repeat(1199)}1`;
const longQuotaValueBody = (quotaValue: string): string =>
  `{"error":${largePadding}{"message":"Too many requests.","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"OtherQuota","quotaValue":"${quotaValue}"}]}]}}`;
const longZeroStringQuotaBody = longQuotaValueBody(longQuotaValue);
const longNonzeroStringQuotaBody = longQuotaValueBody(longNonzeroQuotaValue);
const longZeroPrimitiveQuotaBody = `{"error":${largePadding}{"message":"Too many requests.","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"OtherQuota","quotaValue":0.${"0".repeat(180)}e12}]}]}}`;
const primitiveQuotaValueBody = (quotaValue: string): string =>
  `{"error":${largePadding}{"message":"Too many requests.","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"OtherQuota","quotaValue":${quotaValue}}]}]}}`;
const underflowStringQuotaBody = longQuotaValueBody("1e-999");
const subnormalStringQuotaBody = longQuotaValueBody("3e-324");
const exactUnderflowBoundaryDigits = [
  "24703282292062327208828439643411068618252990130716238221279284125033775363510437",
  "59326499181808179961898982823477228588654633283551779698981993873980053909390631",
  "50356595155702263922908583924491051844359318028499365361525003193704576782492193",
  "65623669863658480757001585769269903706311928279558551332927834338409351978015531",
  "24659726357957462276646527282722005637400648549997709659947045402082816622623785",
  "73934507363390079677619305775067401763246736009689513405355374585166611342237666",
  "78604162159680461914467291840300530057530849048765391711386591646239524912623653",
  "88187963623937328042389101867234849766823508986338858792562830275599565752445550",
  "72551893136908362547791869486679949683240497058210285131854513962138377228261454",
  "37693412532098591327667236328125",
].join("");
const exactUnderflowBoundary = `${exactUnderflowBoundaryDigits.slice(0, 1)}.${exactUnderflowBoundaryDigits.slice(1)}e-324`;
const aboveExactUnderflowBoundary = `${exactUnderflowBoundaryDigits.slice(0, 1)}.${exactUnderflowBoundaryDigits.slice(1)}0001e-324`;
const boundaryZeroPrimitiveQuotaBody = primitiveQuotaValueBody(exactUnderflowBoundary);
const boundaryNonzeroPrimitiveQuotaBody = primitiveQuotaValueBody(aboveExactUnderflowBoundary);
const nullDetailErrorBody = JSON.stringify({
  error: {
    message: "Denied.",
    details: [
      null,
      { "@type": "type.googleapis.com/google.rpc.ErrorInfo", reason: "SERVICE_DISABLED" },
    ],
  },
});
const nullViolationErrorBody = JSON.stringify({
  error: {
    message: "Too many requests.",
    details: [
      {
        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
        violations: [null, { quotaId: "OtherQuota", quotaValue: "0" }],
      },
    ],
  },
});
const largeNullDetailErrorBody = `{"error":${largePadding}{"message":"Denied.","details":[null,{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"SERVICE_DISABLED"}]}}`;
const largeNullViolationErrorBody = `{"error":${largePadding}{"message":"Too many requests.","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[null,{"quotaId":"OtherQuota","quotaValue":"0"}]}]}}`;
const largeNestedDetailErrorBody = `{"error":${largePadding}{"message":"Permission denied.","details":[[{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"SERVICE_DISABLED"}]]}}`;
const largeNestedViolationErrorBody = `{"error":${largePadding}{"message":"Too many requests.","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[[{"quotaId":"OtherQuota","quotaValue":"0"}]]}]}}`;
const arrayTypeErrorInfoBody = JSON.stringify({
  error: {
    message: "Permission denied.",
    details: [
      {
        "@type": ["type.googleapis.com/google.rpc.ErrorInfo"],
        reason: "SERVICE_DISABLED",
      },
    ],
  },
});
const largeArrayTypeQuotaBody = `{"error":${largePadding}{"message":"Too many requests.","details":[{"@type":["type.googleapis.com/google.rpc.QuotaFailure"],"violations":[{"quotaId":"GenerateRequestsPerDayPerUserPerProject","quotaValue":"9"}]}]}}`;
const largeFirstNonobjectViolationBody = `{"error":${largePadding}{"message":"Too many requests.","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[false,{"quotaId":"OtherQuota","quotaValue":"0"}]}]}}`;
const duplicateDetailsLastWinsBody = `{"error":${largePadding}{"message":"Too many requests.","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"GenerateRequestsPerDayPerUserPerProject","quotaValue":"9"}]}],"details":[]}}`;
const duplicateQuotaIdLastWinsBody = `{"error":${largePadding}{"message":"Too many requests.","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"GenerateRequestsPerDayPerUserPerProject","quotaId":"OtherQuota","quotaValue":"9"}]}]}}`;

const chunksEvery = (text: string, size: number): string[] => {
  const bytes = Buffer.from(text, "utf8");
  const chunks: string[] = [];
  for (let offset = 0; offset < bytes.length; offset += size) {
    chunks.push(bytes.subarray(offset, Math.min(offset + size, bytes.length)).toString("hex"));
  }
  return chunks;
};
const oneChunk = (text: string): string[] =>
  text.length === 0 ? [] : [Buffer.from(text, "utf8").toString("hex")];

type ResponseScript = {
  status: number;
  headers?: Record<string, string>;
  chunks: string[];
  nullBody?: boolean;
};
type Case = {
  name: string;
  responses: ResponseScript[];
  maxRetries?: number;
  maxRetryDelayMs?: number;
  abort?: "before" | "on-first-response";
  /** Provider classification text the Rust port intentionally bounds in display output. */
  displayCapText?: string;
};
const success = (text: string, split = 0): ResponseScript => ({
  status: 200,
  headers: { "content-type": "text/event-stream" },
  chunks: split > 0 ? chunksEvery(text, split) : oneChunk(text),
});
const failure = (
  status: number,
  body: string,
  headers: Record<string, string> = {},
): ResponseScript => ({
  status,
  headers: { "content-type": "application/json", ...headers },
  chunks: oneChunk(body),
});

const CASES: Case[] = [
  { name: "full-steps-tool-use-split-frames", responses: [success(fullSteps, 19)] },
  {
    name: "completed-maps-stop-and-done-is-framing",
    responses: [success(`${textFrames("answer", "completed")}event: done\ndata: [DONE]\n\n`)],
  },
  {
    name: "empty-response-id-is-preserved",
    responses: [
      success(
        [
          frame({
            event_type: "interaction.completed",
            interaction: { id: "", status: "completed", usage: {} },
          }),
        ].join(""),
      ),
    ],
  },
  {
    name: "usage-with-unrelated-lone-surrogate-key",
    responses: [
      success(
        'data: {"\\ud800":0,"event_type":"interaction.completed","interaction":{"status":"completed","usage":{"total_tokens":7}}}\n\n',
        5,
      ),
    ],
  },
  {
    name: "null-usage-is-not-written",
    responses: [
      success(
        [
          frame({
            event_type: "interaction.completed",
            interaction: { id: "null-usage", status: "completed", usage: null },
          }),
        ].join(""),
      ),
    ],
  },
  {
    name: "requires-action-maps-tooluse",
    responses: [success(textFrames("use it", "requires_action"))],
  },
  { name: "incomplete-maps-length", responses: [success(textFrames("cut", "incomplete"))] },
  { name: "unknown-status-maps-error", responses: [success(textFrames("bad", "mystery"))] },
  { name: "done-alone-is-not-success", responses: [success("event: done\ndata: [DONE]\n\n")] },
  { name: "duplicate-terminal-first-wins", responses: [success(duplicateTerminal)] },
  { name: "server-side-tool-step-ignored", responses: [success(serverToolStep)] },
  { name: "multibyte-split-text", responses: [success(textFrames("héllo 世界", "completed"), 5)] },
  { name: "malformed-tool-arguments", responses: [success(malformedArguments)] },
  {
    name: "empty-thought-signature-chunk-is-present",
    responses: [
      success(
        [
          frame({ event_type: "step.start", index: 0, step: { type: "thought" } }),
          frame({ event_type: "step.delta", index: 0, delta: { type: "thought_signature" } }),
          frame({ event_type: "step.stop", index: 0 }),
          frame({
            event_type: "interaction.completed",
            interaction: { status: "completed", usage: {} },
          }),
        ].join(""),
      ),
    ],
  },
  { name: "empty-tool-arguments", responses: [success(emptyArguments)] },
  {
    name: "initial-thought-signature-and-partial-usage",
    responses: [success(initialSignature, 11)],
  },
  {
    name: "signed-summary-interrupted",
    responses: [
      success(signedSummary + frame({ event_type: "error", error: { message: "denied" } }), 7),
    ],
  },
  { name: "empty-body", responses: [success("")] },
  {
    name: "null-body-status",
    responses: [
      { status: 204, headers: { "content-type": "text/event-stream" }, chunks: [], nullBody: true },
    ],
  },
  {
    name: "invalid-json-frame",
    responses: [success("event: step.start\ndata: {invalid json\n\n")],
  },
  {
    name: "truncated-valid-step",
    responses: [
      success(
        `${frame({ event_type: "step.start", index: 0, step: { type: "model_output" } })}event: step.delta\ndata: {"event_type":"step.delta"`,
      ),
    ],
  },
  {
    name: "stream-error-event",
    responses: [
      success(
        `${frame({ event_type: "error", error: { message: "provider said no" } })}${frame({ event_type: "interaction.completed", interaction: { status: "completed" } })}`,
      ),
    ],
  },
  {
    name: "http-429-allowance-final",
    responses: [
      failure(429, allowanceBody, { "retry-after": "1050000" }),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 2,
  },
  {
    name: "http-429-allowance-short-retry-after-no-reset",
    responses: [failure(429, allowanceBody, { "retry-after": "30" })],
    maxRetries: 2,
  },
  {
    name: "http-429-zero-limit-final",
    responses: [failure(429, zeroLimitBody), success(textFrames("unreachable", "completed"))],
    maxRetries: 2,
  },
  {
    name: "http-429-quota-allowance-final",
    responses: [failure(429, quotaBody("GenerateTokensPer30DaysPerUser", "1000000"))],
    maxRetries: 2,
  },
  {
    name: "http-429-quota-zero-limit-final",
    responses: [failure(429, quotaBody("GenerateRequestsPerMinutePerUserPerModel", "0"))],
    maxRetries: 2,
  },
  {
    name: "http-429-sanitized-monthly-final",
    responses: [
      failure(429, JSON.stringify({ error: { message: "Rate limit exceeded (usage per month)" } })),
    ],
    maxRetries: 2,
  },
  {
    name: "http-429-long-retry-after-is-monthly-reset",
    responses: [
      failure(429, JSON.stringify({ error: { message: "Too many requests." } }), {
        "retry-after": "19104",
      }),
    ],
    maxRetries: 2,
  },
  {
    name: "http-429-upgrade-tier-is-not-on-plan",
    responses: [
      failure(
        429,
        JSON.stringify({ error: { message: "Quota exceeded. Please upgrade your tier." } }),
      ),
    ],
    maxRetries: 2,
  },
  {
    name: "http-429-per-minute-budget-exhausted",
    responses: [
      failure(429, JSON.stringify({ error: { message: "Too many requests." } }), {
        "retry-after": "0",
      }),
      failure(429, JSON.stringify({ error: { message: "Too many requests." } }), {
        "retry-after": "0",
      }),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-per-minute-retries",
    responses: [
      failure(429, JSON.stringify({ error: { message: "Too many requests." } }), {
        "retry-after": "0",
      }),
      success(textFrames("hello", "completed")),
    ],
    maxRetries: 2,
  },
  {
    name: "http-500-retries",
    responses: [
      failure(500, JSON.stringify({ error: { message: "Internal error." } }), {
        "retry-after": "0",
      }),
      success(textFrames("recovered", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-x-should-retry-false-does-not-retry",
    responses: [
      failure(429, JSON.stringify({ error: { message: "Too many requests." } }), {
        "retry-after": "0",
        "x-should-retry": "false",
      }),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-400-x-should-retry-true-retries",
    responses: [
      failure(400, JSON.stringify({ error: { message: "Try once more." } }), {
        "retry-after": "0",
        "x-should-retry": "true",
      }),
      success(textFrames("retried", "completed")),
    ],
    maxRetries: 1,
  },
  { name: "http-401-array", responses: [failure(401, array401)] },
  { name: "http-403-scope", responses: [failure(403, scope403)] },
  {
    name: "http-403-regex-case-fold-is-generic-plan",
    responses: [
      failure(
        403,
        JSON.stringify({ error: { message: "Request had insufficient authentication ſcopes." } }),
      ),
    ],
  },
  {
    name: "http-429-regex-line-terminator-is-per-minute",
    responses: [
      failure(
        429,
        JSON.stringify({
          error: { message: "You've reached your monthly Google AI Ultra \r allowance." },
        }),
        { "retry-after": "0" },
      ),
      success(textFrames("retried", "completed")),
    ],
    maxRetries: 1,
  },
  { name: "http-403-service-disabled", responses: [failure(403, disabled403)] },
  {
    name: "http-403-errorinfo-scope",
    responses: [failure(403, errorInfo403("ACCESS_TOKEN_SCOPE_INSUFFICIENT"))],
  },
  {
    name: "http-403-errorinfo-service-disabled",
    responses: [failure(403, errorInfo403("SERVICE_DISABLED"))],
  },
  {
    name: "http-403-oauth-client-not-authorized",
    responses: [
      failure(
        403,
        JSON.stringify({ error: { message: "OAuth client is not authorized for this API." } }),
      ),
    ],
  },
  {
    name: "http-403-generic-plan",
    responses: [failure(403, JSON.stringify({ error: { message: "Permission denied." } }))],
  },
  {
    name: "http-402-plan",
    responses: [failure(402, JSON.stringify({ error: { message: "Payment required." } }))],
  },
  { name: "http-400-not-on-plan", responses: [failure(400, notOnPlan400)] },
  {
    name: "http-400-isnt-supported-not-on-plan",
    responses: [
      failure(
        400,
        JSON.stringify({
          error: { message: "Model gemini-4-hydrogen isn't supported for this request." },
        }),
      ),
    ],
  },
  { name: "http-400-sse-error-frame", responses: [failure(400, sseErrorBody)] },
  {
    name: "http-400-sse-error-frame-after-other-data",
    responses: [failure(400, multiFrameSseErrorBody)],
  },
  {
    name: "http-403-array-uses-first-item-only",
    responses: [failure(403, arraySecondErrorBody)],
  },
  {
    name: "http-403-sse-error-info-envelope",
    responses: [failure(403, sseErrorInfoBody)],
  },
  {
    name: "http-403-sse-uses-first-data-line-only",
    responses: [failure(403, sseFirstDataOnlyBody)],
  },
  {
    name: "http-429-sse-quota-envelope-is-monthly-reset",
    responses: [failure(429, sseQuotaBody), success(textFrames("unreachable", "completed"))],
    maxRetries: 1,
  },
  {
    name: "http-403-large-sse-error-info-envelope",
    responses: [failure(403, largeSseErrorInfoBody)],
  },
  {
    name: "http-403-array-type-errorinfo",
    responses: [failure(403, arrayTypeErrorInfoBody)],
  },
  {
    name: "http-429-null-detail-throws-type-error",
    responses: [
      failure(429, nullDetailErrorBody, { "retry-after": "0" }),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-null-violation-throws-type-error",
    responses: [
      failure(429, nullViolationErrorBody, { "retry-after": "0" }),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-null-detail-throws-type-error",
    responses: [
      failure(429, largeNullDetailErrorBody, { "retry-after": "0" }),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-null-violation-throws-type-error",
    responses: [
      failure(429, largeNullViolationErrorBody, { "retry-after": "0" }),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-403-large-json-nested-detail-is-not-errorinfo",
    responses: [failure(403, largeNestedDetailErrorBody)],
  },
  {
    name: "http-429-large-json-nested-violation-retries",
    responses: [
      failure(429, largeNestedViolationErrorBody, { "retry-after": "0" }),
      success(textFrames("retried", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-sse-quota-envelope-is-monthly-reset",
    responses: [failure(429, largeSseQuotaBody), success(textFrames("unreachable", "completed"))],
    maxRetries: 1,
  },
  {
    name: "http-403-large-sse-errorinfo-after-other-detail",
    responses: [failure(403, largeSseMixedErrorInfoBody)],
  },
  {
    name: "http-403-large-sse-first-errorinfo-detail-wins",
    responses: [failure(403, largeSseMissingReasonErrorInfoBody)],
  },
  {
    name: "http-429-large-sse-late-allowance-violation",
    responses: [
      failure(429, largeSseLateAllowanceViolationBody),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-sse-first-quota-detail-wins",
    responses: [
      failure(429, largeSseFirstQuotaDetailWinsBody, { "retry-after": "0" }),
      success(textFrames("retried", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-unicode-whitespace-quota",
    responses: [
      failure(429, largeUnicodeWhitespaceQuotaBody),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-long-message-allowance",
    responses: [
      failure(429, largeLongMessageAllowanceBody),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
    displayCapText: longAllowanceMessage,
  },
  {
    name: "http-429-large-json-trailing-whitespace-quota",
    responses: [
      failure(429, largeJsonTrailingWhitespaceQuotaBody),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-sse-trailing-whitespace-quota",
    responses: [
      failure(429, largeSseTrailingWhitespaceQuotaBody),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-trailing-garbage-retries",
    responses: [
      failure(429, largeJsonTrailingGarbageQuotaBody),
      success(textFrames("retried", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-model-unicode-whitespace-retries",
    responses: [
      failure(429, largeJsonUnicodeWhitespaceModelBody),
      success(textFrames("retried", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-model-unicode-nonspace-is-final",
    responses: [
      failure(429, largeJsonUnicodeNonspaceModelBody),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-double-zero-limit-is-monthly-allowance",
    responses: [
      failure(429, largeJsonDoubleZeroLimitBody),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-long-detail-type-is-final",
    responses: [
      failure(429, longDetailTypeQuotaBody),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-long-quota-id-is-final",
    responses: [
      failure(429, longQuotaIdQuotaBody),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-long-zero-quota-string-is-not-on-plan",
    responses: [
      failure(429, longZeroStringQuotaBody),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-long-zero-quota-primitive-is-not-on-plan",
    responses: [
      failure(429, longZeroPrimitiveQuotaBody),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-long-nonzero-quota-string-retries",
    responses: [
      failure(429, longNonzeroStringQuotaBody),
      success(textFrames("retried", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-underflow-quota-string-is-not-on-plan",
    responses: [
      failure(429, underflowStringQuotaBody),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-subnormal-quota-string-retries",
    responses: [
      failure(429, subnormalStringQuotaBody, { "retry-after": "0" }),
      success(textFrames("retried", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-underflow-boundary-quota-primitive-is-not-on-plan",
    responses: [
      failure(429, boundaryZeroPrimitiveQuotaBody),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-above-underflow-boundary-quota-primitive-retries",
    responses: [
      failure(429, boundaryNonzeroPrimitiveQuotaBody, { "retry-after": "0" }),
      success(textFrames("retried", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-array-type-quota-is-monthly-reset",
    responses: [
      failure(429, largeArrayTypeQuotaBody),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-first-nonobject-violation-retries",
    responses: [
      failure(429, largeFirstNonobjectViolationBody, { "retry-after": "0" }),
      success(textFrames("retried", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-duplicate-details-last-wins-retries",
    responses: [
      failure(429, duplicateDetailsLastWinsBody, { "retry-after": "0" }),
      success(textFrames("retried", "completed")),
    ],
    maxRetries: 1,
  },
  {
    name: "http-429-large-json-duplicate-quota-id-last-wins-retries",
    responses: [
      failure(429, duplicateQuotaIdLastWinsBody, { "retry-after": "0" }),
      success(textFrames("retried", "completed")),
    ],
    maxRetries: 1,
  },
  { name: "http-500-plain", responses: [failure(500, "Internal error")] },
  {
    name: "numeric-spellings-index-and-usage",
    responses: [success(numericSpellings)],
  },
  {
    name: "missing-index-does-not-alias-zero",
    responses: [success(missingIndex)],
  },
  {
    name: "malformed-null-terminal-status-errors",
    responses: [success(malformedNullTerminal)],
  },
  {
    name: "malformed-nested-array-terminal-status-errors",
    responses: [success(malformedNestedArrayTerminal)],
  },
  {
    name: "malformed-missing-interaction-errors",
    responses: [success(malformedMissingInteraction)],
  },
  {
    name: "malformed-missing-step-errors",
    responses: [success(malformedMissingStep)],
  },
  {
    name: "malformed-missing-delta-errors",
    responses: [success(malformedMissingDelta)],
  },
  {
    name: "malformed-null-event-errors",
    responses: [success(malformedNullEvent)],
  },
  {
    name: "missing-status-first-response-id-wins",
    responses: [success(missingStatusFirstResponseId)],
  },
  {
    name: "missing-status-empty-response-id-is-replaced",
    responses: [success(missingStatusEmptyResponseId)],
  },
  {
    name: "http-429-large-quota-body-still-classifies",
    responses: [failure(429, paddedQuotaBody), success(textFrames("unreachable", "completed"))],
    maxRetries: 1,
    maxRetryDelayMs: 0,
  },
  {
    name: "retry-huge-delay-uses-node-timer-clamp",
    responses: [
      failure(500, JSON.stringify({ error: { message: "Internal error." } }), {
        "retry-after-ms": "1e30",
      }),
      success(textFrames("recovered", "completed")),
    ],
    maxRetries: 1,
    maxRetryDelayMs: 0,
  },
  {
    name: "retry-delay-cap",
    responses: [
      failure(429, JSON.stringify({ error: { message: "Too many requests." } }), {
        "retry-after": "61",
      }),
    ],
    maxRetries: 2,
    maxRetryDelayMs: 1000,
  },
  {
    name: "abort-before",
    responses: [success(textFrames("unreachable", "completed"))],
    abort: "before",
  },
  {
    name: "abort-on-first-response-suppresses-retry",
    responses: [
      failure(429, JSON.stringify({ error: { message: "Too many requests." } }), {
        "retry-after": "5",
      }),
      success(textFrames("unreachable", "completed")),
    ],
    maxRetries: 2,
    abort: "on-first-response",
  },
];

for (const [label, message] of Object.entries({
  number: 429,
  array: ["overloaded"],
  nested: [null, [false, 429], { value: "ignored" }],
  falsy: false,
  empty: "",
  null: null,
  throwing: [[{ toString: null }]],
})) {
  CASES.push({
    name: `stream-error-${label}`,
    responses: [success(frame({ event_type: "error", error: { message } }), 7)],
  });
}
CASES.push({
  name: "throwing-status",
  responses: [
    success(
      frame({ event_type: "interaction.completed", interaction: { status: { toString: 0 } } }),
    ),
  ],
});

// Keep duplicate fields on the wire; constructing these as objects would erase the test.
const quota = `{"message":"denied","details":[{"@type":"google.rpc.QuotaFailure","violations":[{"quotaId":"PerDay","quotaValue":7}]}]}`;
const other = `"other":${"[".repeat(129)}0${"]".repeat(129)}`;
for (const [shape, json] of Object.entries({
  arrayField: `{"error":[${quota}]}`,
  laterItem: `[{"error":${quota}},{"error":{"details":[],"details":[]}}]`,
  ignoredAfter: `{"error":${quota},${other}}`,
  ignoredBefore: `{${other},"error":${quota}}`,
  replaced: `{"error":${quota},"error":{"message":"denied"}}`,
})) {
  for (const prefix of ["", "event: error\ndata: "]) {
    for (const pad of [0, 65_536]) {
      const body = `${prefix}${" ".repeat(pad)}${json}`;
      const first = failure(429, body, { "retry-after-ms": "1" });
      const cut = prefix.length + pad;
      first.chunks =
        cut === 0
          ? chunksEvery(body, 43)
          : [body.slice(0, cut - 1), body.slice(cut - 1, cut + 1), body.slice(cut + 1)].flatMap(
              oneChunk,
            );
      CASES.push({
        name: `selection-${shape}-${prefix ? "sse" : "json"}-${pad}`,
        responses: [first, success(textFrames("recovered", "completed"))],
        maxRetries: 1,
      });
    }
  }
}
CASES.push({ name: "padded-denial", responses: [failure(500, `${largePadding}denied`)] });

const throwingType = `{"@type":{"toString":null}}`;
const reasonType = `{"@type":"google.rpc.ErrorInfo"}`;
const quotaType = `{"@type":"google.rpc.QuotaFailure"}`;
for (const [label, details] of Object.entries({
  object: throwingType,
  array: `{"@type":[[{"toString":false}],"google.rpc.QuotaFailure"]}`,
  sibling: `{"other":${throwingType},"@type":{"other":{"toString":null}}}`,
  replaced: `{"@type":{"toString":0},"@type":"ignored"}`,
  replacement: `{"@type":"ignored","@type":{"toString":[]}}`,
  afterBoth: `${reasonType},${quotaType},${throwingType}`,
  afterReason: `${reasonType},${throwingType},${quotaType}`,
  afterQuota: `${quotaType},${throwingType},${reasonType}`,
  beforeNull: `${throwingType},null`,
  afterNull: `null,${throwingType}`,
  beforeViolations: `{"@type":"google.rpc.QuotaFailure","violations":[null]},${throwingType}`,
})) {
  const body = `{"error":{"message":"denied","details":[${details}]}}`;
  const first = failure(429, body, { "retry-after-ms": "1" });
  first.chunks = chunksEvery(body, 7);
  CASES.push({
    name: `detail-conversion-${label}`,
    responses: [first, success(textFrames("recovered", "completed"))],
    maxRetries: 1,
  });
}

const zeroLimit = "RATE LIMIT EXCEEDED (LIMIT: 0 requests per day)";
for (const [label, body] of Object.entries({
  firstMatch: `rate limit exceeded (limit: 5 requests per day) ${zeroLimit}`,
  malformedFirst: `rate limit exceeded badly ${zeroLimit}`,
  surrogatePair: String.raw`{"error":{"message":"\ud83d\ude00 ok"}}`,
  splitWhitespace: `\uFEFF\u2000{"error":{"message":"π"}}\u00A0`,
  internalWhitespace: `{"error":\f${quota}}`,
  duplicateViolations: `{"error":{"message":"denied","details":[{"@type":"google.rpc.QuotaFailure","violations":[null],"violations":[{"quotaId":"PerDay"}]}]}}`,
  nullAfterMatches: `{"error":{"message":"denied","details":[{"@type":"google.rpc.ErrorInfo"},{"@type":"google.rpc.QuotaFailure","violations":[{"quotaId":"Week"},null]},null]}}`,
  wrongShape: `{"error":{"message":"denied","details":{"0":{"@type":"google.rpc.QuotaFailure","violations":[{"quotaId":"Month"}]}}}}`,
  invalidNumber: `{"error":${quota},"tail":01}`,
  truncatedExponent: `{"error":${quota},"tail":1e+}`,
})) {
  const status = label === "surrogatePair" || label === "splitWhitespace" ? 400 : 429;
  const denial = failure(status, body, { "retry-after-ms": "1" });
  denial.chunks = chunksEvery(body, label === "splitWhitespace" ? 1 : 7);
  CASES.push({
    name: `error-grammar-${label}`,
    responses: [denial, success(textFrames("recovered", "completed"))],
    maxRetries: 1,
  });
}

// Observe parseFloat via the delay cap, without timing a sleep or changing SDK policy.
for (const [name, status, headers] of [
  ["millis", 429, { "retry-after-ms": "2500ms" }],
  ["seconds", 429, { "retry-after": "3 seconds" }],
  ["infinite", 429, { "retry-after": "Infinity" }],
  ["infinity-prefix", 429, { "retry-after": "Infinity 01 Jan 2099 00:00 GMT" }],
  ["attached-zone", 429, { "retry-after": "Thu, 01 Jan 2099 00:00:00GMT" }],
  ["invalid-clock", 429, { "retry-after": "Thu, 01 Jan 2099 24:00:01 GMT" }],
  ["invalid-offset", 429, { "retry-after": "Thu, 01 Jan 2099 00:00:00 +00000" }],
  ["numeric-first", 429, { "retry-after": "2099-01-01T00:00:00Z" }],
  ["prefer-ms", 500, { "retry-after-ms": "1ms", "retry-after": "Thu, 1 Jan 2099 00:00 GMT" }],
  ["overflow-ms", 500, { "retry-after-ms": "1e999", "retry-after": "12e1seconds" }],
  ["overflow-seconds", 500, { "retry-after-ms": "bad", "retry-after": "1e308" }],
  ["incomplete-exponent", 500, { "retry-after-ms": "bad", "retry-after": "61e+" }],
] as const) {
  CASES.push({
    name: `retry-delay-${name}`,
    responses: [failure(status, "busy", headers), success(textFrames("recovered", "completed"))],
    maxRetries: 1,
    maxRetryDelayMs: 1000,
  });
}

function responseInit(script: ResponseScript): ResponseInit {
  return script.headers === undefined
    ? { status: script.status }
    : { status: script.status, headers: script.headers };
}

function responseFor(script: ResponseScript): Response {
  if (script.nullBody === true) {
    return new Response(null, responseInit(script));
  }
  const { chunks } = script;
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const hex of chunks) {
        controller.enqueue(Buffer.from(hex, "hex"));
      }
      controller.close();
    },
  });
  return new Response(body, responseInit(script));
}

function capturePartial(event: Record<string, unknown>): boolean {
  return ["toolcall_start", "thinking_start", "thinking_delta", "thinking_end"].includes(
    String(event["type"]),
  );
}

function recordEvent(event: Record<string, unknown>): Record<string, unknown> {
  if (event["type"] === "done" || event["type"] === "error") {
    return { type: event["type"], reason: event["reason"] };
  }
  if (capturePartial(event)) {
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

function snapshotPartials(stream: StreamResult): void {
  const push = stream.push.bind(stream);
  stream.push = (event) => {
    push(capturePartial(event) ? { ...event, partial: snapshot(event["partial"]) } : event);
  };
}

const results: Array<Record<string, unknown>> = [];
for (const testCase of CASES) {
  let calls = 0;
  const controller = new AbortController();
  // oxlint-disable-next-line require-await -- the fetch type is promise-based even when the script answers synchronously
  const fetch: typeof globalThis.fetch = async (_url, init) => {
    if (init?.signal?.aborted === true) {
      const error = new Error("This operation was aborted");
      error.name = "AbortError";
      throw error;
    }
    const script = testCase.responses[Math.min(calls, testCase.responses.length - 1)];
    if (script === undefined) {
      throw new Error("stream case has no response script");
    }
    calls += 1;
    return responseFor(script);
  };
  const providerEvents: Array<Record<string, unknown>> = [];
  const responseStatuses: number[] = [];
  const stream = streamInteractions(MODEL, normalizeContext(CONTEXT), {
    headers: { Authorization: "Bearer interactions-test-token" },
    identity: { userAgent: { custom: "parity-agent/1.0" } },
    fetch,
    signal: controller.signal,
    maxRetries: testCase.maxRetries ?? 0,
    ...(testCase.maxRetryDelayMs === undefined
      ? {}
      : { maxRetryDelayMs: testCase.maxRetryDelayMs }),
    onResponse: (metadata: { status: number }) => {
      responseStatuses.push(metadata.status);
      if (testCase.abort === "on-first-response") {
        controller.abort();
      }
    },
    onProviderStreamEvent: (data: Record<string, unknown>) => {
      providerEvents.push(data);
    },
  });
  if (testCase.abort === "before") {
    controller.abort();
  }
  snapshotPartials(stream);
  const events: Array<Record<string, unknown>> = [];
  // oxlint-disable-next-line no-await-in-loop -- sequential by design
  for await (const event of stream) {
    events.push(recordEvent(event));
  }
  // oxlint-disable-next-line no-await-in-loop -- sequential by design
  const { timestamp: _timestamp, durationMs: _durationMs, ...message } = await stream.result();
  results.push({
    name: testCase.name,
    responses: testCase.responses,
    ...(testCase.maxRetries === undefined ? {} : { maxRetries: testCase.maxRetries }),
    ...(testCase.maxRetryDelayMs === undefined
      ? {}
      : { maxRetryDelayMs: testCase.maxRetryDelayMs }),
    ...(testCase.abort === undefined ? {} : { abort: testCase.abort }),
    ...(testCase.displayCapText === undefined ? {} : { displayCapText: testCase.displayCapText }),
    calls,
    responseStatuses,
    events,
    providerEvents,
    message,
  });
}

// Date.parse is the fallback in pi's getRetryDelayMs. Record absolute
// deadlines rather than baking the generation clock into cap diagnostics.
process.env["TZ"] = "UTC";
const clock = "Thu, 01 Jan 2099 00:00:00";
const retryDates = [
  "Thu, 01-Jan-2099 00:00:00 GMT",
  "Thursday, 1 January 2099 0:0:0 UTC",
  "Thu Jan 01 2099 00:00:00 GMT+0530 (India Standard Time)",
  "Thu, 1 Jan 2099 00:00 GMT",
  "Thu, 1 Jan 2099 24:00:00 GMT",
  "Thu, 1 Jan 2099 5:30 PM GMT",
  "Thu, 2099-01-01 00:00:00 GMT",
  "Thu, Jan 1 49",
  "Thu, 01 Jan 0099 00:00:00 GMT",
  "Thu, 31 Feb 2099 00:00:00 GMT",
  "Jan 1, 2099 00:00:00 GMT",
  "Thursday, 01 Jan 2099",
  "Thu, 1 Jan 2099 12::31 GMT",
  "Thu, 1 Jan 2099 01:02:03:004 GMT",
  "Thu, 1 Jan 2099 00:00:60 GMT",
  "Thu, 1 Jan 2099 00:00:00.0123456789 GMT",
  "Thu, 1 Jan 2099 00:00:00 GMT-1200000:00",
  "Thu, 1 Jan 2099 00:00:00 GMT-596524:00",
  "Thu, 2099/01/01 00:00:00 -00:60",
  "Thu, 2099/01/01 00:00:00 -0060",
  "Thu, 1 Jan 2099 00:00:00 GMT, Thu, 1 Jan 2099 00:00:00 GMT",
  "Thu, 1 Jan 2099 00:00:00 GMT (unclosed",
  "Thu, 1 Jan 2099 00:00:00 GMT (unmatched))",
  "Thu, 01 Jan 999999999 12:00 GMT",
  ...["", "Z", " GMT (nested (comment))", " +0100 PST", " -03:30 UTC", " GMT, 120", ".125Z"].map(
    (zone) => clock + zone,
  ),
  ...["+", "-"].flatMap((sign) =>
    [":30", "3:", "003:5", "123:05", "0:00059", "00:060", "03:999", "2400", "000", "01: 30"].map(
      (zone) => `${clock} GMT${sign}${zone}`,
    ),
  ),
].map((header) => ({ header, deadlineMs: Date.parse(header) }));

const document = {
  generator: {
    script: "scripts/parity/generate-google-interactions-stream.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  },
  model: MODEL,
  context: CONTEXT,
  cases: results,
  retryDates,
};
writeFileSync(
  "vectors/ai/google-interactions-stream.json",
  `${JSON.stringify(document, null, 2)}\n`,
);
console.log(`vectors/ai/google-interactions-stream.json: ${results.length} cases`);
