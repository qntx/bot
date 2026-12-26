// Serve binary AWS EventStream frames to the published Bedrock adapter on loopback.
import { writeFileSync } from "node:fs";
import { createServer } from "node:http";
import type { Server } from "node:http";
import { crc32 } from "node:zlib";

import { normalizeContext } from "@earendil-works/pi-ai";
import type { AssistantMessage, Context, Model, SimpleStreamOptions } from "@earendil-works/pi-ai";
import { stream, streamSimple } from "@earendil-works/pi-ai/api/bedrock-converse-stream";
import type { BedrockOptions } from "@earendil-works/pi-ai/api/bedrock-converse-stream";

for (const name of Object.keys(process.env)) {
  if (name.startsWith("AWS_") || name.toLowerCase().includes("proxy")) {
    Reflect.deleteProperty(process.env, name);
  }
}

const model: Model<"bedrock-converse-stream"> = {
  id: "anthropic.claude-sonnet-4-5-v1:0",
  name: "Claude Sonnet 4.5",
  api: "bedrock-converse-stream",
  provider: "amazon-bedrock",
  baseUrl: "https://bedrock-runtime.us-east-1.amazonaws.com",
  input: ["text"],
  cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
  reasoning: true,
  contextWindow: 200_000,
  maxTokens: 64_000,
};
const context: Context = { messages: [{ role: "user", content: "hi", timestamp: 0 }] };

function header(name: string, value: string) {
  const n = Buffer.from(name);
  const v = Buffer.from(value);
  const length = Buffer.alloc(2);
  length.writeUInt16BE(v.length);
  return Buffer.concat([Buffer.from([n.length]), n, Buffer.from([7]), length, v]);
}
function frameWithHeaders(headers: Array<[string, string]>, body: Buffer) {
  const encodedHeaders = Buffer.concat(headers.map(([name, value]) => header(name, value)));
  const prelude = Buffer.alloc(12);
  prelude.writeUInt32BE(16 + encodedHeaders.length + body.length, 0);
  prelude.writeUInt32BE(encodedHeaders.length, 4);
  prelude.writeUInt32BE(crc32(prelude.subarray(0, 8)), 8);
  const withoutFinalCrc = Buffer.concat([prelude, encodedHeaders, body]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(withoutFinalCrc));
  return Buffer.concat([withoutFinalCrc, crc]);
}
function frame(type: string, payload: unknown, messageType = "event", typeHeader = ":event-type") {
  return frameWithHeaders(
    [
      [":message-type", messageType],
      [typeHeader, type],
      [":content-type", "application/json"],
    ],
    Buffer.from(JSON.stringify(payload)),
  );
}
const event = (type: string, payload: unknown) => frame(type, payload);
const exception = (type: string, payload: unknown) =>
  frame(type, payload, "exception", ":exception-type");
const messageStart = event("messageStart", { role: "assistant" });
const metadata = (usage: Record<string, unknown>) => event("metadata", { usage });
const stop = (stopReason: string) => event("messageStop", { stopReason });
const textDelta = (contentBlockIndex: number, text: string) =>
  event("contentBlockDelta", { contentBlockIndex, delta: { text } });
const blockStop = (contentBlockIndex: number) => event("contentBlockStop", { contentBlockIndex });

function split(body: Buffer) {
  const sizes = [1, 2, 5, 17, 64, 3, 128];
  const chunks: string[] = [];
  let offset = 0;
  for (let index = 0; offset < body.length; index++) {
    const size = sizes[index % sizes.length];
    if (size === undefined) {
      throw new Error("chunk size index out of range");
    }
    chunks.push(body.subarray(offset, offset + size).toString("base64"));
    offset += size;
  }
  return chunks;
}
function textBody(text: string) {
  return split(Buffer.from(text));
}

const interleaved = Buffer.concat([
  messageStart,
  event("contentBlockDelta", {
    contentBlockIndex: 0,
    delta: { reasoningContent: { text: "think" } },
  }),
  event("contentBlockDelta", {
    contentBlockIndex: 0,
    delta: { reasoningContent: { signature: "sig" } },
  }),
  textDelta(1, "hello"),
  event("contentBlockStart", {
    contentBlockIndex: 2,
    start: { toolUse: { toolUseId: "call-1", name: "read" } },
  }),
  event("contentBlockDelta", {
    contentBlockIndex: 2,
    delta: { toolUse: { input: '{"path":"fi' } },
  }),
  event("contentBlockDelta", {
    contentBlockIndex: 0,
    delta: { reasoningContent: { signature: ".2" } },
  }),
  textDelta(1, " world"),
  event("contentBlockDelta", {
    contentBlockIndex: 2,
    delta: { toolUse: { input: 'le"}' } },
  }),
  blockStop(0),
  blockStop(1),
  blockStop(2),
  stop("tool_use"),
  metadata({
    inputTokens: 11,
    outputTokens: 7,
    cacheReadInputTokens: 3,
    cacheWriteInputTokens: 5,
    totalTokens: 21,
    cacheDetails: [
      { ttl: "1h", inputTokens: 2 },
      { ttl: "5m", inputTokens: 3 },
    ],
  }),
]);

const redacted = Buffer.concat([
  messageStart,
  event("contentBlockDelta", {
    contentBlockIndex: 0,
    delta: { reasoningContent: { text: "think" } },
  }),
  event("contentBlockDelta", {
    contentBlockIndex: 0,
    delta: { reasoningContent: { signature: "sig" } },
  }),
  event("contentBlockDelta", {
    contentBlockIndex: 0,
    delta: { reasoningContent: { redactedContent: "AAECAw==" } },
  }),
  event("contentBlockDelta", {
    contentBlockIndex: 0,
    delta: { reasoningContent: { redactedContent: "BAU=" } },
  }),
  event("contentBlockDelta", {
    contentBlockIndex: 0,
    delta: { reasoningContent: { text: "late" } },
  }),
  blockStop(0),
  stop("end_turn"),
  metadata({ inputTokens: 4, outputTokens: 9 }),
]);

const redactedFailure = Buffer.concat([
  messageStart,
  event("contentBlockDelta", {
    contentBlockIndex: 0,
    delta: { reasoningContent: { text: "think" } },
  }),
  event("contentBlockDelta", {
    contentBlockIndex: 0,
    delta: { reasoningContent: { redactedContent: "AAECAw==" } },
  }),
  event("contentBlockDelta", {
    contentBlockIndex: 0,
    delta: { reasoningContent: { redactedContent: "BAU=" } },
  }),
]);

const simple = Buffer.concat([
  messageStart,
  textDelta(0, "hi"),
  blockStop(0),
  stop("end_turn"),
  metadata({ inputTokens: 2, outputTokens: 1, totalTokens: 3 }),
]);

function stopCase(reason: string) {
  return Buffer.concat([messageStart, textDelta(0, "x"), blockStop(0), stop(reason)]);
}
function exceptionCase(type: string) {
  return Buffer.concat([
    messageStart,
    textDelta(0, "partial"),
    exception(type, {
      message: `${type} happened`,
      originalStatusCode: 432,
      originalMessage: "original",
    }),
  ]);
}

function rawFrame(type: string, payloadText: string) {
  return frameWithHeaders(
    [
      [":message-type", "event"],
      [":event-type", type],
      [":content-type", "application/json"],
    ],
    Buffer.from(payloadText),
  );
}

function errorFrame(code: string, message: string) {
  return frameWithHeaders(
    [
      [":message-type", "error"],
      [":error-code", code],
      [":error-message", message],
      [":content-type", "application/json"],
    ],
    Buffer.from("{}"),
  );
}

const validPrefix = Buffer.concat([messageStart, textDelta(0, "partial")]);
const truncatedFrame = event("contentBlockStop", { contentBlockIndex: 0 }).subarray(0, 13);
const badCrcText = Buffer.from(textDelta(0, "bad"));
const badCrcLast = badCrcText.at(-1);
if (badCrcLast === undefined) {
  throw new Error("bad-crc frame is empty");
}
badCrcText[badCrcText.length - 1] = badCrcLast % 2 === 1 ? badCrcLast - 1 : badCrcLast + 1;

type Case = {
  name: string;
  chunks: string[];
  status?: number;
  contentType?: string;
  headers?: Record<string, string>;
  omitRequestId?: boolean;
  simple?: boolean;
  trailingSlash?: boolean;
  abort?: "before";
};
function assessment(name: string, extra: { extra?: number }) {
  return {
    topicPolicy: {
      topics: [{ name, type: "DENY", action: "BLOCKED", detected: true, ...extra }],
      ...extra,
    },
    ...extra,
  };
}

const statement = { logic: "a", naturalLanguage: "claim", extra: 1 };
const scenario = { statements: [statement], extra: 1 };
const translation = {
  premises: [statement],
  claims: [statement],
  untranslatedPremises: [{ text: "input", extra: 1 }],
  untranslatedClaims: [{ text: "output", extra: 1 }],
  confidence: 0.9,
  extra: 1,
};
const rules = [{ identifier: "rule", policyVersionArn: "version", extra: 1 }];
const policies = {
  contentPolicy: {
    filters: [
      { type: "HATE", confidence: "HIGH", filterStrength: "LOW", action: "BLOCKED", extra: 1 },
    ],
  },
  wordPolicy: {
    customWords: [{ match: "word", detected: false, extra: 1 }],
    managedWordLists: [{ match: "phrase", type: "PROFANITY", extra: 1 }],
  },
  sensitiveInformationPolicy: {
    piiEntities: [{ type: "NAME", action: "ANONYMIZED", extra: 1 }],
    regexes: [{ name: "pattern", regex: "abc", match: "abc", extra: 1 }],
  },
  contextualGroundingPolicy: {
    filters: [{ type: "GROUNDING", threshold: 0.75, score: 0.5, extra: 1 }],
  },
  automatedReasoningPolicy: {
    findings: [
      { valid: { translation, supportingRules: rules, claimsTrueScenario: scenario, extra: 1 } },
      { invalid: { contradictingRules: rules, extra: 1 } },
      { satisfiable: { claimsFalseScenario: scenario, extra: 1 } },
      { impossible: { logicWarning: { type: "WARNING", claims: [statement], extra: 1 } } },
      {
        translationAmbiguous: {
          options: [{ translations: [], extra: 1 }],
          differenceScenarios: [scenario],
        },
      },
      { tooComplex: { extra: 1 } },
      { noTranslations: { extra: 1 } },
      { futureFinding: { __type: "Opaque", extra: 1 } },
    ],
  },
  invocationMetrics: {
    guardrailProcessingLatency: 42,
    usage: { topicPolicyUnits: 2, contentPolicyImageUnits: 3, extra: 1 },
    guardrailCoverage: { textCharacters: { guarded: 4, total: 5, extra: 1 }, images: { total: 1 } },
  },
  appliedGuardrailDetails: { guardrailId: "id", guardrailOrigin: ["REQUEST"], extra: 1 },
};

const tag = { __type: "Future" };
const opaque = { __type: "Document", nested: [{ extra: true }] };

function taggedMetadata(
  tags: Partial<
    Record<"metadata" | "assessment" | "policy" | "topic", { __type: string | number }>
  >,
  reverse = false,
) {
  const topic = { name: "topic", type: "DENY", action: "BLOCKED", extraTopic: opaque };
  const topics = [
    reverse ? { ...topic, ...tags.topic } : { ...tags.topic, ...topic },
    { name: "neighbor", extraTopic: 2 },
  ];
  const policy = { topics, extraPolicy: 3 };
  const topicPolicy = reverse ? { ...tags.policy, ...policy } : { ...policy, ...tags.policy };
  const fields = {
    topicPolicy,
    extraAssessment: 4,
    invocationMetrics: { guardrailProcessingLatency: 5, extra: 1 },
  };
  const one = reverse ? { ...fields, ...tags.assessment } : { ...tags.assessment, ...fields };
  const guardrail = {
    inputAssessment: { one },
    outputAssessments: { many: [one, assessment("neighbor", { extra: 1 })] },
  };
  const metadata = { trace: { guardrail }, extraMetadata: opaque };
  return event(
    "metadata",
    reverse ? { ...tags.metadata, ...metadata } : { ...metadata, ...tags.metadata },
  );
}

const allTags = { metadata: tag, assessment: tag, policy: tag, topic: tag };
const nonString = { __type: 42 };
const futureA = { x: 1 };
const futureB = { y: 2 };
const cases: Case[] = [
  { name: "trailing-slash", trailingSlash: true, chunks: split(simple) },
  {
    name: "tagged-structures",
    chunks: split(
      Buffer.concat([
        event("messageStart", { role: "assistant", ...tag, extra: opaque }),
        ...[{}, nonString, tag].map((tags) =>
          event("contentBlockDelta", {
            contentBlockIndex: 0,
            delta: { text: "ok" },
            extra: opaque,
            ...tags,
          }),
        ),
        event("contentBlockStop", { contentBlockIndex: 0, ...tag, extra: 1 }),
        event("contentBlockStart", {
          ...tag,
          extra: 1,
          contentBlockIndex: 1,
          start: { toolUse: { ...tag, toolUseId: "id", name: "read", extra: 2 } },
        }),
        event("contentBlockDelta", {
          contentBlockIndex: 1,
          delta: { toolUse: { input: "{}", extra: 3, ...tag } },
        }),
        blockStop(1),
        event("contentBlockDelta", {
          contentBlockIndex: 2,
          delta: { image: { ...tag, source: { bytes: "AB==" }, extra: opaque } },
        }),
        event("messageStop", {
          stopReason: "tool_use",
          additionalModelResponseFields: opaque,
          ...tag,
          extra: 4,
        }),
        taggedMetadata({}),
        taggedMetadata({
          metadata: nonString,
          assessment: nonString,
          policy: nonString,
          topic: nonString,
        }),
        taggedMetadata({ metadata: tag }),
        taggedMetadata({ assessment: tag }),
        taggedMetadata({ policy: tag }),
        taggedMetadata({ topic: tag }),
        taggedMetadata(allTags),
        taggedMetadata(allTags, true),
        event("metadata", {
          usage: {
            ...tag,
            inputTokens: 3,
            outputTokens: 2,
            cacheWriteInputTokens: 1,
            cacheDetails: [{ ...tag, ttl: "1h", inputTokens: 1, extra: 1 }],
            extra: 2,
          },
          metrics: { latencyMs: 9, extra: 3, ...tag },
          trace: {
            ...tag,
            extra: 4,
            guardrail: {
              ...tag,
              actionReason: "test",
              extra: 5,
              inputAssessment: { __type: { ...tag, extra: 6 } },
              outputAssessments: { __type: [{ extra: 7 }] },
            },
          },
        }),
      ]),
    ),
  },
  {
    name: "guardrail-assessments",
    chunks: split(
      Buffer.concat([
        messageStart,
        stop("end_turn"),
        ...[{}, { extra: 1 }].map((extra) =>
          event("metadata", {
            trace: {
              guardrail: {
                inputAssessment: { "input.one": assessment("input", extra) },
                outputAssessments: {
                  "output:two": [assessment("first", extra), assessment("second", extra)],
                },
              },
            },
          }),
        ),
        event("metadata", { trace: { guardrail: { inputAssessment: { policies } } } }),
      ]),
    ),
  },
  {
    name: "union-members",
    chunks: split(
      Buffer.concat([
        messageStart,
        ...[
          {},
          tag,
          { futureA },
          { ...tag, futureA },
          { futureA, ...tag },
          { futureA: { __type: "Opaque", x: 1 }, ...tag },
          { futureA, futureB },
          { futureB, futureA },
          { ...tag, futureA, futureB },
          { futureB, futureA, ...tag },
          { text: "known" },
          { ...tag, text: "known" },
          { text: "known", ...tag },
        ].map((delta) => event("contentBlockDelta", { contentBlockIndex: 0, delta })),
        blockStop(0),
        stop("end_turn"),
      ]),
    ),
  },
  {
    name: "image-tool-result-trace",
    chunks: split(
      Buffer.concat([
        messageStart,
        event("contentBlockStart", {
          contentBlockIndex: 0,
          start: { image: { format: "png", extra: 1 } },
        }),
        event("contentBlockDelta", {
          contentBlockIndex: 0,
          delta: { image: { source: { bytes: "AB==" }, extra: 1 } },
        }),
        event("contentBlockDelta", {
          contentBlockIndex: 0,
          delta: {
            image: {
              source: {
                s3Location: { uri: "s3://example/image", bucketOwner: "example", extra: 1 },
              },
              error: { message: "failed", extra: 1 },
            },
          },
        }),
        blockStop(0),
        event("contentBlockStart", {
          contentBlockIndex: 1,
          start: {
            toolResult: {
              toolUseId: "call-2",
              type: "server_tool_result",
              status: "success",
              extra: 1,
            },
          },
        }),
        event("contentBlockDelta", {
          contentBlockIndex: 1,
          delta: { toolResult: [{ text: "hello" }, { json: { result: [1, 2] } }, { future: 42 }] },
        }),
        blockStop(1),
        stop("end_turn"),
        event("metadata", {
          trace: {
            promptRouter: { invokedModelId: "test-model", extra: 1 },
            guardrail: {
              modelOutput: ["example"],
              inputAssessment: {},
              outputAssessments: {},
              actionReason: "test",
              extra: 1,
            },
            extra: 1,
          },
        }),
      ]),
    ),
  },
  {
    name: "modeled-hook-members",
    chunks: split(
      Buffer.concat([
        messageStart,
        event("contentBlockStart", {
          contentBlockIndex: 0,
          start: {
            toolUse: { toolUseId: "id", name: "read", type: "server_tool_use", extra: true },
          },
        }),
        event("contentBlockDelta", { contentBlockIndex: 0, delta: { toolUse: { input: "{}" } } }),
        blockStop(0),
        event("contentBlockDelta", {
          contentBlockIndex: 1,
          delta: {
            citation: {
              title: "source",
              source: "article",
              sourceContent: [{ text: "ref", extra: true }],
              location: { documentChar: { documentIndex: 0, start: 1, end: 4, extra: true } },
              extra: 1,
            },
          },
        }),
        event("contentBlockDelta", {
          contentBlockIndex: 1,
          delta: { citation: { location: { future: { value: 42 } } } },
        }),
        event("contentBlockDelta", { contentBlockIndex: 1, delta: { future: { value: 42 } } }),
        event("contentBlockDelta", { contentBlockIndex: 1, delta: {} }),
        event("contentBlockStart", { contentBlockIndex: 2, start: { future: "opaque" } }),
        event("contentBlockDelta", {
          contentBlockIndex: 2,
          delta: { reasoningContent: { future: "opaque" } },
        }),
        blockStop(2),
        event("messageStop", {
          stopReason: "end_turn",
          additionalModelResponseFields: { nested: [true, 3] },
          extra: 1,
        }),
        event("metadata", {
          metrics: { latencyMs: 42, extra: 1 },
          performanceConfig: { latency: "optimized", extra: 1 },
          serviceTier: { type: "priority", extra: 1 },
          extra: 1,
        }),
      ]),
    ),
  },
  {
    name: "nonzero-trailing-bits",
    chunks: split(
      Buffer.concat([
        messageStart,
        ...["AB==", "//9="].flatMap((redactedContent, contentBlockIndex) => [
          event("contentBlockDelta", {
            contentBlockIndex,
            delta: { reasoningContent: { redactedContent } },
          }),
          blockStop(contentBlockIndex),
        ]),
        stop("end_turn"),
      ]),
    ),
  },
  {
    name: "open-text-only-thinking",
    chunks: split(
      Buffer.concat([
        messageStart,
        event("contentBlockDelta", {
          contentBlockIndex: 0,
          delta: { reasoningContent: { text: "open" } },
        }),
        stop("end_turn"),
      ]),
    ),
  },
  {
    name: "empty-thinking-text",
    chunks: split(
      Buffer.concat([
        messageStart,
        event("contentBlockDelta", {
          contentBlockIndex: 0,
          delta: { reasoningContent: { text: "" } },
        }),
        event("contentBlockStop", { contentBlockIndex: 0 }),
        stop("end_turn"),
        metadata({ inputTokens: 1, outputTokens: 1, totalTokens: 2 }),
      ]),
    ),
  },
  {
    name: "interleaved-text-indexes",
    chunks: split(
      Buffer.concat([
        messageStart,
        textDelta(0, "a"),
        textDelta(1, "b"),
        textDelta(0, "c"),
        blockStop(1),
        textDelta(0, "d"),
        textDelta(1, "e"),
        blockStop(1),
        blockStop(0),
        stop("end_turn"),
        metadata({ inputTokens: 4, outputTokens: 2, totalTokens: 6 }),
      ]),
    ),
  },
  { name: "interleaved-tools-cache", chunks: split(interleaved) },
  { name: "redacted-reasoning", chunks: split(redacted) },
  { name: "simple", simple: true, chunks: split(simple) },
  ...[
    "end_turn",
    "stop_sequence",
    "max_tokens",
    "model_context_window_exceeded",
    "tool_use",
    "content_filter",
  ].map((reason) => ({ name: `stop-${reason}`, chunks: split(stopCase(reason)) })),
  {
    name: "user-start",
    chunks: split(Buffer.concat([event("messageStart", { role: "user" })])),
  },
  {
    name: "missing-stop",
    chunks: split(Buffer.concat([messageStart, textDelta(0, "partial"), blockStop(0)])),
  },
  {
    name: "missing-stop-open",
    chunks: split(Buffer.concat([messageStart, textDelta(0, "partial")])),
  },
  { name: "redacted-failure", chunks: split(redactedFailure) },
  {
    name: "malformed-json",
    chunks: split(Buffer.concat([messageStart, rawFrame("contentBlockDelta", "{bad")])),
  },
  ...[
    "internalServerException",
    "modelStreamErrorException",
    "validationException",
    "throttlingException",
    "serviceUnavailableException",
    "weirdException",
  ].map((type) => ({ name: `stream-${type}`, chunks: split(exceptionCase(type)) })),
  {
    name: "denied-text",
    status: 403,
    contentType: "text/plain",
    chunks: textBody("data retention mode default is not available"),
  },
  {
    name: "denied-json-unknown",
    status: 403,
    chunks: textBody(JSON.stringify({ message: "plain denied" })),
  },
  {
    name: "denied-validation-retention",
    status: 400,
    chunks: textBody(
      JSON.stringify({
        __type: "com.amazonaws.bedrockruntime#ValidationException",
        message: "data retention mode 'default' is not available for this model",
      }),
    ),
  },
  {
    name: "unknown-event",
    chunks: split(
      Buffer.concat([
        messageStart,
        event("futureEvent", { ignored: true }),
        textDelta(0, "kept"),
        blockStop(0),
        stop("end_turn"),
        metadata({ inputTokens: 1, outputTokens: 1, totalTokens: 2 }),
      ]),
    ),
  },
  {
    name: "extra-fields-stripped",
    chunks: split(
      Buffer.concat([
        messageStart,
        event("contentBlockDelta", {
          contentBlockIndex: 0,
          delta: { text: "kept", futureDelta: "drop" },
          futureMember: "drop",
        }),
        blockStop(0),
        stop("end_turn"),
        metadata({ inputTokens: 1, outputTokens: 1, totalTokens: 2 }),
      ]),
    ),
  },
  {
    name: "cache-details-empty",
    chunks: split(
      Buffer.concat([
        messageStart,
        textDelta(0, "x"),
        blockStop(0),
        stop("end_turn"),
        metadata({ inputTokens: 3, outputTokens: 2, cacheDetails: [] }),
      ]),
    ),
  },
  {
    name: "signature-failure",
    chunks: split(
      Buffer.concat([
        messageStart,
        event("contentBlockDelta", {
          contentBlockIndex: 0,
          delta: { reasoningContent: { text: "think" } },
        }),
        event("contentBlockDelta", {
          contentBlockIndex: 0,
          delta: { reasoningContent: { signature: "sig" } },
        }),
        exception("validationException", { message: "stream denied" }),
      ]),
    ),
  },
  {
    name: "denied-header-error",
    status: 400,
    omitRequestId: true,
    headers: {
      "x-amzn-errortype": "ValidationException:extra",
      "x-amz-request-id": "rid-second",
    },
    chunks: textBody(JSON.stringify({ message: "denied" })),
  },
  {
    name: "error-frame",
    chunks: split(Buffer.concat([validPrefix, errorFrame("streamError", "broken stream")])),
  },
  {
    name: "truncated-frame",
    chunks: split(
      Buffer.concat([
        messageStart,
        textDelta(0, "done"),
        blockStop(0),
        stop("end_turn"),
        metadata({ inputTokens: 1, outputTokens: 1, totalTokens: 2 }),
        truncatedFrame,
      ]),
    ),
  },
  {
    name: "bad-crc",
    chunks: split(Buffer.concat([messageStart, badCrcText])),
  },
  { name: "empty", chunks: [] },
  { name: "abort-before", abort: "before", chunks: split(simple) },
];

function blobToBase64(value: unknown): unknown {
  if (value instanceof Uint8Array) {
    return Buffer.from(value).toString("base64");
  }
  if (Array.isArray(value)) {
    return value.map(blobToBase64);
  }
  if (typeof value === "object" && value !== null) {
    return Object.fromEntries(
      Object.entries(value).map(([key, entry]) => [key, blobToBase64(entry)]),
    );
  }
  return value;
}
type ScrubbedDiagnostic = Omit<NonNullable<AssistantMessage["diagnostics"]>[number], "timestamp">;
type ScrubbedMessage = Omit<AssistantMessage, "timestamp" | "durationMs" | "diagnostics"> & {
  diagnostics?: ScrubbedDiagnostic[];
};

function scrubMessage(message: AssistantMessage): ScrubbedMessage {
  const { timestamp: _timestamp, durationMs: _durationMs, diagnostics, ...rest } = message;
  const scrubbed: ScrubbedMessage = { ...rest };
  if (diagnostics !== undefined) {
    scrubbed.diagnostics = diagnostics.map((diagnostic) => {
      const { timestamp: _diagnosticTimestamp, ...entry } = diagnostic;
      return entry;
    });
  }
  return scrubbed;
}
function selectedHeaders(headers: Record<string, string | string[] | undefined>) {
  const out: Record<string, string> = {};
  const { authorization } = headers;
  if (typeof authorization === "string") {
    out["authorization"] = "<redacted>";
  }
  const contentType = headers["content-type"];
  if (typeof contentType === "string") {
    out["content-type"] = contentType;
  }
  const custom = headers["x-custom"];
  if (typeof custom === "string") {
    out["x-custom"] = custom;
  }
  const reserved = headers["x-amz-date"];
  if (typeof reserved === "string") {
    out["x-amz-date"] = reserved;
  }
  return out;
}

async function capture(test: Case) {
  const requests: unknown[] = [];
  const server: Server = createServer((request, response) => {
    const body: Buffer[] = [];
    request.on("data", (part: Buffer) => {
      body.push(part);
    });
    request.on("end", () => {
      requests.push({
        path: request.url,
        method: request.method,
        headers: selectedHeaders(request.headers),
        body: Buffer.concat(body).toString(),
      });
      const status = test.status ?? 200;
      response.writeHead(status, {
        "content-type":
          test.contentType ??
          (status === 200 ? "application/vnd.amazon.eventstream" : "application/json"),
        ...(test.omitRequestId === true ? {} : { "x-amzn-requestid": `rid-${test.name}` }),
        ...test.headers,
      });
      for (const chunk of test.chunks) {
        response.write(Buffer.from(chunk, "base64"));
      }
      response.end();
    });
  });
  await new Promise<void>((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      resolve();
    });
  });
  const address = server.address();
  if (address === null || typeof address === "string") {
    throw new Error("loopback server has no port");
  }
  const wireModel = {
    ...model,
    baseUrl: `http://127.0.0.1:${address.port}${test.trailingSlash === true ? "/" : ""}`,
  };
  const controller = new AbortController();
  if (test.abort === "before") {
    controller.abort();
  }
  const providerEvents: unknown[] = [];
  const responses: unknown[] = [];
  const options: BedrockOptions = {
    apiKey: "synthetic-bedrock-key",
    bearerToken: "synthetic-bedrock-token",
    env: { AWS_BEDROCK_FORCE_HTTP1: "1" },
    signal: controller.signal,
    headers: {
      "x-custom": "vector",
      authorization: "Bearer caller-must-not-win",
      "x-amz-date": "caller-must-not-win",
    },
    onResponse({ status, headers }) {
      responses.push([status, headers["x-amzn-requestid"]]);
    },
    onProviderStreamEvent(data) {
      providerEvents.push(blobToBase64(structuredClone(data)));
    },
  };
  const transcript = normalizeContext(context);
  let result: ReturnType<typeof stream>;
  if (test.simple === true) {
    const simpleOptions: SimpleStreamOptions = { reasoning: "high" };
    if (options.apiKey !== undefined) {
      simpleOptions.apiKey = options.apiKey;
    }
    if (options.env !== undefined) {
      simpleOptions.env = options.env;
    }
    if (options.signal !== undefined) {
      simpleOptions.signal = options.signal;
    }
    if (options.headers !== undefined) {
      simpleOptions.headers = options.headers;
    }
    if (options.onResponse !== undefined) {
      simpleOptions.onResponse = options.onResponse;
    }
    if (options.onProviderStreamEvent !== undefined) {
      simpleOptions.onProviderStreamEvent = options.onProviderStreamEvent;
    }
    result = streamSimple(wireModel, transcript, simpleOptions);
  } else {
    result = stream(wireModel, transcript, options);
  }
  const events: unknown[] = [];
  const push = result.push.bind(result);
  result.push = (event) => {
    if ("partial" in event) {
      const { partial: snapshot, ...fields } = event;
      events.push(
        "contentIndex" in event && event.type.startsWith("toolcall_")
          ? { ...fields, block: structuredClone(snapshot.content[event.contentIndex]) }
          : fields,
      );
    } else {
      events.push({ type: event.type, reason: event.reason });
    }
    push(event);
  };
  const message = scrubMessage(await result.result());
  await new Promise<void>((resolve) => {
    server.close(() => {
      resolve();
    });
  });
  return { ...test, requests, responses, providerEvents, events, message };
}

const document = {
  generator: {
    script: "scripts/parity/generate-bedrock-stream.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  },
  model,
  context,
  cases: [] as unknown[],
};
document.cases.push(...(await Promise.all(cases.map(capture))));
const target = "vectors/ai/bedrock-stream.json";
writeFileSync(target, `${JSON.stringify(document, null, 2)}\n`);
console.log(target, document.cases.length);
