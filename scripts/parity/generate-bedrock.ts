/**
 * `generate-bedrock.ts` — request-preparation vectors for `bedrock-converse-stream`
 * (AI-API-BEDROCK). pi's dist adapter is driven against an isolated loopback endpoint with a
 * synthetic bearer token; no custom fetch is installed. The hook-visible command input is recorded
 * with blobs as canonical base64 strings — the one blob form ovo exposes everywhere — while the
 * pinned AWS SDK supplies the real path and body bytes. After the handwritten cases, the pinned SDK
 * schema is walked from ConverseStreamRequest: for each reachable structure one replacement payload
 * is recorded with only its required members filled, plus the JSON pointers of those members,
 * proving the required-member contract against the schema itself.
 */
import { writeFileSync } from "node:fs";
import { createServer } from "node:http";
import type { IncomingMessage, ServerResponse } from "node:http";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { normalizeContext } from "@earendil-works/pi-ai";
import type { Context } from "@earendil-works/pi-ai";

const piAiDir = dirname(dirname(fileURLToPath(import.meta.resolve("@earendil-works/pi-ai"))));

type StreamFn = (
  model: unknown,
  context: unknown,
  options: Record<string, unknown>,
) => { result: () => Promise<unknown> };

type PayloadPatch = {
  set?: Record<string, unknown>;
  delete?: string[];
};

function isPayloadPatch(value: unknown): value is PayloadPatch {
  return typeof value === "object" && value !== null && "set" in value;
}

function requireRecord(value: unknown, name: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new Error(`${name} must be an object`);
  }
  // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- the object shape check above is the guard
  return value as Record<string, unknown>;
}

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

function isStrictLimitModule(
  value: unknown,
): value is { markStrictToolLimitsExceeded: (id: string) => void } {
  return (
    typeof value === "object" &&
    value !== null &&
    "markStrictToolLimitsExceeded" in value &&
    typeof value.markStrictToolLimitsExceeded === "function"
  );
}

const bedrockModule: unknown = await import(
  pathToFileURL(join(piAiDir, "dist/api/bedrock-converse-stream.js")).href
);
if (!isStreamModule(bedrockModule)) {
  throw new Error("bedrock-converse-stream dist module has no stream exports");
}
const strictLimitsModule: unknown = await import(
  pathToFileURL(join(piAiDir, "dist/api/strict-tool-limits.js")).href
);
if (!isStrictLimitModule(strictLimitsModule)) {
  throw new Error("strict-tool-limits dist module has no markStrictToolLimitsExceeded export");
}
const streamBedrock = bedrockModule.stream;
const streamBedrockSimple = bedrockModule.streamSimple;
const { markStrictToolLimitsExceeded } = strictLimitsModule;

// Synthetic auth must never depend on the host account. AWS settings, pi cache
// settings and proxy selection are all cleared before the SDK is driven.
for (const name of Object.keys(process.env)) {
  if (
    name.startsWith("AWS_") ||
    name.startsWith("PI_") ||
    name === "HTTP_PROXY" ||
    name === "HTTPS_PROXY" ||
    name === "http_proxy" ||
    name === "https_proxy" ||
    name === "NO_PROXY" ||
    name === "no_proxy"
  ) {
    // oxlint-disable-next-line typescript/no-dynamic-delete -- assigning undefined writes the string "undefined"
    delete process.env[name];
  }
}

type CapturedRequest = {
  path: string;
  body: string;
};

let currentCapture: CapturedRequest[] = [];
const server = createServer((request: IncomingMessage, response: ServerResponse) => {
  const chunks: Buffer[] = [];
  request.on("data", (chunk: Buffer) => {
    chunks.push(chunk);
  });
  request.on("end", () => {
    currentCapture.push({
      path: request.url ?? "",
      body: Buffer.concat(chunks).toString("utf8"),
    });
    response.writeHead(400, { "content-type": "application/json" });
    response.end(JSON.stringify({ message: "probe stop" }));
  });
});
await new Promise<void>((resolve) => {
  server.listen(0, "127.0.0.1", resolve);
});
const address = server.address();
if (typeof address !== "object" || address === null) {
  throw new Error("loopback server has no port");
}
const loopbackBaseUrl = `http://127.0.0.1:${address.port}`;

const usage = {
  input: 0,
  output: 0,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 0,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

function baseModel(id: string, name: string, extra: Record<string, unknown> = {}) {
  return {
    id,
    name,
    api: "bedrock-converse-stream",
    provider: "amazon-bedrock",
    baseUrl: "https://bedrock-runtime.us-east-1.amazonaws.com",
    input: ["text", "image"],
    cost: { input: 1, output: 2, cacheRead: 0.1, cacheWrite: 1 },
    reasoning: true,
    contextWindow: 200_000,
    maxTokens: 64_000,
    ...extra,
  };
}

const CLAUDE_BUDGET = baseModel("anthropic.claude-sonnet-4-5-v1:0", "Claude Sonnet 4.5", {
  compat: { supportsStrictMode: true },
});
const CLAUDE_ADAPTIVE = baseModel("anthropic.claude-opus-4-7-v1:0", "Claude Opus 4.7", {
  compat: { supportsStrictMode: true },
});
const GPT = baseModel("openai.gpt-5.2", "GPT 5.2");
const GPT_OSS = baseModel("openai.gpt-oss-120b-1:0", "GPT OSS 120B");
const KIMI = baseModel("moonshotai.kimi-k3.1", "Kimi K3.1", {
  thinkingLevelMap: {
    off: "none",
    minimal: null,
    low: "low",
    medium: "medium",
    high: "high",
  },
});
const NOVA = baseModel("amazon.nova-2-lite-v1:0", "Nova 2 Lite");

const user = (content: unknown) => ({ role: "user", content, timestamp: 0 });
const ctx = (messages: unknown[], systemPrompt?: string, tools?: unknown[]) => ({
  systemPrompt,
  messages,
  tools: tools ?? [],
});
const tool = (name: string, constrainedSampling?: unknown) => ({
  name,
  description: `${name} tool`,
  parameters: {
    type: "object",
    properties: { path: { type: "string" } },
    required: ["path"],
  },
  ...(constrainedSampling === undefined ? {} : { constrainedSampling }),
});
const emptyKeyTool = (name: string) => ({
  ...tool(name),
  parameters: {
    type: "object",
    properties: { path: { type: "string" } },
    required: ["path"],
    "": { nested: { "": 1 }, array: [{ "": 2, yes: true }] },
    nested: { "": 3, inside: [{ "": 4 }] },
  },
});

// A hook replacement can reintroduce empty document keys after pi's tool-input
// sanitizer has already run. This full message list replaces the history case's
// converted messages and proves those hook-returned keys survive serialization.
const hookMessagesWithEmptyToolInput = () => [
  {
    role: "user",
    content: [{ text: "use the tool" }],
  },
  {
    role: "assistant",
    content: [
      {
        toolUse: {
          toolUseId: "bad_id_with__chars_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
          name: "read",
          input: {
            path: "a",
            nested: {
              keep: [{ yes: true }],
              "": { hook: [{ "": 1 }] },
            },
            "": [{ "": 2, yes: true }],
          },
        },
      },
      {
        toolUse: {
          toolUseId: "call-2",
          name: "read",
          input: { path: "b" },
        },
      },
    ],
  },
  {
    role: "user",
    content: [
      {
        toolResult: {
          toolUseId: "bad_id_with__chars_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
          content: [{ text: "result" }],
          status: "success",
        },
      },
      {
        toolResult: {
          toolUseId: "call-2",
          content: [{ text: "second result" }],
          status: "success",
        },
      },
    ],
  },
  {
    role: "user",
    content: [{ text: "done" }, { cachePoint: { type: "default" } }],
  },
];

const assistant = (model: Record<string, unknown>, content: unknown[]) => ({
  role: "assistant",
  content,
  api: model["api"],
  provider: model["provider"],
  model: model["id"],
  usage,
  stopReason: "stop",
  timestamp: 0,
});
const toolResult = (
  toolCallId: string,
  content: unknown[],
  isError = false,
  toolName = "read",
) => ({
  role: "toolResult",
  toolCallId,
  toolName,
  content,
  isError,
  timestamp: 0,
});
const text = (value: string) => ({ type: "text", text: value });
const image = (mimeType = "image/png", data = "AAEC") => ({ type: "image", mimeType, data });
const pngImage = image();

const BASE_OPTIONS = {
  bearerToken: "synthetic-bedrock-token",
  region: "us-east-1",
  env: { AWS_BEDROCK_FORCE_HTTP1: "1" },
};

const REQUEST_CASES: Array<Record<string, unknown>> = [
  {
    name: "claude-basic-cache",
    model: CLAUDE_BUDGET,
    context: ctx([user("hello")], "system prompt"),
    options: BASE_OPTIONS,
  },
  {
    name: "claude-budget-thinking-custom",
    model: CLAUDE_BUDGET,
    context: ctx([user("think")], "system prompt"),
    options: {
      ...BASE_OPTIONS,
      reasoning: "high",
      thinkingBudgets: { high: 4096 },
      maxTokens: 8192,
      temperature: 0.25,
    },
  },
  {
    name: "claude-budget-interleaving-off",
    model: CLAUDE_BUDGET,
    context: ctx([user("think")]),
    options: { ...BASE_OPTIONS, reasoning: "medium", interleavedThinking: false },
  },
  {
    name: "claude-budget-thinking-display-omitted",
    model: CLAUDE_BUDGET,
    context: ctx([user("think")]),
    options: { ...BASE_OPTIONS, reasoning: "low", thinkingDisplay: "omitted" },
  },
  {
    name: "claude-adaptive-native-xhigh",
    model: CLAUDE_ADAPTIVE,
    context: ctx([user("think")], "adaptive system"),
    options: { ...BASE_OPTIONS, reasoning: "xhigh" },
  },
  {
    name: "claude-adaptive-govcloud",
    model: CLAUDE_ADAPTIVE,
    context: ctx([user("think")]),
    options: { ...BASE_OPTIONS, region: "us-gov-west-1", reasoning: "high" },
  },
  {
    name: "claude-adaptive-govcloud-ambient-region",
    model: CLAUDE_ADAPTIVE,
    context: ctx([user("think")]),
    options: { ...BASE_OPTIONS, region: undefined, reasoning: "high" },
    processEnv: { AWS_REGION: "us-gov-west-1" },
  },
  {
    name: "claude-adaptive-profile-name-normalized",
    model: {
      ...CLAUDE_ADAPTIVE,
      id: "arn:aws-bedrock:us-east-1:123456789012:application-inference-profile/profile-id",
      name: "Custom  Claude_Opus.4.7",
    },
    context: ctx([user("profile")], "profile system"),
    options: { ...BASE_OPTIONS, reasoning: "xhigh" },
  },
  // streamSimple rebuilds generic StreamOptions and drops Bedrock-only bearerToken;
  // apiKey is the simple path's synthetic credential input.
  {
    name: "simple-no-reasoning-tool-none",
    model: CLAUDE_BUDGET,
    context: ctx([user("plain")], "system prompt", [tool("read")]),
    options: { ...BASE_OPTIONS, apiKey: "synthetic-bedrock-token", toolChoice: "none" },
    simple: true,
  },
  {
    name: "simple-budget-claude",
    simple: true,
    model: CLAUDE_BUDGET,
    context: ctx([user("simple thinking")], "system prompt"),
    options: {
      ...BASE_OPTIONS,
      apiKey: "synthetic-bedrock-token",
      reasoning: "high",
      thinkingBudgets: { high: 70_000 },
    },
  },
  {
    name: "simple-high-usage-context-clamp",
    simple: true,
    model: CLAUDE_BUDGET,
    context: ctx([
      {
        ...assistant(CLAUDE_BUDGET, [text("prior answer")]),
        usage: { ...usage, totalTokens: 129_997 },
      },
      user("continue"),
    ]),
    options: {
      ...BASE_OPTIONS,
      apiKey: "synthetic-bedrock-token",
      reasoning: "high",
      thinkingBudgets: { high: 70_000 },
    },
  },
  {
    name: "simple-adaptive-claude",
    simple: true,
    model: CLAUDE_ADAPTIVE,
    context: ctx([user("simple adaptive")]),
    options: { ...BASE_OPTIONS, apiKey: "synthetic-bedrock-token", reasoning: "max" },
  },
  {
    name: "gpt-nested-effort",
    model: GPT,
    context: ctx([user("gpt")]),
    options: { ...BASE_OPTIONS, reasoning: "minimal" },
  },
  {
    name: "gpt-oss-flat-xhigh",
    model: GPT_OSS,
    context: ctx([user("gpt oss")]),
    options: { ...BASE_OPTIONS, reasoning: "xhigh" },
  },
  {
    name: "kimi-mapped-off",
    model: KIMI,
    context: ctx([user("kimi")]),
    options: BASE_OPTIONS,
  },
  {
    name: "nova-no-guessed-effort",
    model: NOVA,
    context: ctx([user("nova")]),
    options: { ...BASE_OPTIONS, reasoning: "high" },
  },
  {
    name: "tools-strict-auto",
    model: CLAUDE_BUDGET,
    context: ctx([user("read")], "tools system", [
      tool("read", { type: "json_schema", strict: "prefer" }),
    ]),
    options: { ...BASE_OPTIONS, toolChoice: "auto" },
    expectHasPreferredStrictTools: true,
  },
  {
    name: "tools-none-suppressed",
    model: CLAUDE_BUDGET,
    context: ctx([user("read")], "tools system", [tool("read")]),
    options: { ...BASE_OPTIONS, toolChoice: "none" },
  },
  {
    name: "tools-any-choice",
    model: CLAUDE_BUDGET,
    context: ctx([user("read")], undefined, [tool("read")]),
    options: { ...BASE_OPTIONS, toolChoice: "any" },
  },
  {
    name: "tools-named-choice-disable-preferred",
    model: CLAUDE_BUDGET,
    context: ctx([user("read")], undefined, [
      tool("read", { type: "json_schema", strict: "prefer" }),
    ]),
    options: {
      ...BASE_OPTIONS,
      toolChoice: { type: "tool", name: "read" },
      sessionId: "bedrock-vector-strict-limit",
    },
    disablePreferredStrictTools: true,
    expectHasPreferredStrictTools: false,
  },
  {
    name: "tools-required-incompatible",
    model: { ...NOVA, compat: { supportsStrictMode: false } },
    context: ctx([user("read")], undefined, [
      tool("read", { type: "json_schema", strict: "require" }),
    ]),
    options: BASE_OPTIONS,
  },
  {
    name: "history-tool-calls-and-results",
    model: CLAUDE_BUDGET,
    context: ctx(
      [
        user("use the tool"),
        {
          ...assistant(CLAUDE_BUDGET, [
            {
              type: "toolCall",
              id: `bad id/with🙂chars_${"x".repeat(80)}`,
              name: "read",
              arguments: {
                path: "a",
                "": { dropped: true },
                nested: { "": 1, keep: [{ "": 2, yes: true }] },
              },
            },
            { type: "toolCall", id: "call-2", name: "read", arguments: { path: "b" } },
          ]),
          api: "openai-responses",
          provider: "openai",
          model: "gpt-5.2",
        },
        toolResult(`bad id/with🙂chars_${"x".repeat(80)}`, [text("result")]),
        toolResult("call-2", [text("second result")]),
        user("done"),
      ],
      undefined,
      [emptyKeyTool("read")],
    ),
    options: BASE_OPTIONS,
    payloadPatch: {
      set: {
        messages: hookMessagesWithEmptyToolInput(),
        additionalModelRequestFields: {
          "": { nested: { "": 1 }, array: [{ "": 2, yes: true }] },
          outer: { "": [{ "": 3 }], keep: "yes" },
        },
      },
    },
  },
  {
    name: "claude-error-result-images",
    model: CLAUDE_BUDGET,
    context: ctx([
      assistant(CLAUDE_BUDGET, [
        { type: "toolCall", id: "call-1", name: "read", arguments: { path: "a" } },
      ]),
      toolResult("call-1", [text("failed"), pngImage], true),
    ]),
    options: BASE_OPTIONS,
  },
  {
    name: "nonclaude-error-result-images",
    model: NOVA,
    context: ctx([
      assistant(NOVA, [{ type: "toolCall", id: "call-1", name: "read", arguments: { path: "a" } }]),
      toolResult("call-1", [text("failed"), pngImage], true),
    ]),
    options: BASE_OPTIONS,
  },
  {
    name: "claude-reasoning-replay",
    model: CLAUDE_BUDGET,
    context: ctx([
      assistant(CLAUDE_BUDGET, [
        { type: "thinking", thinking: "signed reasoning", thinkingSignature: "signature-opaque" },
        { type: "thinking", thinking: "unsigned reasoning" },
        { type: "thinking", thinking: "", thinkingSignature: "AAE", redacted: true },
        { type: "thinking", thinking: "", thinkingSignature: "not base64!", redacted: true },
      ]),
      user("continue"),
    ]),
    options: { ...BASE_OPTIONS, reasoning: "high" },
  },
  {
    name: "claude-redacted-noncanonical-base64",
    model: CLAUDE_BUDGET,
    context: ctx([
      assistant(CLAUDE_BUDGET, [
        { type: "thinking", thinking: "", thinkingSignature: "AB==", redacted: true },
      ]),
      user("continue"),
    ]),
    options: { ...BASE_OPTIONS, reasoning: "high" },
  },
  {
    name: "nonclaude-reasoning-replay",
    model: KIMI,
    context: ctx([
      assistant(KIMI, [
        { type: "thinking", thinking: "reasoning without signature", thinkingSignature: "dropped" },
      ]),
      user("continue"),
    ]),
    options: { ...BASE_OPTIONS, reasoning: "low" },
  },
  {
    name: "reasoning-replay-disabled",
    model: { ...KIMI, compat: { supportsReasoningReplay: false } },
    context: ctx([
      assistant(KIMI, [
        { type: "thinking", thinking: "must be skipped", thinkingSignature: "AAEC" },
        text("visible answer"),
      ]),
      user("continue"),
    ]),
    options: { ...BASE_OPTIONS, reasoning: "low" },
  },
  {
    name: "user-images-and-blanks",
    model: CLAUDE_BUDGET,
    context: ctx([user([text("   "), pngImage, text("after image")]), user("")]),
    options: BASE_OPTIONS,
  },
  {
    name: "user-image-noncanonical-base64",
    model: CLAUDE_BUDGET,
    context: ctx([user([image("image/png", "AB==")])]),
    options: BASE_OPTIONS,
  },
  {
    name: "user-image-formats",
    model: CLAUDE_BUDGET,
    context: ctx([
      user([
        image("image/jpeg"),
        image("image/jpg"),
        image("image/png"),
        image("image/gif"),
        image("image/webp"),
      ]),
    ]),
    options: BASE_OPTIONS,
  },
  {
    name: "unsupported-image",
    model: CLAUDE_BUDGET,
    context: ctx([user([image("image/tiff")])]),
    options: BASE_OPTIONS,
  },
  {
    name: "cache-long",
    model: CLAUDE_BUDGET,
    context: ctx([user("cache")], "system prompt"),
    options: { ...BASE_OPTIONS, cacheRetention: "long" },
  },
  {
    name: "cache-none",
    model: CLAUDE_BUDGET,
    context: ctx([user("cache")], "system prompt"),
    options: { ...BASE_OPTIONS, cacheRetention: "none" },
  },
  {
    name: "cache-long-from-ambient-env",
    model: CLAUDE_BUDGET,
    context: ctx([user("cache")], "system prompt"),
    options: BASE_OPTIONS,
    processEnv: { PI_CACHE_RETENTION: "long" },
  },
  {
    name: "cache-forced-from-ambient-env",
    model: NOVA,
    context: ctx([user("cache")], "system prompt"),
    options: BASE_OPTIONS,
    processEnv: { AWS_BEDROCK_FORCE_CACHE: "1" },
  },
  {
    name: "cache-scoped-env-overrides-ambient",
    model: NOVA,
    context: ctx([user("cache")], "system prompt"),
    options: {
      ...BASE_OPTIONS,
      env: { ...BASE_OPTIONS.env, AWS_BEDROCK_FORCE_CACHE: "0" },
    },
    processEnv: { AWS_BEDROCK_FORCE_CACHE: "1" },
  },
  {
    name: "cache-forced-nonclaude",
    model: NOVA,
    context: ctx([user("cache")], "system prompt"),
    options: {
      ...BASE_OPTIONS,
      env: { ...BASE_OPTIONS.env, AWS_BEDROCK_FORCE_CACHE: "1" },
    },
  },
  {
    name: "collapsed-system-messages",
    model: CLAUDE_BUDGET,
    context: ctx(
      [
        user("first"),
        {
          role: "system",
          content: "later instruction",
          sections: { extra: "section text", gone: null },
          timestamp: 1,
        },
        user("second"),
      ],
      "base prompt",
    ),
    options: BASE_OPTIONS,
  },
  {
    name: "request-metadata",
    model: CLAUDE_BUDGET,
    context: ctx([user("metadata")]),
    options: {
      ...BASE_OPTIONS,
      requestMetadata: { team: "vectors", workload: "bedrock-request" },
    },
  },
  {
    name: "payload-reordered-schema-fields",
    model: CLAUDE_BUDGET,
    context: ctx([user("hook")], undefined, [tool("read")]),
    options: BASE_OPTIONS,
    payloadPatch: {
      delete: ["inferenceConfig", "toolConfig"],
      set: {
        requestMetadata: { hook: "yes" },
        additionalModelRequestFields: { hook_field: true },
        toolConfig: {
          tools: [
            {
              toolSpec: {
                description: "hook",
                inputSchema: { json: { type: "object" } },
                name: "hooked",
              },
            },
          ],
        },
        inferenceConfig: { temperature: 0.5, maxTokens: 123 },
      },
    },
  },
  {
    name: "payload-unknown-union-fields",
    model: CLAUDE_BUDGET,
    context: ctx([user("hook")]),
    options: BASE_OPTIONS,
    payloadPatch: {
      set: {
        messages: [
          {
            role: "user",
            content: [
              { $unknown: ["mystery", { x: 1 }] },
              { __type: "com.amazonaws.bedrockruntime#Unknown", mystery: { x: 2 } },
              { text: "kept", __type: "custom", extra: { "": [3] } },
              // Known union member names inside $unknown are the same raw
              // escape: the pinned SDK writes the value as a document for
              // every tag and never compares it with the known members.
              { $unknown: ["text", "raw"] },
              { $unknown: ["toolUse", { toolUseId: "u", name: "read" }] },
              { image: { format: "png", source: { $unknown: ["bytes", { "0": 1 }] } } },
            ],
          },
        ],
      },
    },
  },
  {
    name: "payload-delete-model-id",
    model: CLAUDE_BUDGET,
    context: ctx([user("hook")]),
    options: BASE_OPTIONS,
    payloadPatch: { delete: ["modelId"], set: {} },
  },
  {
    name: "encoded-model-id",
    model: {
      ...CLAUDE_BUDGET,
      id: "arn:aws-bedrock:us-east-1:123456789012:inference-profile/Claude Sonnet_4.5:test!",
    },
    context: ctx([user("encode")]),
    options: BASE_OPTIONS,
  },
];

// --- Required-member cases proven against the pinned SDK schema -----------------
//
// The smithy schema of every shape is exported from the SDK runtime as a compact
// array: [kind, namespace, name, traits, members..., count]. For a structure
// (kind 3) the members are the parallel arrays of names and type references at
// indexes 4/5 and the trailing number counts the leading required members in
// schema order. Type references are scalars (0 string, 1 numeric, 2 boolean,
// 15 document, 21 blob; 64/128 are the list/map modifiers), thunks resolving to
// nested schemas, or either of those wrapped as [reference, traits].
const bedrockSdkRequire = createRequire(join(piAiDir, "package.json"));
const bedrockSdk: unknown = bedrockSdkRequire("@aws-sdk/client-bedrock-runtime");
const rootSchemaExport = requireRecord(bedrockSdk, "bedrock sdk exports")["ConverseStreamRequest$"];
if (!Array.isArray(rootSchemaExport)) {
  throw new TypeError("ConverseStreamRequest$ schema export missing");
}
const rootSchema: unknown[] = rootSchemaExport;

const LIST_KIND = 1;
const MAP_KIND = 2;
const STRUCT_KIND = 3;
const UNION_KIND = 4;
const LIST_MODIFIER = 64;
const MAP_MODIFIER = 128;

type ResolvedType = { scalar: number } | { kind: number; schema: unknown[] };

function resolveTypeRef(reference: unknown): ResolvedType | undefined {
  let inner: unknown = reference;
  while (Array.isArray(inner)) {
    inner = inner.at(0);
  }
  if (typeof inner === "number") {
    return { scalar: inner };
  }
  if (typeof inner === "function") {
    // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- smithy schema thunks return the compact schema array
    const schema = (inner as () => unknown[])();
    if (Array.isArray(schema) && typeof schema[0] === "number") {
      return { kind: schema[0], schema };
    }
  }
  return undefined;
}

function memberTables(schema: unknown[]): { names: string[]; types: unknown[] } {
  const names = schema.at(4);
  const types = schema.at(5);
  if (!Array.isArray(names) || !Array.isArray(types)) {
    throw new TypeError("malformed schema member tables");
  }
  return {
    names: names.map((name) => {
      if (typeof name !== "string") {
        throw new TypeError("schema member name is not a string");
      }
      return name;
    }),
    types,
  };
}

function structRequiredCount(schema: unknown[]): number {
  const count = schema.at(6);
  return typeof count === "number" ? count : 0;
}

function containerEntry(schema: unknown[], index: number): unknown {
  const entry = schema[index];
  return Array.isArray(entry) ? entry[0] : entry;
}

function memberType(schema: unknown[], member: string): unknown {
  const { names, types } = memberTables(schema);
  const index = names.indexOf(member);
  if (index === -1) {
    throw new Error(`schema member ${member} missing`);
  }
  return types[index];
}

function hasModifier(tag: number, modifier: number): boolean {
  return Math.floor(tag / modifier) % 2 === 1;
}

// The minimal type-valid value for a schema position: required structure
// members filled recursively, empty containers and unions, scalar zero values.
// Empty base64 is the canonical encoding of zero bytes, so "" is valid for
// both strings and blobs.
function fillerFor(reference: unknown, depth: number): unknown {
  const resolved = resolveTypeRef(reference);
  if (resolved === undefined) {
    throw new Error("unresolvable schema type reference");
  }
  if ("scalar" in resolved) {
    const tag = resolved.scalar;
    if (hasModifier(tag, LIST_MODIFIER)) {
      return [];
    }
    if (hasModifier(tag, MAP_MODIFIER)) {
      return {};
    }
    if (tag === 2) {
      return false;
    }
    if (tag === 15) {
      return {};
    }
    if (tag === 0 || tag === 21) {
      return "";
    }
    return 0;
  }
  if (resolved.kind === LIST_KIND) {
    return [];
  }
  if (resolved.kind === MAP_KIND || resolved.kind === UNION_KIND) {
    return {};
  }
  if (depth > 8) {
    return {};
  }
  return minimalStructFill(resolved.schema, depth);
}

function minimalStructFill(schema: unknown[], depth: number): Record<string, unknown> {
  const filled: Record<string, unknown> = {};
  const { names, types } = memberTables(schema);
  for (const [index, name] of names.entries()) {
    if (index >= structRequiredCount(schema)) {
      break;
    }
    filled[name] = fillerFor(types[index], depth + 1);
  }
  return filled;
}

// The minimal request payload containing an instance of the target structure
// at the end of the member path: ancestors hold only their own required
// members plus the chain member. Containers are transparent to the path: the
// envelope descends through them even when the chain is fully consumed,
// because the target structure itself can sit directly inside a list or map.
function envelopeFor(reference: unknown, path: string[], depth: number): unknown {
  const resolved = resolveTypeRef(reference);
  if (resolved === undefined || "scalar" in resolved) {
    throw new Error(`path ${path.join(".")} continues into a scalar`);
  }
  if (resolved.kind === LIST_KIND) {
    return [envelopeFor(containerEntry(resolved.schema, 4), path, depth + 1)];
  }
  if (resolved.kind === MAP_KIND) {
    return { k: envelopeFor(containerEntry(resolved.schema, 5), path, depth + 1) };
  }
  const [member, ...rest] = path;
  const envelope: Record<string, unknown> =
    resolved.kind === STRUCT_KIND ? minimalStructFill(resolved.schema, depth) : {};
  if (member === undefined) {
    return envelope;
  }
  envelope[member] = envelopeFor(memberType(resolved.schema, member), rest, depth + 1);
  return envelope;
}

function escapePointer(segment: string): string {
  return segment.replaceAll("~", "~0").replaceAll("/", "~1");
}

// The JSON pointer of the target structure inside the envelope. Containers
// contribute their synthetic positions (index 0, key "k") the same way the
// envelope produces them, including trailing wrappers around the target.
function pointerBase(reference: unknown, path: string[]): string {
  const segments: string[] = [];
  let current = reference;
  let index = 0;
  for (;;) {
    const resolved = resolveTypeRef(current);
    if (resolved === undefined || "scalar" in resolved) {
      throw new Error("pointer path continues into a scalar");
    }
    if (resolved.kind === LIST_KIND) {
      segments.push("0");
      current = containerEntry(resolved.schema, 4);
      continue;
    }
    if (resolved.kind === MAP_KIND) {
      segments.push("k");
      current = containerEntry(resolved.schema, 5);
      continue;
    }
    const member = path[index];
    if (member === undefined) {
      break;
    }
    segments.push(escapePointer(member));
    current = memberType(resolved.schema, member);
    index += 1;
  }
  return `/${segments.join("/")}`;
}

// Breadth-first from the request root; the first path reaching each structure
// or union wins, which keeps the envelopes minimal and the output deterministic.
const walked = new Map<string, { schema: unknown[]; kind: number; path: string[] }>();
const queue: Array<{ reference: unknown; path: string[] }> = [
  { reference: () => rootSchema, path: [] },
];
for (;;) {
  const next = queue.shift();
  if (next === undefined) {
    break;
  }
  const resolved = resolveTypeRef(next.reference);
  if (resolved === undefined || "scalar" in resolved) {
    continue;
  }
  if (resolved.kind === LIST_KIND) {
    queue.push({ reference: containerEntry(resolved.schema, 4), path: next.path });
    continue;
  }
  if (resolved.kind === MAP_KIND) {
    queue.push({ reference: containerEntry(resolved.schema, 5), path: next.path });
    continue;
  }
  if (resolved.kind !== STRUCT_KIND && resolved.kind !== UNION_KIND) {
    continue;
  }
  const key = `${String(resolved.schema.at(1))}#${String(resolved.schema.at(2))}`;
  if (walked.has(key)) {
    continue;
  }
  walked.set(key, { schema: resolved.schema, kind: resolved.kind, path: next.path });
  const { names, types } = memberTables(resolved.schema);
  for (const [memberIndex, member] of names.entries()) {
    queue.push({ reference: types[memberIndex], path: [...next.path, member] });
  }
}

for (const [key, walkedEntry] of walked) {
  if (walkedEntry.kind !== STRUCT_KIND || key.endsWith("#ConverseStreamRequest")) {
    continue;
  }
  const shapeName = key.split("#").pop();
  if (shapeName === undefined) {
    throw new Error("schema key without a shape name");
  }
  const payload = envelopeFor(() => rootSchema, walkedEntry.path, 0);
  const base = pointerBase(() => rootSchema, walkedEntry.path);
  const { names } = memberTables(walkedEntry.schema);
  const pointers: string[] = [];
  for (const [index, member] of names.entries()) {
    if (index >= structRequiredCount(walkedEntry.schema)) {
      break;
    }
    pointers.push(`${base}/${escapePointer(member)}`);
  }
  REQUEST_CASES.push({
    name: `required-members-${shapeName.toLowerCase()}`,
    model: CLAUDE_BUDGET,
    context: ctx([user("schema")]),
    options: BASE_OPTIONS,
    payloadReplace: payload,
    requiredMemberPointers: pointers,
  });
}

// Blobs are one canonical base64 string everywhere in ovo: what the hook sees,
// what it returns and what the serializer consumes. The recording converts the
// SDK's Uint8Array values to that form so the vectors mirror ovo's hook input.
function blobsToBase64(value: unknown): unknown {
  if (value instanceof Uint8Array) {
    return Buffer.from(value).toString("base64");
  }
  if (Array.isArray(value)) {
    return value.map(blobsToBase64);
  }
  if (typeof value === "object" && value !== null) {
    return Object.fromEntries(
      Object.entries(value).map(([key, item]) => [key, blobsToBase64(item)]),
    );
  }
  return value;
}

const results: Array<Record<string, unknown>> = [];
for (const testCase of REQUEST_CASES) {
  currentCapture = [];
  let failure: string | undefined;
  let hookPayload: unknown;
  const patchValue = testCase["payloadPatch"];
  const patch = isPayloadPatch(patchValue) ? patchValue : undefined;
  const options = { ...requireRecord(testCase["options"], "case options") };
  const model = requireRecord(testCase["model"], "case model");
  const processEnv = requireRecord(testCase["processEnv"] ?? {}, "case processEnv");
  const previousProcessEnv = new Map<string, string | undefined>();
  for (const [key, value] of Object.entries(processEnv)) {
    if (typeof value !== "string") {
      throw new TypeError("case processEnv values must be strings");
    }
    previousProcessEnv.set(key, process.env[key]);
    process.env[key] = value;
  }
  try {
    if (testCase["disablePreferredStrictTools"] === true) {
      markStrictToolLimitsExceeded("bedrock-vector-strict-limit");
    }
    const replace = testCase["payloadReplace"];
    const onPayload = (params: Record<string, unknown>) => {
      hookPayload = blobsToBase64(structuredClone(params));
      if (replace !== undefined) {
        return structuredClone(replace);
      }
      if (!patch) {
        return undefined;
      }
      const drop = new Set<string>(patch.delete);
      const next = Object.fromEntries(Object.entries(params).filter(([key]) => !drop.has(key)));
      Object.assign(next, patch.set ?? {});
      return next;
    };
    const run = testCase["simple"] === true ? streamBedrockSimple : streamBedrock;
    const stream = run(
      { ...model, baseUrl: loopbackBaseUrl },
      // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- case contexts are handwritten Context literals
      normalizeContext(testCase["context"] as Context),
      { ...options, onPayload },
    );
    // oxlint-disable-next-line no-await-in-loop -- sequential by design (one loopback capture slot)
    const message = await stream.result();
    if (typeof message === "object" && message !== null && "errorMessage" in message) {
      failure = String(message.errorMessage);
    }
  } catch (error) {
    failure = error instanceof Error ? error.message : String(error);
  } finally {
    for (const [key, value] of previousProcessEnv) {
      if (value === undefined) {
        // oxlint-disable-next-line typescript/no-dynamic-delete -- assigning undefined writes the string "undefined"
        delete process.env[key];
      } else {
        process.env[key] = value;
      }
    }
  }
  const [captured] = currentCapture;
  results.push({
    ...testCase,
    hookPayload,
    request: captured ?? { error: failure ?? "no request was sent" },
  });
}
server.close();

const output = {
  generator: {
    script: "scripts/parity/generate-bedrock.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  },
  cases: results,
};
writeFileSync("vectors/ai/bedrock-request.json", `${JSON.stringify(output, null, "\t")}\n`);
