// Ported from earendil-works/pi packages/ai/test/azure-openai-base-url.test.ts (MIT).
/**
 * `generate-azure.ts` — vectors for Azure OpenAI request shape. Each case drives the real dist
 * provider's `stream`/`streamSimple` with a recording `fetch`; Responses cases exercise the raw
 * adapter dispatch and Chat Completions cases exercise the provider wrapper that resolves the
 * endpoint and substitutes the deployment before a caller's `onPayload`.
 *
 * The SDK's `x-stainless-*` telemetry and pi's machine-shaped default user-agent are stripped (the
 * `sdk-headers` divergence class). The SDK also reads OpenAI organization, project, base-url and
 * custom-header variables from the process environment; they are removed before import because ovo
 * never reads them. `ambientEnv` is installed in `process.env` for the one upstream call, while
 * `env` remains the request-scoped override.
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
  "PI_CACHE_RETENTION",
]) {
  Reflect.deleteProperty(process.env, key);
}

type Json = Record<string, unknown>;
type StreamResult = { result: () => Promise<unknown> };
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

const RESPONSES_SSE = [
  "event: response.completed",
  'data: {"type":"response.completed","response":{"id":"resp_1","status":"completed","output":[]}}',
  "",
  "",
].join("\n");
const COMPLETIONS_SSE = [
  'data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":0,"model":"deployment","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}',
  "",
  'data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":0,"model":"deployment","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
  "",
  'data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":0,"model":"deployment","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}',
  "",
  "data: [DONE]",
  "",
  "",
].join("\n");

type CapturedRequest = { url: string; headers: Record<string, string>; body: string };

function captureFetch(recorded: CapturedRequest[]): typeof globalThis.fetch {
  return async (url: string | URL | Request, init?: RequestInit) => {
    const headers: Record<string, string> = {};
    for (const [key, value] of new Headers(init?.headers)) {
      if (!key.startsWith("x-stainless-") && !(key === "user-agent" && value.startsWith("pi/"))) {
        headers[key] = value;
      }
    }
    recorded.push({
      url: url instanceof URL ? url.href : typeof url === "string" ? url : url.url,
      headers,
      body: typeof init?.body === "string" ? init.body : await new Response(init?.body).text(),
    });
    const target = recorded.at(-1)?.url ?? "";
    const sse = target.includes("/chat/completions") ? COMPLETIONS_SSE : RESPONSES_SSE;
    return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
  };
}

const usageZero = {
  input: 0,
  output: 0,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 0,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};
const user = (content: unknown, timestamp = 0) => ({ role: "user", content, timestamp });
const system = (content: string, timestamp = 0, extra: Json = {}) => ({
  role: "system",
  content,
  ...extra,
  timestamp,
});
const assistant = (content: unknown[], extra: Json = {}) => ({
  role: "assistant",
  content,
  api: "azure-openai-responses",
  provider: "azure",
  model: "gpt-4o-mini",
  usage: usageZero,
  stopReason: content.some(
    (block) =>
      typeof block === "object" && block !== null && "type" in block && block.type === "toolCall",
  )
    ? "toolUse"
    : "stop",
  timestamp: 0,
  ...extra,
});
const toolResult = (toolCallId: string, content: unknown[], toolName = "read") => ({
  role: "toolResult",
  toolCallId,
  toolName,
  content,
  isError: false,
  timestamp: 0,
});
const tool = (name: string, constrainedSampling?: unknown, parameters?: Json) => ({
  name,
  description: `${name} tool`,
  parameters: parameters ?? {
    type: "object",
    properties: { path: { type: "string" } },
    required: ["path"],
  },
  ...(constrainedSampling === undefined ? {} : { constrainedSampling }),
});
const grammarTool = (variants: Json) =>
  tool(
    "patch",
    { type: "grammar", variants },
    { type: "object", properties: { input: { type: "string" } }, required: ["input"] },
  );
const ctx = (messages: unknown[], systemPrompt?: string, tools?: unknown[]) => ({
  ...(systemPrompt === undefined ? {} : { systemPrompt }),
  messages,
  ...(tools === undefined ? {} : { tools }),
});

const catalogModel = (id: string): Json => {
  const model = azure.getModels().find((candidate) => candidate.id === id);
  if (!model) {
    throw new Error(`missing azure catalog model ${id}`);
  }
  return structuredClone(model) as Json;
};
const responsesModel = (overrides: Json = {}): Json => ({
  ...catalogModel("gpt-4o-mini"),
  ...overrides,
});
const reasoningResponsesModel = (overrides: Json = {}): Json =>
  responsesModel({
    id: "gpt-5-mini",
    name: "GPT-5 Mini",
    reasoning: true,
    input: ["text"],
    contextWindow: 400_000,
    maxTokens: 128_000,
    inputLimits: undefined,
    ...overrides,
  });
const deepseekModel = (): Json => catalogModel("deepseek-v4-pro");

const AZURE_BASE = "https://my-resource.openai.azure.com";
const baseOptions = (extra: Json = {}): Json => ({
  apiKey: "azure-test-key",
  maxRetries: 0,
  azureBaseUrl: AZURE_BASE,
  ...extra,
});

type PayloadPatch = { set?: Record<string, unknown>; delete?: string[] };
type TestCase = {
  name: string;
  simple?: boolean;
  model: Json;
  context: unknown;
  options: Json;
  ambientEnv?: Record<string, string>;
  payloadPatch?: PayloadPatch;
  payloadUndefined?: boolean;
  payloadNull?: boolean;
  captureHook?: boolean;
};

const CASES: TestCase[] = [
  {
    name: "responses-basic-text",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions(),
  },
  {
    name: "responses-resource-name-env",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: { apiKey: "azure-test-key", maxRetries: 0 },
    ambientEnv: { AZURE_OPENAI_RESOURCE_NAME: "env-resource" },
  },
  {
    name: "responses-base-beats-resource-across-sources",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: {
      apiKey: "azure-test-key",
      maxRetries: 0,
      azureResourceName: "option-resource",
      env: { AZURE_OPENAI_BASE_URL: "https://scoped.openai.azure.com/" },
    },
    ambientEnv: { AZURE_OPENAI_RESOURCE_NAME: "ambient-resource" },
  },
  {
    name: "responses-normalize-cognitive-root",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({
      azureBaseUrl: "https://marc-quicktests-resource.cognitiveservices.azure.com",
    }),
  },
  {
    name: "responses-normalize-foundry-root",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({ azureBaseUrl: "https://marc-quicktests-resource.ai.azure.com" }),
  },
  {
    name: "responses-normalize-openai-and-strip-query",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({
      azureBaseUrl: "https://my-resource.openai.azure.com/openai?api-version=2024-12-01",
    }),
  },
  {
    name: "responses-normalize-responses-path",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({
      azureBaseUrl: "https://my-resource.services.ai.azure.com/openai/v1/responses",
    }),
  },
  {
    name: "responses-custom-proxy-preserves-query",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({ azureBaseUrl: "https://my-proxy.example.com/v1?custom=true" }),
  },
  {
    name: "responses-azure-v1-preserve-query",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({
      azureBaseUrl: "https://my-resource.openai.azure.com/openai/v1?existing=1",
    }),
  },
  {
    name: "responses-base-api-version-overridden",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({
      azureBaseUrl: "https://proxy.example.com/openai/v1?api-version=old&existing=1",
    }),
  },
  {
    name: "responses-base-repeated-api-version-query-decoding",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({
      azureBaseUrl:
        "https://proxy.example.com/openai/v1?api-version=old&api-version=older&x=a+b%2Bc",
    }),
  },
  {
    name: "responses-custom-proxy-repeated-query",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({
      azureBaseUrl: "https://my-proxy.example.com/v1?custom=true&custom=false",
    }),
  },
  {
    name: "responses-custom-proxy-repeated-query-encoding",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({
      azureBaseUrl: "https://my-proxy.example.com/v1?custom=a%20b%2Bc&custom=x%2Ay",
    }),
  },
  {
    name: "responses-custom-proxy-numeric-query-key-order",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({
      azureBaseUrl: "https://my-proxy.example.com/v1?10=z&2=two&x=a",
    }),
  },
  {
    name: "responses-base-url-bom-trim",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({ azureBaseUrl: `\uFEFF${AZURE_BASE}\uFEFF` }),
  },
  {
    name: "responses-invalid-base-url",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({ azureBaseUrl: "not-a-url" }),
  },
  {
    name: "responses-missing-endpoint",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: { apiKey: "azure-test-key", maxRetries: 0 },
  },
  {
    name: "responses-missing-key",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: { maxRetries: 0, azureBaseUrl: AZURE_BASE },
  },
  {
    name: "responses-model-base-url-fallback",
    model: responsesModel({ baseUrl: "https://model-fallback.openai.azure.com/openai/v1" }),
    context: ctx([user("hello")]),
    options: { apiKey: "azure-test-key", maxRetries: 0 },
  },
  {
    name: "responses-api-version-option",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({ azureApiVersion: "2025-04-01-preview" }),
  },
  {
    name: "responses-api-version-query-encoding",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({ azureApiVersion: "2025-04-01 preview+*/~" }),
  },
  {
    name: "responses-api-version-env-scoped-before-ambient",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({ env: { AZURE_OPENAI_API_VERSION: "scoped-version" } }),
    ambientEnv: { AZURE_OPENAI_API_VERSION: "ambient-version" },
  },
  {
    name: "responses-deployment-explicit",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({ azureDeploymentName: "explicit-deployment" }),
  },
  {
    name: "responses-deployment-map-last-wins-and-second-equals",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({
      env: {
        AZURE_OPENAI_DEPLOYMENT_NAME_MAP:
          "gpt-4o-mini=first,gpt-4o-mini=a=b,other=else,gpt-4o-mini=last",
      },
    }),
  },
  {
    name: "responses-deployment-map-incomplete-falls-back",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({
      env: { AZURE_OPENAI_DEPLOYMENT_NAME_MAP: "=no,gpt-4o-mini,other=" },
    }),
  },
  {
    name: "responses-deployment-map-bom-trim",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({
      env: { AZURE_OPENAI_DEPLOYMENT_NAME_MAP: "\uFEFFgpt-4o-mini=bom-deployment" },
    }),
  },
  {
    name: "responses-prompt-cache-key-clamped",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({ sessionId: "x".repeat(67) }),
  },
  {
    name: "responses-prompt-cache-key-empty-session",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({ sessionId: "", cacheRetention: "none" }),
  },
  {
    name: "responses-prompt-cache-key-retention-none-still-sent",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({ sessionId: "session-none", cacheRetention: "none" }),
  },
  {
    name: "responses-cache-retention-long-omits-retention-fields",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({ sessionId: "session-long", cacheRetention: "long" }),
  },
  {
    name: "responses-prompt-cache-key-disabled",
    model: responsesModel({ compat: { promptCacheKeyMode: "disabled" } }),
    context: ctx([user("hello")]),
    options: baseOptions({ sessionId: "session" }),
  },
  {
    name: "responses-sampling-and-min-output-tokens",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({ maxTokens: 4, temperature: 0.25, samplingParams: { top_p: 0.5 } }),
  },
  {
    name: "responses-sampling-last-replaces-named-fields",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({
      maxTokens: 55,
      temperature: 0.25,
      samplingParams: { temperature: 0.9, max_output_tokens: 44 },
    }),
  },
  {
    name: "responses-tools-strict-default-and-choice",
    model: responsesModel(),
    context: ctx([user("read")], "system", [tool("read")]),
    options: baseOptions({ toolChoice: "required" }),
  },
  {
    name: "responses-tools-strict-compat-false",
    model: responsesModel({ compat: { supportsStrictMode: false } }),
    context: ctx([user("read")], "system", [
      tool("preferred", { type: "json_schema", strict: "prefer" }),
    ]),
    options: baseOptions(),
  },
  {
    name: "responses-tools-grammar",
    model: responsesModel({ compat: { supportsOpenAIGrammarTools: true } }),
    context: ctx([
      system("You are helpful.", 0, {
        toolsAdded: [grammarTool({ openai_lark: "start: WORD", openai_regex: "a+" })],
      }),
      user("q"),
    ]),
    options: baseOptions(),
  },
  {
    name: "responses-tools-grammar-call-replay",
    model: responsesModel({ compat: { supportsOpenAIGrammarTools: true } }),
    context: ctx([
      system("You are helpful.", 0, {
        toolsAdded: [grammarTool({ openai_lark: "start: WORD" })],
      }),
      user("a"),
      assistant(
        [
          {
            type: "toolCall",
            id: "c1|ctc_1",
            name: "patch",
            arguments: { input: "abc" },
          },
        ],
        { model: "gpt-4o-mini" },
      ),
      toolResult("c1|ctc_1", [{ type: "text", text: "ok" }], "patch"),
    ]),
    options: baseOptions(),
  },
  {
    name: "responses-tools-additional",
    model: responsesModel({
      compat: { supportsMidConvoSystemMessages: true, supportsAdditionalTools: true },
    }),
    context: ctx([
      system("You are helpful.", 0, { toolsAdded: [tool("read")] }),
      user("a"),
      system("", 0, { toolsAdded: [tool("write")] }),
      user("b"),
    ]),
    options: baseOptions(),
  },
  {
    name: "responses-tools-tool-search",
    model: responsesModel({
      compat: {
        supportsMidConvoSystemMessages: true,
        supportsToolSearch: true,
        supportsStrictMode: true,
      },
    }),
    context: ctx([
      system("You are helpful.", 0, { toolsAdded: [tool("read")] }),
      user("a"),
      system("New tools.", 0, { toolsAdded: [tool("write"), tool("grep")] }),
      user("b"),
    ]),
    options: baseOptions(),
  },
  {
    name: "responses-simple-tool-choice-none",
    simple: true,
    model: responsesModel(),
    context: ctx([user("read")], "system", [tool("read")]),
    options: { apiKey: "azure-test-key", maxRetries: 0, toolChoice: "none" },
    ambientEnv: { AZURE_OPENAI_BASE_URL: AZURE_BASE },
  },
  {
    name: "responses-reasoning-effort-encrypted-include",
    model: reasoningResponsesModel({
      thinkingLevelMap: { off: null, high: "azure-high" },
    }),
    context: ctx([user("think")]),
    options: baseOptions({ reasoningEffort: "high", reasoningSummary: "detailed" }),
  },
  {
    name: "responses-reasoning-summary-alone-implies-medium",
    model: reasoningResponsesModel(),
    context: ctx([user("think")]),
    options: baseOptions({ reasoningSummary: "auto" }),
  },
  {
    name: "responses-reasoning-off-absent-map",
    model: reasoningResponsesModel(),
    context: ctx([user("think")]),
    options: baseOptions(),
  },
  {
    name: "responses-reasoning-off-null-map",
    model: reasoningResponsesModel({ thinkingLevelMap: { off: null } }),
    context: ctx([user("think")]),
    options: baseOptions(),
  },
  {
    name: "responses-simple-reasoning-clamped",
    simple: true,
    model: reasoningResponsesModel({
      thinkingLevelMap: { minimal: null, low: "low", xhigh: null, max: null },
    }),
    context: ctx([user("think")]),
    options: { apiKey: "azure-test-key", maxRetries: 0, reasoning: "max" },
    ambientEnv: { AZURE_OPENAI_BASE_URL: AZURE_BASE },
  },
  {
    name: "responses-tool-id-and-encrypted-reasoning-replay",
    model: reasoningResponsesModel(),
    context: ctx(
      [
        user("first"),
        assistant(
          [
            {
              type: "thinking",
              thinking: "summary",
              thinkingSignature: JSON.stringify({
                type: "reasoning",
                id: "rs_1",
                summary: [],
                encrypted_content: "encrypted-1",
              }),
            },
            {
              type: "toolCall",
              id: "call_1|fc_item",
              name: "read",
              arguments: { path: "a.txt" },
            },
          ],
          { stopReason: "toolUse", model: "gpt-5-mini" },
        ),
        toolResult("call_1|fc_item", [{ type: "text", text: "contents" }]),
        user("again"),
      ],
      "system",
      [tool("read")],
    ),
    options: baseOptions({ reasoningEffort: "high" }),
  },
  {
    name: "responses-mid-conversation-system",
    model: responsesModel({ compat: { supportsMidConvoSystemMessages: true } }),
    context: ctx([user("first"), system("second", 1), user("again")], "first"),
    options: baseOptions(),
  },
  {
    name: "responses-headers-merge-null-suppression",
    model: responsesModel({ headers: { "x-model": "model", "x-drop": "model" } }),
    context: ctx([user("hello")]),
    options: baseOptions({
      headers: {
        "x-drop": null,
        "x-request": "request",
        "user-agent": "custom-agent/1.0",
      },
    }),
  },
  {
    name: "responses-api-key-header-override",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({ headers: { "api-key": "header-key" } }),
  },
  {
    name: "responses-deployment-caller-hook-order",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions({
      env: { AZURE_OPENAI_DEPLOYMENT_NAME_MAP: "gpt-4o-mini=my-gpt" },
    }),
    captureHook: true,
  },
  {
    name: "responses-onpayload-patch",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions(),
    payloadPatch: { set: { temperature: 0.7, extra: { nested: true } }, delete: ["store"] },
  },
  {
    name: "responses-onpayload-undefined",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions(),
    payloadUndefined: true,
  },
  {
    name: "responses-onpayload-null",
    model: responsesModel(),
    context: ctx([user("hello")]),
    options: baseOptions(),
    payloadNull: true,
  },
  {
    name: "completions-basic-system",
    model: deepseekModel(),
    context: ctx([user("hi")], "sys"),
    options: baseOptions(),
  },
  {
    name: "completions-custom-proxy-preserves-query",
    model: deepseekModel(),
    context: ctx([user("hi")], "sys"),
    options: {
      apiKey: "azure-test-key",
      maxRetries: 0,
      env: { AZURE_OPENAI_BASE_URL: "https://my-proxy.example.com/v1?custom=true" },
    },
  },
  {
    name: "completions-custom-proxy-repeated-query-encoding",
    model: deepseekModel(),
    context: ctx([user("hi")], "sys"),
    options: {
      apiKey: "azure-test-key",
      maxRetries: 0,
      env: {
        AZURE_OPENAI_BASE_URL: "https://my-proxy.example.com/v1?custom=a%20b%2Bc&custom=x%2Ay",
      },
    },
  },
  {
    name: "completions-simple-reasoning-high",
    simple: true,
    model: deepseekModel(),
    context: ctx([user("hi")], "sys"),
    options: baseOptions({ reasoning: "high" }),
  },
  {
    name: "completions-simple-reasoning-max-clamped",
    simple: true,
    model: deepseekModel(),
    context: ctx([user("hi")], "sys"),
    options: baseOptions({ reasoning: "max" }),
  },
  {
    name: "completions-simple-no-reasoning",
    simple: true,
    model: deepseekModel(),
    context: ctx([user("hi")], "sys"),
    options: baseOptions(),
  },
  {
    name: "completions-long-retention-omits-cache-fields",
    model: deepseekModel(),
    context: ctx([user("hi")], "sys"),
    options: baseOptions({ cacheRetention: "long", sessionId: "session-1" }),
  },
  {
    name: "completions-env-long-retention-omits-cache-fields",
    model: deepseekModel(),
    context: ctx([user("hi")], "sys"),
    options: baseOptions({ sessionId: "session-env" }),
    ambientEnv: { PI_CACHE_RETENTION: "long" },
  },
  {
    name: "completions-mid-conversation-system",
    model: deepseekModel(),
    context: ctx([user("hi"), system("second", 1), user("again", 2)], "first"),
    options: baseOptions(),
  },
  {
    name: "completions-reasoning-content-replay",
    model: deepseekModel(),
    context: ctx(
      [
        user("first"),
        assistant(
          [
            {
              type: "thinking",
              thinking: "internal reasoning",
              thinkingSignature: "reasoning_content",
            },
            { type: "text", text: "answer" },
          ],
          {
            api: "openai-completions",
            model: "deepseek-v4-pro",
          },
        ),
        user("second", 1),
      ],
      "sys",
    ),
    options: baseOptions(),
  },
  {
    name: "completions-deployment-map",
    simple: true,
    model: deepseekModel(),
    context: ctx([user("hi")], "sys"),
    options: baseOptions({
      env: { AZURE_OPENAI_DEPLOYMENT_NAME_MAP: "deepseek-v4-pro=my-deepseek" },
    }),
  },
  {
    name: "completions-deployment-map-bom-trim",
    simple: true,
    model: deepseekModel(),
    context: ctx([user("hi")], "sys"),
    options: baseOptions({
      env: { AZURE_OPENAI_DEPLOYMENT_NAME_MAP: "\uFEFFdeepseek-v4-pro=bom-deepseek" },
    }),
  },
  {
    name: "completions-deployment-caller-hook-order",
    model: deepseekModel(),
    context: ctx([user("hi")], "sys"),
    options: baseOptions({
      env: { AZURE_OPENAI_DEPLOYMENT_NAME_MAP: "deepseek-v4-pro=my-deepseek" },
    }),
    payloadPatch: { set: { temperature: 0.1 } },
    captureHook: true,
  },
  {
    name: "completions-deployment-caller-null-keeps-params",
    model: deepseekModel(),
    context: ctx([user("hi")], "sys"),
    options: baseOptions({
      env: { AZURE_OPENAI_DEPLOYMENT_NAME_MAP: "deepseek-v4-pro=my-deepseek" },
    }),
    payloadNull: true,
  },
  {
    name: "completions-missing-endpoint",
    model: deepseekModel(),
    context: ctx([user("hi")], "sys"),
    options: { apiKey: "azure-test-key", maxRetries: 0 },
  },
];

function applyPatch(params: Json, patch: PayloadPatch): unknown {
  const drop = new Set(patch.delete);
  const next = Object.fromEntries(Object.entries(params).filter(([key]) => !drop.has(key)));
  Object.assign(next, patch.set ?? {});
  return next;
}

const results: Array<Record<string, unknown>> = [];
for (const testCase of CASES) {
  for (const key of [
    "AZURE_OPENAI_API_VERSION",
    "AZURE_OPENAI_BASE_URL",
    "AZURE_OPENAI_DEPLOYMENT_NAME_MAP",
    "AZURE_OPENAI_RESOURCE_NAME",
    "PI_CACHE_RETENTION",
  ]) {
    Reflect.deleteProperty(process.env, key);
  }
  Object.assign(process.env, testCase.ambientEnv ?? {});
  const recorded: CapturedRequest[] = [];
  let failure: string | undefined;
  let hookSeen: unknown;
  const patch = testCase.payloadPatch;
  const onPayload =
    patch !== undefined ||
    testCase.payloadUndefined === true ||
    testCase.payloadNull === true ||
    testCase.captureHook === true
      ? (params: Json, payloadModel: { id?: unknown }) => {
          hookSeen = {
            model: structuredClone(params),
            catalogId: payloadModel.id,
          };
          if (patch) {
            return applyPatch(params, patch);
          }
          if (testCase.payloadNull === true) {
            return null;
          }
          return undefined;
        }
      : undefined;
  try {
    const run = testCase.simple === true ? azure.streamSimple : azure.stream;
    const stream = run(
      testCase.model,
      // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- case contexts are handwritten Context literals
      normalizeContext(testCase.context as Context),
      {
        ...testCase.options,
        fetch: captureFetch(recorded),
        ...(onPayload ? { onPayload } : {}),
      },
    );
    // oxlint-disable-next-line no-await-in-loop -- cases run one at a time
    const message = await stream.result();
    if (typeof message === "object" && message !== null && "errorMessage" in message) {
      failure = String(message.errorMessage);
    }
  } catch (error) {
    failure = error instanceof Error ? error.message : String(error);
  }
  results.push({
    name: testCase.name,
    ...(testCase.simple === true ? { simple: true } : {}),
    model: testCase.model,
    context: testCase.context,
    options: testCase.options,
    ...(testCase.ambientEnv ? { ambientEnv: testCase.ambientEnv } : {}),
    ...(patch === undefined ? {} : { payloadPatch: patch }),
    ...(testCase.payloadUndefined === true ? { payloadUndefined: true } : {}),
    ...(testCase.payloadNull === true ? { payloadNull: true } : {}),
    ...(testCase.captureHook === true ? { captureHook: true } : {}),
    ...(hookSeen === undefined ? {} : { hookSeen }),
    request: recorded[0] ?? { error: failure ?? "no request was sent" },
  });
}

const generator = {
  script: "scripts/parity/generate-azure.ts",
  node: process.version,
  upstream: "@earendil-works/pi-ai@1.10.0",
};
writeFileSync(
  join(import.meta.dirname, "../../vectors/ai/azure-request.json"),
  `${JSON.stringify({ generator, cases: results }, null, "\t")}\n`,
);
console.log(`wrote ${results.length} cases`);
