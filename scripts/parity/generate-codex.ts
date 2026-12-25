/** Record pi's SSE requests before transport, retaining the exact uncompressed JSON. */
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { promisify } from "node:util";
import { zstdDecompress } from "node:zlib";

import { normalizeContext } from "@earendil-works/pi-ai";
import type {
  Context,
  Message,
  Model,
  SimpleStreamOptions,
  StreamOptions,
} from "@earendil-works/pi-ai";
import { stream, streamSimple } from "@earendil-works/pi-ai/api/openai-codex-responses";
import type { OpenAICodexResponsesOptions } from "@earendil-works/pi-ai/api/openai-codex-responses";

type CodexModel = Model<"openai-codex-responses">;
type Case = {
  name: string;
  model?: Partial<CodexModel>;
  context?: Context;
  replace?: boolean;
} & (
  | { simple: true; options: SimpleStreamOptions }
  | { simple?: false; options: OpenAICodexResponsesOptions }
);

const cost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
const model: CodexModel = {
  id: "m",
  name: "M",
  provider: "openai-codex",
  api: "openai-codex-responses",
  baseUrl: "https://chatgpt.com/backend-api/",
  input: ["text"],
  cost,
  reasoning: true,
  contextWindow: 128000,
  maxTokens: 4096,
};
const user: Message = { role: "user", content: "hello", timestamp: 0 };
const context: Context = { systemPrompt: "Answer briefly.", messages: [user] };
const reply = (providerThinkingLevel: string): Message => ({
  role: "assistant",
  model: model.id,
  provider: model.provider,
  api: model.api,
  content: [{ type: "text", text: "hi" }],
  providerThinkingLevel,
  usage: { ...cost, totalTokens: 0, cost: { ...cost, total: 0 } },
  stopReason: "stop",
  timestamp: 0,
});
const tool = {
  name: "read",
  description: "Read",
  parameters: { type: "object", properties: { input: { type: "string" } }, required: ["input"] },
};
const cases: Case[] = [
  { name: "defaults", model: { baseUrl: " " }, options: {} },
  {
    name: "simple-max",
    simple: true,
    model: { thinkingLevelMap: { max: "max" }, compat: { supportsMidConvoEffort: true } },
    options: { reasoning: "max", toolChoice: "none" },
  },
  {
    name: "simple-clamp",
    simple: true,
    model: { baseUrl: "https://example.test/codex///" },
    options: { reasoning: "max" },
  },
  { name: "simple-off", simple: true, options: {} },
  { name: "no-off", simple: true, model: { thinkingLevelMap: { off: null } }, options: {} },
  {
    name: "non-reasoning",
    simple: true,
    model: { reasoning: false, compat: { supportsStrictMode: false } },
    context: { ...context, tools: [tool] },
    options: {},
  },
  {
    name: "changes",
    model: { compat: { supportsMidConvoEffort: true }, thinkingLevelMap: { high: "native" } },
    context: { messages: [user, reply("low"), user, reply("low"), user, reply("medium"), user] },
    options: { reasoningEffort: "high", reasoningSummary: "on" },
  },
  {
    name: "tools-and-headers",
    model: {
      baseUrl: "https://example.test/codex/responses///",
      headers: { "X-Test": "model", "x-remove": "model", Originator: "custom", "x-extra": "kept" },
      compat: { supportsOpenAIGrammarTools: true },
    },
    context: {
      ...context,
      tools: [
        tool,
        {
          ...tool,
          name: "edit",
          constrainedSampling: { type: "grammar", variants: { openai_regex: "a+" } },
        },
      ],
    },
    options: {
      sessionId: "0123456789".repeat(8),
      temperature: 0,
      maxTokens: 1,
      reasoningEffort: "high",
      reasoningSummary: "detailed",
      serviceTier: "priority",
      textVerbosity: "high",
      toolChoice: "required",
      samplingParams: { unexpected: true },
      headers: {
        "x-test": "caller",
        "X-Remove": null,
        AUTHORIZATION: "ignored",
        "ChatGPT-Account-ID": "ignored",
        Accept: null,
        "Content-Type": "ignored",
        "OPENAI-BETA": "ignored",
        "Session-ID": "ignored",
      },
    },
  },
  {
    name: "no-cache",
    model: { compat: { supportsMaxOutputTokens: false }, thinkingLevelMap: { off: "disabled" } },
    options: {
      sessionId: "unused",
      cacheRetention: "none",
      maxTokens: 123,
      reasoningEffort: "none",
      reasoningSummary: "off",
      headers: { originator: null },
    },
  },
  { name: "replacement", replace: true, options: { maxTokens: 128 } },
];

const account = "synthetic";
const payload = btoa(
  JSON.stringify({ "https://api.openai.com/auth": { chatgpt_account_id: account } }),
);
const apiKey = `header.${payload}.signature`;
const decompress = promisify(zstdDecompress);
async function record(test: Case) {
  const target = { ...model, ...test.model };
  const input = test.context ?? context;
  const transcript = normalizeContext(input);
  const requests: Array<{ url: string; headers: Record<string, string>; body: string }> = [];
  const capture: typeof fetch = async (url, init) => {
    const headers = new Headers(init?.headers);
    if (
      headers.get("authorization") !== `Bearer ${apiKey}` ||
      headers.get("chatgpt-account-id") !== account ||
      headers.get("content-encoding") !== "zstd" ||
      !(init?.body instanceof Uint8Array)
    ) {
      throw new Error("unexpected Codex SSE envelope");
    }
    headers.delete("authorization");
    headers.delete("chatgpt-account-id");
    headers.delete("content-encoding");
    const body = await decompress(init.body);
    requests.push({
      url: url instanceof URL ? url.href : typeof url === "string" ? url : url.url,
      headers: Object.fromEntries(headers),
      body: body.toString(),
    });
    return new Response(
      'data: {"type":"response.completed","response":{"id":"resp","status":"completed","output":[]}}\n\n',
      { headers: { "content-type": "text/event-stream" } },
    );
  };
  const base: StreamOptions = {
    apiKey,
    fetch: capture,
    transport: "sse",
    identity: { userAgent: { custom: "example/1" } },
    ...(test.replace === true ? { onPayload: () => ({ replacement: true }) } : {}),
  };
  const output = await (
    test.simple === true
      ? streamSimple(target, transcript, { ...base, ...test.options })
      : stream(target, transcript, { ...base, ...test.options })
  ).result();
  if (requests.length !== 1 || output.stopReason === "error") {
    throw new Error(`${test.name}: expected one successful SSE request`);
  }
  return {
    ...test,
    model: target,
    context: input,
    identity: base.identity,
    request: requests[0],
    providerThinkingLevel: output.providerThinkingLevel,
  };
}
const results = await Promise.all(cases.map(record));
const generator = {
  script: "scripts/parity/generate-codex.ts",
  node: process.version,
  upstream: "@earendil-works/pi-ai@1.10.0",
};
writeFileSync(
  join(import.meta.dirname, "../../vectors/ai/codex-request.json"),
  `${JSON.stringify({ generator, cases: results }, null, "\t")}\n`,
);
