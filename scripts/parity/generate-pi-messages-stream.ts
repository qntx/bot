// Drive the published pi-messages stream functions with byte-split mock responses.
import { writeFileSync } from "node:fs";

import { normalizeContext } from "@earendil-works/pi-ai";
import type { Context, Model, StreamOptions } from "@earendil-works/pi-ai";
import { stream, streamSimple } from "@earendil-works/pi-ai/api/pi-messages";

Reflect.deleteProperty(process.env, "PI_CACHE_RETENTION");

const model: Model<"pi-messages"> = {
  id: "radius-large",
  name: "Radius Large",
  api: "pi-messages",
  provider: "radius",
  baseUrl: "https://radius.example.test",
  input: ["text"],
  cost: { input: 2, output: 5, cacheRead: 0.2, cacheWrite: 0 },
  reasoning: true,
  contextWindow: 128_000,
  maxTokens: 4096,
};
const context: Context = { messages: [{ role: "user", content: "hi", timestamp: 0 }] };
const record = (value: unknown) => `data: ${JSON.stringify(value)}\r\n\r\n`;
const usage = (input = 10, output = 2) => ({
  input,
  output,
  cacheRead: 4,
  cacheWrite: 1,
  totalTokens: input + output + 5,
  cost: { input: 0.1, output: 0.2, cacheRead: 0.01, cacheWrite: 0.02, total: 0.33 },
});
const rewrite = {
  policyId: "radius-policy",
  policyVersion: 2,
  changed: true,
  tokenCountChange: -3,
  messageCountChange: 1,
  systemPromptChanged: false,
};
const done = (reason: "stop" | "length" | "toolUse", extra: Record<string, unknown> = {}) =>
  record({ type: "done", reason, usage: usage(), ...extra });
const serverError = (extra: Record<string, unknown> = {}) =>
  record({ type: "error", reason: "error", usage: usage(7, 3), ...extra });
const start = record({ type: "start" });
const textStart = record({ type: "text_start", contentIndex: 0 });
const textDelta = record({ type: "text_delta", contentIndex: 0, delta: "partial" });

const interleaved = [
  start,
  textStart,
  record({ type: "text_delta", contentIndex: 0, delta: "Hel" }),
  record({ type: "thinking_start", contentIndex: 1 }),
  record({ type: "thinking_delta", contentIndex: 1, delta: "why" }),
  record({ type: "toolcall_start", contentIndex: 2, id: "tc-1", toolName: "read" }),
  record({ type: "toolcall_delta", contentIndex: 2, delta: '{"path":"frag' }),
  record({ type: "text_delta", contentIndex: 0, delta: "lo" }),
  record({ type: "thinking_delta", contentIndex: 1, delta: " more" }),
  record({
    type: "text_end",
    contentIndex: 0,
    content: "authoritative text",
    contentSignature: "text-signature",
  }),
  record({
    type: "thinking_end",
    contentIndex: 1,
    content: "authoritative thinking",
    contentSignature: "thinking-signature",
    redacted: true,
  }),
  record({ type: "toolcall_delta", contentIndex: 2, delta: 'ment","ignored":true}' }),
  record({
    type: "toolcall_end",
    contentIndex: 2,
    toolCall: {
      type: "toolCall",
      id: "tc-1",
      name: "read",
      arguments: { path: "final", complete: true },
      thoughtSignature: "thought-signature",
      namespace: "tools",
    },
  }),
  done("toolUse", {
    responseId: "response-1",
    responseModel: "served-model",
    providerThinkingLevel: "xhigh",
    rewrite,
  }),
  "data:   \r\n\r\n",
  "data: [DONE]\r\n\r\n",
].join("");

const simple = [
  "data:   \r\n\r\n",
  start,
  textStart,
  record({ type: "text_delta", contentIndex: 0, delta: "yes" }),
  record({ type: "text_end", contentIndex: 0, content: "yes" }),
  "data:  [DONE] \r\n\r\n",
  done("stop"),
].join("");

const serverErrorTerminal = [
  start,
  textStart,
  textDelta,
  serverError({
    errorMessage: "backend failed",
    responseId: "error-response",
    responseModel: "error-model",
    providerThinkingLevel: "low",
    rewrite,
  }),
].join("");

const longBody = `${"a".repeat(8190)}😀tail`;
const invalidStart = (contentIndex: unknown) =>
  start + record({ type: "text_start", contentIndex }) + done("stop");

type Case = {
  name: string;
  body: string;
  simple?: boolean;
  status?: number;
  statusText?: string;
};
const httpFailures: Case[] = [
  {
    name: "denied-structured",
    status: 403,
    statusText: "Forbidden",
    body: JSON.stringify({
      error: { message: "denied synthetic", code: "perm", retryable: false },
    }),
  },
  {
    name: "denied-unstructured-truncated",
    status: 500,
    statusText: "Server Broken",
    body: longBody,
  },
];
const invalidIndexes: Case[] = [
  {
    name: "invalid-start-index",
    body: record({ type: "start", contentIndex: -1 }) + done("stop"),
  },
  {
    name: "invalid-terminal-done-index",
    body: start + done("stop", { contentIndex: -1 }),
  },
  {
    name: "invalid-terminal-error-index",
    body: start + serverError({ contentIndex: -1 }),
  },
  { name: "invalid-index-negative", body: invalidStart(-1) },
  { name: "invalid-index-fractional", body: invalidStart(1.5) },
  { name: "invalid-index-string", body: invalidStart("0") },
  { name: "invalid-index-null", body: invalidStart(null) },
  { name: "invalid-index-sparse", body: invalidStart(1) },
  {
    name: "invalid-index-oversized-delta",
    body:
      start +
      textStart +
      record({ type: "text_delta", contentIndex: 1, delta: "too far" }) +
      done("stop"),
  },
];
const httpAndIndexFailures = [...httpFailures, ...invalidIndexes];
const cases: Case[] = [
  { name: "interleaved-final-tool-and-rewrite", body: interleaved },
  { name: "simple", simple: true, body: simple },
  { name: "server-error-terminal", body: serverErrorTerminal },
  {
    name: "server-error-without-message",
    body: start + textStart + serverError({ responseId: "without-message" }),
  },
  {
    name: "server-aborted-terminal",
    body:
      start +
      record({
        type: "error",
        reason: "aborted",
        usage: usage(1, 1),
        errorMessage: "server aborted",
      }),
  },
  { name: "done-length", body: start + done("length") },
  {
    name: "first-terminal-wins",
    body: start + done("stop", { responseId: "first" }) + serverError({ errorMessage: "later" }),
  },
  { name: "malformed-after-partial", body: `${start}${textStart}${textDelta}data: {bad}\r\n\r\n` },
  { name: "eof-without-terminal", body: start + textStart + textDelta },
  { name: "empty", body: "" },
  { name: "no-body", status: 204, body: "" },
  ...httpAndIndexFailures,
  ...httpAndIndexFailures.map((test) => {
    const simpleTest: Case = { name: `simple-${test.name}`, body: test.body, simple: true };
    if (test.status !== undefined) {
      simpleTest.status = test.status;
    }
    if (test.statusText !== undefined) {
      simpleTest.statusText = test.statusText;
    }
    return simpleTest;
  }),
];

async function capture(test: Case) {
  const requests: unknown[] = [];
  const hooks: unknown[] = [];
  const options: StreamOptions = {
    apiKey: "synthetic",
    maxRetries: 3,
    sessionId: "session",
    onPayload(payload) {
      hooks.push(structuredClone(payload));
    },
    onResponse({ status, headers }) {
      hooks.push([status, headers["x-trace"]]);
    },
    onProviderStreamEvent(data) {
      hooks.push(data);
    },
    async fetch(input, init) {
      const url = new URL(input instanceof Request ? input.url : input);
      const headers = new Headers(new Request(input, init).headers);
      headers.delete("authorization");
      headers.delete("user-agent");
      requests.push({
        path: url.pathname + url.search,
        method: init?.method,
        headers: Object.fromEntries(headers),
        body: await new Response(init?.body).text(),
      });
      const body =
        test.status === 204
          ? null
          : new ReadableStream({
              start(controller) {
                for (const byte of new TextEncoder().encode(test.body)) {
                  controller.enqueue(Uint8Array.of(byte));
                }
                controller.close();
              },
            });
      return new Response(body, {
        status: test.status ?? 200,
        statusText: test.statusText ?? "",
        headers: { "x-trace": "seen" },
      });
    },
  };
  const transcript = normalizeContext(context);
  const result =
    test.simple === true
      ? streamSimple(model, transcript, { ...options, reasoning: "high", toolChoice: "auto" })
      : stream(model, transcript, options);
  const events: unknown[] = [];
  // pi mutates the same partial after push, so snapshot the emitted block.
  const push = result.push.bind(result);
  result.push = (event) => {
    if ("partial" in event) {
      const { partial: snapshot, ...fields } = event;
      events.push(
        "contentIndex" in event
          ? { ...fields, block: structuredClone(snapshot.content[event.contentIndex]) }
          : fields,
      );
    } else {
      events.push({ type: event.type, reason: event.reason });
    }
    push(event);
  };
  const { timestamp: _timestamp, durationMs: _duration, ...message } = await result.result();
  // Diagnostic timestamps are wall-clock. Error stacks name the generator's
  // local installation path, so the frozen vector keeps the shape without them.
  for (const diagnostic of message.diagnostics ?? []) {
    diagnostic.timestamp = 0;
    if (diagnostic.details && "timestampMs" in diagnostic.details) {
      diagnostic.details["timestampMs"] = 0;
    }
    if (diagnostic.error) {
      delete diagnostic.error.stack;
    }
  }
  return { ...test, requests, hooks, events, message };
}

const document = {
  generator: {
    script: "scripts/parity/generate-pi-messages-stream.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  },
  model,
  context,
  cases: await Promise.all(cases.map(capture)),
  customStatus: await capture({
    name: "custom-status",
    status: 403,
    statusText: "Weird Reason",
    body: " ",
  }),
};
const target = "vectors/ai/pi-messages-stream.json";
writeFileSync(target, `${JSON.stringify(document, null, 2)}\n`);
console.log(target, document.cases.length + 1);
