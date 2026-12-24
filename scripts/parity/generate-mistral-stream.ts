// Drive the published Mistral stream functions with byte-split mock responses.
import { writeFileSync } from "node:fs";

import { normalizeContext } from "@earendil-works/pi-ai";
import type { Context, Model, StreamOptions } from "@earendil-works/pi-ai";
import { stream, streamSimple } from "@earendil-works/pi-ai/api/mistral-conversations";

const model: Model<"mistral-conversations"> = {
  id: "magistral-medium-latest",
  name: "Magistral",
  api: "mistral-conversations",
  provider: "mistral",
  baseUrl: "https://api.mistral.ai",
  input: ["text"],
  cost: { input: 2, output: 5, cacheRead: 0.2, cacheWrite: 0 },
  reasoning: true,
  contextWindow: 128_000,
  maxTokens: 4096,
};
const context: Context = { messages: [{ role: "user", content: "hi", timestamp: 0 }] };
const record = (value: unknown) => `data: ${JSON.stringify(value)}\r\n\r\n`;
const chunk = (delta: unknown, finish_reason?: string, id?: string) =>
  record({ id, choices: [{ delta, finish_reason }] });
const thinking = (text: string) => ({ type: "thinking", thinking: [{ text }, {}, { text: "!" }] });
const usage = (fields: Record<string, unknown>) =>
  record({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 2, ...fields } });
const partial = chunk({ content: "partial" }, "", "first");
const tools = [
  "data:   \n\n",
  chunk({ content: [thinking("a"), "", { type: "text", text: "" }] }, undefined, ""),
  chunk({ content: [thinking("b"), "Hi 🌊", { type: "text", text: " there" }] }, undefined, "kept"),
  chunk(
    {
      content: ".",
      tool_calls: [
        { index: 2, id: "null", function: { name: "read", arguments: '{"path":"fi' } },
        { index: 1, function: { name: "search", arguments: '{"limit":' } },
        { id: "2", function: { name: "object", arguments: { z: 1, a: "ok" } } },
      ],
    },
    undefined,
    "ignored",
  ),
  chunk({
    tool_calls: [
      { index: 1, function: { arguments: "2}" } },
      { index: 2, id: "late", function: { arguments: 'le"}' } },
    ],
  }),
  chunk({ content: [thinking("end")] }, "tool_calls"),
  usage({ prompt_tokens_details: { cached_tokens: 4 }, total_tokens: 18 }),
  "data:  [DONE] \n\ndata: bad\n\n",
].join("");

type Case = {
  name: string;
  body: string;
  simple?: boolean;
  status?: number;
  statusText?: string;
};
const cases: Case[] = [
  { name: "interleaved", body: tools },
  { name: "simple", simple: true, body: chunk({ content: "yes" }, "stop").trimEnd() },
  {
    name: "by-id",
    body: chunk(
      {
        tool_calls: [
          { id: "x", function: { name: "f", arguments: "{" } },
          { id: "x", function: { arguments: "}" } },
          { id: null, function: { name: "g", arguments: "[]" } },
        ],
      },
      "tool_calls",
    ),
  },
  ...["stop", "length", "model_length", "error", "unknown"].map((reason) => ({
    name: reason,
    body: partial + chunk({}, reason) + usage({ num_cached_tokens: 1 }),
  })),
  ...[
    { promptTokensDetails: { cachedTokens: 3 }, prompt_tokens_details: { cached_tokens: 8 } },
    { prompt_tokens_details: { cached_tokens: 20 } },
    { promptTokenDetails: { cachedTokens: 4 } },
    { prompt_token_details: { cached_tokens: 5 } },
    { numCachedTokens: 6 },
    { num_cached_tokens: -1 },
    { numCachedTokens: "5", num_cached_tokens: 8 },
  ].map((fields, index) => ({
    name: `cache-${index}`,
    body: chunk({}, "length") + chunk({}, "stop") + usage(fields),
  })),
  { name: "missing-finish", body: partial },
  { name: "missing-choices", body: partial + record({ usage: {} }) },
  { name: "malformed", body: `${partial}data: {bad}\n\n` },
  { name: "empty", body: "" },
  { name: "no-body", status: 204, body: "" },
  { name: "denied", status: 403, body: "  denied \n" },
  { name: "no-retries", status: 503, statusText: "Service Unavailable", body: "  " },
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
      const headers = new Headers(init?.headers);
      headers.delete("authorization");
      headers.delete("user-agent");
      requests.push({
        path: url.pathname,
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
      ? streamSimple(model, transcript, { ...options, reasoning: "high" })
      : stream(model, transcript, options);
  const events: unknown[] = [];
  // pi mutates the same partial after push, so record tool arguments at emission.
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
  const { timestamp: _timestamp, durationMs: _duration, ...message } = await result.result();
  return { ...test, requests, hooks, events, message };
}

const document = {
  generator: {
    script: "scripts/parity/generate-mistral-stream.ts",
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
const target = "vectors/ai/mistral-stream.json";
writeFileSync(target, `${JSON.stringify(document, null, 2)}\n`);
console.log(target, document.cases.length + 1);
