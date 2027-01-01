/**
 * `generate-codex-websocket.ts` — vectors for the Codex Responses WebSocket transport and its SSE
 * fallback. A scripted in-process WebSocket class plus the SSE mock fetch drive pi's real dist
 * `stream`; each case records normalized events, original provider events, callback metadata, the
 * exact uncompressed `response.create` frame text, constructor headers, close calls, decompressed
 * fallback requests and the final message. Run with Node.
 */
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { zstdDecompressSync } from "node:zlib";

import { normalizeContext } from "@earendil-works/pi-ai";
import type { Context, UserMessage } from "@earendil-works/pi-ai";

type Json = Record<string, unknown>;

function isJsonObject(value: unknown): value is Json {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
type StreamResult = AsyncIterable<Record<string, unknown>> & {
  result: () => Promise<Record<string, unknown>>;
  push: (event: Record<string, unknown>) => void;
};
type StreamFn = (
  model: unknown,
  context: unknown,
  options: Record<string, unknown>,
) => StreamResult;
type CodexModule = {
  stream: StreamFn;
  streamSimple: StreamFn;
  closeOpenAICodexWebSocketSessions: (sessionId?: string) => void;
  resetOpenAICodexWebSocketDebugStats: (sessionId?: string) => void;
  getOpenAICodexWebSocketDebugStats: (sessionId: string) => Json | undefined;
};

function isCodexModule(value: unknown): value is CodexModule {
  return (
    typeof value === "object" &&
    value !== null &&
    "stream" in value &&
    typeof value.stream === "function" &&
    "streamSimple" in value &&
    typeof value.streamSimple === "function" &&
    "closeOpenAICodexWebSocketSessions" in value &&
    typeof value.closeOpenAICodexWebSocketSessions === "function" &&
    "getOpenAICodexWebSocketDebugStats" in value &&
    typeof value.getOpenAICodexWebSocketDebugStats === "function" &&
    "resetOpenAICodexWebSocketDebugStats" in value &&
    typeof value.resetOpenAICodexWebSocketDebugStats === "function"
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

// Scripted wire events

/** One scripted connection behavior; arrays script consecutive connection attempts. */
type ConnectionScript = {
  /** Milliseconds before the `open` event; absent opens immediately. */
  openDelayMs?: number;
  /** Milliseconds between frames; absent delivers one macrotask apart. */
  frameDelayMs?: number;
  /** Never open: the connect timer must win. */
  neverOpen?: boolean;
  /** Refuse the upgrade with a non-101 status. */
  refuseStatus?: number;
  /** Fire a transport error before opening. */
  failMessage?: string;
  /** Wire events after `open` and the request frame, delivered one macrotask apart. */
  frames?: FrameScript[];
  turns?: FrameScript[][];
};
type FrameScript =
  | { type: "text"; data: string }
  | { type: "binary"; data: number[] }
  | { type: "ping"; data?: number[] }
  | { type: "close"; code?: number; reason?: string }
  | { type: "eof" };

const message = (event: Json): FrameScript => ({ type: "text", data: JSON.stringify(event) });
const binaryMessage = (event: Json): FrameScript => ({
  type: "binary",
  data: [...new TextEncoder().encode(JSON.stringify(event))],
});
const closeFrame = (code?: number, reason?: string): FrameScript => ({
  type: "close",
  ...(code === undefined ? {} : { code }),
  ...(reason === undefined ? {} : { reason }),
});
const EOF: FrameScript = { type: "eof" };

const USAGE = {
  input_tokens: 100,
  output_tokens: 20,
  total_tokens: 120,
  input_tokens_details: { cached_tokens: 10 },
};
const emptyMessage = {
  type: "message",
  id: "msg_1",
  role: "assistant",
  status: "in_progress",
  content: [],
};
const added = { type: "response.output_item.added", output_index: 0, item: emptyMessage };
const textDelta = (text: string) => ({
  type: "response.output_text.delta",
  output_index: 0,
  delta: text,
});
const itemDone = (text: string) => ({
  type: "response.output_item.done",
  output_index: 0,
  item: {
    ...emptyMessage,
    status: "completed",
    content: [{ type: "output_text", text, annotations: [] }],
  },
});
const completed = (extra: Json = {}) => ({
  type: "response.completed",
  response: {
    id: "resp_codex",
    status: "completed",
    output: [],
    usage: USAGE,
    ...extra,
  },
});

const successFrames = (...texts: string[]): FrameScript[] =>
  texts.flatMap((text) => [
    message(added),
    message(textDelta(text)),
    message(itemDone(text)),
    message(completed()),
  ]);
const HELLO = successFrames("Hello");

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
  options?: Json;
  connections?: ConnectionScript[];
  responses?: ScriptedResponse[];
  abortAfterStartCount?: number;
  payloadReplacement?: string;
};
const wsCase = (
  name: string,
  connections: ConnectionScript[],
  extra: Partial<Case> = {},
): Case => ({
  name,
  model: model(),
  connections,
  options: { maxRetries: 0, sessionId: "ws-session" },
  ...extra,
});

async function sleep(ms: number): Promise<void> {
  await new Promise<void>((resolve) => {
    setTimeout(resolve, ms);
  });
}

const sseRecord = (data: Json): string => `data: ${JSON.stringify(data)}\n\n`;
const sseCompleted = sseRecord({
  type: "response.completed",
  response: { id: "resp_sse", status: "completed", output: [], usage: USAGE },
});
const sseSuccess = [
  sseRecord({ type: "response.output_item.added", output_index: 0, item: emptyMessage }),
  sseRecord({ type: "response.output_text.delta", output_index: 0, delta: "sse fallback" }),
  sseRecord({
    type: "response.output_item.done",
    output_index: 0,
    item: {
      ...emptyMessage,
      status: "completed",
      content: [{ type: "output_text", text: "sse fallback", annotations: [] }],
    },
  }),
  sseCompleted,
].join("");
const fallbackResponses = (sse: string = sseSuccess): ScriptedResponse[] => [{ sse }];

const ALL_CASES: Case[] = [
  wsCase("success-text-end-turn", [
    {
      frames: [
        ...successFrames("hi").slice(0, -1),
        message({
          ...completed(),
          type: "response.done",
          response: { ...completed().response, end_turn: true },
        }),
      ],
    },
  ]),
  wsCase("spread-string-payload", [{ frames: HELLO }], {
    payloadReplacement: '😀a"\\\n𐀀�',
  }),
  wsCase("binary-text-frames", [
    { frames: [binaryMessage(added), binaryMessage(textDelta("bin")), binaryMessage(completed())] },
  ]),
  wsCase("empty-messages", [
    {
      frames: [{ type: "text", data: "" }, { type: "binary", data: [] }, ...HELLO],
    },
  ]),
  wsCase("whitespace-message-is-invalid-json", [
    { frames: [message(added), { type: "text", data: "  " }] },
  ]),
  wsCase("ping-between-messages", [
    {
      frames: [
        message(added),
        { type: "ping", data: [1, 2, 3] },
        message(textDelta("pong")),
        { type: "ping" },
        message(completed()),
      ],
    },
  ]),
  wsCase("close-1000-after-completion", [{ frames: [...HELLO, closeFrame(1000, "server done")] }]),
  wsCase("eof-after-completion", [{ frames: [...HELLO, EOF] }]),
  wsCase("no-completion-clean-close", [{ frames: [message(added), closeFrame(1000, "bye")] }]),
  wsCase("connection-limit-retried-once", [
    {
      frames: [
        message({ type: "error", code: "websocket_connection_limit_reached", message: "limit" }),
      ],
    },
    { frames: HELLO },
  ]),
  wsCase(
    "connection-limit-exhausted-falls-back",
    [
      {
        frames: [
          message({ type: "error", code: "websocket_connection_limit_reached", message: "limit" }),
        ],
      },
      {
        frames: [
          message({
            type: "error",
            code: "websocket_connection_limit_reached",
            message: "limit again",
          }),
        ],
      },
    ],
    { responses: fallbackResponses() },
  ),
  wsCase(
    "connection-limit-after-start-never-retries",
    [
      {
        frames: [
          message(added),
          message({ type: "error", code: "websocket_connection_limit_reached", message: "limit" }),
        ],
      },
    ],
    { responses: fallbackResponses() },
  ),
  wsCase("close-before-start-falls-back", [{ frames: [closeFrame(1011, "upstream broken")] }], {
    responses: fallbackResponses(),
  }),
  wsCase("close-1009-no-reason", [{ frames: [closeFrame(1009)] }], {
    responses: fallbackResponses(),
  }),
  wsCase("close-1009-with-reason", [{ frames: [closeFrame(1009, "frame oversized")] }], {
    responses: fallbackResponses(),
  }),
  wsCase("eof-before-start-falls-back", [{ frames: [EOF] }], { responses: fallbackResponses() }),
  wsCase("connect-failure-falls-back", [{ failMessage: "connect ECONNREFUSED" }], {
    responses: fallbackResponses(),
  }),
  wsCase("upgrade-refused-falls-back", [{ refuseStatus: 403 }], { responses: fallbackResponses() }),
  wsCase("connect-timeout-falls-back", [{ neverOpen: true }], {
    options: { websocketConnectTimeoutMs: 25 },
    responses: fallbackResponses(),
  }),
  wsCase("connect-timeout-zero-disabled", [{ openDelayMs: 30, frames: HELLO }], {
    options: { websocketConnectTimeoutMs: 0 },
  }),
  wsCase(
    "idle-timeout-after-start",
    [{ frames: [message(added), message(textDelta("partial"))] }],
    {
      options: { timeoutMs: 60 },
      responses: fallbackResponses(),
    },
  ),
  wsCase("idle-timeout-before-start-falls-back", [{ frames: [] }], {
    options: { timeoutMs: 60 },
    responses: fallbackResponses(),
  }),
  wsCase("fallback-sse-denied", [{ frames: [EOF] }], {
    responses: [{ status: 403, body: JSON.stringify({ error: { message: "denied" } }) }],
  }),
  wsCase(
    "error-event-before-start-stays-websocket",
    [{ frames: [message({ type: "error", code: "invalid_request", message: "bad body" })] }],
    { responses: fallbackResponses() },
  ),
  wsCase(
    "invalid-json-before-start-stays-websocket",
    [{ frames: [{ type: "text", data: "{oops" }] }],
    { responses: fallbackResponses() },
  ),
  wsCase(
    "invalid-json-after-partials",
    [{ frames: [message(added), message(textDelta("kept")), { type: "text", data: "{oops" }] }],
    { responses: fallbackResponses() },
  ),
  wsCase(
    "response-failed-before-start",
    [
      {
        frames: [
          message({
            type: "response.failed",
            response: {
              id: "resp_codex",
              status: "failed",
              error: { code: "server_error", message: "It broke" },
            },
          }),
        ],
      },
    ],
    { responses: fallbackResponses() },
  ),
  wsCase(
    "close-after-start-before-completion",
    [{ frames: [message(added), message(textDelta("kept")), closeFrame(1001, "server restart")] }],
    { responses: fallbackResponses() },
  ),
  wsCase(
    "eof-after-start-before-completion",
    [{ frames: [message(added), message(textDelta("kept")), EOF] }],
    { responses: fallbackResponses() },
  ),
  wsCase(
    "abort-after-start",
    [
      {
        frameDelayMs: 20,
        frames: [message(added), message(textDelta("partial")), message(completed())],
      },
    ],
    { abortAfterStartCount: 1, responses: fallbackResponses() },
  ),
  wsCase("explicit-sse-bypasses-websocket", [], {
    options: { transport: "sse" },
    responses: fallbackResponses(),
  }),
  wsCase("explicit-websocket-still-falls-back", [{ frames: [EOF] }], {
    options: { transport: "websocket" },
    responses: fallbackResponses(),
  }),
  wsCase("no-session-uuid-request-id", [{ frames: [closeFrame(1011, "gone")] }], {
    options: { sessionId: undefined },
    responses: fallbackResponses(),
  }),
  wsCase("cache-retention-none-uuid-request-id", [{ frames: [closeFrame(1011, "gone")] }], {
    options: { cacheRetention: "none", sessionId: "uncached-session" },
    responses: fallbackResponses(),
  }),
  wsCase("ignored-event-before-close", [{ frames: [message({ type: "" }), closeFrame(1011)] }], {
    responses: fallbackResponses(),
  }),
  wsCase("null-is-a-protocol-error", [{ frames: [{ type: "text", data: "null" }] }], {
    responses: fallbackResponses(),
  }),
  wsCase("binary-leading-bom", [{ frames: [{ type: "binary", data: [239, 187, 191] }, ...HELLO] }]),
  wsCase("missing-terminal-response", [{ frames: [message({ type: "response.done" })] }]),
  wsCase("trim-close-message", [{ frames: [closeFrame(1011, "unavailable  ")] }], {
    responses: fallbackResponses(),
  }),
  wsCase(
    "auto-retry-same-request-id",
    [
      {
        frames: [
          message({
            type: "response.failed",
            response: { error: { code: "websocket_connection_limit_reached" } },
          }),
        ],
      },
      { frames: HELLO },
    ],
    { options: { transport: "auto" } },
  ),
  wsCase("malformed-json-engine-text", [
    { frames: [message(added), { type: "text", data: "not json at all" }] },
  ]),
];

// Scripted WebSocket

function event(name: string, fields: Record<string, unknown> = {}): Event {
  const created = new Event(name);
  Object.assign(created, fields);
  return created;
}

/** Pi consumes only `addEventListener`/`removeEventListener`, `send`, `close` and `readyState`. */
class ScriptedWebSocket {
  static instances: ScriptedWebSocket[] = [];
  readonly url: string;
  readonly headers: Record<string, string>;
  readonly script: ConnectionScript;
  readonly framesSent: string[] = [];
  readonly closesSent: Array<{ code?: number; reason?: string }> = [];
  readyState = 0;
  private readonly listeners = new Map<string, Set<(event: Event) => void>>();

  constructor(url: string, init?: { headers?: Record<string, string> }) {
    this.url = url;
    this.headers = { ...init?.headers };
    delete this.headers["authorization"];
    delete this.headers["chatgpt-account-id"];
    this.script = ScriptedWebSocket.scripts[
      Math.min(ScriptedWebSocket.instances.length, ScriptedWebSocket.scripts.length - 1)
    ] ?? { failMessage: "unscripted connection" };
    ScriptedWebSocket.instances.push(this);
    queueMicrotask(() => {
      void this.performHandshake();
    });
  }

  static scripts: ConnectionScript[] = [];
  static reset(scripts: ConnectionScript[]): void {
    ScriptedWebSocket.instances = [];
    ScriptedWebSocket.scripts = scripts;
  }

  addEventListener(name: string, listener: (event: Event) => void): void {
    const set = this.listeners.get(name) ?? new Set();
    set.add(listener);
    this.listeners.set(name, set);
  }

  removeEventListener(name: string, listener: (event: Event) => void): void {
    this.listeners.get(name)?.delete(listener);
  }

  send(data: unknown): void {
    if (typeof data === "string") {
      const frames = this.script.turns?.[this.framesSent.length] ?? this.script.frames;
      this.framesSent.push(data);
      void this.performScript(frames ?? []);
    }
  }

  close(code?: number, reason?: string): void {
    // Closing a CONNECTING socket emits no close frame on the wire, and a
    // closed socket cannot close again; only open sockets send one frame.
    if (this.readyState !== 1) {
      return;
    }
    this.readyState = 3;
    this.closesSent.push({
      ...(code === undefined ? {} : { code }),
      ...(reason === undefined ? {} : { reason }),
    });
  }

  private fire(name: string, fields: Record<string, unknown> = {}): void {
    const fired = event(name, fields);
    // Listener removal is always safe during iteration: this harness never
    // detaches inside a fire callback.
    for (const listener of this.listeners.get(name) ?? []) {
      listener(fired);
    }
  }

  private async performHandshake(): Promise<void> {
    const { script } = this;
    if (script.neverOpen === true) {
      return;
    }
    if (script.failMessage !== undefined) {
      this.fire("error", { message: script.failMessage });
      this.readyState = 3;
      this.fire("close", { code: 1006, reason: "", wasClean: false });
      return;
    }
    if (script.refuseStatus !== undefined) {
      this.fire("error", { message: `Unexpected server response: ${script.refuseStatus}` });
      this.readyState = 3;
      this.fire("close", { code: 1006, reason: "", wasClean: false });
      return;
    }
    const delay = script.openDelayMs ?? 0;
    if (delay > 0) {
      await sleep(delay);
    }
    if (this.readyState >= 2) {
      return;
    }
    this.readyState = 1;
    this.fire("open");
  }

  private async performScript(frames: FrameScript[]): Promise<void> {
    for (const frame of frames) {
      // One macrotask per frame flushes pi's asynchronous message decoding.
      // oxlint-disable-next-line no-await-in-loop -- frames are sent strictly in order
      await sleep(this.script.frameDelayMs ?? 0);
      if (this.readyState !== 1) {
        return;
      }
      switch (frame.type) {
        case "text":
          this.fire("message", { data: frame.data });
          break;
        case "binary": {
          const bytes = new Uint8Array(frame.data);
          this.fire("message", {
            data: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
          });
          break;
        }
        case "ping":
          break;
        case "close": {
          const code = frame.code ?? 1005;
          const reason = frame.reason ?? "";
          this.readyState = 3;
          this.fire("close", { code, reason, wasClean: code !== 1006 });
          return;
        }
        case "eof":
          this.readyState = 3;
          this.fire("close", { code: 1006, reason: "", wasClean: false });
          return;
      }
    }
  }
}

// SSE fallback fetch, shared with the SSE generator's shape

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
      for (let offset = 0; offset < bytes.length; offset += 17) {
        controller.enqueue(bytes.slice(offset, offset + 17));
      }
      controller.close();
    },
  });
  return new Response(body, { status: 200, headers });
}

type CapturedRequest = {
  method: string;
  path: string;
  headers: Record<string, string>;
  body: string;
};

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

function normalizeDiagnostics(message: Json): void {
  const { diagnostics } = message;
  if (!Array.isArray(diagnostics)) {
    return;
  }
  for (const entry of diagnostics) {
    if (!isJsonObject(entry)) {
      continue;
    }
    entry["timestamp"] = 0;
    const { error } = entry;
    if (isJsonObject(error)) {
      delete error["stack"];
    }
  }
}

const realWebSocket = globalThis.WebSocket;
const results: Array<Record<string, unknown>> = [];
for (const testCase of ALL_CASES) {
  ScriptedWebSocket.reset(testCase.connections ?? []);
  Object.assign(globalThis, { WebSocket: ScriptedWebSocket });
  const requests: CapturedRequest[] = [];
  let attempt = 0;
  const responses = testCase.responses ?? [];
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
    const script = responses[Math.min(attempt, Math.max(0, responses.length - 1))];
    attempt += 1;
    if (script?.delayMs !== undefined) {
      await sleep(script.delayMs);
    }
    return respond(script ?? { status: 500, body: "unscripted fetch" });
  };
  const controller = new AbortController();
  const providerEvents: Array<Record<string, unknown>> = [];
  const providerEventModels: Array<Record<string, unknown>> = [];
  const responseMetadata: Json[] = [];
  let payloadCount = 0;
  const stream = codexModule.stream(model(testCase.model), normalizeContext(CONTEXT), {
    apiKey,
    identity: { userAgent: { custom: "example/1" } },
    ...testCase.options,
    fetch,
    signal: controller.signal,
    onPayload: () => {
      payloadCount += 1;
      return testCase.payloadReplacement;
    },
    onResponse: (response: Json) => {
      responseMetadata.push(response);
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
  let startedCount = 0;
  // oxlint-disable-next-line no-await-in-loop -- cases run one at a time
  for await (const event of stream) {
    if (event["type"] === "start") {
      startedCount += 1;
      if (
        testCase.abortAfterStartCount !== undefined &&
        startedCount >= testCase.abortAfterStartCount
      ) {
        controller.abort();
      }
    }
    events.push(recordEvent(event));
  }
  // oxlint-disable-next-line no-await-in-loop -- cases run one at a time
  const { timestamp: _timestamp, durationMs: _durationMs, ...message } = await stream.result();
  normalizeDiagnostics(message);
  globalThis.WebSocket = realWebSocket;
  codexModule.closeOpenAICodexWebSocketSessions();
  codexModule.resetOpenAICodexWebSocketDebugStats();
  const connections = ScriptedWebSocket.instances.map((socket) => ({
    url: socket.url,
    headers: socket.headers,
    frames: socket.framesSent,
    closes: socket.closesSent,
  }));
  results.push({
    ...testCase,
    context: CONTEXT,
    events,
    providerEvents,
    providerEventModels,
    responseMetadata,
    payloadCount,
    wsConnections: connections,
    requests,
    requestCount: requests.length,
    message,
  });
}

const document = {
  generator: {
    script: "scripts/parity/generate-codex-websocket.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  },
  transport: "websocket",
  identity: { userAgent: { custom: "example/1" } },
  account,
  cases: results,
};
// Request ids are random UUIDv7 in both engines, so the raw captures can
// never be byte-frozen. Canonicalize every UUID-shaped string to one fixed
// v7 value; the Rust replay asserts the shape on the wire and compares the
// positions, not the entropy.
const CANONICAL_UUID = "01940000-0000-7000-8000-000000000000";
const UUID_SHAPE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
function canonicalizeUuids(value: unknown): unknown {
  if (typeof value === "string") {
    return UUID_SHAPE.test(value) ? CANONICAL_UUID : value;
  }
  if (Array.isArray(value)) {
    return value.map(canonicalizeUuids);
  }
  if (isJsonObject(value)) {
    return Object.fromEntries(
      Object.entries(value).map(([key, entry]) => [key, canonicalizeUuids(entry)]),
    );
  }
  return value;
}
writeFileSync(
  join(import.meta.dirname, "../../vectors/ai/codex-websocket.json"),
  `${JSON.stringify(canonicalizeUuids(document), null, "\t")}\n`,
);
console.log(`wrote ${results.length} cases`);

const missing = message({ type: "error", code: "previous_response_not_found" });
const limit = message({ type: "error", code: "websocket_connection_limit_reached" });
const created = message({ type: "response.created", response: { id: "resp_pending" } });
const tool = { type: "function_call", id: "fc_1", call_id: "call_1", name: "read" };
const toolReply = [
  message({ type: "response.output_item.added", item: { ...tool, arguments: "" } }),
  message({ type: "response.function_call_arguments.delta", delta: '{"n":1}' }),
  message({ type: "response.output_item.done", item: { ...tool, arguments: '{"n":1}' } }),
  message(completed()),
];
const custom = { type: "custom_tool_call", id: "ctc_1", call_id: "call_1", name: "edit" };
const grammar = {
  role: "system",
  content: "",
  timestamp: 0,
  toolsAdded: [
    {
      name: "edit",
      description: "Edit",
      parameters: {
        type: "object",
        properties: { patch: { type: "string" } },
        required: ["patch"],
      },
      constrainedSampling: { type: "grammar", variants: { openai_regex: "a+" } },
    },
  ],
};
const sessionModel = model({ compat: { supportsOpenAIGrammarTools: true } });
const auto = { transport: "auto" };
const cached = { transport: "websocket-cached" };
const sessionId = "trace-session";
type Trace = { name: string; connections: ConnectionScript[]; options: Json[]; grammar?: boolean };
const ordered = {
  store: false,
  metadata: { a: 1, b: 2 },
  input: [{ role: "user", content: "hi" }],
};
const traces: Trace[] = [
  {
    name: "payload-order-and-ignored-keys",
    connections: [{ frames: [message(completed())] }],
    options: [
      ordered,
      { ...ordered, previous_response_id: "overridden", max_output_tokens: 128 },
      { ...ordered, input: [{ content: "hi", role: "user" }] },
      ordered,
      { ...ordered, metadata: { b: 2, a: 1 } },
      { store: false },
      { store: false, input: [] },
    ].map((payload) => ({ transport: "auto", payload, restart: true })),
  },
  {
    name: "delta-empty-changed-limit-and-mismatch",
    connections: [{ frames: HELLO }],
    options: [
      auto,
      { ...cached, maxTokens: 500 },
      { ...auto, empty: true },
      { ...auto, temperature: 0.3 },
      { ...auto, restart: true, temperature: 0.3 },
    ],
  },
  {
    name: "full-context-transports-and-retention",
    connections: [{ frames: HELLO }],
    options: [
      auto,
      {},
      { transport: "websocket" },
      { ...auto, cacheRetention: "none" },
      { transport: "sse" },
    ],
  },
  {
    name: "tool-output-is-new-input",
    connections: [{ turns: [toolReply, HELLO] }],
    options: [cached, cached],
  },
  {
    name: "grammar-reply-and-output",
    grammar: true,
    connections: [
      {
        turns: [
          [
            message({ type: "response.output_item.added", item: { ...custom, input: "" } }),
            message({ type: "response.custom_tool_call_input.delta", delta: "aaa" }),
            message({ type: "response.output_item.done", item: { ...custom, input: "aaa" } }),
            message(completed()),
          ],
          HELLO,
        ],
      },
    ],
    options: [auto, cached],
  },
  {
    name: "no-response-id",
    connections: [{ turns: [[message(completed({ id: undefined }))], HELLO] }],
    options: [auto, auto],
  },
  {
    name: "missing-after-start-then-limit",
    connections: [{ turns: [HELLO, [created, missing]] }, { frames: [limit] }, { frames: HELLO }],
    options: [auto, cached, auto],
  },
  { name: "missing-twice", connections: [{ frames: [missing] }], options: [auto, auto] },
  {
    name: "sticky-before-start",
    connections: [{ frames: [closeFrame(1011, "lost")] }],
    options: [cached, auto],
  },
  {
    name: "sticky-after-start",
    connections: [{ frames: [created, closeFrame(1011, "lost")] }],
    options: [auto, cached],
  },
];

async function traceSession(pi: CodexModule, trace: Trace): Promise<Json> {
  ScriptedWebSocket.reset(trace.connections);
  const turns: Json[] = [];
  let messages: Json[] = trace.grammar === true ? [grammar] : [];
  let posts = 0;
  const fetch = async (_url: unknown, init: RequestInit): Promise<Response> => {
    await new Response(init.body).arrayBuffer();
    posts += 1;
    return respond({ sse: sseCompleted });
  };
  for (const { empty, restart, ...options } of trace.options) {
    if (restart === true) {
      messages = [];
    }
    if (empty !== true) {
      messages.push({ ...user, content: `turn ${turns.length}` });
    }
    const context = { messages: [...messages] };
    const { payload, ...base } = options;
    const stream = pi.stream(sessionModel, context, {
      ...base,
      apiKey,
      sessionId,
      fetch,
      onPayload: () => payload,
    });
    const events = [];
    // oxlint-disable-next-line no-await-in-loop -- each turn replays the previous output
    for await (const item of stream) {
      events.push(item["type"]);
    }
    // oxlint-disable-next-line no-await-in-loop -- read the authoritative response for replay
    const reply = await stream.result();
    turns.push({
      options,
      context,
      events,
      posts,
      stats: pi.getOpenAICodexWebSocketDebugStats(sessionId),
    });
    if (reply["stopReason"] !== "error") {
      const { durationMs: _durationMs, ...rest } = reply;
      normalizeDiagnostics(rest);
      messages.push({ ...rest, timestamp: 0 });
      if (reply["stopReason"] === "toolUse") {
        messages.push({
          role: "toolResult",
          toolCallId: trace.grammar === true ? "call_1|ctc_1" : "call_1|fc_1",
          toolName: trace.grammar === true ? "edit" : "read",
          content: [{ type: "text", text: "ok" }],
          isError: false,
          timestamp: 0,
        });
      }
    }
  }
  pi.closeOpenAICodexWebSocketSessions();
  pi.resetOpenAICodexWebSocketDebugStats();
  return {
    name: trace.name,
    connections: trace.connections,
    turns,
    frames: ScriptedWebSocket.instances.map((socket) => socket.framesSent),
  };
}

Object.assign(globalThis, { WebSocket: ScriptedWebSocket });
const sessions = [];
for (const trace of traces) {
  // oxlint-disable-next-line no-await-in-loop -- pi owns a process-wide cache
  sessions.push(await traceSession(codexModule, trace));
}
globalThis.WebSocket = realWebSocket;
writeFileSync(
  join(import.meta.dirname, "../../vectors/ai/codex-sessions.json"),
  `${JSON.stringify({ generator: document.generator, model: sessionModel, sessionId, account, sse: sseCompleted, cases: sessions }, null, "\t")}\n`,
);
