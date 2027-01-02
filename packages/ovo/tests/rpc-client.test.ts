import { afterEach, describe, expect, test, vi } from "vite-plus/test";

import rpc from "../../../vectors/harness/rpc.json" with { type: "json" };
import {
  JsonlDecoder,
  JsonlError,
  JsonlLimitError,
  OvoRpcClient,
  RpcTimeoutError,
  encodeJsonl,
} from "../src/index.ts";
import type {
  AgentMessage,
  JsonSessionEvent,
  Model,
  RpcSessionState,
  RpcSlashCommand,
} from "../src/index.ts";

const encoder = new TextEncoder();

const MODEL: Model = {
  id: "faux-1",
  name: "Faux 1",
  api: "openai-completions",
  provider: "faux",
  baseUrl: "https://example.invalid/v1",
  input: ["text"],
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  reasoning: false,
  contextWindow: 128_000,
  maxTokens: 4096,
};

const STATE: RpcSessionState = {
  model: MODEL,
  thinkingLevel: "off",
  isStreaming: false,
  isCompacting: false,
  steeringMode: "one-at-a-time",
  followUpMode: "one-at-a-time",
  sessionId: "sess-1",
  autoCompactionEnabled: true,
  messageCount: 1,
  pendingMessageCount: 0,
};

const SLASH_COMMAND: RpcSlashCommand = {
  name: "skill:demo",
  description: "Demo skill",
  source: "skill",
  sourceInfo: {
    path: "/tmp/skill.md",
    source: "local",
    scope: "project",
    origin: "top-level",
  },
};

const USER_MESSAGE: AgentMessage = {
  role: "user",
  content: "hello",
  timestamp: 0,
};

const COUNTS = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
const STATS = {
  sessionId: "sess-1",
  userMessages: 0,
  assistantMessages: 0,
  toolCalls: 0,
  toolResults: 0,
  totalMessages: 0,
  tokens: { ...COUNTS, total: 0 },
  cost: 0.125,
  contextUsage: { tokens: 0, contextWindow: 4096, percent: 0.25 },
};
const USAGE = {
  ...COUNTS,
  totalTokens: 0,
  cacheWrite1h: 0,
  reasoning: 0,
  imageOutput: 0,
  cost: { ...COUNTS, input: 0.125, total: 0.125 },
};
const ASSISTANT = {
  role: "assistant",
  api: MODEL.api,
  model: MODEL.id,
  provider: MODEL.provider,
  content: [],
  usage: USAGE,
  timestamp: -1,
  durationMs: 0,
  stopReason: "stop",
  diagnostics: [{ type: "api_retry", timestamp: -1 }],
  deferred: {
    api: MODEL.api,
    provider: MODEL.provider,
    modelId: MODEL.id,
    id: "d1",
    expiresAt: 1,
    pollAfterMs: 0,
  },
} as const;
const BASH = { output: "", cancelled: false, truncated: false };
const RETRY = { attempt: 1, maxAttempts: 2, delayMs: 0.5, errorMessage: "retry" };

type Harness = {
  client: OvoRpcClient;
  clientReadable: ReadableStream<Uint8Array>;
  clientWritable: WritableStream<Uint8Array>;
  sendRaw: (text: string) => Promise<void>;
  sendJson: (value: unknown) => Promise<void>;
  closeInbound: () => Promise<void>;
  errorInbound: (error: unknown) => Promise<void>;
  readCommand: () => Promise<Record<string, unknown>>;
};

async function pullRecord(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  decoder: JsonlDecoder,
  queued: Array<Record<string, unknown>>,
): Promise<Record<string, unknown>> {
  const existing = queued.shift();
  if (existing !== undefined) {
    return existing;
  }
  const next = await reader.read();
  if (next.done) {
    throw new Error("outbound stream closed unexpectedly");
  }
  for (const item of decoder.push(next.value)) {
    queued.push(item as Record<string, unknown>);
  }
  return pullRecord(reader, decoder, queued);
}

function createHarness(maxRecordBytes?: number): Harness {
  const inbound = new TransformStream<Uint8Array, Uint8Array>();
  const outbound = new TransformStream<Uint8Array, Uint8Array>();
  const inboundWriter = inbound.writable.getWriter();
  const outboundReader = outbound.readable.getReader();
  const decoder = new JsonlDecoder();
  const queued: Array<Record<string, unknown>> = [];

  const client = new OvoRpcClient(inbound.readable, outbound.writable, maxRecordBytes);

  return {
    client,
    clientReadable: inbound.readable,
    clientWritable: outbound.writable,
    sendRaw: async (text) => {
      await inboundWriter.write(encoder.encode(text));
    },
    sendJson: async (value) => {
      await inboundWriter.write(encoder.encode(encodeJsonl(value)));
    },
    closeInbound: async () => {
      await inboundWriter.close();
    },
    errorInbound: async (error) => {
      await inboundWriter.abort(error);
    },
    readCommand: async () => pullRecord(outboundReader, decoder, queued),
  };
}

function reply(id: string, command: string, data?: unknown): Record<string, unknown> {
  const base: Record<string, unknown> = {
    type: "response",
    id,
    command,
    success: true,
  };
  if (data !== undefined) {
    base["data"] = data;
  }
  return base;
}

async function roundTrip<T>(
  harness: Harness,
  pending: Promise<T>,
  expectedCommand: Record<string, unknown>,
  responseData?: unknown,
): Promise<T> {
  const sent = await harness.readCommand();
  expect(sent).toStrictEqual(expectedCommand);
  await harness.sendJson(reply(String(sent["id"]), String(sent["type"]), responseData));
  return pending;
}

async function raceDeadline<T>(promise: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<never>((_resolve, reject) => {
        timer = setTimeout(() => reject(new Error("timed out")), 250);
      }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}

function recordUntilEditorText(
  uiRequests: Array<Record<string, unknown>>,
  getUnsubscribe: () => () => void,
): (request: Extract<Record<string, unknown>, { method?: string }>) => void {
  return (request) => {
    uiRequests.push(request);
    if (request["method"] === "set_editor_text") {
      getUnsubscribe()();
    }
  };
}

function recordUntilAgentStart(
  events: JsonSessionEvent[],
  getUnsubscribe: () => () => void,
): (event: JsonSessionEvent) => void {
  return (event) => {
    events.push(event);
    if (event.type === "agent_start") {
      getUnsubscribe()();
    }
  };
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function captureRejection(promise: Promise<unknown>): Promise<string> {
  try {
    await promise;
    return "";
  } catch (error) {
    return errorMessage(error);
  }
}

function createSlowWritable(
  written: string[],
  onFirstWriteStarted: () => void,
  firstWriteGate: Promise<void>,
): WritableStream<Uint8Array> {
  const decoder = new TextDecoder();
  let writeCount = 0;
  return new WritableStream<Uint8Array>(
    {
      async write(chunk) {
        writeCount += 1;
        const text = decoder.decode(chunk);
        if (writeCount === 1) {
          onFirstWriteStarted();
          await firstWriteGate;
        }
        written.push(text);
      },
    },
    new CountQueuingStrategy({ highWaterMark: 1 }),
  );
}

function gatedCommands() {
  const inbound = new TransformStream<Uint8Array, Uint8Array>();
  const writes: string[] = [];
  let release = (): void => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  const started = vi.fn();
  const client = new OvoRpcClient(inbound.readable, createSlowWritable(writes, started, gate));
  const results = Promise.allSettled([client.getState(), client.setSessionName("sample")]);
  return { client, writes, started, inbound, results, release };
}

function partition(frames: unknown[], mask: number): string[] {
  const chunks: string[] = [];
  let chunk = "";
  for (const [index, frame] of frames.entries()) {
    chunk += encodeJsonl(frame);
    if (index === frames.length - 1 || Math.floor(mask / 2 ** index) % 2 === 1) {
      chunks.push(chunk);
      chunk = "";
    }
  }
  return chunks;
}

const terminalCases = [
  { cause: "EOF", reason: "RPC stream ended" },
  { cause: "close", reason: "RPC client closed" },
  { cause: "malformed", reason: "Invalid RPC record" },
  { cause: "writer error", reason: "sink gone" },
] as const;

function blockedTransport(
  cause: (typeof terminalCases)[number]["cause"],
  keepWriteBlocked = false,
) {
  const blocked = new Promise<void>(() => undefined);
  let end = (): void => undefined;
  const readable = new ReadableStream<Uint8Array>({
    start(c) {
      end = cause === "EOF" ? () => c.close() : () => c.enqueue(encoder.encode("{}\n"));
    },
    cancel: async () => blocked,
  });
  let fail = (): void => undefined;
  const write = vi.fn(async () =>
    cause === "writer error" && !keepWriteBlocked ? undefined : blocked,
  );
  const writable = new WritableStream<Uint8Array>({
    start(c) {
      fail = () => c.error(new Error("sink gone"));
    },
    write,
  });
  const client = new OvoRpcClient(readable, writable);
  function terminate(): void {
    if (cause === "writer error") {
      fail();
    } else if (cause === "close") {
      void client.close();
    } else {
      end();
    }
  }
  return { readable, writable, write, client, terminate };
}

afterEach(() => {
  vi.useRealTimers();
});

/// parity: SDK-RPC-CLIENT
describe("OvoRpcClient", () => {
  test("correlates_requests_and_settles_streams", async () => {
    const harness = createHarness();
    const receivedEvents: JsonSessionEvent[] = [];
    let unsubscribeFirst: () => void = () => undefined;
    unsubscribeFirst = harness.client.onEvent(
      recordUntilAgentStart(receivedEvents, () => unsubscribeFirst),
    );
    const settledSeen: JsonSessionEvent[] = [];
    harness.client.onEvent((event) => {
      settledSeen.push(event);
    });

    // Interleave two concurrent commands with out-of-order responses and bash_execution_update.
    const bashPromise = harness.client.bash("echo hi", true);
    const bashCmd = await harness.readCommand();
    expect(bashCmd).toStrictEqual({
      id: "req_1",
      type: "bash",
      command: "echo hi",
      excludeFromContext: true,
    });

    const statePromise = harness.client.getState();
    const stateCmd = await harness.readCommand();
    expect(stateCmd).toStrictEqual({
      id: "req_2",
      type: "get_state",
    });

    await harness.sendJson({ type: "agent_start" });
    await harness.sendJson({ type: "bash_execution_update", id: "req_1", delta: "hi\n" });
    await harness.sendJson(reply("req_2", "get_state", STATE));
    await expect(statePromise).resolves.toStrictEqual(STATE);

    const bashResult = { output: "hi\n", exitCode: 0, cancelled: false, truncated: false };
    await harness.sendJson(reply("req_1", "bash", bashResult));
    await expect(bashPromise).resolves.toStrictEqual(bashResult);

    // Unsubscribing during agent_start did not drop the second listener.
    expect(receivedEvents).toStrictEqual([{ type: "agent_start" }]);
    expect(settledSeen).toStrictEqual([
      { type: "agent_start" },
      { type: "bash_execution_update", id: "req_1", delta: "hi\n" },
    ]);

    // waitForIdle and collectEvents ignore agent_end and settle only on agent_settled.
    let settled = false;
    const idlePromise = harness.client.waitForIdle();
    const idleObserver = (async () => {
      await idlePromise;
      settled = true;
    })();
    const collectPromise = harness.client.collectEvents();
    await harness.sendJson({ type: "agent_end", messages: [USER_MESSAGE], willRetry: true });
    await Promise.resolve();
    await Promise.resolve();
    expect(settled).toBe(false);
    await harness.sendJson({ type: "agent_settled", aborted: false });
    await expect(idlePromise).resolves.toBeUndefined();
    await idleObserver;
    await expect(collectPromise).resolves.toStrictEqual([
      { type: "agent_end", messages: [USER_MESSAGE], willRetry: true },
      { type: "agent_settled", aborted: false },
    ]);

    // promptAndWait collects through agent_settled.
    const waitResult = harness.client.promptAndWait("run it");
    const promptWaitCmd = await harness.readCommand();
    expect(promptWaitCmd).toStrictEqual({ id: "req_3", type: "prompt", message: "run it" });
    await harness.sendJson(reply("req_3", "prompt", { disposition: "started" }));
    await harness.sendJson({ type: "agent_end", messages: [], willRetry: false });
    await harness.sendJson({ type: "agent_settled", aborted: false });
    await expect(waitResult).resolves.toStrictEqual([
      { type: "agent_end", messages: [], willRetry: false },
      { type: "agent_settled", aborted: false },
    ]);

    await harness.client.close();
    expect(harness.clientReadable.locked).toBe(false);
    expect(harness.clientWritable.locked).toBe(false);
  });

  /// parity: EXT-COMPOSE
  test.each([
    ["prompt", "prompt", "handled"],
    ["steer", "steer", "handled"],
    ["followUp", "follow_up", "handled"],
    ["promptAndWait", "prompt", []],
  ] as const)(
    "completes handled %s without settlement and accepts abort",
    async (method, type, expected) => {
      vi.useFakeTimers();
      const h = createHarness();
      const result = h.client[method]("first");
      await expect(h.readCommand()).resolves.toStrictEqual({ type, id: "req_1", message: "first" });
      await h.sendJson(reply("req_1", type, { disposition: "handled" }));
      await expect(result).resolves.toStrictEqual(expected);
      expect(vi.getTimerCount()).toBe(0);
      await roundTrip(h, h.client.abort(), { id: "req_2", type: "abort" });
      await h.client.close();
    },
  );

  /// parity: EXT-EVENTS
  test.each([{ cancelled: true }, { cancelled: false, text: "root" }])(
    "keeps the connection open after a fork reply %j",
    async (data) => {
      const h = createHarness();
      await expect(
        roundTrip(h, h.client.fork("first"), { id: "req_1", type: "fork", entryId: "first" }, data),
      ).resolves.toStrictEqual(data);
      await roundTrip(h, h.client.abort(), { id: "req_2", type: "abort" });
      await h.client.close();
    },
  );

  test.each([
    { cancelled: true, text: "root" },
    { cancelled: false },
    { cancelled: false, text: null },
  ])("rejects an inconsistent fork reply %j", async (data) => {
    const h = createHarness();
    await expect(
      roundTrip(h, h.client.fork("first"), { id: "req_1", type: "fork", entryId: "first" }, data),
    ).rejects.toThrow("Invalid RPC record");
    await h.client.close();
  });

  test("drives all 33 camelCase methods with exact wire shapes", async () => {
    const harness = createHarness();
    const image = { type: "image" as const, data: "AA==", mimeType: "image/png" };
    const imageArg = { data: "AA==", mimeType: "image/png" };
    const compaction = { summary: "s", firstKeptEntryId: "e1", tokensBefore: 42 };
    const stats = {
      sessionId: "sess-1",
      userMessages: 1,
      assistantMessages: 1,
      toolCalls: 0,
      toolResults: 0,
      totalMessages: 2,
      tokens: { input: 1, output: 2, cacheRead: 0, cacheWrite: 0, total: 3 },
      cost: 0,
    };
    const treeNode = { entry: { id: "e1" }, children: [] };

    await expect(
      roundTrip(
        harness,
        harness.client.prompt("hi", [imageArg], "steer"),
        { id: "req_1", type: "prompt", message: "hi", images: [image], streamingBehavior: "steer" },
        { disposition: "queued" },
      ),
    ).resolves.toBe("queued");
    await expect(
      roundTrip(
        harness,
        harness.client.steer("s", [imageArg]),
        { id: "req_2", type: "steer", message: "s", images: [image] },
        { disposition: "queued" },
      ),
    ).resolves.toBe("queued");
    await expect(
      roundTrip(
        harness,
        harness.client.followUp("f"),
        { id: "req_3", type: "follow_up", message: "f" },
        { disposition: "queued" },
      ),
    ).resolves.toBe("queued");
    await expect(
      roundTrip(harness, harness.client.abort(), { id: "req_4", type: "abort" }),
    ).resolves.toBeUndefined();
    await expect(
      roundTrip(
        harness,
        harness.client.clearQueue(),
        { id: "req_5", type: "clear_queue" },
        { steering: ["a"], followUp: ["b"] },
      ),
    ).resolves.toStrictEqual({ steering: ["a"], followUp: ["b"] });
    await expect(
      roundTrip(
        harness,
        harness.client.newSession("/tmp/parent.jsonl"),
        { id: "req_6", type: "new_session", parentSession: "/tmp/parent.jsonl" },
        { cancelled: false },
      ),
    ).resolves.toStrictEqual({ cancelled: false });
    await expect(
      roundTrip(harness, harness.client.getState(), { id: "req_7", type: "get_state" }, STATE),
    ).resolves.toStrictEqual(STATE);
    await expect(
      roundTrip(
        harness,
        harness.client.setModel("faux", "faux-1"),
        { id: "req_8", type: "set_model", provider: "faux", modelId: "faux-1" },
        MODEL,
      ),
    ).resolves.toStrictEqual(MODEL);
    await expect(
      roundTrip(harness, harness.client.cycleModel(), { id: "req_9", type: "cycle_model" }, null),
    ).resolves.toBeNull();
    await expect(
      roundTrip(
        harness,
        harness.client.getAvailableModels(),
        { id: "req_10", type: "get_available_models" },
        { models: [MODEL] },
      ),
    ).resolves.toStrictEqual([MODEL]);
    await expect(
      roundTrip(harness, harness.client.setThinkingLevel("high"), {
        id: "req_11",
        type: "set_thinking_level",
        level: "high",
      }),
    ).resolves.toBeUndefined();
    await expect(
      roundTrip(
        harness,
        harness.client.cycleThinkingLevel(),
        { id: "req_12", type: "cycle_thinking_level" },
        { level: "low" },
      ),
    ).resolves.toStrictEqual({ level: "low" });
    await expect(
      roundTrip(
        harness,
        harness.client.getAvailableThinkingLevels(),
        { id: "req_13", type: "get_available_thinking_levels" },
        { levels: ["off", "low", "high"] },
      ),
    ).resolves.toStrictEqual(["off", "low", "high"]);
    await expect(
      roundTrip(harness, harness.client.setSteeringMode("all"), {
        id: "req_14",
        type: "set_steering_mode",
        mode: "all",
      }),
    ).resolves.toBeUndefined();
    await expect(
      roundTrip(harness, harness.client.setFollowUpMode("one-at-a-time"), {
        id: "req_15",
        type: "set_follow_up_mode",
        mode: "one-at-a-time",
      }),
    ).resolves.toBeUndefined();
    await expect(
      roundTrip(
        harness,
        harness.client.compact("keep errors"),
        { id: "req_16", type: "compact", customInstructions: "keep errors" },
        compaction,
      ),
    ).resolves.toStrictEqual(compaction);
    await expect(
      roundTrip(harness, harness.client.setAutoCompaction(true), {
        id: "req_17",
        type: "set_auto_compaction",
        enabled: true,
      }),
    ).resolves.toBeUndefined();
    await expect(
      roundTrip(harness, harness.client.setAutoRetry(false), {
        id: "req_18",
        type: "set_auto_retry",
        enabled: false,
      }),
    ).resolves.toBeUndefined();
    await expect(
      roundTrip(harness, harness.client.abortRetry(), {
        id: "req_19",
        type: "abort_retry",
      }),
    ).resolves.toBeUndefined();
    await expect(
      roundTrip(
        harness,
        harness.client.bash("pwd"),
        { id: "req_20", type: "bash", command: "pwd" },
        { output: "/\n", cancelled: false, truncated: false },
      ),
    ).resolves.toStrictEqual({ output: "/\n", cancelled: false, truncated: false });
    await expect(
      roundTrip(harness, harness.client.abortBash(), {
        id: "req_21",
        type: "abort_bash",
      }),
    ).resolves.toBeUndefined();
    await expect(
      roundTrip(
        harness,
        harness.client.getSessionStats(),
        { id: "req_22", type: "get_session_stats" },
        stats,
      ),
    ).resolves.toStrictEqual(stats);
    await expect(
      roundTrip(
        harness,
        harness.client.exportHtml("/tmp/out.html"),
        { id: "req_23", type: "export_html", outputPath: "/tmp/out.html" },
        { path: "/tmp/out.html" },
      ),
    ).resolves.toStrictEqual({ path: "/tmp/out.html" });
    await expect(
      roundTrip(
        harness,
        harness.client.switchSession("/tmp/s.jsonl"),
        { id: "req_24", type: "switch_session", sessionPath: "/tmp/s.jsonl" },
        { cancelled: false },
      ),
    ).resolves.toStrictEqual({ cancelled: false });
    await expect(
      roundTrip(
        harness,
        harness.client.fork("e1"),
        { id: "req_25", type: "fork", entryId: "e1" },
        { text: "hello", cancelled: false },
      ),
    ).resolves.toStrictEqual({ text: "hello", cancelled: false });
    await expect(
      roundTrip(
        harness,
        harness.client.clone(),
        { id: "req_26", type: "clone" },
        { cancelled: false },
      ),
    ).resolves.toStrictEqual({ cancelled: false });
    await expect(
      roundTrip(
        harness,
        harness.client.getForkMessages(),
        { id: "req_27", type: "get_fork_messages" },
        { messages: [{ entryId: "e1", text: "hello" }] },
      ),
    ).resolves.toStrictEqual([{ entryId: "e1", text: "hello" }]);
    await expect(
      roundTrip(
        harness,
        harness.client.getEntries("e0"),
        { id: "req_28", type: "get_entries", since: "e0" },
        { entries: [{ id: "e1" }], leafId: "e1" },
      ),
    ).resolves.toStrictEqual({ entries: [{ id: "e1" }], leafId: "e1" });
    await expect(
      roundTrip(
        harness,
        harness.client.getTree(),
        { id: "req_29", type: "get_tree" },
        { tree: [treeNode], leafId: "e1" },
      ),
    ).resolves.toStrictEqual({ tree: [treeNode], leafId: "e1" });
    await expect(
      roundTrip(
        harness,
        harness.client.getLastAssistantText(),
        { id: "req_30", type: "get_last_assistant_text" },
        { text: null },
      ),
    ).resolves.toBeNull();
    await expect(
      roundTrip(harness, harness.client.setSessionName("demo"), {
        id: "req_31",
        type: "set_session_name",
        name: "demo",
      }),
    ).resolves.toBeUndefined();
    await expect(
      roundTrip(
        harness,
        harness.client.getMessages(),
        { id: "req_32", type: "get_messages" },
        { messages: [USER_MESSAGE] },
      ),
    ).resolves.toStrictEqual([USER_MESSAGE]);
    await expect(
      roundTrip(
        harness,
        harness.client.getCommands(),
        { id: "req_33", type: "get_commands" },
        { commands: [SLASH_COMMAND] },
      ),
    ).resolves.toStrictEqual([SLASH_COMMAND]);

    await harness.client.close();
    expect(harness.clientReadable.locked).toBe(false);
    expect(harness.clientWritable.locked).toBe(false);
  });

  test("honors writable stream backpressure without interleaving frames", async () => {
    const written: string[] = [];
    let releaseFirstWrite: (() => void) | undefined;
    const firstWriteStarted = new Promise<void>((resolve) => {
      releaseFirstWrite = resolve;
    });
    let allowFirstWrite: (() => void) | undefined;
    const firstWriteGate = new Promise<void>((resolve) => {
      allowFirstWrite = resolve;
    });

    const inbound = new TransformStream<Uint8Array, Uint8Array>();
    const outbound = createSlowWritable(written, () => releaseFirstWrite?.(), firstWriteGate);

    const client = new OvoRpcClient(inbound.readable, outbound);
    const first = client.abort();
    const second = client.abortBash();
    const third = client.abortRetry();

    await firstWriteStarted;
    expect(written).toStrictEqual([]);

    allowFirstWrite?.();
    const inboundWriter = inbound.writable.getWriter();
    await inboundWriter.write(encoder.encode(encodeJsonl(reply("req_1", "abort"))));
    await inboundWriter.write(encoder.encode(encodeJsonl(reply("req_2", "abort_bash"))));
    await inboundWriter.write(encoder.encode(encodeJsonl(reply("req_3", "abort_retry"))));
    await Promise.all([first, second, third]);

    expect(written).toStrictEqual([
      '{"type":"abort","id":"req_1"}\n',
      '{"type":"abort_bash","id":"req_2"}\n',
      '{"type":"abort_retry","id":"req_3"}\n',
    ]);
    await client.close();
    expect(outbound.locked).toBe(false);
    expect(inbound.readable.locked).toBe(false);
  });

  test("rejects correlated errors without closing the client", async () => {
    const harness = createHarness();
    const failed = harness.client.setSessionName("");
    const cmd = await harness.readCommand();
    await harness.sendJson({
      type: "response",
      id: cmd["id"],
      command: "set_session_name",
      success: false,
      error: "Session name cannot be empty",
    });
    await expect(failed).rejects.toThrow("Session name cannot be empty");

    await expect(
      roundTrip(
        harness,
        harness.client.getLastAssistantText(),
        { id: "req_2", type: "get_last_assistant_text" },
        { text: "still alive" },
      ),
    ).resolves.toBe("still alive");
    await harness.client.close();
  });

  test("isolates 30s single-command timeout and ignores late reply", async () => {
    vi.useFakeTimers();
    const harness = createHarness();

    const first = harness.client.getState();
    const firstCmd = await harness.readCommand();
    expect(firstCmd["id"]).toBe("req_1");

    const firstError = captureRejection(first);

    await vi.advanceTimersByTimeAsync(29_999);
    const second = harness.client.getLastAssistantText();
    const secondCmd = await harness.readCommand();
    expect(secondCmd["id"]).toBe("req_2");

    await vi.advanceTimersByTimeAsync(1);
    await expect(firstError).resolves.toBe("Timeout waiting for response to get_state");

    await harness.sendJson(reply("req_1", "get_state", STATE));
    await harness.sendJson(reply("req_2", "get_last_assistant_text", { text: "ok" }));
    await expect(second).resolves.toBe("ok");

    await harness.client.close();
    expect(harness.clientReadable.locked).toBe(false);
    expect(harness.clientWritable.locked).toBe(false);
    expect(vi.getTimerCount()).toBe(0);
  });

  test("enforces 60s wait timeout and cleans up promptAndWait on prompt rejection", async () => {
    vi.useFakeTimers();
    const harness = createHarness();

    const idle = harness.client.waitForIdle();
    const [, idleError] = await Promise.all([
      vi.advanceTimersByTimeAsync(60_000),
      captureRejection(idle),
    ]);
    expect(idleError).toBe("Timeout waiting for agent to become idle");
    expect(vi.getTimerCount()).toBe(0);

    const collecting = harness.client.collectEvents();
    const [, collectError] = await Promise.all([
      vi.advanceTimersByTimeAsync(60_000),
      captureRejection(collecting),
    ]);
    expect(collectError).toBe("Timeout collecting events");
    expect(vi.getTimerCount()).toBe(0);

    const failedPrompt = harness.client.promptAndWait("boom");
    const cmd = await harness.readCommand();
    await harness.sendJson({
      type: "response",
      id: cmd["id"],
      command: "prompt",
      success: false,
      error: "No model selected",
    });
    await expect(failedPrompt).rejects.toThrow("No model selected");
    expect(vi.getTimerCount()).toBe(0);

    await harness.client.close();
  });

  test("terminates cleanly on EOF and close, releasing locks and timers", async () => {
    const eofHarness = createHarness();
    const eofCmd = eofHarness.client.getState();
    const eofWait = eofHarness.client.waitForIdle();
    await eofHarness.readCommand();
    await eofHarness.closeInbound();
    await expect(eofCmd).rejects.toThrow("RPC stream ended");
    await expect(eofWait).rejects.toThrow("RPC stream ended");
    expect(eofHarness.clientReadable.locked).toBe(false);
    expect(eofHarness.clientWritable.locked).toBe(false);

    const closeHarness = createHarness();
    const closeCmd = closeHarness.client.getState();
    const closeWait = closeHarness.client.collectEvents();
    await closeHarness.readCommand();
    await closeHarness.client.close();
    await closeHarness.client.close();
    await expect(closeCmd).rejects.toThrow("RPC client closed");
    await expect(closeWait).rejects.toThrow("RPC client closed");
    await expect(closeHarness.client.abort()).rejects.toThrow("RPC client closed");
    expect(closeHarness.clientReadable.locked).toBe(false);
    expect(closeHarness.clientWritable.locked).toBe(false);
  });

  test("terminates on readable error, writable error, oversize record, and malformed JSON", async () => {
    const readErrHarness = createHarness();
    const readErrPending = readErrHarness.client.getState();
    await readErrHarness.readCommand();
    await readErrHarness.errorInbound(new Error("boom read"));
    await expect(readErrPending).rejects.toThrow("boom read");
    expect(readErrHarness.clientReadable.locked).toBe(false);
    expect(readErrHarness.clientWritable.locked).toBe(false);

    const inbound = new TransformStream<Uint8Array, Uint8Array>();
    const failingWritable = new WritableStream<Uint8Array>({
      write() {
        throw new Error("boom write");
      },
    });
    const writeErrClient = new OvoRpcClient(inbound.readable, failingWritable);
    await expect(writeErrClient.abort()).rejects.toThrow("boom write");
    expect(inbound.readable.locked).toBe(false);
    expect(failingWritable.locked).toBe(false);

    const limitHarness = createHarness(8);
    const limitPending = limitHarness.client.getState();
    await limitHarness.readCommand();
    await limitHarness.sendRaw('{"a":"123456"}\n');
    await expect(limitPending).rejects.toBeInstanceOf(JsonlLimitError);
    expect(limitHarness.clientReadable.locked).toBe(false);
    expect(limitHarness.clientWritable.locked).toBe(false);

    const jsonHarness = createHarness();
    const jsonPending = jsonHarness.client.getState();
    await jsonHarness.readCommand();
    await jsonHarness.sendRaw("{not json\n");
    await expect(jsonPending).rejects.toBeInstanceOf(JsonlError);
    expect(jsonHarness.clientReadable.locked).toBe(false);
    expect(jsonHarness.clientWritable.locked).toBe(false);
  });

  test.each([
    ["null envelope", null],
    ["array envelope", []],
    ["missing type", {}],
    ["numeric type", { type: 123 }],
    ["response missing id", { type: "response", command: "get_state", success: true }],
    [
      "response unknown id",
      { type: "response", id: "req_999", command: "get_state", success: true },
    ],
    [
      "response mismatched command",
      { type: "response", id: "req_1", command: "abort", success: true },
    ],
    [
      "error response missing error",
      { type: "response", id: "req_1", command: "get_state", success: false },
    ],
  ])("rejects malformed envelope (%s) with Invalid RPC record", async (_label, payload) => {
    const harness = createHarness();
    const pending = harness.client.getState();
    const wait = harness.client.waitForIdle();
    await harness.readCommand();
    await harness.sendJson(payload);
    await expect(pending).rejects.toThrow("Invalid RPC record");
    await expect(wait).rejects.toThrow("Invalid RPC record");
    expect(harness.clientReadable.locked).toBe(false);
    expect(harness.clientWritable.locked).toBe(false);
  });

  test("releases the reader without cancellation when the writer is locked", async () => {
    const readable = new ReadableStream<Uint8Array>({
      start: (c) => c.enqueue(encoder.encode("ok")),
    });
    const writable = new WritableStream<Uint8Array>();
    const owner = writable.getWriter();
    expect(() => new OvoRpcClient(readable, writable)).toThrow(TypeError);
    owner.releaseLock();
    const reader = readable.getReader();
    const { value } = await reader.read();
    expect(value).toStrictEqual(encoder.encode("ok"));
    reader.releaseLock();
    await writable.close();
  });

  test("dispatches at zero high-water mark", async () => {
    vi.useFakeTimers();
    const inbound = new TransformStream<Uint8Array, Uint8Array>();
    const write = vi.fn();
    const client = new OvoRpcClient(
      inbound.readable,
      new WritableStream({ write }, { highWaterMark: 0 }),
    );
    const result = client.abort();
    await vi.advanceTimersByTimeAsync(0);
    expect(write).toHaveBeenCalledTimes(1);
    await inbound.writable.getWriter().write(encoder.encode(encodeJsonl(reply("req_1", "abort"))));
    await result;
    await client.close();
  });

  test("expires queued commands without dispatch and distinguishes uncertain outcomes", async () => {
    vi.useFakeTimers();
    const h = gatedCommands();
    await vi.advanceTimersByTimeAsync(0);
    expect(h.started).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(30_000);
    h.release();
    await vi.advanceTimersByTimeAsync(0);
    expect(h.writes).toStrictEqual([encodeJsonl({ type: "get_state", id: "req_1" })]);
    await expect(h.results).resolves.toMatchObject([
      { status: "rejected", reason: { outcome: "unknown", name: RpcTimeoutError.name } },
      { status: "rejected", reason: { outcome: "not_sent", name: RpcTimeoutError.name } },
    ]);
    await h.client.close();
  });

  test("rejects replies before dispatch without subsequently writing the command", async () => {
    vi.useFakeTimers();
    const h = gatedCommands();
    await vi.advanceTimersByTimeAsync(0);
    expect(h.started).toHaveBeenCalledTimes(1);
    await h.inbound.writable
      .getWriter()
      .write(encoder.encode(encodeJsonl(reply("req_2", "set_session_name"))));
    h.release();
    await vi.advanceTimersByTimeAsync(0);
    expect(h.writes).toStrictEqual([encodeJsonl({ type: "get_state", id: "req_1" })]);
    const failure = { status: "rejected", reason: new TypeError("Invalid RPC record") };
    await expect(h.results).resolves.toStrictEqual([failure, failure]);
  });

  /// parity: SDK-RPC-CLIENT
  test.each([
    ...[0, 1].flatMap((highWaterMark) =>
      [0, 2].map((completed) => ({ highWaterMark, completed, beforeFailure: 0, afterFailure: 0 })),
    ),
    { highWaterMark: 2, completed: 0, beforeFailure: 0, afterFailure: 250 },
    { highWaterMark: 2, completed: 2, beforeFailure: 1000, afterFailure: 250 },
  ])(
    "rejects a blocked write on sink failure at capacity $highWaterMark after $completed writes",
    async ({ highWaterMark, completed, beforeFailure, afterFailure }) => {
      vi.useFakeTimers();
      let release = (): void => undefined;
      const gate = new Promise<void>((resolve) => {
        release = resolve;
      });
      const write = vi.fn(async () => gate);
      for (let i = 0; i < completed; i += 1) {
        write.mockResolvedValueOnce(undefined);
      }
      let fail = (): void => undefined;
      const writable = new WritableStream<Uint8Array>(
        {
          start(c) {
            fail = () => c.error(new Error("sink gone"));
          },
          write,
        },
        { highWaterMark },
      );
      const readable = new ReadableStream<Uint8Array>();
      const client = new OvoRpcClient(readable, writable);
      const calls = Array.from({ length: completed }, async () => captureRejection(client.abort()));
      const results = Promise.all([
        ...calls,
        captureRejection(client.getState()),
        captureRejection(client.waitForIdle()),
      ]);
      await vi.advanceTimersByTimeAsync(beforeFailure);
      expect(write).toHaveBeenCalledTimes(completed + 1);
      fail();
      await vi.advanceTimersByTimeAsync(afterFailure);
      expect([readable.locked, writable.locked, vi.getTimerCount()]).toStrictEqual([
        false,
        false,
        0,
      ]);
      await expect(results).resolves.toStrictEqual(
        Array.from({ length: completed + 2 }, () => "sink gone"),
      );
      release();
      await client.close();
    },
  );

  test("stops the spare-capacity check on write completion and close", async () => {
    vi.useFakeTimers();
    const outbound = new TransformStream<Uint8Array, Uint8Array>(undefined, { highWaterMark: 2 });
    const client = new OvoRpcClient(new ReadableStream(), outbound.writable);
    const results = Promise.all([
      captureRejection(client.abort()),
      captureRejection(client.getState()),
    ]);
    await vi.advanceTimersByTimeAsync(1000);
    // Two command deadlines, but only the dispatched write has a sink check.
    expect(vi.getTimerCount()).toBe(3);
    const reader = outbound.readable.getReader();
    await reader.read();
    await vi.advanceTimersByTimeAsync(0);
    expect(vi.getTimerCount()).toBe(3);
    await reader.read();
    await vi.advanceTimersByTimeAsync(0);
    expect(vi.getTimerCount()).toBe(2);
    const pending = captureRejection(client.abort());
    await vi.advanceTimersByTimeAsync(0);
    expect(vi.getTimerCount()).toBe(4);
    await client.close();
    expect(vi.getTimerCount()).toBe(0);
    await expect(results).resolves.toStrictEqual(["RPC client closed", "RPC client closed"]);
    await expect(pending).resolves.toBe("RPC client closed");
    await reader.cancel();
  });

  test.each(terminalCases)(
    "settles locally despite blocked I/O: $cause",
    async ({ cause, reason }) => {
      vi.useFakeTimers();
      const { client, write, readable, writable, terminate } = blockedTransport(cause);
      const results = [captureRejection(client.getState()), captureRejection(client.waitForIdle())];
      await vi.advanceTimersByTimeAsync(0);
      expect(write).toHaveBeenCalledTimes(1);
      terminate();
      await vi.advanceTimersByTimeAsync(0);
      expect(vi.getTimerCount()).toBe(0);
      expect([readable.locked, writable.locked]).toStrictEqual([false, false]);
      await expect(Promise.all(results)).resolves.toStrictEqual([reason, reason]);
      await client.close();
    },
  );

  test("stops dispatch immediately when an event listener closes the client", async () => {
    const h = createHarness();
    const pending = captureRejection(h.client.abort());
    await h.readCommand();
    const later = vi.fn();
    h.client.onEvent(() => {
      void h.client.close();
    });
    h.client.onEvent(later);
    await h.sendRaw(
      [{ type: "agent_start" }, reply("req_1", "abort"), { type: "turn_start" }]
        .map(encodeJsonl)
        .join(""),
    );
    await expect(pending).resolves.toBe("RPC client closed");
    expect(later).not.toHaveBeenCalled();
  });

  test.each(["\n", ""])("redacts malformed JSON at LF or EOF (%j)", async (suffix) => {
    const readable = new ReadableStream<Uint8Array>({
      start(c) {
        c.enqueue(
          encoder.encode(
            `{"type":"message_end","message":{"role":"user","content":"SYNTHETIC_MARKER${suffix}`,
          ),
        );
        c.close();
      },
    });
    const abort = vi.fn();
    const client = new OvoRpcClient(readable, new WritableStream({ abort }));
    const failure = await client.getMessages().catch((error: unknown) => error);
    expect(failure).toBeInstanceOf(JsonlError);
    expect(`${errorMessage(failure)}${JSON.stringify(failure)}`).not.toContain("SYNTHETIC_MARKER");
    expect(failure).not.toHaveProperty("cause");
    await expect(client.abort()).rejects.toBe(failure);
    expect(abort).toHaveBeenCalledWith(failure);
  });

  test.each([
    reply("req_1", "get_state"),
    reply("req_1", "get_state", { ...STATE, model: { ...MODEL, cost: {} } }),
    { ...reply("req_1", "get_state", STATE), error: "conflict" },
    { ...reply("req_1", "get_state", STATE), success: false, error: "conflict" },
    { type: "agent_settled" },
    { type: "agent_settled", aborted: 1 },
    { type: "agent_settled", aborted: false, willRetry: true },
    { type: "agent_start", messages: [] },
    { type: "constructor" },
    { type: "unknown" },
    { type: "bash_execution_update", delta: false },
    { type: "agent_end", messages: [{ role: "user" }], willRetry: false },
    { type: "message_end", message: { role: "assistant", timestamp: 0 } },
    { type: "summarization_retry_attempt_start", source: "branchSummary", reason: "manual" },
    { type: "summarization_retry_attempt_start", source: "compaction" },
    { type: "thinking_level_changed", level: "bogus" },
    { type: "message_end", message: { ...USER_MESSAGE, timestamp: 0.5 } },
    { type: "message_end", message: { ...ASSISTANT, timestamp: 0.5 } },
    { type: "message_end", message: { ...ASSISTANT, durationMs: -1 } },
    {
      type: "message_end",
      message: { ...ASSISTANT, diagnostics: [{ type: "api_retry", timestamp: 0.5 }] },
    },
    {
      type: "message_end",
      message: { ...ASSISTANT, deferred: { ...ASSISTANT.deferred, expiresAt: 0.5 } },
    },
    {
      type: "message_end",
      message: { ...ASSISTANT, deferred: { ...ASSISTANT.deferred, pollAfterMs: -1 } },
    },
    {
      type: "tool_execution_end",
      toolCallId: "c1",
      toolName: "bash",
      result: {},
      isError: false,
      durationMs: 0.5,
    },
    { type: "auto_retry_start", ...RETRY },
    { type: "auto_retry_end", attempt: 2 ** 32, success: false },
    ...Object.keys(USAGE)
      .filter((key) => key !== "cost")
      .flatMap((key) =>
        [-1, 0.5].map((value) => ({
          type: "message_update",
          usage: { ...USAGE, [key]: value },
          assistantMessageEvent: { type: "start" },
        })),
      ),
  ])("rejects invalid wire data before delivery %#", async (record) => {
    const h = createHarness();
    const seen = vi.fn();
    h.client.onEvent(seen);
    const result = captureRejection(h.client.getState());
    const idle = captureRejection(h.client.waitForIdle());
    await h.readCommand();
    await h.sendJson(record);
    await h.client.close();
    expect(seen).not.toHaveBeenCalled();
    await expect(Promise.all([result, idle])).resolves.toStrictEqual([
      "Invalid RPC record",
      "Invalid RPC record",
    ]);
  });

  test("accepts zero counts, signed times, fractional prices and summarization delays", async () => {
    const h = createHarness();
    await expect(
      roundTrip(h, h.client.getSessionStats(), { type: "get_session_stats", id: "req_1" }, STATS),
    ).resolves.toStrictEqual(STATS);
    const events = [
      { type: "message_end", message: ASSISTANT },
      { type: "summarization_retry_scheduled", ...RETRY },
      { type: "agent_settled", aborted: false },
    ];
    const collected = h.client.collectEvents();
    await h.sendRaw(events.map(encodeJsonl).join(""));
    await expect(collected).resolves.toStrictEqual(events);
    await h.client.close();
  });

  test.each([-2147483648, 0, 2147483647])("accepts i32 exit code %i", async (exitCode) => {
    const h = createHarness();
    const data = { ...BASH, exitCode };
    await expect(
      roundTrip(h, h.client.bash("pwd"), { type: "bash", command: "pwd", id: "req_1" }, data),
    ).resolves.toStrictEqual(data);
    await h.client.close();
  });

  test.each([
    ...[-2147483649, 0.5, 2147483648].map((exitCode) => ({
      command: "bash",
      data: { ...BASH, exitCode },
      call: async (c: OvoRpcClient) => c.bash("pwd"),
    })),
    ...Object.keys(STATS.tokens).flatMap((key) =>
      [-1, 0.5].map((value) => ({
        command: "get_session_stats",
        data: { ...STATS, tokens: { ...STATS.tokens, [key]: value } },
        call: async (c: OvoRpcClient) => c.getSessionStats(),
      })),
    ),
    {
      command: "get_session_stats",
      data: { ...STATS, contextUsage: { ...STATS.contextUsage, tokens: 0.5 } },
      call: async (c: OvoRpcClient) => c.getSessionStats(),
    },
    { command: "abort", data: null, call: async (c: OvoRpcClient) => c.abort() },
    { command: "cycle_model", data: undefined, call: async (c: OvoRpcClient) => c.cycleModel() },
    {
      command: "prompt",
      data: { disposition: "other" },
      call: async (c: OvoRpcClient) => c.prompt("test"),
    },
    {
      command: "get_tree",
      data: { leafId: null, tree: [{ entry: {}, children: [null] }] },
      call: async (c: OvoRpcClient) => c.getTree(),
    },
  ])("checks data presence and shape for $command", async ({ command, call, data }) => {
    const h = createHarness();
    const result = captureRejection(call(h.client));
    await h.readCommand();
    await h.sendJson(reply("req_1", command, data));
    await expect(result).resolves.toBe("Invalid RPC record");
  });

  test("accepts session event payloads from the pinned pi RPC scenarios", async () => {
    const h = createHarness();
    const events = rpc.cases.flatMap(({ expected }) =>
      expected.stdout.filter(({ type }) => type !== "response"),
    );
    const received: JsonSessionEvent[] = [];
    h.client.onEvent((event) => {
      received.push(event);
    });
    await h.sendRaw(events.map(encodeJsonl).join(""));
    expect(events.length).toBeGreaterThan(0);
    expect(received).toStrictEqual(events);
    await h.client.close();
  });

  test("validates long linear session trees without overflowing the call stack", async () => {
    const h = createHarness();
    const pending = h.client.getTree();
    await h.readCommand();
    const depth = 5000;
    const prefix = `[{"entry":{},"children":`.repeat(depth);
    const tree = `${prefix}[]${"}]".repeat(depth)}`;
    await h.sendRaw(
      `{"type":"response","id":"req_1","command":"get_tree","success":true,"data":{"leafId":null,"tree":${tree}}}\n`,
    );
    const data = await pending;
    expect(data.tree).toHaveLength(1);
    await h.client.close();
  });

  test("arms collection at prompt acceptance across all 16 record partitions", async () => {
    const events = [{ type: "agent_start" }, { type: "agent_settled", aborted: false }];
    const frames = [
      { type: "agent_end", messages: [], willRetry: false },
      { type: "agent_settled", aborted: true },
      reply("req_2", "prompt", { disposition: "started" }),
      ...events,
    ];
    await Promise.all(
      Array.from({ length: 16 }, async (_, mask) => {
        const h = createHarness();
        await roundTrip(
          h,
          h.client.prompt("A"),
          { type: "prompt", message: "A", id: "req_1" },
          { disposition: "started" },
        );
        const result = h.client.promptAndWait("B");
        await h.readCommand();
        for (const chunk of partition(frames, mask)) {
          // oxlint-disable-next-line no-await-in-loop -- preserve wire order across chunk boundaries
          await h.sendRaw(chunk);
        }
        await expect(result).resolves.toStrictEqual(events);
        await h.client.close();
      }),
    );
  });

  test("prompt acceptance neither shortens nor restarts the 60 second deadline", async () => {
    vi.useFakeTimers();
    const h = createHarness();
    const result = captureRejection(h.client.promptAndWait("test"));
    await h.readCommand();
    await vi.advanceTimersByTimeAsync(59_999);
    await expect(Promise.race([result, Promise.resolve("pending")])).resolves.toBe("pending");
    await h.sendJson(reply("req_1", "prompt", { disposition: "started" }));
    await vi.advanceTimersByTimeAsync(1);
    await expect(Promise.race([result, Promise.resolve("pending")])).resolves.toBe(
      "Timeout collecting events",
    );
    expect(vi.getTimerCount()).toBe(0);
    await h.client.close();
  });

  test("promptAndWait applies its deadline even before acceptance and ignores a late reply", async () => {
    vi.useFakeTimers();
    const h = createHarness();
    const result = captureRejection(h.client.promptAndWait("test", undefined, 1));
    await h.readCommand();
    await vi.advanceTimersByTimeAsync(100);
    await expect(Promise.race([result, Promise.resolve("pending")])).resolves.toBe(
      "Timeout collecting events",
    );
    expect(vi.getTimerCount()).toBe(0);
    await h.sendJson(reply("req_1", "prompt", { disposition: "started" }));
    await roundTrip(h, h.client.abort(), { type: "abort", id: "req_2" });
    await h.client.close();
  });

  test.each([
    ["abort", ""],
    ["abort_retry", "Invalid RPC record"],
  ] as const)("matches both id and command on late replies: %s", async (command, expected) => {
    vi.useFakeTimers();
    const inbound = new TransformStream<Uint8Array, Uint8Array>();
    const writer = inbound.writable.getWriter();
    const client = new OvoRpcClient(inbound.readable, new WritableStream());
    const expired = Array.from({ length: 1025 }, async () => captureRejection(client.abort()));
    await vi.advanceTimersByTimeAsync(30_000);
    await Promise.all(expired);
    const next = captureRejection(client.abort());
    await vi.advanceTimersByTimeAsync(0);
    await writer.write(
      encoder.encode(
        encodeJsonl(reply("req_1", command)) + encodeJsonl(reply("req_1026", "abort")),
      ),
    );
    await expect(next).resolves.toBe(expected);
    await client.close();
  });

  test("preserves late-reply correlation through saturation and reopens a slot on reply", async () => {
    vi.useFakeTimers();
    const inbound = new TransformStream<Uint8Array, Uint8Array>();
    const writer = inbound.writable.getWriter();
    const write = vi.fn();
    const client = new OvoRpcClient(inbound.readable, new WritableStream({ write }));
    const pending = Array.from({ length: 2048 }, async () => captureRejection(client.abort()));
    await vi.advanceTimersByTimeAsync(30_000);
    expect(new Set(await Promise.all(pending))).toStrictEqual(
      new Set(["Timeout waiting for response to abort"]),
    );
    const refused = captureRejection(client.abort());
    await vi.advanceTimersByTimeAsync(0);
    await expect(Promise.race([refused, Promise.resolve("pending")])).resolves.toBe(
      "Too many outstanding RPC requests",
    );
    await writer.write(encoder.encode(encodeJsonl(reply("req_1", "abort"))));
    const next = client.abort();
    await vi.advanceTimersByTimeAsync(0);
    expect(write).toHaveBeenCalledTimes(2049);
    await writer.write(encoder.encode(encodeJsonl(reply("req_2049", "abort"))));
    await next;
    await client.close();
  });

  test("counts split event bytes across frames before retaining a 64 MiB collection", async () => {
    const h = createHarness();
    const result = captureRejection(h.client.collectEvents());
    const idle = h.client.waitForIdle();
    const event = (delta: string): string => encodeJsonl({ type: "bash_execution_update", delta });
    const frame = event("x".repeat(1024 * 1024 - event("").length));
    const half = frame.length / 2;
    await h.sendRaw(frame.slice(0, half));
    const boundary = frame.slice(half) + frame.slice(0, half);
    for (let i = 1; i < 64; i += 1) {
      // oxlint-disable-next-line no-await-in-loop -- keep one chunk in flight under backpressure
      await h.sendRaw(boundary);
    }
    await h.sendRaw(frame.slice(half));
    await h.sendJson({ type: "agent_settled", aborted: false });
    await expect(result).resolves.toBe("RPC event collection limit exceeded");
    await idle;
    await h.client.close();
  });

  test("bounds both event collectors and detaches on overflow", async () => {
    vi.useFakeTimers();
    const h = createHarness(128);
    const results = Promise.all([
      captureRejection(h.client.promptAndWait("test")),
      captureRejection(h.client.collectEvents()),
    ]);
    await h.readCommand();
    await h.sendJson(reply("req_1", "prompt", { disposition: "started" }));
    const settled = encodeJsonl({ type: "agent_settled", aborted: false });
    await h.sendRaw(encodeJsonl({ type: "agent_start" }).repeat(10_000) + settled);
    await expect(results).resolves.toStrictEqual([
      "RPC event collection limit exceeded",
      "RPC event collection limit exceeded",
    ]);
    expect(vi.getTimerCount()).toBe(0);
    const idle = h.client.waitForIdle();
    await h.sendRaw(settled);
    await idle;
    await h.client.close();
  });

  test("rejects invalid maxRecordBytes before locking streams", () => {
    const inbound = new TransformStream<Uint8Array, Uint8Array>();
    const outbound = new TransformStream<Uint8Array, Uint8Array>();
    expect(() => new OvoRpcClient(inbound.readable, outbound.writable, 0)).toThrow(RangeError);
    expect(() => new OvoRpcClient(inbound.readable, outbound.writable, -1)).toThrow(RangeError);
    expect(() => new OvoRpcClient(inbound.readable, outbound.writable, Number.NaN)).toThrow(
      RangeError,
    );
    expect(inbound.readable.locked).toBe(false);
    expect(outbound.writable.locked).toBe(false);
  });

  /// parity: RPC-EXT-UI
  test("routes_extension_ui_without_command_waiters", async () => {
    const h = createHarness();
    const uiRequests: Array<Record<string, unknown>> = [];
    const events: JsonSessionEvent[] = [];
    const unsubscribeEvents = h.client.onEvent((event) => events.push(event));
    let unsubscribeUi = (): void => undefined;
    unsubscribeUi = h.client.onExtensionUi(recordUntilEditorText(uiRequests, () => unsubscribeUi));

    const frames = [
      {
        type: "extension_ui_request",
        id: "u1",
        method: "select",
        title: "Pick",
        options: ["a", "b"],
        timeout: 1000,
      },
      {
        type: "extension_ui_request",
        id: "u2",
        method: "confirm",
        title: "Ok?",
        message: "Proceed",
      },
      {
        type: "extension_ui_request",
        id: "u3",
        method: "input",
        title: "Name",
        placeholder: "you",
        timeout: 500,
      },
      { type: "extension_ui_request", id: "u4", method: "editor", title: "Edit", prefill: "hello" },
      {
        type: "extension_ui_request",
        id: "u5",
        method: "notify",
        message: "Heads up",
        notifyType: "warning",
      },
      {
        type: "extension_ui_request",
        id: "u6",
        method: "setStatus",
        statusKey: "k",
        statusText: "v",
      },
      {
        type: "extension_ui_request",
        id: "u7",
        method: "setWidget",
        widgetKey: "w",
        widgetLines: ["l1"],
        widgetPlacement: "aboveEditor",
      },
      { type: "extension_ui_request", id: "u8", method: "setTitle", title: "Title" },
      { type: "extension_ui_request", id: "u9", method: "set_editor_text", text: "draft" },
      { type: "extension_ui_request", id: "u10", method: "setTitle", title: "After unsubscribe" },
    ];
    for (const frame of frames) {
      // oxlint-disable-next-line no-await-in-loop -- preserve wire order
      await h.sendJson(frame);
    }

    const statePromise = h.client.getState();
    await roundTrip(h, statePromise, { type: "get_state", id: "req_1" }, STATE);

    expect(uiRequests).toHaveLength(9);
    expect(uiRequests.map((req) => req["method"])).toStrictEqual([
      "select",
      "confirm",
      "input",
      "editor",
      "notify",
      "setStatus",
      "setWidget",
      "setTitle",
      "set_editor_text",
    ]);
    expect(events).toStrictEqual([]);

    // respondExtensionUi resolves on write with no server ack and no command id.
    const r1 = h.client.respondExtensionUi({ type: "extension_ui_response", id: "u1", value: "a" });
    await expect(h.readCommand()).resolves.toStrictEqual({
      type: "extension_ui_response",
      id: "u1",
      value: "a",
    });
    await r1;
    const r2 = h.client.respondExtensionUi({
      type: "extension_ui_response",
      id: "u2",
      confirmed: true,
    });
    await expect(h.readCommand()).resolves.toStrictEqual({
      type: "extension_ui_response",
      id: "u2",
      confirmed: true,
    });
    await r2;
    const r3 = h.client.respondExtensionUi({
      type: "extension_ui_response",
      id: "u3",
      cancelled: true,
    });
    await expect(h.readCommand()).resolves.toStrictEqual({
      type: "extension_ui_response",
      id: "u3",
      cancelled: true,
    });
    await r3;

    // Invalid response payloads reject locally without writing.
    await expect(
      h.client.respondExtensionUi({
        type: "extension_ui_response",
        id: "u1",
        cancelled: false,
      } as never),
    ).rejects.toThrow(TypeError);

    // UI frames never enter waitForIdle / collectEvents / promptAndWait.
    const collected = h.client.collectEvents();
    await h.sendJson({
      type: "extension_ui_request",
      id: "u11",
      method: "setTitle",
      title: "ignored",
    });
    await h.sendJson({ type: "agent_settled", aborted: false });
    await expect(collected).resolves.toStrictEqual([{ type: "agent_settled", aborted: false }]);

    unsubscribeEvents();
    await h.client.close();
    await expect(
      h.client.respondExtensionUi({ type: "extension_ui_response", id: "u1", value: "late" }),
    ).rejects.toThrow("RPC client closed");

    // Invalid extension_ui_request terminates the client with Invalid RPC record.
    const bad = createHarness();
    const pending = captureRejection(bad.client.getState());
    await bad.readCommand();
    await bad.sendJson({ type: "extension_ui_request", id: "bad", method: "unknown" });
    await expect(pending).resolves.toBe("Invalid RPC record");
    await bad.client.close();
  });

  test("prioritizes respondExtensionUi ahead of queued commands under backpressure", async () => {
    const g = gatedCommands();
    await vi.waitFor(() => expect(g.started).toHaveBeenCalledTimes(1));
    const uiReply = g.client.respondExtensionUi({
      type: "extension_ui_response",
      id: "u-prio",
      confirmed: true,
    });
    g.release();
    await uiReply;
    await vi.waitFor(() => expect(g.writes.length).toBeGreaterThanOrEqual(3));
    const parsed = g.writes.map((line) => JSON.parse(line) as Record<string, unknown>);
    expect(parsed[0]).toMatchObject({ type: "get_state" });
    expect(parsed[1]).toStrictEqual({
      type: "extension_ui_response",
      id: "u-prio",
      confirmed: true,
    });
    expect(parsed[2]).toMatchObject({ type: "set_session_name" });
    await g.client.close();
    await g.results;
  });

  test("rejects respondExtensionUi when write throws or rejects", async () => {
    const syncInbound = new TransformStream<Uint8Array, Uint8Array>();
    const syncWritable = new WritableStream<Uint8Array>({
      write() {
        throw new Error("boom write");
      },
    });
    const syncClient = new OvoRpcClient(syncInbound.readable, syncWritable);
    await expect(
      raceDeadline(
        syncClient.respondExtensionUi({
          type: "extension_ui_response",
          id: "u1",
          confirmed: true,
        }),
      ),
    ).rejects.toThrow("boom write");
    expect([syncInbound.readable.locked, syncWritable.locked]).toStrictEqual([false, false]);
    await syncClient.close();

    const asyncInbound = new TransformStream<Uint8Array, Uint8Array>();
    const asyncWritable = new WritableStream<Uint8Array>({
      async write() {
        await Promise.resolve();
        throw new Error("async boom");
      },
    });
    const asyncClient = new OvoRpcClient(asyncInbound.readable, asyncWritable);
    await expect(
      raceDeadline(
        asyncClient.respondExtensionUi({
          type: "extension_ui_response",
          id: "u2",
          value: "x",
        }),
      ),
    ).rejects.toThrow("async boom");
    expect([asyncInbound.readable.locked, asyncWritable.locked]).toStrictEqual([false, false]);
    await asyncClient.close();
  });

  test.each(terminalCases)(
    "rejects in-flight and queued respondExtensionUi despite blocked I/O: $cause",
    async ({ cause, reason }) => {
      vi.useFakeTimers();
      const { client, write, readable, writable, terminate } = blockedTransport(cause, true);
      const inFlight = captureRejection(
        client.respondExtensionUi({
          type: "extension_ui_response",
          id: "u1",
          value: "first",
        }),
      );
      const queued = captureRejection(
        client.respondExtensionUi({
          type: "extension_ui_response",
          id: "u2",
          confirmed: true,
        }),
      );
      await vi.advanceTimersByTimeAsync(0);
      expect(write).toHaveBeenCalledTimes(1);
      terminate();
      await vi.advanceTimersByTimeAsync(100);
      expect(vi.getTimerCount()).toBe(0);
      expect([readable.locked, writable.locked]).toStrictEqual([false, false]);
      await expect(Promise.all([inFlight, queued])).resolves.toStrictEqual([reason, reason]);
      await client.close();
    },
  );
});
