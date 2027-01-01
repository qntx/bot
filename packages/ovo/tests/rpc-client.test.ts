import { afterEach, describe, expect, test, vi } from "vite-plus/test";

import {
  JsonlDecoder,
  JsonlError,
  JsonlLimitError,
  OvoRpcClient,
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
});
