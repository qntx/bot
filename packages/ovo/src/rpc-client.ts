// Ported from earendil-works/pi packages/coding-agent/src/modes/rpc/rpc-client.ts (MIT).
/**
 * Platform-neutral Web Streams RPC client for ovo.
 *
 * Drives the 33 camelCase RPC commands over caller-supplied `ReadableStream` / `WritableStream`
 * byte streams using `JsonlDecoder`, with strict envelope validation, writable backpressure
 * serialization, per-command timeouts, and clean lock/timer release on EOF, `close()`, or any
 * terminal fault.
 */

import { JsonlDecoder, encodeJsonl } from "./jsonl.ts";
import type {
  AgentMessage,
  BashResult,
  CompactionResult,
  ForkMessage,
  ImageContent,
  JsonSessionEvent,
  Model,
  ModelThinkingLevel,
  PromptDisposition,
  QueueMode,
  QueuedInputDisposition,
  RpcCommand,
  RpcImageAttachment,
  RpcResponse,
  RpcSessionState,
  RpcSlashCommand,
  SessionStats,
  StreamingBehavior,
} from "./protocol.gen.ts";

/** Listener invoked for each non-response session event record. */
export type RpcEventListener = (event: JsonSessionEvent) => void;

type RpcData<K extends RpcCommand["type"]> =
  Extract<RpcResponse, { command: K; success: true }> extends { data: infer D } ? D : undefined;

const DEFAULT_COMMAND_TIMEOUT_MS = 30_000;
const DEFAULT_WAIT_TIMEOUT_MS = 60_000;
const MAX_TIMED_OUT_IDS = 1024;
const textEncoder = new TextEncoder();

type PendingRequest = {
  command: string;
  timer: ReturnType<typeof setTimeout>;
  resolve: (data: unknown) => void;
  reject: (error: Error) => void;
};

type Waiter = {
  timer: ReturnType<typeof setTimeout>;
  unsubscribe: () => void;
  reject: (error: Error) => void;
};

type ParsedEnvelope = {
  kind: "event" | "response";
  id: string;
  command: string;
  success: boolean;
  error: string;
  data: unknown;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function toError(value: unknown): Error {
  return value instanceof Error ? value : new Error(String(value));
}

function parseEnvelope(raw: unknown): ParsedEnvelope {
  if (!isRecord(raw) || typeof raw["type"] !== "string") {
    throw new TypeError("Invalid RPC record");
  }
  if (raw["type"] !== "response") {
    return {
      kind: "event",
      id: "",
      command: raw["type"],
      success: true,
      error: "",
      data: raw,
    };
  }
  const { id, command, success, error, data } = raw;
  if (typeof id !== "string" || typeof command !== "string" || typeof success !== "boolean") {
    throw new TypeError("Invalid RPC record");
  }
  if (!success) {
    if (typeof error !== "string") {
      throw new TypeError("Invalid RPC record");
    }
    return { kind: "response", id, command, success: false, error, data: undefined };
  }
  return { kind: "response", id, command, success: true, error: "", data };
}

function toAttachments(images: ReadonlyArray<ImageContent>): RpcImageAttachment[] {
  return images.map((image) => ({ type: "image", ...image }));
}

function noop(): void {
  // No-op cancel callback for an already-closed waiter.
}

async function observe(promise: Promise<unknown>): Promise<void> {
  try {
    await promise;
  } catch (error) {
    // Callers observe the rejection directly when awaiting the returned promise.
    if (error === undefined) {
      noop();
    }
  }
}

async function ignoreStreamError(operation: Promise<void>): Promise<void> {
  try {
    await operation;
  } catch (error) {
    // Stream cancel/close/abort may reject when the peer already errored.
    if (error === undefined) {
      noop();
    }
  }
}

/** Platform-neutral Web Streams client for the ovo RPC protocol. */
export class OvoRpcClient {
  readonly #decoder: JsonlDecoder;
  readonly #reader: ReadableStreamDefaultReader<Uint8Array>;
  readonly #writer: WritableStreamDefaultWriter<Uint8Array>;
  readonly #pending = new Map<string, PendingRequest>();
  readonly #timedOutIds = new Set<string>();
  readonly #waiters = new Set<Waiter>();
  readonly #eventListeners: RpcEventListener[] = [];
  readonly #readDone: Promise<void>;
  #requestId = 0;
  #writeChain: Promise<void> = Promise.resolve();
  #closed = false;
  #terminalError: Error | undefined;
  #readerReleased = false;
  #writerReleased = false;
  #terminatePromise: Promise<void> | undefined;

  constructor(
    readable: ReadableStream<Uint8Array>,
    writable: WritableStream<Uint8Array>,
    maxRecordBytes?: number,
  ) {
    // Validate maxRecordBytes before locking either stream.
    this.#decoder = new JsonlDecoder(maxRecordBytes);
    this.#reader = readable.getReader();
    this.#writer = writable.getWriter();
    this.#readDone = this.#readLoop();
  }

  /** Subscribe to session events emitted between or during commands. */
  onEvent(listener: RpcEventListener): () => void {
    this.#eventListeners.push(listener);
    return () => {
      const index = this.#eventListeners.indexOf(listener);
      if (index !== -1) {
        this.#eventListeners.splice(index, 1);
      }
    };
  }

  /** Close the client, reject in-flight waiters, clear timers, and release both stream locks. */
  async close(): Promise<void> {
    await this.#terminate(new Error("RPC client closed"), true);
    await this.#readDone;
  }

  /** Send a prompt to the agent and return its acceptance disposition. */
  async prompt(
    message: string,
    images?: ReadonlyArray<ImageContent>,
    streamingBehavior?: StreamingBehavior,
  ): Promise<PromptDisposition> {
    const command: Extract<RpcCommand, { type: "prompt" }> = {
      type: "prompt",
      message,
      ...(images === undefined ? {} : { images: toAttachments(images) }),
      ...(streamingBehavior === undefined ? {} : { streamingBehavior }),
    };
    const data = await this.#send(command);
    return data.disposition;
  }

  /** Queue a steering message to interrupt the agent mid-run. */
  async steer(
    message: string,
    images?: ReadonlyArray<ImageContent>,
  ): Promise<QueuedInputDisposition> {
    const command: Extract<RpcCommand, { type: "steer" }> = {
      type: "steer",
      message,
      ...(images === undefined ? {} : { images: toAttachments(images) }),
    };
    const data = await this.#send(command);
    return data.disposition;
  }

  /** Queue a follow-up message to run after the current agent turn finishes. */
  async followUp(
    message: string,
    images?: ReadonlyArray<ImageContent>,
  ): Promise<QueuedInputDisposition> {
    const command: Extract<RpcCommand, { type: "follow_up" }> = {
      type: "follow_up",
      message,
      ...(images === undefined ? {} : { images: toAttachments(images) }),
    };
    const data = await this.#send(command);
    return data.disposition;
  }

  /** Abort the active agent run. */
  async abort(): Promise<void> {
    await this.#send({ type: "abort" });
  }

  /** Clear queued steering and follow-up messages and return their text copies. */
  async clearQueue(): Promise<RpcData<"clear_queue">> {
    return this.#send({ type: "clear_queue" });
  }

  /** Start a new session, optionally recording a parent session path. */
  async newSession(parentSession?: string): Promise<RpcData<"new_session">> {
    const command: Extract<RpcCommand, { type: "new_session" }> = {
      type: "new_session",
      ...(parentSession === undefined ? {} : { parentSession }),
    };
    return this.#send(command);
  }

  /** Return the current RPC session state snapshot. */
  async getState(): Promise<RpcSessionState> {
    return this.#send({ type: "get_state" });
  }

  /** Select a model by provider and model id. */
  async setModel(provider: string, modelId: string): Promise<Model> {
    return this.#send({ type: "set_model", provider, modelId });
  }

  /** Cycle to the next available or scoped model. */
  async cycleModel(): Promise<RpcData<"cycle_model">> {
    return this.#send({ type: "cycle_model" });
  }

  /** Return available models for the current session. */
  async getAvailableModels(): Promise<Model[]> {
    const data = await this.#send({ type: "get_available_models" });
    return data.models;
  }

  /** Set the active thinking level. */
  async setThinkingLevel(level: ModelThinkingLevel): Promise<void> {
    await this.#send({ type: "set_thinking_level", level });
  }

  /** Cycle to the next thinking level supported by the active model. */
  async cycleThinkingLevel(): Promise<RpcData<"cycle_thinking_level">> {
    return this.#send({ type: "cycle_thinking_level" });
  }

  /** Return thinking levels available for the current model. */
  async getAvailableThinkingLevels(): Promise<ModelThinkingLevel[]> {
    const data = await this.#send({ type: "get_available_thinking_levels" });
    return data.levels;
  }

  /** Set steering queue delivery mode. */
  async setSteeringMode(mode: QueueMode): Promise<void> {
    await this.#send({ type: "set_steering_mode", mode });
  }

  /** Set follow-up queue delivery mode. */
  async setFollowUpMode(mode: QueueMode): Promise<void> {
    await this.#send({ type: "set_follow_up_mode", mode });
  }

  /** Manually compact session context. */
  async compact(customInstructions?: string): Promise<CompactionResult> {
    const command: Extract<RpcCommand, { type: "compact" }> = {
      type: "compact",
      ...(customInstructions === undefined ? {} : { customInstructions }),
    };
    return this.#send(command);
  }

  /** Enable or disable automatic context compaction. */
  async setAutoCompaction(enabled: boolean): Promise<void> {
    await this.#send({ type: "set_auto_compaction", enabled });
  }

  /** Enable or disable automatic retries. */
  async setAutoRetry(enabled: boolean): Promise<void> {
    await this.#send({ type: "set_auto_retry", enabled });
  }

  /** Abort an in-progress automatic retry wait. */
  async abortRetry(): Promise<void> {
    await this.#send({ type: "abort_retry" });
  }

  /** Execute a bash command in the session working directory. */
  async bash(command: string, excludeFromContext?: boolean): Promise<BashResult> {
    const payload: Extract<RpcCommand, { type: "bash" }> = {
      type: "bash",
      command,
      ...(excludeFromContext === undefined ? {} : { excludeFromContext }),
    };
    return this.#send(payload);
  }

  /** Abort an active user bash execution. */
  async abortBash(): Promise<void> {
    await this.#send({ type: "abort_bash" });
  }

  /** Return message counts, token totals, cost, and context usage. */
  async getSessionStats(): Promise<SessionStats> {
    return this.#send({ type: "get_session_stats" });
  }

  /** Export the session transcript to HTML. */
  async exportHtml(outputPath?: string): Promise<RpcData<"export_html">> {
    const command: Extract<RpcCommand, { type: "export_html" }> = {
      type: "export_html",
      ...(outputPath === undefined ? {} : { outputPath }),
    };
    return this.#send(command);
  }

  /** Switch to a different session file. */
  async switchSession(sessionPath: string): Promise<RpcData<"switch_session">> {
    return this.#send({ type: "switch_session", sessionPath });
  }

  /** Fork the session before the specified entry id. */
  async fork(entryId: string): Promise<RpcData<"fork">> {
    return this.#send({ type: "fork", entryId });
  }

  /** Clone the current active branch into a new session. */
  async clone(): Promise<RpcData<"clone">> {
    return this.#send({ type: "clone" });
  }

  /** Return user messages eligible for forking. */
  async getForkMessages(): Promise<ForkMessage[]> {
    const data = await this.#send({ type: "get_fork_messages" });
    return data.messages;
  }

  /** Return session entries in append order, optionally only after `since`. */
  async getEntries(since?: string): Promise<RpcData<"get_entries">> {
    const command: Extract<RpcCommand, { type: "get_entries" }> = {
      type: "get_entries",
      ...(since === undefined ? {} : { since }),
    };
    return this.#send(command);
  }

  /** Return the session entry tree and active leaf id. */
  async getTree(): Promise<RpcData<"get_tree">> {
    return this.#send({ type: "get_tree" });
  }

  /** Return text of the last assistant message, or `null` if none exists. */
  async getLastAssistantText(): Promise<RpcData<"get_last_assistant_text">["text"]> {
    const data = await this.#send({ type: "get_last_assistant_text" });
    return data.text;
  }

  /** Set the session display name. */
  async setSessionName(name: string): Promise<void> {
    await this.#send({ type: "set_session_name", name });
  }

  /** Return all messages in the active session context. */
  async getMessages(): Promise<AgentMessage[]> {
    const data = await this.#send({ type: "get_messages" });
    return data.messages;
  }

  /** Return available slash commands (extension, prompt template, and skill commands). */
  async getCommands(): Promise<RpcSlashCommand[]> {
    const data = await this.#send({ type: "get_commands" });
    return data.commands;
  }

  /** Wait until `agent_settled` arrives (never settles early on `agent_end`). */
  async waitForIdle(timeoutMs: number = DEFAULT_WAIT_TIMEOUT_MS): Promise<void> {
    const { promise } = this.#createWaiter<undefined>(
      timeoutMs,
      "Timeout waiting for agent to become idle",
      (event, done) => {
        if (event.type === "agent_settled") {
          done(undefined);
        }
      },
    );
    await promise;
  }

  /** Collect session events until `agent_settled` arrives. */
  async collectEvents(timeoutMs: number = DEFAULT_WAIT_TIMEOUT_MS): Promise<JsonSessionEvent[]> {
    const events: JsonSessionEvent[] = [];
    const { promise } = this.#createWaiter<JsonSessionEvent[]>(
      timeoutMs,
      "Timeout collecting events",
      (event, done) => {
        events.push(event);
        if (event.type === "agent_settled") {
          done(events);
        }
      },
    );
    return promise;
  }

  /** Send a prompt and collect all events through `agent_settled`. */
  async promptAndWait(
    message: string,
    images?: ReadonlyArray<ImageContent>,
    timeoutMs: number = DEFAULT_WAIT_TIMEOUT_MS,
  ): Promise<JsonSessionEvent[]> {
    const events: JsonSessionEvent[] = [];
    const collector = this.#createWaiter<JsonSessionEvent[]>(
      timeoutMs,
      "Timeout collecting events",
      (event, done) => {
        events.push(event);
        if (event.type === "agent_settled") {
          done(events);
        }
      },
    );
    // Keep the collector promise observed if prompt() rejects before awaiting it.
    void observe(collector.promise);
    try {
      await this.prompt(message, images);
    } catch (error) {
      collector.cancel();
      throw error;
    }
    return collector.promise;
  }

  #createWaiter<T>(
    timeoutMs: number,
    timeoutMessage: string,
    onEvent: (event: JsonSessionEvent, resolve: (value: T) => void) => void,
  ): { promise: Promise<T>; cancel: () => void } {
    if (this.#closed) {
      return {
        promise: Promise.reject(this.#terminalError ?? new Error("RPC client closed")),
        cancel: noop,
      };
    }
    let cancel = noop;
    const promise = new Promise<T>((resolve, reject) => {
      let finished = false;
      const finish = (cb: () => void): void => {
        if (finished) {
          return;
        }
        finished = true;
        cancel();
        cb();
      };
      const timer = setTimeout(() => {
        finish(() => reject(new Error(timeoutMessage)));
      }, timeoutMs);
      const unsubscribe = this.onEvent((event) => {
        onEvent(event, (value) => finish(() => resolve(value)));
      });
      const waiter: Waiter = {
        timer,
        unsubscribe,
        reject: (error) => finish(() => reject(error)),
      };
      this.#waiters.add(waiter);
      cancel = () => {
        clearTimeout(timer);
        unsubscribe();
        this.#waiters.delete(waiter);
      };
    });
    return { promise, cancel };
  }

  async #readLoop(): Promise<void> {
    let readError: Error | undefined;
    try {
      while (!this.#closed) {
        // oxlint-disable-next-line no-await-in-loop -- stream reads are strictly sequential
        const result = await this.#reader.read();
        if (result.done) {
          break;
        }
        for (const record of this.#decoder.push(result.value)) {
          this.#handleRecord(record);
        }
      }
      if (!this.#closed) {
        for (const record of this.#decoder.end()) {
          this.#handleRecord(record);
        }
      }
    } catch (error) {
      readError = toError(error);
    }
    if (!this.#closed) {
      await this.#terminate(readError ?? new Error("RPC stream ended"), false);
    }
  }

  #handleRecord(raw: unknown): void {
    const envelope = parseEnvelope(raw);
    if (envelope.kind === "event") {
      // oxlint-disable-next-line no-unsafe-type-assertion -- envelope validated as event record
      const event = envelope.data as JsonSessionEvent;
      const snapshot = [...this.#eventListeners];
      for (const listener of snapshot) {
        listener(event);
      }
      return;
    }
    if (this.#timedOutIds.has(envelope.id)) {
      this.#timedOutIds.delete(envelope.id);
      return;
    }
    const pending = this.#pending.get(envelope.id);
    if (pending === undefined || pending.command !== envelope.command) {
      throw new Error("Invalid RPC record");
    }
    this.#pending.delete(envelope.id);
    clearTimeout(pending.timer);
    if (envelope.success) {
      pending.resolve(envelope.data);
    } else {
      pending.reject(new Error(envelope.error));
    }
  }

  #rememberTimedOut(id: string): void {
    if (this.#timedOutIds.size >= MAX_TIMED_OUT_IDS) {
      const oldest = this.#timedOutIds.values().next().value;
      if (oldest !== undefined) {
        this.#timedOutIds.delete(oldest);
      }
    }
    this.#timedOutIds.add(id);
  }

  async #enqueueWrite(payload: Uint8Array): Promise<void> {
    const previous = this.#writeChain;
    const next = (async () => {
      await previous;
      if (this.#closed) {
        return;
      }
      try {
        await this.#writer.ready;
        if (this.#closed) {
          return;
        }
        await this.#writer.write(payload);
      } catch (error) {
        if (!this.#closed) {
          await this.#terminate(toError(error), false);
        }
      }
    })();
    this.#writeChain = next;
    await next;
  }

  async #send<K extends RpcCommand["type"]>(
    command: Extract<RpcCommand, { type: K }>,
  ): Promise<RpcData<K>> {
    if (this.#closed) {
      throw this.#terminalError ?? new Error("RPC client closed");
    }
    const id = `req_${++this.#requestId}`;
    const payload = textEncoder.encode(encodeJsonl({ ...command, id }));
    const data = await new Promise<unknown>((resolve, reject) => {
      const timer = setTimeout(() => {
        if (!this.#pending.delete(id)) {
          return;
        }
        this.#rememberTimedOut(id);
        reject(new Error(`Timeout waiting for response to ${command.type}`));
      }, DEFAULT_COMMAND_TIMEOUT_MS);
      this.#pending.set(id, { command: command.type, timer, resolve, reject });
      void this.#enqueueWrite(payload);
    });
    // oxlint-disable-next-line no-unsafe-type-assertion -- response envelope validated and correlated by id and command
    return data as RpcData<K>;
  }

  #releaseReader(): void {
    if (!this.#readerReleased) {
      this.#readerReleased = true;
      this.#reader.releaseLock();
    }
  }

  #releaseWriter(): void {
    if (!this.#writerReleased) {
      this.#writerReleased = true;
      this.#writer.releaseLock();
    }
  }

  async #terminate(error: Error, closeWriter: boolean): Promise<void> {
    if (this.#terminatePromise !== undefined) {
      await this.#terminatePromise;
      return;
    }
    this.#closed = true;
    this.#terminalError = error;

    const cleanup = async (): Promise<void> => {
      if (!this.#readerReleased) {
        await ignoreStreamError(this.#reader.cancel(error));
        this.#releaseReader();
      }
      if (!this.#writerReleased) {
        await ignoreStreamError(closeWriter ? this.#writer.close() : this.#writer.abort(error));
        this.#releaseWriter();
      }
      for (const pending of this.#pending.values()) {
        clearTimeout(pending.timer);
        pending.reject(error);
      }
      this.#pending.clear();
      this.#timedOutIds.clear();
      for (const waiter of this.#waiters) {
        waiter.reject(error);
      }
      this.#waiters.clear();
    };

    this.#terminatePromise = cleanup();
    await this.#terminatePromise;
  }
}
