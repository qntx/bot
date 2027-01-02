// Ported from earendil-works/pi packages/coding-agent/src/modes/rpc/rpc-client.ts (MIT).
/**
 * Platform-neutral Web Streams RPC client for ovo.
 *
 * Drives the 33 camelCase RPC commands over caller-supplied `ReadableStream` / `WritableStream`
 * byte streams using `JsonlDecoder`, with strict envelope validation, writable backpressure
 * serialization, per-command timeouts, and clean lock/timer release on EOF, `close()`, or any
 * terminal fault.
 */

import { JsonlDecoder, JsonlError, encodeJsonl } from "./jsonl.ts";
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
  RpcExtensionUiRequest,
  RpcExtensionUiResponse,
  RpcImageAttachment,
  RpcSessionState,
  RpcSlashCommand,
  SessionStats,
  StreamingBehavior,
} from "./protocol.gen.ts";
import { isEnvelope, isExtensionUiResponse, responseData } from "./rpc-record.ts";
import type { RpcData } from "./rpc-record.ts";

/** Listener invoked for each non-response session event record. */
export type RpcEventListener = (event: JsonSessionEvent) => void;

/** Listener invoked for each `extension_ui_request` record. */
export type RpcExtensionUiListener = (request: RpcExtensionUiRequest) => void;

const DEFAULT_COMMAND_TIMEOUT_MS = 30_000;
const DEFAULT_WAIT_TIMEOUT_MS = 60_000;
const WRITE_CHECK_MS = 100;
const MAX_OUTSTANDING = 2048;
const MAX_EVENTS = 10_000;
const MAX_EVENT_BYTES = 64 * 1024 * 1024;
const textEncoder = new TextEncoder();

type Command = RpcCommand["type"];
type Frame<K extends Command> = { id: string; command: K; bytes: Uint8Array };
type Prompt = Extract<RpcCommand, { type: "prompt" }>;
type Request = {
  command: Command;
  accept: (data: unknown) => void;
  reject: (error: Error) => void;
};
type Waiter = {
  receive: (event: JsonSessionEvent, bytes: number) => void;
  reject: (error: Error) => void;
};

/** A dispatched command may still take effect. Do not retry it blindly. */
export class RpcTimeoutError extends Error {
  readonly outcome: "not_sent" | "unknown";

  constructor(message: string, outcome: "not_sent" | "unknown") {
    super(message);
    this.name = "RpcTimeoutError";
    this.outcome = outcome;
  }
}

function transportError(value: unknown): Error {
  return value instanceof Error ? value : new Error("RPC stream failed");
}

function toAttachments(images: ReadonlyArray<ImageContent>): RpcImageAttachment[] {
  return images.map((image) => ({ type: "image", ...image }));
}

function promptCommand(
  message: string,
  images?: ReadonlyArray<ImageContent>,
  streamingBehavior?: StreamingBehavior,
): Prompt {
  return {
    type: "prompt",
    message,
    ...(images === undefined ? {} : { images: toAttachments(images) }),
    ...(streamingBehavior === undefined ? {} : { streamingBehavior }),
  };
}

/** Platform-neutral Web Streams client for the ovo RPC protocol. */
export class OvoRpcClient {
  readonly #reader: ReadableStreamDefaultReader<Uint8Array>;
  readonly #readDone: Promise<void>;
  readonly #writer: WritableStreamDefaultWriter<Uint8Array>;
  readonly #queued = new Map<string, { request: Request; bytes: Uint8Array }>();
  readonly #uiResponses: Array<{
    bytes: Uint8Array;
    resolve: () => void;
    reject: (error: Error) => void;
  }> = [];
  // A command tag alone is a tombstone: never retain a timed-out caller or its payload.
  readonly #dispatched = new Map<string, Request | Command>();
  readonly #waiters = new Set<Waiter>();
  readonly #eventListeners: RpcEventListener[] = [];
  readonly #extensionUiListeners: RpcExtensionUiListener[] = [];
  #requestId = 0;
  #writing = false;
  #watchedReady: Promise<void> | undefined;
  #writeCheck: ReturnType<typeof setTimeout> | undefined;
  #terminalError: Error | undefined;

  constructor(
    readable: ReadableStream<Uint8Array>,
    writable: WritableStream<Uint8Array>,
    maxRecordBytes?: number,
  ) {
    const decoder = new JsonlDecoder(maxRecordBytes);
    this.#reader = readable.getReader();
    try {
      this.#writer = writable.getWriter();
    } catch (error) {
      this.#reader.releaseLock();
      throw error;
    }
    void this.#watchWriter(this.#writer.closed);
    this.#readDone = this.#readLoop(decoder);
  }

  /** Subscribe to session events emitted between or during commands. */
  onEvent(listener: RpcEventListener): () => void {
    if (this.#terminalError) {
      throw this.#terminalError;
    }
    this.#eventListeners.push(listener);
    return () => {
      const index = this.#eventListeners.indexOf(listener);
      if (index !== -1) {
        this.#eventListeners.splice(index, 1);
      }
    };
  }

  /** Subscribe to extension UI requests emitted during startup, service, or replacement. */
  onExtensionUi(listener: RpcExtensionUiListener): () => void {
    if (this.#terminalError) {
      throw this.#terminalError;
    }
    this.#extensionUiListeners.push(listener);
    return () => {
      const index = this.#extensionUiListeners.indexOf(listener);
      if (index !== -1) {
        this.#extensionUiListeners.splice(index, 1);
      }
    };
  }

  /** Send an `extension_ui_response` without creating a command waiter or expecting an ack. */
  async respondExtensionUi(response: RpcExtensionUiResponse): Promise<void> {
    if (this.#terminalError) {
      throw this.#terminalError;
    }
    if (!isExtensionUiResponse(response)) {
      throw new TypeError("Invalid extension UI response");
    }
    if (this.#uiResponses.length >= MAX_OUTSTANDING) {
      throw new RangeError("Too many outstanding extension UI responses");
    }
    const bytes = textEncoder.encode(encodeJsonl(response));
    return new Promise((resolve, reject) => {
      this.#uiResponses.push({ bytes, resolve, reject });
      if (!this.#writing) {
        void this.#drain();
      }
    });
  }

  /** Close the client, reject in-flight waiters, clear timers, and release both stream locks. */
  async close(): Promise<void> {
    this.#terminate(new Error("RPC client closed"), true);
    await this.#readDone;
  }

  /** Send a prompt to the agent and return its acceptance disposition. */
  async prompt(
    message: string,
    images?: ReadonlyArray<ImageContent>,
    streamingBehavior?: StreamingBehavior,
  ): Promise<PromptDisposition> {
    const data = await this.#send(promptCommand(message, images, streamingBehavior));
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
    await this.#wait(timeoutMs, "idle");
  }

  /** Collect up to 10,000 events or 64 MiB through `agent_settled`. */
  async collectEvents(timeoutMs: number = DEFAULT_WAIT_TIMEOUT_MS): Promise<JsonSessionEvent[]> {
    return this.#wait(timeoutMs, "collect");
  }

  /** Collect through settlement under one deadline, or return [] immediately for handled input. */
  async promptAndWait(
    message: string,
    images?: ReadonlyArray<ImageContent>,
    timeoutMs: number = DEFAULT_WAIT_TIMEOUT_MS,
  ): Promise<JsonSessionEvent[]> {
    return this.#wait(timeoutMs, promptCommand(message, images));
  }

  async #wait(timeoutMs: number, mode: "idle" | "collect" | Prompt): Promise<JsonSessionEvent[]> {
    return new Promise((resolve, reject) => {
      if (this.#terminalError) {
        throw this.#terminalError;
      }
      const collect = mode !== "idle";
      const frame = typeof mode === "string" ? undefined : this.#prepare(mode);
      const events: JsonSessionEvent[] = [];
      let remaining = MAX_EVENT_BYTES;
      const timer = setTimeout(() => {
        const message = collect
          ? "Timeout collecting events"
          : "Timeout waiting for agent to become idle";
        waiter.reject(frame ? this.#expire(frame, message) : new Error(message));
      }, timeoutMs);
      const cleanup = (): void => {
        clearTimeout(timer);
        this.#waiters.delete(waiter);
      };
      const waiter: Waiter = {
        reject: (error) => {
          cleanup();
          reject(error);
        },
        receive: (event, bytes) => {
          if (collect) {
            if (events.length >= MAX_EVENTS || bytes > remaining) {
              waiter.reject(new RangeError("RPC event collection limit exceeded"));
              return;
            }
            remaining -= bytes;
            events.push(event);
          }
          if (event.type === "agent_settled") {
            cleanup();
            resolve(events);
          }
        },
      };
      // The response and the new run's first events can share a single read.
      const arm = (data?: RpcData<"prompt">): void => {
        if (data?.disposition === "handled") {
          cleanup();
          resolve([]);
          return;
        }
        this.#waiters.add(waiter);
      };
      if (frame) {
        this.#enqueue(frame, arm, waiter.reject);
      } else {
        arm();
      }
    });
  }

  async #watchWriter(signal: Promise<void>): Promise<void> {
    try {
      await signal;
    } catch (error) {
      this.#terminate(transportError(error));
    }
  }

  async #readLoop(decoder: JsonlDecoder): Promise<void> {
    let bytes = 0;
    try {
      while (!this.#terminalError) {
        // oxlint-disable-next-line no-await-in-loop -- stream reads are strictly sequential
        const result = await this.#reader.read();
        if (this.#terminalError !== undefined) {
          return;
        }
        if (result.done) {
          for (const record of decoder.end()) {
            this.#handleRecord(record, bytes);
          }
          this.#terminate(new Error("RPC stream ended"));
          return;
        }
        // Feed one frame at a time so close, faults and budgets apply in wire order
        // even if a single source chunk contains the entire transcript.
        const chunk = result.value;
        let start = 0;
        while (start < chunk.length && this.#terminalError === undefined) {
          const lf = chunk.indexOf(10, start);
          const end = lf === -1 ? chunk.length : lf + 1;
          bytes += end - start;
          for (const record of decoder.push(chunk.subarray(start, end))) {
            this.#handleRecord(record, bytes);
          }
          if (lf !== -1) {
            bytes = 0;
          }
          start = end;
        }
      }
    } catch (error) {
      this.#terminate(
        error instanceof JsonlError ? new JsonlError("[redacted]") : transportError(error),
      );
    }
  }

  #handleRecord(raw: unknown, bytes: number): void {
    if (!isEnvelope(raw)) {
      throw new TypeError("Invalid RPC record");
    }
    if (raw.type === "extension_ui_request") {
      const snapshot = [...this.#extensionUiListeners];
      for (const listener of snapshot) {
        if (this.#terminalError) {
          break;
        }
        listener(raw);
      }
      return;
    }
    if (raw.type !== "response") {
      for (const waiter of this.#waiters) {
        waiter.receive(raw, bytes);
      }
      const snapshot = [...this.#eventListeners];
      for (const listener of snapshot) {
        if (this.#terminalError) {
          break;
        }
        listener(raw);
      }
      return;
    }
    const request = this.#dispatched.get(raw.id);
    if (
      request === undefined ||
      (typeof request === "string" ? request : request.command) !== raw.command
    ) {
      throw new TypeError("Invalid RPC record");
    }
    if (typeof request === "string") {
      if (raw.success) {
        responseData(request, raw.data);
      }
    } else if (raw.success) {
      request.accept(raw.data);
    } else {
      request.reject(new Error(raw.error));
    }
    this.#dispatched.delete(raw.id);
  }

  #prepare<K extends Command>(command: RpcCommand & { type: K }): Frame<K> {
    if (this.#terminalError) {
      throw this.#terminalError;
    }
    if (this.#queued.size + this.#dispatched.size >= MAX_OUTSTANDING) {
      throw new RangeError("Too many outstanding RPC requests");
    }
    const id = `req_${++this.#requestId}`;
    return {
      id,
      command: command.type,
      bytes: textEncoder.encode(encodeJsonl({ ...command, id })),
    };
  }

  async #send<K extends Command>(command: RpcCommand & { type: K }): Promise<RpcData<K>> {
    return new Promise((resolve, reject) => {
      const frame = this.#prepare<K>(command);
      const timer = setTimeout(() => {
        reject(this.#expire(frame, `Timeout waiting for response to ${frame.command}`));
      }, DEFAULT_COMMAND_TIMEOUT_MS);
      this.#enqueue(
        frame,
        (data) => {
          clearTimeout(timer);
          resolve(data);
        },
        (error) => {
          clearTimeout(timer);
          reject(error);
        },
      );
    });
  }

  #expire({ id, command }: Frame<Command>, message: string): RpcTimeoutError {
    if (this.#queued.delete(id)) {
      return new RpcTimeoutError(message, "not_sent");
    }
    if (this.#dispatched.has(id)) {
      this.#dispatched.set(id, command);
    }
    return new RpcTimeoutError(message, "unknown");
  }

  #enqueue<K extends Command>(
    { id, command, bytes }: Frame<K>,
    resolve: (data: RpcData<K>) => void,
    reject: (error: Error) => void,
  ): void {
    const request = {
      command,
      accept: (data: unknown) => resolve(responseData(command, data)),
      reject,
    };
    this.#queued.set(id, { request, bytes });
    if (!this.#writing) {
      void this.#drain();
    }
  }

  #monitorWrite(): void {
    // The sink can close the client synchronously from write().
    if (this.#terminalError) {
      return;
    }
    const { desiredSize } = this.#writer;
    if (desiredSize !== null && desiredSize > 0) {
      // With spare capacity, failure replaces an already fulfilled ready promise
      // while write and closed can stay pending. Only sample during this write.
      this.#writeCheck = setTimeout(() => this.#monitorWrite(), WRITE_CHECK_MS);
      return;
    }
    // At zero capacity the same pending ready promise spans multiple writes.
    const { ready } = this.#writer;
    if (ready !== this.#watchedReady) {
      this.#watchedReady = ready;
      void this.#watchWriter(ready);
    }
  }

  #stopWriteCheck(): void {
    clearTimeout(this.#writeCheck);
    this.#writeCheck = undefined;
  }

  async #drain(): Promise<void> {
    this.#writing = true;
    try {
      while (this.#uiResponses.length > 0 || this.#queued.size > 0) {
        const [uiResponse] = this.#uiResponses;
        if (uiResponse !== undefined) {
          const write = this.#writer.write(uiResponse.bytes);
          this.#monitorWrite();
          // oxlint-disable-next-line no-await-in-loop -- only write completion advances the queue
          await write;
          this.#stopWriteCheck();
          if (this.#terminalError !== undefined) {
            break;
          }
          this.#uiResponses.shift();
          uiResponse.resolve();
          continue;
        }
        const first = this.#queued.entries().next().value;
        if (first === undefined) {
          break;
        }
        const [id, { request, bytes }] = first;
        this.#queued.delete(id);
        this.#dispatched.set(id, request);
        const write = this.#writer.write(bytes);
        this.#monitorWrite();
        // oxlint-disable-next-line no-await-in-loop -- only write completion advances the queue
        await write;
        this.#stopWriteCheck();
      }
    } catch (error) {
      this.#terminate(transportError(error));
    } finally {
      this.#writing = false;
    }
  }

  #terminate(reason: Error, closeWriter = false): void {
    if (this.#terminalError) {
      return;
    }
    this.#terminalError = reason;
    this.#stopWriteCheck();
    this.#eventListeners.length = 0;
    this.#extensionUiListeners.length = 0;
    for (const uiResponse of this.#uiResponses) {
      uiResponse.reject(reason);
    }
    this.#uiResponses.length = 0;
    for (const { request } of this.#queued.values()) {
      request.reject(reason);
    }
    this.#queued.clear();
    for (const request of this.#dispatched.values()) {
      if (typeof request !== "string") {
        request.reject(reason);
      }
    }
    this.#dispatched.clear();
    for (const waiter of this.#waiters) {
      waiter.reject(reason);
    }
    // Neither a source cancel nor a sink write is guaranteed to finish. The first
    // failure is authoritative; observe both teardown results without awaiting them.
    void Promise.allSettled([
      this.#reader.cancel(reason),
      closeWriter ? this.#writer.close() : this.#writer.abort(reason),
    ]);
    this.#reader.releaseLock();
    this.#writer.releaseLock();
  }
}
