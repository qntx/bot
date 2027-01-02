// Ported from earendil-works/pi packages/agent/test/agent-loop.test.ts (MIT).
// Ported from earendil-works/pi packages/agent/test/agent.test.ts (MIT).
/// <reference types="node" />
/* oxlint-disable no-await-in-loop -- scenarios, actions and tool steps run strictly in order */
/* oxlint-disable require-await -- upstream hooks return promises; scripted hooks answer at once */
/* oxlint-disable no-restricted-types -- JSON data and scripted "no override" entries are null */
import { mkdirSync, writeFileSync } from "node:fs";

import {
  Agent,
  runAgentLoop,
  runAgentLoopContinue,
  runToolCall,
  streamProxy,
} from "@earendil-works/pi-agent-core";
import type {
  AfterToolCallResult,
  AgentContext,
  AgentEvent,
  AgentLoopConfig,
  AgentLoopTurnUpdate,
  AgentMessage,
  AgentRequestUpdate,
  AgentTool,
  AgentToolCall,
  AgentToolResult,
  AgentTurnDecision,
  BeforeToolCallResult,
  QueueMode,
  StreamFn,
  ThinkingLevel,
  ToolExecutionMode,
} from "@earendil-works/pi-agent-core";
import {
  createAssistantMessageEventStream,
  fauxProvider,
  normalizeContext,
} from "@earendil-works/pi-ai";
import type {
  AssistantMessage,
  AssistantMessageEventStream,
  Message,
  Model,
} from "@earendil-works/pi-ai";

// AGENT-LOOP and AGENT-STATE vectors: declarative scenarios driven through upstream's
// `runAgentLoop`/`runAgentLoopContinue`/`runToolCall` and the `Agent` class with upstream's faux
// provider. Every scenario is plain data (`input`) so the Rust replay interprets the same script.
// Events are serialized at emit time (partials are live objects upstream); `message_update`
// events omit `assistantMessageEvent.partial` (equal to `message`, see `snapshotEvent`). Normalisation
// (class `wall-clock`): every `timestamp` >= 1e12 (a Date.now() value) becomes 0 and every
// `durationMs` becomes 0; scripted timestamps are small and compared exactly.

declare module "@earendil-works/pi-agent-core" {
  // oxlint-disable-next-line consistent-type-definitions -- declaration merging needs an interface
  interface CustomAgentMessages {
    notification: { role: "notification"; text: string; timestamp: number };
    generatorCustom: { role: "custom"; text: string; timestamp: number };
  }
}

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };

type Step =
  | { update: AgentToolResult<Json> }
  | { wait: string }
  | { open: string }
  | { steer: AgentMessage }
  | { followUp: AgentMessage }
  | { abort: true }
  | { waitAbort: true }
  | { echoArgs: true }
  | { return: AgentToolResult<Json> }
  | { throw: string }
  | { agentCall: "prompt" | "continue" | "reset" };

type ToolSpec = {
  name: string;
  label: string;
  description: string;
  parameters: Record<string, Json>;
  executionMode?: ToolExecutionMode;
  outputSchema?: Record<string, Json>;
  prepareArguments?: "editCompat";
  steps?: Record<string, Step[]>;
};

type ScriptOp =
  | { op: "start" }
  | { op: "text_start" }
  | { op: "text_delta"; delta: string }
  | { op: "text_end" }
  | { op: "abort" }
  | { op: "steer"; message: AgentMessage }
  | { op: "waitAbort" }
  | { op: "done"; reason: "stop" | "length" | "toolUse" }
  | { op: "error"; reason: "error" | "aborted"; errorMessage: string };

type ResponseSpec =
  | { faux: AssistantMessage }
  | { fauxThrow: string }
  | { fauxAbortThen: AssistantMessage }
  | { script: { timestamp: number; ops: ScriptOp[] } };

type BeforeSpec = BeforeToolCallResult & { setArgs?: Record<string, Json>; abort?: true };

type HookSpec = {
  convertToLlm?: "default" | "custom-to-user";
  transformContext?: { keepLast: number };
  getApiKey?: string | null;
  steering?: { mode: QueueMode; initial?: AgentMessage[] };
  followUp?: { mode: QueueMode; initial?: AgentMessage[] };
  finishTurn?: Array<"continue" | "end" | null>;
  beforeToolCall?: Record<string, BeforeSpec>;
  afterToolCall?: Record<string, AfterToolCallResult>;
  prepareRequest?: Array<null | {
    messages?: AgentMessage[];
    model?: string;
    thinkingLevel?: ThinkingLevel;
    steer?: AgentMessage;
  }>;
  prepareNextTurn?: Array<null | {
    messages?: AgentMessage[];
    replaceMessages?: AgentMessage[];
    model?: string;
    thinkingLevel?: ThinkingLevel;
    steer?: AgentMessage;
    abort?: true;
  }>;
};

type LoopConfigSpec = {
  model?: string;
  reasoning?: NonNullable<AgentLoopConfig["reasoning"]>;
  apiKey?: string;
  sessionId?: string;
  toolExecution?: ToolExecutionMode;
};

type LoopInput = {
  mode: "loop" | "continue";
  prompts?: AgentMessage[];
  context: { messages: AgentMessage[]; tools: ToolSpec[] };
  config?: LoopConfigSpec;
  hooks?: HookSpec;
  responses: ResponseSpec[];
};

type RunToolCallInput = {
  mode: "runToolCall";
  tools: ToolSpec[];
  calls: Array<{ toolCall: AgentToolCall; hooks?: HookSpec }>;
};

type AgentAction =
  | { prompt: string }
  | { promptMessages: AgentMessage[] }
  | { continue: true }
  | { steer: AgentMessage }
  | { followUp: AgentMessage }
  | { setTools: string[] }
  | { setModel: string }
  | { setThinkingLevel: ThinkingLevel }
  | { setSessionId: string }
  | { replaceMessages: AgentMessage[] }
  | { clearSteeringQueue: true }
  | { reset: true }
  | { abort: true };

type AgentInput = {
  mode: "agent";
  options: {
    systemPrompt?: string;
    model?: string;
    thinkingLevel?: ThinkingLevel;
    tools?: string[];
    messages?: AgentMessage[];
    steeringMode?: QueueMode;
    followUpMode?: QueueMode;
    toolExecution?: ToolExecutionMode;
    sessionId?: string;
  };
  tools: ToolSpec[];
  hooks?: HookSpec;
  actions: AgentAction[];
  responses: ResponseSpec[];
};

type Input = LoopInput | RunToolCallInput | AgentInput;

type Case = { name: string; input: Input; expected: Record<string, Json>; classes: string[] };

const WALL_CLOCK = 1e12;

function mask(value: unknown): Json {
  // A JSON round trip drops `undefined` exactly like upstream's JSON.stringify.
  // oxlint-disable-next-line unicorn/prefer-structured-clone, no-unsafe-type-assertion -- JSON.parse yields Json
  const json = JSON.parse(JSON.stringify(value ?? null)) as Json;
  const walk = (node: Json): Json => {
    if (Array.isArray(node)) {
      return node.map(walk);
    }
    if (node === null || typeof node !== "object") {
      return node;
    }
    const out: Record<string, Json> = {};
    for (const [key, child] of Object.entries(node)) {
      if (key === "durationMs" && typeof child === "number") {
        out[key] = 0;
      } else if (key === "timestamp" && typeof child === "number" && child >= WALL_CLOCK) {
        out[key] = 0;
      } else {
        out[key] = walk(child);
      }
    }
    return out;
  };
  return walk(json);
}

/**
 * Snapshot an event when it is emitted. A `message_update`'s `assistantMessageEvent.partial` equals
 * its `message` at that moment (asserted here), so the vector omits the duplicate.
 */
function snapshotEvent(event: AgentEvent): Json {
  if (event.type === "message_update") {
    const streamEvent = event.assistantMessageEvent;
    if (!("partial" in streamEvent)) {
      throw new Error("message_update without a partial");
    }
    const { partial, ...assistantMessageEvent } = streamEvent;
    if (JSON.stringify(partial) !== JSON.stringify(event.message)) {
      throw new Error("message_update: assistantMessageEvent.partial differs from message");
    }
    return mask({ ...event, assistantMessageEvent });
  }
  return mask(event);
}

const ZERO_USAGE = {
  input: 0,
  output: 0,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 0,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

const roles = (messages: ReadonlyArray<AgentMessage>): string[] => messages.map((m) => m.role);

const keepLlmRoles = (messages: ReadonlyArray<AgentMessage>): Message[] =>
  messages.filter(
    (m) =>
      m.role === "system" || m.role === "user" || m.role === "assistant" || m.role === "toolResult",
  ) as Message[];

type CustomLike = { role: string; text?: unknown; timestamp: number };

function convert(kind: HookSpec["convertToLlm"], messages: ReadonlyArray<AgentMessage>): Message[] {
  if (kind !== "custom-to-user") {
    return keepLlmRoles(messages);
  }
  return messages.flatMap((m): Message[] => {
    const custom: CustomLike = m;
    if (custom.role === "notification") {
      return [];
    }
    if (custom.role === "custom") {
      return [
        {
          role: "user",
          content: typeof custom.text === "string" ? custom.text : "",
          timestamp: custom.timestamp,
        },
      ];
    }
    return keepLlmRoles([m]);
  });
}

class Queue {
  mode: QueueMode;
  items: AgentMessage[];
  constructor(mode: QueueMode, initial: AgentMessage[]) {
    this.mode = mode;
    this.items = [...initial];
  }
  drain(): AgentMessage[] {
    const count = this.mode === "all" ? this.items.length : Math.min(1, this.items.length);
    return this.items.splice(0, count);
  }
}

const ignore = (): void => undefined;

const noModel = (): never => {
  throw new Error("runToolCall cases select no model");
};

class Gate {
  promise: Promise<void>;
  resolve: () => void;
  constructor() {
    this.resolve = ignore;
    this.promise = new Promise<void>((resolve) => {
      this.resolve = resolve;
    });
  }
}

async function abortPromise(signal: AbortSignal | undefined): Promise<void> {
  return new Promise<void>((resolve) => {
    if (signal === undefined || signal.aborted) {
      resolve();
      return;
    }
    signal.addEventListener("abort", () => resolve(), { once: true });
  });
}

/** What tool steps and scripted responses may do to the run they belong to. */
type Driver = {
  abort: () => void;
  steer: (message: AgentMessage) => void;
  followUp: (message: AgentMessage) => void;
  agentCall: (kind: "prompt" | "continue" | "reset") => Promise<void>;
  gates: Map<string, Gate>;
  executed: string[];
};

const gate = (driver: Driver, name: string): Gate => {
  let found = driver.gates.get(name);
  if (found === undefined) {
    found = new Gate();
    driver.gates.set(name, found);
  }
  return found;
};

type EditArgs = {
  edits?: Array<{ oldText: string; newText: string }>;
  oldText?: unknown;
  newText?: unknown;
};

function editCompat(args: unknown): unknown {
  if (args === null || typeof args !== "object") {
    return args;
  }
  const input = args as EditArgs;
  if (typeof input.oldText !== "string" || typeof input.newText !== "string") {
    return args;
  }
  return { edits: [...(input.edits ?? []), { oldText: input.oldText, newText: input.newText }] };
}

function buildTool(spec: ToolSpec, driver: Driver): AgentTool {
  return {
    name: spec.name,
    label: spec.label,
    description: spec.description,
    parameters: spec.parameters,
    ...(spec.executionMode === undefined ? {} : { executionMode: spec.executionMode }),
    ...(spec.outputSchema === undefined ? {} : { outputSchema: spec.outputSchema }),
    ...(spec.prepareArguments === "editCompat" ? { prepareArguments: editCompat } : {}),
    async execute(toolCallId, params, signal, onUpdate) {
      driver.executed.push(toolCallId);
      const steps = spec.steps?.[toolCallId] ?? [{ echoArgs: true }];
      for (const step of steps) {
        if ("update" in step) {
          onUpdate?.(step.update);
        } else if ("wait" in step) {
          await gate(driver, step.wait).promise;
        } else if ("open" in step) {
          gate(driver, step.open).resolve();
        } else if ("steer" in step) {
          driver.steer(step.steer);
        } else if ("followUp" in step) {
          driver.followUp(step.followUp);
        } else if ("abort" in step) {
          driver.abort();
        } else if ("waitAbort" in step) {
          await abortPromise(signal);
        } else if ("echoArgs" in step) {
          return { content: [{ type: "text", text: JSON.stringify(params) }], details: params };
        } else if ("return" in step) {
          return step.return;
        } else if ("throw" in step) {
          throw new Error(step.throw);
        } else if ("agentCall" in step) {
          await driver.agentCall(step.agentCall);
        }
      }
      throw new Error(`tool script for ${toolCallId} ended without a result`);
    },
  };
}

function scriptStream(
  spec: { timestamp: number; ops: ScriptOp[] },
  model: Model<string>,
  signal: AbortSignal | undefined,
  driver: Driver,
): AssistantMessageEventStream {
  const stream = createAssistantMessageEventStream();
  const partial: AssistantMessage = {
    role: "assistant",
    content: [],
    api: model.api,
    provider: model.provider,
    model: model.id,
    usage: ZERO_USAGE,
    stopReason: "pending",
    timestamp: spec.timestamp,
  };
  const snapshot = (): AssistantMessage => ({
    ...partial,
    content: partial.content.map((block) => ({ ...block })),
  });
  const run = async (): Promise<void> => {
    for (const op of spec.ops) {
      switch (op.op) {
        case "start":
          stream.push({ type: "start", partial: snapshot() });
          break;
        case "text_start":
          partial.content.push({ type: "text", text: "" });
          stream.push({
            type: "text_start",
            contentIndex: partial.content.length - 1,
            partial: snapshot(),
          });
          break;
        case "text_delta": {
          const index = partial.content.length - 1;
          const block = partial.content[index];
          if (block?.type === "text") {
            block.text += op.delta;
          }
          stream.push({
            type: "text_delta",
            contentIndex: index,
            delta: op.delta,
            partial: snapshot(),
          });
          break;
        }
        case "text_end": {
          const index = partial.content.length - 1;
          const block = partial.content[index];
          const text = block?.type === "text" ? block.text : "";
          stream.push({
            type: "text_end",
            contentIndex: index,
            content: text,
            partial: snapshot(),
          });
          break;
        }
        case "abort":
          driver.abort();
          break;
        case "steer":
          driver.steer(op.message);
          break;
        case "waitAbort":
          await abortPromise(signal);
          break;
        case "done": {
          const message = { ...snapshot(), stopReason: op.reason };
          stream.push({ type: "done", reason: op.reason, message });
          stream.end(message);
          return;
        }
        case "error": {
          const message = { ...snapshot(), stopReason: op.reason, errorMessage: op.errorMessage };
          stream.push({ type: "error", reason: op.reason, error: message });
          stream.end(message);
          return;
        }
      }
    }
  };
  queueMicrotask(() => {
    void run();
  });
  return stream;
}

/**
 * Faux responses carry `timestamp: 0`; pi's faux keeps scripted timestamps, so stamping at
 * resolution makes the final message timed like a real response (masked by `wall-clock`).
 */
const stamp = (message: AssistantMessage): AssistantMessage =>
  message.timestamp === 0 ? { ...message, timestamp: Date.now() } : message;

const FAUX_MODELS = [{ id: "faux-1" }, { id: "faux-2", reasoning: true }];

/** The stream function every scenario uses: records the request, then answers per `responses`. */
function makeStreamFn(
  responses: ResponseSpec[],
  driver: Driver,
  record: (entry: Json) => void,
): { streamFn: StreamFn; model: (id: string) => Model<string> } {
  const faux = fauxProvider({
    api: "faux",
    provider: "faux",
    tokenSize: { min: 6, max: 6 },
    // Chunks are paced on timers so each queued event is consumed before the producer mutates the
    // live partial again: the recorded partials are then true snapshots (pi's partial is a live object).
    tokensPerSecond: 1e9,
    models: FAUX_MODELS,
  });
  let call = 0;
  const streamFn: StreamFn = (model, context, options) => {
    record({
      request: {
        model: model.id,
        messages: mask(context.messages),
        reasoning: options?.reasoning ?? null,
        apiKey: options?.apiKey ?? null,
        sessionId: options?.sessionId ?? null,
      },
    });
    const spec = responses[call];
    call += 1;
    if (spec !== undefined && "script" in spec) {
      return scriptStream(spec.script, model, options?.signal, driver);
    }
    if (spec === undefined) {
      faux.setResponses([]);
    } else if ("faux" in spec) {
      const message = spec.faux;
      faux.setResponses([() => stamp(message)]);
    } else if ("fauxThrow" in spec) {
      const message = spec.fauxThrow;
      faux.setResponses([
        () => {
          throw new Error(message);
        },
      ]);
    } else {
      const message = spec.fauxAbortThen;
      faux.setResponses([
        () => {
          driver.abort();
          return stamp(message);
        },
      ]);
    }
    return faux.provider.streamSimple(model, context, options);
  };
  const model = (id: string): Model<string> => {
    const found = faux.getModel(id);
    if (found === undefined) {
      throw new Error(`unknown faux model ${id}`);
    }
    return found;
  };
  return { streamFn, model };
}

type HookTarget = Pick<
  AgentLoopConfig,
  | "convertToLlm"
  | "transformContext"
  | "getApiKey"
  | "beforeToolCall"
  | "afterToolCall"
  | "finishTurn"
  | "prepareRequest"
  | "prepareNextTurn"
>;

/** The configurable hooks of a spec, each recording its call. */
function buildHooks(
  hooks: HookSpec,
  driver: Driver,
  model: (id: string) => Model<string>,
  record: (entry: Json) => void,
): HookTarget {
  let finishCalls = 0;
  let requestCalls = 0;
  let nextTurnCalls = 0;
  const target: HookTarget = {
    convertToLlm: (messages) => {
      const out = convert(hooks.convertToLlm, messages);
      record({ hook: "convertToLlm", roles: roles(messages), out: roles(out) });
      return out;
    },
  };
  const { transformContext, getApiKey, beforeToolCall, afterToolCall, finishTurn } = hooks;
  if (transformContext !== undefined) {
    target.transformContext = async (messages) => {
      const out = messages.slice(-transformContext.keepLast);
      record({ hook: "transformContext", roles: roles(messages), out: roles(out) });
      return out;
    };
  }
  if (getApiKey !== undefined) {
    target.getApiKey = (provider) => {
      record({ hook: "getApiKey", provider });
      return getApiKey ?? undefined;
    };
  }
  if (beforeToolCall !== undefined) {
    target.beforeToolCall = async ({ toolCall, args, context }) => {
      record({
        hook: "beforeToolCall",
        toolCallId: toolCall.id,
        args: mask(args),
        contextRoles: roles(context.messages),
      });
      const spec = beforeToolCall[toolCall.id];
      if (spec === undefined) {
        return undefined;
      }
      if (spec.setArgs !== undefined && typeof args === "object" && args !== null) {
        Object.assign(args, spec.setArgs);
      }
      if (spec.abort === true) {
        driver.abort();
      }
      const { setArgs: _setArgs, abort: _abort, ...result } = spec;
      return Object.keys(result).length > 0 ? result : undefined;
    };
  }
  if (afterToolCall !== undefined) {
    target.afterToolCall = async ({ toolCall, result, isError }) => {
      record({ hook: "afterToolCall", toolCallId: toolCall.id, isError, result: mask(result) });
      return afterToolCall[toolCall.id];
    };
  }
  if (finishTurn !== undefined) {
    target.finishTurn = ({ message, toolResults, context, newMessages }) => {
      const decision = finishTurn[finishCalls] ?? null;
      finishCalls += 1;
      record({
        hook: "finishTurn",
        stopReason: message.stopReason,
        toolResultIds: toolResults.map((r) => r.toolCallId),
        contextRoles: roles(context.messages),
        newMessages: roles(newMessages),
        decision,
      });
      return decision === null ? undefined : ({ action: decision } satisfies AgentTurnDecision);
    };
  }
  if (hooks.prepareRequest !== undefined) {
    const plan = hooks.prepareRequest;
    target.prepareRequest = ({ context, model: current, thinkingLevel }) => {
      const spec = plan[requestCalls] ?? null;
      requestCalls += 1;
      record({
        hook: "prepareRequest",
        model: current.id,
        thinkingLevel,
        contextRoles: roles(context.messages),
      });
      if (spec === null) {
        return undefined;
      }
      if (spec.steer !== undefined) {
        driver.steer(spec.steer);
      }
      const update: AgentRequestUpdate = {};
      if (spec.messages !== undefined) {
        update.context = { ...context, messages: [...spec.messages] };
      }
      if (spec.model !== undefined) {
        update.model = model(spec.model);
      }
      if (spec.thinkingLevel !== undefined) {
        update.thinkingLevel = spec.thinkingLevel;
      }
      return update;
    };
  }
  if (hooks.prepareNextTurn !== undefined) {
    const plan = hooks.prepareNextTurn;
    target.prepareNextTurn = ({ context, toolResults }) => {
      const spec = plan[nextTurnCalls] ?? null;
      nextTurnCalls += 1;
      record({
        hook: "prepareNextTurn",
        toolResultIds: toolResults.map((r) => r.toolCallId),
        contextRoles: roles(context.messages),
      });
      if (spec === null) {
        return undefined;
      }
      if (spec.steer !== undefined) {
        driver.steer(spec.steer);
      }
      if (spec.abort === true) {
        driver.abort();
      }
      const update: AgentLoopTurnUpdate = {};
      if (spec.replaceMessages !== undefined) {
        update.context = { ...context, messages: [...spec.replaceMessages] };
      }
      if (spec.messages !== undefined) {
        update.messages = [...spec.messages];
      }
      if (spec.model !== undefined) {
        update.model = model(spec.model);
      }
      if (spec.thinkingLevel !== undefined) {
        update.thinkingLevel = spec.thinkingLevel;
      }
      return update;
    };
  }
  return target;
}

async function runLoopCase(input: LoopInput): Promise<Record<string, Json>> {
  const controller = new AbortController();
  const trace: Json[] = [];
  const record = (entry: Json): void => {
    trace.push(entry);
  };
  const hooks = input.hooks ?? {};
  const steering = new Queue(
    hooks.steering?.mode ?? "one-at-a-time",
    hooks.steering?.initial ?? [],
  );
  const followUps = new Queue(
    hooks.followUp?.mode ?? "one-at-a-time",
    hooks.followUp?.initial ?? [],
  );
  const driver: Driver = {
    abort: () => {
      controller.abort();
    },
    steer: (message) => {
      steering.items.push(message);
    },
    followUp: (message) => {
      followUps.items.push(message);
    },
    agentCall: async () => {
      throw new Error("agentCall needs an Agent");
    },
    gates: new Map(),
    executed: [],
  };
  const { streamFn, model } = makeStreamFn(input.responses, driver, record);
  const config: AgentLoopConfig = {
    ...buildHooks(hooks, driver, model, record),
    model: model(input.config?.model ?? "faux-1"),
    ...(input.config?.reasoning === undefined ? {} : { reasoning: input.config.reasoning }),
    ...(input.config?.apiKey === undefined ? {} : { apiKey: input.config.apiKey }),
    ...(input.config?.sessionId === undefined ? {} : { sessionId: input.config.sessionId }),
    ...(input.config?.toolExecution === undefined
      ? {}
      : { toolExecution: input.config.toolExecution }),
    getSteeringMessages: async () => {
      const out = steering.drain();
      record({ hook: "getSteeringMessages", count: out.length });
      return out;
    },
    getFollowUpMessages: async () => {
      const out = followUps.drain();
      record({ hook: "getFollowUpMessages", count: out.length });
      return out;
    },
  };
  const context: AgentContext = {
    messages: [...input.context.messages],
    tools: input.context.tools.map((spec) => buildTool(spec, driver)),
  };
  const emit = (event: AgentEvent): void => {
    record({ event: snapshotEvent(event) });
  };
  try {
    await (input.mode === "loop"
      ? runAgentLoop(input.prompts ?? [], context, config, emit, controller.signal, streamFn)
      : runAgentLoopContinue(context, config, emit, controller.signal, streamFn));
  } catch (error) {
    return { error: error instanceof Error ? error.message : String(error), trace };
  }
  return { trace, executed: driver.executed };
}

async function runToolCallCase(input: RunToolCallInput): Promise<Record<string, Json>> {
  const outcomes: Json[] = [];
  const trace: Json[] = [];
  const record = (entry: Json): void => {
    trace.push(entry);
  };
  const driver: Driver = {
    abort: ignore,
    steer: ignore,
    followUp: ignore,
    agentCall: async () => undefined,
    gates: new Map(),
    executed: [],
  };
  const tools = input.tools.map((spec) => buildTool(spec, driver));
  const assistantMessage = {
    role: "assistant",
    content: [],
    api: "faux",
    provider: "faux",
    model: "faux-1",
    usage: ZERO_USAGE,
    stopReason: "stop",
    timestamp: 1,
  } satisfies AssistantMessage;
  for (const { toolCall, hooks } of input.calls) {
    const configured = buildHooks(hooks ?? {}, driver, noModel, record);
    const outcome = await runToolCall(toolCall, {
      tools,
      assistantMessage,
      context: { messages: [] },
      ...(configured.beforeToolCall ? { beforeToolCall: configured.beforeToolCall } : {}),
      ...(configured.afterToolCall ? { afterToolCall: configured.afterToolCall } : {}),
      onUpdate: (partialResult) => {
        record({ update: { toolCallId: toolCall.id, partialResult: mask(partialResult) } });
      },
    });
    outcomes.push(mask(outcome));
  }
  return { outcomes, trace, executed: driver.executed };
}

function snapshotState(agent: Agent): Json {
  const { state } = agent;
  return mask({
    systemPrompt: state.systemPrompt,
    model: state.model.id,
    thinkingLevel: state.thinkingLevel,
    tools: state.tools.map((tool) => tool.name),
    messages: state.messages,
    isStreaming: state.isStreaming,
    streamingMessage: state.streamingMessage ?? null,
    pendingToolCalls: [...state.pendingToolCalls],
    errorMessage: state.errorMessage ?? null,
    queued: agent.peekQueuedMessages(),
    hasQueuedMessages: agent.hasQueuedMessages(),
    steeringMode: agent.steeringMode,
    followUpMode: agent.followUpMode,
  });
}

async function runAgentCase(input: AgentInput): Promise<Record<string, Json>> {
  const events: Json[] = [];
  const requests: Json[] = [];
  const hookCalls: Json[] = [];
  const agentErrors: Json[] = [];
  const results: Json[] = [];
  // Tool steps and scripted responses reach the agent built below.
  const ref: { agent?: Agent } = {};
  const driver: Driver = {
    abort: () => {
      ref.agent?.abort();
    },
    steer: (message) => {
      ref.agent?.steer(message);
    },
    followUp: (message) => {
      ref.agent?.followUp(message);
    },
    agentCall: async (kind) => {
      try {
        if (kind === "prompt") {
          await ref.agent?.prompt("nested");
        } else if (kind === "continue") {
          await ref.agent?.continue();
        } else {
          ref.agent?.reset();
        }
        agentErrors.push(null);
      } catch (error) {
        agentErrors.push(error instanceof Error ? error.message : String(error));
      }
    },
    gates: new Map(),
    executed: [],
  };
  const { streamFn, model } = makeStreamFn(input.responses, driver, (entry) => {
    requests.push(entry);
  });
  const hooks = buildHooks(input.hooks ?? {}, driver, model, (entry) => {
    hookCalls.push(entry);
  });
  const tools = new Map(input.tools.map((spec) => [spec.name, buildTool(spec, driver)]));
  const pick = (names: string[]): AgentTool[] =>
    names.map((name) => {
      const tool = tools.get(name);
      if (tool === undefined) {
        throw new Error(`unknown tool ${name}`);
      }
      return tool;
    });
  const { options } = input;
  const { prepareNextTurn } = hooks;
  const agent = new Agent({
    initialState: {
      ...(options.systemPrompt === undefined ? {} : { systemPrompt: options.systemPrompt }),
      ...(options.model === undefined ? {} : { model: model(options.model) }),
      ...(options.thinkingLevel === undefined ? {} : { thinkingLevel: options.thinkingLevel }),
      ...(options.tools === undefined ? {} : { tools: pick(options.tools) }),
      ...(options.messages === undefined ? {} : { messages: options.messages }),
    },
    streamFn,
    convertToLlm: hooks.convertToLlm,
    ...(hooks.transformContext ? { transformContext: hooks.transformContext } : {}),
    ...(hooks.getApiKey ? { getApiKey: hooks.getApiKey } : {}),
    ...(hooks.beforeToolCall ? { beforeToolCall: hooks.beforeToolCall } : {}),
    ...(hooks.afterToolCall ? { afterToolCall: hooks.afterToolCall } : {}),
    ...(hooks.finishTurn ? { finishTurn: hooks.finishTurn } : {}),
    ...(hooks.prepareRequest ? { prepareRequest: hooks.prepareRequest } : {}),
    ...(prepareNextTurn ? { prepareNextTurnWithContext: prepareNextTurn } : {}),
    ...(options.steeringMode === undefined ? {} : { steeringMode: options.steeringMode }),
    ...(options.followUpMode === undefined ? {} : { followUpMode: options.followUpMode }),
    ...(options.toolExecution === undefined ? {} : { toolExecution: options.toolExecution }),
    ...(options.sessionId === undefined ? {} : { sessionId: options.sessionId }),
  });
  ref.agent = agent;
  agent.subscribe((event) => {
    events.push(snapshotEvent(event));
  });
  for (const action of input.actions) {
    try {
      if ("prompt" in action) {
        await agent.prompt(action.prompt);
      } else if ("promptMessages" in action) {
        await agent.prompt(action.promptMessages);
      } else if ("continue" in action) {
        await agent.continue();
      } else if ("steer" in action) {
        agent.steer(action.steer);
      } else if ("followUp" in action) {
        agent.followUp(action.followUp);
      } else if ("setTools" in action) {
        agent.state.tools = pick(action.setTools);
      } else if ("setModel" in action) {
        agent.state.model = model(action.setModel);
      } else if ("setThinkingLevel" in action) {
        agent.state.thinkingLevel = action.setThinkingLevel;
      } else if ("setSessionId" in action) {
        agent.sessionId = action.setSessionId;
      } else if ("replaceMessages" in action) {
        agent.state.messages = action.replaceMessages;
      } else if ("clearSteeringQueue" in action) {
        agent.clearSteeringQueue();
      } else if ("reset" in action) {
        agent.reset();
      } else {
        agent.abort();
      }
      results.push(null);
    } catch (error) {
      results.push({ error: error instanceof Error ? error.message : String(error) });
    }
  }
  return {
    events,
    requests,
    hooks: hookCalls,
    agentErrors,
    results,
    executed: driver.executed,
    state: snapshotState(agent),
  };
}

// Scenario building blocks. Scripted timestamps stay below 1e12 so they are compared exactly.

const user = (text: string, timestamp: number): AgentMessage => ({
  role: "user",
  content: text,
  timestamp,
});
const text = (value: string) => ({ type: "text" as const, text: value });
const thinking = (value: string) => ({ type: "thinking" as const, thinking: value });
const call = (id: string, name: string, args: Record<string, Json>) => ({
  type: "toolCall" as const,
  id,
  name,
  arguments: args,
});

let assistantClock = 1_000_000;
function assistant(
  content: AssistantMessage["content"],
  stopReason: AssistantMessage["stopReason"] = "stop",
  errorMessage?: string,
): AssistantMessage {
  assistantClock += 1;
  return {
    role: "assistant",
    content,
    api: "faux",
    provider: "faux",
    model: "faux-1",
    usage: ZERO_USAGE,
    stopReason,
    ...(errorMessage === undefined ? {} : { errorMessage }),
    timestamp: assistantClock,
  };
}
/** A faux response: `timestamp: 0` asks the generator to stamp the wall clock when it is resolved. */
function response(
  content: AssistantMessage["content"],
  stopReason: AssistantMessage["stopReason"] = "stop",
  errorMessage?: string,
): AssistantMessage {
  return { ...assistant(content, stopReason, errorMessage), timestamp: 0 };
}
const reply = (value: string): ResponseSpec => ({ faux: response([text(value)]) });
const toolUse = (...calls: Array<ReturnType<typeof call>>): ResponseSpec => ({
  faux: response(calls, "toolUse"),
});
const abortedScript = (): ResponseSpec => ({
  script: {
    timestamp: 2_000_000,
    ops: [{ op: "error", reason: "aborted", errorMessage: "aborted" }],
  },
});
const result = (
  value: string,
  extra: Partial<AgentToolResult<Json>> = {},
): AgentToolResult<Json> => ({
  content: [text(value)],
  details: { value },
  ...extra,
});

const stringSchema = {
  type: "object",
  properties: { value: { type: "string" } },
  required: ["value"],
} satisfies Record<string, Json>;

const tool = (name: string, extra: Partial<ToolSpec> = {}): ToolSpec => ({
  name,
  label: name.charAt(0).toUpperCase() + name.slice(1),
  description: `${name} tool`,
  parameters: stringSchema,
  ...extra,
});

const echo = (steps?: Record<string, Step[]>, extra: Partial<ToolSpec> = {}): ToolSpec =>
  tool("echo", { ...(steps === undefined ? {} : { steps }), ...extra });

const loop = (
  input: Omit<LoopInput, "mode" | "context"> & Partial<Pick<LoopInput, "context">>,
): LoopInput => ({
  mode: "loop",
  context: { messages: [], tools: [] },
  ...input,
});

const loopCases: Array<[string, LoopInput]> = [
  [
    "plain-text",
    loop({
      prompts: [user("hi", 1)],
      responses: [reply("Hello there! How can I help you today?")],
    }),
  ],
  [
    "thinking-and-text",
    loop({
      prompts: [user("think", 1)],
      config: { reasoning: "medium" },
      responses: [{ faux: response([thinking("Let me reason step by step."), text("4")]) }],
    }),
  ],
  [
    "system-message-in-prompts",
    loop({
      prompts: [
        { role: "system", content: "Transcript prompt", toolsAdded: [], timestamp: 1 },
        user("Hello", 2),
      ],
      responses: [reply("done")],
    }),
  ],
  [
    "tool-loadout-declared-before-first-request",
    loop({
      prompts: [user("hi", 1)],
      context: { messages: [], tools: [echo()] },
      responses: [reply("no tools needed")],
    }),
  ],
  [
    // `outputSchema` is for programmatic callers (codemode): toToolDeclaration
    // drops it, so neither the system message nor the request carries it.
    "tool-output-schema-not-declared",
    loop({
      prompts: [user("echo something", 1)],
      context: {
        messages: [],
        tools: [
          echo(
            {
              "tool-1": [{ return: result("echoed", { structuredContent: { value: "echoed" } }) }],
            },
            { outputSchema: stringSchema },
          ),
        ],
      },
      responses: [toolUse(call("tool-1", "echo", { value: "hello" })), reply("done")],
    }),
  ],
  [
    "one-tool-call-parallel",
    loop({
      prompts: [user("echo something", 1)],
      context: {
        messages: [],
        tools: [
          echo({
            "tool-1": [
              {
                return: result("echoed: hello", {
                  usage: { ...ZERO_USAGE, input: 1, totalTokens: 1 },
                }),
              },
            ],
          }),
        ],
      },
      hooks: {
        afterToolCall: {
          "tool-1": { usage: { ...ZERO_USAGE, input: 5, output: 6, totalTokens: 11 } },
        },
      },
      responses: [toolUse(call("tool-1", "echo", { value: "hello" })), reply("done")],
    }),
  ],
  [
    "one-tool-call-sequential",
    loop({
      prompts: [user("echo something", 1)],
      config: { toolExecution: "sequential" },
      context: { messages: [], tools: [echo()] },
      responses: [toolUse(call("tool-1", "echo", { value: "hello" })), reply("done")],
    }),
  ],
  [
    "parallel-completion-order",
    loop({
      prompts: [user("echo both", 1)],
      config: { toolExecution: "parallel" },
      context: {
        messages: [],
        tools: [
          echo({
            "tool-1": [{ wait: "second-done" }, { return: result("echoed: first") }],
            "tool-2": [{ open: "second-done" }, { return: result("echoed: second") }],
          }),
        ],
      },
      responses: [
        toolUse(
          call("tool-1", "echo", { value: "first" }),
          call("tool-2", "echo", { value: "second" }),
        ),
        reply("done"),
      ],
    }),
  ],
  [
    "two-tool-calls-sequential",
    loop({
      prompts: [user("echo both", 1)],
      config: { toolExecution: "sequential" },
      context: { messages: [], tools: [echo()] },
      responses: [
        toolUse(
          call("tool-1", "echo", { value: "first" }),
          call("tool-2", "echo", { value: "second" }),
        ),
        reply("done"),
      ],
    }),
  ],
  [
    "tool-execution-mode-sequential-forces-batch",
    loop({
      prompts: [user("run both", 1)],
      context: {
        messages: [],
        tools: [tool("slow", { executionMode: "sequential" }), tool("fast")],
      },
      responses: [
        toolUse(call("tool-1", "slow", { value: "a" }), call("tool-2", "fast", { value: "b" })),
        reply("done"),
      ],
    }),
  ],
  [
    "tool-execution-mode-parallel-explicit",
    loop({
      prompts: [user("echo both", 1)],
      context: {
        messages: [],
        tools: [
          echo(
            {
              "tool-1": [{ wait: "go" }, { return: result("first") }],
              "tool-2": [{ open: "go" }, { return: result("second") }],
            },
            { executionMode: "parallel" },
          ),
        ],
      },
      responses: [
        toolUse(
          call("tool-1", "echo", { value: "first" }),
          call("tool-2", "echo", { value: "second" }),
        ),
        reply("done"),
      ],
    }),
  ],
  [
    "tool-throws",
    loop({
      prompts: [user("fail", 1)],
      context: { messages: [], tools: [echo({ "tool-1": [{ throw: "boom" }] })] },
      responses: [toolUse(call("tool-1", "echo", { value: "x" })), reply("sorry")],
    }),
  ],
  [
    "tool-returns-is-error",
    loop({
      prompts: [user("fail softly", 1)],
      context: {
        messages: [],
        tools: [
          echo({
            "tool-1": [
              { return: { content: [text("bad")], details: { partial: true }, isError: true } },
            ],
          }),
        ],
      },
      responses: [toolUse(call("tool-1", "echo", { value: "x" })), reply("noted")],
    }),
  ],
  [
    "validation-wrong-type",
    loop({
      prompts: [user("echo", 1)],
      context: { messages: [], tools: [echo()] },
      responses: [toolUse(call("tool-1", "echo", { value: { nested: true } })), reply("retry")],
    }),
  ],
  [
    "validation-missing-property",
    loop({
      prompts: [user("echo", 1)],
      context: { messages: [], tools: [echo()] },
      responses: [toolUse(call("tool-1", "echo", {})), reply("retry")],
    }),
  ],
  [
    "validation-extra-property-closed-schema",
    loop({
      prompts: [user("echo", 1)],
      context: {
        messages: [],
        tools: [echo(undefined, { parameters: { ...stringSchema, additionalProperties: false } })],
      },
      responses: [toolUse(call("tool-1", "echo", { value: "a", extra: 1 })), reply("retry")],
    }),
  ],
  [
    "validation-extra-property-open-schema",
    loop({
      prompts: [user("echo", 1)],
      context: { messages: [], tools: [echo()] },
      responses: [toolUse(call("tool-1", "echo", { value: "a", extra: 1 })), reply("ok")],
    }),
  ],
  [
    "validation-coercible-values",
    loop({
      prompts: [user("count", 1)],
      context: {
        messages: [],
        tools: [
          tool("count", {
            parameters: {
              type: "object",
              properties: {
                n: { type: "number" },
                flag: { type: "boolean" },
                tags: { type: "array", items: { type: "string" } },
                label: { type: "string" },
              },
              required: ["n"],
            },
          }),
        ],
      },
      responses: [
        toolUse(call("tool-1", "count", { n: "42", flag: "true", tags: "one", label: 7 })),
        reply("ok"),
      ],
    }),
  ],
  [
    "unknown-tool",
    loop({
      prompts: [user("call missing", 1)],
      context: { messages: [], tools: [echo()] },
      responses: [toolUse(call("tool-1", "missing", {})), reply("ok")],
    }),
  ],
  [
    "prepare-arguments-shim",
    loop({
      prompts: [user("edit something", 1)],
      context: {
        messages: [],
        tools: [
          tool("edit", {
            prepareArguments: "editCompat",
            parameters: {
              type: "object",
              properties: {
                edits: {
                  type: "array",
                  items: {
                    type: "object",
                    properties: { oldText: { type: "string" }, newText: { type: "string" } },
                    required: ["oldText", "newText"],
                  },
                },
              },
              required: ["edits"],
            },
          }),
        ],
      },
      responses: [
        toolUse(call("tool-1", "edit", { oldText: "before", newText: "after" })),
        reply("done"),
      ],
    }),
  ],
  [
    "before-tool-call-mutates-args-without-revalidation",
    loop({
      prompts: [user("echo something", 1)],
      context: { messages: [], tools: [echo()] },
      hooks: { beforeToolCall: { "tool-1": { setArgs: { value: 123 } } } },
      responses: [toolUse(call("tool-1", "echo", { value: "hello" })), reply("done")],
    }),
  ],
  [
    "before-tool-call-blocks-first-parallel",
    loop({
      prompts: [user("echo both", 1)],
      context: { messages: [], tools: [echo()] },
      hooks: { beforeToolCall: { "tool-1": { block: true, reason: "Blocked first" } } },
      responses: [
        toolUse(
          call("tool-1", "echo", { value: "first" }),
          call("tool-2", "echo", { value: "second" }),
        ),
        reply("done"),
      ],
    }),
  ],
  [
    "before-tool-call-blocks-default-reason",
    loop({
      prompts: [user("echo", 1)],
      config: { toolExecution: "sequential" },
      context: { messages: [], tools: [echo()] },
      hooks: { beforeToolCall: { "tool-1": { block: true } } },
      responses: [toolUse(call("tool-1", "echo", { value: "x" })), reply("done")],
    }),
  ],
  [
    "after-tool-call-replaces-content-drops-structured",
    loop({
      prompts: [user("echo", 1)],
      context: {
        messages: [],
        tools: [
          echo({
            "tool-1": [
              { return: result("original", { structuredContent: { value: "original" } }) },
            ],
            "tool-2": [
              { return: result("original", { structuredContent: { value: "original" } }) },
            ],
            "tool-3": [
              { return: result("original", { structuredContent: { value: "original" } }) },
            ],
            "tool-4": [
              { return: result("original", { structuredContent: { value: "original" } }) },
            ],
          }),
        ],
      },
      hooks: {
        afterToolCall: {
          "tool-1": { content: [text("redacted")] },
          "tool-2": { structuredContent: { value: "replaced" } },
          "tool-3": {
            content: [text("redacted")],
            structuredContent: { value: "both" },
            isError: true,
          },
          "tool-4": { details: { note: "kept" } },
        },
      },
      responses: [
        toolUse(
          call("tool-1", "echo", { value: "a" }),
          call("tool-2", "echo", { value: "b" }),
          call("tool-3", "echo", { value: "c" }),
          call("tool-4", "echo", { value: "d" }),
        ),
        reply("done"),
      ],
    }),
  ],
  [
    "after-tool-call-terminates-batch",
    loop({
      prompts: [user("echo", 1)],
      context: { messages: [], tools: [echo()] },
      hooks: { afterToolCall: { "tool-1": { terminate: true } } },
      responses: [toolUse(call("tool-1", "echo", { value: "hello" })), reply("should not run")],
    }),
  ],
  [
    "terminate-all-results-stops",
    loop({
      prompts: [user("echo", 1)],
      context: {
        messages: [],
        tools: [echo({ "tool-1": [{ return: result("echoed: hello", { terminate: true }) }] })],
      },
      responses: [toolUse(call("tool-1", "echo", { value: "hello" })), reply("should not run")],
    }),
  ],
  [
    "blocked-terminate-stops",
    loop({
      prompts: [user("echo", 1)],
      context: { messages: [], tools: [echo()] },
      hooks: {
        beforeToolCall: { "tool-1": { block: true, reason: "Blocked by policy", terminate: true } },
      },
      responses: [toolUse(call("tool-1", "echo", { value: "hello" })), reply("should not run")],
    }),
  ],
  [
    "mixed-terminate-continues",
    loop({
      prompts: [user("echo both", 1)],
      context: { messages: [], tools: [echo()] },
      hooks: {
        beforeToolCall: { "tool-1": { block: true, reason: "Blocked first", terminate: true } },
      },
      responses: [
        toolUse(
          call("tool-1", "echo", { value: "first" }),
          call("tool-2", "echo", { value: "second" }),
        ),
        reply("done"),
      ],
    }),
  ],
  [
    "parallel-partial-terminate-continues",
    loop({
      prompts: [user("echo both", 1)],
      context: {
        messages: [],
        tools: [
          echo({
            "tool-1": [{ return: result("first", { terminate: true }) }],
            "tool-2": [{ return: result("second", { terminate: false }) }],
          }),
        ],
      },
      responses: [
        toolUse(
          call("tool-1", "echo", { value: "first" }),
          call("tool-2", "echo", { value: "second" }),
        ),
        reply("done"),
      ],
    }),
  ],
  [
    "tool-partial-updates-sequential",
    loop({
      prompts: [user("progress", 1)],
      config: { toolExecution: "sequential" },
      context: {
        messages: [],
        tools: [
          echo({
            "tool-1": [
              { update: { content: [text("25%")], details: { progress: 25 } } },
              { update: { content: [text("75%")], details: { progress: 75 } } },
              { return: result("done") },
            ],
          }),
        ],
      },
      responses: [toolUse(call("tool-1", "echo", { value: "x" })), reply("finished")],
    }),
  ],
  [
    "tool-partial-updates-parallel",
    loop({
      prompts: [user("progress", 1)],
      context: {
        messages: [],
        tools: [
          echo({
            "tool-2": [
              { update: { content: [text("one")], details: { step: 1 } } },
              { update: { content: [text("two")], details: { step: 2 } } },
              { return: result("two done") },
            ],
          }),
        ],
      },
      hooks: { beforeToolCall: { "tool-1": { block: true, reason: "not now" } } },
      responses: [
        toolUse(call("tool-1", "echo", { value: "a" }), call("tool-2", "echo", { value: "b" })),
        reply("finished"),
      ],
    }),
  ],
  [
    "steering-during-tool-one-at-a-time",
    loop({
      prompts: [user("start", 1)],
      config: { toolExecution: "sequential" },
      hooks: { steering: { mode: "one-at-a-time" } },
      context: {
        messages: [],
        tools: [
          echo({
            "tool-1": [
              { steer: user("interrupt 1", 10) },
              { steer: user("interrupt 2", 11) },
              { echoArgs: true },
            ],
          }),
        ],
      },
      responses: [
        toolUse(
          call("tool-1", "echo", { value: "first" }),
          call("tool-2", "echo", { value: "second" }),
        ),
        reply("handled 1"),
        reply("handled 2"),
      ],
    }),
  ],
  [
    "steering-during-tool-all",
    loop({
      prompts: [user("start", 1)],
      hooks: { steering: { mode: "all" } },
      context: {
        messages: [],
        tools: [
          echo({
            "tool-1": [
              { steer: user("interrupt 1", 10) },
              { steer: user("interrupt 2", 11) },
              { echoArgs: true },
            ],
          }),
        ],
      },
      responses: [toolUse(call("tool-1", "echo", { value: "first" })), reply("handled both")],
    }),
  ],
  [
    "steering-queued-before-start",
    loop({
      prompts: [user("start", 1)],
      hooks: { steering: { mode: "one-at-a-time", initial: [user("early", 2)] } },
      responses: [reply("saw both")],
    }),
  ],
  [
    "follow-up-one-at-a-time",
    loop({
      prompts: [user("start", 1)],
      hooks: {
        followUp: { mode: "one-at-a-time", initial: [user("later 1", 2), user("later 2", 3)] },
      },
      responses: [reply("first"), reply("second"), reply("third")],
    }),
  ],
  [
    "follow-up-all",
    loop({
      prompts: [user("start", 1)],
      hooks: { followUp: { mode: "all", initial: [user("later 1", 2), user("later 2", 3)] } },
      responses: [reply("first"), reply("second")],
    }),
  ],
  [
    "follow-up-queued-during-tool",
    loop({
      prompts: [user("start", 1)],
      hooks: { followUp: { mode: "one-at-a-time" } },
      context: {
        messages: [],
        tools: [echo({ "tool-1": [{ followUp: user("after", 10) }, { echoArgs: true }] })],
      },
      responses: [
        toolUse(call("tool-1", "echo", { value: "x" })),
        reply("tool done"),
        reply("after done"),
      ],
    }),
  ],
  [
    "abort-during-model-streaming",
    loop({
      prompts: [user("count slowly", 1)],
      responses: [
        {
          script: {
            timestamp: 3_000_000,
            ops: [
              { op: "start" },
              { op: "text_start" },
              { op: "text_delta", delta: "One, two" },
              { op: "abort" },
              { op: "waitAbort" },
              { op: "error", reason: "aborted", errorMessage: "Request was aborted" },
            ],
          },
        },
      ],
    }),
  ],
  [
    "abort-during-tool",
    loop({
      prompts: [user("run", 1)],
      context: {
        messages: [],
        tools: [
          echo({ "tool-1": [{ abort: true }, { waitAbort: true }, { throw: "interrupted" }] }),
        ],
      },
      responses: [toolUse(call("tool-1", "echo", { value: "x" })), reply("never streamed")],
    }),
  ],
  [
    "abort-mid-batch-sequential",
    loop({
      prompts: [user("run three", 1)],
      context: {
        messages: [],
        tools: [
          tool("slow", {
            executionMode: "sequential",
            steps: { "tool-1": [{ abort: true }, { throw: "interrupted" }] },
          }),
        ],
      },
      responses: [
        toolUse(
          call("tool-1", "slow", { value: "first" }),
          call("tool-2", "slow", { value: "second" }),
          call("tool-3", "slow", { value: "third" }),
        ),
        abortedScript(),
      ],
    }),
  ],
  [
    "abort-mid-batch-parallel-during-before-tool-call",
    loop({
      prompts: [user("run three", 1)],
      context: { messages: [], tools: [tool("slow")] },
      hooks: { beforeToolCall: { "tool-2": { abort: true } } },
      responses: [
        toolUse(
          call("tool-1", "slow", { value: "first" }),
          call("tool-2", "slow", { value: "second" }),
          call("tool-3", "slow", { value: "third" }),
        ),
        abortedScript(),
      ],
    }),
  ],
  [
    "abort-between-turns",
    loop({
      prompts: [user("run", 1)],
      context: { messages: [], tools: [echo()] },
      hooks: { prepareNextTurn: [{ abort: true }] },
      responses: [toolUse(call("tool-1", "echo", { value: "x" })), reply("never streamed")],
    }),
  ],
  [
    "abort-before-first-token",
    loop({
      prompts: [user("hi", 1)],
      responses: [{ fauxAbortThen: response([text("never streamed")]) }],
    }),
  ],
  [
    "provider-error-mid-stream",
    loop({
      prompts: [user("hi", 1)],
      responses: [
        { faux: response([text("Partial answer before the failure")], "error", "rate limited") },
      ],
    }),
  ],
  [
    "provider-error-before-first-token",
    loop({ prompts: [user("hi", 1)], responses: [{ fauxThrow: "connection refused" }] }),
  ],
  ["no-scripted-response", loop({ prompts: [user("hi", 1)], responses: [] })],
  [
    "length-stop-with-tool-calls",
    loop({
      prompts: [user("echo something", 1)],
      context: { messages: [], tools: [echo()] },
      responses: [
        {
          faux: response(
            [call("tool-1", "echo", { value: "hel" }), call("tool-2", "echo", { value: "x" })],
            "length",
          ),
        },
        reply("done"),
      ],
    }),
  ],
  [
    "length-stop-text-only",
    loop({
      prompts: [user("write", 1)],
      responses: [{ faux: response([text("A long answer that was cut")], "length") }],
    }),
  ],
  [
    "transform-context-before-convert",
    loop({
      prompts: [user("new message", 5)],
      context: {
        messages: [
          user("old message 1", 1),
          assistant([text("old response 1")]),
          user("old message 2", 3),
          assistant([text("old response 2")]),
        ],
        tools: [],
      },
      hooks: { transformContext: { keepLast: 2 } },
      responses: [reply("Response")],
    }),
  ],
  [
    "convert-to-llm-custom-messages",
    loop({
      prompts: [user("Hello", 2)],
      context: {
        messages: [
          {
            role: "notification",
            text: "This is a notification",
            timestamp: 1,
          },
        ],
        tools: [],
      },
      hooks: { convertToLlm: "custom-to-user" },
      responses: [reply("Response")],
    }),
  ],
  [
    "empty-assistant-message",
    loop({ prompts: [user("say nothing", 1)], responses: [{ faux: response([]) }] }),
  ],
  [
    "finish-turn-after-tool-results",
    loop({
      prompts: [user("echo", 1)],
      context: {
        messages: [],
        tools: [echo({ "tool-1": [{ return: result("hello", { terminate: true }) }] })],
      },
      hooks: { finishTurn: [null] },
      responses: [toolUse(call("tool-1", "echo", { value: "hello" }))],
    }),
  ],
  [
    "finish-turn-error-is-hard-exit",
    loop({
      prompts: [user("run", 1)],
      hooks: {
        finishTurn: ["continue"],
        followUp: { mode: "one-at-a-time", initial: [user("queued", 2)] },
      },
      responses: [{ faux: response([], "error", "error") }],
    }),
  ],
  [
    "finish-turn-aborted-is-hard-exit",
    loop({
      prompts: [user("run", 1)],
      hooks: {
        finishTurn: ["continue"],
        followUp: { mode: "one-at-a-time", initial: [user("queued", 2)] },
      },
      responses: [abortedScript()],
    }),
  ],
  [
    "finish-turn-end-skips-polling",
    loop({
      prompts: [user("run", 1)],
      context: { messages: [], tools: [echo()] },
      hooks: {
        finishTurn: ["end"],
        prepareNextTurn: [null],
        followUp: { mode: "one-at-a-time", initial: [user("follow up should stay queued", 2)] },
      },
      responses: [toolUse(call("tool-1", "echo", { value: "hello" })), reply("should not run")],
    }),
  ],
  [
    "finish-turn-continue-context-only-request",
    loop({
      prompts: [user("run", 1)],
      hooks: { finishTurn: ["continue", null] },
      responses: [reply("response 1"), reply("response 2")],
    }),
  ],
  [
    "finish-turn-continue-satisfied-by-tool-result",
    loop({
      prompts: [user("run", 1)],
      context: { messages: [], tools: [echo()] },
      hooks: { finishTurn: ["continue", null] },
      responses: [toolUse(call("tool-1", "echo", { value: "x" })), reply("done")],
    }),
  ],
  [
    "finish-turn-continue-satisfied-by-steering",
    loop({
      prompts: [user("run", 1)],
      hooks: {
        finishTurn: ["continue", null],
        prepareRequest: [{ steer: user("steering", 2) }, null],
      },
      responses: [reply("done"), reply("done again")],
    }),
  ],
  [
    "finish-turn-continue-satisfied-by-follow-up",
    loop({
      prompts: [user("run", 1)],
      hooks: {
        finishTurn: ["continue", null],
        followUp: { mode: "one-at-a-time", initial: [user("follow-up", 2)] },
      },
      responses: [reply("done"), reply("done again")],
    }),
  ],
  [
    "prepare-request-replaces-state",
    loop({
      prompts: [user("prompt", 1)],
      hooks: {
        steering: { mode: "one-at-a-time", initial: [user("steering", 2)] },
        prepareRequest: [
          { messages: [user("canonical projection", 3)], model: "faux-2", thinkingLevel: "high" },
        ],
      },
      responses: [reply("done")],
    }),
  ],
  [
    "prepare-request-does-not-poll-steering",
    loop({
      prompts: [user("run", 1)],
      hooks: { prepareRequest: [{ steer: user("late steering", 2) }, null] },
      responses: [reply("done"), reply("done again")],
    }),
  ],
  [
    "prepare-next-turn-appends-system-message",
    loop({
      prompts: [user("echo something", 1)],
      context: { messages: [], tools: [echo()] },
      hooks: {
        prepareNextTurn: [
          {
            messages: [{ role: "system", content: "updated guidance", timestamp: 5 }],
            thinkingLevel: "low",
          },
        ],
      },
      responses: [toolUse(call("tool-1", "echo", { value: "hello" })), reply("done")],
    }),
  ],
  [
    "prepare-next-turn-steering-picked-up",
    loop({
      prompts: [user("run", 1)],
      context: { messages: [], tools: [echo()] },
      hooks: { prepareNextTurn: [{ steer: user("late steering", 2) }] },
      responses: [toolUse(call("tool-1", "echo", { value: "x" })), reply("done")],
    }),
  ],
  [
    "prepare-next-turn-replaces-context-and-model",
    loop({
      prompts: [user("run", 1)],
      context: { messages: [], tools: [echo()] },
      hooks: {
        prepareNextTurn: [{ replaceMessages: [user("compacted summary", 7)], model: "faux-2" }],
      },
      responses: [toolUse(call("tool-1", "echo", { value: "x" })), reply("done")],
    }),
  ],
  [
    "api-key-from-hook",
    loop({
      prompts: [user("hi", 1)],
      config: { apiKey: "config-key" },
      hooks: { getApiKey: "hook-key" },
      responses: [reply("ok")],
    }),
  ],
  [
    "api-key-hook-empty-falls-back",
    loop({
      prompts: [user("hi", 1)],
      config: { apiKey: "config-key" },
      hooks: { getApiKey: "" },
      responses: [reply("ok")],
    }),
  ],
  [
    "session-id-forwarded-with-cache-accounting",
    loop({
      prompts: [user("echo", 1)],
      config: { sessionId: "session-abc" },
      context: { messages: [], tools: [echo()] },
      responses: [toolUse(call("tool-1", "echo", { value: "x" })), reply("done")],
    }),
  ],
  [
    "continue-from-user-tail",
    {
      mode: "continue",
      context: { messages: [user("Hello", 1)], tools: [] },
      responses: [reply("Response")],
    },
  ],
  [
    "continue-from-tool-result-tail",
    {
      mode: "continue",
      context: {
        messages: [
          user("What is 5 + 3?", 1),
          assistant([call("calc-1", "echo", { value: "5 + 3" })], "toolUse"),
          {
            role: "toolResult",
            toolCallId: "calc-1",
            toolName: "echo",
            content: [text("5 + 3 = 8")],
            isError: false,
            timestamp: 3,
          },
        ],
        tools: [echo()],
      },
      responses: [reply("The answer is 8.")],
    },
  ],
  [
    "continue-from-custom-tail",
    {
      mode: "continue",
      context: {
        messages: [{ role: "custom", text: "Hook content", timestamp: 1 }],
        tools: [],
      },
      hooks: { convertToLlm: "custom-to-user" },
      responses: [reply("Response to custom message")],
    },
  ],
  [
    "continue-empty-context",
    { mode: "continue", context: { messages: [], tools: [] }, responses: [] },
  ],
  [
    "continue-from-assistant-tail",
    {
      mode: "continue",
      context: { messages: [user("Hello", 1), assistant([text("Hi")])], tools: [] },
      responses: [],
    },
  ],
];

const runToolCallCases: Array<[string, RunToolCallInput]> = [
  [
    "run-tool-call-validates-hooks-and-failures",
    {
      mode: "runToolCall",
      tools: [
        echo({
          a: [
            { update: { content: [text("partial")], details: {} } },
            { return: { content: [text("a")], details: {}, structuredContent: { value: "a" } } },
          ],
          c: [{ return: { content: [text("c")], details: {} } }],
        }),
        tool("failing", {
          parameters: { type: "object", properties: {} },
          steps: {
            e: [{ return: { content: [text("bad")], details: { partial: true }, isError: true } }],
          },
        }),
      ],
      calls: [
        {
          toolCall: call("a", "echo", { value: "a" }),
          hooks: { beforeToolCall: {}, afterToolCall: {} },
        },
        {
          toolCall: call("b", "echo", { value: { nested: true } }),
          hooks: { beforeToolCall: {}, afterToolCall: {} },
        },
        {
          toolCall: call("c", "echo", { value: "blocked" }),
          hooks: { beforeToolCall: { c: { block: true, reason: "nope" } }, afterToolCall: {} },
        },
        { toolCall: call("d", "missing", {}), hooks: { beforeToolCall: {}, afterToolCall: {} } },
        { toolCall: call("e", "failing", {}), hooks: { beforeToolCall: {}, afterToolCall: {} } },
      ],
    },
  ],
  [
    "run-tool-call-after-hook-structured-content",
    {
      mode: "runToolCall",
      tools: [
        echo({
          x1: [
            {
              return: {
                content: [text("original")],
                details: {},
                structuredContent: { value: "original" },
              },
            },
          ],
          x2: [
            {
              return: {
                content: [text("original")],
                details: {},
                structuredContent: { value: "original" },
              },
            },
          ],
          x3: [
            {
              return: {
                content: [text("original")],
                details: {},
                structuredContent: { value: "original" },
              },
            },
          ],
          x4: [
            {
              return: {
                content: [text("original")],
                details: {},
                structuredContent: { value: "original" },
              },
            },
          ],
        }),
      ],
      calls: [
        {
          toolCall: call("x1", "echo", { value: "original" }),
          hooks: { afterToolCall: { x1: { content: [text("redacted")] } } },
        },
        {
          toolCall: call("x2", "echo", { value: "original" }),
          hooks: { afterToolCall: { x2: { structuredContent: { value: "replaced" } } } },
        },
        {
          toolCall: call("x3", "echo", { value: "original" }),
          hooks: {
            afterToolCall: {
              x3: { content: [text("redacted")], structuredContent: { value: "both" } },
            },
          },
        },
        {
          toolCall: call("x4", "echo", { value: "original" }),
          hooks: { afterToolCall: { x4: { details: { note: "kept" } } } },
        },
      ],
    },
  ],
];

const agentInput = (
  input: Omit<AgentInput, "mode" | "tools" | "responses"> & Partial<AgentInput>,
): AgentInput => ({
  mode: "agent",
  tools: [],
  responses: [],
  ...input,
});

const agentCases: Array<[string, AgentInput]> = [
  ["default-state", agentInput({ options: {}, actions: [] })],
  [
    "initial-system-prompt-and-tools",
    agentInput({
      options: {
        systemPrompt: "You are helpful.",
        model: "faux-1",
        thinkingLevel: "low",
        tools: ["echo"],
      },
      tools: [echo()],
      actions: [],
    }),
  ],
  [
    "initial-messages-start-with-system",
    agentInput({
      options: {
        systemPrompt: "ignored",
        model: "faux-1",
        messages: [{ role: "system", content: "Existing", timestamp: 1 }, user("old", 2)],
      },
      actions: [],
    }),
  ],
  [
    "basic-prompt",
    agentInput({
      options: { systemPrompt: "You are a helpful assistant.", model: "faux-1" },
      actions: [{ prompt: "What is 2+2?" }],
      responses: [reply("4")],
    }),
  ],
  [
    "multi-turn-conversation",
    agentInput({
      options: { systemPrompt: "You are a helpful assistant.", model: "faux-1" },
      actions: [{ prompt: "My name is Alice." }, { prompt: "What is my name?" }],
      responses: [reply("Nice to meet you, Alice."), reply("Your name is Alice.")],
    }),
  ],
  [
    "thinking-preserved",
    agentInput({
      options: { model: "faux-2", thinkingLevel: "medium" },
      actions: [{ prompt: "What is 2+2?" }],
      responses: [{ faux: response([thinking("step by step"), text("4")]) }],
    }),
  ],
  [
    "tool-execution-tracks-state",
    agentInput({
      options: { systemPrompt: "Use the calculator.", model: "faux-1", tools: ["calculate"] },
      tools: [
        tool("calculate", {
          parameters: {
            type: "object",
            properties: { expression: { type: "string" } },
            required: ["expression"],
          },
          steps: { "calc-1": [{ return: { content: [text("123 * 456 = 56088")], details: {} } }] },
        }),
      ],
      actions: [{ prompt: "Calculate 123 * 456" }],
      responses: [
        {
          faux: response(
            [
              text("Let me calculate that."),
              call("calc-1", "calculate", { expression: "123 * 456" }),
            ],
            "toolUse",
          ),
        },
        reply("The result is 56088."),
      ],
    }),
  ],
  [
    "tool-loadout-changes-between-prompts",
    agentInput({
      options: { systemPrompt: "You are helpful.", model: "faux-1", tools: ["first"] },
      tools: [
        tool("first", { parameters: { type: "object", properties: {} } }),
        tool("second", { parameters: { type: "object", properties: {} } }),
      ],
      actions: [
        { prompt: "one" },
        { setTools: ["second"] },
        { prompt: "two" },
        { prompt: "three" },
      ],
      responses: [reply("done"), reply("done"), reply("done")],
    }),
  ],
  [
    "tool-changes-merged-into-pending-system-message",
    agentInput({
      options: { systemPrompt: "You are helpful.", model: "faux-1" },
      tools: [echo()],
      actions: [
        { setTools: ["echo"] },
        {
          promptMessages: [
            {
              role: "system",
              content: "",
              sections: { skills: "<skills>x</skills>" },
              timestamp: 1,
            },
            user("hi", 2),
          ],
        },
      ],
      responses: [reply("done")],
    }),
  ],
  [
    "pending-tool-declarations-rewritten-to-executable-set",
    agentInput({
      options: { systemPrompt: "You are helpful.", model: "faux-1", tools: ["first"] },
      tools: [tool("first", { parameters: { type: "object", properties: {} } })],
      actions: [
        {
          promptMessages: [
            {
              role: "system",
              content: "",
              sections: { note: "<note>x</note>" },
              toolsAdded: [
                {
                  name: "second",
                  description: "second tool",
                  parameters: { type: "object", properties: {} },
                },
              ],
              toolsRemoved: [{ name: "first" }],
              timestamp: 1,
            },
            user("hi", 2),
          ],
        },
      ],
      responses: [reply("done")],
    }),
  ],
  [
    "reset-restores-baseline",
    agentInput({
      options: {
        systemPrompt: "You are helpful.",
        model: "faux-1",
        tools: ["echo"],
        messages: [user("old", 1)],
      },
      tools: [echo()],
      actions: [{ steer: user("queued", 2) }, { reset: true }],
    }),
  ],
  [
    "steering-during-tool-one-at-a-time",
    agentInput({
      options: { model: "faux-1", tools: ["echo"], toolExecution: "sequential" },
      tools: [
        echo({
          "tool-1": [
            { steer: user("steer 1", 10) },
            { steer: user("steer 2", 11) },
            { echoArgs: true },
          ],
        }),
      ],
      actions: [{ prompt: "start" }],
      responses: [
        toolUse(call("tool-1", "echo", { value: "x" }), call("tool-2", "echo", { value: "y" })),
        reply("one"),
        reply("two"),
      ],
    }),
  ],
  [
    "steering-during-tool-all",
    agentInput({
      options: { model: "faux-1", tools: ["echo"], steeringMode: "all" },
      tools: [
        echo({
          "tool-1": [
            { steer: user("steer 1", 10) },
            { steer: user("steer 2", 11) },
            { echoArgs: true },
          ],
        }),
      ],
      actions: [{ prompt: "start" }],
      responses: [toolUse(call("tool-1", "echo", { value: "x" })), reply("both")],
    }),
  ],
  [
    "follow-up-during-run",
    agentInput({
      options: { model: "faux-1", tools: ["echo"], followUpMode: "all" },
      tools: [
        echo({
          "tool-1": [
            { followUp: user("later 1", 10) },
            { followUp: user("later 2", 11) },
            { echoArgs: true },
          ],
        }),
      ],
      actions: [{ prompt: "start" }],
      responses: [
        toolUse(call("tool-1", "echo", { value: "x" })),
        reply("tool done"),
        reply("later done"),
      ],
    }),
  ],
  [
    "continue-assistant-tail-drains-follow-up",
    agentInput({
      options: { model: "faux-1" },
      actions: [
        { replaceMessages: [user("Initial", 1), assistant([text("Initial response")])] },
        { followUp: user("Queued follow-up", 3) },
        { continue: true },
      ],
      responses: [reply("Processed")],
    }),
  ],
  [
    "continue-assistant-tail-steering-one-at-a-time",
    agentInput({
      options: { model: "faux-1" },
      actions: [
        { replaceMessages: [user("Initial", 1), assistant([text("Initial response")])] },
        { steer: user("Steering 1", 3) },
        { steer: user("Steering 2", 4) },
        { continue: true },
      ],
      responses: [reply("Processed"), reply("Processed")],
    }),
  ],
  [
    "continue-assistant-tail-steering-all",
    agentInput({
      options: { model: "faux-1", steeringMode: "all" },
      actions: [
        { replaceMessages: [user("Initial", 1), assistant([text("Initial response")])] },
        { steer: user("Steering 1", 3) },
        { steer: user("Steering 2", 4) },
        { continue: true },
      ],
      responses: [reply("Processed")],
    }),
  ],
  [
    "continue-assistant-tail-without-queue-fails",
    agentInput({
      options: { model: "faux-1" },
      actions: [
        { replaceMessages: [user("Initial", 1), assistant([text("Initial response")])] },
        { continue: true },
      ],
    }),
  ],
  [
    "continue-empty-context-keeps-queues",
    agentInput({
      options: { model: "faux-1" },
      actions: [
        { steer: user("steering", 1) },
        { followUp: user("follow-up", 2) },
        { continue: true },
      ],
    }),
  ],
  [
    "continue-system-only-context-keeps-queues",
    agentInput({
      options: {
        model: "faux-1",
        messages: [{ role: "system", content: "system only", timestamp: 1 }],
      },
      actions: [
        { steer: user("steering", 2) },
        { followUp: user("follow-up", 3) },
        { continue: true },
      ],
    }),
  ],
  [
    "continue-user-tail-defers-follow-up",
    agentInput({
      options: { model: "faux-1", messages: [user("existing user", 1)] },
      actions: [{ followUp: user("follow-up", 2) }, { continue: true }],
      responses: [reply("done"), reply("done")],
    }),
  ],
  [
    "continue-tool-result-tail-defers-follow-up",
    agentInput({
      options: {
        model: "faux-1",
        messages: [
          user("existing user", 1),
          assistant([call("call-1", "noop", {})], "toolUse"),
          {
            role: "toolResult",
            toolCallId: "call-1",
            toolName: "noop",
            content: [text("done")],
            isError: false,
            timestamp: 3,
          },
        ],
      },
      actions: [{ followUp: user("follow-up", 4) }, { continue: true }],
      responses: [reply("done"), reply("done")],
    }),
  ],
  [
    "continue-polls-steering-one-at-a-time",
    agentInput({
      options: { model: "faux-1", messages: [user("existing", 1)] },
      actions: [{ steer: user("first", 2) }, { steer: user("second", 3) }, { continue: true }],
      responses: [reply("done"), reply("done")],
    }),
  ],
  [
    "continue-polls-steering-all",
    agentInput({
      options: { model: "faux-1", messages: [user("existing", 1)], steeringMode: "all" },
      actions: [{ steer: user("first", 2) }, { steer: user("second", 3) }, { continue: true }],
      responses: [reply("done")],
    }),
  ],
  [
    "continue-steering-ahead-of-follow-up",
    agentInput({
      options: { model: "faux-1", messages: [user("existing", 1)] },
      actions: [
        { steer: user("steering", 2) },
        { followUp: user("follow-up", 3) },
        { continue: true },
      ],
      responses: [reply("done"), reply("done")],
    }),
  ],
  [
    "queues-kept-on-error-response",
    agentInput({
      options: { model: "faux-1" },
      hooks: { finishTurn: ["continue"] },
      actions: [{ followUp: user("follow-up", 1) }, { prompt: "start" }],
      responses: [
        {
          script: {
            timestamp: 4_000_000,
            ops: [
              { op: "steer", message: user("steering", 2) },
              { op: "error", reason: "error", errorMessage: "error" },
            ],
          },
        },
      ],
    }),
  ],
  [
    "queues-kept-on-aborted-response",
    agentInput({
      options: { model: "faux-1" },
      hooks: { finishTurn: ["continue"] },
      actions: [{ followUp: user("follow-up", 1) }, { prompt: "start" }],
      responses: [
        {
          script: {
            timestamp: 4_000_000,
            ops: [
              { op: "steer", message: user("steering", 2) },
              { op: "error", reason: "aborted", errorMessage: "aborted" },
            ],
          },
        },
      ],
    }),
  ],
  [
    "queues-kept-when-finish-turn-ends",
    agentInput({
      options: { model: "faux-1" },
      hooks: { finishTurn: ["end"] },
      actions: [{ followUp: user("follow-up", 1) }, { prompt: "start" }],
      responses: [
        {
          script: {
            timestamp: 4_000_000,
            ops: [
              { op: "start" },
              { op: "steer", message: user("steering", 2) },
              { op: "text_start" },
              { op: "text_delta", delta: "done" },
              { op: "text_end" },
              { op: "done", reason: "stop" },
            ],
          },
        },
      ],
    }),
  ],
  [
    "finish-turn-end-through-options",
    agentInput({
      options: { model: "faux-1", tools: ["noop"] },
      tools: [tool("noop", { parameters: { type: "object", properties: {} } })],
      hooks: { finishTurn: ["end"] },
      actions: [{ prompt: "start" }],
      responses: [toolUse(call("tool-1", "noop", {})), reply("should not run")],
    }),
  ],
  [
    "peek-queued-messages",
    agentInput({
      options: { model: "faux-1", steeringMode: "one-at-a-time", followUpMode: "all" },
      actions: [
        { steer: user("first steering", 1) },
        { steer: user("second steering", 2) },
        { followUp: user("follow-up", 3) },
        { followUp: user("follow-up 2", 4) },
      ],
    }),
  ],
  [
    "abort-during-streaming",
    agentInput({
      options: { model: "faux-1" },
      actions: [{ prompt: "Count slowly from 1 to 20." }],
      responses: [
        {
          script: {
            timestamp: 5_000_000,
            ops: [
              { op: "start" },
              { op: "text_start" },
              { op: "text_delta", delta: "1, 2, 3" },
              { op: "abort" },
              { op: "waitAbort" },
              { op: "error", reason: "aborted", errorMessage: "Request was aborted" },
            ],
          },
        },
      ],
    }),
  ],
  [
    "agent-calls-rejected-while-running",
    agentInput({
      options: { model: "faux-1", tools: ["echo"] },
      tools: [
        echo({
          "tool-1": [
            { agentCall: "prompt" },
            { agentCall: "continue" },
            { agentCall: "reset" },
            { echoArgs: true },
          ],
        }),
      ],
      actions: [{ prompt: "start" }],
      responses: [toolUse(call("tool-1", "echo", { value: "x" })), reply("done")],
    }),
  ],
  [
    "session-id-forwarded-and-updated",
    agentInput({
      options: { model: "faux-1", sessionId: "session-abc" },
      actions: [{ prompt: "hello" }, { setSessionId: "session-def" }, { prompt: "hello again" }],
      responses: [reply("ok"), reply("ok")],
    }),
  ],
  [
    "model-and-thinking-level-changes",
    agentInput({
      options: { model: "faux-1" },
      actions: [
        { prompt: "one" },
        { setModel: "faux-2" },
        { setThinkingLevel: "high" },
        { prompt: "two" },
      ],
      responses: [reply("first"), { faux: response([thinking("hmm"), text("second")]) }],
    }),
  ],
  [
    "prepare-next-turn-with-context",
    agentInput({
      options: { model: "faux-1", tools: ["noop"] },
      tools: [tool("noop", { parameters: { type: "object", properties: {} } })],
      hooks: {
        prepareNextTurn: [
          { messages: [{ role: "system", content: "next turn guidance", timestamp: 9 }] },
        ],
      },
      actions: [{ prompt: "start" }],
      responses: [toolUse(call("tool-1", "noop", {})), reply("done")],
    }),
  ],
];

const cases: Case[] = [];
for (const [name, input] of loopCases) {
  const expected = await runLoopCase(input);
  cases.push({ name, input, expected, classes: ["wall-clock", "key-order"] });
}
for (const [name, input] of runToolCallCases) {
  cases.push({
    name,
    input,
    expected: await runToolCallCase(input),
    classes: ["wall-clock", "key-order"],
  });
}
const loopVectors = cases.splice(0);
for (const [name, input] of agentCases) {
  cases.push({
    name,
    input,
    expected: await runAgentCase(input),
    classes: ["wall-clock", "key-order"],
  });
}

const write = (path: string, entries: Case[]): void => {
  writeFileSync(
    path,
    `${JSON.stringify(
      {
        generator: {
          script: "scripts/parity/generate-agent.ts",
          node: process.version,
          upstream: "@earendil-works/pi-agent-core@1.10.0",
        },
        cases: entries,
      },
      null,
      2,
    )}\n`,
  );
  console.log(`${path}: ${entries.length} cases`);
};

mkdirSync("vectors/agent", { recursive: true });
write("vectors/agent/loop.json", loopVectors);
write("vectors/agent/agent.json", cases);

// AGENT-PROXY vectors: byte-split mock fetch responses driven through upstream `streamProxy`.
// The captured request proves the exact proxy envelope; events snapshot `partial.content` at emit
// time because upstream mutates one partial object. Wall-clock timestamps are masked by `mask`.

type ProxyVectorCase = {
  name: string;
  body: string;
  status?: number;
  statusText?: string;
};

const proxyModel: Model<string> = {
  id: "faux-1",
  name: "Faux",
  api: "faux",
  provider: "faux",
  baseUrl: "https://provider.invalid",
  input: ["text"],
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  reasoning: false,
  contextWindow: 128_000,
  maxTokens: 16_384,
};
const proxyContext = { messages: [{ role: "user" as const, content: "hi", timestamp: 1 }] };
const proxyUsage = {
  input: 3,
  output: 2,
  cacheRead: 1,
  cacheWrite: 0,
  totalTokens: 6,
  cost: { input: 0.1, output: 0.2, cacheRead: 0.01, cacheWrite: 0, total: 0.31 },
};
const proxyLine = (event: Record<string, unknown>): string => `data: ${JSON.stringify(event)}`;
const proxyDone = (reason: "stop" | "length" | "toolUse"): string =>
  proxyLine({
    type: "done",
    reason,
    usage: proxyUsage,
    providerThinkingLevel: "high",
  });

const proxyFullFlow = [
  proxyLine({ type: "start" }),
  proxyLine({ type: "text_start", contentIndex: 0 }),
  proxyLine({ type: "text_delta", contentIndex: 0, delta: "Hel" }),
  proxyLine({ type: "text_delta", contentIndex: 0, delta: "lo" }),
  proxyLine({ type: "text_end", contentIndex: 0, contentSignature: "text-signature" }),
  proxyLine({ type: "thinking_start", contentIndex: 1 }),
  proxyLine({ type: "thinking_delta", contentIndex: 1, delta: "think" }),
  proxyLine({ type: "thinking_end", contentIndex: 1, contentSignature: "thinking-signature" }),
  proxyLine({ type: "toolcall_start", contentIndex: 2, id: "call-1", toolName: "write" }),
  proxyLine({
    type: "toolcall_delta",
    contentIndex: 2,
    delta: JSON.stringify({ path: "a.ts", content: "partial" }),
  }),
  proxyLine({
    type: "toolcall_end",
    contentIndex: 2,
    toolCall: {
      type: "toolCall",
      id: "call-1",
      name: "write",
      arguments: { path: "a.ts", content: "final" },
      namespace: "dynamic_tools",
    },
  }),
  proxyDone("toolUse"),
].join("\n\n");

const proxyArgumentParts = (path: string, content: string, mode: string): string[] => [
  `{"path":"${path}`,
  `.ts","content":"${content}`,
  `","mode":"${mode}"}`,
];
const firstArgumentParts = proxyArgumentParts("a", "alpha", "fast");
const secondArgumentParts = proxyArgumentParts("b", "beta", "slow");
const proxyInterleavedToolReplay = [
  proxyLine({ type: "start" }),
  proxyLine({ type: "toolcall_start", contentIndex: 0, id: "first-call", toolName: "write" }),
  proxyLine({ type: "toolcall_start", contentIndex: 1, id: "second-call", toolName: "edit" }),
  proxyLine({ type: "toolcall_delta", contentIndex: 0, delta: firstArgumentParts[0] }),
  proxyLine({ type: "toolcall_delta", contentIndex: 1, delta: secondArgumentParts[0] }),
  proxyLine({ type: "toolcall_delta", contentIndex: 0, delta: firstArgumentParts[1] }),
  proxyLine({ type: "toolcall_delta", contentIndex: 1, delta: secondArgumentParts[1] }),
  proxyLine({ type: "toolcall_delta", contentIndex: 0, delta: firstArgumentParts[2] }),
  proxyLine({ type: "toolcall_delta", contentIndex: 1, delta: secondArgumentParts[2] }),
  proxyLine({
    type: "toolcall_end",
    contentIndex: 0,
    toolCall: {
      type: "toolCall",
      id: "first-call",
      name: "write",
      arguments: { path: "a-final.ts", content: "alpha-final", mode: "fast" },
    },
  }),
  proxyLine({
    type: "toolcall_end",
    contentIndex: 1,
    toolCall: {
      type: "toolCall",
      id: "second-call",
      name: "edit",
      arguments: { path: "b-final.ts", content: "beta-final", mode: "slow" },
    },
  }),
  proxyDone("toolUse"),
].join("\n");

const proxyCases: ProxyVectorCase[] = [
  { name: "full-flow", body: proxyFullFlow },
  { name: "interleaved-tool-replay", body: proxyInterleavedToolReplay },
  {
    name: "server-error-terminal",
    body: [
      proxyLine({ type: "start" }),
      proxyLine({
        type: "error",
        reason: "error",
        errorMessage: "backend failed",
        usage: proxyUsage,
        providerThinkingLevel: "low",
      }),
    ].join("\n"),
  },
  { name: "empty-eof", body: "" },
  {
    name: "unknown-event",
    body: [
      proxyLine({ type: "future-event", x: 1 }),
      proxyLine({ type: "start" }),
      proxyDone("stop"),
    ].join("\n"),
  },
  {
    name: "permission-refusal",
    status: 403,
    statusText: "Forbidden",
    body: JSON.stringify({ error: "permission denied" }),
  },
  {
    name: "status-fallback",
    status: 503,
    statusText: "Service Unavailable",
    body: "plain failure",
  },
];

function proxyByteStream(body: string): ReadableStream<Uint8Array> {
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const byte of new TextEncoder().encode(body)) {
        controller.enqueue(Uint8Array.of(byte));
      }
      controller.close();
    },
  });
}

async function captureProxyCase(test: ProxyVectorCase) {
  const requests: Json[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (_input, init) => {
    requests.push(
      mask({
        method: init?.method,
        headers: Object.fromEntries(new Headers(init?.headers)),
        body: typeof init?.body === "string" ? init.body : null,
      }),
    );
    return new Response(proxyByteStream(test.body), {
      status: test.status ?? 200,
      statusText: test.statusText ?? "",
    });
  };
  try {
    const extras = {
      apiKey: "provider-key",
      env: { PROVIDER_ENV: "secret" },
      timeoutMs: 5000,
      maxRetries: 9,
      maxRetryDelayMs: 1234,
      toolChoice: "auto",
    };
    const options = {
      temperature: 0.25,
      samplingParams: { top_p: 0.5, nested: { keep: true } },
      maxTokens: 321,
      reasoning: "high" as const,
      cacheRetention: "long" as const,
      sessionId: "session-1",
      disableContinuation: true,
      headers: { "x-trace": "abc", "x-null": null },
      metadata: { trace: "meta" },
      transport: "websocket-cached" as const,
      thinkingBudgets: { minimal: 11, low: 22, medium: 33, high: 44 },
      authToken: "synthetic-proxy-token",
      proxyUrl: "http://proxy.test",
      ...extras,
    };
    const result = streamProxy(proxyModel, normalizeContext(proxyContext), options);
    const events: Json[] = [];
    const push = result.push.bind(result);
    result.push = (event) => {
      const record: Record<string, Json> = { type: event.type };
      if ("contentIndex" in event) {
        record["contentIndex"] = event.contentIndex;
      }
      if ("delta" in event) {
        record["delta"] = event.delta;
      }
      if ("content" in event) {
        record["content"] = mask(event.content);
      }
      if ("toolCall" in event) {
        record["toolCall"] = mask(event.toolCall);
      }
      if ("reason" in event) {
        record["reason"] = event.reason;
      }
      if ("partial" in event) {
        record["partialContent"] = mask(event.partial.content);
      }
      if ("message" in event) {
        record["message"] = mask(event.message);
      }
      if ("error" in event) {
        record["error"] = mask(event.error);
      }
      events.push(record);
      push(event);
    };
    const message = mask(await result.result());
    return { ...test, requests, events, message, classes: ["wall-clock"] };
  } finally {
    globalThis.fetch = originalFetch;
  }
}

const proxyCaptures = [];
for (const test of proxyCases) {
  proxyCaptures.push(await captureProxyCase(test));
}
writeFileSync(
  "vectors/agent/proxy.json",
  `${JSON.stringify(
    {
      generator: {
        script: "scripts/parity/generate-agent.ts",
        node: process.version,
        upstream: "@earendil-works/pi-agent-core@1.10.0",
      },
      model: proxyModel,
      context: proxyContext,
      cases: proxyCaptures,
    },
    null,
    2,
  )}\n`,
);
console.log(`vectors/agent/proxy.json: ${proxyCaptures.length} cases`);
