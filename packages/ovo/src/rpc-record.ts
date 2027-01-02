import type * as Wire from "./protocol.gen.ts";

// Only JSON.parse output enters here. Check even optional fields against the generated
// contract, but preserve additional JSON properties (notably custom roles and models).
type Check<T> = (value: unknown) => value is T;
type Fields<T> = {
  [K in keyof T as string extends K ? never : T[K] extends undefined ? never : K]-?: Check<T[K]>;
};
type Command = Wire.RpcCommand["type"];
type ResponseData = {
  [R in Extract<Wire.RpcResponse, { success: true }> as R["command"]]: R["data"];
};
export type RpcData<K extends Command> = ResponseData[K];

const string = (v: unknown): v is string => typeof v === "string";
const bool = (v: unknown): v is boolean => typeof v === "boolean";
const number = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const integer = (v: unknown): v is number => Number.isSafeInteger(v);
const count = (v: unknown): v is number => integer(v) && v >= 0;
const attempt = (v: unknown): v is number => count(v) && v <= 4_294_967_295;
const exitCode = (v: unknown): v is number =>
  integer(v) && v >= -2_147_483_648 && v <= 2_147_483_647;
const absent = (v: unknown): v is undefined => v === undefined;
const json = (v: unknown): v is Wire.Value => v !== undefined;
const record = (v: unknown): v is Record<string, Wire.Value> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

function oneOf<const T extends string>(...values: T[]): Check<T> {
  return (v): v is T => values.some((value) => value === v);
}
function list<T>(check: Check<T>): Check<T[]> {
  return (v): v is T[] => Array.isArray(v) && v.every(check);
}
function either<T, U>(a: Check<T>, b: Check<U>): Check<T | U> {
  return (v): v is T | U => a(v) || b(v);
}
function nullable<T>(check: Check<T>) {
  return either(check, (v) => v === null);
}
function optional<T>(check: Check<T>) {
  return either(absent, nullable(check));
}
function shape<T>(fields: Fields<T>): Check<T> {
  const entries = Object.entries<Check<unknown>>(fields);
  return (v): v is T => record(v) && entries.every(([key, check]) => check(v[key]));
}
// Specta marks fields belonging to other event variants as optional `never`.
function payload<T extends Record<string, unknown>>(fields: Fields<T>): Check<T> {
  const matches = shape<T>(fields);
  return (v): v is T =>
    matches(v) && Object.keys(v).every((key) => key === "type" || Object.hasOwn(fields, key));
}

function tagged<T extends { type: string }>(variants: {
  [K in T["type"]]: Check<Omit<Extract<T, { type: K }>, "type">>;
}): Check<T> {
  const checks: Record<string, Check<unknown>> = variants;
  return (v): v is T =>
    record(v) &&
    string(v["type"]) &&
    Object.hasOwn(checks, v["type"]) &&
    checks[v["type"]]?.(v) === true;
}

const level = oneOf("off", "minimal", "low", "medium", "high", "xhigh", "max");
const mode = oneOf("all", "one-at-a-time");
const reason = oneOf("manual", "threshold", "overflow");
const rates = { input: number, output: number, cacheRead: number, cacheWrite: number };
const tokens = { input: count, output: count, cacheRead: count, cacheWrite: count };
const usage = shape<Wire.Usage>({
  ...tokens,
  totalTokens: count,
  cost: shape({ ...rates, total: number, totalFromProvider: optional(bool) }),
  cacheWrite1h: optional(count),
  reasoning: optional(count),
  imageOutput: optional(count),
});
const model = shape<Wire.Model>({
  id: string,
  name: string,
  api: string,
  provider: string,
  baseUrl: string,
  input: list(oneOf("text", "image")),
  inputLimits: optional(
    shape({
      maxRequestBytes: optional(count),
      images: optional(
        shape({
          maxPerMessage: optional(count),
          maxPerRequest: optional(count),
          resize: optional(
            shape({
              maxWidth: optional(count),
              maxHeight: optional(count),
              maxBytes: optional(count),
              jpegQuality: optional(count),
            }),
          ),
        }),
      ),
    }),
  ),
  cost: shape<Wire.ModelCost>({
    ...rates,
    imageOutput: optional(number),
    tiers: optional(list(shape({ ...rates, inputTokensAbove: number }))),
  }),
  headers: optional(record),
  rank: optional(number),
  label: optional(string),
  type: optional(oneOf("chat")),
  reasoning: bool,
  thinkingLevelMap: optional(
    shape<Wire.ThinkingLevelMap>({
      off: optional(string),
      minimal: optional(string),
      low: optional(string),
      medium: optional(string),
      high: optional(string),
      xhigh: optional(string),
      max: optional(string),
    }),
  ),
  promptCache: optional(shape({ short: optional(number), long: optional(number) })),
  contextWindow: count,
  maxTokens: count,
  samplingParams: optional(record),
  samplingParamsByThinkingLevel: optional(record),
  compat: optional(record),
});
const compaction = shape<Wire.CompactionResult>({
  summary: string,
  firstKeptEntryId: string,
  tokensBefore: count,
  estimatedTokensAfter: optional(count),
  usage: optional(usage),
  details: optional(json),
});
const text = shape<Wire.SystemContentBlock>({
  type: oneOf("text"),
  text: string,
  textSignature: optional(string),
});
const image = shape<Wire.RpcImageAttachment>({
  type: oneOf("image"),
  data: string,
  mimeType: string,
});
const blocks = list(either(text, image));
const toolCall = shape<Wire.JsonToolCallBlock>({
  type: oneOf("toolCall"),
  id: string,
  name: string,
  arguments: record,
  thoughtSignature: optional(string),
  namespace: optional(string),
  argumentsError: optional(string),
});
const thinking = shape<Extract<Wire.AssistantContentBlock, { type: "thinking" }>>({
  type: oneOf("thinking"),
  thinking: string,
  thinkingSignature: optional(string),
  redacted: optional(bool),
});
const assistant = shape<Wire.JsonAssistantSnapshot>({
  role: oneOf("assistant"),
  content: list(either(text, either(thinking, toolCall))),
  api: string,
  provider: string,
  model: string,
  usage,
  timestamp: integer,
  stopReason: oneOf("pending", "stop", "length", "toolUse", "error", "aborted", "deferred"),
  providerThinkingLevel: optional(string),
  responseId: optional(string),
  responseModel: optional(string),
  rawStopReason: optional(string),
  errorMessage: optional(string),
  diagnostics: optional(
    list(
      shape<Wire.AssistantMessageDiagnostic>({
        type: string,
        timestamp: integer,
        details: optional(record),
        error: optional(
          shape({
            name: optional(string),
            message: string,
            stack: optional(string),
            code: optional(either(string, number)),
          }),
        ),
      }),
    ),
  ),
  deferred: optional(
    shape({
      provider: string,
      modelId: string,
      api: string,
      id: string,
      expiresAt: optional(integer),
      pollAfterMs: optional(count),
      data: optional(json),
    }),
  ),
  endTurn: optional(bool),
  durationMs: optional(count),
  thinkingLevel: optional(level),
});
const nestedCalls = shape<Wire.NestedToolCalls>({
  complete: bool,
  calls: list(
    shape({
      id: string,
      name: string,
      arguments: optional(record),
      argumentsBytes: optional(count),
      status: oneOf("ok", "error", "unfinished"),
      durationMs: optional(count),
      error: optional(string),
    }),
  ),
});
const toolResult = shape<Wire.JsonToolResultMessage>({
  role: oneOf("toolResult"),
  toolCallId: string,
  toolName: string,
  content: blocks,
  details: optional(json),
  usage: optional(usage),
  isError: bool,
  timestamp: integer,
  durationMs: optional(count),
  nestedCalls: optional(nestedCalls),
});
const sampling = tagged<Wire.ConstrainedSamplingConfig>({
  json_schema: shape({ strict: oneOf("prefer", "require") }),
  grammar: shape({
    variants: shape({ openai_lark: optional(string), openai_regex: optional(string) }),
  }),
});
const system = shape<Wire.SystemMessage>({
  timestamp: integer,
  content: either(string, list(text)),
  sections: optional(record),
  toolsRemoved: optional(list(shape({ name: string }))),
  toolsAdded: optional(
    list(
      shape<Wire.Tool>({
        name: string,
        description: string,
        parameters: record,
        constrainedSampling: optional(either((v) => v === false, sampling)),
      }),
    ),
  ),
});
const user = shape<Wire.UserMessage>({
  timestamp: integer,
  content: either(string, blocks),
});
function message(v: unknown): v is Wire.AgentMessage {
  if (!record(v)) {
    return false;
  }
  switch (v["role"]) {
    case "user":
      return user(v);
    case "system":
      return system(v);
    case "assistant":
      return assistant(v);
    case "toolResult":
      return toolResult(v);
    default:
      return string(v["role"]);
  }
}

const update = tagged<Wire.JsonAssistantMessageEvent>({
  start: record,
  text_start: shape({ contentIndex: count }),
  thinking_start: shape({ contentIndex: count }),
  text_delta: shape({ contentIndex: count, delta: string }),
  thinking_delta: shape({ contentIndex: count, delta: string }),
  text_end: shape({ contentIndex: count, content: string }),
  thinking_end: shape({ contentIndex: count, content: string }),
  toolcall_start: shape({ contentIndex: count, id: string, toolName: string }),
  toolcall_delta: shape({ contentIndex: count, delta: string }),
  toolcall_end: shape({ contentIndex: count, toolCall }),
  done: shape({ reason: oneOf("stop", "length", "toolUse", "deferred"), message: assistant }),
  error: shape({ reason: oneOf("error", "aborted"), error: assistant }),
});
const result = shape<Wire.AgentToolResult>({
  content: either(absent, blocks),
  details: optional(json),
  structuredContent: optional(json),
  usage: optional(usage),
  isError: optional(bool),
  terminate: optional(bool),
  nestedCalls: optional(nestedCalls),
});
const retry = { attempt, maxAttempts: attempt, errorMessage: string };
const tool = { toolCallId: string, toolName: string, parentToolCallId: either(absent, string) };
const queue = { steering: list(string), followUp: list(string) };
const event = tagged<Wire.JsonSessionEvent>({
  agent_start: payload({}),
  agent_end: payload({ messages: list(message), willRetry: bool }),
  turn_start: payload({}),
  turn_end: payload({ message, toolResults: list(toolResult) }),
  message_start: payload({ message }),
  message_update: payload({ usage, assistantMessageEvent: update }),
  message_end: payload({ message }),
  tool_execution_start: payload({ ...tool, args: json }),
  tool_execution_update: payload({ ...tool, args: json, partialResult: result }),
  tool_execution_end: payload({ ...tool, result, isError: bool, durationMs: optional(count) }),
  auto_retry_start: payload({ ...retry, delayMs: count }),
  auto_retry_end: payload({ success: bool, attempt, finalError: optional(string) }),
  entry_appended: payload({ entry: record }),
  thinking_level_changed: payload({ level }),
  compaction_start: payload({ reason }),
  compaction_end: payload({
    reason,
    result: optional(compaction),
    aborted: bool,
    willRetry: bool,
    errorMessage: optional(string),
  }),
  summarization_retry_scheduled: payload({ ...retry, delayMs: number }),
  summarization_retry_attempt_start: either(
    payload<Extract<Wire.SummarizationRetrySource, { source: "branchSummary" }>>({
      source: oneOf("branchSummary"),
    }),
    payload<Extract<Wire.SummarizationRetrySource, { source: "compaction" }>>({
      source: oneOf("compaction"),
      reason,
    }),
  ),
  summarization_retry_finished: payload({}),
  session_info_changed: payload({ name: optional(string) }),
  queue_update: payload(queue),
  bash_execution_update: payload({ id: optional(string), delta: string }),
  agent_settled: payload({ aborted: bool }),
});

const queued = shape<Wire.QueuedDispositionData>({ disposition: oneOf("queued", "handled") });
const cancelled = shape<Wire.CancelledData>({ cancelled: bool });
const nodeFields = shape<Omit<Wire.RpcTreeNode, "children"> & { children: unknown[] }>({
  entry: record,
  label: optional(string),
  labelTimestamp: optional(string),
  children: Array.isArray,
});

// The server streams arbitrarily long single-branch trees without recursion.
function treeNode(root: unknown): root is Wire.RpcTreeNode {
  const stack = [root];
  while (stack.length > 0) {
    const node = stack.pop();
    if (!nodeFields(node)) {
      return false;
    }
    for (const child of node.children) {
      stack.push(child);
    }
  }
  return true;
}

const dataChecks: { [K in Command]: Check<RpcData<K>> } = {
  prompt: shape({ disposition: oneOf("started", "queued", "handled") }),
  steer: queued,
  follow_up: queued,
  abort: absent,
  clear_queue: shape(queue),
  new_session: cancelled,
  get_state: shape({
    model: optional(model),
    thinkingLevel: level,
    isStreaming: bool,
    isCompacting: bool,
    steeringMode: mode,
    followUpMode: mode,
    sessionFile: optional(string),
    sessionId: string,
    sessionName: optional(string),
    autoCompactionEnabled: bool,
    messageCount: count,
    pendingMessageCount: count,
  }),
  set_model: model,
  cycle_model: nullable(shape({ model, thinkingLevel: level, isScoped: bool })),
  get_available_models: shape({ models: list(model) }),
  set_thinking_level: absent,
  cycle_thinking_level: nullable(shape({ level })),
  get_available_thinking_levels: shape({ levels: list(level) }),
  set_steering_mode: absent,
  set_follow_up_mode: absent,
  compact: compaction,
  set_auto_compaction: absent,
  set_auto_retry: absent,
  abort_retry: absent,
  bash: shape({
    output: string,
    exitCode: optional(exitCode),
    cancelled: bool,
    truncated: bool,
    fullOutputPath: optional(string),
    fullOutputError: optional(string),
  }),
  abort_bash: absent,
  get_session_stats: shape({
    sessionId: string,
    sessionFile: optional(string),
    userMessages: count,
    assistantMessages: count,
    toolCalls: count,
    toolResults: count,
    totalMessages: count,
    tokens: shape({ ...tokens, total: count }),
    cost: number,
    contextUsage: optional(
      shape({ tokens: nullable(count), contextWindow: count, percent: nullable(number) }),
    ),
  }),
  export_html: shape({ path: string }),
  switch_session: cancelled,
  fork: (value): value is Wire.ForkResultData =>
    record(value) &&
    (value["cancelled"] === true
      ? absent(value["text"])
      : value["cancelled"] === false && string(value["text"])),
  clone: cancelled,
  get_fork_messages: shape({ messages: list(shape({ entryId: string, text: string })) }),
  get_entries: shape({ entries: list(record), leafId: nullable(string) }),
  get_tree: shape({ tree: list(treeNode), leafId: nullable(string) }),
  get_last_assistant_text: shape({ text: nullable(string) }),
  set_session_name: absent,
  get_messages: shape({ messages: list(message) }),
  get_commands: shape({
    commands: list(
      shape<Wire.RpcSlashCommand>({
        name: string,
        description: optional(string),
        source: oneOf("extension", "prompt", "skill"),
        sourceInfo: shape({
          path: string,
          source: string,
          scope: oneOf("user", "project", "temporary"),
          origin: oneOf("top-level"),
          baseDir: optional(string),
          changelogPath: optional(string),
        }),
      }),
    ),
  }),
};

const nonEmptyString = (v: unknown): v is string => typeof v === "string" && v.length > 0;
const notifyType = oneOf("info", "warning", "error");
const widgetPlacement = oneOf("aboveEditor", "belowEditor");

function strictFields<T extends Record<string, unknown>>(
  requiredType: string,
  fields: Fields<T>,
): Check<T> {
  const matches = shape<T>(fields);
  return (v): v is T =>
    matches(v) &&
    v["type"] === requiredType &&
    Object.keys(v).every((key) => Object.hasOwn(fields, key));
}

const uiRequestChecks: Record<string, Check<Wire.RpcExtensionUiRequest>> = {
  select: strictFields<Extract<Wire.RpcExtensionUiRequest, { method: "select" }>>(
    "extension_ui_request",
    {
      type: oneOf("extension_ui_request"),
      id: nonEmptyString,
      method: oneOf("select"),
      title: string,
      options: list(string),
      timeout: either(absent, count),
    },
  ),
  confirm: strictFields<Extract<Wire.RpcExtensionUiRequest, { method: "confirm" }>>(
    "extension_ui_request",
    {
      type: oneOf("extension_ui_request"),
      id: nonEmptyString,
      method: oneOf("confirm"),
      title: string,
      message: string,
      timeout: either(absent, count),
    },
  ),
  input: strictFields<Extract<Wire.RpcExtensionUiRequest, { method: "input" }>>(
    "extension_ui_request",
    {
      type: oneOf("extension_ui_request"),
      id: nonEmptyString,
      method: oneOf("input"),
      title: string,
      placeholder: either(absent, string),
      timeout: either(absent, count),
    },
  ),
  editor: strictFields<Extract<Wire.RpcExtensionUiRequest, { method: "editor" }>>(
    "extension_ui_request",
    {
      type: oneOf("extension_ui_request"),
      id: nonEmptyString,
      method: oneOf("editor"),
      title: string,
      prefill: either(absent, string),
    },
  ),
  notify: strictFields<Extract<Wire.RpcExtensionUiRequest, { method: "notify" }>>(
    "extension_ui_request",
    {
      type: oneOf("extension_ui_request"),
      id: nonEmptyString,
      method: oneOf("notify"),
      message: string,
      notifyType: either(absent, notifyType),
    },
  ),
  setStatus: strictFields<Extract<Wire.RpcExtensionUiRequest, { method: "setStatus" }>>(
    "extension_ui_request",
    {
      type: oneOf("extension_ui_request"),
      id: nonEmptyString,
      method: oneOf("setStatus"),
      statusKey: string,
      statusText: either(absent, string),
    },
  ),
  setWidget: strictFields<Extract<Wire.RpcExtensionUiRequest, { method: "setWidget" }>>(
    "extension_ui_request",
    {
      type: oneOf("extension_ui_request"),
      id: nonEmptyString,
      method: oneOf("setWidget"),
      widgetKey: string,
      widgetLines: either(absent, list(string)),
      widgetPlacement: either(absent, widgetPlacement),
    },
  ),
  setTitle: strictFields<Extract<Wire.RpcExtensionUiRequest, { method: "setTitle" }>>(
    "extension_ui_request",
    {
      type: oneOf("extension_ui_request"),
      id: nonEmptyString,
      method: oneOf("setTitle"),
      title: string,
    },
  ),
  set_editor_text: strictFields<Extract<Wire.RpcExtensionUiRequest, { method: "set_editor_text" }>>(
    "extension_ui_request",
    {
      type: oneOf("extension_ui_request"),
      id: nonEmptyString,
      method: oneOf("set_editor_text"),
      text: string,
    },
  ),
};

function isExtensionUiRequest(v: unknown): v is Wire.RpcExtensionUiRequest {
  if (!record(v) || v["type"] !== "extension_ui_request" || !string(v["method"])) {
    return false;
  }
  const check = Object.hasOwn(uiRequestChecks, v["method"])
    ? uiRequestChecks[v["method"]]
    : undefined;
  return check?.(v) === true;
}

const uiResponseValue = strictFields<Extract<Wire.RpcExtensionUiResponse, { value: string }>>(
  "extension_ui_response",
  {
    type: oneOf("extension_ui_response"),
    id: nonEmptyString,
    value: string,
  },
);
const uiResponseConfirmed = strictFields<
  Extract<Wire.RpcExtensionUiResponse, { confirmed: boolean }>
>("extension_ui_response", {
  type: oneOf("extension_ui_response"),
  id: nonEmptyString,
  confirmed: bool,
});
const uiResponseCancelled = strictFields<Extract<Wire.RpcExtensionUiResponse, { cancelled: true }>>(
  "extension_ui_response",
  {
    type: oneOf("extension_ui_response"),
    id: nonEmptyString,
    cancelled: (v): v is true => v === true,
  },
);

export function isExtensionUiResponse(v: unknown): v is Wire.RpcExtensionUiResponse {
  return uiResponseValue(v) || uiResponseConfirmed(v) || uiResponseCancelled(v);
}

type Envelope =
  | Wire.JsonSessionEvent
  | Wire.RpcExtensionUiRequest
  | ({ type: "response"; id: string; command: string } & (
      | { success: false; error: string }
      | { success: true; data?: unknown }
    ));

export function isEnvelope(v: unknown): v is Envelope {
  if (!record(v)) {
    return false;
  }
  if (v["type"] === "extension_ui_request") {
    return isExtensionUiRequest(v);
  }
  if (v["type"] !== "response") {
    return event(v);
  }
  return (
    string(v["id"]) &&
    string(v["command"]) &&
    (v["success"] === true
      ? absent(v["error"])
      : v["success"] === false && string(v["error"]) && absent(v["data"]))
  );
}

export function responseData<K extends Command>(command: K, value: unknown): RpcData<K> {
  const check: Check<RpcData<K>> = dataChecks[command];
  if (!check(value)) {
    throw new TypeError("Invalid RPC record");
  }
  return value;
}
