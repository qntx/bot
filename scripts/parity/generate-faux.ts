/// <reference types="node" />
import { writeFileSync } from "node:fs";

import {
  InMemoryCredentialStore,
  createFauxCore,
  createModels,
  createProvider,
  ModelsError,
  fauxAssistantMessage,
  fauxText,
  fauxThinking,
  fauxToolCall,
  normalizeContext,
} from "@earendil-works/pi-ai";
import type {
  AssistantMessage,
  AssistantMessageEvent,
  Context,
  DeferredHandle,
  Model,
  RegisterFauxProviderOptions,
} from "@earendil-works/pi-ai";

// AI-FAUX vectors: scripted messages streamed through the published faux
// provider (`createFauxCore`) with fixed-size chunks. Each case records every
// event with the `partial` it carried when the provider pushed it (terminal
// events keep only their type and reason) and the final message. Date.now()
// values (timestamps >= 1e12) become 0 and `durationMs` becomes 0, so only
// their presence is compared. Run with `node scripts/parity/generate-faux.ts`.

type Case = {
  name: string;
  /** The scripted response; absent when the queue is empty. */
  scripted?: AssistantMessage;
  /** Respond through a factory that stamps `timestamp: Date.now()`. */
  stampNow?: boolean;
  /** Respond through a factory that throws `Error(throws)`. */
  throws?: string;
  /** Abort the request signal before streaming. */
  abort?: "before";
  options?: { sessionId?: string };
};

const CONTEXT: Context = {
  systemPrompt: "Be brief.",
  messages: [{ role: "user", content: "Read a.txt please", timestamp: 0 }],
};
const TIMESTAMP = 1234;

const CASES: Case[] = [
  {
    name: "text-with-response-id",
    scripted: fauxAssistantMessage([fauxText("Hello from the faux world")], {
      responseId: "resp-1",
      timestamp: TIMESTAMP,
    }),
  },
  {
    name: "thinking-text-tool-call",
    scripted: fauxAssistantMessage(
      [
        fauxThinking("Let me look at the file"),
        fauxText("Reading it now"),
        fauxToolCall("read", { path: "a.txt", limit: 20 }, { id: "call-1" }),
      ],
      { stopReason: "toolUse", responseId: "resp-2", timestamp: TIMESTAMP },
    ),
  },
  {
    name: "two-tool-calls",
    scripted: fauxAssistantMessage(
      [
        fauxToolCall("read", { path: "a.txt" }, { id: "call-1" }),
        fauxToolCall("write", { path: "b.txt", content: "x" }, { id: "call-2" }),
      ],
      { stopReason: "toolUse", timestamp: TIMESTAMP },
    ),
  },
  {
    name: "length-stop",
    scripted: fauxAssistantMessage([fauxText("Cut off mid sentence")], {
      stopReason: "length",
      responseId: "resp-3",
      timestamp: TIMESTAMP,
    }),
  },
  {
    name: "error-with-message",
    scripted: fauxAssistantMessage([fauxText("Partial answer")], {
      stopReason: "error",
      errorMessage: "upstream exploded",
      responseId: "resp-4",
      timestamp: TIMESTAMP,
    }),
  },
  {
    name: "stop-with-error-message",
    scripted: fauxAssistantMessage([fauxText("Fine")], {
      errorMessage: "carried along",
      timestamp: TIMESTAMP,
    }),
  },
  {
    name: "aborted-message",
    scripted: fauxAssistantMessage([fauxText("Stopped")], {
      stopReason: "aborted",
      errorMessage: "Request was aborted",
      timestamp: TIMESTAMP,
    }),
  },
  {
    name: "timestamp-zero",
    scripted: fauxAssistantMessage([fauxText("Epoch")], { timestamp: 0 }),
  },
  {
    name: "stamped-now",
    scripted: fauxAssistantMessage([fauxText("Timed reply")], {
      responseId: "resp-5",
      timestamp: TIMESTAMP,
    }),
    stampNow: true,
  },
  {
    name: "session-cache-usage",
    scripted: fauxAssistantMessage([fauxText("Cached")], { timestamp: TIMESTAMP }),
    options: { sessionId: "session-1" },
  },
  {
    name: "abort-before-start",
    scripted: fauxAssistantMessage([fauxText("Never sent")], {
      responseId: "resp-6",
      timestamp: TIMESTAMP,
    }),
    abort: "before",
  },
  {
    name: "queue-exhausted",
  },
  {
    name: "factory-throws",
    throws: "factory failed",
  },
];

/** Date.now() values and durations become 0 (presence only), recursively. */
function normalize(value: unknown, key = ""): unknown {
  if (key === "durationMs" && typeof value === "number") {
    return 0;
  }
  if (key === "timestamp" && typeof value === "number" && value >= 1e12) {
    return 0;
  }
  if (Array.isArray(value)) {
    return value.map((item) => normalize(item));
  }
  if (typeof value === "object" && value !== null) {
    return Object.fromEntries(
      Object.entries(value).map(([name, child]) => [name, normalize(child, name)]),
    );
  }
  return value;
}

/**
 * An event as recorded: terminal events keep type and reason; others keep a deep copy of their
 * push-time `partial` (the provider mutates its blocks in place afterwards).
 */
function recordEvent(event: AssistantMessageEvent): unknown {
  if (event.type === "done" || event.type === "error") {
    return { type: event.type, reason: event.reason };
  }
  return normalize(structuredClone(event));
}

const results: Array<Record<string, unknown>> = [];
for (const testCase of CASES) {
  const core = createFauxCore({ api: "faux", tokenSize: { min: 2, max: 2 } });
  const { scripted, stampNow, throws } = testCase;
  if (throws !== undefined) {
    core.setResponses([
      () => {
        throw new Error(throws);
      },
    ]);
  } else if (scripted !== undefined) {
    core.setResponses([
      stampNow === true ? () => ({ ...scripted, timestamp: Date.now() }) : scripted,
    ]);
  }
  const controller = new AbortController();
  if (testCase.abort === "before") {
    controller.abort();
  }
  const stream = core.stream(core.getModel(), normalizeContext(CONTEXT), {
    ...testCase.options,
    signal: controller.signal,
  });
  const events: unknown[] = [];
  const push = stream.push.bind(stream);
  stream.push = (event) => {
    events.push(recordEvent(event));
    push(event);
  };
  // Cases run one at a time so each records only its own events.
  // oxlint-disable-next-line no-await-in-loop -- sequential by design
  for await (const _event of stream) {
    // Drained only: events are recorded at push time.
  }
  // oxlint-disable-next-line no-await-in-loop -- sequential by design
  const result = normalize(await stream.result());
  results.push({ ...testCase, events, message: result });
}

const document = {
  generator: {
    script: "scripts/parity/generate-faux.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  },
  context: CONTEXT,
  cases: results,
};
const target = "vectors/ai/faux.json";
writeFileSync(target, `${JSON.stringify(document, null, 2)}\n`);
console.log(`${target}: ${results.length} cases`);

// AI-DEFERRED vectors (`vectors/ai/deferred.json`): operation sequences driven
// through upstream `createModels`, `createProvider` and the real faux core. A
// custom auth resolver only makes account switches observable through the
// effective request model; submission, polling, cancellation and storage are
// upstream's implementation. Handles are normalized to their operation aliases.

type DeferredHandleRequest =
  | string
  | {
      ref: string;
      set?: Partial<Pick<DeferredHandle, "provider" | "modelId" | "api" | "id">>;
    };

type DeferredOperation =
  | { op: "queue"; text: string; countFactory?: boolean }
  | {
      op: "submit";
      as: string;
      model?: string;
      deferred: boolean | { window?: "15m" | "1h" | "24h" };
    }
  | {
      op: "fetch";
      handle: DeferredHandleRequest;
      model?: string;
      wait?: number;
      abort?: boolean;
      onResponse?: boolean;
    }
  | { op: "cancel"; handle: DeferredHandleRequest; times?: number; onResponse?: boolean }
  | { op: "restart" }
  | { op: "account"; account: string };

type DeferredCase = {
  name: string;
  deferred?: { pendingFetches?: number; pollAfterMs?: number };
  models?: Array<{ id: string; name?: string }>;
  operations: DeferredOperation[];
};

type VectorFaux = {
  provider: ReturnType<typeof createProvider>;
  state: {
    callCount: number;
    deferredFetchCount: number;
    cancelledDeferred: DeferredHandle[];
  };
  appendResponses: (responses: Array<AssistantMessage | (() => AssistantMessage)>) => void;
  getModel: {
    (): Model<string>;
    (requestedModelId: string): Model<string> | undefined;
  };
};

function accountFaux(testCase: DeferredCase): VectorFaux {
  const options: RegisterFauxProviderOptions = {
    api: "faux",
    tokenSize: { min: 2, max: 2 },
  };
  if (testCase.deferred !== undefined) {
    options.deferred = testCase.deferred;
  }
  if (testCase.models !== undefined) {
    options.models = testCase.models;
  }
  const core = createFauxCore(options);
  const provider = createProvider({
    id: core.provider,
    auth: {
      apiKey: {
        name: "Vector account",
        // oxlint-disable-next-line require-await -- the auth contract requires a promise; the in-memory credential is already resolved
        resolve: async ({ credential }) => {
          if (credential?.type !== "api_key" || credential.key === undefined) {
            return { auth: {} };
          }
          const account = credential.env?.["ACCOUNT_ID"];
          if (typeof account !== "string") {
            return { auth: { apiKey: credential.key } };
          }
          return {
            auth: {
              apiKey: credential.key,
              baseUrl: `https://account.test/${account}`,
            },
            env: { ACCOUNT_ID: account },
          };
        },
      },
    },
    models: core.models,
    api: {
      stream: core.stream,
      streamSimple: core.streamSimple,
      fetchDeferred: core.fetchDeferred,
      cancelDeferred: core.cancelDeferred,
    },
  });
  function getModel(): Model<string>;
  function getModel(requestedModelId: string): Model<string> | undefined;
  function getModel(requestedModelId?: string): Model<string> | undefined {
    return requestedModelId === undefined ? core.getModel() : core.getModel(requestedModelId);
  }
  return {
    provider,
    state: core.state,
    appendResponses: (responses) => core.appendResponses(responses),
    getModel,
  };
}

function deferredState(faux: VectorFaux): unknown {
  return structuredClone(faux.state);
}

function replaceHandleIds(value: unknown, ids: Map<string, string>, key = ""): unknown {
  if (key === "durationMs" && typeof value === "number") {
    return 0;
  }
  if (key === "timestamp" && typeof value === "number" && value >= 1e12) {
    return 0;
  }
  if (typeof value === "string") {
    let replaced = value;
    for (const [actual, alias] of ids) {
      replaced = replaced.replaceAll(actual, `handle:${alias}`);
    }
    return replaced;
  }
  if (Array.isArray(value)) {
    return value.map((item) => replaceHandleIds(item, ids));
  }
  if (typeof value === "object" && value !== null) {
    return Object.fromEntries(
      Object.entries(value).map(([name, child]) => [name, replaceHandleIds(child, ids, name)]),
    );
  }
  return value;
}

function requireModel(faux: VectorFaux, id: string | undefined): Model<string> {
  if (id === undefined) {
    return faux.getModel();
  }
  const model = faux.getModel(id);
  if (model === undefined) {
    throw new Error(`unknown vector model ${id}`);
  }
  return model;
}

function resolveVectorHandle(
  request: DeferredHandleRequest,
  handles: Map<string, DeferredHandle>,
  model: Model<string>,
): DeferredHandle {
  const ref = typeof request === "string" ? request : request.ref;
  const stored = handles.get(ref);
  const base = stored ?? {
    provider: model.provider,
    modelId: model.id,
    api: model.api,
    id: ref,
  };
  const handle = { ...base };
  if (typeof request !== "string") {
    Object.assign(handle, request.set ?? {});
  }
  return handle;
}

async function writeAccount(credentials: InMemoryCredentialStore, account: string): Promise<void> {
  await credentials.modify(
    "faux",
    // oxlint-disable-next-line require-await -- the credential-store contract requires a promise; the replacement is already resolved
    async () => ({
      type: "api_key",
      key: `${account}-key`,
      env: { ACCOUNT_ID: account },
    }),
  );
}

async function drainDeferredStream(
  stream: ReturnType<ReturnType<typeof createModels>["streamDeferred"]>,
): Promise<{ terminals: unknown[]; message: AssistantMessage }> {
  const terminals: unknown[] = [];
  for await (const event of stream) {
    if (event.type === "done" || event.type === "error") {
      terminals.push({ type: event.type, reason: event.reason });
    }
  }
  return { terminals, message: await stream.result() };
}

// The V3 kernel: four handle states (absent, pending, completed and
// cancelled), then every ordered pair of nine operations. Repetition is the
// pair with the same operation twice. The bound is exhaustive at 9² = 81
// two-step continuations; restart, switch, late submission and abort have
// targeted cases below because they need additional setup dimensions.
const MATRIX_STEPS: Array<{ code: string; operation: DeferredOperation }> = [
  { code: "fa", operation: { op: "fetch", handle: "absent", wait: 0 } },
  { code: "fp", operation: { op: "fetch", handle: "pending", wait: 0 } },
  { code: "fc", operation: { op: "fetch", handle: "completed", wait: 0 } },
  { code: "fx", operation: { op: "fetch", handle: "cancelled", wait: 0 } },
  { code: "ca", operation: { op: "cancel", handle: "absent" } },
  { code: "cp", operation: { op: "cancel", handle: "pending" } },
  { code: "cc", operation: { op: "cancel", handle: "completed" } },
  { code: "cx", operation: { op: "cancel", handle: "cancelled" } },
  { code: "rs", operation: { op: "restart" } },
];

function deferredMatrixCase(
  first: (typeof MATRIX_STEPS)[number],
  second: (typeof MATRIX_STEPS)[number],
): DeferredCase {
  return {
    name: `matrix-${first.code}-${second.code}`,
    deferred: { pendingFetches: 1 },
    operations: [
      { op: "queue", text: "completed", countFactory: true },
      { op: "queue", text: "pending", countFactory: true },
      { op: "queue", text: "cancelled", countFactory: true },
      { op: "submit", as: "completed", deferred: true },
      { op: "submit", as: "pending", deferred: true },
      { op: "submit", as: "cancelled", deferred: true },
      { op: "fetch", handle: "completed", wait: 0 },
      { op: "fetch", handle: "completed", wait: 0 },
      { op: "cancel", handle: "cancelled" },
      first.operation,
      second.operation,
    ],
  };
}

const MATRIX_CASES = MATRIX_STEPS.flatMap((first) =>
  MATRIX_STEPS.map((second) => deferredMatrixCase(first, second)),
);

const DEFERRED_CASES: DeferredCase[] = [
  {
    name: "pending-completed-repeat",
    deferred: { pendingFetches: 2, pollAfterMs: 25 },
    operations: [
      { op: "queue", text: "ready", countFactory: true },
      { op: "submit", as: "first", deferred: { window: "24h" } },
      { op: "fetch", handle: "first", wait: 0 },
      { op: "fetch", handle: "first", wait: 0 },
      { op: "fetch", handle: "first", wait: 0 },
      { op: "fetch", handle: "first" },
    ],
  },
  {
    name: "absent-and-mismatched-handles",
    operations: [
      { op: "queue", text: "present" },
      { op: "submit", as: "first", deferred: true },
      { op: "fetch", handle: "absent", wait: 0 },
      { op: "fetch", handle: { ref: "first", set: { modelId: "other" } }, wait: 0 },
      { op: "fetch", handle: "first", wait: 0 },
    ],
  },
  {
    name: "submission-request-shapes",
    operations: [
      { op: "queue", text: "boolean-false" },
      { op: "submit", as: "plain", deferred: false },
      { op: "queue", text: "object-empty" },
      { op: "submit", as: "object", deferred: {} },
      { op: "fetch", handle: "object", wait: 0 },
    ],
  },
  {
    name: "cancel-repeat-retains-entry",
    operations: [
      { op: "queue", text: "cancelled" },
      { op: "submit", as: "first", deferred: true },
      { op: "cancel", handle: "first", times: 2, onResponse: true },
      { op: "fetch", handle: "first", wait: 0 },
      { op: "fetch", handle: "first", wait: 0 },
    ],
  },
  {
    name: "abort-fetch-then-resolve-once",
    operations: [
      { op: "queue", text: "after-abort", countFactory: true },
      { op: "submit", as: "first", deferred: true },
      { op: "fetch", handle: "first", wait: 0, abort: true },
      { op: "fetch", handle: "first", wait: 0 },
      { op: "fetch", handle: "first", wait: 0 },
    ],
  },
  {
    name: "restart-erases-memory-and-late-submission",
    operations: [
      { op: "queue", text: "before-restart" },
      { op: "submit", as: "first", deferred: true },
      { op: "restart" },
      { op: "fetch", handle: "first", wait: 0 },
      { op: "queue", text: "late" },
      { op: "submit", as: "second", deferred: true },
      { op: "fetch", handle: "second", wait: 0 },
    ],
  },
  {
    name: "switch-model-and-account",
    deferred: { pendingFetches: 1 },
    models: [
      { id: "faux-a", name: "Faux A" },
      { id: "faux-b", name: "Faux B" },
    ],
    operations: [
      { op: "account", account: "first-account" },
      { op: "queue", text: "switched", countFactory: true },
      { op: "submit", as: "first", model: "faux-a", deferred: true },
      { op: "fetch", handle: "first", model: "faux-b", wait: 0, onResponse: true },
      { op: "account", account: "second-account" },
      { op: "fetch", handle: "first", model: "faux-b", wait: 0, onResponse: true },
      {
        op: "fetch",
        handle: { ref: "first", set: { modelId: "faux-b" } },
        model: "faux-b",
        wait: 0,
      },
    ],
  },
  ...MATRIX_CASES,
];

const deferredResults: Array<Record<string, unknown>> = [];
for (const testCase of DEFERRED_CASES) {
  const credentials = new InMemoryCredentialStore();
  // oxlint-disable-next-line no-await-in-loop -- each scenario starts from its initial account
  await writeAccount(credentials, "default");
  const models = createModels({ credentials });
  let faux = accountFaux(testCase);
  models.setProvider(faux.provider);
  const handles = new Map<string, DeferredHandle>();
  const handleIds = new Map<string, string>();
  const operations: unknown[] = [];

  const observe = (operation: Record<string, unknown>, extra: Record<string, unknown>) => {
    operations.push(
      replaceHandleIds({ ...operation, ...extra, state: deferredState(faux) }, handleIds),
    );
  };

  for (const operation of testCase.operations) {
    if (operation.op === "queue") {
      let count = 0;
      const step = () => {
        count += 1;
        const suffix = operation.countFactory === true ? `-${count}` : "";
        return fauxAssistantMessage([fauxText(`${operation.text}${suffix}`)], {
          timestamp: TIMESTAMP,
        });
      };
      faux.appendResponses([step]);
      observe(operation, {});
      continue;
    }
    if (operation.op === "account") {
      // oxlint-disable-next-line no-await-in-loop -- account order is the scenario
      await writeAccount(credentials, operation.account);
      observe(operation, {});
      continue;
    }
    if (operation.op === "restart") {
      faux = accountFaux(testCase);
      models.setProvider(faux.provider);
      observe(operation, {});
      continue;
    }

    const model = requireModel(faux, "model" in operation ? operation.model : undefined);
    const handleRequest = "handle" in operation ? operation.handle : undefined;
    const handle =
      handleRequest === undefined ? undefined : resolveVectorHandle(handleRequest, handles, model);
    const controller = new AbortController();
    if ("abort" in operation && operation.abort) {
      controller.abort();
    }
    const responses: unknown[] = [];
    const onResponse = (metadata: { status: number }, requestModel: Model<string>) => {
      responses.push({
        status: metadata.status,
        model: requestModel.id,
        baseUrl: requestModel.baseUrl,
      });
    };

    if (operation.op === "submit") {
      const stream = models.streamSimple(model, CONTEXT, {
        deferred: operation.deferred,
        signal: controller.signal,
      });
      const terminals: unknown[] = [];
      // oxlint-disable-next-line no-await-in-loop -- one stream at a time
      for await (const event of stream) {
        if (event.type === "done" || event.type === "error") {
          terminals.push({ type: event.type, reason: event.reason });
        }
      }
      // oxlint-disable-next-line no-await-in-loop -- one stream at a time
      const message = await stream.result();
      if (message.deferred !== undefined) {
        handles.set(operation.as, structuredClone(message.deferred));
        handleIds.set(message.deferred.id, operation.as);
      }
      observe(operation, { terminals, message });
      continue;
    }
    if (handle === undefined) {
      throw new Error(`operation ${operation.op} without a handle`);
    }
    if (operation.op === "fetch") {
      const options: {
        signal: AbortSignal;
        wait?: number;
        onResponse?: typeof onResponse;
      } = { signal: controller.signal };
      if (operation.wait !== undefined) {
        options.wait = operation.wait;
      }
      if (operation.onResponse === true) {
        options.onResponse = onResponse;
      }
      const stream = models.streamDeferred(model, handle, options);
      // oxlint-disable-next-line no-await-in-loop -- one stream at a time
      const { terminals, message } = await drainDeferredStream(stream);
      const extra: Record<string, unknown> = { terminals, message };
      if (operation.onResponse === true) {
        extra["onResponse"] = responses;
      }
      observe(operation, extra);
      continue;
    }

    const results: unknown[] = [];
    const times = operation.times ?? 1;
    for (let index = 0; index < times; index += 1) {
      try {
        // oxlint-disable-next-line no-await-in-loop -- repeated cancellation is sequential
        await models.cancelDeferred(
          model,
          handle,
          operation.onResponse === true ? { onResponse } : undefined,
        );
        results.push({ ok: true });
      } catch (error) {
        results.push({
          error:
            error instanceof ModelsError
              ? { code: error.code, message: error.message }
              : { code: "untyped", message: String(error) },
        });
      }
    }
    const extra: Record<string, unknown> = { results };
    if (operation.onResponse === true) {
      extra["onResponse"] = responses;
    }
    observe(operation, extra);
  }
  deferredResults.push({ ...testCase, operations });
}

const deferredDocument = {
  generator: {
    script: "scripts/parity/generate-faux.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  },
  context: CONTEXT,
  cases: deferredResults,
};
const deferredTarget = "vectors/ai/deferred.json";
writeFileSync(deferredTarget, `${JSON.stringify(deferredDocument, null, 2)}\n`);
console.log(`${deferredTarget}: ${deferredResults.length} cases`);
