/// <reference types="node" />
/* oxlint-disable no-await-in-loop -- scenario operations run strictly in order */
/* oxlint-disable no-restricted-types -- JSON data uses null for JS null and "absent" */
/* oxlint-disable no-unsafe-type-assertion -- declarative vector input is narrowed to the shapes below */
/* oxlint-disable unicorn/consistent-function-scoping -- promise executors assign their resolvers synchronously */
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  utimesSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import {
  createAssistantMessageEventStream,
  createModels,
  ModelsError,
} from "@earendil-works/pi-ai";
import type {
  Api,
  Model,
  Models,
  ModelsRefreshResult,
  ModelsStore,
  ModelsStoreEntry,
  Provider,
} from "@earendil-works/pi-ai";

import { FileModelsStore } from "./pi-config-internal.js";

// AI-CATALOG-REMOTE vectors: provider-keyed models-store.json operations driven through upstream's
// real FileModelsStore of @earendil-works/pi-coding-agent@1.10.0. Network access never happens here;
// entries are synthetic catalog data. `lane` cases are ovo's typed-edge rejection rules, which
// upstream's untyped store does not implement.

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
type JsonObject = Record<string, Json>;
type Op = JsonObject & { op: string };
type Case = {
  name: string;
  upstream: string;
  input: JsonObject;
  expected: JsonObject;
  classes?: string[];
};

const TARGET = "vectors/harness/catalog.json";
const SCRIPT = "scripts/parity/generate-catalog-store.ts";

function model(provider: string, id: string): JsonObject {
  return {
    id,
    name: id,
    api: "synthetic-api",
    provider,
    baseUrl: "https://catalog.test/v1",
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    reasoning: false,
    contextWindow: 128_000,
    maxTokens: 16_384,
  };
}

function entry(
  provider: string,
  id: string,
  metadata: { checkedAt?: number; lastModified?: number; etag?: string } = {},
): JsonObject {
  const out: JsonObject = { models: [model(provider, id)] };
  if (metadata.checkedAt !== undefined) {
    out["checkedAt"] = metadata.checkedAt;
  }
  if (metadata.lastModified !== undefined) {
    out["lastModified"] = metadata.lastModified;
  }
  if (metadata.etag !== undefined) {
    out["etag"] = metadata.etag;
  }
  return out;
}

function hex(bytes: Buffer): string {
  return bytes.toString("hex");
}

function bytes(text: string): string {
  return hex(Buffer.from(text, "utf8"));
}

function fileHex(path: string): string | null {
  if (!existsSync(path)) {
    return null;
  }
  if (statSync(path).isDirectory()) {
    return "directory";
  }
  return hex(readFileSync(path));
}

function prepareCatalogFixture(path: string, input: JsonObject): void {
  if (input["catalogIsDirectory"] === true) {
    mkdirSync(path);
  } else {
    const { seedHex } = input;
    if (typeof seedHex === "string") {
      writeFileSync(path, Buffer.from(seedHex, "hex"));
    }
  }
  if (input["staleLock"] === true) {
    const lock = `${path}.lock`;
    mkdirSync(lock);
    writeFileSync(join(lock, "held"), "x");
    const old = new Date(Date.now() - 60_000);
    utimesSync(lock, old, old);
  }
}

function sortJson(value: Json): Json {
  if (Array.isArray(value)) {
    return value.map(sortJson);
  }
  if (value !== null && typeof value === "object") {
    const out: JsonObject = {};
    for (const key of Object.keys(value).toSorted()) {
      out[key] = sortJson(value[key] as Json);
    }
    return out;
  }
  return value;
}

/** The model list upstream's Models collection passes to a refresh hook. */
function knownModels(entry: JsonObject): Json[] {
  const models = Array.isArray(entry["models"]) ? entry["models"] : [];
  return models.filter((item) => {
    if (item === null || typeof item !== "object" || Array.isArray(item)) {
      return false;
    }
    const { type } = item;
    const kind = type ?? "chat";
    return kind === "chat" || kind === "image" || kind === "classifier";
  });
}

/** Projected store entry: absent metadata is null so the Rust replay has one shape. */
function projectEntry(value: unknown): Json {
  if (value === undefined || value === null || typeof value !== "object" || Array.isArray(value)) {
    return null;
  }
  const entry = structuredClone(value) as JsonObject;
  return {
    models: knownModels(entry),
    checkedAt: entry["checkedAt"] ?? null,
    lastModified: entry["lastModified"] ?? null,
    etag: entry["etag"] ?? null,
  };
}

function fileJson(path: string): Json {
  if (!existsSync(path)) {
    return null;
  }
  try {
    return sortJson(JSON.parse(readFileSync(path, "utf8")) as Json);
  } catch {
    return null;
  }
}

type NetworkSpec = {
  models: string[];
  checkedAt: number;
  lastModified?: number;
  etag?: string;
  hold?: boolean;
  error?: string;
};

type Gate = {
  entered: Promise<void>;
  release: Promise<void>;
  finished: Promise<void>;
  enteredResolve: () => void;
  releaseResolve: () => void;
  finishedResolve: () => void;
};

function newGate(): Gate {
  let enteredResolve: () => void = () => undefined;
  let releaseResolve: () => void = () => undefined;
  let finishedResolve: () => void = () => undefined;
  const entered = new Promise<void>((resolve) => {
    enteredResolve = resolve;
  });
  const release = new Promise<void>((resolve) => {
    releaseResolve = resolve;
  });
  const finished = new Promise<void>((resolve) => {
    finishedResolve = resolve;
  });
  return { entered, release, finished, enteredResolve, releaseResolve, finishedResolve };
}

function requiredGate(gates: Gate[], index: number): Gate {
  const gate = gates[index];
  if (gate === undefined) {
    throw new Error(`missing network gate ${index}`);
  }
  return gate;
}

const REFRESH_PROVIDER = "dynamic";
const EMBEDDED_MODEL = "embedded";

function runtimeModel(id: string): Model<Api> {
  return model(REFRESH_PROVIDER, id) as unknown as Model<Api>;
}

function mergeChatModels(
  baseline: ReadonlyArray<Model<Api>>,
  dynamic: ReadonlyArray<Model<Api>>,
): Array<Model<Api>> {
  const merged = [...baseline];
  const indexById = new Map<string, number>();
  for (const [index, candidate] of merged.entries()) {
    if (!indexById.has(candidate.id)) {
      indexById.set(candidate.id, index);
    }
  }
  for (const candidate of dynamic) {
    const index = indexById.get(candidate.id);
    if (index === undefined) {
      indexById.set(candidate.id, merged.length);
      merged.push(candidate);
    } else {
      merged[index] = candidate;
    }
  }
  return merged;
}

function updateEvent(dynamic: ReadonlyArray<Model<Api>>): JsonObject {
  return { event: "update", models: dynamic.map((candidate) => candidate.id) };
}

function storeEvent(
  operation: "store-write" | "store-delete",
  provider: string,
  entry?: ModelsStoreEntry,
): JsonObject {
  if (entry === undefined) {
    return { event: operation, provider };
  }
  return {
    event: operation,
    provider,
    models: entry.models.map((candidate) => candidate.id),
    checkedAt: entry.checkedAt ?? null,
    lastModified: entry.lastModified ?? null,
    etag: entry.etag ?? null,
  };
}

function catalogIds(provider: Provider): string[] {
  return provider.getModels().map((candidate) => candidate.id);
}

function refreshErrors(result: ModelsRefreshResult): string[] {
  return [...result.errors.entries()]
    .map(([provider, error]) => {
      const code = error instanceof ModelsError ? error.code : "untyped";
      return `${provider}:${code}`;
    })
    .toSorted();
}

/** Ovo's ModelsStore edge is typed; adapt upstream's untyped file-store failures to that edge. */
function asModelSource(error: unknown): ModelsError {
  return new ModelsError("model_source", "Model catalog store failed", { cause: error });
}

function refreshStep(
  op: string,
  result: ModelsRefreshResult,
  provider: Provider,
  networkCalls: number,
): JsonObject {
  return {
    op,
    aborted: result.aborted,
    errors: refreshErrors(result),
    models: catalogIds(provider),
    networkCalls,
  };
}

async function runRefreshCase(testCase: Case): Promise<Case> {
  const root = mkdtempSync(join(tmpdir(), "ovo-catalog-refresh-"));
  try {
    const path = join(root, "models-store.json");
    prepareCatalogFixture(path, testCase.input);
    const sequence = testCase.input["sequence"] as JsonObject;
    const network = sequence["network"] as NetworkSpec[];
    const gates = network.map(() => newGate());
    const events: Json[] = [];
    const baseline = [runtimeModel(EMBEDDED_MODEL)];
    let nextNetwork = 0;

    const createRuntime = (): { models: Models; provider: Provider } => {
      const fileStore = new FileModelsStore(path);
      const recordingStore: ModelsStore = {
        read: async (providerId) => {
          try {
            return (await fileStore.read(providerId)) as ModelsStoreEntry | undefined;
          } catch (error) {
            throw asModelSource(error);
          }
        },
        write: async (providerId, entry) => {
          try {
            await fileStore.write(providerId, entry as unknown as Record<string, unknown>);
          } catch (error) {
            const failure = storeEvent("store-write", providerId, entry);
            failure["error"] = true;
            events.push(failure);
            throw asModelSource(error);
          }
          events.push(storeEvent("store-write", providerId, entry));
        },
        delete: async (providerId) => {
          try {
            await fileStore.delete(providerId);
          } catch (error) {
            throw asModelSource(error);
          }
          events.push(storeEvent("store-delete", providerId));
        },
      };
      const models = createModels({ modelsStore: recordingStore });
      let dynamic: Array<Model<Api>> = [];
      const provider: Provider = {
        id: REFRESH_PROVIDER,
        name: "Dynamic synthetic catalog",
        auth: {
          apiKey: {
            name: "Ambient",
            // oxlint-disable-next-line require-await -- the auth contract requires a promise; ambient auth is already resolved
            resolve: async () => ({ auth: {} }),
          },
        },
        getModels: () => mergeChatModels(baseline, dynamic),
        refreshModels: async (context) => {
          if (context.stored) {
            const restored = context.stored.models.filter(
              (candidate) =>
                candidate.provider === REFRESH_PROVIDER &&
                ((candidate as { type?: string }).type ?? "chat") === "chat",
            ) as Array<Model<Api>>;
            if (
              !(await context.publish({
                update: () => {
                  dynamic = restored;
                  events.push(updateEvent(restored));
                },
              }))
            ) {
              return;
            }
          }
          if (!context.allowNetwork) {
            return;
          }
          const call = nextNetwork;
          nextNetwork += 1;
          const spec = network[call];
          if (spec === undefined) {
            throw new Error(`missing network script ${call}`);
          }
          const gate = requiredGate(gates, call);
          events.push({ event: "network", call: call + 1 });
          gate.enteredResolve();
          try {
            if (spec.hold === true) {
              await gate.release;
            }
            if (typeof spec.error === "string") {
              throw new ModelsError("model_source", spec.error);
            }
            const fetched = spec.models.map(runtimeModel);
            // Unlike createProvider's cooperative signal check, the scripted late completion
            // reaches publish so Models' own cancellation and generation guards decide it.
            await context.publish({
              persist: {
                models: fetched,
                checkedAt: spec.checkedAt,
                ...(spec.lastModified === undefined ? {} : { lastModified: spec.lastModified }),
                ...(spec.etag === undefined ? {} : { etag: spec.etag }),
              },
              update: () => {
                dynamic = fetched;
                events.push(updateEvent(fetched));
              },
            });
          } finally {
            gate.finishedResolve();
          }
        },
        stream: () => createAssistantMessageEventStream(),
        streamSimple: () => createAssistantMessageEventStream(),
      };
      models.setProvider(provider);
      return { models, provider };
    };

    let runtime = createRuntime();
    const steps: Json[] = [];
    for (const raw of sequence["ops"] as Op[]) {
      if (raw.op === "refresh") {
        const result = await runtime.models.refresh({
          allowNetwork: raw["allowNetwork"] !== false,
        });
        steps.push(refreshStep("refresh", result, runtime.provider, nextNetwork));
      } else if (raw.op === "restart") {
        runtime = createRuntime();
        steps.push({
          op: "restart",
          models: catalogIds(runtime.provider),
          networkCalls: nextNetwork,
        });
      } else if (raw.op === "cancelNetwork") {
        const call = nextNetwork;
        const gate = requiredGate(gates, call);
        const controller = new AbortController();
        const pending = runtime.models.refresh({ signal: controller.signal });
        await gate.entered;
        controller.abort();
        gate.releaseResolve();
        const result = await pending;
        await gate.finished;
        steps.push(refreshStep("cancelNetwork", result, runtime.provider, nextNetwork));
      } else if (raw.op === "corruptDuringNetwork") {
        const call = nextNetwork;
        const gate = requiredGate(gates, call);
        const pending = runtime.models.refresh({ allowNetwork: true });
        await gate.entered;
        writeFileSync(path, Buffer.from(raw["seedHex"] as string, "hex"));
        events.push({ event: "corrupt-file" });
        gate.releaseResolve();
        const result = await pending;
        await gate.finished;
        steps.push(refreshStep("corruptDuringNetwork", result, runtime.provider, nextNetwork));
      } else if (raw.op === "supersedeNetwork") {
        const firstCall = nextNetwork;
        const firstGate = requiredGate(gates, firstCall);
        const first = runtime.models.refresh({ providers: [REFRESH_PROVIDER] });
        await firstGate.entered;
        const second = runtime.models.refresh({ providers: [REFRESH_PROVIDER] });
        const secondResult = await second;
        firstGate.releaseResolve();
        const firstResult = await first;
        await firstGate.finished;
        steps.push({
          op: "supersedeNetwork",
          firstAborted: firstResult.aborted,
          secondAborted: secondResult.aborted,
          firstErrors: refreshErrors(firstResult),
          secondErrors: refreshErrors(secondResult),
          models: catalogIds(runtime.provider),
          networkCalls: nextNetwork,
        });
      } else {
        throw new Error(`unknown refresh op ${raw.op}`);
      }
    }
    return {
      ...testCase,
      expected: {
        steps,
        events,
        fileHex: fileHex(path),
      },
    };
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

async function runCase(testCase: Case): Promise<Case> {
  if (testCase.input["sequence"] !== undefined) {
    return runRefreshCase(testCase);
  }
  const root = mkdtempSync(join(tmpdir(), "ovo-catalog-store-"));
  try {
    const path = join(root, "models-store.json");
    prepareCatalogFixture(path, testCase.input);
    const stores = new Map<string, FileModelsStore>();
    const store = (name = "default"): FileModelsStore => {
      const key = name;
      let found = stores.get(key);
      if (found === undefined) {
        found = new FileModelsStore(path);
        stores.set(key, found);
      }
      return found;
    };
    const results: Json[] = [];
    for (const raw of testCase.input["ops"] as Op[]) {
      if (raw.op === "read") {
        try {
          const value = await store(raw["instance"] as string | undefined).read(
            raw["provider"] as string,
          );
          results.push({ entry: projectEntry(value) });
        } catch {
          results.push({ error: true });
        }
      } else if (raw.op === "write") {
        try {
          await store(raw["instance"] as string | undefined).write(
            raw["provider"] as string,
            raw["entry"] as Record<string, unknown>,
          );
          results.push({ ok: true });
        } catch {
          results.push({ error: true });
        }
      } else if (raw.op === "delete") {
        try {
          await store(raw["instance"] as string | undefined).delete(raw["provider"] as string);
          results.push({ ok: true });
        } catch {
          results.push({ error: true });
        }
      } else if (raw.op === "parallelWrites") {
        const writes = raw["writes"] as Array<Record<string, unknown>>;
        const outcomes = await Promise.all(
          writes.map(async (write) => {
            try {
              await store(write["instance"] as string).write(
                write["provider"] as string,
                write["entry"] as Record<string, unknown>,
              );
              return { ok: true };
            } catch {
              return { error: true };
            }
          }),
        );
        results.push({ outcomes });
      } else {
        throw new Error(`unknown op ${raw.op}`);
      }
    }
    const expected: JsonObject = { ops: results };
    if (testCase.input["compare"] === "json") {
      expected["fileJson"] = fileJson(path);
    } else {
      expected["fileHex"] = fileHex(path);
    }
    return { ...testCase, expected };
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

const alpha = entry("alpha", "alpha-chat", {
  checkedAt: 1_700_000_000_123,
  lastModified: 1_699_999_999_999,
  etag: '"W/quoted"',
});
const beta = entry("beta", "beta-chat", { checkedAt: -12 });
const gamma = entry("gamma", "gamma-chat");

const omittedType = model("remote", "remote-chat");
const unknownType = { ...model("remote", "future-video"), type: "video" };
const illTypedType = { ...model("remote", "future-numeric"), type: 7 };
const remoteWithValidators: JsonObject = {
  models: [omittedType, unknownType, illTypedType],
  checkedAt: -12,
  lastModified: 1_234_567_890_123,
  etag: '"W/quoted"',
};
const unrelated = entry("unrelated", "unrelated-chat", { etag: "plain-tag" });
const seededDocument = JSON.stringify({ remote: remoteWithValidators, unrelated }, null, 2);

const corruptSeed = bytes("{ not json");
const malformedSchemaSeed = bytes(
  JSON.stringify({ broken: { models: [{ type: "chat" }], checkedAt: 0 } }),
);
const notObjectSeed = bytes(JSON.stringify(["not", "an", "object"]));
const positionalEntrySeed = bytes(JSON.stringify({ alpha: [[], 1, 2, "tag"] }));
const bomOnlySeed = "efbbbf";
const credentialModel = {
  ...model("dynamic", "cached-chat"),
  headers: { Authorization: "Bearer cached-secret", "x-ordinary": "kept" },
};
const credentialSeed = bytes(
  JSON.stringify({ dynamic: { models: [credentialModel], checkedAt: 1 } }, null, 2),
);

const upstreamCases: Case[] = [
  {
    name: "missing-empty-two-writer-restart",
    upstream: "lane combination of upstream FileModelsStore operations",
    input: {
      ops: [
        { op: "read", instance: "first", provider: "alpha" },
        { op: "write", instance: "first", provider: "alpha", entry: alpha },
        { op: "write", instance: "restarted", provider: "beta", entry: beta },
        { op: "delete", instance: "first", provider: "absent" },
        { op: "delete", instance: "restarted", provider: "absent" },
        { op: "read", instance: "restarted", provider: "alpha" },
        { op: "read", instance: "third", provider: "beta" },
      ],
    },
    expected: {},
  },
  {
    name: "zero-byte-is-empty",
    upstream: "lane zero-length input through upstream FileModelsStore",
    input: {
      seedHex: "",
      ops: [{ op: "read", instance: "reader", provider: "alpha" }],
    },
    expected: {},
  },
  {
    name: "delete-existing-twice-preserves-neighbor",
    upstream: "lane upstream FileModelsStore delete semantics",
    input: {
      ops: [
        { op: "write", instance: "first", provider: "alpha", entry: alpha },
        { op: "write", instance: "first", provider: "beta", entry: beta },
        { op: "delete", instance: "first", provider: "alpha" },
        { op: "delete", instance: "restarted", provider: "alpha" },
        { op: "read", instance: "restarted", provider: "alpha" },
        { op: "read", instance: "restarted", provider: "beta" },
      ],
    },
    expected: {},
  },
  {
    name: "bom-only-is-rejected",
    upstream: "lane BOM-only input through upstream FileModelsStore",
    input: {
      seedHex: bomOnlySeed,
      ops: [
        { op: "read", instance: "reader", provider: "alpha" },
        { op: "write", instance: "writer", provider: "alpha", entry: alpha },
      ],
    },
    expected: {},
  },
  {
    name: "bom-omitted-type-unknown-type-and-validators",
    upstream: "lane seed through upstream FileModelsStore mutation",
    input: {
      seedHex: `efbbbf${bytes(seededDocument)}`,
      ops: [
        { op: "read", instance: "pi", provider: "remote" },
        { op: "write", instance: "ovo-side", provider: "gamma", entry: gamma },
      ],
    },
    expected: {},
  },
  {
    name: "parallel-interleaved-writers",
    upstream: "lane concurrent upstream FileModelsStore writes",
    input: {
      seedHex: bytes(JSON.stringify({ unrelated }, null, 2)),
      compare: "json",
      ops: [
        {
          op: "parallelWrites",
          writes: [
            { instance: "one", provider: "alpha", entry: alpha },
            { instance: "two", provider: "beta", entry: beta },
          ],
        },
      ],
    },
    expected: {},
    classes: ["key-order"],
  },
  {
    name: "corrupt-write-never-replaces-bad-data",
    upstream: "lane corrupt input through upstream FileModelsStore",
    input: {
      seedHex: corruptSeed,
      ops: [{ op: "write", instance: "writer", provider: "alpha", entry: alpha }],
    },
    expected: {},
  },
  {
    name: "invalid-utf8-read-is-rejected",
    upstream: "lane invalid bytes through upstream FileModelsStore",
    input: {
      seedHex: "efbf",
      ops: [{ op: "read", instance: "reader", provider: "alpha" }],
    },
    expected: {},
  },
  {
    name: "refused-lock-write-never-mutates",
    upstream: "lane refused stale-lock removal through upstream FileModelsStore",
    input: {
      seedHex: bytes(JSON.stringify({ unrelated }, null, 2)),
      staleLock: true,
      compare: "json",
      ops: [{ op: "write", instance: "writer", provider: "alpha", entry: alpha }],
    },
    expected: {},
  },
  {
    name: "directory-catalog-is-unreadable",
    upstream: "lane directory input through upstream FileModelsStore",
    input: {
      catalogIsDirectory: true,
      ops: [
        { op: "read", instance: "reader", provider: "alpha" },
        { op: "write", instance: "writer", provider: "alpha", entry: alpha },
      ],
    },
    expected: {},
  },
];

const refreshCases: Case[] = [
  {
    name: "refresh-missing-write-restart-loaded-repeat",
    upstream: "upstream createModels refresh over upstream FileModelsStore",
    input: {
      sequence: {
        network: [
          { models: ["net-1"], checkedAt: 1000 },
          { models: ["net-2"], checkedAt: 2000, lastModified: 1999, etag: '"fresh"' },
        ],
        ops: [
          { op: "refresh", allowNetwork: true },
          { op: "restart" },
          { op: "refresh", allowNetwork: false },
          { op: "refresh", allowNetwork: false },
          { op: "refresh", allowNetwork: true },
        ],
      },
    },
    expected: {},
  },
  {
    name: "refresh-failure-then-retry-preserves-unrelated-entry",
    upstream: "upstream createModels failed refresh over upstream FileModelsStore",
    input: {
      seedHex: bytes(JSON.stringify({ unrelated }, null, 2)),
      sequence: {
        network: [
          { models: ["not-written"], checkedAt: 1000, error: "synthetic network failure" },
          { models: ["recovered"], checkedAt: 2000 },
        ],
        ops: [
          { op: "refresh", allowNetwork: true },
          { op: "refresh", allowNetwork: true },
        ],
      },
    },
    expected: {},
  },
  {
    name: "refresh-cancel-during-network-never-publishes",
    upstream: "upstream createModels cancellation over upstream FileModelsStore",
    input: {
      sequence: {
        network: [{ models: ["cancelled"], checkedAt: 1000, hold: true }],
        ops: [{ op: "cancelNetwork" }],
      },
    },
    expected: {},
  },
  {
    name: "refresh-superseded-late-completion-is-rejected",
    upstream: "upstream createModels supersede race over upstream FileModelsStore",
    input: {
      sequence: {
        network: [
          { models: ["stale"], checkedAt: 1000, hold: true },
          { models: ["fresh"], checkedAt: 2000 },
        ],
        ops: [{ op: "supersedeNetwork" }],
      },
    },
    expected: {},
  },
  {
    name: "refresh-write-failure-is-model-source-and-preserves-bad-data",
    upstream: "upstream createModels store-write failure over upstream FileModelsStore",
    input: {
      sequence: {
        network: [{ models: ["not-written"], checkedAt: 1000, hold: true }],
        ops: [{ op: "corruptDuringNetwork", seedHex: corruptSeed }],
      },
    },
    expected: {},
  },
  {
    name: "refresh-corrupt-store-fails-before-network",
    upstream: "upstream createModels store-read failure over upstream FileModelsStore",
    input: {
      seedHex: corruptSeed,
      sequence: {
        network: [{ models: ["must-not-fetch"], checkedAt: 1000 }],
        ops: [{ op: "refresh", allowNetwork: true }],
      },
    },
    expected: {},
  },
  {
    name: "refresh-refused-lock-is-model-source-before-network",
    upstream: "upstream createModels lock failure over upstream FileModelsStore",
    input: {
      seedHex: bytes(JSON.stringify({ unrelated }, null, 2)),
      staleLock: true,
      sequence: {
        network: [{ models: ["must-not-fetch"], checkedAt: 1000 }],
        ops: [{ op: "refresh", allowNetwork: true }],
      },
    },
    expected: {},
  },
  {
    name: "refresh-unreadable-catalog-is-model-source-before-network",
    upstream: "upstream createModels unreadable store over upstream FileModelsStore",
    input: {
      catalogIsDirectory: true,
      sequence: {
        network: [{ models: ["must-not-fetch"], checkedAt: 1000 }],
        ops: [{ op: "refresh", allowNetwork: true }],
      },
    },
    expected: {},
  },
];

const laneCases: Case[] = [
  {
    name: "malformed-known-model-never-replaced",
    upstream: "lane typed-edge schema rejection",
    input: {
      seedHex: malformedSchemaSeed,
      ops: [{ op: "write", instance: "writer", provider: "alpha", entry: alpha }],
    },
    expected: {
      ops: [{ error: true }],
      fileHex: malformedSchemaSeed,
    },
  },
  {
    name: "top-level-array-is-not-a-catalog",
    upstream: "lane typed-edge schema rejection",
    input: {
      seedHex: notObjectSeed,
      ops: [{ op: "read", instance: "reader", provider: "alpha" }],
    },
    expected: {
      ops: [{ error: true }],
      fileHex: notObjectSeed,
    },
  },
  {
    name: "positional-entry-is-not-a-catalog-entry",
    upstream: "lane typed-edge schema rejection",
    input: {
      seedHex: positionalEntrySeed,
      ops: [
        { op: "read", instance: "reader", provider: "alpha" },
        { op: "write", instance: "writer", provider: "beta", entry: beta },
      ],
    },
    expected: {
      ops: [{ error: true }, { error: true }],
      fileHex: positionalEntrySeed,
    },
  },
  {
    name: "refresh-credential-headers-are-rejected-before-network",
    upstream: "lane typed-edge secret rejection",
    input: {
      seedHex: credentialSeed,
      sequence: {
        network: [{ models: ["must-not-fetch"], checkedAt: 1000 }],
        ops: [{ op: "refresh", allowNetwork: true }],
      },
    },
    expected: {
      steps: [
        {
          op: "refresh",
          aborted: false,
          errors: ["dynamic:model_source"],
          models: ["embedded"],
          networkCalls: 0,
        },
      ],
      events: [],
      fileHex: credentialSeed,
    },
  },
];

const cases: Case[] = [];
for (const testCase of [...upstreamCases, ...refreshCases]) {
  cases.push(await runCase(testCase));
}
cases.push(...laneCases);

mkdirSync(dirname(TARGET), { recursive: true });
writeFileSync(
  TARGET,
  `${JSON.stringify(
    {
      generator: {
        script: SCRIPT,
        node: process.version,
        upstream: "@earendil-works/pi-coding-agent@1.10.0",
      },
      format: "catalog-store-v1",
      cases,
    },
    null,
    2,
  )}\n`,
  "utf8",
);
console.log(`${TARGET}: ${cases.length} cases`);
