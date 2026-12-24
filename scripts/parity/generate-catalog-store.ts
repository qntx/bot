/// <reference types="node" />
/* oxlint-disable no-await-in-loop -- scenario operations run strictly in order */
/* oxlint-disable no-restricted-types -- JSON data uses null for JS null and "absent" */
/* oxlint-disable no-unsafe-type-assertion -- declarative vector input is narrowed to the shapes below */
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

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
  return existsSync(path) ? hex(readFileSync(path)) : null;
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

async function runCase(testCase: Case): Promise<Case> {
  const root = mkdtempSync(join(tmpdir(), "ovo-catalog-store-"));
  try {
    const path = join(root, "models-store.json");
    const { seedHex } = testCase.input;
    if (typeof seedHex === "string") {
      writeFileSync(path, Buffer.from(seedHex, "hex"));
    }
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
const remoteWithValidators: JsonObject = {
  models: [omittedType, unknownType],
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
];

const cases: Case[] = [];
for (const testCase of upstreamCases) {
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
