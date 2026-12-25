/// <reference types="node" />
/* oxlint-disable no-restricted-types -- JSON data uses null for JS null */
import { mkdirSync, writeFileSync } from "node:fs";

import { SessionManager } from "@earendil-works/pi-coding-agent";
import type { SessionEntry } from "@earendil-works/pi-coding-agent";

import { serializeSessionBranch } from "./pi-internal.js";

// SESSION-EXPORT vectors: literal session trees replayed through upstream's real
// `serializeSessionBranch` from `@earendil-works/pi-coding-agent@1.10.0`. The export clock is
// fixed by replacing Date; trailing entries carry `$parentId`/`$timestamp` tokens that the
// upstream factory and the Rust replay both replace with the arguments their factory receives.

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
type JsonObject = Record<string, Json>;
type Case = { name: string; input: JsonObject; expected: JsonObject; classes: string[] };

const T0 = Date.UTC(2026, 0, 2, 3, 4, 5, 678);
const RealDate = Date;
class FakeDate extends RealDate {
  constructor(...args: unknown[]) {
    if (args.length === 0) {
      super(T0);
    } else {
      // oxlint-disable-next-line no-unsafe-type-assertion -- forwards the caller's own arguments
      super(...(args as [string]));
    }
  }

  static override now(): number {
    return T0;
  }
}
// oxlint-disable-next-line no-unsafe-type-assertion -- the fixed export clock must satisfy the Date constructor shape
globalThis.Date = FakeDate as DateConstructor;

const user = (text: string, timestamp = 1): JsonObject => ({
  role: "user",
  content: text,
  timestamp,
});

const header = (id: string): JsonObject => ({
  type: "session",
  version: 3,
  id,
  timestamp: "2026-01-01T00:00:00.000Z",
  cwd: "/project",
});

const message = (
  id: string,
  parentId: string | null,
  text: string,
  extra: JsonObject = {},
): JsonObject => ({
  type: "message",
  id,
  parentId,
  timestamp: "2026-01-01T00:00:01.000Z",
  message: user(text),
  ...extra,
});

const trailingShare = (id: string): JsonObject => ({
  type: "custom",
  customType: "pi.share",
  id,
  parentId: "$parentId",
  timestamp: "$timestamp",
  data: {
    viewer: "export",
  },
});

const forkRecords = (): JsonObject[] => [
  header("export-session"),
  message("root0001", null, "root", {
    extensionData: {
      preserved: true,
    },
  }),
  message("sibling1", "root0001", "mainline sibling"),
  message("fork0001", "root0001", "fork child"),
];

const fill = (value: Json, parentId: string | null, timestamp: string): Json => {
  if (value === "$parentId") {
    return parentId;
  }
  if (value === "$timestamp") {
    return timestamp;
  }
  if (Array.isArray(value)) {
    return value.map((item) => fill(item, parentId, timestamp));
  }
  if (value !== null && typeof value === "object") {
    const out: JsonObject = {};
    for (const [key, child] of Object.entries(value)) {
      out[key] = fill(child, parentId, timestamp);
    }
    return out;
  }
  return value;
};

const fillObject = (entry: JsonObject, parentId: string | null, timestamp: string): JsonObject => {
  const out: JsonObject = {};
  for (const [key, child] of Object.entries(entry)) {
    out[key] = fill(child, parentId, timestamp);
  }
  return out;
};

function asSessionEntries(records: ReadonlyArray<JsonObject>): SessionEntry[] {
  // oxlint-disable-next-line no-unsafe-type-assertion -- vector literals are upstream-shaped by construction
  return records as unknown as SessionEntry[];
}

function run(name: string, records: JsonObject[], trailing: JsonObject[]): Case {
  const manager = SessionManager.inMemory("/project", undefined, asSessionEntries(records));
  const jsonl = serializeSessionBranch(manager, (parentId, timestamp) =>
    trailing.map((entry) => fillObject(entry, parentId, timestamp)),
  );
  return {
    name,
    input: {
      cwd: "/project",
      records,
      trailing,
    },
    expected: {
      jsonl,
    },
    classes: [],
  };
}

const cases: Case[] = [
  run("empty-branch", [header("empty-export")], []),
  run("fork-two-entries", forkRecords(), []),
  run("fork-with-trailing", forkRecords(), [trailingShare("tail0001")]),
  run("empty-with-trailing", [header("empty-export")], [trailingShare("tail0001")]),
  run(
    "dangling-parent-is-reset",
    [header("dangling-export"), message("root0001", "missing", "dangling root")],
    [],
  ),
];

mkdirSync("vectors/session", { recursive: true });
const path = "vectors/session/export.json";
writeFileSync(
  path,
  `${JSON.stringify(
    {
      generator: {
        script: "scripts/parity/generate-session-export.ts",
        node: process.version,
        upstream: "@earendil-works/pi-coding-agent@1.10.0",
      },
      cases,
    },
    null,
    2,
  )}\n`,
);
console.log(`${path}: ${cases.length} cases`);
