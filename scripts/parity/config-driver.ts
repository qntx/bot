/// <reference types="node" />
/* oxlint-disable no-unsafe-type-assertion -- arguments are test-authored JSON in the shapes below */
/* oxlint-disable no-restricted-types -- trust decisions use null for "no decision" */
// Drives upstream @earendil-works/pi-coding-agent@1.10.0 config stores on a directory shared with a
// running ovo, for crates/ovo-config's live interop and lock-contention tests
// (`tests/it/interop_live.rs`). One command per process: `node scripts/parity/config-driver.ts
// <command> '<json>'`; the result is one JSON line on stdout. `hold-lock` prints `locked`, keeps a
// proper-lockfile lock for `ms` milliseconds, then prints `released`.
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

import { ProjectTrustStore, SettingsManager } from "@earendil-works/pi-coding-agent";

import { AuthStorage, readStoredCredential } from "./pi-config-internal.js";

type Args = Record<string, unknown>;
type Lockfile = {
  lock: (
    file: string,
    options: { realpath?: boolean; lockfilePath?: string; stale?: number; retries?: number },
  ) => Promise<() => Promise<void>>;
};

// proper-lockfile is pi's own dependency: resolve it from the pi package, as pi does.
const fromPi = createRequire(fileURLToPath(import.meta.resolve("@earendil-works/pi-coding-agent")));
const lockfileModule = (await import(pathToFileURL(fromPi.resolve("proper-lockfile")).href)) as {
  default: Lockfile;
};
const lockfile = lockfileModule.default;

const [command = "", raw = "{}"] = process.argv.slice(2);
const args = JSON.parse(raw) as Args;
const text = (key: string): string => {
  const value = args[key];
  if (typeof value !== "string") {
    throw new TypeError(`missing string argument ${key}`);
  }
  return value;
};

type Setter = { name: string; args: unknown[] };

async function settingsWrite(): Promise<unknown> {
  const manager = SettingsManager.create(text("cwd"), text("agentDir"));
  const thrown: string[] = [];
  for (const op of args["ops"] as Setter[]) {
    const method = (manager as unknown as Record<string, (...a: unknown[]) => unknown>)[op.name];
    if (typeof method !== "function") {
      throw new TypeError(`unknown setter ${op.name}`);
    }
    try {
      method.apply(manager, op.args);
    } catch (error) {
      thrown.push(error instanceof Error ? error.message : String(error));
    }
  }
  await manager.flush();
  return {
    thrown,
    errors: manager.drainErrors().map((e) => ({ scope: e.scope, message: e.error.message })),
  };
}

function settingsRead(): unknown {
  const manager = SettingsManager.create(text("cwd"), text("agentDir"));
  return {
    settings: manager.getSettings(),
    global: manager.getGlobalSettings(),
    project: manager.getProjectSettings(),
    errors: manager.drainErrors().map((e) => ({ scope: e.scope, message: e.error.message })),
  };
}

async function authModify(): Promise<unknown> {
  const { credential } = args;
  // oxlint-disable-next-line require-await -- the callback answers at once
  const answer = async (): Promise<unknown> => (credential === null ? undefined : credential);
  try {
    await AuthStorage.create(text("authPath")).modify(text("provider"), answer);
    return { ok: true };
  } catch (error) {
    return { ok: false, error: error instanceof Error ? error.message : String(error) };
  }
}

function authRead(): unknown {
  const providers = args["providers"] as string[];
  return Object.fromEntries(
    providers.map((id) => [id, readStoredCredential(id, text("authPath")) ?? null]),
  );
}

function trustSet(): unknown {
  try {
    new ProjectTrustStore(text("agentDir")).set(text("cwd"), args["decision"] as boolean | null);
    return { ok: true };
  } catch (error) {
    return { ok: false, error: error instanceof Error ? error.message : String(error) };
  }
}

function trustGet(): unknown {
  return { decision: new ProjectTrustStore(text("agentDir")).get(text("cwd")) };
}

async function holdLock(): Promise<unknown> {
  const options: { realpath: boolean; lockfilePath?: string; stale: number; retries: number } = {
    realpath: args["realpath"] === true,
    stale: typeof args["stale"] === "number" ? args["stale"] : 10_000,
    retries: 0,
  };
  if (typeof args["lockfilePath"] === "string") {
    options.lockfilePath = args["lockfilePath"];
  }
  const release = await lockfile.lock(text("path"), options);
  process.stdout.write("locked\n");
  await new Promise((resolve) => {
    setTimeout(resolve, typeof args["ms"] === "number" ? args["ms"] : 1000);
  });
  await release();
  return "released";
}

const COMMANDS: Record<string, () => unknown> = {
  "settings-write": settingsWrite,
  "settings-read": settingsRead,
  "auth-modify": authModify,
  "auth-read": authRead,
  "trust-set": trustSet,
  "trust-get": trustGet,
  "hold-lock": holdLock,
};

const run = COMMANDS[command];
if (!run) {
  throw new Error(`unknown command ${command}`);
}
const result = await run();
process.stdout.write(`${typeof result === "string" ? result : JSON.stringify(result)}\n`);
