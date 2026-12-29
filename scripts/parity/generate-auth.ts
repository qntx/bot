// Generates vectors/ai/auth-*.json from the REAL upstream modules:
// pi-ai's dist env-api-keys.js and pi-coding-agent's dist
// resolve-config-value.js / auth-storage.js (re-exported via
// pi-internal.js so types resolve to the published .d.ts). Store
// cases run ReadOnlyAuthStorage against real temp dirs — the strict
// read path our FileCredentialStore mirrors (AuthStorage is the
// best-effort writer; it masks corrupt files by design).
import { once } from "node:events";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { createModels, createProvider, InMemoryCredentialStore } from "@earendil-works/pi-ai";
import type { OAuthCredential } from "@earendil-works/pi-ai";

import {
  AuthStorage,
  findEnvKeys,
  getConfigValueEnvVarName,
  getConfigValueEnvVarNames,
  getEnvApiKey,
  getMissingConfigValueEnvVarNames,
  isCommandConfigValue,
  isConfigValueConfigured,
  resolveConfigValue,
  ReadOnlyAuthStorage,
} from "./pi-internal.js";

const apiKeyCases: unknown[] = [];
const envFixture: Record<string, string> = {
  ANTHROPIC_API_KEY: "sk-ant",
  ANTHROPIC_AUTH_TOKEN: "oauth-token",
  ANTHROPIC_OAUTH_TOKEN: "oauth-t",
  OPENAI_API_KEY: "sk-oai",
  AZURE_OPENAI_API_KEY: "sk-azure",
  XAI_API_KEY: "sk-xai",
  DEEPSEEK_API_KEY: "sk-ds",
  GROQ_API_KEY: "sk-groq",
  OPENROUTER_API_KEY: "sk-or",
};
for (const provider of [
  "anthropic",
  "openai",
  "azure",
  "xai",
  "deepseek",
  "groq",
  "openrouter",
  "unknown",
]) {
  apiKeyCases.push({
    name: `env-full-${provider}`,
    provider,
    env: envFixture,
    expected: {
      found: findEnvKeys(provider, envFixture) ?? null,
      key: getEnvApiKey(provider, envFixture) ?? null,
    },
  });
}
for (const [name, provider, env] of [
  ["anthropic-only-auth-token", "anthropic", { ANTHROPIC_AUTH_TOKEN: "tok" }],
  [
    "anthropic-no-api-key",
    "anthropic",
    { ANTHROPIC_AUTH_TOKEN: "tok", ANTHROPIC_OAUTH_TOKEN: "o" },
  ],
  ["openai-empty", "openai", { OPENAI_API_KEY: "" }],
  ["openai-missing", "openai", {}],
] as const) {
  apiKeyCases.push({
    name,
    provider,
    env,
    expected: {
      found: findEnvKeys(provider, env) ?? null,
      key: getEnvApiKey(provider, env) ?? null,
    },
  });
}

const envForTemplates: Record<string, string> = {
  A: "va",
  B: "vb",
  KEY: "vkey",
  N1: "1",
  N2: "2",
};
const configCases: unknown[] = [];
for (const config of [
  "$A",
  `\${A}`,
  "pre$A post",
  "$A$B",
  `\${A}-\${B}`,
  "$$",
  "$!",
  "$$A",
  "literal",
  "$MISSING",
  "pre$MISSING post",
  `\${}`,
  `\${1BAD}`,
  `\${_OK}`,
  "$A_extra",
  "$",
  "$-",
  "x$",
  "!echo hi",
  "!!",
]) {
  configCases.push({
    name: config.replaceAll(/[^a-zA-Z0-9]+/g, "_") || "literal",
    config,
    env: envForTemplates,
    expected: {
      is_command: isCommandConfigValue(config),
      env_var_name: getConfigValueEnvVarName(config) ?? null,
      env_var_names: getConfigValueEnvVarNames(config),
      missing: getMissingConfigValueEnvVarNames(config, envForTemplates),
      configured: isConfigValueConfigured(config, envForTemplates),
      // `!command` cases are parse-decision only — vectors never
      // execute commands.
      resolved: isCommandConfigValue(config)
        ? "<command>"
        : (resolveConfigValue(config, envForTemplates) ?? null),
    },
  });
}

const storeCases: unknown[] = [];
const authDocs: Array<[string, Record<string, unknown>]> = [
  ["empty", {}],
  ["api-key", { anthropic: { type: "api_key", key: "sk-ant" } }],
  [
    "api-key-env-template",
    { openai: { type: "api_key", key: `\${KEY}`, env: { KEY: "resolved" } } },
  ],
  ["api-key-command", { xai: { type: "api_key", key: "!pass show xai" } }],
  [
    "oauth",
    {
      anthropic: {
        type: "oauth",
        access: "a",
        refresh: "r",
        expires: 1_900_000_000_000,
        extra: "x",
      },
    },
  ],
  ["invalid-type", { p: { type: "weird" } }],
  ["missing-expires", { p: { type: "oauth", access: "a", refresh: "r" } }],
];
for (const [name, data] of authDocs) {
  const dir = mkdtempSync(join(tmpdir(), "ovo-auth-"));
  const authPath = join(dir, "auth.json");
  writeFileSync(authPath, `${JSON.stringify(data, null, 2)}\n`, {
    encoding: "utf8",
    mode: 0o600,
  });
  try {
    const storage = new ReadOnlyAuthStorage(authPath);
    const read: Record<string, unknown> = {};
    // oxlint-disable-next-line no-await-in-loop -- cases run sequentially
    const list = await storage.list();
    for (const id of Object.keys(data)) {
      // oxlint-disable-next-line no-await-in-loop -- deterministic order
      read[id] = (await storage.read(id)) ?? null;
    }
    storeCases.push({ name, data, expected: { read, list } });
  } catch (error) {
    storeCases.push({
      name,
      data,
      expected: { error: error instanceof Error ? error.message : String(error) },
    });
  }
  rmSync(dir, { recursive: true, force: true });
}

// File-backend write cases: the real FileAuthStorageBackend +
// AuthStorage. Every case carries the seed file text (null = missing
// file), the operations the replay performs in order, and the expected
// per-op results plus the exact final file bytes.
type WriteOp =
  | { op: "modify"; provider: string; credential: Record<string, unknown> }
  | { op: "delete"; provider: string }
  | { op: "read"; provider: string };
const writeCases: unknown[] = [];
const runWriteCase = async (
  name: string,
  seed: string | undefined,
  ops: WriteOp[],
): Promise<void> => {
  const dir = mkdtempSync(join(tmpdir(), "ovo-auth-write-"));
  const authPath = join(dir, "auth.json");
  if (seed !== undefined) {
    writeFileSync(authPath, seed, { encoding: "utf8", mode: 0o600 });
  }
  const storage = AuthStorage.create(authPath);
  const results: unknown[] = [];
  for (const op of ops) {
    if (op.op === "modify") {
      const { credential } = op;
      const set = async (): Promise<unknown> => {
        await Promise.resolve();
        return credential;
      };
      // oxlint-disable-next-line no-await-in-loop -- ops run in order
      results.push(await storage.modify(op.provider, set));
    } else if (op.op === "delete") {
      // oxlint-disable-next-line no-await-in-loop -- ops run in order
      await storage.delete(op.provider);
      results.push(null);
    } else {
      // oxlint-disable-next-line no-await-in-loop -- ops run in order
      results.push((await storage.read(op.provider)) ?? null);
    }
  }
  writeCases.push({
    name,
    seed,
    ops,
    expected: { results, file: readFileSync(authPath, "utf8") },
  });
  rmSync(dir, { recursive: true, force: true });
};
await runWriteCase("modify-roundtrip", undefined, [
  { op: "modify", provider: "anthropic", credential: { type: "api_key", key: "sk-ant" } },
  { op: "read", provider: "anthropic" },
]);
// Key order: existing keys keep file order, a new key is appended.
await runWriteCase(
  "write-order",
  `${JSON.stringify(
    {
      zeta: { type: "api_key", key: "sk-z" },
      alpha: { type: "api_key", key: "sk-a" },
      midi: { type: "api_key", key: "sk-m" },
      beta: { type: "api_key", key: "sk-b" },
      omega: { type: "api_key", key: "sk-o" },
    },
    null,
    2,
  )}\n`,
  [
    { op: "modify", provider: "midi", credential: { type: "api_key", key: "sk-m2" } },
    { op: "modify", provider: "kappa", credential: { type: "api_key", key: "sk-k" } },
  ],
);
// OAuth expiry is a millisecond integer: JS prints it without ".0".
await runWriteCase("write-oauth-expires", undefined, [
  {
    op: "modify",
    provider: "anthropic",
    credential: { type: "oauth", access: "a", refresh: "r", expires: 1_700_000_000_000 },
  },
]);
// Delete keeps the remaining key in place.
await runWriteCase(
  "write-delete",
  `${JSON.stringify(
    {
      first: { type: "api_key", key: "sk-1" },
      second: { type: "api_key", key: "sk-2" },
    },
    null,
    2,
  )}\n`,
  [
    { op: "delete", provider: "first" },
    { op: "read", provider: "second" },
  ],
);

// Run each combination through pi's own resolution and serialized store. In
// the stopped cases a write is queued while the exchange is still in flight.
const now = 1_800_000_000_000;
const id = "rotating";
const token = (access: string, remaining: number): OAuthCredential => ({
  type: "oauth",
  access,
  refresh: "synthetic",
  expires: now + remaining,
});
type Next = "repeat" | "restart" | "delete" | "switch";
const unexpected = (): never => {
  throw new Error("unexpected model request");
};
const provide =
  <T>(value: T) =>
  async () => {
    await Promise.resolve();
    return value;
  };
async function rotationCase(remaining: number | undefined, next: Next, stop: boolean) {
  const credentials = new InMemoryCredentialStore();
  if (remaining !== undefined) {
    await credentials.modify(id, provide(token("stale-access", remaining)));
  }
  const gate = new EventTarget();
  let exchanges = 0;
  const open = () => {
    const models = createModels({ credentials });
    models.setProvider(
      createProvider({
        id,
        models: [],
        api: { stream: unexpected, streamSimple: unexpected },
        auth: {
          oauth: {
            name: "Synthetic",
            login: unexpected,
            toAuth: async ({ access }) => {
              await Promise.resolve();
              return { apiKey: access };
            },
            refresh: async () => {
              exchanges += 1;
              if (stop) {
                gate.dispatchEvent(new Event("entered"));
                await once(gate, "release");
              }
              return token("rotated-access", 3_600_000);
            },
          },
        },
      }),
    );
    return models;
  };
  const models = open();
  const controller = new AbortController();
  const result = models.getAuth(id, { signal: controller.signal });
  if (stop) {
    await once(gate, "entered");
    controller.abort();
  }
  let first;
  try {
    const resolved = await result;
    first = resolved?.auth.apiKey ?? null;
  } catch (error) {
    if (!(error instanceof Error && error.name === "AbortError")) {
      throw error;
    }
    first = "stopped";
  }
  const queued =
    next === "delete"
      ? credentials.delete(id)
      : credentials.modify(id, provide(next === "switch" ? token("other", 3_600_000) : undefined));
  gate.dispatchEvent(new Event("release"));
  await queued;
  const stored = await credentials.read(id);
  const repeat = await (next === "restart" ? open() : models).getAuth(id);
  return {
    name: `${remaining ?? "absent"}-${stop ? "stop-" : ""}${next}`,
    remaining: remaining ?? null,
    next,
    stop,
    expected: {
      first,
      stored: stored?.type === "oauth" ? stored.access : null,
      repeat: repeat?.auth.apiKey ?? null,
      exchanges,
    },
  };
}
const realNow = Date.now;
let rotations;
try {
  Date.now = () => now;
  const schedules = [undefined, 300_001, 300_000, 0].flatMap((remaining) =>
    (["repeat", "restart", "delete", "switch"] as const).flatMap((next) => {
      const cases = [rotationCase(remaining, next, false)];
      if (remaining === 0 || remaining === 300_000) {
        cases.push(rotationCase(remaining, next, true));
      }
      return cases;
    }),
  );
  rotations = await Promise.all(schedules);
} finally {
  Date.now = realNow;
}

const generator = {
  script: "scripts/parity/generate-auth.ts",
  node: process.version,
  upstream: "@earendil-works/pi-ai@1.10.0",
};
for (const [file, cases] of [
  ["vectors/ai/auth-apikey.json", apiKeyCases],
  ["vectors/ai/auth-config.json", configCases],
  ["vectors/ai/auth-store.json", storeCases],
  ["vectors/ai/auth-write.json", writeCases],
  ["vectors/ai/auth-oauth.json", rotations],
] as const) {
  writeFileSync(file, `${JSON.stringify({ generator, cases }, null, 2)}\n`);
}
console.log(
  `apikey=${apiKeyCases.length} config=${configCases.length} store=${storeCases.length} write=${writeCases.length}`,
);
