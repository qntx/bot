/**
 * `generate-providers.ts` — vectors for the built-in providers ovo registers (AI-PROVIDERS-ALL):
 * from pi's real `builtinProviders()`, each provider's id, name, base URL, headers, auth names, and
 * the result of its API-key `resolve` for a set of environments and stored credentials. Run with
 * `node scripts/parity/generate-providers.ts`.
 */
import { readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

type Json = Record<string, unknown>;
type Resolve = (input: {
  ctx: {
    env: (name: string) => Promise<string | undefined>;
    fileExists: (path: string) => Promise<boolean>;
  };
  credential: Json | undefined;
  signal: AbortSignal;
}) => Promise<unknown>;
type Provider = {
  id: string;
  name: string;
  baseUrl?: string;
  headers?: unknown;
  auth: { apiKey?: { name: string; resolve: Resolve }; oauth?: { name: string } };
};

function isProviderList(value: unknown): value is Provider[] {
  return (
    Array.isArray(value) &&
    value.every((entry) => typeof entry === "object" && entry !== null && "id" in entry)
  );
}

function isAllModule(value: unknown): value is { builtinProviders: () => unknown } {
  return (
    typeof value === "object" &&
    value !== null &&
    "builtinProviders" in value &&
    typeof value.builtinProviders === "function"
  );
}

const all: unknown = await import(import.meta.resolve("@earendil-works/pi-ai/providers/all"));
const builtin = isAllModule(all) ? all.builtinProviders() : undefined;
if (!isProviderList(builtin)) {
  throw new Error("providers/all dist module has no builtinProviders");
}

const root = join(import.meta.dirname, "../..");
const registered = new Set(
  readdirSync(join(root, "crates/ovo-ai/catalog"))
    .filter((file) => file.endsWith(".json"))
    .map((file) => file.slice(0, -".json".length)),
);

type EnvCase = [string, Json, Json | undefined, string[]?];

/** Cases for every provider; `KEY` stands for the provider's API key variable. */
const COMMON_CASES: EnvCase[] = [
  ["none", {}, undefined],
  ["empty-value", { KEY: "" }, undefined],
  ["env-key", { KEY: "from-env" }, undefined],
  ["stored-key", { KEY: "from-env" }, { type: "api_key", key: "stored", env: { REGION: "eu" } }],
  ["stored-without-key", { KEY: "from-env" }, { type: "api_key" }],
];

/** Anthropic's own resolution branches. */
const ANTHROPIC_CASES: EnvCase[] = [
  ["auth-token", { ANTHROPIC_AUTH_TOKEN: "tok", ANTHROPIC_API_KEY: "key" }, undefined],
  [
    "oauth-token-before-api-key",
    { ANTHROPIC_OAUTH_TOKEN: "oat", ANTHROPIC_API_KEY: "key" },
    undefined,
  ],
  ["api-key", { ANTHROPIC_API_KEY: "key" }, undefined],
  ["empty-auth-token", { ANTHROPIC_AUTH_TOKEN: "", ANTHROPIC_API_KEY: "key" }, undefined],
  [
    "federation",
    {
      ANTHROPIC_FEDERATION_RULE_ID: "rule",
      ANTHROPIC_ORGANIZATION_ID: "org",
      ANTHROPIC_IDENTITY_TOKEN_FILE: "/token",
    },
    undefined,
  ],
  [
    "federation-with-optional-ids",
    {
      ANTHROPIC_FEDERATION_RULE_ID: "rule",
      ANTHROPIC_ORGANIZATION_ID: "org",
      ANTHROPIC_IDENTITY_TOKEN_FILE: "/token",
      ANTHROPIC_SERVICE_ACCOUNT_ID: "sa",
      ANTHROPIC_WORKSPACE_ID: "",
    },
    undefined,
  ],
  [
    "federation-incomplete",
    { ANTHROPIC_FEDERATION_RULE_ID: "rule", ANTHROPIC_IDENTITY_TOKEN_FILE: "/t" },
    undefined,
  ],
  [
    "api-key-before-federation",
    {
      ANTHROPIC_API_KEY: "key",
      ANTHROPIC_FEDERATION_RULE_ID: "rule",
      ANTHROPIC_ORGANIZATION_ID: "org",
      ANTHROPIC_IDENTITY_TOKEN_FILE: "/token",
    },
    undefined,
  ],
];

const ADC_HOME = "/home/vertex-adc";
const ADC_ENV = { HOME: ADC_HOME };
const ADC_DEFAULT = `${ADC_HOME}/.config/gcloud/application_default_credentials.json`;

/**
 * Vertex's ADC decision tree. `files` lists real filesystem paths; the mocked `ctx.fileExists`
 * performs upstream's leading-`~` expansion before consulting that list. `HOME` pins the well-known
 * ADC location so the generating machine never enters the frozen input.
 */
const VERTEX_CASES: EnvCase[] = [
  [
    "adc-default-path",
    { ...ADC_ENV, GOOGLE_CLOUD_PROJECT: "proj", GOOGLE_CLOUD_LOCATION: "loc" },
    undefined,
    [ADC_DEFAULT],
  ],
  [
    "adc-explicit-path",
    {
      GOOGLE_APPLICATION_CREDENTIALS: "/sa.json",
      GOOGLE_CLOUD_PROJECT: "proj",
      GOOGLE_CLOUD_LOCATION: "loc",
    },
    undefined,
    ["/sa.json"],
  ],
  [
    "adc-file-missing",
    { ...ADC_ENV, GOOGLE_CLOUD_PROJECT: "proj", GOOGLE_CLOUD_LOCATION: "loc" },
    undefined,
    [],
  ],
  ["adc-no-project", { ...ADC_ENV, GOOGLE_CLOUD_LOCATION: "loc" }, undefined, [ADC_DEFAULT]],
  ["adc-no-location", { ...ADC_ENV, GOOGLE_CLOUD_PROJECT: "proj" }, undefined, [ADC_DEFAULT]],
  [
    "adc-gcloud-project-fallback",
    { ...ADC_ENV, GCLOUD_PROJECT: "proj", GOOGLE_CLOUD_LOCATION: "loc" },
    undefined,
    [ADC_DEFAULT],
  ],
  [
    "adc-credential-env",
    {},
    {
      type: "api_key",
      env: {
        GOOGLE_APPLICATION_CREDENTIALS: "/sa.json",
        GOOGLE_CLOUD_PROJECT: "proj",
        GOOGLE_CLOUD_LOCATION: "loc",
      },
    },
    ["/sa.json"],
  ],
  [
    "key-beats-adc",
    {
      ...ADC_ENV,
      GOOGLE_CLOUD_API_KEY: "key",
      GOOGLE_CLOUD_PROJECT: "proj",
      GOOGLE_CLOUD_LOCATION: "loc",
    },
    undefined,
    [ADC_DEFAULT],
  ],
];

const PRIMARY_KEY: Record<string, string> = {
  anthropic: "ANTHROPIC_API_KEY",
  deepseek: "DEEPSEEK_API_KEY",
  google: "GEMINI_API_KEY",
  "google-vertex": "GOOGLE_CLOUD_API_KEY",
  groq: "GROQ_API_KEY",
  openai: "OPENAI_API_KEY",
  openrouter: "OPENROUTER_API_KEY",
  "qwen-token-plan": "QWEN_TOKEN_PLAN_TEAM_API_KEY",
  "qwen-token-plan-cn": "QWEN_TOKEN_PLAN_TEAM_CN_API_KEY",
  "qwen-token-plan-individual": "QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY",
  "qwen-token-plan-individual-cn": "QWEN_TOKEN_PLAN_INDIVIDUAL_CN_API_KEY",
  xai: "XAI_API_KEY",
};

/** Alias precedence cases for Qwen's specific-before-regional key lists. */
const QWEN_ALIAS_CASES: Record<string, EnvCase[]> = {
  "qwen-token-plan": [
    [
      "team-beats-regional",
      { QWEN_TOKEN_PLAN_TEAM_API_KEY: "team", QWEN_TOKEN_PLAN_API_KEY: "regional" },
      undefined,
    ],
    ["regional-fallback", { QWEN_TOKEN_PLAN_API_KEY: "regional" }, undefined],
  ],
  "qwen-token-plan-cn": [
    [
      "team-beats-regional",
      { QWEN_TOKEN_PLAN_TEAM_CN_API_KEY: "team-cn", QWEN_TOKEN_PLAN_CN_API_KEY: "regional-cn" },
      undefined,
    ],
    ["regional-fallback", { QWEN_TOKEN_PLAN_CN_API_KEY: "regional-cn" }, undefined],
  ],
  "qwen-token-plan-individual": [
    [
      "individual-beats-regional",
      { QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY: "individual", QWEN_TOKEN_PLAN_API_KEY: "regional" },
      undefined,
    ],
    ["regional-fallback", { QWEN_TOKEN_PLAN_API_KEY: "regional" }, undefined],
  ],
  "qwen-token-plan-individual-cn": [
    [
      "individual-beats-regional",
      {
        QWEN_TOKEN_PLAN_INDIVIDUAL_CN_API_KEY: "individual-cn",
        QWEN_TOKEN_PLAN_CN_API_KEY: "regional-cn",
      },
      undefined,
    ],
    ["regional-fallback", { QWEN_TOKEN_PLAN_CN_API_KEY: "regional-cn" }, undefined],
  ],
};

/** Replace the placeholder `KEY` with the provider's API key variable. */
function forProvider(env: Json, provider: string): Json {
  const key = PRIMARY_KEY[provider];
  if (key === undefined) {
    throw new Error(`no API key variable recorded for ${provider}`);
  }
  return Object.fromEntries(
    Object.entries(env).map(([name, value]) => [name === "KEY" ? key : name, value]),
  );
}

const cases: Json[] = [];
for (const provider of builtin.filter((entry) => registered.has(entry.id))) {
  const { apiKey } = provider.auth;
  const resolutions: Json[] = [];
  for (const [name, rawEnv, credential, files] of [
    ...COMMON_CASES,
    ...(provider.id === "anthropic" ? ANTHROPIC_CASES : []),
    ...(provider.id === "google-vertex" ? VERTEX_CASES : []),
    ...(QWEN_ALIAS_CASES[provider.id] ?? []),
  ]) {
    const env = forProvider(rawEnv, provider.id);
    // oxlint-disable-next-line no-await-in-loop -- one resolution per case, in order
    const result = await apiKey?.resolve({
      ctx: {
        // oxlint-disable-next-line require-await -- the context reads an in-memory snapshot
        env: async (variable) => {
          const value = env[variable];
          return typeof value === "string" ? value : undefined;
        },
        // oxlint-disable-next-line require-await -- the fixture is an in-memory path set
        fileExists: async (path) => {
          const home = typeof env["HOME"] === "string" ? env["HOME"] : undefined;
          const expanded =
            home !== undefined && path.startsWith("~") ? `${home}${path.slice(1)}` : path;
          return (files ?? []).includes(expanded);
        },
      },
      credential,
      signal: new AbortController().signal,
    });
    resolutions.push({
      name,
      env,
      credential: credential ?? null,
      files: files ?? [],
      result: result ?? null,
    });
  }
  cases.push({
    id: provider.id,
    name: provider.name,
    baseUrl: provider.baseUrl ?? null,
    headers: provider.headers ?? null,
    apiKeyAuth: apiKey?.name ?? null,
    oauth: provider.auth.oauth?.name ?? null,
    resolutions,
  });
}
if (cases.length !== registered.size) {
  throw new Error(`builtinProviders() lacks some of ${[...registered].join(", ")}`);
}

const target = "vectors/ai/providers.json";
writeFileSync(
  join(root, target),
  `${JSON.stringify(
    {
      generator: {
        script: "scripts/parity/generate-providers.ts",
        node: process.version,
        upstream: "@earendil-works/pi-ai@1.10.0",
      },
      cases,
    },
    null,
    2,
  )}\n`,
);
console.log(`${target}: ${cases.length} providers`);
