/**
 * `generate-providers.ts` — vectors for the built-in providers ovo registers (AI-PROVIDERS-ALL):
 * from pi's real `builtinProviders()`, each provider's id, name, base URL, headers, auth names, and
 * the result of its API-key `resolve` for a set of environments and stored credentials. For the
 * OpenCode providers it also records the outgoing request headers of synthetic stream and
 * stream-simple calls. Run with `node scripts/parity/generate-providers.ts`.
 */
import { once } from "node:events";
import { mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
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
  getModels: () => Array<{ id: string; api: string; baseUrl?: string }>;
  stream: (model: unknown, context: unknown, options: Json) => { result: () => Promise<unknown> };
  streamSimple: (
    model: unknown,
    context: unknown,
    options: Json,
  ) => { result: () => Promise<unknown> };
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

type ModelsRegistry = {
  stream: (model: unknown, context: unknown, options: Json) => { result: () => Promise<unknown> };
  streamSimple: (
    model: unknown,
    context: unknown,
    options: Json,
  ) => { result: () => Promise<unknown> };
};

type MutableModelsRegistry = ModelsRegistry & {
  setProvider: (provider: Provider) => void;
};

function isModelsModule(value: unknown): value is { builtinModels: () => ModelsRegistry } {
  return (
    typeof value === "object" &&
    value !== null &&
    "builtinModels" in value &&
    typeof value.builtinModels === "function"
  );
}

function isCreateModelsModule(
  value: unknown,
): value is { createModels: (options?: Json) => MutableModelsRegistry } {
  return (
    typeof value === "object" &&
    value !== null &&
    "createModels" in value &&
    typeof value.createModels === "function"
  );
}

const all: unknown = await import(import.meta.resolve("@earendil-works/pi-ai/providers/all"));
const builtin = isAllModule(all) ? all.builtinProviders() : undefined;
if (!isProviderList(builtin)) {
  throw new Error("providers/all dist module has no builtinProviders");
}

const root = join(import.meta.dirname, "../..");

/** The static, key-backed chat providers ovo registers, in pi's `builtinProviders()` order. */
const EXPECTED_PROVIDERS = [
  "amazon-bedrock",
  "ant-ling",
  "anthropic",
  "azure",
  "baseten",
  "cerebras",
  "cloudflare-ai-gateway",
  "cloudflare-workers-ai",
  "deepseek",
  "fireworks",
  "github-copilot",
  "google",
  "google-vertex",
  "groq",
  "huggingface",
  "kimi-coding",
  "meta",
  "minimax",
  "minimax-cn",
  "mistral",
  "moonshotai",
  "moonshotai-cn",
  "nvidia",
  "openai",
  "openai-codex",
  "opencode",
  "opencode-go",
  "openrouter",
  "qwen-token-plan",
  "qwen-token-plan-cn",
  "qwen-token-plan-individual",
  "qwen-token-plan-individual-cn",
  "radius",
  "together",
  "vercel-ai-gateway",
  "xai",
  "xiaomi",
  "xiaomi-token-plan-ams",
  "xiaomi-token-plan-cn",
  "xiaomi-token-plan-sgp",
  "zai",
  "zai-coding-cn",
] as const;

const catalogProviders = readdirSync(join(root, "crates/ovo-ai/catalog"))
  .filter((file) => file.endsWith(".json"))
  .map((file) => file.slice(0, -".json".length));
const missingCatalogs = EXPECTED_PROVIDERS.filter((id) => !catalogProviders.includes(id));
const extraCatalogs = catalogProviders.filter(
  (id) => !(EXPECTED_PROVIDERS as ReadonlyArray<string>).includes(id) && id !== "google-ai-ultra",
);
if (missingCatalogs.length > 0 || extraCatalogs.length > 0) {
  throw new Error(
    `catalog set differs from the registered subset; missing: ${missingCatalogs.join(", ") || "none"}; extra: ${extraCatalogs.join(", ") || "none"}`,
  );
}
const registered = new Set<string>(EXPECTED_PROVIDERS);

const SSE = [
  'data: {"id":"c1","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
  "",
  "data: [DONE]",
  "",
  "",
].join("\n");

type CapturedRequest = {
  url: string;
  method: string;
  headers: Record<string, string>;
  body: string;
};

/** Headers safe to freeze: SDK telemetry and pi's platform-dependent UA stay out. */
function frozenHeaders(
  headersInit: ConstructorParameters<typeof Headers>[0],
): Record<string, string> {
  const headers: Record<string, string> = {};
  for (const [key, value] of new Headers(headersInit)) {
    if (!key.startsWith("x-stainless-") && !(key === "user-agent" && value.startsWith("pi/"))) {
      headers[key] = value;
    }
  }
  return headers;
}

/** A `fetch` double that records the request the real provider dispatch assembles. */
function captureFetch(recorded: CapturedRequest[]): typeof globalThis.fetch {
  return async (url: string | URL | Request, init?: RequestInit) => {
    const headers = frozenHeaders(init?.headers);
    recorded.push({
      url: url instanceof URL ? url.href : typeof url === "string" ? url : url.url,
      method: init?.method ?? (url instanceof Request ? url.method : "GET"),
      headers,
      body: typeof init?.body === "string" ? init.body : await new Response(init?.body).text(),
    });
    return new Response(SSE, { status: 200, headers: { "content-type": "text/event-stream" } });
  };
}

type FederationTokenResponse = {
  access_token: string;
  expires_in: number;
};

type FederationTokenResponses = [FederationTokenResponse, ...FederationTokenResponse[]];

type FederationRecorded = {
  exchanges: Json[];
  messages: Json[];
};

const ANTHROPIC_FEDERATION_SSE = [
  "event: message_start",
  'data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":0}}}',
  "",
  "event: message_delta",
  'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}',
  "",
  "event: message_stop",
  'data: {"type":"message_stop"}',
  "",
  "",
].join("\n");

function federationJsonResponse(body: FederationTokenResponse): Response {
  return Response.json(body, { status: 200 });
}

function jsonObject(value: unknown): value is Json {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parsedJsonObject(text: string): Json {
  const parsed: unknown = JSON.parse(text);
  if (!jsonObject(parsed)) {
    throw new Error("federation exchange body is not a JSON object");
  }
  return parsed;
}

/**
 * The SDK-shaped fetch double for federation scenarios. Token-exchange requests capture their JSON
 * body; inference requests capture headers only because `AI-API-ANTHROPIC` owns the body.
 */
function federationFetch(
  recorded: FederationRecorded,
  tokenResponses: FederationTokenResponses,
  driver: FederationScenario["driver"],
) {
  const events = new EventTarget();
  const gated = {
    "advisory-renewal": 2,
    "late-config": 1,
    "late-return-config": 1,
    sequential: 0,
    "simultaneous-expiry": 0,
  }[driver];
  const fetch: typeof globalThis.fetch = async (url, init) => {
    const requestUrl = url instanceof URL ? url.href : typeof url === "string" ? url : url.url;
    const headers = frozenHeaders(init?.headers);
    const body = typeof init?.body === "string" ? init.body : await new Response(init?.body).text();
    if (requestUrl.includes("/v1/oauth/token")) {
      const response = tokenResponses[recorded.exchanges.length];
      recorded.exchanges.push({
        headers,
        body: parsedJsonObject(body),
      });
      if (response === undefined) {
        return Response.json({ error: "unexpected token exchange" }, { status: 500 });
      }
      if (recorded.exchanges.length === gated) {
        events.dispatchEvent(new Event("started"));
        await once(events, "release", { signal: AbortSignal.timeout(2000) });
      }
      return federationJsonResponse(response);
    }
    recorded.messages.push({ headers });
    return new Response(ANTHROPIC_FEDERATION_SSE, {
      status: 200,
      headers: { "content-type": "text/event-stream" },
    });
  };
  return {
    fetch,
    release: () => events.dispatchEvent(new Event("release")),
    waitForExchange: async () => once(events, "started", { signal: AbortSignal.timeout(2000) }),
  };
}

type FederationScenario = {
  name: string;
  driver:
    | "sequential"
    | "advisory-renewal"
    | "simultaneous-expiry"
    | "late-config"
    | "late-return-config";
  workspaces: string[];
  tokenResponses: FederationTokenResponses;
};

/** Capture one SDK 0.129.0 federation/cache scenario through pi's real adapter. */
async function captureAnthropicFederation(provider: Provider): Promise<Json> {
  const directory = mkdtempSync(join(tmpdir(), "ovo-federation-vector-"));
  const tokenFile = join(directory, "identity.jwt");
  writeFileSync(tokenFile, "assertion");
  const context = { messages: [{ role: "user", content: "hi", timestamp: 0 }] };
  const model = {
    id: "m",
    name: "m",
    api: "anthropic-messages",
    provider: "anthropic",
    baseUrl: "https://federation.invalid",
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    reasoning: false,
    contextWindow: 1000,
    maxTokens: 100,
  };
  const baseEnv = {
    ANTHROPIC_FEDERATION_RULE_ID: "rule",
    ANTHROPIC_ORGANIZATION_ID: "org",
    ANTHROPIC_IDENTITY_TOKEN_FILE: tokenFile,
    ANTHROPIC_SERVICE_ACCOUNT_ID: "sa",
    ANTHROPIC_WORKSPACE_ID: "ws",
  };
  const scenarios: FederationScenario[] = [
    {
      name: "cache-reuse",
      driver: "sequential",
      workspaces: ["ws", "ws"],
      tokenResponses: [{ access_token: "reuse-token", expires_in: 130 }],
    },
    {
      name: "advisory-renewal",
      driver: "advisory-renewal",
      workspaces: ["ws", "ws", "ws"],
      tokenResponses: [
        { access_token: "advisory-token-1", expires_in: 119.9 },
        { access_token: "advisory-token-2", expires_in: 130 },
      ],
    },
    {
      name: "simultaneous-expiry",
      driver: "simultaneous-expiry",
      workspaces: ["ws", "ws", "ws"],
      tokenResponses: [
        { access_token: "mandatory-token-1", expires_in: 29.9 },
        { access_token: "mandatory-token-2", expires_in: 130 },
      ],
    },
    {
      name: "configuration-change",
      driver: "sequential",
      workspaces: ["ws", "changed", "ws"],
      tokenResponses: [
        { access_token: "config-token-a", expires_in: 3600 },
        { access_token: "config-token-b", expires_in: 3600 },
        { access_token: "config-token-a2", expires_in: 3600 },
      ],
    },
    {
      name: "late-old-configuration",
      driver: "late-config",
      workspaces: ["ws", "changed"],
      tokenResponses: [
        { access_token: "late-token-a", expires_in: 3600 },
        { access_token: "current-token-b", expires_in: 3600 },
      ],
    },
    {
      name: "late-returned-configuration",
      driver: "late-return-config",
      workspaces: ["ws", "changed", "ws", "ws", "ws"],
      tokenResponses: [
        { access_token: "late-ws-token", expires_in: 3600 },
        { access_token: "changed-token", expires_in: 3600 },
        { access_token: "current-ws-token", expires_in: 3600 },
      ],
    },
  ];

  const captureScenario = async (scenario: FederationScenario): Promise<Json> => {
    const recorded: FederationRecorded = { exchanges: [], messages: [] };
    const { fetch, release, waitForExchange } = federationFetch(
      recorded,
      scenario.tokenResponses,
      scenario.driver,
    );
    const start = (workspace: string) =>
      provider.stream(model, context, {
        env: { ...baseEnv, ANTHROPIC_WORKSPACE_ID: workspace },
        maxRetries: 0,
        fetch,
      });
    if (scenario.driver === "sequential") {
      for (const workspace of scenario.workspaces) {
        // oxlint-disable-next-line no-await-in-loop -- one request order per scenario
        await start(workspace).result();
      }
    } else if (scenario.driver === "advisory-renewal") {
      await start("ws").result();
      clock += 80_000;
      await Promise.all([waitForExchange(), start("ws").result()]);
      clock += 10_000;
      release();
      await start("ws").result();
    } else if (scenario.driver === "simultaneous-expiry") {
      await start("ws").result();
      const first = start("ws");
      const second = start("ws");
      await Promise.all([first.result(), second.result()]);
    } else if (scenario.driver === "late-config") {
      const started = waitForExchange();
      const old = start("ws");
      await started;
      await start("changed").result();
      release();
      await old.result();
      await start("changed").result();
    } else {
      const started = waitForExchange();
      const old = start("ws");
      await started;
      await start("changed").result();
      await start("ws").result();
      release();
      await old.result();
      await start("ws").result();
    }
    return {
      name: scenario.name,
      driver: scenario.driver,
      workspaces: scenario.workspaces,
      tokenResponses: scenario.tokenResponses,
      exchanges: recorded.exchanges,
      messages: recorded.messages,
    };
  };

  const realNow = Date.now;
  // Pin the SDK clock. Fractional lifetimes then place a token inside each renewal window without
  // waiting for wall time, so the Rust replay reproduces the same windows on its system clock.
  let clock = 1_700_000_000_000;
  Date.now = () => clock;
  try {
    const capturedCases: Json[] = [];
    for (const scenario of scenarios) {
      // oxlint-disable-next-line no-await-in-loop -- the SDK cache client is process-global
      capturedCases.push(await captureScenario(scenario));
    }
    return {
      assertion: "assertion",
      context,
      model: { ...model, baseUrl: null },
      cases: capturedCases,
    };
  } finally {
    Date.now = realNow;
    rmSync(directory, { recursive: true, force: true });
  }
}

type WireRequest = {
  method: string;
  path: string;
  headers: Record<string, string>;
  body: string;
};

/**
 * Record one or more identical loopback HTTP requests. SDK and undici transport headers are left
 * out for the same machine-independence reason as in `captureFetch`; application headers stay
 * byte-frozen.
 */
async function captureWireRequest(
  invoke: (origin: string) => Promise<unknown>,
  label: string,
  times = 1,
): Promise<WireRequest> {
  const recorded: WireRequest[] = [];
  const server = createServer((request, response) => {
    const chunks: Buffer[] = [];
    request.on("data", (chunk: Buffer) => {
      chunks.push(chunk);
    });
    request.on("end", () => {
      const headers: Record<string, string> = {};
      for (const [key, raw] of Object.entries(request.headers)) {
        const value = Array.isArray(raw) ? raw.join(",") : raw;
        if (
          value === undefined ||
          key.startsWith("x-stainless-") ||
          (key === "user-agent" && value.startsWith("pi/")) ||
          [
            "accept-encoding",
            "accept-language",
            "cache-control",
            "connection",
            "content-length",
            "host",
            "pragma",
            "sec-fetch-mode",
          ].includes(key)
        ) {
          continue;
        }
        headers[key] = value;
      }
      recorded.push({
        method: request.method ?? "GET",
        path: request.url ?? "/",
        headers,
        body: Buffer.concat(chunks).toString("utf8"),
      });
      response.writeHead(200, { "content-type": "text/event-stream" });
      response.end(SSE);
    });
  });
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  const address = server.address();
  if (typeof address === "string" || address === null) {
    throw new Error(`${label}: loopback server has no port`);
  }
  try {
    for (let index = 0; index < times; index += 1) {
      // oxlint-disable-next-line no-await-in-loop -- repeated requests are sequential by design
      await invoke(`http://127.0.0.1:${address.port}`);
    }
  } finally {
    await new Promise<void>((resolve, reject) => {
      server.close((error) => (error === undefined ? resolve() : reject(error)));
    });
  }
  const [request, ...repeated] = recorded;
  if (request === undefined || repeated.length !== times - 1) {
    throw new Error(`${label}: ${recorded.length} loopback requests, expected ${times}`);
  }
  for (const entry of repeated) {
    if (JSON.stringify(entry) !== JSON.stringify(request)) {
      throw new Error(`${label}: repeated request differs`);
    }
  }
  return request;
}

/** Move a catalog base URL to the loopback origin without rewriting its path. */
function loopbackBaseUrl(baseUrl: string | undefined, origin: string): string {
  if (baseUrl === undefined) {
    throw new Error("catalog model has no baseUrl to rebase");
  }
  const path = baseUrl.replace(/^https?:\/\/[^/]+/, "");
  return `${origin}${path}`;
}

/** Capture one direct-provider request for every chat API a provider serves. */
async function captureApiRequests(provider: Provider): Promise<Json> {
  const context = { messages: [{ role: "user", content: "hi", timestamp: 0 }] };
  const options = { apiKey: "sk-test", maxRetries: 0 };
  const codex = provider.id === "openai-codex";
  const codexPayload = btoa(
    JSON.stringify({ "https://api.openai.com/auth": { chatgpt_account_id: "synthetic" } }),
  );
  const invocationOptions = codex
    ? { ...options, apiKey: `header.${codexPayload}.signature`, transport: "sse" }
    : options;
  const byApi = new Map<string, { id: string; api: string; baseUrl?: string }>();
  for (const model of provider.getModels()) {
    if (!byApi.has(model.api)) {
      byApi.set(model.api, model);
    }
  }
  const captured: Json[] = [];
  for (const [api, model] of byApi) {
    const recorded: CapturedRequest[] = [];
    let failure: unknown;
    try {
      // oxlint-disable-next-line no-await-in-loop -- one recorded request per API, in catalog order
      await provider
        .stream(model, context, { ...invocationOptions, fetch: captureFetch(recorded) })
        .result();
    } catch (error) {
      failure = error;
    }
    const [request] = recorded;
    if (request === undefined) {
      const detail = failure instanceof Error ? `: ${failure.message}` : "";
      throw new Error(`${provider.id}/${api}: no request${detail}`);
    }
    const url = new URL(request.url);
    captured.push({
      api,
      modelId: model.id,
      baseUrl: model.baseUrl ?? null,
      method: request.method,
      path: `${url.pathname}${url.search}`,
    });
  }
  const recordedOptions: Json = { ...invocationOptions };
  if (codex) {
    delete recordedOptions["apiKey"];
  }
  return {
    context,
    options: recordedOptions,
    cases: captured,
  };
}

const copilotToolResult = (image: boolean) => ({
  role: "toolResult",
  toolCallId: "c1",
  toolName: "read",
  content: image
    ? [{ type: "image", data: "aGk=", mimeType: "image/png" }]
    : [{ type: "text", text: "ok" }],
  isError: false,
  timestamp: 0,
});

/**
 * Copilot's dynamic headers on every chat protocol, plus one non-Copilot control per protocol. Both
 * sides go through the real adapters against a loopback server, so the frozen headers are the bytes
 * pi puts on the wire rather than a reconstruction of ovo's own dispatch.
 */
async function captureCopilotHeaders(
  copilot: Provider,
  controls: Record<string, Provider>,
): Promise<Json> {
  const usage = {
    input: 0,
    output: 0,
    cacheRead: 0,
    cacheWrite: 0,
    totalTokens: 0,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  };
  const user = { role: "user", content: "hi", timestamp: 0 };
  const assistant = {
    role: "assistant",
    content: [{ type: "toolCall", id: "c1", name: "read", arguments: { path: "a" } }],
    api: "openai-completions",
    provider: "github-copilot",
    model: "m",
    usage,
    stopReason: "toolUse",
    timestamp: 0,
  };
  const scenarios = [
    { name: "empty", context: { messages: [] }, apiKey: "sk-test" },
    {
      name: "oauth-shaped-token",
      context: { messages: [] },
      apiKey: "sk-ant-oat-test",
    },
    { name: "user-last", context: { messages: [user] }, apiKey: "sk-test" },
    {
      name: "after-tool",
      context: { messages: [user, assistant, copilotToolResult(false)] },
      apiKey: "sk-test",
    },
    {
      name: "tool-image",
      context: { messages: [user, assistant, copilotToolResult(true)] },
      apiKey: "sk-test",
    },
  ];
  const preferredModel: Record<string, string> = {
    "anthropic-messages": "claude-haiku-4.5",
    "openai-completions": "gemini-4-carbon",
    "openai-responses": "grok-4.5",
  };
  const cases: Json[] = [];
  for (const [api, controlProvider] of Object.entries(controls)) {
    const wanted = preferredModel[api];
    if (wanted === undefined) {
      throw new Error(`github-copilot/${api}: no preferred model recorded`);
    }
    const model = copilot.getModels().find((entry) => entry.api === api && entry.id === wanted);
    if (model === undefined) {
      throw new Error(`github-copilot/${api}: catalog lacks ${wanted}`);
    }
    for (const scenario of scenarios) {
      // oxlint-disable-next-line no-await-in-loop -- one loopback capture per scenario, in order
      const request = await captureWireRequest(async (origin) => {
        const target = {
          ...model,
          baseUrl: loopbackBaseUrl(model.baseUrl, origin),
        };
        await copilot
          .stream(target, scenario.context, { apiKey: scenario.apiKey, maxRetries: 0 })
          .result();
      }, `github-copilot/${api}/${scenario.name}`);
      cases.push({
        name: `${api}-${scenario.name}`,
        control: false,
        provider: "github-copilot",
        api,
        modelId: model.id,
        modelBaseUrl: model.baseUrl ?? null,
        context: scenario.context,
        apiKey: scenario.apiKey,
        method: request.method,
        path: request.path,
        requestHeaders: request.headers,
        requestBody: request.body,
      });
    }

    const controlModel = controlProvider.getModels().find((entry) => entry.api === api);
    if (controlModel === undefined) {
      throw new Error(`${controlProvider.id}: no ${api} control model`);
    }
    const controlContext = scenarios[0]?.context;
    // oxlint-disable-next-line no-await-in-loop -- one loopback control per protocol, in order
    const request = await captureWireRequest(async (origin) => {
      const target = {
        ...controlModel,
        baseUrl: loopbackBaseUrl(controlModel.baseUrl, origin),
      };
      await controlProvider
        .stream(target, controlContext, { apiKey: "sk-test", maxRetries: 0 })
        .result();
    }, `${controlProvider.id}/${api}/control`);
    cases.push({
      name: `${api}-control`,
      control: true,
      provider: controlProvider.id,
      api,
      modelId: controlModel.id,
      modelBaseUrl: controlModel.baseUrl ?? null,
      context: controlContext,
      apiKey: "sk-test",
      method: request.method,
      path: request.path,
      requestHeaders: request.headers,
      requestBody: request.body,
    });
  }
  return { cases };
}

/**
 * Cloudflare routes through pi's real `Models` auth resolution. The inputs deliberately mix stored
 * credentials and ambient env per field; the frozen wire shows the materialized endpoint and the
 * auth header shape that leaves the process.
 */
async function captureCloudflareRoutes(gateway: Provider, workers: Provider): Promise<Json> {
  const module: unknown = await import(import.meta.resolve("@earendil-works/pi-ai/models"));
  if (!isCreateModelsModule(module)) {
    throw new Error("pi-ai models module has no createModels");
  }
  const context = { messages: [{ role: "user", content: "hi", timestamp: 0 }] };
  const storedIds = {
    CLOUDFLARE_ACCOUNT_ID: "stored-account",
    CLOUDFLARE_GATEWAY_ID: "stored-gateway",
  };
  const ambientIds = {
    CLOUDFLARE_ACCOUNT_ID: "ambient-account",
    CLOUDFLARE_GATEWAY_ID: "ambient-gateway",
  };
  const storedCredential = {
    type: "api_key",
    key: "stored-token",
    env: storedIds,
  };
  type RouteDefinition = {
    name: string;
    provider: Provider;
    api: string;
    credential: Json;
    env: Json;
    options: Json;
    repeat?: number;
    streamMethod?: "stream" | "streamSimple";
  };
  const definitions: RouteDefinition[] = [
    {
      name: "gateway-anthropic-stored",
      provider: gateway,
      api: "anthropic-messages",
      credential: storedCredential,
      env: {},
      options: {},
      repeat: 2,
    },
    {
      name: "gateway-anthropic-stored-simple",
      provider: gateway,
      api: "anthropic-messages",
      credential: storedCredential,
      env: {},
      options: {},
      streamMethod: "streamSimple",
    },
    {
      name: "gateway-completions-stored-key-ambient-ids",
      provider: gateway,
      api: "openai-completions",
      credential: { type: "api_key", key: "stored-token" },
      env: ambientIds,
      options: {},
    },
    {
      name: "gateway-responses-ambient-key-stored-ids",
      provider: gateway,
      api: "openai-responses",
      credential: { type: "api_key", env: storedIds },
      env: { CLOUDFLARE_API_KEY: "ambient-token" },
      options: {},
    },
    {
      name: "gateway-anthropic-caller-headers",
      provider: gateway,
      api: "anthropic-messages",
      credential: storedCredential,
      env: {},
      options: {
        headers: {
          "cf-aig-authorization": "Bearer caller-token",
          Authorization: "Bearer caller-authorization",
          "x-api-key": "caller-key",
        },
      },
    },
    {
      name: "gateway-anthropic-request-key-suppressed",
      provider: gateway,
      api: "anthropic-messages",
      credential: storedCredential,
      env: {},
      options: {
        apiKey: "request-token",
        env: {
          CLOUDFLARE_ACCOUNT_ID: "request-account",
          CLOUDFLARE_GATEWAY_ID: "request-gateway",
        },
      },
    },
    {
      name: "gateway-completions-request-env-wins",
      provider: gateway,
      api: "openai-completions",
      credential: storedCredential,
      env: {},
      options: {
        env: {
          CLOUDFLARE_ACCOUNT_ID: "request-account",
          CLOUDFLARE_GATEWAY_ID: "request-gateway",
        },
      },
    },
    {
      name: "workers-completions-stored-key-ambient-account",
      provider: workers,
      api: "openai-completions",
      credential: { type: "api_key", key: "stored-token" },
      env: ambientIds,
      options: {},
    },
  ];
  const cases: Json[] = [];
  for (const definition of definitions) {
    const model = definition.provider.getModels().find((entry) => entry.api === definition.api);
    if (model === undefined) {
      throw new Error(`${definition.provider.id}: no ${definition.api} model`);
    }
    const { credential } = definition;
    const memoryStore = {
      // oxlint-disable-next-line require-await -- the store reads an in-memory credential
      read: async (providerId: string) =>
        providerId === definition.provider.id ? credential : undefined,
      // oxlint-disable-next-line require-await -- the store lists an in-memory credential
      list: async () => [{ providerId: definition.provider.id, type: credential["type"] }],
      modify: async (_providerId: string, modify: (current: unknown) => unknown) =>
        await modify(credential),
      // oxlint-disable-next-line require-await -- the in-memory delete has no work
      delete: async () => undefined,
    };
    const caseEnv = definition.env;
    const registry = module.createModels({
      credentials: memoryStore,
      authContext: {
        // oxlint-disable-next-line require-await -- the context reads an in-memory snapshot
        env: async (name: string) => {
          const value = caseEnv[name];
          return typeof value === "string" && value.length > 0 ? value : undefined;
        },
        // oxlint-disable-next-line require-await -- Cloudflare resolution reads no files
        fileExists: async () => false,
      },
    });
    registry.setProvider(definition.provider);
    // oxlint-disable-next-line no-await-in-loop -- one loopback capture per route case, in order
    const request = await captureWireRequest(
      async (origin) => {
        const target = {
          ...model,
          baseUrl: loopbackBaseUrl(model.baseUrl, origin),
        };
        const options = { maxRetries: 0, ...definition.options };
        const stream =
          definition.streamMethod === "streamSimple"
            ? registry.streamSimple(target, context, options)
            : registry.stream(target, context, options);
        await stream.result();
      },
      `${definition.provider.id}/${definition.name}`,
      definition.repeat ?? 1,
    );
    cases.push({
      name: definition.name,
      provider: definition.provider.id,
      api: definition.api,
      modelId: model.id,
      modelBaseUrl: model.baseUrl ?? null,
      context,
      env: definition.env,
      credential: definition.credential,
      options: definition.options,
      repeat: definition.repeat ?? 1,
      streamMethod: definition.streamMethod ?? "stream",
      method: request.method,
      path: request.path,
      requestHeaders: request.headers,
    });
  }
  const directModel = gateway.getModels().find((entry) => entry.api === "anthropic-messages");
  if (directModel === undefined) {
    throw new Error("cloudflare-ai-gateway: no anthropic-messages direct model");
  }
  const directRequest = await captureWireRequest(async (origin) => {
    const target = {
      ...directModel,
      baseUrl: loopbackBaseUrl(directModel.baseUrl, origin),
    };
    await gateway.stream(target, context, { apiKey: "sk-test", maxRetries: 0 }).result();
  }, "cloudflare-ai-gateway/direct-unresolved");
  return {
    cases,
    directUnresolved: {
      provider: gateway.id,
      api: "anthropic-messages",
      modelId: directModel.id,
      modelBaseUrl: directModel.baseUrl ?? null,
      context,
      apiKey: "sk-test",
      method: directRequest.method,
      path: directRequest.path,
      requestHeaders: directRequest.headers,
    },
  };
}

/**
 * The OpenCode session cases, direct and through `Models`. The direct captures cover every declared
 * API on both methods; the captures through `Models` use Completions only and prove the shared
 * header merge, which is API-independent.
 */
async function captureOpenCodeHeaders(provider: Provider): Promise<Json> {
  const context = { messages: [{ role: "user", content: "hi", timestamp: 0 }] };
  const byApi = new Map<string, { id: string; api: string; baseUrl?: string }>();
  for (const model of provider.getModels()) {
    if (!byApi.has(model.api)) {
      byApi.set(model.api, model);
    }
  }
  const completions = byApi.get("openai-completions");
  if (completions === undefined) {
    throw new Error(`${provider.id}: no openai-completions chat model`);
  }
  type Definition = {
    name: string;
    via: "provider" | "models";
    method: "stream" | "streamSimple";
    model: { id: string; api: string; baseUrl?: string };
    modelHeaders?: Json;
    options: Json;
  };
  const definitions: Definition[] = [];
  for (const [api, model] of byApi) {
    definitions.push(
      {
        name: `${api}-stream-session`,
        via: "provider",
        method: "stream",
        model,
        options: { sessionId: "conversation-1" },
      },
      {
        name: `${api}-simple-session`,
        via: "provider",
        method: "streamSimple",
        model,
        options: { sessionId: "conversation-1" },
      },
      {
        name: `${api}-simple-null-mixed-case`,
        via: "provider",
        method: "streamSimple",
        model,
        options: { sessionId: "conversation-1", headers: { "X-Opencode-Session": null } },
      },
    );
  }
  definitions.push(
    {
      name: "stream-empty-session",
      via: "provider",
      method: "stream",
      model: completions,
      options: { sessionId: "" },
    },
    {
      name: "stream-caller-header",
      via: "provider",
      method: "stream",
      model: completions,
      options: {
        sessionId: "generated-value",
        headers: { "X-OpenCode-Session": "caller-value" },
      },
    },
    {
      name: "stream-caller-null",
      via: "provider",
      method: "stream",
      model: completions,
      options: { sessionId: "generated-value", headers: { "X-OpenCode-Session": null } },
    },
    {
      name: "stream-simple-no-session",
      via: "provider",
      method: "streamSimple",
      model: completions,
      options: { headers: { "x-custom": "value" } },
    },
    {
      name: "models-null-stream",
      via: "models",
      method: "stream",
      model: completions,
      modelHeaders: { "X-OpenCode-Session": null },
      options: { sessionId: "conversation-1" },
    },
    {
      name: "models-null-simple",
      via: "models",
      method: "streamSimple",
      model: completions,
      modelHeaders: { "X-OpenCode-Session": null },
      options: { sessionId: "conversation-1" },
    },
    {
      name: "models-value-stream",
      via: "models",
      method: "stream",
      model: completions,
      modelHeaders: { "x-opencode-session": "model-value" },
      options: { sessionId: "conversation-1" },
    },
    {
      name: "models-value-simple",
      via: "models",
      method: "streamSimple",
      model: completions,
      modelHeaders: { "x-opencode-session": "model-value" },
      options: { sessionId: "conversation-1" },
    },
    {
      name: "models-conflict-stream",
      via: "models",
      method: "stream",
      model: completions,
      modelHeaders: { "x-opencode-session": "model-value" },
      options: {
        sessionId: "conversation-1",
        headers: { "x-opencode-session": "request-value" },
      },
    },
    {
      name: "models-conflict-simple",
      via: "models",
      method: "streamSimple",
      model: completions,
      modelHeaders: { "x-opencode-session": "model-value" },
      options: {
        sessionId: "conversation-1",
        headers: { "x-opencode-session": "request-value" },
      },
    },
    {
      name: "models-null-conflict-stream",
      via: "models",
      method: "stream",
      model: completions,
      modelHeaders: { "x-opencode-session": "model-value" },
      options: {
        sessionId: "conversation-1",
        headers: { "X-OpenCode-Session": null },
      },
    },
    {
      name: "models-null-conflict-simple",
      via: "models",
      method: "streamSimple",
      model: completions,
      modelHeaders: { "x-opencode-session": "model-value" },
      options: {
        sessionId: "conversation-1",
        headers: { "X-OpenCode-Session": null },
      },
    },
  );
  const modelsAll: unknown = await import(
    import.meta.resolve("@earendil-works/pi-ai/providers/all")
  );
  if (!isModelsModule(modelsAll)) {
    throw new Error("providers/all dist module has no builtinModels");
  }
  const registry = modelsAll.builtinModels();
  const captured: Json[] = [];
  for (const definition of definitions) {
    const recorded: CapturedRequest[] = [];
    const options = {
      apiKey: "sk-test",
      maxRetries: 0,
      ...definition.options,
      fetch: captureFetch(recorded),
    };
    const target =
      definition.modelHeaders === undefined
        ? definition.model
        : { ...definition.model, headers: definition.modelHeaders };
    const stream =
      definition.via === "models"
        ? definition.method === "stream"
          ? registry.stream(target, context, options)
          : registry.streamSimple(target, context, options)
        : definition.method === "stream"
          ? provider.stream(target, context, options)
          : provider.streamSimple(target, context, options);
    // oxlint-disable-next-line no-await-in-loop -- one recorded request per case, in order
    await stream.result();
    // The response is a completions-shaped double: non-completions adapters may
    // report it as a stream error after the request, which is not under test here.
    const [request] = recorded;
    if (request === undefined) {
      throw new Error(`${provider.id}/${definition.name}: no request`);
    }
    const { fetch: _fetch, ...recordedOptions } = options;
    captured.push({
      name: definition.name,
      via: definition.via,
      method: definition.method,
      modelId: definition.model.id,
      modelApi: definition.model.api,
      ...(definition.modelHeaders === undefined ? {} : { modelHeaders: definition.modelHeaders }),
      options: recordedOptions,
      requestHeaders: request.headers,
    });
  }
  return { context, cases: captured };
}

type EnvCase = [string, Json, Json | undefined, string[]?];

/** Cases for every provider; `KEY` stands for the provider's API key variable. */
const COMMON_CASES: EnvCase[] = [
  ["none", {}, undefined],
  ["empty-value", { KEY: "" }, undefined],
  ["env-key", { KEY: "from-env" }, undefined],
  ["stored-key", { KEY: "from-env" }, { type: "api_key", key: "stored", env: { REGION: "eu" } }],
  ["stored-without-key", { KEY: "from-env" }, { type: "api_key" }],
];

const BEDROCK_CASES: EnvCase[] = [
  [
    "bearer-before-profile",
    { AWS_BEARER_TOKEN_BEDROCK: "from-env" },
    { type: "api_key", env: { AWS_PROFILE: "chosen" } },
  ],
  ["stored-profile", { AWS_PROFILE: "other" }, { type: "api_key", env: { AWS_PROFILE: "chosen" } }],
  [
    "profile-before-keys",
    { AWS_PROFILE: "ambient", AWS_ACCESS_KEY_ID: "id", AWS_SECRET_ACCESS_KEY: "marker" },
    undefined,
  ],
  [
    "keys",
    { AWS_ACCESS_KEY_ID: "id", AWS_SECRET_ACCESS_KEY: "marker", AWS_SESSION_TOKEN: "session" },
    undefined,
  ],
  ["incomplete", { AWS_ACCESS_KEY_ID: "id" }, undefined],
  ["relative", { AWS_CONTAINER_CREDENTIALS_RELATIVE_URI: "/task" }, undefined],
  ["full", { AWS_CONTAINER_CREDENTIALS_FULL_URI: "https://example.invalid/task" }, undefined],
  ["web-identity", { AWS_WEB_IDENTITY_TOKEN_FILE: "token" }, undefined],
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

/** Cloudflare's independent key/account/gateway resolution branches. */
const CLOUDFLARE_CASES: EnvCase[] = [
  [
    "ambient-all",
    {
      KEY: "ambient-key",
      CLOUDFLARE_ACCOUNT_ID: "ambient-account",
      CLOUDFLARE_GATEWAY_ID: "ambient-gateway",
    },
    undefined,
  ],
  [
    "stored-key-ambient-ids",
    { CLOUDFLARE_ACCOUNT_ID: "ambient-account", CLOUDFLARE_GATEWAY_ID: "ambient-gateway" },
    { type: "api_key", key: "stored-key" },
  ],
  [
    "ambient-key-stored-ids",
    { KEY: "ambient-key" },
    {
      type: "api_key",
      env: { CLOUDFLARE_ACCOUNT_ID: "stored-account", CLOUDFLARE_GATEWAY_ID: "stored-gateway" },
    },
  ],
  [
    "empty-stored-key-no-fallback",
    {
      KEY: "ambient-key",
      CLOUDFLARE_ACCOUNT_ID: "ambient-account",
      CLOUDFLARE_GATEWAY_ID: "ambient-gateway",
    },
    {
      type: "api_key",
      key: "",
      env: { CLOUDFLARE_ACCOUNT_ID: "stored-account", CLOUDFLARE_GATEWAY_ID: "stored-gateway" },
    },
  ],
  [
    "empty-stored-account-no-fallback",
    {
      KEY: "ambient-key",
      CLOUDFLARE_ACCOUNT_ID: "ambient-account",
      CLOUDFLARE_GATEWAY_ID: "ambient-gateway",
    },
    {
      type: "api_key",
      key: "stored-key",
      env: { CLOUDFLARE_ACCOUNT_ID: "", CLOUDFLARE_GATEWAY_ID: "stored-gateway" },
    },
  ],
  [
    "empty-stored-gateway-no-fallback",
    {
      KEY: "ambient-key",
      CLOUDFLARE_ACCOUNT_ID: "ambient-account",
      CLOUDFLARE_GATEWAY_ID: "ambient-gateway",
    },
    {
      type: "api_key",
      key: "stored-key",
      env: { CLOUDFLARE_ACCOUNT_ID: "stored-account", CLOUDFLARE_GATEWAY_ID: "" },
    },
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
  "amazon-bedrock": "AWS_BEARER_TOKEN_BEDROCK",
  "ant-ling": "ANT_LING_API_KEY",
  anthropic: "ANTHROPIC_API_KEY",
  azure: "AZURE_OPENAI_API_KEY",
  baseten: "BASETEN_API_KEY",
  cerebras: "CEREBRAS_API_KEY",
  "cloudflare-ai-gateway": "CLOUDFLARE_API_KEY",
  "cloudflare-workers-ai": "CLOUDFLARE_API_KEY",
  deepseek: "DEEPSEEK_API_KEY",
  fireworks: "FIREWORKS_API_KEY",
  "github-copilot": "COPILOT_GITHUB_TOKEN",
  google: "GEMINI_API_KEY",
  "google-vertex": "GOOGLE_CLOUD_API_KEY",
  groq: "GROQ_API_KEY",
  huggingface: "HF_TOKEN",
  "kimi-coding": "KIMI_API_KEY",
  meta: "META_API_KEY",
  minimax: "MINIMAX_API_KEY",
  "minimax-cn": "MINIMAX_CN_API_KEY",
  mistral: "MISTRAL_API_KEY",
  moonshotai: "MOONSHOT_API_KEY",
  "moonshotai-cn": "MOONSHOT_API_KEY",
  nvidia: "NVIDIA_API_KEY",
  openai: "OPENAI_API_KEY",
  opencode: "OPENCODE_API_KEY",
  "opencode-go": "OPENCODE_API_KEY",
  openrouter: "OPENROUTER_API_KEY",
  "qwen-token-plan": "QWEN_TOKEN_PLAN_TEAM_API_KEY",
  "qwen-token-plan-cn": "QWEN_TOKEN_PLAN_TEAM_CN_API_KEY",
  "qwen-token-plan-individual": "QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY",
  "qwen-token-plan-individual-cn": "QWEN_TOKEN_PLAN_INDIVIDUAL_CN_API_KEY",
  radius: "RADIUS_API_KEY",
  together: "TOGETHER_API_KEY",
  "vercel-ai-gateway": "AI_GATEWAY_API_KEY",
  xai: "XAI_API_KEY",
  xiaomi: "XIAOMI_API_KEY",
  "xiaomi-token-plan-ams": "XIAOMI_TOKEN_PLAN_AMS_API_KEY",
  "xiaomi-token-plan-cn": "XIAOMI_TOKEN_PLAN_CN_API_KEY",
  "xiaomi-token-plan-sgp": "XIAOMI_TOKEN_PLAN_SGP_API_KEY",
  zai: "ZAI_API_KEY",
  "zai-coding-cn": "ZAI_CODING_CN_API_KEY",
};

/** Alias precedence cases for Qwen's specific-before-regional key lists. */
const QWEN_ALIAS_CASES: Record<string, EnvCase[]> = {
  "qwen-token-plan": [
    [
      "team-beats-regional",
      { QWEN_TOKEN_PLAN_TEAM_API_KEY: "team", QWEN_TOKEN_PLAN_API_KEY: "regional" },
      undefined,
    ],
    [
      "empty-team-falls-back-regional",
      { QWEN_TOKEN_PLAN_TEAM_API_KEY: "", QWEN_TOKEN_PLAN_API_KEY: "regional" },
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
    [
      "empty-team-falls-back-regional",
      { QWEN_TOKEN_PLAN_TEAM_CN_API_KEY: "", QWEN_TOKEN_PLAN_CN_API_KEY: "regional-cn" },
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
    [
      "empty-individual-falls-back-regional",
      { QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY: "", QWEN_TOKEN_PLAN_API_KEY: "regional" },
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
    [
      "empty-individual-falls-back-regional",
      { QWEN_TOKEN_PLAN_INDIVIDUAL_CN_API_KEY: "", QWEN_TOKEN_PLAN_CN_API_KEY: "regional-cn" },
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
const providersById = new Map(builtin.map((provider) => [provider.id, provider]));
const controlProvider = (id: string): Provider => {
  const provider = providersById.get(id);
  if (provider === undefined) {
    throw new Error(`builtinProviders() lacks control provider ${id}`);
  }
  return provider;
};
for (const provider of builtin.filter((entry) => registered.has(entry.id))) {
  const { apiKey } = provider.auth;
  const resolutions: Json[] = [];
  const resolutionCases: EnvCase[] = apiKey
    ? [
        ...COMMON_CASES,
        ...(provider.id === "amazon-bedrock" ? BEDROCK_CASES : []),
        ...(provider.id === "anthropic" ? ANTHROPIC_CASES : []),
        ...(provider.id === "cloudflare-ai-gateway" || provider.id === "cloudflare-workers-ai"
          ? CLOUDFLARE_CASES
          : []),
        ...(provider.id === "google-vertex" ? VERTEX_CASES : []),
        ...(QWEN_ALIAS_CASES[provider.id] ?? []),
      ]
    : [];
  for (const [name, rawEnv, credential, files] of resolutionCases) {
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
  // Azure resolves its deployment-specific endpoint from options or env at stream time, so a
  // static capture has no URL to pin; AI-API-AZURE proves both of its dispatches instead.
  // Bedrock rejects custom fetch; generate-bedrock-signing captures the SDK transport.
  const apiRequests =
    provider.id === "azure" || provider.id === "amazon-bedrock"
      ? null
      : // oxlint-disable-next-line no-await-in-loop -- one provider's captures at a time, in order
        await captureApiRequests(provider);
  const cloudflareRoutes =
    provider.id === "cloudflare-ai-gateway"
      ? // oxlint-disable-next-line no-await-in-loop -- one provider's captures at a time, in order
        await captureCloudflareRoutes(provider, controlProvider("cloudflare-workers-ai"))
      : undefined;
  const copilotHeaders =
    provider.id === "github-copilot"
      ? // oxlint-disable-next-line no-await-in-loop -- one provider's captures at a time, in order
        await captureCopilotHeaders(provider, {
          "anthropic-messages": controlProvider("anthropic"),
          "openai-completions": controlProvider("deepseek"),
          "openai-responses": controlProvider("openai"),
        })
      : undefined;
  const openCodeHeaders =
    provider.id === "opencode" || provider.id === "opencode-go"
      ? // oxlint-disable-next-line no-await-in-loop -- one provider's captures at a time, in order
        await captureOpenCodeHeaders(provider)
      : undefined;
  cases.push({
    id: provider.id,
    name: provider.name,
    baseUrl: provider.baseUrl ?? null,
    headers: provider.headers ?? null,
    apiKeyAuth: apiKey?.name ?? null,
    oauth: provider.auth.oauth?.name ?? null,
    resolutions,
    apiRequests,
    ...(cloudflareRoutes === undefined ? {} : { cloudflareRoutes }),
    ...(copilotHeaders === undefined ? {} : { copilotHeaders }),
    ...(openCodeHeaders === undefined ? {} : { openCodeHeaders }),
  });
}
if (cases.length !== registered.size) {
  throw new Error(`builtinProviders() lacks some of ${[...registered].join(", ")}`);
}
const anthropicProvider = builtin.find((provider) => provider.id === "anthropic");
if (anthropicProvider === undefined) {
  throw new Error("builtinProviders() lacks anthropic");
}
const anthropicFederation = await captureAnthropicFederation(anthropicProvider);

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
      anthropicFederation,
    },
    null,
    2,
  )}\n`,
);
console.log(`${target}: ${cases.length} providers`);
