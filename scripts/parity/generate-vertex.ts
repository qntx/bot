/**
 * `generate-vertex.ts` — vectors for `google-vertex` (AI-API-VERTEX). Four evidence classes:
 *
 * 1. `requests` — pi's dist adapter driven with a capture-fetch answering a minimal valid SSE. Only
 *    API-key auth is capturable this way: the ADC token exchange runs on gaxios's own transport,
 *    which neither pi's `httpOptions.fetch` nor a replaced `globalThis.fetch` can intercept (probe
 *    evidence in the design notes). Key-auth requests never carry a project path because pi's
 *    `createClientWithApiKey` passes no project/location to the SDK.
 * 2. `sdkUrls` — the ADC URL shapes (regional/multi-regional/global-with-project), captured by driving
 *    the `@google/genai` SDK directly with apiKey+project+location. The URL construction does not
 *    depend on the auth method, so these pin the shape pi's ADC path produces; the deviation
 *    (SDK-driven, not pi-driven) is recorded per case.
 * 3. `auth` — the token acquisition, captured by driving the pinned google-auth-library's
 *    `GoogleToken`/`OAuth2Client` with a recording transporter: the JWT bearer assertion is
 *    decomposed (time-dependent claims scrubbed), plus a reference assertion for a fixed iat signed
 *    with node:crypto — RS256 PKCS1v15 is deterministic, so the Rust port's bytes for the same
 *    payload must equal the reference exactly.
 * 4. `quotaProject` — the ADC `x-goog-user-project` resolution, captured through the pinned
 *    google-auth-library's public `GoogleAuth` with a credential file and a stub transporter.
 */
import { createSign } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { normalizeContext } from "@earendil-works/pi-ai";
import type { Context } from "@earendil-works/pi-ai";

const piAiDir = dirname(dirname(fileURLToPath(import.meta.resolve("@earendil-works/pi-ai"))));
type StreamFn = (
  model: unknown,
  context: unknown,
  options: Record<string, unknown>,
) => { result: () => Promise<unknown> };

type PayloadPatch = {
  set?: Record<string, unknown>;
  delete?: string[];
};

function isPayloadPatch(value: unknown): value is PayloadPatch {
  return typeof value === "object" && value !== null && "set" in value;
}

function requireRecord(value: unknown, name: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new Error(`${name} must be an object`);
  }
  // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- the object shape check above is the guard
  return value as Record<string, unknown>;
}

function isStreamModule(value: unknown): value is { stream: StreamFn; streamSimple: StreamFn } {
  return (
    typeof value === "object" &&
    value !== null &&
    "stream" in value &&
    typeof value.stream === "function" &&
    "streamSimple" in value &&
    typeof value.streamSimple === "function"
  );
}

const vertexModule: unknown = await import(
  pathToFileURL(join(piAiDir, "dist/api/google-vertex.js")).href
);
if (!isStreamModule(vertexModule)) {
  throw new Error("google-vertex dist module has no stream export");
}
const streamVertex = vertexModule.stream;
const streamVertexSimple = vertexModule.streamSimple;

const SERVICE_ACCOUNT = {
  type: "service_account",
  project_id: "probe-project",
  private_key_id: "kid1",
  private_key:
    "-----BEGIN PRIVATE KEY-----\nMIIEvAIBADANBgkqhkiG9w0BAQEFAASCBKYwggSiAgEAAoIBAQCrxKTVZb09UzCP\n1v6mwk6GPaf/RXmNTTN0luFzAuOPDrYKG8/DoNDBipCdGiFTXzTTt+QuFqkv7Xea\ngdUsdk47dZc0DRnMiYovaTTDCOVZRzR2PJPuZi5eb7HE3N1+gQkkFKQ00Fm/pTqd\nSjGMz5DqpxLcljdtgtDkFuS0IWJardOu2a7uhy1+4SSfKE5SGd1W8BjvvgOGlm8d\nf8IR++pC+pyMp0l4lFmqUWyXBFSw9jFKa7gkuuYHu/690zethv/kn8oqeYlRXBL9\nAcb0z76WxG1KBoaeWxv+jVwQsVF3Dz/+kINXa7ZWNtVtuap1c3hHegOR877THo88\ny5d4hNWvAgMBAAECggEAANWzUWAts8MYPNK4KRpPpGJfUyPEy/WAlwP2s4bjkTnq\nk5EACPzalt40BrduSwfu60p8/uZYSyXVy3fvD8jBZ5OSOQwJQI+4jrNtsLb12mG4\ntQxlUabIeegEDqdeIjPBVh4NkD4k+YP1jXcjV4JYu3M1acIHIe6dUkZ0NRXmcvdc\nQcvvpVkWdafR1jkW8HtGCbVn9No58VXKhpCfj1+gaw5ewlC/GBjijYADP4aFt3HA\ncPRrnDlHU0GomHgQU/xDR0XpKy0wTAoYCWofmvXtuNwQ5sginA0m6aKmI1S9yyHi\nLgMf4SOc/Rt+ldZG/VFwInU/U9fxMu5C/pSh8o+83QKBgQDeiqlEUMjlpWnVIWGW\nGjsHIB9P7MpjsYM676E5NpW9zjQw54jht5uCfYWIeJSkYQXrLtgwoXHWkUn94wvP\nwuj31REF4b12Ocms3MYIrO17UQAK04mQn5Z2U8Z1U2rgmN2kmmLZqL4AcXuLmzA1\nQcw0mYrob2iYrCotYZc4yTjZvQKBgQDFl8bEaOiiE+qoRfk5+DOeXdfi7RperYCg\nzbMH2tjgwU2aHUcReXQZLSVPywdn//054p661pCObgTPUgKlXXuoyRNvapuLEm9f\nsGGBIHjSg2z3SD3z1fe3HnhQc2zr8iVMtLZj8cyNhxsvCBkR3BnW2jxwqcL6DA9e\nXbb1oxdl2wKBgAWPBx1auznpQNR/CfX638CUz9NqQb/tvi5pr+hC8ciU7v7NucCR\nmoPO6Nf40xWsCr7OI75LOhG2/VcnJbNh1fniy5MPCXF7jgsQVK4Ay8nJwyuCDyya\nn+KCwzFJDSFhECA9bvyq11wheYmKLdEWvKgPscWOitlNa5xIlMNpW08tAoGAJs5L\nHDHaVlKBCHFNpCPpx1V427ljL2r10x7y5T0G0QVFv1m2pmjq8zLZnBUsrDErQ14N\nfHY9R6u1yB28JUv5yElNRtlyGNsTAoD6dUiyUe27zcjjWesQzmbujCZPIvuYdbsc\nAv7vBHCfVxpJCifm7zpHGn1MrJ0Hu6m+D/nq03cCgYBAfL2qbR3PUGMJobxuWV5Y\nh975tgUDODCOL/1J2ITgFbTuu4MZjoV9+f4EeZdog6L0yXRPZ5xODWn96cjMSIlv\nMTMQ+aQ2beKlaSdADWYnD8XQ3LfcNlCE5T9eREhqcu2h31L1l/PETnQDbxGYyLdS\nKWZypIY+fi7STtbWNSJE7A==\n-----END PRIVATE KEY-----\n",
  client_email: "probe@probe-project.iam.gserviceaccount.com",
  client_id: "123",
  auth_uri: "https://accounts.google.com/o/oauth2/auth",
  token_uri: "https://oauth2.googleapis.com/token",
};

const SSE = [
  'data: {"candidates":[{"content":{"parts":[{"text":"hi"}],"role":"model"},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":1,"totalTokenCount":6}}',
  "",
  "",
].join("\r\n");

type CapturedRequest = {
  url: string;
  method: string;
  headers: Record<string, string>;
  body: string;
};

function captureFetch(recorded: CapturedRequest[]): typeof globalThis.fetch {
  return async (url: string | URL | Request, init?: RequestInit) => {
    const headers: Record<string, string> = {};
    for (const [key, value] of new Headers(init?.headers)) {
      if (!(key === "x-goog-api-client") && !(key === "user-agent" && value.startsWith("pi/"))) {
        headers[key] = value;
      }
    }
    recorded.push({
      url: url instanceof URL ? url.href : typeof url === "string" ? url : url.url,
      method: init?.method ?? "POST",
      headers,
      body: typeof init?.body === "string" ? init.body : await new Response(init?.body).text(),
    });
    return new Response(SSE, { status: 200, headers: { "content-type": "text/event-stream" } });
  };
}

const MODEL = {
  id: "gemini-3-pro-preview",
  name: "Pro",
  api: "google-vertex",
  provider: "google-vertex",
  baseUrl: "https://{location}-aiplatform.googleapis.com",
  input: ["text", "image"],
  cost: { input: 2, output: 12, cacheRead: 0.2, cacheWrite: 0 },
  reasoning: true,
  contextWindow: 1_000_000,
  maxTokens: 65_536,
};

const BASE_OPTIONS = {
  apiKey: "vertex-test-key",
  env: {},
  headers: {},
  identity: null,
  sessionId: null,
  signal: null,
  maxRetries: 0,
};

const user = (text: string) => ({ role: "user", content: text, timestamp: 0 });
const ctx = (messages: unknown[], systemPrompt?: string, tools?: unknown[]) => ({
  systemPrompt,
  messages,
  tools: tools ?? [],
});
const tool = (name: string) => ({
  name,
  description: `${name} tool`,
  parameters: {
    type: "object",
    properties: { path: { type: "string" } },
    required: ["path"],
  },
});

const REQUEST_CASES: Array<Record<string, unknown>> = [
  {
    name: "api-key-basic",
    model: MODEL,
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
  },
  {
    name: "api-key-thinking-level",
    model: MODEL,
    context: ctx([user("think")]),
    options: { ...BASE_OPTIONS, thinking: { enabled: true, level: "HIGH" } },
  },
  {
    name: "api-key-tools",
    model: MODEL,
    context: ctx([user("read")], "system", [tool("read")]),
    options: BASE_OPTIONS,
  },
  {
    name: "api-key-custom-base-with-version",
    model: { ...MODEL, baseUrl: "https://proxy.example.com/v1" },
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
  },
  {
    name: "api-key-custom-base-without-version",
    model: { ...MODEL, baseUrl: "https://proxy.example.com" },
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
  },
  {
    name: "api-key-custom-base-v1beta1",
    model: { ...MODEL, baseUrl: "https://proxy.example.com/google/v1beta1" },
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
  },
  {
    name: "non-ascii-model-prefix",
    simple: true,
    model: { ...MODEL, id: "é-gemini-3-flash-custom" },
    context: ctx([user("simple")]),
    options: { ...BASE_OPTIONS, reasoning: "high" },
  },
  {
    name: "onPayload-null-part-fields",
    model: MODEL,
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
    payloadPatch: {
      set: {
        contents: [
          {
            role: null,
            parts: [
              { text: "part", thoughtSignature: null, videoMetadata: null },
              { functionCall: { args: { q: "weather" }, id: null, name: "lookup" } },
              {
                functionResponse: {
                  id: null,
                  name: "lookup",
                  parts: [
                    {
                      inlineData: { data: "AA==", mimeType: "image/png" },
                      mediaResolution: null,
                      videoMetadata: null,
                    },
                  ],
                  response: { output: "sunny" },
                  scheduling: null,
                },
              },
            ],
          },
        ],
      },
      delete: [],
    },
  },
  {
    name: "onPayload-null-rejected-tool-config-field",
    model: MODEL,
    context: ctx([user("hello")]),
    options: BASE_OPTIONS,
    payloadPatch: {
      set: {
        config: {
          toolConfig: { includeServerSideToolInvocations: null },
        },
      },
      delete: [],
    },
  },
  {
    name: "placeholder-key-falls-to-adc-error",
    model: MODEL,
    context: ctx([user("hello")]),
    options: { ...BASE_OPTIONS, apiKey: "<google-vertex-key>" },
    isolateEnv: true,
  },
  {
    name: "marker-key-falls-to-adc-error",
    model: MODEL,
    context: ctx([user("hello")]),
    options: { ...BASE_OPTIONS, apiKey: "gcp-vertex-credentials" },
    isolateEnv: true,
  },
  {
    name: "whitespace-key-falls-to-adc-error",
    model: MODEL,
    context: ctx([user("hello")]),
    options: { ...BASE_OPTIONS, apiKey: "   " },
    isolateEnv: true,
  },
];

const results: Array<Record<string, unknown>> = [];
for (const testCase of REQUEST_CASES) {
  const recorded: CapturedRequest[] = [];
  let failure: string | undefined;
  const fetch = captureFetch(recorded);
  const origFetch = globalThis.fetch;
  globalThis.fetch = fetch;
  // Resolution reads the process env; shield the ADC-fallback cases from the host's.
  const ADC_ENV_NAMES = [
    "GOOGLE_CLOUD_PROJECT",
    "GCLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "GOOGLE_APPLICATION_CREDENTIALS",
  ] as const;
  const savedEnv = new Map<string, string | undefined>();
  if (testCase["isolateEnv"] === true) {
    for (const name of ADC_ENV_NAMES) {
      savedEnv.set(name, process.env[name]);
      // oxlint-disable-next-line typescript/no-dynamic-delete -- assigning undefined writes the string "undefined"
      delete process.env[name];
    }
  }
  const patchValue = testCase["payloadPatch"];
  const patch = isPayloadPatch(patchValue) ? patchValue : undefined;
  const options = requireRecord(testCase["options"], "case options");
  try {
    const run = testCase["simple"] === true ? streamVertexSimple : streamVertex;
    const onPayload = patch
      ? (params: Record<string, unknown>) => {
          const drop = new Set<string>(patch.delete);
          const next = Object.fromEntries(Object.entries(params).filter(([key]) => !drop.has(key)));
          Object.assign(next, patch.set ?? {});
          return next;
        }
      : undefined;
    const stream = run(
      testCase["model"],
      // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- case contexts are handwritten Context literals
      normalizeContext(testCase["context"] as Context),
      {
        ...options,
        fetch,
        ...(onPayload ? { onPayload } : {}),
      },
    );
    // oxlint-disable-next-line no-await-in-loop -- sequential by design (global fetch swap)
    const message = await stream.result();
    if (typeof message === "object" && message !== null && "errorMessage" in message) {
      failure = String(message.errorMessage);
    }
  } catch (error) {
    failure = error instanceof Error ? error.message : String(error);
  } finally {
    globalThis.fetch = origFetch;
    for (const [name, value] of savedEnv) {
      if (value === undefined) {
        // oxlint-disable-next-line typescript/no-dynamic-delete -- assigning undefined writes the string "undefined"
        delete process.env[name];
      } else {
        process.env[name] = value;
      }
    }
  }
  const { isolateEnv: _isolate, ...record } = testCase;
  results.push({
    ...record,
    request: recorded[0] ?? { error: failure ?? "no request was sent" },
  });
}

// ---- SDK-driven ADC URL shapes -------------------------------------------------

// Transitive pins resolve through pi-ai's own dependency chain (AGENTS.md:
// require.resolve, never store paths).
const piAiRequire = createRequire(fileURLToPath(import.meta.resolve("@earendil-works/pi-ai")));
const genaiModule: unknown = await import(pathToFileURL(piAiRequire.resolve("@google/genai")).href);

type GenaiModule = {
  GoogleGenAI: new (opts: Record<string, unknown>) => {
    models: {
      generateContentStream: (params: Record<string, unknown>) => Promise<AsyncIterable<unknown>>;
    };
  };
};

const sdkUrls: Array<Record<string, unknown>> = [];
if (genaiModule !== null && typeof genaiModule === "object" && "GoogleGenAI" in genaiModule) {
  // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- the presence check above narrows
  const { GoogleGenAI } = genaiModule as GenaiModule;
  const SDK_URL_CASES: Array<{ name: string; location: string; model?: string }> = [
    { name: "adc-regional", location: "us-central1" },
    { name: "adc-multi-regional-us", location: "us" },
    { name: "adc-multi-regional-eu", location: "eu" },
    { name: "adc-global-location", location: "global" },
    {
      name: "adc-project-scoped-model",
      location: "us-central1",
      model: "projects/other/locations/x/publishers/google/models/foo",
    },
  ];
  for (const urlCase of SDK_URL_CASES) {
    const recorded: CapturedRequest[] = [];
    const fetch = captureFetch(recorded);
    try {
      const client = new GoogleGenAI({
        vertexai: true,
        apiKey: "vertex-test-key",
        project: "probe-project",
        location: urlCase.location,
        apiVersion: "v1",
        httpOptions: { fetch },
      });
      // oxlint-disable-next-line no-await-in-loop -- sequential by design
      const stream = await client.models.generateContentStream({
        model: urlCase.model ?? "gemini-3-pro-preview",
        contents: [{ role: "user", parts: [{ text: "hello" }] }],
      });
      const drained: unknown[] = [];
      // oxlint-disable-next-line no-await-in-loop -- sequential by design
      for await (const chunk of stream) {
        drained.push(chunk);
      }
    } catch {
      // The capture-fetch always answers, so failures here are unexpected but non-fatal.
    }
    sdkUrls.push({
      ...urlCase,
      model: urlCase.model ?? "gemini-3-pro-preview",
      drivenBy: "sdk-direct (apiKey+project+location — the URL shape does not depend on auth)",
      request: recorded[0] ?? { error: "no request was sent" },
    });
  }
}

// ---- auth vectors through the pinned google-auth-library ------------------------

const galEntry = piAiRequire.resolve("google-auth-library");
// `<pkg>/build/src/index.js` — the package root is three levels up.
const galDir = dirname(dirname(dirname(galEntry)));
const gtokenModule: unknown = await import(
  pathToFileURL(join(galDir, "build/src/gtoken/googleToken.js")).href
);
const oauthModule: unknown = await import(
  pathToFileURL(join(galDir, "build/src/auth/oauth2client.js")).href
);
const googleAuthModule: unknown = await import(pathToFileURL(galEntry).href);

type TransporterCapture = {
  url: string;
  method: string;
  data: string;
};

function recordingTransporter(captures: TransporterCapture[]) {
  return {
    // `AuthClient` installs its default interceptors on construction; the
    // recording transporter only needs the shape.
    interceptors: { request: { add: () => ({}) }, response: { add: () => ({}) } },
    // oxlint-disable-next-line typescript/require-await -- the transporter interface wants a promise return
    request: async (opts: { url: string; method: string; data?: unknown }) => {
      captures.push({
        url: opts.url,
        method: opts.method,
        // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- gtoken always passes URLSearchParams
        data: typeof opts.data === "string" ? opts.data : (opts.data as URLSearchParams).toString(),
      });
      return {
        data: { access_token: "probe-access-token", token_type: "Bearer", expires_in: 3600 },
      };
    },
  };
}

/** Decompose a JWT into its header/payload JSON with time claims scrubbed. */
function decomposeJwt(jwt: string): Record<string, unknown> {
  const [header, payload, signature] = jwt.split(".");
  if (header === undefined || payload === undefined || signature === undefined) {
    throw new Error("assertion is not a three-part JWT");
  }
  // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- the assertion payload is a JSON object
  const payloadJson = JSON.parse(Buffer.from(payload, "base64url").toString()) as Record<
    string,
    unknown
  >;
  payloadJson["iat"] = "<iat>";
  payloadJson["exp"] = "<exp>";
  return {
    headerJson: Buffer.from(header, "base64url").toString(),
    payloadJson,
    signatureChars: signature.length,
  };
}

const authCases: Array<Record<string, unknown>> = [];

if (
  typeof gtokenModule === "object" &&
  gtokenModule !== null &&
  "GoogleToken" in gtokenModule &&
  typeof oauthModule === "object" &&
  oauthModule !== null &&
  "OAuth2Client" in oauthModule
) {
  // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- the presence check above narrows
  const { GoogleToken } = gtokenModule as {
    GoogleToken: new (opts: Record<string, unknown>) => {
      getToken: (opts: Record<string, unknown>) => Promise<unknown>;
    };
  };
  const captures: TransporterCapture[] = [];
  const token = new GoogleToken({
    iss: SERVICE_ACCOUNT.client_email,
    scope: "https://www.googleapis.com/auth/cloud-platform",
    key: SERVICE_ACCOUNT.private_key,
    transporter: recordingTransporter(captures),
  });
  await token.getToken({ forceRefresh: true });
  const [first] = captures;
  if (first === undefined) {
    throw new Error("the service-account grant produced no request");
  }
  const params = new URLSearchParams(first.data);
  const assertion = params.get("assertion") ?? "";

  // The reference assertion for a fixed iat, signed with node:crypto: RS256 PKCS1v15 is
  // deterministic, so any correct signer produces these exact bytes for this payload.
  const fixedIat = 1_700_000_000;
  const fixedPayload = JSON.stringify({
    iss: SERVICE_ACCOUNT.client_email,
    scope: "https://www.googleapis.com/auth/cloud-platform",
    aud: "https://oauth2.googleapis.com/token",
    exp: fixedIat + 3600,
    iat: fixedIat,
  });
  const fixedHeader = JSON.stringify({ alg: "RS256" });
  const signingInput = `${Buffer.from(fixedHeader).toString("base64url")}.${Buffer.from(fixedPayload).toString("base64url")}`;
  const signer = createSign("RSA-SHA256");
  signer.update(signingInput);
  const fixedSignature = signer.sign(SERVICE_ACCOUNT.private_key, "base64url");
  const referenceAssertion = `${signingInput}.${fixedSignature}`;

  authCases.push({
    name: "service-account-jwt-bearer",
    grantType: params.get("grant_type"),
    url: first.url,
    method: first.method,
    bodyPrefix: "grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer&assertion=",
    bodyStartsWithPrefix: first.data.startsWith(
      "grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer&assertion=",
    ),
    assertion: decomposeJwt(assertion),
    referenceAssertion: {
      iat: fixedIat,
      headerJson: fixedHeader,
      payloadJson: fixedPayload,
      jwt: referenceAssertion,
    },
  });

  // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- the presence check above narrows
  const { OAuth2Client } = oauthModule as {
    OAuth2Client: new (options: Record<string, unknown>) => {
      setCredentials: (credentials: Record<string, unknown>) => void;
      getAccessToken: () => Promise<unknown>;
    };
  };
  const refreshCaptures: TransporterCapture[] = [];
  try {
    const oauth = new OAuth2Client({
      clientId: "probe-client-id.apps.googleusercontent.com",
      clientSecret: "probe-client-secret",
      transporter: recordingTransporter(refreshCaptures),
    });
    oauth.setCredentials({ refresh_token: "probe-refresh-token" });
    await oauth.getAccessToken();
  } catch {
    // Constructor/method shapes vary; record whatever was captured.
  }
  const [refreshFirst] = refreshCaptures;
  if (refreshFirst !== undefined) {
    authCases.push({
      name: "authorized-user-refresh",
      url: refreshFirst.url,
      method: refreshFirst.method,
      body: refreshFirst.data,
    });
  }
}

// ---- quota-project vectors through the public GoogleAuth ----------------------

type GoogleAuthConstructor = new (opts: {
  scopes: string[];
  clientOptions: Record<string, unknown>;
}) => {
  getRequestHeaders: (url: string) => Promise<Headers>;
};

type QuotaCaseDefinition = {
  name: string;
  credentialType: "authorized_user" | "service_account";
  fileQuotaProject?: string;
  variable?: string;
};

const QUOTA_CASES: QuotaCaseDefinition[] = [
  {
    name: "user-file",
    credentialType: "authorized_user",
    fileQuotaProject: "file-user-quota",
  },
  {
    name: "user-none",
    credentialType: "authorized_user",
  },
  {
    name: "user-env-over-file",
    credentialType: "authorized_user",
    fileQuotaProject: "file-user-quota",
    variable: "env-user-quota",
  },
  {
    name: "user-env-only",
    credentialType: "authorized_user",
    variable: "env-user-quota",
  },
  {
    name: "user-empty-env",
    credentialType: "authorized_user",
    fileQuotaProject: "file-user-quota",
    variable: "",
  },
  {
    name: "service-account-file",
    credentialType: "service_account",
    fileQuotaProject: "file-service-quota",
  },
  {
    name: "service-account-env-over-file",
    credentialType: "service_account",
    fileQuotaProject: "file-service-quota",
    variable: "env-service-quota",
  },
];

const USER_CREDENTIAL_FILE = {
  type: "authorized_user",
  client_id: "probe-client-id.apps.googleusercontent.com",
  client_secret: "probe-client-secret",
  refresh_token: "probe-refresh-token",
};

function withoutKeyMaterial(credential: Record<string, unknown>): Record<string, unknown> {
  const recorded = { ...credential };
  delete recorded["private_key"];
  delete recorded["client_secret"];
  delete recorded["refresh_token"];
  return recorded;
}

const quotaProjectCases: Array<Record<string, unknown>> = [];
if (
  typeof googleAuthModule === "object" &&
  googleAuthModule !== null &&
  "GoogleAuth" in googleAuthModule
) {
  // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- the presence check above narrows
  const { GoogleAuth } = googleAuthModule as { GoogleAuth: GoogleAuthConstructor };
  const QUOTA_ENV_NAMES = [
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_CLOUD_QUOTA_PROJECT",
    "GOOGLE_CLOUD_PROJECT",
    "GCLOUD_PROJECT",
  ] as const;
  const savedEnv = new Map<string, string | undefined>();
  for (const name of QUOTA_ENV_NAMES) {
    savedEnv.set(name, process.env[name]);
  }
  const tempDir = mkdtempSync(join(tmpdir(), "ovo-vertex-quota-"));
  try {
    const credentialPath = join(tempDir, "application_default_credentials.json");
    for (const testCase of QUOTA_CASES) {
      const credential: Record<string, unknown> =
        testCase.credentialType === "authorized_user"
          ? { ...USER_CREDENTIAL_FILE }
          : { ...SERVICE_ACCOUNT };
      if (testCase.fileQuotaProject !== undefined) {
        credential["quota_project_id"] = testCase.fileQuotaProject;
      }
      writeFileSync(credentialPath, JSON.stringify(credential));

      process.env["GOOGLE_APPLICATION_CREDENTIALS"] = credentialPath;
      // A fixed project keeps GoogleAuth's project probe away from gcloud and metadata.
      process.env["GOOGLE_CLOUD_PROJECT"] = "probe-project";
      delete process.env["GCLOUD_PROJECT"];
      if (testCase.variable === undefined) {
        delete process.env["GOOGLE_CLOUD_QUOTA_PROJECT"];
      } else {
        process.env["GOOGLE_CLOUD_QUOTA_PROJECT"] = testCase.variable;
      }

      const captures: TransporterCapture[] = [];
      const auth = new GoogleAuth({
        scopes: ["https://www.googleapis.com/auth/cloud-platform"],
        clientOptions: { transporter: recordingTransporter(captures) },
      });
      // oxlint-disable-next-line no-await-in-loop -- sequential by design (process env mutation)
      const headers = await auth.getRequestHeaders("https://aiplatform.googleapis.com/v1/probe");
      quotaProjectCases.push({
        name: testCase.name,
        file: withoutKeyMaterial(credential),
        variable: testCase.variable ?? null,
        header: headers.get("x-goog-user-project"),
      });
    }
  } finally {
    for (const [name, value] of savedEnv) {
      if (value === undefined) {
        // oxlint-disable-next-line typescript/no-dynamic-delete -- assigning undefined writes the string "undefined"
        delete process.env[name];
      } else {
        process.env[name] = value;
      }
    }
    rmSync(tempDir, { recursive: true, force: true });
  }
}

const document = {
  generator: {
    script: "scripts/parity/generate-vertex.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  },
  serviceAccount: {
    type: SERVICE_ACCOUNT.type,
    project_id: SERVICE_ACCOUNT.project_id,
    client_email: SERVICE_ACCOUNT.client_email,
    private_key: SERVICE_ACCOUNT.private_key,
  },
  // One flat `cases` array per the parity-check shape, discriminated by
  // `kind`: the pi-adapter request captures, the SDK-driven adc url shapes
  // and the token-exchange byte vectors.
  cases: [
    ...results.map((entry) => ({ kind: "request", ...entry })),
    ...sdkUrls.map((entry) => ({ kind: "sdkUrl", ...entry })),
    ...authCases.map((entry) => ({ kind: "auth", ...entry })),
    ...quotaProjectCases.map((entry) => ({ kind: "quotaProject", ...entry })),
  ],
};
const target = "vectors/ai/vertex-request.json";
writeFileSync(target, `${JSON.stringify(document, null, 2)}\n`);
console.log(
  `${target}: ${results.length} request cases, ${sdkUrls.length} sdk urls, ${authCases.length} auth cases, ${quotaProjectCases.length} quota cases`,
);
