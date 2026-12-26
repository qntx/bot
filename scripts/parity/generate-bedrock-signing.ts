import { randomUUID } from "node:crypto";
// Replay the pinned Bedrock SDK's standard retries over an isolated HTTP/1.1 endpoint.
import { once } from "node:events";
import { writeFileSync } from "node:fs";
import { createServer } from "node:http";

import type { Model } from "@earendil-works/pi-ai";

import streams from "../../vectors/ai/bedrock-stream.json" with { type: "json" };

const success = streams.cases.find((c) => c.name === "simple");
if (!success) {
  throw new Error("Missing Bedrock success frames");
}
const frames = Buffer.concat(success.chunks.map((chunk) => Buffer.from(chunk, "base64")));

for (const name of Object.keys(process.env)) {
  if (name.startsWith("AWS_") || name.toLowerCase().includes("proxy")) {
    Reflect.deleteProperty(process.env, name);
  }
}
process.env["AWS_CONFIG_FILE"] = process.platform === "win32" ? "NUL" : "/dev/null";
process.env["AWS_SHARED_CREDENTIALS_FILE"] = process.env["AWS_CONFIG_FILE"];

process.env["SMITHY_NEW_RETRIES_2026"] = "false";
const { normalizeContext } = await import("@earendil-works/pi-ai");
const { stream } = await import("@earendil-works/pi-ai/api/bedrock-converse-stream");

type Scenario = {
  status: number;
  code: string;
  attempts?: number;
  retryAfter?: string;
  amzRetryAfter?: string;
  reset?: boolean;
  skewSeconds?: number;
  serverTimeSeconds?: number;
  cached?: boolean;
  strict?: boolean;
};
const scenarios: Scenario[] = [
  { status: 429, code: "Unknown" },
  { status: 400, code: "ThrottlingException", attempts: 2 },
  { status: 503, code: "ServiceUnavailableException" },
  { status: 500, code: "InternalServerException", attempts: 1 },
  { status: 400, code: "RequestTimeout", attempts: 4 },
  { status: 400, code: "ModelNotReadyException" },
  { status: 502, code: "Unknown", retryAfter: "0.75" },
  { status: 504, code: "Unknown", retryAfter: "60" },
  { status: 501, code: "Unknown" },
  { status: 403, code: "AccessDeniedException" },
  { status: 400, code: "ValidationException" },
  { status: 502, code: "Unknown", amzRetryAfter: "750" },
  { status: 403, code: "AccessDeniedException", reset: true },
  { status: 403, code: "AccessDeniedException", skewSeconds: 600 },
  { status: 403, code: "AccessDeniedException", skewSeconds: -600 },
  { status: 502, code: "Unknown", retryAfter: "Tue, 14 Nov 2023 22:13:20 GMT, 0.75" },
  { status: 502, code: "Unknown", retryAfter: "Tue, 14 Nov 2023 22:13:21 GMT" },
  { status: 403, code: "InvalidSignatureException", serverTimeSeconds: 600 },
  { status: 403, code: "InvalidSignatureException", serverTimeSeconds: 600, cached: true },
  { status: 400, code: "ValidationException", strict: true, skewSeconds: 600 },
  { status: 400, code: "ValidationException", strict: true, skewSeconds: 0 },
];

async function replay(test: Scenario) {
  const delays: number[] = [];
  const responses: number[] = [];
  const requests: Array<{
    path: string;
    signed: boolean;
    temporary: boolean;
    custom: boolean;
    signingOffset?: number;
  }> = [];
  const marker = randomUUID();
  let hooks = 0;
  const bodies: string[] = [];
  const server = createServer((request, response) => {
    if (test.strict === true) {
      let body = "";
      request.setEncoding("utf8");
      request.on("data", (chunk: string) => {
        body += chunk;
      });
      request.on("end", () => {
        bodies.push(body);
      });
    } else {
      request.resume();
    }
    const auth = request.headers.authorization ?? "";
    const signedAt = String(request.headers["x-amz-date"]).replace(
      /^(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)Z$/,
      "$1-$2-$3T$4:$5:$6Z",
    );
    requests.push({
      path: request.url ?? "",
      ...(test.skewSeconds === undefined && test.serverTimeSeconds === undefined
        ? {}
        : { signingOffset: (Date.parse(signedAt) - Date.now()) / 1000 }),
      signed:
        auth.startsWith("AWS4-HMAC-SHA256 ") && auth.includes("/us-west-2/bedrock/aws4_request"),
      temporary: request.headers["x-amz-security-token"] === marker,
      custom: request.headers["x-probe"] === "present" && auth.includes("x-probe"),
    });
    if (test.reset === true && requests.length === 1) {
      request.socket.destroy();
      return;
    }
    if (test.serverTimeSeconds !== undefined && requests.length > 1) {
      response.writeHead(200, {
        "content-type": "application/vnd.amazon.eventstream",
        date: new Date(Date.now()).toUTCString(),
      });
      response.end(frames);
      return;
    }
    const denied = test.strict === true && requests.length > 1;
    response.writeHead(denied ? 403 : test.status, {
      ...(test.amzRetryAfter === undefined ? {} : { "x-amz-retry-after": test.amzRetryAfter }),
      ...(test.cached === true || (test.skewSeconds !== undefined && requests.length > 1)
        ? { age: "0" }
        : {}),
      date: new Date(Date.now() + (test.skewSeconds ?? 0) * 1000).toUTCString(),
      "content-type": "application/json",
      ...(test.retryAfter === undefined ? {} : { "retry-after": test.retryAfter }),
    });
    response.end(
      JSON.stringify({
        __type: denied ? "AccessDeniedException" : test.code,
        message: test.strict === true && !denied ? "Too many strict tools (21)" : "probe",
        ...(test.serverTimeSeconds === undefined
          ? {}
          : { ServerTime: new Date(Date.now() + test.serverTimeSeconds * 1000).toISOString() }),
      }),
    );
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const address = server.address();
  if (address === null || typeof address === "string") {
    throw new Error("Missing loopback port");
  }
  const model: Model<"bedrock-converse-stream"> = {
    id: "anthropic.claude-sonnet-4-5-v1:0",
    name: "Claude",
    api: "bedrock-converse-stream",
    provider: "amazon-bedrock",
    baseUrl: `http://127.0.0.1:${address.port}/private`,
    input: ["text"],
    reasoning: true,
    compat: { supportsStrictMode: true },
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 200000,
    maxTokens: 64000,
  };
  if (test.attempts === undefined) {
    Reflect.deleteProperty(process.env, "AWS_MAX_ATTEMPTS");
  } else {
    process.env["AWS_MAX_ATTEMPTS"] = String(test.attempts);
  }
  const timer = globalThis.setTimeout;
  globalThis.setTimeout = new Proxy(timer, {
    apply(target, receiver, args: unknown[]): unknown {
      const [, ms] = args;
      if (
        hooks === 1 &&
        requests.length > delays.length &&
        typeof ms === "number" &&
        ms > 0 &&
        ms <= 25000
      ) {
        delays.push(ms);
        args[1] = 0;
      }
      return Reflect.apply(target, receiver, args);
    },
  });
  try {
    const call = async () =>
      stream(
        model,
        normalizeContext({
          messages: [{ role: "user", content: "hi", timestamp: 0 }],
          ...(test.strict === true
            ? {
                tools: [
                  {
                    name: "read",
                    description: "read tool",
                    parameters: {
                      type: "object",
                      properties: { path: { type: "string" } },
                      required: ["path"],
                    },
                    constrainedSampling: { type: "json_schema", strict: "prefer" },
                  },
                ],
              }
            : {}),
        }),
        {
          signal: AbortSignal.timeout(10000),
          sessionId: marker,
          onPayload() {
            hooks += 1;
          },
          env: {
            AWS_BEDROCK_FORCE_HTTP1: "1",
            AWS_REGION: "us-west-2",
            AWS_ACCESS_KEY_ID: randomUUID(),
            AWS_SECRET_ACCESS_KEY: randomUUID(),
            AWS_SESSION_TOKEN: marker,
          },
          headers: {
            "x-probe": "present",
            Authorization: "ignored",
            "X-Amz-Date": "ignored",
            Host: "ignored",
          },
          onResponse({ status }) {
            responses.push(status);
          },
        },
      ).result();
    const result = await call();
    if (test.strict === true) {
      const firstHooks = hooks;
      const firstRequests = [...requests];
      const firstResponses = [...responses];
      await call();
      if (bodies.length !== 3) {
        throw new Error("Expected two attempts and a follow-up");
      }
      return {
        ...test,
        requests: firstRequests,
        responses: firstResponses,
        delays,
        hooks: firstHooks,
        strictBodies: bodies.map((body) => body.includes('"strict":true')),
        identical: bodies[0] === bodies[1],
        fallbacks:
          result.diagnostics?.filter((d) => d.type === "bedrock_strict_tools_fallback").length ?? 0,
      };
    }
    if (
      result.stopReason !==
        (test.serverTimeSeconds !== undefined && test.cached !== true ? "stop" : "error") ||
      requests.length === 0 ||
      delays.length !== requests.length - 1
    ) {
      throw new Error(
        `Unexpected retry trace for ${test.code}, ${requests.length} calls and delays ${delays.join(",")}`,
      );
    }
    return { ...test, requests, responses, delays };
  } finally {
    globalThis.setTimeout = timer;
    server.close();
    await once(server, "close");
  }
}

Math.random = () => 0.5;
Date.now = () => 1700000000000;
const cases = [];
for (const test of scenarios) {
  // oxlint-disable-next-line no-await-in-loop -- each scenario owns the process timer and AWS_MAX_ATTEMPTS
  cases.push(await replay(test));
}
const generator = {
  script: "scripts/parity/generate-bedrock-signing.ts",
  node: process.version,
  upstream: "@earendil-works/pi-ai@1.10.0",
};
writeFileSync(
  "vectors/ai/bedrock-signing.json",
  `${JSON.stringify({ generator, cases }, null, 2)}\n`,
);
