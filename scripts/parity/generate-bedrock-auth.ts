// Drive pi's real credential providers with disposable profiles and loopback services.
import { randomUUID } from "node:crypto";
import { once } from "node:events";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { Socket } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { Model } from "@earendil-works/pi-ai";

const home = mkdtempSync(join(tmpdir(), "ovo-bedrock-"));
const marker = randomUUID();
const expires = "2100-01-01T00:00:00Z";
const id = (kind: string) => `${kind}-${marker}`;
const cache = join(home, ".aws/sso/cache");
mkdirSync(cache, { recursive: true });
writeFileSync(
  join(home, "credentials"),
  `[profile]\naws_access_key_id=${id("profile")}\naws_secret_access_key=${marker}\n`,
);
writeFileSync(
  join(home, "config"),
  `[profile role]
role_arn=arn:aws:iam::000000000000:role/example
source_profile=profile
[profile sso]
sso_start_url=https://example.invalid/start
sso_region=us-east-1
sso_account_id=000000000000
sso_role_name=example
`,
);
writeFileSync(
  join(cache, "1a456e1a50f672d76dbb7e005eadd369d967380a.json"),
  JSON.stringify({
    startUrl: "https://example.invalid/start",
    region: "us-east-1",
    accessToken: marker,
    expiresAt: expires,
  }),
);

for (const name of Object.keys(process.env)) {
  if (name.startsWith("AWS_") || name.toLowerCase().includes("proxy")) {
    Reflect.deleteProperty(process.env, name);
  }
}
let refuse = false;
let service = "";
let signed = false;
let temporary: boolean;
let contacted: boolean;
const server = createServer((req, res) => {
  req.resume();
  const path = req.url ?? "";
  if (path.startsWith("/model/")) {
    signed = req.headers.authorization?.includes(`Credential=${id(service)}/`) === true;
    temporary = req.headers["x-amz-security-token"] === marker;
    if (!signed || refuse) {
      throw new Error("Unexpected Bedrock identity");
    }
    res.writeHead(403).end("{}");
  } else if (path.endsWith("/api/token")) {
    res.end(marker);
  } else if (path.endsWith("/security-credentials/")) {
    res.end("test-role");
  } else if (refuse) {
    contacted = true;
    res.writeHead(403).end("{}");
  } else if (path.endsWith("/test-role")) {
    res.end(
      JSON.stringify({
        Code: "Success",
        AccessKeyId: id("imds"),
        SecretAccessKey: marker,
        Token: marker,
        Expiration: expires,
      }),
    );
  } else if (path.includes("/federation/credentials")) {
    res.end(
      JSON.stringify({
        roleCredentials: {
          accessKeyId: id("sso"),
          secretAccessKey: marker,
          sessionToken: marker,
          expiration: Date.parse(expires),
        },
      }),
    );
  } else if (req.method === "POST" && path === "/") {
    res.end(
      `<AssumeRoleResponse><AssumeRoleResult><Credentials><AccessKeyId>${id("role")}</AccessKeyId><SecretAccessKey>${marker}</SecretAccessKey><SessionToken>${marker}</SessionToken><Expiration>${expires}</Expiration></Credentials></AssumeRoleResult></AssumeRoleResponse>`,
    );
  } else {
    throw new Error("Unexpected credential service");
  }
});
server.listen(0, "127.0.0.1");
await once(server, "listening");
try {
  const address = server.address();
  if (address === null || typeof address === "string") {
    throw new Error("Missing loopback port");
  }
  const endpoint = `http://127.0.0.1:${address.port}`;
  // oxlint-disable-next-line typescript/unbound-method -- Reflect.apply forwards the original socket receiver
  Socket.prototype.connect = new Proxy(Socket.prototype.connect, {
    apply(target, receiver, args: unknown[]): unknown {
      const options: unknown = Array.isArray(args[0]) ? args[0][0] : args[0];
      if (
        options === null ||
        typeof options !== "object" ||
        !("host" in options) ||
        options.host !== "127.0.0.1" ||
        !("port" in options) ||
        Number(options.port) !== address.port
      ) {
        throw new Error("Non-fixture AWS connection");
      }
      return Reflect.apply(target, receiver, args);
    },
  });
  Object.assign(process.env, {
    HOME: home,
    USERPROFILE: home,
    AWS_CONFIG_FILE: join(home, "config"),
    AWS_SHARED_CREDENTIALS_FILE: join(home, "credentials"),
    AWS_REGION: "us-east-1",
    AWS_ENDPOINT_URL_STS: endpoint,
    AWS_ENDPOINT_URL_SSO: endpoint,
    AWS_EC2_METADATA_SERVICE_ENDPOINT: endpoint,
    AWS_MAX_ATTEMPTS: "1",
  });
  const { normalizeContext } = await import("@earendil-works/pi-ai");
  const { stream } = await import("@earendil-works/pi-ai/api/bedrock-converse-stream");
  const model: Model<"bedrock-converse-stream"> = {
    id: "anthropic.claude-sonnet-4-5-v1:0",
    name: "Claude",
    api: "bedrock-converse-stream",
    provider: "amazon-bedrock",
    baseUrl: endpoint,
    input: ["text"],
    reasoning: true,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 200000,
    maxTokens: 64000,
  };
  const cases = [];
  for (const name of ["profile", "missing", "role", "sso", "imds"]) {
    const profile = name === "imds" ? undefined : name;
    process.env["AWS_EC2_METADATA_DISABLED"] = String(profile !== undefined);
    const outcomes = name === "profile" ? [false] : name === "missing" ? [true] : [false, true];
    for (const denied of outcomes) {
      service = name;
      refuse = denied;
      signed = false;
      temporary = false;
      contacted = false;
      // oxlint-disable-next-line no-await-in-loop -- scenarios share SDK environment and mock endpoint
      await stream(
        model,
        normalizeContext({ messages: [{ role: "user", content: "hi", timestamp: 0 }] }),
        {
          ...(profile === undefined ? {} : { profile }),
          env: {
            AWS_BEDROCK_FORCE_HTTP1: "1",
            ...(profile === undefined
              ? {}
              : { AWS_ACCESS_KEY_ID: id("ambient"), AWS_SECRET_ACCESS_KEY: marker }),
          },
          signal: AbortSignal.timeout(5000),
        },
      ).result();
      if (signed === denied || (denied && name !== "missing" && !contacted)) {
        throw new Error(`Unexpected ${name} dispatch`);
      }
      cases.push({ profile: profile ?? null, refuse: denied, signed, temporary });
    }
  }
  const generator = {
    script: "scripts/parity/generate-bedrock-auth.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  };
  writeFileSync(
    "vectors/ai/bedrock-auth.json",
    `${JSON.stringify({ generator, cases }, null, 2)}\n`,
  );
} finally {
  server.close();
  rmSync(home, { recursive: true, force: true });
}
