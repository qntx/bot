// The Rust test sends synthetic requests only on stdin. The exit code is the entire result.
import { readFileSync } from "node:fs";

import { HttpRequest } from "@smithy/core/protocols";
import { Hash } from "@smithy/core/serde";
import { SignatureV4 } from "@smithy/signature-v4";

function strings(value: unknown): value is Record<string, string> {
  return (
    typeof value === "object" &&
    value !== null &&
    Object.values(value).every((item: unknown) => typeof item === "string")
  );
}

async function check(input: unknown) {
  if (
    typeof input !== "object" ||
    input === null ||
    !("credentials" in input) ||
    !("region" in input) ||
    !("url" in input) ||
    !("body" in input) ||
    !("headers" in input) ||
    !("time" in input) ||
    !("expected" in input)
  ) {
    throw new TypeError("Missing signing input");
  }
  const { credentials, region, url, body, headers, time, expected } = input;
  if (
    typeof credentials !== "object" ||
    credentials === null ||
    !("accessKeyId" in credentials) ||
    !("secretAccessKey" in credentials) ||
    !("sessionToken" in credentials) ||
    typeof region !== "string" ||
    typeof url !== "string" ||
    typeof body !== "string" ||
    !strings(headers) ||
    (typeof time !== "number" && typeof time !== "string") ||
    !strings(expected)
  ) {
    throw new TypeError("Invalid signing input");
  }
  const { accessKeyId, secretAccessKey, sessionToken } = credentials;
  if (
    typeof accessKeyId !== "string" ||
    typeof secretAccessKey !== "string" ||
    (sessionToken !== null && typeof sessionToken !== "string")
  ) {
    throw new TypeError("Missing synthetic keys");
  }
  const signer = new SignatureV4({
    service: "bedrock",
    region,
    credentials: {
      accessKeyId,
      secretAccessKey,
      ...(sessionToken === null ? {} : { sessionToken }),
    },
    sha256: Hash.bind(null, "sha256"),
  });
  const target = new URL(url);
  const request = new HttpRequest({
    method: "POST",
    protocol: target.protocol,
    hostname: target.hostname,
    path: target.pathname,
    headers: { ...headers, host: target.host },
    body,
  });
  const signingDate = new Date(
    typeof time === "number"
      ? time
      : time.replace(/^(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)Z$/, "$1-$2-$3T$4:$5:$6Z"),
  );
  const signed = await signer.sign(request, { signingDate });
  for (const name of [
    "authorization",
    "x-amz-date",
    "x-amz-content-sha256",
    "x-amz-security-token",
  ]) {
    if (signed.headers[name] !== expected[name]) {
      process.exitCode = 1;
    }
  }
}

const cases: unknown = JSON.parse(readFileSync(0, "utf8"));
if (!Array.isArray(cases) || cases.length === 0) {
  throw new TypeError("Missing signing cases");
}
await Promise.all(cases.map(check));
