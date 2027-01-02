/// <reference types="node" />
/// parity: SDK-PACKAGE
import { createHash } from "node:crypto";

import { expect, test } from "vite-plus/test";

import { tarballIntegrity, verifyPublishedTarball, verifyTarballContents } from "./verify-npm.js";

const NOTICES = {
  licenseMit: Buffer.from("MIT license text\n"),
  licenseApache: Buffer.from("Apache license text\n"),
  thirdParty: Buffer.from("Third-party notices\n"),
};

function validEntries(): Map<string, Buffer> {
  return new Map([
    ["package/package.json", Buffer.from('{"name":"@qntx/ovo","version":"0.10.0"}\n')],
    ["package/README.md", Buffer.from("# @qntx/ovo\n")],
    ["package/LICENSE-MIT", NOTICES.licenseMit],
    ["package/LICENSE-APACHE", NOTICES.licenseApache],
    ["package/THIRD_PARTY.md", NOTICES.thirdParty],
    ["package/dist/index.mjs", Buffer.from("export const ok = true;\n")],
    ["package/dist/index.d.mts", Buffer.from("export declare const ok: boolean;\n")],
  ]);
}

function sha512Sri(bytes: Buffer): string {
  return `sha512-${createHash("sha512").update(bytes).digest("base64")}`;
}

test("rejects_a_substituted_release", async () => {
  expect(() => verifyTarballContents(validEntries(), NOTICES)).not.toThrow();

  const missingDts = validEntries();
  missingDts.delete("package/dist/index.d.mts");
  expect(() => verifyTarballContents(missingDts, NOTICES)).toThrow(/index\.d\.mts/);

  const alteredThirdParty = validEntries();
  alteredThirdParty.set("package/THIRD_PARTY.md", Buffer.from("tampered\n"));
  expect(() => verifyTarballContents(alteredThirdParty, NOTICES)).toThrow(/THIRD_PARTY\.md/);

  const alteredMit = validEntries();
  alteredMit.set("package/LICENSE-MIT", Buffer.from("tampered\n"));
  expect(() => verifyTarballContents(alteredMit, NOTICES)).toThrow(/LICENSE-MIT/);

  const alteredApache = validEntries();
  alteredApache.set("package/LICENSE-APACHE", Buffer.from("tampered\n"));
  expect(() => verifyTarballContents(alteredApache, NOTICES)).toThrow(/LICENSE-APACHE/);

  const extraFile = validEntries();
  extraFile.set("package/evil.js", Buffer.from("console.log('extra')\n"));
  expect(() => verifyTarballContents(extraFile, NOTICES)).toThrow(/evil\.js/);

  const bytes = Buffer.from("tarball-payload-bytes");
  const expectedIntegrity = sha512Sri(bytes);
  expect(tarballIntegrity(bytes)).toBe(expectedIntegrity);

  let calls = 0;
  const okResult = await verifyPublishedTarball({
    packageName: "@qntx/ovo",
    version: "0.10.0",
    tarballBytes: bytes,
    registryUrl: "https://registry.example",
    fetchImpl: async () => {
      calls += 1;
      return Promise.resolve(Response.json({ dist: { integrity: expectedIntegrity } }));
    },
  });
  expect(okResult.integrity).toBe(expectedIntegrity);
  expect(calls).toBe(1);

  calls = 0;
  await expect(
    verifyPublishedTarball({
      packageName: "@qntx/ovo",
      version: "0.10.0",
      tarballBytes: bytes,
      registryUrl: "https://registry.example",
      fetchImpl: async () => {
        calls += 1;
        return Promise.resolve(
          Response.json({ dist: { integrity: sha512Sri(Buffer.from("other")) } }),
        );
      },
    }),
  ).rejects.toThrow(/npm release mismatch/);
  expect(calls).toBe(1);

  calls = 0;
  await expect(
    verifyPublishedTarball({
      packageName: "@qntx/ovo",
      version: "0.10.0",
      tarballBytes: bytes,
      registryUrl: "https://registry.example",
      fetchImpl: async () => {
        calls += 1;
        return Promise.reject(new Error("offline"));
      },
    }),
  ).rejects.toThrow(/npm release unconfirmed/);
  expect(calls).toBe(1);

  calls = 0;
  await expect(
    verifyPublishedTarball({
      packageName: "@qntx/ovo",
      version: "0.10.0",
      tarballBytes: bytes,
      registryUrl: "https://registry.example",
      fetchImpl: async () => {
        calls += 1;
        return Promise.resolve(new Response("not-json", { status: 200 }));
      },
    }),
  ).rejects.toThrow(/npm release unconfirmed/);
  expect(calls).toBe(1);

  calls = 0;
  await expect(
    verifyPublishedTarball({
      packageName: "@qntx/ovo",
      version: "0.10.0",
      tarballBytes: bytes,
      registryUrl: "https://registry.example",
      fetchImpl: async () => {
        calls += 1;
        return Promise.resolve(new Response("{}", { status: 503 }));
      },
    }),
  ).rejects.toThrow(/npm release unconfirmed/);
  expect(calls).toBe(1);

  calls = 0;
  await expect(
    verifyPublishedTarball({
      packageName: "@qntx/ovo",
      version: "0.10.0",
      tarballBytes: bytes,
      registryUrl: "https://registry.example",
      fetchImpl: async () => {
        calls += 1;
        return Promise.resolve(Response.json({ dist: {} }));
      },
    }),
  ).rejects.toThrow(/npm release unconfirmed/);
  expect(calls).toBe(1);
});
