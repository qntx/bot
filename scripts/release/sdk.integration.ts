/// <reference types="node" />
/// parity: SDK-PACKAGE
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test } from "node:test";

import {
  inspectTarball,
  readExpectedNotices,
  tarballIntegrity,
  verifyTarballContents,
} from "./verify-npm.ts";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const PKG_DIR = join(REPO_ROOT, "packages/ovo");

await test("installs_the_release_tarball", () => {
  const workDir = mkdtempSync(join(tmpdir(), "ovo-sdk-pkg-"));
  const consumerDir = join(workDir, "consumer");
  try {
    execFileSync("bun", ["run", "--cwd", PKG_DIR, "build"], {
      cwd: REPO_ROOT,
      stdio: "pipe",
    });
    const packedName = execFileSync("npm", ["pack", "--pack-destination", workDir, "--silent"], {
      cwd: PKG_DIR,
      encoding: "utf8",
    }).trim();
    const tarballPath = join(workDir, packedName);
    const tarballBytes = readFileSync(tarballPath);
    assert.match(tarballIntegrity(tarballBytes), /^sha512-[A-Za-z0-9+/]+={0,2}$/);

    const entries = inspectTarball(tarballPath);
    verifyTarballContents(entries, readExpectedNotices(REPO_ROOT));

    mkdirSync(consumerDir, { recursive: true });
    const pkgJson = {
      name: "ovo-consumer-check",
      private: true,
      type: "module",
      dependencies: {
        "@qntx/ovo": `file:${tarballPath}`,
      },
    };
    writeFileSync(join(consumerDir, "package.json"), `${JSON.stringify(pkgJson, null, 2)}\n`);
    writeFileSync(
      join(consumerDir, "tsconfig.json"),
      `${JSON.stringify(
        {
          compilerOptions: {
            target: "ES2023",
            module: "NodeNext",
            moduleResolution: "NodeNext",
            strict: true,
            noEmit: true,
            skipLibCheck: true,
          },
          include: ["check.ts"],
        },
        null,
        2,
      )}\n`,
    );
    writeFileSync(
      join(consumerDir, "check.ts"),
      [
        'import { OvoRpcClient, encodeJsonl } from "@qntx/ovo";',
        'import type { RpcCommand, RpcResponse } from "@qntx/ovo";',
        "",
        'const cmd: RpcCommand = { type: "get_state", id: "req_1" };',
        "export const checkResponse = (res: RpcResponse): string | undefined =>",
        '  res.success && res.command === "get_state" ? res.data.sessionId : undefined;',
        'if (typeof OvoRpcClient !== "function") throw new Error("missing OvoRpcClient");',
        String.raw`if (encodeJsonl({}) !== "{}\n") throw new Error("bad encodeJsonl output");`,
        "export const checkedCommand = cmd;",
        "",
      ].join("\n"),
    );

    execFileSync("npm", ["install", "--offline", "--ignore-scripts", "--no-audit", "--no-fund"], {
      cwd: consumerDir,
      stdio: "pipe",
    });

    const tscBin = join(REPO_ROOT, "node_modules/.bin/tsc");
    execFileSync(tscBin, ["--noEmit", "-p", join(consumerDir, "tsconfig.json")], {
      cwd: consumerDir,
      stdio: "pipe",
    });

    const runtimeOutput = execFileSync(
      "node",
      [
        "--input-type=module",
        "-e",
        [
          'import { OvoRpcClient, encodeJsonl } from "@qntx/ovo";',
          'if (typeof OvoRpcClient !== "function") process.exit(2);',
          "const line = encodeJsonl({});",
          String.raw`if (line !== "{}\n") process.exit(3);`,
          "console.log(JSON.stringify({ ok: true, line }));",
        ].join("\n"),
      ],
      { cwd: consumerDir, encoding: "utf8" },
    ).trim();
    assert.deepEqual(JSON.parse(runtimeOutput), { ok: true, line: "{}\n" });

    const stagedCopy = join(workDir, "check-notices");
    cpSync(join(PKG_DIR, "THIRD_PARTY.md"), stagedCopy);
    assert.deepEqual(readFileSync(stagedCopy), readFileSync(join(REPO_ROOT, "THIRD_PARTY.md")));
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});
