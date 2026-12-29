import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";

import { defineConfig } from "bumpp";

// npm package and Cargo workspace versions are lockstep; bumpp rewrites every
// `x.y.z` occurrence of the current version in non-JSON files, so Cargo.toml
// picks up [workspace.package].version and any `=<version>` internal path deps.
const config: ReturnType<typeof defineConfig> = defineConfig({
  files: ["packages/ovo/package.json", "Cargo.toml"],
  execute: ({ state }) => {
    for (const cwd of [".", "fuzz"]) {
      execFileSync("cargo", ["update", "--workspace"], { cwd, stdio: "inherit" });
    }
    // Bun 1.4.0 skips a version-only workspace change. Seed just the SDK field.
    const lock = readFileSync("bun.lock", "utf8");
    const sdk = /("packages\/ovo":\s*\{\s*"name":\s*"@qntx\/ovo",\s*"version":\s*)"[^"]+"/;
    writeFileSync("bun.lock", lock.replace(sdk, `$1"${state.newVersion}"`));
    execFileSync("bun", ["install", "--lockfile-only", "--ignore-scripts"], { stdio: "inherit" });
    execFileSync("bun", ["scripts/check-version.ts"], { stdio: "inherit" });
  },
  // Include the three refreshed lockfiles in the release commit.
  all: true,
  commit: true,
  // main is protected: release through a `release/v<version>` pull request
  // opened via `gh`. No tag is created; after the release PR merges, tag the
  // merge commit by hand (GITHUB_TOKEN tags do not trigger publish workflows).
  pr: true,
  push: true,
});

export default config;
