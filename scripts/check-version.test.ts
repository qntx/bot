import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import {
  copyFileSync,
  mkdtempSync,
  mkdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import { describe, expect, onTestFinished, test } from "vite-plus/test";

import { checkVersion, memberManifestPaths, table } from "./check-version.ts";

const CARGO_TOML = `[workspace]
members = ["apps/desktop/src-tauri", "crates/*"]

[workspace.package]
version = "1.8.0"

[workspace.dependencies]
ovo-core = { version = "=1.8.0", path = "crates/ovo-core" }
serde = "1"
`;

const PARSED = {
  workspace: {
    members: ["apps/desktop/src-tauri", "crates/*"],
    package: { version: "1.8.0" },
    dependencies: {
      "ovo-core": { version: "=1.8.0", path: "crates/ovo-core" },
      serde: "1",
    },
  },
};

const OVO = {
  path: "packages/ovo/package.json",
  pkg: { name: "@qntx/ovo", version: "1.8.0" },
};

const PRIVATE_PKG = {
  path: "packages/sandbox/package.json",
  pkg: { name: "@qntx/sandbox", version: "0.0.1", private: true },
};

const CRATES = [
  {
    path: "apps/desktop/src-tauri/Cargo.toml",
    manifest: { package: { name: "ovo-desktop", version: { workspace: true } } },
  },
  {
    path: "crates/ovo-core/Cargo.toml",
    manifest: { package: { name: "ovo-core", version: { workspace: true } } },
  },
];

const PACKAGES = [OVO, PRIVATE_PKG];

describe("check-version", () => {
  test("accepts synced versions", () => {
    expect(checkVersion(PACKAGES, PARSED, CARGO_TOML, CRATES)).toStrictEqual([]);
  });

  test("rejects a package.json mismatch", () => {
    const errors = checkVersion(
      [{ ...OVO, pkg: { ...OVO.pkg, version: "1.8.1" } }, PRIVATE_PKG],
      PARSED,
      CARGO_TOML,
      CRATES,
    );
    expect(errors).toStrictEqual([
      "version mismatch: packages/ovo/package.json has 1.8.1, Cargo.toml has 1.8.0",
    ]);
  });

  test("ignores private packages", () => {
    const pkg = { name: "@qntx/sandbox", version: "9.9.9", private: true };
    const errors = checkVersion([OVO, { ...PRIVATE_PKG, pkg }], PARSED, CARGO_TOML, CRATES);
    expect(errors).toStrictEqual([]);
  });

  test("rejects a crate manifest that hard-codes a version", () => {
    const crates = [
      {
        path: "apps/desktop/src-tauri/Cargo.toml",
        manifest: { package: { name: "ovo-desktop", version: { workspace: true } } },
      },
      {
        path: "crates/ovo-core/Cargo.toml",
        manifest: { package: { name: "ovo-core", version: "1.8.0" } },
      },
    ];
    const errors = checkVersion(PACKAGES, PARSED, CARGO_TOML, crates);
    expect(errors).toStrictEqual([
      'crates/ovo-core/Cargo.toml: package version must be "version.workspace = true"',
    ]);
  });

  test("rejects an internal dep not pinned to the workspace version", () => {
    const parsed = structuredClone(PARSED);
    parsed.workspace.dependencies["ovo-core"].version = "=1.7.0";
    const errors = checkVersion(PACKAGES, parsed, CARGO_TOML, CRATES);
    expect(errors).toHaveLength(1);
    expect(errors[0]).toContain("ovo-core");
  });

  test("rejects direct and renamed overrides in every dependency table", () => {
    for (const kind of ["dependencies", "dev-dependencies", "build-dependencies"]) {
      for (const table of [
        null,
        [],
        "bad",
        { "ovo-core": "*" },
        { "ovo-core": { workspace: true, version: "*" } },
        { alias: { package: "ovo-core", version: "=1.8.0" } },
        { alias: { path: "../ovo-core" } },
      ]) {
        const deps = { [kind]: table };
        for (const section of [deps, { target: { "cfg(unix)": deps } }]) {
          const crates = CRATES.map((c) => ({ ...c, manifest: { ...c.manifest, ...section } }));
          expect(checkVersion(PACKAGES, PARSED, CARGO_TOML, crates)).not.toStrictEqual([]);
        }
      }
    }
  });

  test("rejects untracked or mismatched workspace paths", () => {
    for (const path of [
      "../ovo-core",
      "crates/ovo-other",
      "crates/../ovo-core",
      "crates/ovo-core/.",
    ]) {
      const parsed = structuredClone(PARSED);
      parsed.workspace.dependencies["ovo-core"].path = path;
      expect(checkVersion(PACKAGES, parsed, CARGO_TOML, CRATES)).not.toStrictEqual([]);
    }
  });

  test("validates renamed workspace pins and their inherited uses", () => {
    const core = PARSED.workspace.dependencies["ovo-core"];
    const workspace = {
      ...PARSED.workspace,
      dependencies: { alias: { ...core, package: "ovo-core" } },
    };
    const crates = CRATES.map((c) => ({
      ...c,
      manifest: { ...c.manifest, dependencies: { alias: { workspace: true } } },
    }));
    expect(checkVersion(PACKAGES, { workspace }, CARGO_TOML, crates)).toStrictEqual([]);
    workspace.dependencies.alias.version = "*";
    expect(checkVersion(PACKAGES, { workspace }, CARGO_TOML, crates)).not.toStrictEqual([]);
  });

  test("rejects malformed member, target and inherited tables", () => {
    for (const change of [
      { package: null },
      { target: [] },
      { target: { unix: 1 } },
      { dependencies: { "ovo-core": false } },
      { dependencies: { "ovo-core": { workspace: true, optional: 1 } } },
      { dependencies: { "ovo-core": { workspace: true, features: "bad" } } },
    ]) {
      const crates = CRATES.map((c) => ({ ...c, manifest: { ...c.manifest, ...change } }));
      expect(checkVersion(PACKAGES, PARSED, CARGO_TOML, crates)).not.toStrictEqual([]);
    }
  });

  test("counts v-prefixed occurrences rewritten by bumpp", () => {
    expect(checkVersion(PACKAGES, PARSED, `${CARGO_TOML}# v1.8.0`, CRATES)).toHaveLength(1);
  });

  test("rejects a third-party dep equal to the current version", () => {
    const toml = CARGO_TOML.replace('serde = "1"', 'serde = "1.8.0"');
    const parsed = structuredClone(PARSED);
    parsed.workspace.dependencies.serde = "1.8.0";
    const errors = checkVersion(PACKAGES, parsed, toml, CRATES);
    expect(errors).toStrictEqual([
      'Cargo.toml: "1.8.0" appears 3 times, expected 2 ([workspace.package] plus internal path dependencies)',
    ]);
  });
});

function fixture(): string {
  const root = realpathSync(mkdtempSync(join(tmpdir(), "ovo-release-")));
  onTestFinished(() => rmSync(root, { recursive: true, force: true }), 120_000);
  const paths = execFileSync(
    "git",
    [
      "ls-files",
      "*Cargo.toml",
      "*Cargo.lock",
      "*/src/lib.rs",
      "*/src/main.rs",
      "*package.json",
      "bun.lock",
      "rust-toolchain.toml",
      "scripts/check-version.ts",
    ],
    { encoding: "utf8" },
  );
  for (const path of paths.trim().split("\n")) {
    mkdirSync(dirname(join(root, path)), { recursive: true });
    copyFileSync(path, join(root, path));
  }
  execFileSync("git", ["init", "-q"], { cwd: root });
  return root;
}

function bump(root: string) {
  return spawnSync(
    "bun",
    [
      "-e",
      `
    import { versionBump } from "bumpp";
    import config from "./bump.config.ts";
    process.chdir(process.argv[1]);
    await versionBump({ ...config, release: "patch", pr: false, commit: false, tag: false, push: false, confirm: false });
  `,
      root,
    ],
    { encoding: "utf8" },
  );
}

function metadata(cwd: string) {
  const value: unknown = JSON.parse(
    execFileSync("cargo", ["metadata", "--locked", "--format-version", "1", "--no-deps"], {
      cwd,
      encoding: "utf8",
    }),
  );
  const { packages } = table(value);
  assert.ok(Array.isArray(packages));
  return packages.map((pkg: unknown) => {
    const { name, version, dependencies } = table(pkg);
    assert.ok(
      typeof name === "string" && typeof version === "string" && Array.isArray(dependencies),
    );
    const edges = dependencies.flatMap((value: unknown) => {
      const dep = table(value);
      if (!("path" in dep)) {
        return [];
      }
      assert.ok(typeof dep["name"] === "string");
      expect(dep["path"]).toBe(join(cwd, "crates", dep["name"]));
      expect(dep["req"]).toBe(`=${version}`);
      return [{ ...dep, name: dep["name"], req: undefined }];
    });
    return { name, version, edges };
  });
}

function bumpedLock(path: string, names: string[], old: string, next: string): string {
  return readFileSync(path, "utf8")
    .split("[[package]]")
    .map((entry) =>
      names.some((name) => entry.startsWith(`\nname = "${name}"\n`))
        ? entry.replace(`version = "${old}"`, `version = "${next}"`)
        : entry,
    )
    .join("[[package]]");
}

test("bumps the effective workspace", { timeout: 300_000 }, () => {
  const cwd = fixture();
  // Isolate the bump from pre-existing fuzz manifest drift and Bun's hoisting layout.
  const control = fixture();
  execFileSync("cargo", ["tree"], { cwd: join(control, "fuzz") });
  execFileSync("bun", ["install", "--lockfile-only", "--ignore-scripts"], { cwd: control });
  const before = metadata(cwd);
  const trackedMembers = execFileSync(
    "git",
    ["ls-files", "apps/desktop/src-tauri/Cargo.toml", "crates/*/Cargo.toml"],
    { encoding: "utf8" },
  )
    .trim()
    .split("\n");
  expect(before).toHaveLength(trackedMembers.length);
  expect(before.some((pkg) => pkg.name === "ovo-mcp")).toBe(true);
  const edges = before.flatMap((pkg) => pkg.edges);
  const distinctInternal = new Set(edges.map((edge) => edge.name));
  expect(edges.length).toBeGreaterThan(0);
  expect(distinctInternal.size).toBeGreaterThan(0);
  const old = before[0]?.version;
  assert.ok(old);
  const next = old.replace(/\d+$/, (patch) => String(Number(patch) + 1));
  const result = bump(cwd);
  assert.equal(result.status, 0, result.stderr);
  expect(metadata(cwd)).toStrictEqual(before.map((pkg) => ({ ...pkg, version: next })));
  const read = (path: string) => readFileSync(join(cwd, path), "utf8");
  expect(JSON.parse(read("packages/ovo/package.json"))).toMatchObject({ version: next });
  const sdkEntry = `"name": "@qntx/ovo",\n      "version": "${old}"`;
  const bunLock = readFileSync(join(control, "bun.lock"), "utf8");
  expect(bunLock).toContain(sdkEntry);
  expect(read("bun.lock")).toBe(bunLock.replace(sdkEntry, sdkEntry.replace(old, next)));
  execFileSync("bun", ["install", "--frozen-lockfile", "--ignore-scripts"], { cwd });
  for (const path of ["Cargo.lock", "fuzz/Cargo.lock"]) {
    expect(read(path)).toBe(
      bumpedLock(
        join(control, path),
        before.map((pkg) => pkg.name),
        old,
        next,
      ),
    );
    execFileSync("cargo", ["tree", "--locked"], { cwd: dirname(join(cwd, path)) });
  }
  execFileSync("bun", ["scripts/check-version.ts"], { cwd });
  const manifest = read("Cargo.toml");
  const pins = manifest.split(`"=${next}"`);
  expect(pins).toHaveLength(1 + distinctInternal.size);
  for (let i = 1; i < pins.length; i += 1) {
    const changed = `${pins.slice(0, i).join(`"=${next}"`)}"=${old}"${pins.slice(i).join(`"=${next}"`)}`;
    writeFileSync(join(cwd, "Cargo.toml"), changed);
    expect(spawnSync("bun", ["scripts/check-version.ts"], { cwd }).status).toBe(1);
  }
  writeFileSync(join(cwd, "Cargo.toml"), manifest);
  const fuzzLock = read("fuzz/Cargo.lock");
  const transitive = `name = "ovo-ext"\nversion = "${next}"`;
  expect(fuzzLock).toContain(transitive);
  writeFileSync(
    join(cwd, "fuzz/Cargo.lock"),
    fuzzLock.replace(transitive, `name = "ovo-ext"\nversion = "${old}"`),
  );
  expect(spawnSync("bun", ["scripts/check-version.ts"], { cwd }).status).toBe(1);
  writeFileSync(join(cwd, "fuzz/Cargo.lock"), fuzzLock);
  for (const path of ["packages/ovo/package.json", "Cargo.lock", "fuzz/Cargo.lock", "bun.lock"]) {
    const current = read(path);
    writeFileSync(join(cwd, path), readFileSync(path));
    expect(spawnSync("bun", ["scripts/check-version.ts"], { cwd }).status).toBe(1);
    writeFileSync(join(cwd, path), current);
  }
});

test.each(
  Object.entries({
    "direct pin": (cwd: string) => {
      const file = join(cwd, "crates/ovo-ai/Cargo.toml");
      writeFileSync(
        file,
        readFileSync(file, "utf8").replace(
          /ovo-testkit += .+/,
          'ovo-testkit = { path = "../ovo-testkit", version = "*" }',
        ),
      );
    },
    "lock refresh": (cwd: string) => writeFileSync(join(cwd, "fuzz/Cargo.lock"), "invalid lock"),
  }),
)("stops before commit on failed %s", { timeout: 120_000 }, (_failure, corrupt) => {
  const cwd = fixture();
  const sdk = join(cwd, "packages/ovo/package.json");
  const original = readFileSync(sdk, "utf8");
  corrupt(cwd);
  expect(bump(cwd).status).toBe(1);
  expect(readFileSync(sdk, "utf8")).not.toBe(original);
});

describe("memberManifestPaths", () => {
  test("expands glob members to subdir manifests and keeps plain members", () => {
    const root = mkdtempSync(join(tmpdir(), "check-version-"));
    try {
      mkdirSync(join(root, "crates/ovo-core"), { recursive: true });
      mkdirSync(join(root, "crates/ovo-rpc"), { recursive: true });
      mkdirSync(join(root, "apps/desktop/src-tauri"), { recursive: true });
      writeFileSync(join(root, "crates/ovo-core/Cargo.toml"), "");
      writeFileSync(join(root, "crates/ovo-rpc/Cargo.toml"), "");
      writeFileSync(join(root, "apps/desktop/src-tauri/Cargo.toml"), "");
      const toml = {
        workspace: {
          members: ["apps/desktop/src-tauri", "crates/*"],
        },
      };
      expect(memberManifestPaths(toml, root)).toStrictEqual([
        "apps/desktop/src-tauri/Cargo.toml",
        "crates/ovo-core/Cargo.toml",
        "crates/ovo-rpc/Cargo.toml",
      ]);
      for (const members of [
        undefined,
        [],
        [42],
        ["crates/*"],
        ["../outside"],
        [root],
        ["crates/../fuzz"],
        ["apps/desktop/src-tauri", "crates/*", "crates/ovo-core"],
      ]) {
        expect(() => memberManifestPaths({ workspace: { members } }, root)).toThrow(
          /workspace member/,
        );
      }
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});
