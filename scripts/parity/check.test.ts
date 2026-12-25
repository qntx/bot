import { describe, expect, test } from "vite-plus/test";

import { checkParity, checkUpstreamTests } from "./check.ts";
import type { ParityFs } from "./check.ts";

function fsWith(files: Record<string, string>): ParityFs {
  return {
    fileExists: (path) => path in files,
    fileText: (path) => files[path],
  };
}

function fsWithDirs(files: Record<string, string>, listings: Record<string, string[]>): ParityFs {
  return {
    ...fsWith(files),
    listFiles: (dir) => listings[dir] ?? [],
  };
}

const CAPABILITY = {
  id: "AI-JSON-JS",
  audit: { round: 1, status: "proven", issues: [] },
  upstream: ["packages/coding-agent/src/core/session-manager.ts"],
  vectors: ["vectors/ai/js-json.json"],
  rust: ["crates/ovo-ai/tests/it/json.rs"],
  classes: ["lone-surrogates", "input-limits"],
};

const VECTOR_PATH = "vectors/ai/js-json.json";

const FILES: Record<string, string> = {
  ".node-version": "26.13.0\n",
  [VECTOR_PATH]: JSON.stringify({
    generator: { script: "scripts/parity/generate-js-json.ts", node: "v26.13.0" },
    cases: [{ name: "x", input: "1", expected: "1" }],
  }),
  "scripts/parity/generate-js-json.ts": `write("${VECTOR_PATH}", cases);`,
  "vectors/upstream/tests.json": JSON.stringify({
    generator: { script: "scripts/parity/list-upstream-tests.ts", node: "v26.13.0" },
    commit: "abc",
    files: {},
  }),
  "scripts/parity/list-upstream-tests.ts": 'const TARGET = "vectors/upstream/tests.json";',
  "crates/ovo-ai/tests/it/json.rs": `/// parity: AI-JSON-JS\n#[test] fn t() { vector_cases("${VECTOR_PATH}"); }`,
  "3rdparty/pi/packages/coding-agent/src/core/session-manager.ts": "export {}",
};

function parity(overrides: Record<string, unknown> = {}) {
  return {
    classes: { "lone-surrogates": "a", "input-limits": "b" },
    capabilities: [CAPABILITY],
    ...overrides,
  };
}

describe("checkParity", () => {
  test("accepts a valid parity.json", () => {
    expect(checkParity(parity(), fsWith(FILES))).toStrictEqual([]);
  });

  test.each(["missing", "divergent", "partial"])("accepts a tracked %s gap", (status) => {
    const audit = { round: 1, status, issues: [215, 241] };
    expect(
      checkParity(parity({ capabilities: [{ ...CAPABILITY, audit }] }), fsWith(FILES)),
    ).toStrictEqual([]);
  });

  test.each([
    undefined,
    { round: 0, status: "proven", issues: [] },
    { round: 1, status: "passed", issues: [215] },
    { round: 1, status: "proven", issues: [215] },
    { round: 1, status: "partial", issues: [] },
    { round: 1, status: "partial", issues: [215, 215] },
    { round: 1, status: "missing", issues: ["215"] },
    { round: 1, status: "divergent", issues: [0] },
    { round: 1, status: "proven" },
  ])("rejects an invalid audit %j", (audit) => {
    expect(
      checkParity(parity({ capabilities: [{ ...CAPABILITY, audit }] }), fsWith(FILES)),
    ).toStrictEqual([expect.stringContaining("AI-JSON-JS: audit")]);
  });

  test("rejects bad and duplicate ids", () => {
    const bad = { ...CAPABILITY, id: "ai-json-js" };
    expect(checkParity(parity({ capabilities: [bad] }), fsWith(FILES))).toStrictEqual([
      expect.stringContaining("ai-json-js: id must match"),
      expect.stringContaining('ai-json-js: rust file lacks "parity: ai-json-js" marker'),
    ]);
    const dup = { capabilities: [CAPABILITY, CAPABILITY] };
    expect(checkParity(parity(dup), fsWith(FILES))).toStrictEqual([
      expect.stringContaining("duplicate capability id"),
    ]);
  });

  test("rejects a missing vector file", () => {
    const files = { ...FILES };
    delete files["vectors/ai/js-json.json"];
    expect(checkParity(parity(), fsWith(files))).toStrictEqual([
      "AI-JSON-JS: vector file missing: vectors/ai/js-json.json",
    ]);
  });

  test("rejects a longer marker sharing the id as a prefix", () => {
    const files = {
      ...FILES,
      "crates/ovo-ai/tests/it/json.rs": `/// parity: AI-JSON-JS-STREAM\n#[test] fn t() { vector_cases("${VECTOR_PATH}"); }`,
    };
    const errors = checkParity(parity(), fsWith(files));
    expect(errors).toStrictEqual([
      'AI-JSON-JS: rust file lacks "parity: AI-JSON-JS" marker: crates/ovo-ai/tests/it/json.rs',
    ]);
  });

  test("accepts an exact marker next to a longer one", () => {
    const files = {
      ...FILES,
      "crates/ovo-ai/tests/it/json.rs": `/// parity: AI-JSON-JS-STREAM\n/// parity: AI-JSON-JS\n#[test] fn t() { vector_cases("${VECTOR_PATH}"); }`,
    };
    expect(checkParity(parity(), fsWith(files))).toStrictEqual([]);
  });

  test("rejects a missing rust file and a missing parity marker", () => {
    const files = { ...FILES };
    delete files["crates/ovo-ai/tests/it/json.rs"];
    expect(checkParity(parity(), fsWith(files))).toStrictEqual([
      "AI-JSON-JS: rust file missing: crates/ovo-ai/tests/it/json.rs",
      "AI-JSON-JS: vector vectors/ai/js-json.json is not loaded through vector()/vector_cases() in any rust file",
    ]);
    const noMarker = {
      ...FILES,
      "crates/ovo-ai/tests/it/json.rs": `// no marker here\nvector_cases("${VECTOR_PATH}");`,
    };
    expect(checkParity(parity(), fsWith(noMarker))).toStrictEqual([
      'AI-JSON-JS: rust file lacks "parity: AI-JSON-JS" marker: crates/ovo-ai/tests/it/json.rs',
    ]);
  });

  test("rejects undefined capability classes and unused defined classes", () => {
    const bad = { ...CAPABILITY, classes: [...CAPABILITY.classes, "bogus"] };
    const errors = checkParity(parity({ capabilities: [bad] }), fsWith(FILES));
    expect(errors).toStrictEqual([
      'AI-JSON-JS: class "bogus" is not defined in parity.json classes',
    ]);

    const definedOnly = parity({
      classes: { "lone-surrogates": "a", "input-limits": "b", extra: "c" },
    });
    expect(checkParity(definedOnly, fsWith(FILES))).toStrictEqual([
      'class "extra" is defined but never used',
    ]);
  });

  test("rejects vector case classes outside the capability classes", () => {
    const files = {
      ...FILES,
      "vectors/ai/js-json.json": JSON.stringify({
        generator: { script: "scripts/parity/generate-js-json.ts", node: "v26.13.0" },
        cases: [{ name: "x", input: "1", expected: "1", classes: ["unordered-paths"] }],
      }),
    };
    expect(checkParity(parity(), fsWith(files))).toStrictEqual([
      'AI-JSON-JS: vector vectors/ai/js-json.json case uses undeclared class "unordered-paths"',
    ]);
  });

  test("--upstream checks upstream paths", () => {
    const files = { ...FILES };
    delete files["3rdparty/pi/packages/coding-agent/src/core/session-manager.ts"];
    expect(checkParity(parity(), fsWith(files))).toStrictEqual([]);
    expect(checkParity(parity(), fsWith(files), true)).toStrictEqual([
      "AI-JSON-JS: upstream file missing: packages/coding-agent/src/core/session-manager.ts",
    ]);
  });
});

describe("checkUpstreamTests", () => {
  const inventory = {
    commit: "abc",
    files: {
      "packages/ai/test/a.test.ts": [],
      "packages/agent/test/b.test.ts": [],
      "packages/agent/test/c.test.ts": [],
    },
  };
  const owned = (upstreamTests: Record<string, unknown>) => ({
    upstream: { commit: "abc" },
    capabilities: [CAPABILITY],
    upstreamTests,
  });

  test("accepts file and directory owners", () => {
    const owners = {
      "packages/ai/test/a.test.ts": ["AI-JSON-JS"],
      "packages/agent/test/": { milestone: "M2" },
    };
    expect(checkUpstreamTests(owned(owners), inventory)).toStrictEqual([]);
  });

  test("rejects unowned files, stale entries and a commit mismatch", () => {
    const owners = { "packages/ai/test/gone.test.ts": { e2e: "live" } };
    expect(
      checkUpstreamTests({ ...owned(owners), upstream: { commit: "def" } }, inventory),
    ).toStrictEqual([
      "upstream test inventory is of abc, parity.json pins def",
      "upstream test packages/ai/test/a.test.ts has no owner in parity.json upstreamTests",
      "upstream test packages/agent/test/b.test.ts has no owner in parity.json upstreamTests",
      "upstream test packages/agent/test/c.test.ts has no owner in parity.json upstreamTests",
      "upstreamTests entry packages/ai/test/gone.test.ts owns no listed upstream test",
    ]);
  });

  test("accepts exact owners introduced by a capability upstream package", () => {
    const versioned = { ...CAPABILITY, upstreamPackage: "@earendil-works/pi-coding-agent@1.7.0" };
    const owners = { "packages/coding-agent/test/new.test.ts": ["AI-JSON-JS"] };
    const parity = {
      upstream: { commit: "abc", package: "pi", version: "1.5.2" },
      capabilities: [versioned],
      upstreamTests: {
        "packages/ai/test/a.test.ts": ["AI-JSON-JS"],
        "packages/agent/test/": { milestone: "M2" },
        ...owners,
      },
    };
    expect(checkUpstreamTests(parity, inventory)).toStrictEqual([]);
  });

  test("rejects invalid owners", () => {
    const owners = {
      "packages/ai/test/a.test.ts": ["AI-NOPE"],
      "packages/agent/test/b.test.ts": { milestone: "later" },
      "packages/agent/test/c.test.ts": { excluded: "why", milestone: "M2" },
    };
    expect(checkUpstreamTests(owned(owners), inventory)).toStrictEqual([
      "upstreamTests entry packages/ai/test/a.test.ts names capabilities not in parity.json: AI-NOPE",
      'upstreamTests entry packages/agent/test/b.test.ts needs "e2e", "excluded" or a "milestone" like "M5"',
      "upstreamTests entry packages/agent/test/c.test.ts takes no other fields",
    ]);
  });
});

describe("checkParity vector cross-checks", () => {
  test("rejects a vector without the generator header", () => {
    const files = {
      ...FILES,
      [VECTOR_PATH]: JSON.stringify({ cases: [{ name: "x", input: null, expected: null }] }),
    };
    expect(checkParity(parity(), fsWith(files))).toContain(
      "AI-JSON-JS: vector vectors/ai/js-json.json lacks the generator header",
    );
  });

  test("rejects a missing generator script file", () => {
    const files = { ...FILES };
    delete files["scripts/parity/generate-js-json.ts"];
    expect(checkParity(parity(), fsWith(files))).toContain(
      "AI-JSON-JS: vector vectors/ai/js-json.json generator script missing: scripts/parity/generate-js-json.ts",
    );
  });

  test("accepts a config vector written through writeVectors", () => {
    const path = "vectors/config/settings.json";
    const files = {
      ...FILES,
      [path]: JSON.stringify({
        generator: { script: "scripts/parity/generate-config.ts", node: "v26.13.0" },
        cases: [{ name: "x", input: {}, expected: {} }],
      }),
      "scripts/parity/generate-config.ts": 'writeVectors("settings.json", format, cases);',
      "crates/ovo-ai/tests/it/json.rs": `/// parity: AI-JSON-JS\n#[test] fn t() { vector_cases("${path}"); }`,
    };
    const capability = { ...CAPABILITY, vectors: [path] };
    expect(checkParity(parity({ capabilities: [capability] }), fsWith(files))).toStrictEqual([]);
  });

  test("rejects a generator script that does not mention the vector path", () => {
    const files = {
      ...FILES,
      "scripts/parity/generate-js-json.ts": 'write("somewhere/else.json", cases);',
    };
    expect(checkParity(parity(), fsWith(files))).toContain(
      "AI-JSON-JS: vector vectors/ai/js-json.json generator script does not mention the vector path: scripts/parity/generate-js-json.ts",
    );
  });

  test("rejects a generator node version mismatch", () => {
    const files = {
      ...FILES,
      [VECTOR_PATH]: JSON.stringify({
        generator: { script: "scripts/parity/generate-js-json.ts", node: "v22.0.0" },
        cases: [{ name: "x", input: null, expected: null }],
      }),
    };
    expect(checkParity(parity(), fsWith(files))).toContain(
      "AI-JSON-JS: vector vectors/ai/js-json.json generator node v22.0.0 does not match .node-version (v26.13.0)",
    );
  });

  test("rejects a vector without a cases array", () => {
    const files = {
      ...FILES,
      [VECTOR_PATH]: JSON.stringify({
        generator: { script: "scripts/parity/generate-js-json.ts", node: "v26.13.0" },
      }),
    };
    expect(checkParity(parity(), fsWith(files))).toContain(
      "AI-JSON-JS: vector vectors/ai/js-json.json lacks a cases array",
    );
  });

  test("rejects a vector with an empty cases array", () => {
    const files = {
      ...FILES,
      [VECTOR_PATH]: JSON.stringify({
        generator: { script: "scripts/parity/generate-js-json.ts", node: "v26.13.0" },
        cases: [],
      }),
    };
    expect(checkParity(parity(), fsWith(files))).toContain(
      "AI-JSON-JS: vector vectors/ai/js-json.json has an empty cases array",
    );
  });

  test("rejects a vector loader defined outside ovo-testkit's support module", () => {
    const fs = fsWithDirs(
      {
        ...FILES,
        "crates/ovo-agent/tests/it/support/replay.rs":
          'pub fn vector(path: &str) -> Value { read(path).unwrap_or_default() }\nfn t() { read("vectors/x.json"); }',
        "crates/ovo-testkit/src/support.rs":
          "pub fn vector(path: &str) -> Value { load(path) }\npub fn vector_cases(path: &str) {}",
      },
      {
        crates: [
          "crates/ovo-agent/tests/it/support/replay.rs",
          "crates/ovo-testkit/src/support.rs",
        ],
      },
    );
    expect(checkParity(parity(), fs)).toStrictEqual([
      "crates/ovo-agent/tests/it/support/replay.rs: defines its own vector loader; load vectors through ovo_testkit::support",
      "crates/ovo-agent/tests/it/support/replay.rs: mentions vectors/ outside vector()/vector_cases() helper calls",
    ]);
  });

  test("rejects a bare-array vector", () => {
    const files = { ...FILES, [VECTOR_PATH]: JSON.stringify([]) };
    expect(checkParity(parity(), fsWith(files))).toContain(
      "AI-JSON-JS: vector vectors/ai/js-json.json is not an object with a generator header",
    );
  });

  test("rejects a vector not loaded through the helper in any rust file", () => {
    const files = {
      ...FILES,
      "crates/ovo-ai/tests/it/json.rs": "/// parity: AI-JSON-JS\n#[test] fn t() {}",
    };
    expect(checkParity(parity(), fsWith(files))).toContain(
      "AI-JSON-JS: vector vectors/ai/js-json.json is not loaded through vector()/vector_cases() in any rust file",
    );
  });

  test("accepts vector() as well as vector_cases()", () => {
    const files = {
      ...FILES,
      "crates/ovo-ai/tests/it/json.rs": `/// parity: AI-JSON-JS\n#[test] fn t() { vector("${VECTOR_PATH}"); }`,
    };
    expect(checkParity(parity(), fsWith(files))).toStrictEqual([]);
  });

  test("rejects vectors/ mentions outside helper calls", () => {
    const files = {
      ...FILES,
      "crates/ovo-ai/tests/it/json.rs": `/// parity: AI-JSON-JS\n#[test] fn t() { vector_cases("${VECTOR_PATH}"); read("vectors/ai/other.json"); }`,
    };
    expect(checkParity(parity(), fsWith(files))).toContain(
      "crates/ovo-ai/tests/it/json.rs: mentions vectors/ outside vector()/vector_cases() helper calls",
    );
  });

  test("rejects a helper-loaded path no capability lists for that file", () => {
    const files = {
      ...FILES,
      "crates/ovo-ai/tests/it/json.rs": `/// parity: AI-JSON-JS\n#[test] fn t() { vector_cases("vectors/ai/unlisted.json"); }`,
    };
    expect(checkParity(parity(), fsWith(files))).toContain(
      "crates/ovo-ai/tests/it/json.rs: loads vectors/ai/unlisted.json but no capability covering this file lists that vector",
    );
  });

  test("rejects orphan vector files", () => {
    const fs: ParityFs = {
      ...fsWith(FILES),
      listFiles: () => ["vectors/README.md", "vectors/ai/js-json.json", "vectors/ai/stray.json"],
    };
    expect(checkParity(parity(), fs)).toStrictEqual([
      "orphan vector file not listed by any capability: vectors/ai/stray.json",
    ]);
  });

  test("scans every crate's src and tests for vector reads", () => {
    const fs = fsWithDirs(
      {
        ...FILES,
        "crates/ovo-testkit/src/helper.rs": 'fn t() { vector_cases("vectors/ai/js-json.json"); }',
      },
      { crates: ["crates/ovo-testkit/src/helper.rs"] },
    );
    // the ovo-testkit src file loads the vector behind no capability's back
    expect(checkParity(parity(), fs)).toContain(
      "crates/ovo-testkit/src/helper.rs: loads vectors/ai/js-json.json but no capability covering this file lists that vector",
    );
  });

  test("rejects a vector mention in a crate src file outside helper calls", () => {
    const fs = fsWithDirs(
      {
        ...FILES,
        "crates/ovo-testkit/src/sneaky.rs": 'fn x() { read("vectors/ai/js-json.json"); }',
      },
      { crates: ["crates/ovo-testkit/src/sneaky.rs"] },
    );
    expect(checkParity(parity(), fs)).toContain(
      "crates/ovo-testkit/src/sneaky.rs: mentions vectors/ outside vector()/vector_cases() helper calls",
    );
  });

  test("validates the upstream inventory header although unlisted", () => {
    const files = {
      ...FILES,
      "vectors/upstream/tests.json": JSON.stringify({ commit: "abc", files: {} }),
    };
    expect(checkParity(parity(), fsWith(files))).toContain(
      "UPSTREAM-TESTS: vector vectors/upstream/tests.json lacks the generator header",
    );
  });

  test("rejects a missing upstream inventory", () => {
    const files = { ...FILES };
    delete files["vectors/upstream/tests.json"];
    expect(checkParity(parity(), fsWith(files))).toContain(
      "vector file missing: vectors/upstream/tests.json",
    );
  });

  test("accepts the upstream inventory as a non-orphan", () => {
    const fs: ParityFs = {
      ...fsWith(FILES),
      listFiles: () => [
        "vectors/README.md",
        "vectors/ai/js-json.json",
        "vectors/upstream/tests.json",
      ],
    };
    expect(checkParity(parity(), fs)).toStrictEqual([]);
  });
});

describe("checkParity upstreamPackage", () => {
  const SESSION_CAPABILITY = {
    id: "SESSION-MANAGER",
    audit: CAPABILITY.audit,
    upstream: ["packages/coding-agent/src/core/session-manager.ts"],
    vectors: ["vectors/session/manager.json"],
    rust: ["crates/ovo-session/tests/it/manager_vectors.rs"],
    classes: [],
    upstreamPackage: "@earendil-works/pi-coding-agent@1.7.0",
  };
  const SESSION_FILES: Record<string, string> = {
    ".node-version": "26.13.0\n",
    "vectors/session/manager.json": JSON.stringify({
      generator: {
        script: "scripts/parity/generate-session.ts",
        node: "v26.13.0",
        upstream: "@earendil-works/pi-coding-agent@1.7.0",
      },
      cases: [{ name: "x", input: null, expected: null }],
    }),
    "scripts/parity/generate-session.ts": 'write("vectors/session/manager.json", cases);',
    "vectors/upstream/tests.json": JSON.stringify({
      generator: { script: "scripts/parity/list-upstream-tests.ts", node: "v26.13.0" },
      commit: "abc",
      files: {},
    }),
    "scripts/parity/list-upstream-tests.ts": 'const TARGET = "vectors/upstream/tests.json";',
    "crates/ovo-session/tests/it/manager_vectors.rs":
      '/// parity: SESSION-MANAGER\n#[test] fn t() { vector_cases("vectors/session/manager.json"); }',
    "package.json": JSON.stringify({
      devDependencies: { "pi-coding-agent-1.7.0": "npm:@earendil-works/pi-coding-agent@1.7.0" },
    }),
  };
  const sessionParity = (capability: Record<string, unknown> = SESSION_CAPABILITY) => ({
    upstream: { package: "@earendil-works/pi-coding-agent", version: "1.5.2", commit: "abc" },
    classes: {},
    capabilities: [capability],
  });

  test("accepts a pinned upstreamPackage", () => {
    expect(checkParity(sessionParity(), fsWith(SESSION_FILES))).toStrictEqual([]);
  });

  test("accepts a pin by direct key and version", () => {
    const files = {
      ...SESSION_FILES,
      "package.json": JSON.stringify({
        devDependencies: { "@earendil-works/pi-coding-agent": "1.7.0" },
      }),
    };
    expect(checkParity(sessionParity(), fsWith(files))).toStrictEqual([]);
  });

  test("rejects a malformed upstreamPackage", () => {
    const bad = { ...SESSION_CAPABILITY, upstreamPackage: "pi-coding-agent@1.7" };
    expect(checkParity(sessionParity(bad), fsWith(SESSION_FILES))).toStrictEqual([
      expect.stringContaining('upstreamPackage "pi-coding-agent@1.7" must match'),
      expect.stringContaining("is not pinned in package.json devDependencies"),
      expect.stringContaining("does not equal upstreamPackage"),
    ]);
  });

  test("rejects an upstreamPackage missing from devDependencies", () => {
    const files = { ...SESSION_FILES, "package.json": JSON.stringify({ devDependencies: {} }) };
    expect(checkParity(sessionParity(), fsWith(files))).toStrictEqual([
      expect.stringContaining("is not pinned in package.json devDependencies"),
    ]);
  });

  test("rejects a vector whose generator upstream differs from upstreamPackage", () => {
    const files = {
      ...SESSION_FILES,
      "vectors/session/manager.json": JSON.stringify({
        generator: {
          script: "scripts/parity/generate-session.ts",
          node: "v26.13.0",
          upstream: "@earendil-works/pi-coding-agent@1.8.0",
        },
        cases: [{ name: "x", input: null, expected: null }],
      }),
    };
    expect(checkParity(sessionParity(), fsWith(files))).toStrictEqual([
      expect.stringContaining("does not equal upstreamPackage"),
    ]);
  });

  test("rejects a stray generator upstream without a capability pin", () => {
    const { upstreamPackage: _, ...noPin } = SESSION_CAPABILITY;
    const errors = checkParity(sessionParity(noPin), fsWith(SESSION_FILES));
    expect(errors).toStrictEqual([expect.stringContaining("does not name the pinned version")]);
  });
});
