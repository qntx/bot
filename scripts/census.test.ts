import { describe, expect, test } from "vite-plus/test";

import { censusSource, stripRust } from "./census.ts";

describe("stripRust", () => {
  test("blanks line comments and strings but keeps newlines", () => {
    const out = stripRust("// panic!\nlet s = \"panic!\"; // unsafe\nlet c = 'x';");
    expect(out).not.toContain("panic!");
    expect(out.split("\n")).toHaveLength(3);
  });

  test("blanks raw strings and nested block comments", () => {
    const out = stripRust('let s = r#"panic!"#; /* outer /* inner */ unsafe */');
    expect(out).not.toContain("panic!");
    expect(out).not.toContain("unsafe");
  });
});

describe("censusSource", () => {
  test("counts panic macros and unwrap in plain code", () => {
    const report = censusSource(
      "crates/ovo-x/src/lib.rs",
      'fn f() { panic!("x"); let _ = y.unwrap(); let _ = z.expect("e"); unsafe { } }',
      true,
    );
    const kinds = report.map((m) => m.kind);
    expect(kinds).toContain("panic!");
    expect(kinds).toContain(".unwrap()");
    expect(kinds).toContain(".expect(");
    expect(kinds).toContain("unsafe");
  });

  test("ignores #[cfg(test)] inline modules", () => {
    const report = censusSource(
      "crates/ovo-x/src/lib.rs",
      'fn f() {}\n#[cfg(test)]\nmod tests {\n  #[test]\n  fn t() { panic!("x"); }\n}\n',
      true,
    );
    expect(report).toHaveLength(0);
  });

  test("does not match the #[expect(] attribute", () => {
    const report = censusSource(
      "crates/ovo-x/src/lib.rs",
      "#[expect(clippy::x)]\nfn f() {}\n",
      true,
    );
    expect(report).toHaveLength(0);
  });

  test("flags blocking tokens inside async fns in ovo-ai", () => {
    const report = censusSource(
      "crates/ovo-ai/src/x.rs",
      "async fn f() { let _ = fs::read_to_string(p); }",
      true,
    );
    expect(report.map((m) => m.kind)).toContain("blocking fs::");
  });

  test("exempts closures passed to spawn_blocking(", () => {
    const report = censusSource(
      "crates/ovo-ai/src/x.rs",
      "async fn f() { spawn_blocking(move || { let _ = fs::read_to_string(p); }).await; }",
      true,
    );
    expect(report).toHaveLength(0);
  });

  test("does not scan other crates for blocking tokens", () => {
    const report = censusSource(
      "crates/ovo-other/src/x.rs",
      "async fn f() { let _ = fs::read_to_string(p); }",
      false,
    );
    expect(report).toHaveLength(0);
  });

  test("flags a blocking helper fn called from an async block", () => {
    const report = censusSource(
      "crates/ovo-ai/src/x.rs",
      "fn load() { let _ = fs::read_to_string(p); }\nfn read(&self) { Box::pin(async move { let _ = self.load(); }) }",
      true,
    );
    expect(report.map((m) => m.kind)).toContain("blocking-call-in-async");
  });

  test("does not flag the helper call inside a spawn_blocking closure", () => {
    const report = censusSource(
      "crates/ovo-ai/src/x.rs",
      "fn load() { let _ = fs::read_to_string(p); }\nasync fn read(&self) { spawn_blocking(move || self.load()).await; }",
      true,
    );
    expect(report).toHaveLength(0);
  });

  test("does not flag blocking fns only called from sync code", () => {
    const report = censusSource(
      "crates/ovo-ai/src/x.rs",
      "fn load() { let _ = fs::read_to_string(p); }\nfn read(&self) { let _ = self.load(); }",
      true,
    );
    expect(report).toHaveLength(0);
  });
});
