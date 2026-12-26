import { execFileSync, spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { describe, expect, test } from "vite-plus/test";

import { findings } from "./check-comments.ts";

const bannerChars = ["-", "─", "━", "═", "=", "*", "~", "#"];
const unfinishedWords = ["TODO", "FIXME", "HACK", "XXX"];
const note = `// ${unfinishedWords[0]}`;

describe("check-comments", () => {
  test("reports banners and unfinished work with path and line", () => {
    const bannerLines = bannerChars.map((char) => `// ${char.repeat(4)} section`);
    const unfinishedLines = unfinishedWords.map((word) => `// ${word}: finish this`);
    const source = [
      `const stringLiteral = "${note} inside a string";`,
      `const trailing = 1; ${note} trailing`,
      ...bannerLines,
      ...unfinishedLines,
    ].join("\n");
    const expected = [
      ...bannerLines.map((_, index) => `src/example.ts:${index + 3}: banner comment`),
      ...unfinishedLines.map(
        (_, index) => `src/example.ts:${index + 3 + bannerLines.length}: unfinished-work comment`,
      ),
    ];
    expect(findings("src/example.ts", source)).toStrictEqual(expected);
    expect(findings("src/example.toml", `# ----\n# ${unfinishedWords[1]} later`)).toStrictEqual([
      "src/example.toml:1: banner comment",
      "src/example.toml:2: unfinished-work comment",
    ]);
    const blocks = [
      "/* ---- */",
      `/* ${unfinishedWords[2]} later */`,
      "/***** title */",
      "/* ----*/",
      "/*----*/",
      "/** ---- */",
    ];
    expect(findings("src/example.rs", blocks.join("\n"))).toStrictEqual([
      "src/example.rs:1: banner comment",
      "src/example.rs:2: unfinished-work comment",
      "src/example.rs:3: banner comment",
      "src/example.rs:4: banner comment",
      "src/example.rs:5: banner comment",
      "src/example.rs:6: banner comment",
    ]);
  });

  test("accepts ordinary comments", () => {
    const source = [
      "// this todo is ordinary",
      "// ---",
      'const text = "TODO";',
      'const quoted = "# ----";',
      `const trailing = 1; ${note} trailing`,
      `${note}S are plural`,
      `  #${unfinishedWords[3]} = 1;`,
    ].join("\n");
    expect(findings("src/example.ts", source)).toStrictEqual([]);
    expect(findings("src/example.yml", `${note}: value`)).toStrictEqual([]);
    expect(findings("src/example.rs", "/* --- */\n/* ---*/\n/*---*/")).toStrictEqual([]);
  });

  test("reports Windows line ends with the right line", () => {
    const source = `first\r\n  // ${unfinishedWords[1]} finish this\r\nthird`;
    expect(findings("src/example.ts", source)).toStrictEqual([
      "src/example.ts:2: unfinished-work comment",
    ]);
  });

  test("checks only tracked sources and reports a deleted path verbatim", () => {
    const cwd = mkdtempSync(join(tmpdir(), "check-comments-"));
    const path = "例.ts";
    const check = () =>
      spawnSync("bun", [join(import.meta.dirname, "check-comments.ts")], { cwd, encoding: "utf8" });
    try {
      execFileSync("git", ["init", "-q"], { cwd });
      for (const dir of ["vectors", "3rdparty"]) {
        mkdirSync(join(cwd, dir));
        writeFileSync(join(cwd, dir, "example.ts"), note);
      }
      writeFileSync(join(cwd, "example.gen.ts"), note);
      execFileSync("git", ["add", "-f", "."], { cwd });
      writeFileSync(join(cwd, path), note);
      expect(check().status).toBe(0);
      execFileSync("git", ["add", path], { cwd });
      const flagged = check();
      expect(flagged.status).toBe(1);
      expect(flagged.stderr).toContain(`${path}:1: unfinished-work comment`);
      unlinkSync(join(cwd, path));
      const missing = check();
      expect(missing.status).toBe(1);
      expect(missing.stderr).toContain(`${path}: unreadable`);
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  });
});
