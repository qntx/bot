import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { describe, expect, test } from "vite-plus/test";

import { findings, scanFiles } from "./check-comments.ts";

const bannerChars = ["-", "─", "━", "═", "=", "*", "~", "#"];
const unfinishedWords = ["TODO", "FIXME", "HACK", "XXX"];

describe("check-comments", () => {
  test("reports banners and unfinished work with path and line", () => {
    const bannerLines = bannerChars.map((char) => `// ${char.repeat(4)} section`);
    const unfinishedLines = unfinishedWords.map((word) => `// ${word}: finish this`);
    const source = [
      'const stringLiteral = "// TODO inside a string";',
      "const trailing = 1; // FIXME trailing comments do not start the line",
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
    expect(findings("src/example.toml", "# ----\n# FIXME later")).toStrictEqual([
      "src/example.toml:1: banner comment",
      "src/example.toml:2: unfinished-work comment",
    ]);
    expect(findings("src/example.rs", "/* ----\n/* HACK later")).toStrictEqual([
      "src/example.rs:1: banner comment",
      "src/example.rs:2: unfinished-work comment",
    ]);
  });

  test("accepts ordinary comments", () => {
    const source = [
      "// this todo is ordinary",
      "// ---",
      'const text = "TODO";',
      'const quoted = "# ----";',
      "const trailing = 1; // TODO trailing",
    ].join("\n");
    expect(findings("src/example.ts", source)).toStrictEqual([]);
  });

  test("reports Windows line ends with the right line", () => {
    const source = "first\r\n// FIXME finish this\r\nthird";
    expect(findings("src/example.ts", source)).toStrictEqual([
      "src/example.ts:2: unfinished-work comment",
    ]);
  });

  test("fails a missing tracked file with its path", () => {
    const root = mkdtempSync(join(tmpdir(), "check-comments-"));
    try {
      const missing = join(root, "missing.ts");
      expect(scanFiles([missing], (path) => readFileSync(path, "utf8"))).toStrictEqual([
        `${missing}: unreadable`,
      ]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});
