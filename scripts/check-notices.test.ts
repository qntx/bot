import { execFileSync, spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import { expect, onTestFinished, test } from "vite-plus/test";

const ports = "scripts/ports.tsv";
const notices = "THIRD_PARTY.md";
const source = "crates/ovo-ai/src/lib.rs";
const rows = [
  `${source}\tpackages/ai/src/types.ts`,
  `${source}\tpackages/ai/src/utils/hash.ts`,
  "scripts/example.ts\tpackages/agent/src/agent.ts",
];
const headers = [
  "// Ported from earendil-works/pi packages/ai/src/types.ts (MIT).",
  "// Ported from earendil-works/pi packages/ai/src/utils/hash.ts (MIT).",
];
const mapping = `${rows.join("\n")}\n`;
const body = "pub fn example() {}\n";
const index = "docs/index.mdx";
const meta = "docs/meta.json";
const architecture = "docs/architecture.mdx";
const readme = "crates/ovo-ai/README.md";
const manifest = "crates/ovo-ai/Cargo.toml";
const sdk = "packages/ovo/README.md";

function fixture() {
  const cwd = mkdtempSync(join(tmpdir(), "check-notices-"));
  onTestFinished(() => rmSync(cwd, { recursive: true, force: true }));
  const files = new Map([
    [ports, mapping],
    [source, `${headers.join("\n")}\n${body}`],
    ["scripts/example.ts", "// Ported from earendil-works/pi packages/agent/src/agent.ts (MIT).\n"],
    ["scripts/independent.ts", "export {};\n"],
    ["Cargo.toml", '[workspace]\nmembers = ["crates/ovo-ai", "crates/ovo-testkit"]\n'],
    [manifest, '[package]\nname = "ovo-ai"\nversion = "1.0.0"\nreadme = "README.md"\n'],
    [readme, "First request"],
    [
      "crates/ovo-testkit/Cargo.toml",
      '[package]\nname = "ovo-testkit"\nversion = "1.0.0"\npublish = false\n',
    ],
    ["crates/ovo-testkit/src/lib.rs", body],
  ]);
  for (const path of [
    notices,
    sdk,
    meta,
    index,
    architecture,
    "docs/cli.mdx",
    "docs/development.mdx",
  ]) {
    files.set(path, readFileSync(join(import.meta.dirname, "..", path), "utf8"));
  }
  for (const [path, text] of files) {
    mkdirSync(join(cwd, dirname(path)), { recursive: true });
    writeFileSync(join(cwd, path), text);
  }
  execFileSync("git", ["init", "-q"], { cwd });
  execFileSync("git", ["add", "-f", "."], { cwd });
  writeFileSync(join(cwd, "scripts/untracked.ts"), Buffer.from([0xff]));
  const run = () =>
    spawnSync("bun", [join(import.meta.dirname, "check-notices.ts")], { cwd, encoding: "utf8" });
  const read = (path: string) => readFileSync(join(cwd, path), "utf8");
  function reject(path: string, mutation: string | Buffer | null, blamed = path) {
    const target = join(cwd, path);
    const original = readFileSync(target);
    if (mutation === null) {
      unlinkSync(target);
    } else {
      writeFileSync(target, mutation);
    }
    const result = run();
    expect(result.status).toBe(1);
    expect(result.stdout).toBe("");
    expect(result.stderr).toContain(`check-notices: ${blamed}: `);
    expect(result.stderr).not.toContain("PRIVATE_INPUT");
    if (mutation !== null) {
      expect(readFileSync(target)).toStrictEqual(Buffer.from(mutation));
    }
    writeFileSync(target, original);
  }
  return { cwd, read, reject, run };
}

test("matches ports in both directions", { timeout: 60_000 }, () => {
  const { read, reject, run } = fixture();
  expect(run()).toMatchObject({ status: 0, stderr: "" });
  for (const [i, row] of rows.entries()) {
    reject(ports, mapping.replace(`${row}\n`, ""), row.split("\t")[0]);
    reject(ports, `${rows.toSpliced(i, 0, row).join("\n")}\n`);
  }
  for (const [i, header] of headers.entries()) {
    reject(source, read(source).replace(`${header}\n`, ""));
    reject(source, `${headers.toSpliced(i, 0, header).join("\n")}\n${body}`);
  }
  reject(source, `${headers.toReversed().join("\n")}\n${body}`);
  reject(source, `${body}${read(source)}`);
  reject(source, read(source).replace("(MIT)", "(PRIVATE_INPUT)"));
  for (const prefix of [body, "\uFEFF", "\t"]) {
    reject("scripts/independent.ts", `${prefix}${headers[0]}\n`);
  }
  reject(source, Buffer.concat([Buffer.from(read(source)), Buffer.from([0xff])]));
  reject(ports, Buffer.from([0xff]));
  reject(source, null);
  reject(ports, `${rows.toReversed().join("\n")}\n`);
  reject(ports, mapping.replace("\t", " "));
  reject(ports, mapping.replace("\t", "\tPRIVATE_INPUT\t"));
  reject(ports, mapping.replace("scripts/example.ts", "scripts/untracked.ts"));
  for (const prefix of ["/", "../", "C:/", "dir/../", "dir\\"]) {
    reject(ports, `${prefix}${mapping}`);
    reject(ports, mapping.replace("\t", `\t${prefix}`));
  }
});

test("preserves original licenses", { timeout: 60_000 }, () => {
  const { read, reject, run } = fixture();
  expect(run()).toMatchObject({ status: 0, stderr: "" });
  const text = read(notices);
  const blocks = [...text.matchAll(/^```text\n([\s\S]*?)^```$/gm)];
  expect(blocks).toHaveLength(7);
  for (const [block] of blocks) {
    reject(notices, text.replace(block, block.replace(/^.*warrant.*$/im, "")));
  }
  reject(notices, `${text}\n${blocks[0]?.[0]}\n`);
  reject(notices, "");
  reject(notices, Buffer.concat([Buffer.from(text), Buffer.from([0xff])]));
});

test("finds every public entry", { timeout: 60_000 }, () => {
  const { cwd, read, reject, run } = fixture();
  expect(run()).toMatchObject({ status: 0, stderr: "" });
  for (const path of ["docs/cli.mdx", "docs/development.mdx", architecture, sdk, notices]) {
    const target = path.replace(/^docs\//, "./");
    reject(index, read(index).replace(target, "missing"));
    reject(path, null);
  }
  reject(index, `\`\`\`text\n${read(index)}\n\`\`\`\n`);
  reject(meta, read(meta).replace('"cli"', '"missing"'));
  reject(meta, read(meta).replace('"cli"', '"cli", "missing"'), "docs/missing.mdx");
  reject(meta, '{"pages":["index",1]}');
  reject(meta, "PRIVATE_INPUT");
  reject(architecture, read(architecture).replaceAll("ovo-testkit", "other"));
  reject(readme, null);
  reject(readme, " \n");
  reject(readme, Buffer.from([0xff]));
  reject(manifest, read(manifest).replace('readme = "README.md"', ""));
  reject(manifest, read(manifest).replace("README.md", "../../THIRD_PARTY.md"));
  const privateManifest = "crates/ovo-testkit/Cargo.toml";
  execFileSync("git", ["rm", "--cached", "-q", privateManifest], { cwd });
  expect(run()).toMatchObject({
    status: 1,
    stderr: `check-notices: ${privateManifest}: not tracked\n`,
  });
});
