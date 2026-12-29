import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

import { expect, onTestFinished, test } from "vite-plus/test";

const repo = { full_name: "qntx/bot" };
const other = { full_name: "fork/bot" };
const rejected = { status: 1, stderr: "release rejected\n" };
const unavailable = { status: 1, stderr: "release evidence unavailable\n" };
const accepted = { status: 0, stderr: "" };

function fixture() {
  const cwd = mkdtempSync(join(tmpdir(), "ovo-candidate-"));
  onTestFinished(() => rmSync(cwd, { recursive: true, force: true }));
  const git = (...args: string[]) => execFileSync("git", args, { cwd, encoding: "utf8" }).trim();
  const version = execFileSync(
    "bun",
    [
      "-e",
      'console.log(Bun.TOML.parse(await Bun.file("Cargo.toml").text()).workspace.package.version)',
    ],
    { encoding: "utf8" },
  )
    .trim()
    .replace(/\d+$/, (patch) => String(Number(patch) + 1));
  const manifest = (value: string) =>
    writeFileSync(join(cwd, "Cargo.toml"), `[workspace.package]\nversion = "${value}"\n`);
  manifest(version);
  git("init", "-q");
  git("add", "Cargo.toml");
  git(
    "-c",
    "user.name=Fixture",
    "-c",
    "user.email=fixture@example.invalid",
    "commit",
    "-qm",
    "build: rehearse release",
  );
  const sha = git("rev-parse", "HEAD");
  const event = {
    created: true,
    deleted: false,
    forced: false,
    repository: repo,
    ref: `refs/tags/v${version}`,
    after: sha,
  };
  const pr = {
    head: { repo, ref: `release/v${version}` },
    base: { repo, ref: "main" },
    state: "closed",
    merged_at: "2026-01-01T00:00:00Z",
    merge_commit_sha: sha,
  };
  const env = {
    GITHUB_EVENT_NAME: "push",
    GITHUB_REPOSITORY: repo.full_name,
    GITHUB_EVENT_PATH: join(cwd, "event.json"),
  };
  writeFileSync(
    join(cwd, "intercept.ts"),
    `
    import { appendFileSync } from "node:fs";
    const timeout = AbortSignal.timeout;
    AbortSignal.timeout = ms => { appendFileSync("requests", String(ms)); return timeout(ms); };
    globalThis.fetch = async (url, init) => {
      const request = new Request(url,init);
      appendFileSync("requests", JSON.stringify([request.method,request.url,request.redirect,request.headers.has("authorization"),init.signal instanceof AbortSignal]));
      const reply = await Bun.file("reply.json").json();
      if (reply.offline) throw new Error("private error");
      return new Response(reply.body,reply);
    };
  `,
  );
  function run({
    push = event,
    pulls = [pr],
    environment = {},
    response = {},
  }: {
    push?: unknown;
    pulls?: unknown;
    environment?: Record<string, string>;
    response?: Record<string, unknown>;
  } = {}) {
    writeFileSync(env.GITHUB_EVENT_PATH, typeof push === "string" ? push : JSON.stringify(push));
    writeFileSync(
      join(cwd, "reply.json"),
      JSON.stringify({ body: JSON.stringify(pulls), ...response }),
    );
    writeFileSync(join(cwd, "requests"), "");
    const { status, stdout, stderr } = spawnSync(
      "bun",
      ["--preload", "./intercept.ts", resolve("scripts/release/candidate.ts")],
      { cwd, encoding: "utf8", env: { ...process.env, ...env, ...environment } },
    );
    expect(stdout).toBe("");
    return { status, stderr };
  }
  const requests = () => readFileSync(join(cwd, "requests"), "utf8");
  const once = `10000${JSON.stringify(["GET", `https://api.github.com/repos/qntx/bot/commits/${sha}/pulls`, "error", false, true])}`;
  return { event, pr, manifest, run, requests, once };
}

test("rehearses a merged release tag", () => {
  const { run, requests, once, pr } = fixture();
  expect(run()).toStrictEqual(accepted);
  expect(requests()).toBe(once);
  const atLimit = JSON.stringify([pr]).padEnd(1024 * 1024);
  expect(run({ response: { body: atLimit } })).toStrictEqual(accepted);
  expect(run({ pulls: [pr, pr] })).toStrictEqual(rejected);
  expect(requests()).toBe(once);
  expect(run({ pulls: [pr, { ...pr, head: { ...pr.head, ref: "other" } }] })).toStrictEqual(
    accepted,
  );
});

test("refuses an unrelated push", { timeout: 30000 }, () => {
  const { event, pr, manifest, run, requests } = fixture();
  const flags = [false, true];
  const combinations = flags.flatMap((created) =>
    flags.flatMap((deleted) => flags.map((forced) => ({ created, deleted, forced }))),
  );
  expect(combinations.map((change) => run({ push: { ...event, ...change } }))).toStrictEqual([
    rejected,
    rejected,
    rejected,
    rejected,
    accepted,
    rejected,
    rejected,
    rejected,
  ]);
  for (const environment of [
    { GITHUB_EVENT_NAME: "workflow_dispatch" },
    { GITHUB_REPOSITORY: other.full_name },
  ]) {
    expect(run({ environment })).toStrictEqual(rejected);
    expect(requests()).toBe("");
  }
  const different = "b".repeat(40);
  for (const change of [
    { repository: other },
    { ref: "refs/heads/main" },
    { ref: `${event.ref}-rc` },
    { after: different },
  ]) {
    expect(run({ push: { ...event, ...change } })).toStrictEqual(rejected);
    expect(requests()).toBe("");
  }
  for (const change of [
    { merged_at: null },
    { state: "open" },
    { merge_commit_sha: different },
    { head: { ...pr.head, repo: other } },
    { base: { ...pr.base, repo: other } },
    { head: { ...pr.head, ref: "main" } },
    { base: { ...pr.base, ref: "other" } },
  ]) {
    expect(run({ pulls: [{ ...pr, ...change }] })).toStrictEqual(rejected);
  }
  expect(run({ pulls: [] })).toStrictEqual(rejected);
  for (const value of ["01.2.3", "1.02.3", "1.2.03", "1.2.3-rc", "1.2.3+meta"]) {
    manifest(value);
    expect(
      run({
        push: { ...event, ref: `refs/tags/v${value}` },
        pulls: [{ ...pr, head: { ...pr.head, ref: `release/v${value}` } }],
      }),
    ).toStrictEqual(rejected);
    expect(requests()).toBe("");
  }
});

test("fails closed on unavailable or incomplete evidence", { timeout: 30000 }, () => {
  const { event, pr, run, requests, once } = fixture();
  for (const push of [
    "private data",
    { ...event, created: 1 },
    { ...event, after: "../private" },
    JSON.stringify(event).padEnd(1024 * 1024 + 1),
  ]) {
    expect(run({ push })).toStrictEqual(unavailable);
    expect(requests()).toBe("");
  }
  expect(run({ environment: { GITHUB_EVENT_PATH: "missing" } })).toStrictEqual(unavailable);
  for (const pulls of [
    {},
    [pr, null],
    [pr, { ...pr, head: null }],
    [{ ...pr, merged_at: "not a date" }],
    [{ ...pr, merged_at: "2026-02-31T00:00:00Z" }],
    [{ ...pr, state: false }],
    [{ ...pr, merge_commit_sha: "truncated" }],
  ]) {
    expect(run({ pulls })).toStrictEqual(unavailable);
  }
  for (const response of [
    { offline: true },
    { status: 403 },
    { status: 302 },
    { status: 206 },
    { headers: { "Content-Length": "5000" } },
    { headers: { "Content-Range": "bytes 0-99/200" } },
    { headers: { Link: '<https://example.invalid>; rel="next"' } },
    { body: "[private" },
    { body: JSON.stringify([pr]).padEnd(1024 * 1024 + 1) },
  ]) {
    expect(run({ response })).toStrictEqual(unavailable);
    expect(requests()).toBe(once);
  }
});
