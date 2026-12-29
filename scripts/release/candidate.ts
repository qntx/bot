import { execFileSync } from "node:child_process";
import { readFileSync, statSync } from "node:fs";

import { table, workspaceVersion } from "../check-version.ts";

const repository = "qntx/bot";
const limit = 1024 * 1024;

function text(value: unknown): string {
  if (typeof value !== "string" || !value) {
    throw new TypeError("invalid field");
  }
  return value;
}

function commit(value: unknown): string {
  const sha = text(value);
  if (!/^[0-9a-f]{40}$/.test(sha)) {
    throw new TypeError("invalid commit");
  }
  return sha;
}

function parse(bytes: Uint8Array): unknown {
  return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
}

function pushEvent() {
  const path = text(process.env["GITHUB_EVENT_PATH"]);
  if (statSync(path).size > limit) {
    throw new Error("oversized event");
  }
  const event = table(parse(readFileSync(path)));
  const { created, deleted, forced } = event;
  if (typeof created !== "boolean" || typeof deleted !== "boolean" || typeof forced !== "boolean") {
    throw new TypeError("invalid push");
  }
  return {
    created,
    deleted,
    forced,
    ref: text(event["ref"]),
    repo: text(table(event["repository"])["full_name"]),
    sha: commit(event["after"]),
  };
}

function branch(value: unknown) {
  const { repo, ref } = table(value);
  return { repo: text(table(repo)["full_name"]), ref: text(ref) };
}

function pullRequest(value: unknown) {
  const pr = table(value);
  const merged = pr["merged_at"];
  const { state } = pr;
  if (state !== "closed" && state !== "open") {
    throw new TypeError("invalid pull request state");
  }
  if (merged !== null && new Date(text(merged)).toISOString().replace(".000Z", "Z") !== merged) {
    throw new TypeError("invalid merge time");
  }
  const sha = pr["merge_commit_sha"];
  return {
    head: branch(pr["head"]),
    base: branch(pr["base"]),
    merged: state === "closed" && merged !== null,
    sha: sha === null ? null : commit(sha),
  };
}

async function associatedPulls(sha: string) {
  const response = await fetch(`https://api.github.com/repos/${repository}/commits/${sha}/pulls`, {
    redirect: "error",
    signal: AbortSignal.timeout(10_000),
    headers: { "User-Agent": "ovo-release", "Accept-Encoding": "identity" },
  });
  // A partial page cannot establish uniqueness, even if the first match is valid.
  if (
    response.status !== 200 ||
    response.headers.has("link") ||
    response.headers.has("content-range") ||
    !response.body
  ) {
    await response.body?.cancel();
    throw new Error("incomplete response");
  }
  const bytes = new Uint8Array(limit);
  let length = 0;
  const body: AsyncIterable<Uint8Array> = response.body;
  for await (const chunk of body) {
    if (length + chunk.byteLength > limit) {
      throw new Error("oversized response");
    }
    bytes.set(chunk, length);
    length += chunk.byteLength;
  }
  const expected = response.headers.get("content-length");
  if (expected !== null && expected !== String(length)) {
    throw new Error("truncated response");
  }
  const pulls = parse(bytes.subarray(0, length));
  if (!Array.isArray(pulls)) {
    throw new TypeError("invalid response");
  }
  return pulls.map(pullRequest);
}

async function candidate(): Promise<boolean> {
  if (
    process.env["GITHUB_EVENT_NAME"] !== "push" ||
    process.env["GITHUB_REPOSITORY"] !== repository
  ) {
    return false;
  }
  const version = workspaceVersion();
  if (!/^(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}$/.test(version)) {
    return false;
  }
  const event = pushEvent();
  if (
    !event.created ||
    event.deleted ||
    event.forced ||
    event.repo !== repository ||
    event.ref !== `refs/tags/v${version}`
  ) {
    return false;
  }
  const head = execFileSync("git", ["rev-parse", "HEAD"], {
    encoding: "utf8",
    stdio: "pipe",
  }).trim();
  if (event.sha !== head) {
    return false;
  }
  const pulls = await associatedPulls(event.sha);
  return (
    pulls.filter(
      (pr) =>
        pr.merged &&
        pr.sha === head &&
        pr.base.repo === repository &&
        pr.base.ref === "main" &&
        pr.head.repo === repository &&
        pr.head.ref === `release/v${version}`,
    ).length === 1
  );
}

try {
  if (!(await candidate())) {
    console.error("release rejected");
    process.exitCode = 1;
  }
} catch {
  console.error("release evidence unavailable");
  process.exitCode = 1;
}
