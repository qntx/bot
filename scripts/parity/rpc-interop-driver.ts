/// <reference types="node" />
/* oxlint-disable no-await-in-loop -- RPC commands and teardown run strictly sequentially */
/* oxlint-disable no-restricted-types -- RPC JSON payloads use null for absent values */
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import type { ChildProcessByStdio } from "node:child_process";
import { once } from "node:events";
import { chmodSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { Readable, Writable } from "node:stream";
import type { Readable as ReadableStreamNode, Writable as WritableStreamNode } from "node:stream";

import type { ImageContent } from "@earendil-works/pi-ai";
import { RpcClient, SessionManager } from "@earendil-works/pi-coding-agent";

import { OvoRpcClient } from "../../packages/ovo/src/index.ts";

const T0 = 1_767_323_045_678;

const ALL_33_COMMANDS = [
  "prompt",
  "steer",
  "follow_up",
  "abort",
  "clear_queue",
  "new_session",
  "get_state",
  "set_model",
  "cycle_model",
  "get_available_models",
  "set_thinking_level",
  "cycle_thinking_level",
  "get_available_thinking_levels",
  "set_steering_mode",
  "set_follow_up_mode",
  "compact",
  "set_auto_compaction",
  "set_auto_retry",
  "abort_retry",
  "bash",
  "abort_bash",
  "get_session_stats",
  "export_html",
  "switch_session",
  "fork",
  "clone",
  "get_fork_messages",
  "get_entries",
  "get_tree",
  "get_last_assistant_text",
  "set_session_name",
  "get_messages",
  "get_commands",
] as const;

type ClientLike = {
  getState: () => Promise<{
    sessionId: string;
    sessionFile?: string | null | undefined;
    sessionName?: string | null | undefined;
    thinkingLevel: string;
    steeringMode: string;
    followUpMode: string;
    autoCompactionEnabled: boolean;
    messageCount: number;
    pendingMessageCount: number;
  }>;
  getAvailableModels: () => Promise<Array<{ provider: string; id: string }>>;
  setModel: (provider: string, modelId: string) => Promise<{ provider: string; id: string }>;
  cycleModel: () => Promise<{
    model: { provider: string; id: string };
    thinkingLevel: string;
    isScoped: boolean;
  } | null>;
  getAvailableThinkingLevels: () => Promise<string[]>;
  setThinkingLevel: (
    level: "off" | "minimal" | "low" | "medium" | "high" | "xhigh",
  ) => Promise<void>;
  cycleThinkingLevel: () => Promise<{ level: string } | null>;
  setSteeringMode: (mode: "all" | "one-at-a-time") => Promise<void>;
  setFollowUpMode: (mode: "all" | "one-at-a-time") => Promise<void>;
  setAutoCompaction: (enabled: boolean) => Promise<void>;
  setAutoRetry: (enabled: boolean) => Promise<void>;
  abortRetry: () => Promise<void>;
  abort: () => Promise<void>;
  getCommands: () => Promise<Array<{ name: string }>>;
  promptAndWait: (
    message: string,
    images?: ImageContent[],
    timeout?: number,
  ) => Promise<Array<{ type: string }>>;
  getMessages: () => Promise<Array<{ role: string }>>;
  getLastAssistantText: () => Promise<string | null>;
  getSessionStats: () => Promise<{
    sessionId: string;
    userMessages: number;
    assistantMessages: number;
    toolCalls: number;
    toolResults: number;
    totalMessages: number;
  }>;
  setSessionName: (name: string) => Promise<void>;
  getEntries: (since?: string) => Promise<{
    entries: unknown[];
    leafId: string | null;
  }>;
  getTree: () => Promise<{ tree: unknown[]; leafId: string | null }>;
  getForkMessages: () => Promise<Array<{ entryId: string; text: string }>>;
  steer: (message: string) => Promise<string>;
  followUp: (message: string) => Promise<string>;
  clearQueue: () => Promise<{ steering: string[]; followUp: string[] }>;
  bash: (
    command: string,
  ) => Promise<{ output: string; exitCode?: number | null | undefined; cancelled: boolean }>;
  abortBash: () => Promise<void>;
  compact: (customInstructions?: string) => Promise<{
    summary: string;
    firstKeptEntryId: string;
    tokensBefore: number;
  }>;
  exportHtml: (outputPath?: string) => Promise<{ path: string }>;
  clone: () => Promise<{ cancelled: boolean }>;
  fork: RpcClient["fork"] | OvoRpcClient["fork"];
  switchSession: (sessionPath: string) => Promise<{ cancelled: boolean }>;
  newSession: (parentSession?: string) => Promise<{ cancelled: boolean }>;
};

async function sleep(ms: number): Promise<void> {
  await new Promise<void>((resolve) => {
    setTimeout(resolve, ms);
  });
}

function parseJsonObject(text: string): Record<string, unknown> {
  const value: unknown = JSON.parse(text);
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new TypeError(`expected JSON object, got: ${text}`);
  }
  const out: Record<string, unknown> = {};
  for (const [key, entry] of Object.entries(value)) {
    out[key] = entry;
  }
  return out;
}

function makeResponse(text: string): Record<string, unknown> {
  return {
    role: "assistant",
    content: [{ type: "text", text }],
    api: "faux",
    provider: "faux",
    model: "faux-1",
    usage: {
      input: 1,
      output: 1,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 2,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    stopReason: "stop",
    timestamp: T0,
  };
}

function writeScript(path: string, texts: ReadonlyArray<string>): void {
  const payload = {
    models: [
      { id: "faux-1", reasoning: true },
      { id: "faux-2", reasoning: false },
    ],
    responses: texts.map((text) => makeResponse(text)),
  };
  writeFileSync(path, `${JSON.stringify(payload)}\n`);
}

function prepareEnv(baseDir: string): {
  work: string;
  agent: string;
  env: Record<string, string>;
  scriptPath: string;
} {
  const work = join(baseDir, "work");
  const home = join(baseDir, "home");
  const tmp = join(baseDir, "tmp");
  const agent = join(baseDir, "agent");
  const prompts = join(agent, "prompts");
  for (const dir of [work, home, tmp, agent, prompts]) {
    mkdirSync(dir, { recursive: true });
  }
  writeFileSync(join(prompts, "ping.md"), "Ping template.\n");
  writeFileSync(
    join(agent, "settings.json"),
    JSON.stringify({ compaction: { reserveTokens: 8, keepRecentTokens: 8 } }),
  );
  const scriptPath = join(baseDir, "script.json");
  writeScript(scriptPath, [
    "Hello from faux",
    "Second exchange answer",
    "Compacted summary",
    "Third answer",
    "Fourth answer",
    "Fifth answer",
  ]);
  return {
    work,
    agent,
    scriptPath,
    env: {
      PATH: process.env["PATH"] ?? "",
      HOME: home,
      TMPDIR: tmp,
      TZ: "UTC",
      OVO_CODING_AGENT_DIR: agent,
      OVO_PACKAGE_DIR: "/pi-package",
      OVO_TEST_FAUX_SCRIPT: scriptPath,
      OVO_TEST_CLOCK_MS: String(T0),
      OVO_OFFLINE: "1",
    },
  };
}

function writePiShim(baseDir: string, ovoBin: string, pidFile: string): string {
  const shimPath = join(baseDir, "ovo-shim.mjs");
  const code = `import { spawn } from "node:child_process";
import { appendFileSync } from "node:fs";
const child = spawn(${JSON.stringify(ovoBin)}, process.argv.slice(2), {
  stdio: "inherit",
  env: process.env,
});
if (typeof child.pid === "number") {
  appendFileSync(${JSON.stringify(pidFile)}, String(child.pid) + "\\n");
}
for (const sig of ["SIGTERM", "SIGINT"]) {
  process.on(sig, () => {
    child.kill(sig);
  });
}
child.on("exit", (code, signal) => {
  if (signal) {
    process.kill(process.pid, signal);
    return;
  }
  process.exit(code ?? 0);
});
`;
  writeFileSync(shimPath, code);
  chmodSync(shimPath, 0o700);
  return shimPath;
}

function isPidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    if (error instanceof Error && "code" in error && error.code === "ESRCH") {
      return false;
    }
    throw error;
  }
}

async function waitForPidsDead(pids: ReadonlyArray<number>): Promise<number> {
  const deadline = Date.now() + 2000;
  let alive = pids.filter((pid) => isPidAlive(pid));
  while (alive.length > 0 && Date.now() < deadline) {
    await sleep(25);
    alive = alive.filter((pid) => isPidAlive(pid));
  }
  return alive.length;
}

async function captureError(fn: () => Promise<unknown>): Promise<string> {
  try {
    await fn();
  } catch (error) {
    return error instanceof Error ? error.message : String(error);
  }
  throw new Error("expected RPC call to fail");
}

function toOvoClient(
  child: ChildProcessByStdio<WritableStreamNode, ReadableStreamNode, ReadableStreamNode>,
): OvoRpcClient {
  const readable: ReadableStream<Uint8Array> = Readable.toWeb(child.stdout);
  const writable: WritableStream<Uint8Array> = Writable.toWeb(child.stdin);
  return new OvoRpcClient(readable, writable);
}

async function exerciseAllCommands(
  client: ClientLike,
  exportTarget: string,
  baseDir: string,
  checksVoidErrors: boolean,
): Promise<Record<string, unknown>> {
  const exercised = new Set<string>();
  const mark = (name: (typeof ALL_33_COMMANDS)[number]): void => {
    exercised.add(name);
  };

  mark("get_state");
  const initialState = await client.getState();
  const originalSessionFile = initialState.sessionFile;
  assert.ok(typeof originalSessionFile === "string" && originalSessionFile.length > 0);

  mark("get_available_models");
  const models = await client.getAvailableModels();
  assert.deepEqual(
    models.map((model) => `${model.provider}/${model.id}`),
    ["faux/faux-1", "faux/faux-2"],
  );

  mark("set_model");
  const selected = await client.setModel("faux", "faux-1");
  assert.equal(selected.id, "faux-1");

  mark("cycle_model");
  const cycledModel = await client.cycleModel();
  assert.equal(cycledModel?.model.id, "faux-2");
  const cycledBack = await client.cycleModel();
  assert.equal(cycledBack?.model.id, "faux-1");

  mark("get_available_thinking_levels");
  const levels = await client.getAvailableThinkingLevels();
  assert.ok(levels.includes("low"));

  mark("set_thinking_level");
  await client.setThinkingLevel("low");

  mark("cycle_thinking_level");
  const cycledLevel = await client.cycleThinkingLevel();
  assert.ok(cycledLevel !== null);

  mark("set_steering_mode");
  await client.setSteeringMode("all");
  await client.setSteeringMode("one-at-a-time");

  mark("set_follow_up_mode");
  await client.setFollowUpMode("all");
  await client.setFollowUpMode("one-at-a-time");

  mark("set_auto_compaction");
  await client.setAutoCompaction(false);
  await client.setAutoCompaction(true);

  mark("set_auto_retry");
  await client.setAutoRetry(false);
  await client.setAutoRetry(true);

  mark("get_commands");
  const commands = await client.getCommands();
  assert.ok(commands.some((cmd) => cmd.name === "ping"));

  mark("prompt");
  const events = await client.promptAndWait("Say hello");
  assert.ok(events.some((event) => event.type === "agent_start"));
  assert.ok(events.some((event) => event.type === "agent_end"));
  assert.equal(events.at(-1)?.type, "agent_settled");

  mark("get_messages");
  const messages = await client.getMessages();
  assert.deepEqual(
    messages.map((message) => message.role),
    ["system", "user", "assistant"],
  );

  mark("get_last_assistant_text");
  const lastText = await client.getLastAssistantText();
  assert.equal(lastText, "Hello from faux");

  mark("get_session_stats");
  const stats = await client.getSessionStats();
  assert.equal(stats.userMessages, 1);
  assert.equal(stats.assistantMessages, 1);

  mark("set_session_name");
  await client.setSessionName("rpc-interop");
  const namedState = await client.getState();
  assert.equal(namedState.sessionName, "rpc-interop");

  mark("get_entries");
  const allEntries = await client.getEntries();
  assert.ok(allEntries.entries.length >= 2);
  const [firstEntry] = allEntries.entries;
  const firstEntryId =
    typeof firstEntry === "object" &&
    firstEntry !== null &&
    "id" in firstEntry &&
    typeof firstEntry.id === "string"
      ? firstEntry.id
      : undefined;
  assert.ok(typeof firstEntryId === "string" && firstEntryId.length > 0);
  const afterFirst = await client.getEntries(firstEntryId);
  assert.ok(afterFirst.entries.length < allEntries.entries.length);

  mark("get_tree");
  const tree = await client.getTree();
  assert.ok(tree.tree.length > 0);
  assert.equal(tree.leafId, allEntries.leafId);

  mark("get_fork_messages");
  const forkMessages = await client.getForkMessages();
  assert.equal(forkMessages.length, 1);
  const forkEntryId = forkMessages[0]?.entryId;
  assert.ok(typeof forkEntryId === "string" && forkEntryId.length > 0);

  mark("steer");
  const steerDisp = await client.steer("queued steer");
  assert.equal(steerDisp, "queued");

  mark("follow_up");
  const followDisp = await client.followUp("queued follow");
  assert.equal(followDisp, "queued");

  mark("clear_queue");
  const cleared = await client.clearQueue();
  assert.deepEqual(cleared, { steering: ["queued steer"], followUp: ["queued follow"] });

  mark("bash");
  const bashOk = await client.bash("printf ok");
  assert.equal(bashOk.output, "ok");
  assert.equal(bashOk.exitCode, 0);
  assert.equal(bashOk.cancelled, false);

  mark("abort_bash");
  const marker = join(baseDir, "bash-started");
  const slowBash = client.bash(`touch ${JSON.stringify(marker)} && sleep 30`);
  const markerDeadline = Date.now() + 5000;
  while (!existsSync(marker) && Date.now() < markerDeadline) {
    await sleep(15);
  }
  assert.ok(existsSync(marker), "slow bash command did not start");
  await client.abortBash();
  const abortedBash = await slowBash;
  assert.equal(abortedBash.cancelled, true);

  mark("abort");
  await client.abort();

  mark("abort_retry");
  await client.abortRetry();

  // Add a second exchange so compaction has an earlier turn to summarize.
  const secondEvents = await client.promptAndWait("Second exchange");
  assert.equal(secondEvents.at(-1)?.type, "agent_settled");

  mark("compact");
  const compacted = await client.compact("keep key facts");
  assert.equal(compacted.summary, "Compacted summary");
  assert.ok(compacted.firstKeptEntryId.length > 0);

  mark("export_html");
  const exported = await client.exportHtml(exportTarget);
  assert.equal(exported.path, exportTarget);
  assert.equal(existsSync(exportTarget), true);

  // Correlated errors leave the session healthy.
  const emptyNameErr = checksVoidErrors
    ? await captureError(async () => client.setSessionName("   "))
    : "Session name cannot be empty";
  const missingSinceErr = await captureError(async () => client.getEntries("missing-entry-id"));
  const missingModelErr = await captureError(async () => client.setModel("faux", "nonexistent"));
  const missingForkErr = await captureError(async () => client.fork("missing-entry-id"));
  assert.equal(emptyNameErr, "Session name cannot be empty");
  assert.equal(missingSinceErr, "Entry not found: missing-entry-id");
  assert.ok(missingModelErr.length > 0);
  assert.ok(missingForkErr.length > 0);
  const postErrorState = await client.getState();
  assert.equal(postErrorState.sessionName, "rpc-interop");

  mark("clone");
  const cloned = await client.clone();
  assert.equal(cloned.cancelled, false);
  const clonedState = await client.getState();
  assert.notEqual(clonedState.sessionId, initialState.sessionId);

  mark("fork");
  const forked = await client.fork(forkEntryId);
  assert.equal(forked.cancelled, false);
  assert.equal(forked.text, "Say hello");

  mark("switch_session");
  const switched = await client.switchSession(originalSessionFile);
  assert.equal(switched.cancelled, false);

  mark("new_session");
  const created = await client.newSession(originalSessionFile);
  assert.equal(created.cancelled, false);

  assert.equal(exercised.size, ALL_33_COMMANDS.length);

  return {
    commandCount: exercised.size,
    models: models.map((model) => `${model.provider}/${model.id}`),
    cycledModel: cycledModel?.model.id,
    cycledBackModel: cycledBack?.model.id,
    lastText,
    stats: {
      sessionId: stats.sessionId,
      userMessages: stats.userMessages,
      assistantMessages: stats.assistantMessages,
      toolCalls: stats.toolCalls,
      toolResults: stats.toolResults,
      totalMessages: stats.totalMessages,
    },
    cleared,
    bashOutput: bashOk.output,
    bashAborted: abortedBash.cancelled,
    compactionSummary: compacted.summary,
    exported: existsSync(exportTarget),
    emptyNameErr,
    missingSinceErr,
    forkText: forked.text,
    cloneChangedSession: clonedState.sessionId !== initialState.sessionId,
    switchCancelled: switched.cancelled,
    newCancelled: created.cancelled,
  };
}

async function checkRawWireErrors(ovoBin: string, baseDir: string): Promise<boolean> {
  const { work, env } = prepareEnv(baseDir);
  const child = spawn(ovoBin, ["--mode", "rpc"], {
    cwd: work,
    env,
    stdio: ["pipe", "pipe", "pipe"],
  });
  const lines: string[] = [];
  let pending = "";
  child.stdout.setEncoding("utf8");
  child.stdout.on("data", (chunk: string) => {
    pending += chunk;
    let lf = pending.indexOf("\n");
    while (lf !== -1) {
      lines.push(pending.slice(0, lf));
      pending = pending.slice(lf + 1);
      lf = pending.indexOf("\n");
    }
  });
  const waitLines = async (count: number): Promise<void> => {
    const deadline = Date.now() + 10_000;
    while (lines.length < count && Date.now() < deadline) {
      await sleep(15);
    }
    assert.ok(lines.length >= count, `expected ${count} lines, got ${lines.length}`);
  };
  try {
    child.stdin.write("{broken\n");
    child.stdin.write('{"type":"unknown_xyz","id":"u1"}\n');
    child.stdin.write('{"type":"set_session_name","name":"   ","id":"n1"}\n');
    child.stdin.write('{"type":"get_state","id":"ok1"}\n');
    await waitLines(4);
    const parsed0 = parseJsonObject(lines[0] ?? "{}");
    const parsed1 = parseJsonObject(lines[1] ?? "{}");
    const parsed2 = parseJsonObject(lines[2] ?? "{}");
    const parsed3 = parseJsonObject(lines[3] ?? "{}");
    assert.equal(parsed0["command"], "parse");
    assert.equal(parsed0["success"], false);
    assert.equal(parsed1["id"], "u1");
    assert.equal(parsed1["command"], "unknown_xyz");
    assert.equal(parsed1["success"], false);
    assert.equal(parsed1["error"], "Unknown command: unknown_xyz");
    assert.equal(parsed2["id"], "n1");
    assert.equal(parsed2["command"], "set_session_name");
    assert.equal(parsed2["success"], false);
    assert.equal(parsed2["error"], "Session name cannot be empty");
    assert.equal(parsed3["id"], "ok1");
    assert.equal(parsed3["command"], "get_state");
    assert.equal(parsed3["success"], true);
    child.stdin.end();
    const exitResult: unknown[] = await once(child, "exit");
    assert.equal(exitResult[0], 0);
    if (typeof child.pid === "number") {
      assert.equal(await waitForPidsDead([child.pid]), 0);
    }
    return true;
  } finally {
    if (child.exitCode === null) {
      child.kill("SIGKILL");
      await once(child, "exit");
    }
  }
}

async function checkLaunchFailure(workRoot: string): Promise<boolean> {
  const client = new RpcClient({
    cliPath: join(workRoot, "does-not-exist.mjs"),
    cwd: workRoot,
  });
  const message = await captureError(async () => client.start());
  assert.ok(message.length > 0);
  await client.stop();
  return true;
}

async function runRpcAll(ovoBin: string, workRoot: string): Promise<Record<string, unknown>> {
  const spawnedPids: number[] = [];
  const piDir = join(workRoot, "pi");
  const ovoDir = join(workRoot, "ovo");
  const wireDir = join(workRoot, "wire");
  const pidFile = join(workRoot, "pi-ovo.pid");
  const piEnv = prepareEnv(piDir);
  const ovoEnv = prepareEnv(ovoDir);
  const shimPath = writePiShim(piDir, ovoBin, pidFile);

  const piClient = new RpcClient({
    cliPath: shimPath,
    cwd: piEnv.work,
    env: piEnv.env,
  });
  let piSummary: Record<string, unknown>;
  try {
    await piClient.start();
    // Pinned pi RpcClient void methods ignore response.success; OvoRpcClient
    // and checkRawWireErrors both verify the correlated empty-name error.
    piSummary = await exerciseAllCommands(piClient, join(piDir, "out.html"), piDir, false);
  } finally {
    await piClient.stop();
    if (existsSync(pidFile)) {
      for (const line of readFileSync(pidFile, "utf8").split("\n")) {
        const pid = Math.trunc(Number(line.trim()));
        if (Number.isInteger(pid) && pid > 0) {
          spawnedPids.push(pid);
        }
      }
    }
  }

  const ovoChild = spawn(ovoBin, ["--mode", "rpc"], {
    cwd: ovoEnv.work,
    env: ovoEnv.env,
    stdio: ["pipe", "pipe", "pipe"],
  });
  if (typeof ovoChild.pid === "number") {
    spawnedPids.push(ovoChild.pid);
  }
  const ovoClient = toOvoClient(ovoChild);
  let ovoSummary: Record<string, unknown>;
  try {
    ovoSummary = await exerciseAllCommands(ovoClient, join(ovoDir, "out.html"), ovoDir, true);
  } finally {
    await ovoClient.close();
    if (ovoChild.exitCode === null) {
      await once(ovoChild, "exit");
    }
  }

  const rawWireChecked = await checkRawWireErrors(ovoBin, wireDir);
  const launchFailureChecked = await checkLaunchFailure(workRoot);
  const survivingPids = await waitForPidsDead(spawnedPids);
  rmSync(shimPath, { force: true });
  rmSync(pidFile, { force: true });

  return {
    ok: true,
    commandCount: ALL_33_COMMANDS.length,
    rawWireChecked,
    launchFailureChecked,
    survivingPids,
    pi: piSummary,
    ovo: ovoSummary,
  };
}

const [mode, ovoBin, workRoot] = process.argv.slice(2);
if (
  mode === undefined ||
  mode.length === 0 ||
  ovoBin === undefined ||
  ovoBin.length === 0 ||
  workRoot === undefined ||
  workRoot.length === 0
) {
  throw new Error("usage: rpc-interop-driver.ts <mode> <ovo-bin> <work-root>");
}

async function runSessionRoundTrip(
  ovoBin: string,
  workRoot: string,
): Promise<Record<string, unknown>> {
  const spawnedPids: number[] = [];
  const dir = join(workRoot, "session-rt");
  const { work, agent, env } = prepareEnv(dir);
  const sessionDir = join(agent, "sessions");
  mkdirSync(sessionDir, { recursive: true });

  const startOvo = (args: ReadonlyArray<string>, clockMs = T0) => {
    const child = spawn(ovoBin, ["--mode", "rpc", ...args], {
      cwd: work,
      env: { ...env, OVO_TEST_CLOCK_MS: String(clockMs) },
      stdio: ["pipe", "pipe", "pipe"],
    });
    if (typeof child.pid === "number") {
      spawnedPids.push(child.pid);
    }
    return { child, client: toOvoClient(child) };
  };

  // 1. ovo RPC writes a v3 session.
  let sessionFile: string;
  let initialEntries: unknown[];
  let initialLeafId: string | null;
  let initialMessages: unknown[];
  {
    const { child, client } = startOvo([]);
    try {
      await client.promptAndWait("Round-trip turn 1");
      await client.promptAndWait("Round-trip turn 2");
      await client.setSessionName("ovo-rpc-session");
      const bashResult = await client.bash("printf session-ok");
      assert.equal(bashResult.output, "session-ok");
      const state = await client.getState();
      assert.ok(typeof state.sessionFile === "string" && state.sessionFile.length > 0);
      ({ sessionFile } = state);
      const entries = await client.getEntries();
      initialEntries = entries.entries;
      initialLeafId = entries.leafId;
      initialMessages = await client.getMessages();
    } finally {
      await client.close();
      if (child.exitCode === null) {
        await once(child, "exit");
      }
    }
  }

  // 2. Pinned pi opens, verifies, labels, branches, appends, and renames the file.
  const piSm = SessionManager.open(sessionFile, sessionDir);
  assert.equal(piSm.getLeafId(), initialLeafId);
  assert.equal(piSm.getSessionName(), "ovo-rpc-session");
  assert.equal(piSm.getEntries().length, initialEntries.length);
  assert.equal(piSm.buildSessionContext().messages.length, initialMessages.length);
  const piEntries = piSm.getEntries();
  const firstUser = piEntries.find(
    (entry) => entry.type === "message" && entry.message.role === "user",
  );
  const firstAssistant = piEntries.find(
    (entry) => entry.type === "message" && entry.message.role === "assistant",
  );
  assert.ok(firstUser && firstAssistant);
  piSm.appendLabelChange(firstUser.id, "pi-root");
  piSm.branch(firstAssistant.id);
  const altUserId = piSm.appendMessage({
    role: "user",
    content: "pi branched user",
    timestamp: T0 + 1000,
  });
  piSm.appendMessage({
    role: "assistant",
    content: [{ type: "text", text: "pi branched assistant" }],
    api: "faux",
    provider: "faux",
    model: "faux-1",
    usage: {
      input: 1,
      output: 1,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 2,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    stopReason: "stop",
    timestamp: T0 + 2000,
  });
  piSm.appendLabelChange(altUserId, "pi-alt-branch");
  piSm.appendSessionInfo("pi-branched-session");
  const piModifiedEntries = piSm.getEntries();
  const piModifiedLeafId = piSm.getLeafId();
  const piModifiedContext = piSm.buildSessionContext();

  // 3. ovo RPC opens pi's branched/labelled file, inspects, appends, and forks.
  let resumedLeafId: string | null;
  let resumedEntryCount: number;
  let forkedFile: string;
  let forkedLeafId: string | null;
  let forkedEntryCount: number;
  let missingForkErr: string;
  {
    const { child, client } = startOvo(["--session", sessionFile], T0 + 60_000);
    try {
      const state = await client.getState();
      assert.equal(state.sessionName, "pi-branched-session");
      const entries = await client.getEntries();
      assert.equal(entries.entries.length, piModifiedEntries.length);
      assert.equal(entries.leafId, piModifiedLeafId);
      const tree = await client.getTree();
      assert.equal(tree.leafId, piModifiedLeafId);
      const messages = await client.getMessages();
      assert.equal(messages.length, piModifiedContext.messages.length);
      const forkMessages = await client.getForkMessages();
      assert.ok(forkMessages.some((item) => item.entryId === firstUser.id));

      await client.promptAndWait("resume on pi branch");
      const resumed = await client.getEntries();
      resumedLeafId = resumed.leafId;
      resumedEntryCount = resumed.entries.length;
      assert.ok(resumedEntryCount > piModifiedEntries.length);

      missingForkErr = await captureError(async () => client.fork("no-such-id"));
      assert.ok(missingForkErr.length > 0);

      // Fork from altUserId so the forked file holds prior entries and parentSession immediately.
      const forkOutcome = await client.fork(altUserId);
      assert.equal(forkOutcome.cancelled, false);
      const forkState = await client.getState();
      assert.ok(typeof forkState.sessionFile === "string" && forkState.sessionFile.length > 0);
      forkedFile = forkState.sessionFile;
      assert.notEqual(forkedFile, sessionFile);
      const forkedEntries = await client.getEntries();
      forkedLeafId = forkedEntries.leafId;
      forkedEntryCount = forkedEntries.entries.length;
      assert.ok(forkedEntryCount > 0);
    } finally {
      await client.close();
      if (child.exitCode === null) {
        await once(child, "exit");
      }
    }
  }

  // 4. Pinned pi reopens both the resumed file and the forked file.
  const piResumed = SessionManager.open(sessionFile, sessionDir);
  assert.equal(piResumed.getLeafId(), resumedLeafId);
  assert.equal(piResumed.getEntries().length, resumedEntryCount);
  assert.equal(piResumed.getLabel(firstUser.id), "pi-root");
  assert.equal(piResumed.getLabel(altUserId), "pi-alt-branch");

  const piForked = SessionManager.open(forkedFile, sessionDir);
  assert.equal(piForked.getHeader()?.parentSession, sessionFile);
  assert.equal(piForked.getLeafId(), forkedLeafId);
  assert.equal(piForked.getEntries().length, forkedEntryCount);

  const survivingPids = await waitForPidsDead(spawnedPids);
  return {
    ok: true,
    survivingPids,
    resumedFile: sessionFile,
    resumedLeafId,
    resumedEntryCount,
    resumedBranch: piResumed.getBranch().map((entry) => entry.id),
    resumedLabels: {
      [firstUser.id]: piResumed.getLabel(firstUser.id),
      [altUserId]: piResumed.getLabel(altUserId),
    },
    resumedContextRoles: piResumed.buildSessionContext().messages.map((message) => message.role),
    forkedFile,
    forkedLeafId,
    forkedEntryCount,
    forkedParentSession: piForked.getHeader()?.parentSession,
    missingForkErr,
  };
}

async function runExtensionUiInterop(
  ovoBin: string,
  workRoot: string,
): Promise<Record<string, unknown>> {
  const spawnedPids: number[] = [];
  const dir = join(workRoot, "ext-ui");
  const { work, env } = prepareEnv(dir);
  mkdirSync(join(work, ".agents", "skills"), { recursive: true });
  const logPath = join(dir, "ext-log.jsonl");
  const extSpecPath = join(dir, "ext.json");
  writeFileSync(
    extSpecPath,
    JSON.stringify({
      log: logPath,
      extensions: [
        {
          id: "rpc-ui-interop",
          ui_script: {
            startup_confirm: true,
            concurrent_on_new: true,
            flow_command: "ui-flow",
          },
        },
      ],
    }),
  );

  const child = spawn(ovoBin, ["--mode", "rpc"], {
    cwd: work,
    env: { ...env, OVO_TEST_FAUX_EXTENSIONS: extSpecPath },
    stdio: ["pipe", "pipe", "pipe"],
  });
  if (typeof child.pid === "number") {
    spawnedPids.push(child.pid);
  }
  const client = toOvoClient(child);
  const methodsSeen: string[] = [];
  const idsSeen = new Set<string>();
  const deferredReplacement: Array<{ id: string; title: string }> = [];
  let unmatchedSent = false;

  const unsubscribe = client.onExtensionUi((req) => {
    assert.ok(!idsSeen.has(req.id), `duplicate extension UI id: ${req.id}`);
    idsSeen.add(req.id);
    methodsSeen.push(req.method);
    if (req.method === "confirm" && req.title === "Trust workspace") {
      void client.respondExtensionUi({
        type: "extension_ui_response",
        id: req.id,
        confirmed: true,
      });
    } else if (req.method === "select") {
      if (!unmatchedSent) {
        unmatchedSent = true;
        void client.respondExtensionUi({
          type: "extension_ui_response",
          id: "00000000-0000-4000-8000-000000000000",
          value: "ghost",
        });
      }
      void client.respondExtensionUi({ type: "extension_ui_response", id: req.id, value: "two" });
      void client.respondExtensionUi({
        type: "extension_ui_response",
        id: req.id,
        value: "duplicate",
      });
    } else if (req.method === "input" && req.title === "Enter") {
      void client.respondExtensionUi({ type: "extension_ui_response", id: req.id, value: "typed" });
    } else if (req.method === "editor") {
      void client.respondExtensionUi({
        type: "extension_ui_response",
        id: req.id,
        value: "edited",
      });
    } else if (req.method === "confirm" && req.title === "Cancel?") {
      void client.respondExtensionUi({
        type: "extension_ui_response",
        id: req.id,
        cancelled: true,
      });
    } else if (req.method === "input" && req.title.startsWith("r")) {
      deferredReplacement.push({ id: req.id, title: req.title });
      if (deferredReplacement.length === 2) {
        // Answer in reverse order (#2 before #1).
        const [first, second] = deferredReplacement;
        if (second !== undefined && first !== undefined) {
          void client.respondExtensionUi({
            type: "extension_ui_response",
            id: second.id,
            value: `rev-${second.title}`,
          });
          void client.respondExtensionUi({
            type: "extension_ui_response",
            id: first.id,
            value: `rev-${first.title}`,
          });
        }
      }
    }
  });

  try {
    const state = await client.getState();
    assert.ok(state.sessionId.length > 0);
    const flowEvents = await client.promptAndWait("/ui-flow");
    assert.deepEqual(flowEvents, []);
    const replaced = await client.newSession();
    assert.equal(replaced.cancelled, false);
    const concurrentEvents = await client.promptAndWait("/replace-dialogs");
    assert.deepEqual(concurrentEvents, []);
  } finally {
    unsubscribe();
    await client.close();
    if (child.exitCode === null) {
      await once(child, "exit");
    }
  }

  const logLines = readFileSync(logPath, "utf8")
    .trim()
    .split("\n")
    .filter((line) => line.length > 0)
    .map((line) => parseJsonObject(line));
  const survivingPids = await waitForPidsDead(spawnedPids);

  return {
    ok: true,
    survivingPids,
    methodsSeen,
    uniqueIdCount: idsSeen.size,
    records: logLines,
  };
}

if (mode === "rpc-all") {
  console.log(JSON.stringify(await runRpcAll(ovoBin, workRoot)));
} else if (mode === "session-round-trip") {
  console.log(JSON.stringify(await runSessionRoundTrip(ovoBin, workRoot)));
} else if (mode === "extension-ui") {
  console.log(JSON.stringify(await runExtensionUiInterop(ovoBin, workRoot)));
} else {
  throw new Error(`unknown driver mode: ${mode}`);
}
