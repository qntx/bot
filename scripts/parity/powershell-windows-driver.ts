/// <reference types="node" />
/* oxlint-disable no-unsafe-type-assertion -- arguments are test-authored JSON in the shapes below */
// Drives upstream @earendil-works/pi-coding-agent@1.10.0 PowerShell discovery
// and execution for `crates/ovo-tools/tests/it/powershell_vectors.rs`.
// Invocation: `node scripts/parity/powershell-windows-driver.ts <command> '<json>'`;
// prints one JSON line on stdout.
import {
  createLocalPowerShellOperations,
  createPowerShellTool,
  getPowerShellConfig,
} from "@earendil-works/pi-coding-agent";

type Args = Record<string, unknown>;

const [command = "", raw = "{}"] = process.argv.slice(2);
const args = JSON.parse(raw) as Args;

const text = (key: string): string => {
  const value = args[key];
  if (typeof value !== "string") {
    throw new TypeError(`missing string argument ${key}`);
  }
  return value;
};

function parseExecArgs(): { cwd: string; command: string; timeout?: number } {
  const cwd = text("cwd");
  const cmd = text("command");
  const { timeout } = args;
  if (timeout === undefined) {
    return { cwd, command: cmd };
  }
  if (typeof timeout !== "number") {
    throw new TypeError("timeout must be a number");
  }
  return { cwd, command: cmd, timeout };
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

// Node initializes Winsock from SystemRoot before JS runs, so simulated
// environment overrides (including removal) must happen in-process here.
function applyEnvOverrides(): void {
  const { env } = args;
  if (env === undefined) {
    return;
  }
  if (typeof env !== "object" || env === null || Array.isArray(env)) {
    throw new TypeError("env must be an object");
  }
  for (const [key, value] of Object.entries(env as Args)) {
    if (value !== null && typeof value !== "string") {
      throw new TypeError(`env.${key} must be a string or null`);
    }
    const lower = key.toLowerCase();
    for (const existing of Object.keys(process.env)) {
      if (existing.toLowerCase() === lower) {
        Reflect.deleteProperty(process.env, existing);
      }
    }
    if (value !== null) {
      process.env[key] = value;
    }
  }
}

function config(): unknown {
  try {
    const resolved = getPowerShellConfig();
    return {
      ok: true,
      shell: resolved.shell,
      args: resolved.args,
      env: {
        PATH: process.env["PATH"] ?? null,
        ProgramFiles: process.env["ProgramFiles"] ?? null,
        SystemRoot: process.env["SystemRoot"] ?? null,
      },
    };
  } catch (error) {
    return { ok: false, error: errorMessage(error) };
  }
}

async function execTool(): Promise<unknown> {
  const { cwd, command: cmd, timeout } = parseExecArgs();
  const params: { command: string; timeout?: number } = { command: cmd };
  if (timeout !== undefined) {
    params.timeout = timeout;
  }
  try {
    const tool = createPowerShellTool(cwd);
    const result = await tool.execute("call-1", params);
    return { ok: true, result };
  } catch (error) {
    return { ok: false, error: errorMessage(error) };
  }
}

async function execOps(): Promise<unknown> {
  const { cwd, command: cmd, timeout } = parseExecArgs();
  const chunks: Buffer[] = [];
  const options: { onData: (data: Buffer) => void; timeout?: number } = {
    onData: (data: Buffer) => {
      chunks.push(data);
    },
  };
  if (timeout !== undefined) {
    options.timeout = timeout;
  }
  try {
    const { exitCode } = await createLocalPowerShellOperations().exec(cmd, cwd, options);
    return {
      ok: true,
      exitCode,
      outputBase64: Buffer.concat(chunks).toString("base64"),
    };
  } catch (error) {
    return { ok: false, error: errorMessage(error) };
  }
}

const COMMANDS: Record<string, () => unknown> = {
  config,
  "exec-tool": execTool,
  "exec-ops": execOps,
};

const run = COMMANDS[command];
if (!run) {
  throw new Error(`unknown command ${command}`);
}
applyEnvOverrides();
const result = await run();
process.stdout.write(`${JSON.stringify(result)}\n`);
