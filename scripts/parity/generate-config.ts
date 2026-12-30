// Ported from earendil-works/pi packages/coding-agent/test/auth-storage.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/config-schemas.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/keybindings-migration.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/keybindings.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/mcp-extension.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/paths.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/project-trust-saved-decision.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/settings-diagnostics.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/settings-manager-bug.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/settings-manager-compaction.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/settings-manager.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/trust-manager.test.ts (MIT).
/// <reference types="node" />
/* oxlint-disable no-await-in-loop -- scenarios and their steps run strictly in order */
/* oxlint-disable no-restricted-types -- JSON data uses null for JS null and "absent" */
/* oxlint-disable no-unsafe-type-assertion -- scenario data and upstream results are narrowed to the JSON shapes this file writes */
/* oxlint-disable no-template-curly-in-string -- auth fixtures use ${NAME} config-value templates */
import crypto from "node:crypto";
import {
  chmodSync,
  existsSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { syncBuiltinESMExports } from "node:module";
import { homedir, tmpdir } from "node:os";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";

import {
  hasTrustRequiringProjectResources,
  ModelRegistry,
  ModelRuntime,
  ProjectTrustStore,
  SettingsManager,
} from "@earendil-works/pi-coding-agent";

import {
  AuthStorage,
  addMcpServerConfig,
  canonicalizePath,
  getPathComparisonKey,
  getMcpToolExposure,
  getProjectTrustOptions,
  getProjectTrustParentPath,
  KEYBINDINGS,
  KeybindingsManager,
  loadMcpConfig,
  KeybindingValueSchema,
  migrateKeybindingsConfig,
  ModelConfig,
  normalizePath,
  pathsEqual,
  ReadOnlyAuthStorage,
  readStoredCredential,
  resolvePath,
  removeMcpServerConfig,
  resolveProjectTrusted,
  runMigrations,
  updateMcpServerConfig,
  validateMcpServerConfig,
} from "./pi-config-internal.js";

// CONFIG-* vectors for crates/ovo-config, driven through upstream's real SettingsManager,
// AuthStorage, ModelConfig/ModelRuntime, ProjectTrustStore, keybindings loader, MCP config
// loaders and editors, path helpers and startup migrations of
// @earendil-works/pi-coding-agent@1.10.0.
//
// Each case names the upstream test it ports (`upstream`), or `lane` for coverage the lane adds.
// Determinism: one temporary root per case written as `$ROOT` (its realpath too), `$HOME` for the
// home directory, crypto.randomUUID replaced by a counter whose values each step records, no
// clock, provider environment variables removed before any case runs. Fixture secrets are plain
// strings in the inputs (they are the files under test) and `<secret:NAME>` markers in every
// recorded result. Upstream writes `.pi` project directories; the Rust replay creates `.ovo`.

process.env["TZ"] = "UTC";
for (const name of Object.keys(process.env)) {
  if (/(_API_KEY|_TOKEN|_KEY)$|^(AWS_|GOOGLE_|GCLOUD_|VISUAL$|EDITOR$|PI_)/.test(name)) {
    Reflect.deleteProperty(process.env, name);
  }
}

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
type JsonObject = Record<string, Json>;
type Case = {
  name: string;
  upstream: string;
  input: JsonObject;
  expected: JsonObject;
  classes?: string[];
};
type Step = JsonObject & { op: string };

const HOME = homedir();
const j = (value: unknown): string => JSON.stringify(value);
const pretty = (value: unknown): string => JSON.stringify(value, null, 2);

let uuidCounter = 0;
function counterUuid(n: number): string {
  const hex = n.toString(16).padStart(8, "0");
  return `${hex}-0000-4000-8000-${hex}0000`;
}
crypto.randomUUID = () => {
  uuidCounter += 1;
  return counterUuid(uuidCounter) as `${string}-${string}-${string}-${string}-${string}`;
};
syncBuiltinESMExports();

const SECRETS: Record<string, string> = {
  "sk-fixture-anthropic": "<secret:ANTHROPIC>",
  "sk-fixture-openai": "<secret:OPENAI>",
  "sk-fixture-env": "<secret:ENV>",
  "sk-fixture-runtime": "<secret:RUNTIME>",
  "sk-fixture-models": "<secret:MODELS>",
  "command-key": "<secret:COMMAND>",
  "refresh-fixture": "<secret:REFRESH>",
  "access-fixture": "<secret:ACCESS>",
};

function mapStrings(value: Json, f: (text: string) => string): Json {
  if (typeof value === "string") {
    return f(value);
  }
  if (Array.isArray(value)) {
    return value.map((item) => mapStrings(item, f));
  }
  if (value !== null && typeof value === "object") {
    const out: JsonObject = {};
    for (const [key, item] of Object.entries(value)) {
      out[f(key)] = mapStrings(item, f);
    }
    return out;
  }
  return value;
}

/** Scrub temp roots and home, then mask fixture secrets. */
function record(value: unknown, roots: string[]): Json {
  const json = toJson(value);
  return mapStrings(json, (text) => {
    let out = text;
    for (const root of roots) {
      out = out.split(root).join("$ROOT");
    }
    out = out.split(HOME).join("$HOME");
    for (const [plain, marker] of Object.entries(SECRETS)) {
      out = out.split(plain).join(marker);
    }
    return out;
  });
}

/** JSON view of a JS value: `undefined` becomes null, errors their message. */
function toJson(value: unknown): Json {
  if (value === undefined) {
    return null;
  }
  if (value instanceof Error) {
    return { error: value.message };
  }
  return JSON.parse(JSON.stringify(value) ?? "null") as Json;
}

/** A modify callback that answers `value` at once. */
function answer(value: unknown): () => Promise<unknown> {
  // oxlint-disable-next-line require-await -- the callback answers at once
  return async () => value;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function makeRoot(): { root: string; roots: string[] } {
  const root = mkdtempSync(join(tmpdir(), "ovo-config-"));
  return { root, roots: [realpathSync(root), root] };
}

function modeOf(path: string): string {
  // oxlint-disable-next-line no-bitwise -- permission bits
  return (statSync(path).mode & 0o777).toString(8).padStart(3, "0");
}

/** File text (and mode when asked), or null when absent. */
function fileSnapshot(path: string, withMode: boolean): Json {
  if (!existsSync(path)) {
    return null;
  }
  const text = readFileSync(path, "utf8");
  return withMode ? { text, mode: modeOf(path) } : { text };
}

/** Sorted relative paths under `dir` (directories end with `/`), or null when absent. */
function tree(dir: string): Json {
  if (!existsSync(dir)) {
    return null;
  }
  const out: string[] = [];
  const walk = (current: string): void => {
    for (const name of readdirSync(current).toSorted()) {
      const path = join(current, name);
      const rel = relative(dir, path);
      if (lstatSync(path).isDirectory()) {
        out.push(`${rel}/`);
        walk(path);
      } else {
        out.push(rel);
      }
    }
  };
  walk(dir);
  return out;
}

function withEnv<T>(env: Record<string, string> | undefined, f: () => T): T {
  const saved = new Map<string, string | undefined>();
  for (const [key, value] of Object.entries(env ?? {})) {
    saved.set(key, process.env[key]);
    process.env[key] = value;
  }
  try {
    return f();
  } finally {
    for (const [key, value] of saved) {
      if (value === undefined) {
        Reflect.deleteProperty(process.env, key);
      } else {
        process.env[key] = value;
      }
    }
  }
}

async function withEnvAsync<T>(
  env: Record<string, string> | undefined,
  f: () => Promise<T>,
): Promise<T> {
  const saved = new Map<string, string | undefined>();
  for (const [key, value] of Object.entries(env ?? {})) {
    saved.set(key, process.env[key]);
    process.env[key] = value;
  }
  try {
    return await f();
  } finally {
    for (const [key, value] of saved) {
      if (value === undefined) {
        Reflect.deleteProperty(process.env, key);
      } else {
        process.env[key] = value;
      }
    }
  }
}

function writeVectors(file: string, format: string, cases: Case[]): void {
  const path = join(import.meta.dirname, "..", "..", "vectors", "config", file);
  mkdirSync(dirname(path), { recursive: true });
  const document = {
    generator: {
      script: "scripts/parity/generate-config.ts",
      node: process.version,
      upstream: "@earendil-works/pi-coding-agent@1.10.0",
    },
    format,
    cases,
  };
  writeFileSync(path, `${JSON.stringify(document, null, 2)}\n`, "utf8");
}

function makeEntry(path: string, content = ""): void {
  if (path.endsWith("/")) {
    mkdirSync(path, { recursive: true });
    return;
  }
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, content, "utf8");
}

type Model = { provider: string; id: string };
type Getter = (m: SettingsManager, args: Json[]) => unknown;
type Setter = (m: SettingsManager, args: Json[]) => unknown;

function modelArg(value: Json | undefined): Model | undefined {
  if (value === null || value === undefined || typeof value !== "object" || Array.isArray(value)) {
    return undefined;
  }
  return { provider: str(value["provider"]), id: str(value["id"]) };
}

const str = (value: Json | undefined): string =>
  typeof value === "string" ? value : JSON.stringify(value ?? null);
const optString = (value: Json | undefined): string | undefined =>
  value === null || value === undefined ? undefined : str(value);
const optStrings = (value: Json | undefined): string[] | undefined =>
  Array.isArray(value) ? value.map((item) => str(item)) : undefined;
const optBool = (value: Json | undefined): boolean | undefined =>
  typeof value === "boolean" ? value : undefined;
const asNever = (value: Json | undefined): never => value as never;

/** Every SettingsManager getter at 23b38e60, by its upstream name without `get`. */
const SETTINGS_GETTERS: Record<string, Getter> = {
  settings: (m) => m.getSettings(),
  globalSettings: (m) => m.getGlobalSettings(),
  projectSettings: (m) => m.getProjectSettings(),
  isProjectTrusted: (m) => m.isProjectTrusted(),
  lastChangelogVersion: (m) => m.getLastChangelogVersion(),
  radiusIntroShown: (m) => m.getRadiusIntroShown(),
  extensionChangelogVersion: (m, a) => m.getExtensionChangelogVersion(str(a[0])),
  sessionDir: (m) => m.getSessionDir(),
  defaultProvider: (m) => m.getDefaultProvider(),
  defaultModel: (m) => m.getDefaultModel(),
  steeringMode: (m) => m.getSteeringMode(),
  followUpMode: (m) => m.getFollowUpMode(),
  themeSetting: (m) => m.getThemeSetting(),
  theme: (m) => m.getTheme(),
  defaultThinkingLevel: (m) => m.getDefaultThinkingLevel(),
  modelThinkingLevel: (m, a) => m.getModelThinkingLevel(str(a[0]), str(a[1])),
  allModelThinkingLevels: (m) => m.getAllModelThinkingLevels(),
  transport: (m) => m.getTransport(),
  sessionShareDestination: (m) => m.getSessionShareDestination(),
  compactionEnabled: (m) => m.getCompactionEnabled(),
  compactionReserveTokens: (m, a) => m.getCompactionReserveTokens(modelArg(a[0])),
  compactionKeepRecentTokens: (m, a) => m.getCompactionKeepRecentTokens(modelArg(a[0])),
  compactionSettings: (m, a) => m.getCompactionSettings(modelArg(a[0])),
  branchSummarySettings: (m) => m.getBranchSummarySettings(),
  branchSummarySkipPrompt: (m) => m.getBranchSummarySkipPrompt(),
  retryEnabled: (m) => m.getRetryEnabled(),
  retrySettings: (m) => m.getRetrySettings(),
  httpIdleTimeoutMs: (m) => m.getHttpIdleTimeoutMs(),
  cacheWarmingMode: (m) => m.getCacheWarmingMode(),
  providerRetrySettings: (m) => m.getProviderRetrySettings(),
  websocketConnectTimeoutMs: (m) => m.getWebSocketConnectTimeoutMs(),
  hideThinkingBlock: (m) => m.getHideThinkingBlock(),
  externalEditorCommand: (m) => m.getExternalEditorCommand(),
  shellPath: (m) => m.getShellPath(),
  quietStartup: (m) => m.getQuietStartup(),
  defaultProjectTrust: (m) => m.getDefaultProjectTrust(),
  shellCommandPrefix: (m) => m.getShellCommandPrefix(),
  npmCommand: (m) => m.getNpmCommand(),
  collapseChangelog: (m) => m.getCollapseChangelog(),
  enableAnalytics: (m) => m.getEnableAnalytics(),
  trackingId: (m) => m.getTrackingId(),
  packages: (m) => m.getPackages(),
  extensionPaths: (m) => m.getExtensionPaths(),
  skillPaths: (m) => m.getSkillPaths(),
  promptTemplatePaths: (m) => m.getPromptTemplatePaths(),
  themePaths: (m) => m.getThemePaths(),
  enableSkillCommands: (m) => m.getEnableSkillCommands(),
  thinkingBudgets: (m) => m.getThinkingBudgets(),
  terminalCapabilityOverrides: (m) => m.getTerminalCapabilityOverrides(),
  showImages: (m) => m.getShowImages(),
  imageWidthCells: (m) => m.getImageWidthCells(),
  clearOnShrink: (m) => m.getClearOnShrink(),
  showTerminalProgress: (m) => m.getShowTerminalProgress(),
  tuiMode: (m) => m.getTuiMode(),
  fullscreenExitOutput: (m) => m.getFullscreenExitOutput(),
  fullscreenScrollbar: (m) => m.getFullscreenScrollbar(),
  fullscreenCopyOnSelect: (m) => m.getFullscreenCopyOnSelect(),
  fullscreenWheelScrollLines: (m) => m.getFullscreenWheelScrollLines(),
  imageAutoResize: (m) => m.getImageAutoResize(),
  blockImages: (m) => m.getBlockImages(),
  enabledModels: (m) => m.getEnabledModels(),
  defaultTools: (m) => m.getDefaultTools(),
  doubleEscapeAction: (m) => m.getDoubleEscapeAction(),
  treeFilterMode: (m) => m.getTreeFilterMode(),
  showHardwareCursor: (m) => m.getShowHardwareCursor(),
  editorPaddingX: (m) => m.getEditorPaddingX(),
  outputPad: (m) => m.getOutputPad(),
  autocompleteMaxVisible: (m) => m.getAutocompleteMaxVisible(),
  codeBlockIndent: (m) => m.getCodeBlockIndent(),
  mermaidRenderingMode: (m) => m.getMermaidRenderingMode(),
  warnings: (m) => m.getWarnings(),
  notices: (m) => m.getNotices(),
};

/** Getters that read the process environment; their cases set `env` (PI_* names map to OVO_*). */
const ENV_GETTERS = new Set(["externalEditorCommand", "clearOnShrink", "showHardwareCursor"]);

/** Every SettingsManager setter at 23b38e60, by its upstream name. `null` stands for undefined. */
const SETTINGS_SETTERS: Record<string, Setter> = {
  setLastChangelogVersion: (m, a) => m.setLastChangelogVersion(str(a[0])),
  setRadiusIntroShown: (m) => m.setRadiusIntroShown(),
  setExtensionChangelogVersion: (m, a) => m.setExtensionChangelogVersion(str(a[0]), str(a[1])),
  setDefaultProvider: (m, a) => m.setDefaultProvider(str(a[0])),
  setDefaultModel: (m, a) => m.setDefaultModel(str(a[0])),
  setDefaultModelAndProvider: (m, a) => m.setDefaultModelAndProvider(str(a[0]), str(a[1])),
  setSteeringMode: (m, a) => m.setSteeringMode(asNever(a[0])),
  setFollowUpMode: (m, a) => m.setFollowUpMode(asNever(a[0])),
  setTheme: (m, a) => m.setTheme(str(a[0])),
  setDefaultThinkingLevel: (m, a) => m.setDefaultThinkingLevel(asNever(a[0])),
  setModelThinkingLevel: (m, a) => m.setModelThinkingLevel(str(a[0]), str(a[1]), asNever(a[2])),
  removeModelThinkingLevel: (m, a) => m.removeModelThinkingLevel(str(a[0]), str(a[1])),
  setTransport: (m, a) => m.setTransport(asNever(a[0])),
  setSessionShareDestination: (m, a) => m.setSessionShareDestination(asNever(a[0])),
  setCompactionEnabled: (m, a) => m.setCompactionEnabled(a[0] === true),
  setRetryEnabled: (m, a) => m.setRetryEnabled(a[0] === true),
  setHttpIdleTimeoutMs: (m, a) => m.setHttpIdleTimeoutMs(Number(a[0])),
  setCacheWarmingMode: (m, a) => m.setCacheWarmingMode(asNever(a[0])),
  setHideThinkingBlock: (m, a) => m.setHideThinkingBlock(a[0] === true),
  setShellPath: (m, a) => m.setShellPath(optString(a[0])),
  setQuietStartup: (m, a) => m.setQuietStartup(asNever(a[0])),
  setDefaultProjectTrust: (m, a) => m.setDefaultProjectTrust(asNever(a[0])),
  setShellCommandPrefix: (m, a) => m.setShellCommandPrefix(optString(a[0])),
  setNpmCommand: (m, a) => m.setNpmCommand(optStrings(a[0])),
  setCollapseChangelog: (m, a) => m.setCollapseChangelog(a[0] === true),
  setEnableAnalytics: (m, a) => m.setEnableAnalytics(a[0] === true),
  getOrCreateDeviceId: (m) => m.getOrCreateDeviceId(),
  setPackages: (m, a) => m.setPackages(asNever(a[0])),
  setProjectPackages: (m, a) => m.setProjectPackages(asNever(a[0])),
  setExtensionPaths: (m, a) => m.setExtensionPaths(asNever(a[0])),
  setProjectExtensionPaths: (m, a) => m.setProjectExtensionPaths(asNever(a[0])),
  setSkillPaths: (m, a) => m.setSkillPaths(asNever(a[0])),
  setProjectSkillPaths: (m, a) => m.setProjectSkillPaths(asNever(a[0])),
  setPromptTemplatePaths: (m, a) => m.setPromptTemplatePaths(asNever(a[0])),
  setProjectPromptTemplatePaths: (m, a) => m.setProjectPromptTemplatePaths(asNever(a[0])),
  setThemePaths: (m, a) => m.setThemePaths(asNever(a[0])),
  setProjectThemePaths: (m, a) => m.setProjectThemePaths(asNever(a[0])),
  setEnableSkillCommands: (m, a) => m.setEnableSkillCommands(a[0] === true),
  setShowImages: (m, a) => m.setShowImages(a[0] === true),
  setImageWidthCells: (m, a) => m.setImageWidthCells(Number(a[0])),
  setClearOnShrink: (m, a) => m.setClearOnShrink(a[0] === true),
  setShowTerminalProgress: (m, a) => m.setShowTerminalProgress(a[0] === true),
  setTuiMode: (m, a) => m.setTuiMode(asNever(a[0])),
  setFullscreenExitOutput: (m, a) => m.setFullscreenExitOutput(asNever(a[0])),
  setFullscreenScrollbar: (m, a) => m.setFullscreenScrollbar(asNever(a[0])),
  setFullscreenCopyOnSelect: (m, a) => m.setFullscreenCopyOnSelect(a[0] === true),
  setFullscreenWheelScrollLines: (m, a) => m.setFullscreenWheelScrollLines(asNever(a[0])),
  setImageAutoResize: (m, a) => m.setImageAutoResize(a[0] === true),
  setBlockImages: (m, a) => m.setBlockImages(a[0] === true),
  setEnabledModels: (m, a) => m.setEnabledModels(optStrings(a[0])),
  setDoubleEscapeAction: (m, a) => m.setDoubleEscapeAction(asNever(a[0])),
  setTreeFilterMode: (m, a) => m.setTreeFilterMode(asNever(a[0])),
  setShowHardwareCursor: (m, a) => m.setShowHardwareCursor(a[0] === true),
  setEditorPaddingX: (m, a) => m.setEditorPaddingX(Number(a[0])),
  setOutputPad: (m, a) => m.setOutputPad(asNever(a[0])),
  setAutocompleteMaxVisible: (m, a) => m.setAutocompleteMaxVisible(Number(a[0])),
  setMermaidRenderingMode: (m, a) => m.setMermaidRenderingMode(asNever(a[0])),
  setWarnings: (m, a) => m.setWarnings(asNever(a[0])),
  setNotice: (m, a) => m.setNotice(asNever(a[0]), a[1] === true),
};

type SettingsInput = {
  /** `files` (SettingsManager.create over $ROOT/agent and $ROOT/project) or `inMemory`. */
  init?: "files" | "inMemory";
  files?: { global?: string; project?: string };
  inMemory?: JsonObject;
  trusted?: boolean;
  /** Whether $ROOT/project/.pi exists before the case starts (default true). */
  projectConfigDir?: boolean;
  steps: Step[];
};

/** The manager's recorded diagnostics, read without draining them. */
function pendingErrors(manager: SettingsManager): number {
  return (manager as unknown as { errors: unknown[] }).errors.length;
}

function errorsSince(manager: SettingsManager, before: number): Json {
  const { errors } = manager as unknown as { errors: Array<{ scope: string; error: Error }> };
  return errors.slice(before).map((e) => ({ scope: e.scope, message: e.error.message }));
}

async function runSettings(input: SettingsInput): Promise<Json[]> {
  const { root, roots } = makeRoot();
  try {
    const agentDir = join(root, "agent");
    const cwd = join(root, "project");
    const globalPath = join(agentDir, "settings.json");
    const projectPath = join(cwd, ".pi", "settings.json");
    mkdirSync(agentDir, { recursive: true });
    mkdirSync(input.projectConfigDir === false ? cwd : dirname(projectPath), { recursive: true });
    if (input.files?.global !== undefined) {
      writeFileSync(globalPath, input.files.global, "utf8");
    }
    if (input.files?.project !== undefined) {
      writeFileSync(projectPath, input.files.project, "utf8");
    }
    uuidCounter = 0;
    const create = (trusted: boolean | undefined): SettingsManager =>
      input.init === "inMemory"
        ? SettingsManager.inMemory(input.inMemory, { projectTrusted: trusted ?? true })
        : SettingsManager.create(cwd, agentDir, { projectTrusted: trusted ?? true });
    let manager = create(input.trusted);
    const results: Json[] = [];
    let lastFiles = "";
    for (const step of input.steps) {
      const before = uuidCounter;
      const out: JsonObject = {};
      switch (step.op) {
        case "get": {
          const name = str(step["name"]);
          const getter = SETTINGS_GETTERS[name];
          if (!getter) {
            throw new Error(`unknown getter ${name}`);
          }
          if (ENV_GETTERS.has(name) && step["env"] === undefined) {
            throw new Error(`${name} reads the environment; give the step an env`);
          }
          const current = manager;
          try {
            out["value"] = toJson(
              withEnv(step["env"] as Record<string, string> | undefined, () =>
                getter(current, (step["args"] as Json[] | undefined) ?? []),
              ),
            );
          } catch (error) {
            out["error"] = errorMessage(error);
          }
          break;
        }
        case "set": {
          const name = str(step["name"]);
          const setter = SETTINGS_SETTERS[name];
          if (!setter) {
            throw new Error(`unknown setter ${name}`);
          }
          const errorsBefore = pendingErrors(manager);
          try {
            const value = setter(manager, (step["args"] as Json[] | undefined) ?? []);
            if (value !== undefined) {
              out["value"] = toJson(value);
            }
          } catch (error) {
            out["thrown"] = errorMessage(error);
          }
          await manager.flush();
          const writeErrors = errorsSince(manager, errorsBefore);
          if (Array.isArray(writeErrors) && writeErrors.length > 0) {
            out["writeErrors"] = writeErrors;
          }
          break;
        }
        case "applyOverrides":
          manager.applyOverrides(step["overrides"] as never);
          break;
        case "setProjectTrusted":
          manager.setProjectTrusted(step["trusted"] === true);
          break;
        case "reload":
          await manager.reload();
          break;
        case "recreate":
          manager = create(optBool(step["trusted"]));
          break;
        case "drainErrors":
          out["errors"] = manager.drainErrors().map((e) => ({
            scope: e.scope,
            path: e.path ?? null,
            message: e.error.message,
            diagnostic:
              e.path !== undefined && e.path !== ""
                ? `Invalid settings file ${e.path}: ${e.error.message}`
                : `Invalid ${e.scope} settings: ${e.error.message}`,
          }));
          break;
        case "writeFile":
          makeEntry(step["scope"] === "global" ? globalPath : projectPath, str(step["content"]));
          break;
        case "deleteFile":
          rmSync(step["scope"] === "global" ? globalPath : projectPath, { force: true });
          break;
        case "removeProjectConfigDir":
          rmSync(dirname(projectPath), { recursive: true, force: true });
          break;
        default:
          throw new Error(`unknown op ${step.op}`);
      }
      if (uuidCounter > before) {
        out["uuids"] = Array.from({ length: uuidCounter - before }, (_, i) =>
          counterUuid(before + i + 1),
        );
      }
      const files = {
        global: fileSnapshot(globalPath, false),
        project: fileSnapshot(projectPath, false),
        projectConfigDir: existsSync(dirname(projectPath)),
      };
      if (j(files) !== lastFiles) {
        out["files"] = files;
      }
      lastFiles = j(files);
      results.push(record(out, roots));
    }
    return results;
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

const get = (name: string, args?: Json[], env?: Record<string, string>): Step => ({
  op: "get",
  name,
  ...(args ? { args } : {}),
  ...(env ? { env } : {}),
});
const set = (name: string, ...args: Json[]): Step => ({ op: "set", name, args });
const write = (scope: "global" | "project", content: string): Step => ({
  op: "writeFile",
  scope,
  content,
});
const MODEL = { provider: "provider", id: "family/model" };
const MODEL_KEY = "provider/family/model";

type Scenario<T> = { name: string; upstream: string; input: T; classes?: string[] };
const SM = "settings-manager.test.ts";
const SMB = "settings-manager-bug.test.ts";
const SMC = "settings-manager-compaction.test.ts";

const SETTINGS_SCENARIOS: Array<Scenario<SettingsInput>> = [
  {
    name: "external/enabled-models-survive-thinking-level",
    upstream: `${SM}: should preserve enabledModels when changing thinking level`,
    input: {
      files: { global: j({ theme: "dark", defaultModel: "claude-sonnet" }) },
      steps: [
        write(
          "global",
          pretty({
            theme: "dark",
            defaultModel: "claude-sonnet",
            enabledModels: ["claude-opus-4-5", "gpt-5.2-codex"],
          }),
        ),
        set("setDefaultThinkingLevel", "high"),
      ],
    },
  },
  {
    name: "external/custom-settings-survive-theme",
    upstream: `${SM}: should preserve custom settings when changing theme`,
    input: {
      files: { global: j({ defaultModel: "claude-sonnet" }) },
      steps: [
        write(
          "global",
          pretty({
            defaultModel: "claude-sonnet",
            shellPath: "/bin/zsh",
            extensions: ["/path/to/extension.ts"],
          }),
        ),
        set("setTheme", "light"),
      ],
    },
  },
  {
    name: "external/in-memory-wins-for-same-key",
    upstream: `${SM}: should let in-memory changes override file changes for same key`,
    input: {
      files: { global: j({ theme: "dark" }) },
      steps: [
        write("global", pretty({ theme: "dark", defaultThinkingLevel: "low" })),
        set("setDefaultThinkingLevel", "high"),
      ],
    },
  },
  {
    name: "device-id/global-and-reused",
    upstream: `${SM}: creates one global device ID and reuses it in later processes`,
    input: {
      files: { global: j({ theme: "dark" }), project: j({ deviceId: "project-device" }) },
      steps: [
        set("getOrCreateDeviceId"),
        set("getOrCreateDeviceId"),
        { op: "recreate" },
        set("getOrCreateDeviceId"),
      ],
    },
  },
  {
    name: "packages/local-extensions-stay-extensions",
    upstream: `${SM}: should keep local-only extensions in extensions array`,
    input: {
      files: { global: j({ extensions: ["/local/ext.ts", "./relative/ext.ts"] }) },
      steps: [get("packages"), get("extensionPaths")],
    },
  },
  {
    name: "packages/filtering-objects",
    upstream: `${SM}: should handle packages with filtering objects`,
    input: {
      files: {
        global: j({
          packages: [
            "npm:simple-pkg",
            { source: "npm:shitty-extensions", extensions: ["extensions/oracle.ts"], skills: [] },
          ],
        }),
      },
      steps: [get("packages")],
    },
  },
  {
    name: "notices/defaults-filled",
    upstream: `${SM}: fills in defaults for unset notices`,
    input: {
      init: "inMemory",
      inMemory: { notices: { cacheMisses: true } },
      steps: [get("notices")],
    },
  },
  {
    name: "notices/legacy-show-cache-miss-notices",
    upstream: `${SM}: migrates showCacheMissNotices to every notice and drops it on save`,
    classes: ["no-migrations"],
    input: {
      files: { global: j({ showCacheMissNotices: false }) },
      steps: [get("notices"), set("setNotice", "reasoningDrops", true), { op: "drainErrors" }],
    },
  },
  {
    name: "notices/toggle-writes-one-key",
    upstream: `${SM}: writes only the toggled notice to global settings`,
    input: {
      files: { project: j({ notices: { cacheMisses: false } }) },
      steps: [set("setNotice", "cacheWarming", false), get("notices")],
    },
  },
  {
    name: "notices/set-notices-win-over-legacy",
    upstream: `${SM}: keeps notices already set over the legacy setting`,
    classes: ["no-migrations"],
    input: {
      files: { global: j({ showCacheMissNotices: true, notices: { cacheWarming: false } }) },
      steps: [get("notices"), { op: "drainErrors" }],
    },
  },
  {
    name: "reload/global-from-disk",
    upstream: `${SM}: should reload global settings from disk`,
    input: {
      files: { global: j({ theme: "dark", extensions: ["/before.ts"] }) },
      steps: [
        write(
          "global",
          j({ theme: "light", extensions: ["/after.ts"], defaultModel: "claude-sonnet" }),
        ),
        { op: "reload" },
        get("theme"),
        get("extensionPaths"),
        get("defaultModel"),
      ],
    },
  },
  {
    name: "reload/invalid-file-keeps-previous",
    upstream: `${SM}: should keep previous settings and report the file path when the file is invalid`,
    classes: ["engine-error-text"],
    input: {
      files: { global: j({ theme: "dark" }) },
      steps: [
        write("global", "{ invalid json"),
        { op: "reload" },
        get("theme"),
        { op: "drainErrors" },
      ],
    },
  },
  {
    name: "theme/slash-separated-automatic-theme",
    upstream: `${SM}: stores slash-separated automatic theme settings separately from fixed theme names`,
    input: {
      files: { global: j({ theme: "light/dark" }) },
      steps: [get("theme"), get("themeSetting"), set("setTheme", "solarized-light/tokyo-night")],
    },
  },
  {
    name: "errors/drain-load-errors",
    upstream: `${SM}: should collect and clear load errors via drainErrors`,
    classes: ["engine-error-text"],
    input: {
      files: { global: "{ invalid global json", project: "{ invalid project json" },
      steps: [{ op: "drainErrors" }, { op: "drainErrors" }],
    },
  },
  {
    name: "errors/diagnostic-includes-path",
    upstream:
      "settings-diagnostics.test.ts: includes the settings file path for file-backed storage",
    classes: ["engine-error-text"],
    input: { files: { global: "{" }, steps: [{ op: "drainErrors" }] },
  },
  {
    name: "trust/untrusted-skips-project",
    upstream: `${SM}: should skip project settings when project is not trusted`,
    input: {
      files: { global: j({ theme: "global" }), project: j({ theme: "project" }) },
      trusted: false,
      steps: [get("isProjectTrusted"), get("theme"), get("projectSettings")],
    },
  },
  {
    name: "trust/reload-project-after-trust",
    upstream: `${SM}: should reload project settings after trust changes to true`,
    input: {
      files: { global: j({ theme: "global" }), project: j({ theme: "project" }) },
      trusted: false,
      steps: [{ op: "setProjectTrusted", trusted: true }, get("isProjectTrusted"), get("theme")],
    },
  },
  {
    name: "trust/untrusted-project-write-throws",
    upstream: `${SM}: should fail project settings writes when project is not trusted`,
    input: {
      files: { project: j({ packages: ["npm:existing"] }) },
      trusted: false,
      steps: [set("setProjectPackages", ["npm:new"]), get("projectSettings")],
    },
  },
  {
    name: "trust/default-project-trust-global-only",
    upstream: `${SM}: should read default project trust from global settings only`,
    input: {
      files: {
        global: j({ defaultProjectTrust: "always" }),
        project: j({ defaultProjectTrust: "never" }),
      },
      steps: [get("defaultProjectTrust")],
    },
  },
  {
    name: "trust/invalid-default-project-trust-is-ask",
    upstream: `${SM}: should default invalid project trust settings to ask`,
    input: {
      files: { global: j({ defaultProjectTrust: "sometimes" }) },
      steps: [get("defaultProjectTrust")],
    },
  },
  {
    name: "project-dir/not-created-by-reads",
    upstream: `${SM}: should not create .pi folder when only reading project settings`,
    input: {
      files: { global: j({ theme: "dark" }) },
      projectConfigDir: false,
      steps: [get("theme")],
    },
  },
  {
    name: "project-dir/created-by-project-writes",
    upstream: `${SM}: should create .pi folder when writing project settings`,
    input: {
      files: { global: j({ theme: "dark" }) },
      projectConfigDir: false,
      steps: [set("setProjectPackages", [{ source: "npm:test-pkg" }])],
    },
  },
  {
    name: "terminal/capability-overrides-false",
    upstream: `${SM}: maps explicit values and omits auto values`,
    input: {
      init: "inMemory",
      inMemory: { terminal: { images: false, trueColor: false, hyperlinks: false } },
      steps: [get("terminalCapabilityOverrides")],
    },
  },
  {
    name: "terminal/capability-overrides-explicit",
    upstream: `${SM}: maps explicit values and omits auto values`,
    input: {
      init: "inMemory",
      inMemory: { terminal: { images: "kitty", trueColor: true, hyperlinks: true } },
      steps: [get("terminalCapabilityOverrides")],
    },
  },
  {
    name: "terminal/capability-overrides-auto",
    upstream: `${SM}: maps explicit values and omits auto values`,
    input: {
      init: "inMemory",
      inMemory: { terminal: { images: "auto", trueColor: "auto", hyperlinks: "auto" } },
      steps: [get("terminalCapabilityOverrides")],
    },
  },
  {
    name: "retry/defaults",
    upstream: `${SM}: defaults and overrides agent retry delay cap`,
    input: { init: "inMemory", inMemory: {}, steps: [get("retrySettings")] },
  },
  {
    name: "retry/overrides",
    upstream: `${SM}: defaults and overrides agent retry delay cap`,
    input: {
      init: "inMemory",
      inMemory: {
        retry: { enabled: true, maxRetries: 10, baseDelayMs: 500, maxAgentDelayMs: 5000 },
      },
      steps: [get("retrySettings")],
    },
  },
  {
    name: "http-idle/default",
    upstream: `${SM}: should default to 5 minutes`,
    input: { steps: [get("httpIdleTimeoutMs")] },
  },
  {
    name: "http-idle/merged",
    upstream: `${SM}: should use merged global and project settings`,
    input: {
      files: { global: j({ httpIdleTimeoutMs: 300000 }), project: j({ httpIdleTimeoutMs: 0 }) },
      steps: [get("httpIdleTimeoutMs")],
    },
  },
  {
    name: "http-idle/invalid",
    upstream: `${SM}: should reject invalid timeout values`,
    input: { files: { global: j({ httpIdleTimeoutMs: -1 }) }, steps: [get("httpIdleTimeoutMs")] },
  },
  {
    name: "cache-warming/global-only",
    upstream: `${SM}: defaults to idle and ignores project settings`,
    input: {
      steps: [
        get("cacheWarmingMode"),
        write("project", j({ cacheWarming: "streaming" })),
        { op: "recreate" },
        get("cacheWarmingMode"),
        write("global", j({ cacheWarming: "streaming" })),
        { op: "recreate" },
        get("cacheWarmingMode"),
        write("global", j({ cacheWarming: "bogus" })),
        { op: "recreate" },
        get("cacheWarmingMode"),
      ],
    },
  },
  {
    name: "cache-warming/persisted",
    upstream: `${SM}: persists the mode globally`,
    input: {
      steps: [set("setCacheWarmingMode", "off"), { op: "recreate" }, get("cacheWarmingMode")],
    },
  },
  {
    name: "external-editor/precedence",
    upstream: `${SM}: should resolve editor commands by precedence`,
    input: {
      init: "inMemory",
      inMemory: { externalEditor: "code --wait" },
      steps: [
        get("externalEditorCommand", undefined, { VISUAL: "vim", EDITOR: "nano" }),
        { op: "applyOverrides", overrides: { externalEditor: "   " } },
        get("externalEditorCommand", undefined, { VISUAL: "vim", EDITOR: "nano" }),
        get("externalEditorCommand", undefined, { EDITOR: "emacs" }),
      ],
    },
  },
  {
    name: "external-editor/platform-default",
    upstream: `${SM}: should fall back to platform defaults (this platform; win32 in Rust unit test)`,
    input: { init: "inMemory", inMemory: {}, steps: [get("externalEditorCommand", undefined, {})] },
  },
  {
    name: "tui-mode/default-and-persist",
    upstream: `${SM}: defaults to fullscreen and persists regular mode`,
    input: { steps: [get("tuiMode"), set("setTuiMode", "regular"), get("tuiMode")] },
  },
  {
    name: "tui-mode/unsupported",
    upstream: `${SM}: falls back to fullscreen for unsupported values`,
    input: { files: { global: j({ tuiMode: "other" }) }, steps: [get("tuiMode")] },
  },
  {
    name: "tui-mode/old-ui-mode-ignored",
    upstream: `${SM}: does not recognize the old uiMode setting`,
    input: { files: { global: j({ uiMode: "regular" }) }, steps: [get("tuiMode")] },
  },
  {
    name: "fullscreen/validate-and-persist",
    upstream: `${SM}: validates and persists fullscreen settings`,
    input: {
      steps: [
        get("fullscreenExitOutput"),
        get("fullscreenScrollbar"),
        get("fullscreenCopyOnSelect"),
        set("setFullscreenExitOutput", "resume-hint"),
        set("setFullscreenScrollbar", "hidden"),
        set("setFullscreenCopyOnSelect", false),
        write("global", j({ fullscreenExitOutput: "nothing", fullscreenScrollbar: "sometimes" })),
        { op: "recreate" },
        get("fullscreenExitOutput"),
        get("fullscreenScrollbar"),
        get("fullscreenCopyOnSelect"),
      ],
    },
  },
  {
    name: "fullscreen/wheel-scroll-lines",
    upstream: `${SM}: persists fullscreen wheel scroll lines`,
    input: {
      steps: [
        get("fullscreenWheelScrollLines"),
        set("setFullscreenWheelScrollLines", 3),
        ...[7.9, 0, 1000, "fast", null].flatMap((value) => [
          write("global", j({ fullscreenWheelScrollLines: value })),
          { op: "recreate" },
          get("fullscreenWheelScrollLines"),
        ]),
      ],
    },
  },
  {
    name: "output-pad/default-and-persist",
    upstream: `${SM}: should default to 1 and persist binary values`,
    input: { steps: [get("outputPad"), set("setOutputPad", 0), get("outputPad")] },
  },
  {
    name: "output-pad/unsupported",
    upstream: `${SM}: should treat unsupported outputPad values as default padding`,
    input: { files: { global: j({ outputPad: 2 }) }, steps: [get("outputPad")] },
  },
  {
    name: "mermaid/default-and-persist",
    upstream: `${SM}: defaults to streaming and persists rendering modes`,
    input: {
      steps: [
        get("mermaidRenderingMode"),
        set("setMermaidRenderingMode", "final"),
        get("mermaidRenderingMode"),
      ],
    },
  },
  {
    name: "mermaid/unsupported",
    upstream: `${SM}: falls back to streaming for unsupported values`,
    input: {
      files: { global: j({ markdown: { mermaid: "sometimes" } }) },
      steps: [get("mermaidRenderingMode")],
    },
  },
  {
    name: "shell-command-prefix/loaded",
    upstream: `${SM}: should load shellCommandPrefix from settings`,
    input: {
      files: { global: j({ shellCommandPrefix: "shopt -s expand_aliases" }) },
      steps: [get("shellCommandPrefix")],
    },
  },
  {
    name: "shell-command-prefix/unset",
    upstream: `${SM}: should return undefined when shellCommandPrefix is not set`,
    input: { files: { global: j({ theme: "dark" }) }, steps: [get("shellCommandPrefix")] },
  },
  {
    name: "shell-command-prefix/preserved-by-unrelated-save",
    upstream: `${SM}: should preserve shellCommandPrefix when saving unrelated settings`,
    input: {
      files: { global: j({ shellCommandPrefix: "shopt -s expand_aliases" }) },
      steps: [set("setTheme", "light")],
    },
  },
  {
    name: "default-tools/global-then-project-replaces",
    upstream: `${SM}: loads global defaults and lets project settings replace them`,
    input: {
      files: { global: j({ defaultTools: ["read", "bash"] }) },
      steps: [
        get("defaultTools"),
        write("project", j({ defaultTools: ["grep"] })),
        { op: "recreate" },
        get("defaultTools"),
      ],
    },
  },
  {
    name: "default-tools/empty-list-preserved",
    upstream: `${SM}: preserves an empty tool list`,
    input: { init: "inMemory", inMemory: { defaultTools: [] }, steps: [get("defaultTools")] },
  },
  {
    name: "default-tools/unset",
    upstream: `${SM}: preserves an empty tool list`,
    input: { init: "inMemory", inMemory: {}, steps: [get("defaultTools")] },
  },
  {
    name: "default-tools/modifiers-on-defaults",
    upstream: `${SM}: applies +name and -name to the default selection`,
    input: {
      init: "inMemory",
      inMemory: { defaultTools: ["+codemode", "-write"] },
      steps: [get("defaultTools")],
    },
  },
  {
    name: "default-tools/modifiers-on-plain",
    upstream: `${SM}: applies +name and -name to the default selection`,
    input: {
      init: "inMemory",
      inMemory: { defaultTools: ["read", "+grep", "+read"] },
      steps: [get("defaultTools")],
    },
  },
  {
    name: "default-tools/project-modifiers-on-global",
    upstream: `${SM}: layers project modifiers on top of the global selection`,
    input: {
      files: {
        global: j({ defaultTools: ["read", "bash", "+codemode"] }),
        project: j({ defaultTools: ["-codemode", "+tool_search"] }),
      },
      steps: [
        get("defaultTools"),
        { op: "applyOverrides", overrides: { defaultTools: ["+codemode"] } },
        get("defaultTools"),
      ],
    },
  },
  {
    name: "default-tools/project-modifiers-on-builtins",
    upstream: `${SM}: applies project modifiers to the built-in defaults without a global setting`,
    input: { files: { project: j({ defaultTools: ["+codemode"] }) }, steps: [get("defaultTools")] },
  },
  {
    name: "default-tools/non-strings-filtered",
    upstream: "lane",
    input: {
      files: { global: j({ defaultTools: ["read", 7, "+write"] }) },
      steps: [get("defaultTools"), get("settings")],
    },
  },
  {
    name: "session-dir/unset",
    upstream: `${SM}: should return undefined when not set`,
    input: { files: { global: j({ theme: "dark" }) }, steps: [get("sessionDir")] },
  },
  {
    name: "session-dir/global",
    upstream: `${SM}: should return global sessionDir`,
    input: { files: { global: j({ sessionDir: "/tmp/sessions" }) }, steps: [get("sessionDir")] },
  },
  {
    name: "session-dir/project-overrides",
    upstream: `${SM}: should return project sessionDir, overriding global`,
    input: {
      files: {
        global: j({ sessionDir: "/global/sessions" }),
        project: j({ sessionDir: "./sessions" }),
      },
      steps: [get("sessionDir")],
    },
  },
  {
    name: "session-dir/tilde",
    upstream: `${SM}: should expand ~ in sessionDir`,
    input: { files: { global: j({ sessionDir: "~/sessions" }) }, steps: [get("sessionDir")] },
  },
  {
    name: "shell-path/unset",
    upstream: `${SM}: should return undefined when not set`,
    input: { files: { global: j({ theme: "dark" }) }, steps: [get("shellPath")] },
  },
  {
    name: "shell-path/absolute",
    upstream: `${SM}: should return an absolute shellPath unchanged`,
    input: { files: { global: j({ shellPath: "/bin/zsh" }) }, steps: [get("shellPath")] },
  },
  {
    name: "shell-path/tilde",
    upstream: `${SM}: should expand ~ in shellPath`,
    input: {
      files: { global: j({ shellPath: "~/.local/bin/agent-shell-sandbox" }) },
      steps: [get("shellPath")],
    },
  },
  {
    name: "shell-path/bare-tilde",
    upstream: `${SM}: should expand a bare ~ in shellPath`,
    input: { files: { global: j({ shellPath: "~" }) }, steps: [get("shellPath")] },
  },
  {
    name: "external/packages-edit-survives",
    upstream: `${SMB}: should preserve file changes to packages array when changing unrelated setting`,
    input: {
      files: { global: j({ theme: "dark", packages: ["npm:pi-mcp-adapter"] }) },
      steps: [
        get("packages"),
        write("global", pretty({ theme: "dark", packages: [] })),
        set("setTheme", "light"),
      ],
    },
  },
  {
    name: "external/extensions-edit-survives",
    upstream: `${SMB}: should preserve file changes to extensions array when changing unrelated setting`,
    input: {
      files: { global: j({ theme: "dark", extensions: ["/old/extension.ts"] }) },
      steps: [
        write("global", pretty({ theme: "dark", extensions: ["/new/extension.ts"] })),
        set("setDefaultThinkingLevel", "high"),
      ],
    },
  },
  {
    name: "external/project-edit-survives",
    upstream: `${SMB}: should preserve external project settings changes when updating unrelated project field`,
    input: {
      files: { project: j({ extensions: ["./old-extension.ts"], prompts: ["./old-prompt.md"] }) },
      steps: [
        write(
          "project",
          pretty({ extensions: ["./old-extension.ts"], prompts: ["./new-prompt.md"] }),
        ),
        set("setProjectExtensionPaths", ["./updated-extension.ts"]),
      ],
    },
  },
  {
    name: "external/project-in-memory-wins",
    upstream: `${SMB}: should let in-memory project changes override external changes for the same project field`,
    input: {
      files: { project: j({ extensions: ["./initial-extension.ts"] }) },
      steps: [
        write("project", pretty({ extensions: ["./external-extension.ts"] })),
        set("setProjectExtensionPaths", ["./in-memory-extension.ts"]),
      ],
    },
  },
  {
    name: "compaction/defaults",
    upstream: `${SMC}: uses defaults without compaction settings`,
    input: {
      init: "inMemory",
      inMemory: {},
      steps: [get("compactionSettings"), get("compactionSettings", [MODEL])],
    },
  },
  {
    name: "compaction/fields-independent",
    upstream: `${SMC}: resolves each field independently and keeps individual getters consistent`,
    input: {
      init: "inMemory",
      inMemory: {
        compaction: {
          reserveTokens: 8192,
          keepRecentTokens: 10000,
          modelOverrides: { [MODEL_KEY]: { reserveTokens: 400000 } },
        },
      },
      steps: [
        get("compactionSettings", [MODEL]),
        get("compactionReserveTokens", [MODEL]),
        get("compactionKeepRecentTokens", [MODEL]),
        get("compactionSettings"),
        {
          op: "applyOverrides",
          overrides: {
            compaction: { modelOverrides: { [MODEL_KEY]: { keepRecentTokens: 30000 } } },
          },
        },
        get("compactionKeepRecentTokens", [MODEL]),
        get("compactionReserveTokens", [MODEL]),
      ],
    },
  },
  {
    name: "compaction/missing-fields-default",
    upstream: `${SMC}: falls back to built-in defaults for missing fields`,
    input: {
      init: "inMemory",
      inMemory: { compaction: { modelOverrides: { [MODEL_KEY]: { keepRecentTokens: 1024 } } } },
      steps: [get("compactionSettings", [MODEL])],
    },
  },
  {
    name: "compaction/exact-model-keys",
    upstream: `${SMC}: matches exact provider/model IDs, including IDs containing slashes`,
    input: {
      init: "inMemory",
      inMemory: {
        compaction: {
          modelOverrides: {
            [MODEL_KEY]: { reserveTokens: 400000 },
            "provider/*": { reserveTokens: 1 },
            "family/model": { reserveTokens: 2 },
          },
        },
      },
      steps: [
        get("compactionReserveTokens", [MODEL]),
        get("compactionSettings", [{ provider: "other", id: "family/model" }]),
        get("compactionSettings", [{ provider: "provider", id: "other" }]),
        get("compactionSettings", [{ provider: "provider", id: "family/Model" }]),
      ],
    },
  },
  {
    name: "compaction/project-overrides-per-field",
    upstream: `${SMC}: merges project model overrides per field before resolving fallbacks`,
    input: {
      files: {
        global: j({
          compaction: {
            reserveTokens: 8192,
            modelOverrides: {
              [MODEL_KEY]: { reserveTokens: 400000, keepRecentTokens: 30000 },
              "provider/other": { keepRecentTokens: 4096 },
            },
          },
        }),
        project: j({
          compaction: {
            reserveTokens: 1024,
            modelOverrides: { [MODEL_KEY]: { keepRecentTokens: 2000 } },
          },
        }),
      },
      steps: [
        get("compactionSettings", [MODEL]),
        get("compactionSettings", [{ provider: "provider", id: "other" }]),
        { op: "reload" },
        get("compactionKeepRecentTokens", [MODEL]),
        { op: "setProjectTrusted", trusted: false },
        get("compactionKeepRecentTokens", [MODEL]),
      ],
    },
  },
  {
    name: "compaction/toggle-keeps-overrides",
    upstream: `${SMC}: keeps enabled global and preserves overrides when saving the toggle`,
    input: {
      files: {
        global: j({
          compaction: {
            modelOverrides: { [MODEL_KEY]: { enabled: false, reserveTokens: 400000 } },
          },
        }),
      },
      steps: [
        get("compactionSettings", [MODEL]),
        set("setCompactionEnabled", false),
        { op: "reload" },
        get("compactionSettings", [MODEL]),
      ],
    },
  },
  ...(["reserveTokens", "keepRecentTokens"] as const).flatMap((field) =>
    [null, -1, 1.5, "400000", true, {}, [], 9007199254740992].flatMap((value) => [
      {
        name: `compaction/invalid-override-${field}-${j(value)}`,
        upstream: `${SMC}: model override ${field} reports invalid token values: ${j(value)}`,
        input: {
          files: {
            global: j({ compaction: { modelOverrides: { [MODEL_KEY]: { [field]: value } } } }),
          },
          steps: [
            get("compactionSettings", [MODEL]),
            get("compactionSettings"),
            get("compactionSettings", [{ provider: "other", id: "family/model" }]),
          ],
        },
      },
      {
        name: `compaction/invalid-ordinary-${field}-${j(value)}`,
        upstream: `${SMC}: ordinary compaction.${field} reports invalid values even when a valid model override exists: ${j(value)}`,
        input: {
          files: {
            global: j({
              compaction: { [field]: value, modelOverrides: { [MODEL_KEY]: { [field]: 4096 } } },
            }),
          },
          steps: [get("compactionSettings"), get("compactionSettings", [MODEL])],
        },
      },
    ]),
  ),
  ...[null, false, 42, "invalid", []].map((entry) => ({
    name: `compaction/malformed-model-entry-${j(entry)}`,
    upstream: `${SMC}: reports malformed model entries: ${j(entry)}`,
    input: {
      files: { global: j({ compaction: { modelOverrides: { [MODEL_KEY]: entry } } }) },
      steps: [get("compactionSettings", [MODEL])],
    },
  })),
  {
    name: "compaction/zero-accepted",
    upstream: `${SMC}: accepts zero in ordinary settings and model overrides`,
    input: {
      init: "inMemory",
      inMemory: { compaction: { reserveTokens: 0, keepRecentTokens: 0 } },
      steps: [
        get("compactionSettings", [MODEL]),
        {
          op: "applyOverrides",
          overrides: {
            compaction: {
              reserveTokens: 1000,
              keepRecentTokens: 1000,
              modelOverrides: { [MODEL_KEY]: { reserveTokens: 0, keepRecentTokens: 0 } },
            },
          },
        },
        get("compactionSettings", [MODEL]),
      ],
    },
  },
  {
    name: "defaults/every-getter",
    upstream: "lane",
    input: {
      steps: [
        ...Object.keys(SETTINGS_GETTERS).map((name) =>
          get(name, undefined, ENV_GETTERS.has(name) ? {} : undefined),
        ),
        get("extensionChangelogVersion", ["pkg"]),
        get("modelThinkingLevel", ["anthropic", "claude"]),
        get("compactionReserveTokens", [{ provider: "anthropic", id: "claude" }]),
      ],
    },
  },
  {
    name: "env-getters/settings-then-env",
    upstream: "lane",
    input: {
      steps: [
        get("clearOnShrink", undefined, { PI_CLEAR_ON_SHRINK: "1" }),
        get("showHardwareCursor", undefined, { PI_HARDWARE_CURSOR: "1" }),
        get("showHardwareCursor", undefined, { PI_HARDWARE_CURSOR: "true" }),
        set("setClearOnShrink", false),
        set("setShowHardwareCursor", false),
        get("clearOnShrink", undefined, { PI_CLEAR_ON_SHRINK: "1" }),
        get("showHardwareCursor", undefined, { PI_HARDWARE_CURSOR: "1" }),
      ],
    },
  },
  {
    name: "legacy/all-five-forms",
    upstream: "lane (settings-manager.ts migrateSettings)",
    classes: ["no-migrations"],
    input: {
      files: {
        global: pretty({
          queueMode: "all",
          websockets: true,
          showCacheMissNotices: true,
          notices: { cacheWarming: false },
          skills: { enableSkillCommands: false, customDirectories: ["a", "b"] },
          retry: { maxDelayMs: 1234, provider: { timeoutMs: 10 } },
          unknownTop: { keep: [1, 2, { deep: "value" }] },
        }),
      },
      steps: [
        get("globalSettings"),
        get("steeringMode"),
        get("transport"),
        get("notices"),
        get("enableSkillCommands"),
        get("skillPaths"),
        get("providerRetrySettings"),
        { op: "drainErrors" },
        set("setTheme", "dark"),
      ],
    },
  },
  {
    name: "legacy/queue-mode-kept-when-steering-set",
    upstream: "lane (settings-manager.ts migrateSettings)",
    classes: ["no-migrations"],
    input: {
      files: {
        global: pretty({
          queueMode: "all",
          steeringMode: "one-at-a-time",
          websockets: false,
          transport: "sse",
        }),
      },
      steps: [
        get("globalSettings"),
        get("steeringMode"),
        { op: "drainErrors" },
        set("setTheme", "x"),
      ],
    },
  },
  {
    name: "merge/nested-objects-and-arrays",
    upstream: "lane",
    input: {
      files: {
        global: pretty({
          defaultModel: "a",
          compaction: { enabled: false, reserveTokens: 1 },
          terminal: { showImages: false, imageWidthCells: 10 },
          packages: ["g1"],
          unknown: { a: 1, b: 2 },
        }),
        project: pretty({
          defaultModel: "b",
          compaction: { reserveTokens: 2 },
          terminal: { imageWidthCells: 20 },
          packages: ["p1"],
          unknown: { b: 3, c: 4 },
        }),
      },
      steps: [
        get("settings"),
        get("defaultModel"),
        get("compactionSettings"),
        get("showImages"),
        get("imageWidthCells"),
        get("packages"),
      ],
    },
  },
  {
    name: "radius-intro-shown/persist-and-ill-typed",
    upstream: "lane (settings-manager.ts getRadiusIntroShown/setRadiusIntroShown)",
    input: {
      steps: [
        get("radiusIntroShown"),
        set("setRadiusIntroShown"),
        get("radiusIntroShown"),
        { op: "recreate" },
        get("radiusIntroShown"),
        write("global", pretty({ radiusIntroShown: false })),
        { op: "recreate" },
        get("radiusIntroShown"),
        write("global", pretty({ radiusIntroShown: "true" })),
        { op: "recreate" },
        get("radiusIntroShown"),
      ],
    },
  },
  {
    name: "writes/every-global-setter",
    upstream: "lane",
    input: {
      files: { global: pretty({ zeta: { keep: true }, theme: "old", terminal: { extra: 1 } }) },
      steps: [
        set("setLastChangelogVersion", "1.2.3"),
        set("setRadiusIntroShown"),
        set("setExtensionChangelogVersion", "ext-a", "0.1.0"),
        set("setExtensionChangelogVersion", "ext-b", "0.2.0"),
        set("setDefaultProvider", "anthropic"),
        set("setDefaultModel", "claude"),
        set("setDefaultModelAndProvider", "openai", "gpt"),
        set("setSteeringMode", "all"),
        set("setFollowUpMode", "all"),
        set("setTheme", "dark"),
        set("setDefaultThinkingLevel", "max"),
        set("setModelThinkingLevel", "openai", "gpt", "low"),
        set("setTransport", "websocket-cached"),
        set("setSessionShareDestination", "gist"),
        set("setCompactionEnabled", false),
        set("setRetryEnabled", false),
        set("setHttpIdleTimeoutMs", 1234.9),
        set("setCacheWarmingMode", "streaming"),
        set("setHideThinkingBlock", true),
        set("setShellPath", "~/bin/sh"),
        set("setShellPath", null),
        set("setQuietStartup", "header"),
        set("setDefaultProjectTrust", "never"),
        set("setShellCommandPrefix", "set -e"),
        set("setNpmCommand", ["pnpm"]),
        set("setNpmCommand", null),
        set("setCollapseChangelog", true),
        set("setEnableAnalytics", true),
        set("setEnableAnalytics", false),
        set("setEnableAnalytics", true),
        set("getOrCreateDeviceId"),
        set("setPackages", ["npm:a", { source: "git:b", autoload: false, skills: ["s"] }]),
        set("setExtensionPaths", ["./e.ts"]),
        set("setSkillPaths", ["./s"]),
        set("setPromptTemplatePaths", ["./p"]),
        set("setThemePaths", ["./t"]),
        set("setEnableSkillCommands", false),
        set("setShowImages", false),
        set("setImageWidthCells", 0.4),
        set("setClearOnShrink", true),
        set("setShowTerminalProgress", true),
        set("setTuiMode", "regular"),
        set("setFullscreenExitOutput", "resume-hint"),
        set("setFullscreenScrollbar", "always"),
        set("setFullscreenCopyOnSelect", false),
        set("setFullscreenWheelScrollLines", 500),
        set("setFullscreenWheelScrollLines", "auto"),
        set("setImageAutoResize", false),
        set("setBlockImages", true),
        set("setEnabledModels", ["a/*", "b"]),
        set("setDoubleEscapeAction", "fork"),
        set("setTreeFilterMode", "labeled-only"),
        set("setShowHardwareCursor", true),
        set("setEditorPaddingX", 99),
        set("setOutputPad", 0),
        set("setAutocompleteMaxVisible", 1),
        set("setMermaidRenderingMode", "off"),
        set("setWarnings", { anthropicExtraUsage: false, extra: 1 }),
        set("setNotice", "compactionCosts", true),
        set("setHttpIdleTimeoutMs", -1),
        get("settings"),
        get("radiusIntroShown"),
        get("trackingId"),
        get("editorPaddingX"),
        get("autocompleteMaxVisible"),
        get("imageWidthCells"),
        get("httpIdleTimeoutMs"),
        get("warnings"),
        get("allModelThinkingLevels"),
      ],
    },
  },
  {
    name: "writes/every-project-setter",
    upstream: "lane",
    input: {
      files: { project: pretty({ keep: 1, packages: ["old"] }) },
      steps: [
        set("setProjectPackages", ["new", { source: "s", autoload: false }]),
        set("setProjectExtensionPaths", ["./e.ts"]),
        set("setProjectSkillPaths", ["./s"]),
        set("setProjectPromptTemplatePaths", ["./p"]),
        set("setProjectThemePaths", ["./t"]),
        get("projectSettings"),
        get("packages"),
      ],
    },
  },
  {
    name: "writes/nested-key-merge-keeps-file-siblings",
    upstream: "lane",
    input: {
      files: {
        global: pretty({ terminal: { showImages: false, imageWidthCells: 10, extra: "x" } }),
      },
      steps: [
        set("setShowImages", true),
        write(
          "global",
          pretty({ terminal: { showImages: false, imageWidthCells: 99, extra: "y" } }),
        ),
        set("setImageWidthCells", 30),
        write("global", pretty({ other: 1 })),
        set("setNotice", "cacheMisses", true),
      ],
    },
  },
  {
    name: "writes/new-keys-append-in-modification-order",
    upstream: "lane",
    input: {
      files: { global: pretty({ b: 1, a: 2 }) },
      steps: [
        set("setTheme", "t"),
        set("setDefaultModel", "m"),
        { op: "deleteFile", scope: "global" },
        set("setLastChangelogVersion", "9"),
        set("setTheme", "u"),
      ],
    },
  },
  {
    name: "writes/load-error-scope-is-not-written",
    upstream: "lane",
    classes: ["engine-error-text"],
    input: {
      files: { global: "{ not json", project: pretty({ defaultModel: "p" }) },
      steps: [
        get("settings"),
        { op: "drainErrors" },
        set("setTheme", "x"),
        get("themeSetting"),
        write("global", pretty({ theme: "fixed" })),
        { op: "reload" },
        get("themeSetting"),
        set("setTheme", "y"),
      ],
    },
  },
  {
    name: "writes/bom-and-key-order",
    upstream: "lane",
    input: {
      files: {
        global: `\uFEFF${pretty({ zeta: 1, alpha: 2, theme: "x", "7": "int-key", nested: { z: 1, a: 2 } })}`,
      },
      steps: [get("globalSettings"), set("setTheme", "y"), set("setShowImages", true)],
    },
  },
  {
    name: "writes/empty-file-is-empty-settings",
    upstream: "lane",
    input: {
      files: { global: "" },
      steps: [get("globalSettings"), { op: "drainErrors" }, set("setTheme", "a")],
    },
  },
  {
    name: "thinking/model-levels",
    upstream: "lane",
    input: {
      steps: [
        set("setModelThinkingLevel", "anthropic", "claude", "high"),
        set("setModelThinkingLevel", "openai", "gpt", "low"),
        get("allModelThinkingLevels"),
        get("modelThinkingLevel", ["anthropic", "claude"]),
        set("removeModelThinkingLevel", "anthropic", "claude"),
        get("allModelThinkingLevels"),
        set("removeModelThinkingLevel", "openai", "gpt"),
        get("globalSettings"),
        set("removeModelThinkingLevel", "openai", "gpt"),
      ],
    },
  },
  {
    name: "coercions/getter-normalization",
    upstream: "lane",
    input: {
      files: {
        global: pretty({
          websocketConnectTimeoutMs: " Disabled ",
          httpIdleTimeoutMs: " 0x10 ",
          terminal: { imageWidthCells: "wide", images: "iterm2" },
          fullscreenWheelScrollLines: 7.5,
          treeFilterMode: "bogus",
          theme: "pkg/theme",
          quietStartup: "header",
          sessionShareDestination: "radius",
          steeringMode: "",
          transport: "websocket",
          notices: { cacheMisses: true },
          warnings: { anthropicExtraUsage: false },
          thinkingBudgets: { low: 100, high: 2000 },
          markdown: { codeBlockIndent: "\t" },
          npmCommand: ["npm", "--prefix", "x"],
          enabledModels: ["anthropic/*"],
          branchSummary: { reserveTokens: 1, skipPrompt: true },
          retry: { provider: { timeoutMs: 5, maxRetries: 2 } },
        }),
      },
      steps: [
        get("websocketConnectTimeoutMs"),
        get("httpIdleTimeoutMs"),
        get("imageWidthCells"),
        get("terminalCapabilityOverrides"),
        get("fullscreenWheelScrollLines"),
        get("treeFilterMode"),
        get("theme"),
        get("themeSetting"),
        get("quietStartup"),
        get("sessionShareDestination"),
        get("steeringMode"),
        get("transport"),
        get("notices"),
        get("warnings"),
        get("thinkingBudgets"),
        get("codeBlockIndent"),
        get("npmCommand"),
        get("enabledModels"),
        get("branchSummarySettings"),
        get("branchSummarySkipPrompt"),
        get("providerRetrySettings"),
      ],
    },
  },
  {
    name: "coercions/timeout-strings",
    upstream: "lane",
    input: {
      files: { global: pretty({ httpIdleTimeoutMs: "nope", websocketConnectTimeoutMs: "1e3" }) },
      steps: [get("httpIdleTimeoutMs"), get("websocketConnectTimeoutMs")],
    },
  },
  {
    name: "overrides/in-memory-only",
    upstream: "lane",
    input: {
      files: { global: pretty({ defaultModel: "a", terminal: { showImages: true } }) },
      steps: [
        {
          op: "applyOverrides",
          overrides: { defaultModel: "b", terminal: { imageWidthCells: 5 } },
        },
        get("settings"),
        get("globalSettings"),
        set("setTheme", "t"),
        get("settings"),
      ],
    },
  },
];

async function settingsCases(): Promise<Case[]> {
  const cases: Case[] = [];
  for (const s of SETTINGS_SCENARIOS) {
    cases.push({
      name: s.name,
      upstream: s.upstream,
      input: s.input,
      expected: { steps: await runSettings(s.input) },
      ...(s.classes ? { classes: s.classes } : {}),
    });
  }
  return cases;
}

type AuthInput = {
  file?: string;
  mode?: number;
  env?: Record<string, string>;
  steps: Step[];
};

/**
 * `read` is AuthStorage.read (templates resolved with the credential env, `!command` executed);
 * `readStored` is readStoredCredential (the raw entry); `strict*` are ReadOnlyAuthStorage. Every
 * step creates a fresh AuthStorage, so no in-process snapshot is shared between steps.
 */
async function runAuth(input: AuthInput): Promise<Json[]> {
  const { root, roots } = makeRoot();
  try {
    const agentDir = join(root, "agent");
    const authPath = join(agentDir, "auth.json");
    if (input.file !== undefined) {
      mkdirSync(agentDir, { recursive: true, mode: 0o700 });
      writeFileSync(authPath, input.file, "utf8");
      if (input.mode !== undefined) {
        chmodSync(authPath, input.mode);
      }
    }
    const results: Json[] = [];
    let lastFiles = "";
    for (const step of input.steps) {
      const out: JsonObject = {};
      const path = step["alias"] === undefined ? authPath : join(agentDir, str(step["alias"]));
      const provider = str(step["provider"]);
      try {
        await withEnvAsync(input.env, async () => {
          switch (step.op) {
            case "read":
              out["value"] = toJson(await AuthStorage.create(path).read(provider));
              break;
            case "readStored":
              out["value"] = toJson(readStoredCredential(provider, path));
              break;
            case "list":
              out["value"] = toJson(await AuthStorage.create(path).list());
              break;
            case "modify": {
              const next = step["credential"];
              out["value"] = toJson(
                await AuthStorage.create(path).modify(
                  provider,
                  answer(next === null ? undefined : next),
                ),
              );
              break;
            }
            case "delete":
              await AuthStorage.create(path).delete(provider);
              break;
            case "strictRead":
              out["value"] = toJson(await new ReadOnlyAuthStorage(path).read(provider));
              break;
            case "strictList":
              out["value"] = toJson(await new ReadOnlyAuthStorage(path).list());
              break;
            case "writeFile":
              makeEntry(authPath, str(step["content"]));
              break;
            case "chmod":
              chmodSync(authPath, Number(step["mode"]));
              break;
            case "symlink":
              symlinkSync(authPath, join(agentDir, str(step["alias"])));
              break;
            default:
              throw new Error(`unknown op ${step.op}`);
          }
        });
      } catch (error) {
        out["error"] = errorMessage(error);
      }
      const files = {
        file: fileSnapshot(authPath, true),
        agentDir: existsSync(agentDir) ? { mode: modeOf(agentDir), entries: tree(agentDir) } : null,
      };
      if (j(files) !== lastFiles) {
        out["files"] = files;
      }
      lastFiles = j(files);
      results.push(record(out, roots));
    }
    return results;
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

const AS = "auth-storage.test.ts";
const AUTH_FILE = pretty({
  anthropic: { type: "api_key", key: "sk-fixture-anthropic", env: { REGION: "eu" } },
  "openai-codex": {
    type: "oauth",
    refresh: "refresh-fixture",
    access: "access-fixture",
    expires: 1730000000000,
    extraField: { kept: true },
  },
  openai: { type: "api_key", key: "$OVO_FIXTURE_KEY" },
});

const AUTH_SCENARIOS: Array<Scenario<AuthInput>> = [
  {
    name: "read/env-template",
    upstream: `${AS}: reads and resolves stored API-key credentials`,
    input: {
      file: j({ anthropic: { type: "api_key", key: "$TEST_AUTH_STORAGE_KEY" } }),
      env: { TEST_AUTH_STORAGE_KEY: "sk-fixture-env" },
      steps: [
        { op: "read", provider: "anthropic" },
        { op: "readStored", provider: "anthropic" },
      ],
    },
  },
  {
    name: "read/command",
    upstream: `${AS}: resolves command-backed API-key credentials`,
    input: {
      file: j({ anthropic: { type: "api_key", key: "!printf 'command-key'" } }),
      steps: [
        { op: "read", provider: "anthropic" },
        { op: "readStored", provider: "anthropic" },
      ],
    },
  },
  {
    name: "read/oauth-unchanged",
    upstream: `${AS}: returns OAuth credentials unchanged`,
    input: {
      file: j({
        anthropic: {
          type: "oauth",
          access: "access-fixture",
          refresh: "refresh-fixture",
          expires: 1730000060000,
        },
      }),
      steps: [{ op: "read", provider: "anthropic" }],
    },
  },
  {
    name: "read/credential-env-wins",
    upstream: `${AS}: credential-scoped env takes precedence and remains inspectable`,
    input: {
      file: j({
        anthropic: {
          type: "api_key",
          key: "$SCOPED_KEY",
          env: { SCOPED_KEY: "sk-fixture-anthropic", REGION: "test-region" },
        },
      }),
      env: { SCOPED_KEY: "sk-fixture-env" },
      steps: [{ op: "read", provider: "anthropic" }],
    },
  },
  {
    name: "create/owner-only-mode",
    upstream: `${AS}: creates new auth files with owner-only permissions`,
    input: { steps: [{ op: "list" }] },
  },
  {
    name: "write/existing-mode-preserved",
    upstream: `${AS}: preserves the mode of an existing auth file`,
    input: {
      file: j({ anthropic: { type: "api_key", key: "old" } }),
      mode: 0o660,
      steps: [{ op: "modify", provider: "anthropic", credential: { type: "api_key", key: "new" } }],
    },
  },
  {
    name: "write/external-edits-preserved",
    upstream: `${AS}: modify persists a credential while preserving unrelated external edits`,
    input: {
      file: j({ anthropic: { type: "api_key", key: "old" } }),
      steps: [
        {
          op: "writeFile",
          content: j({
            anthropic: { type: "api_key", key: "old" },
            openai: { type: "api_key", key: "external" },
          }),
        },
        { op: "modify", provider: "anthropic", credential: { type: "api_key", key: "new" } },
      ],
    },
  },
  {
    name: "write/modify-undefined-is-noop",
    upstream: `${AS}: modify with undefined leaves the current credential unchanged`,
    input: {
      file: j({ anthropic: { type: "api_key", key: "stored" } }),
      steps: [
        { op: "modify", provider: "anthropic", credential: null },
        { op: "read", provider: "anthropic" },
      ],
    },
  },
  {
    name: "write/delete-preserves-others",
    upstream: `${AS}: delete removes one credential while preserving others`,
    input: {
      file: j({
        anthropic: { type: "api_key", key: "anthropic-key" },
        openai: { type: "api_key", key: "openai-key" },
      }),
      steps: [
        {
          op: "writeFile",
          content: j({
            anthropic: { type: "api_key", key: "anthropic-key" },
            openai: { type: "api_key", key: "openai-key" },
            google: { type: "api_key", key: "external-key" },
          }),
        },
        { op: "delete", provider: "anthropic" },
        { op: "list" },
        { op: "read", provider: "anthropic" },
        { op: "read", provider: "openai" },
        { op: "read", provider: "google" },
      ],
    },
  },
  {
    name: "write/malformed-file-not-overwritten",
    upstream: `${AS}: does not overwrite malformed auth files`,
    classes: ["engine-error-text", "auth-invalid-file"],
    input: {
      file: j({ anthropic: { type: "api_key", key: "stored" } }),
      steps: [
        { op: "writeFile", content: "{invalid-json" },
        { op: "modify", provider: "openai", credential: { type: "api_key", key: "new" } },
        { op: "read", provider: "anthropic" },
      ],
    },
  },
  {
    name: "write/symlinked-path-writes-real-file",
    upstream: `${AS}: a symlinked auth.json path waits for the lock held on the real file (write half; lock half in Rust)`,
    input: {
      file: j({ anthropic: { type: "api_key", key: "stored" } }),
      steps: [
        { op: "symlink", alias: "alias.json" },
        {
          op: "modify",
          alias: "alias.json",
          provider: "openai",
          credential: { type: "api_key", key: "sk-fixture-openai" },
        },
        { op: "readStored", provider: "openai" },
      ],
    },
  },
  {
    name: "read/all-forms",
    upstream: "lane",
    input: {
      file: AUTH_FILE,
      env: { OVO_FIXTURE_KEY: "sk-fixture-env" },
      steps: [
        { op: "read", provider: "anthropic" },
        { op: "read", provider: "openai-codex" },
        { op: "read", provider: "openai" },
        { op: "read", provider: "absent" },
        { op: "list" },
        { op: "readStored", provider: "openai" },
        { op: "strictRead", provider: "anthropic" },
        { op: "strictList" },
      ],
    },
  },
  {
    name: "read/template-missing-variable",
    upstream: "lane",
    input: {
      file: j({ openai: { type: "api_key", key: "${OVO_FIXTURE_ABSENT}" } }),
      steps: [
        { op: "read", provider: "openai" },
        { op: "readStored", provider: "openai" },
      ],
    },
  },
  {
    name: "write/key-order-and-unknown-fields",
    upstream: "lane",
    input: {
      file: AUTH_FILE,
      steps: [
        {
          op: "modify",
          provider: "openai-codex",
          credential: {
            type: "oauth",
            refresh: "refresh-fixture",
            access: "access-fixture",
            expires: 1730000000001,
            extraField: { kept: true },
          },
        },
        {
          op: "modify",
          provider: "zeta",
          credential: { type: "api_key", key: "sk-fixture-openai" },
        },
        { op: "delete", provider: "anthropic" },
        { op: "delete", provider: "absent" },
      ],
    },
  },
  {
    name: "write/read-only-file-refused",
    upstream: "lane",
    input: {
      file: AUTH_FILE,
      mode: 0o640,
      steps: [
        { op: "modify", provider: "zeta", credential: { type: "api_key" } },
        { op: "chmod", mode: 0o400 },
        {
          op: "modify",
          provider: "eta",
          credential: { type: "api_key", key: "sk-fixture-openai" },
        },
        { op: "chmod", mode: 0o600 },
      ],
    },
  },
  {
    name: "invalid/strict-validation-messages",
    upstream: "lane",
    classes: ["engine-error-text"],
    input: {
      steps: [
        "[1,2]",
        j({ a: 1 }),
        j({ a: { type: "api_key", key: 7 } }),
        j({ a: { type: "api_key", env: { x: 1 } } }),
        j({ a: { type: "oauth", access: "access-fixture", refresh: "refresh-fixture" } }),
        j({ a: { type: "oauth", access: "a", refresh: "r", expires: "soon" } }),
        j({ a: { type: "other" } }),
        "not json",
        "",
      ].flatMap((content) => [
        { op: "writeFile", content },
        { op: "strictRead", provider: "a" },
        { op: "read", provider: "a" },
      ]),
    },
  },
  {
    name: "bom/stripped",
    upstream: "lane",
    input: {
      file: `\uFEFF${pretty({ anthropic: { type: "api_key", key: "sk-fixture-anthropic" } })}`,
      steps: [
        { op: "read", provider: "anthropic" },
        { op: "strictRead", provider: "anthropic" },
        {
          op: "modify",
          provider: "openai",
          credential: { type: "api_key", key: "sk-fixture-openai" },
        },
      ],
    },
  },
];

async function authCases(): Promise<Case[]> {
  const cases: Case[] = [];
  for (const s of AUTH_SCENARIOS) {
    cases.push({
      name: s.name,
      upstream: s.upstream,
      input: s.input,
      expected: { steps: await runAuth(s.input) },
      ...(s.classes ? { classes: s.classes } : {}),
    });
  }
  return cases;
}

type ResolutionInput = {
  auth?: JsonObject;
  models?: JsonObject;
  env?: Record<string, string>;
  runtime?: Record<string, string>;
  queries: Array<{ provider: string; model?: string; envVars: string[] }>;
};

/** ModelRuntime + ModelRegistry over one agent directory: request auth and provider auth status. */
async function runResolution(input: ResolutionInput): Promise<Json> {
  const { root, roots } = makeRoot();
  try {
    const agentDir = join(root, "agent");
    mkdirSync(agentDir, { recursive: true });
    const authPath = join(agentDir, "auth.json");
    const modelsPath = join(agentDir, "models.json");
    if (input.auth) {
      writeFileSync(authPath, pretty(input.auth), "utf8");
    }
    if (input.models) {
      writeFileSync(modelsPath, pretty(input.models), "utf8");
    }
    return await withEnvAsync(input.env, async () => {
      const runtime = await ModelRuntime.create({ authPath, modelsPath });
      for (const [provider, key] of Object.entries(input.runtime ?? {})) {
        await runtime.setRuntimeApiKey(provider, key);
      }
      const registry = new ModelRegistry(runtime);
      const results: Json[] = [];
      for (const query of input.queries) {
        const model = registry
          .getAll()
          .find(
            (m) =>
              m.provider === query.provider && (query.model === undefined || m.id === query.model),
          );
        if (!model) {
          throw new Error(`no model for ${query.provider}`);
        }
        results.push(
          record(
            {
              provider: query.provider,
              model: model.id,
              request: await registry.getApiKeyAndHeaders(model),
              status: registry.getProviderAuthStatus(query.provider),
            },
            roots,
          ),
        );
      }
      return { error: registry.getError() ?? null, results };
    });
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

const RESOLUTION_SCENARIOS: Array<Scenario<ResolutionInput>> = [
  {
    name: "order/runtime-over-stored-over-models-over-env",
    upstream: "lane (provider-composer.ts composeApiKeyAuth, pi-ai auth/resolve.ts)",
    input: {
      auth: { groq: { type: "api_key", key: "sk-fixture-anthropic" } },
      models: {
        providers: {
          groq: { apiKey: "sk-fixture-models" },
          cerebras: { apiKey: "sk-fixture-models" },
        },
      },
      env: {
        GROQ_API_KEY: "sk-fixture-env",
        CEREBRAS_API_KEY: "sk-fixture-env",
        XAI_API_KEY: "sk-fixture-env",
      },
      runtime: { mistral: "sk-fixture-runtime" },
      queries: [
        { provider: "groq", envVars: ["GROQ_API_KEY"] },
        { provider: "cerebras", envVars: ["CEREBRAS_API_KEY"] },
        { provider: "xai", envVars: ["XAI_API_KEY"] },
        { provider: "mistral", envVars: ["MISTRAL_API_KEY"] },
        { provider: "openrouter", envVars: ["OPENROUTER_API_KEY"] },
      ],
    },
  },
  {
    name: "stored/templates-commands-and-env-overlay",
    upstream: "lane",
    input: {
      auth: {
        groq: { type: "api_key", key: "$SCOPED", env: { SCOPED: "sk-fixture-anthropic" } },
        cerebras: { type: "api_key", key: "!printf 'command-key'" },
        xai: { type: "api_key", key: "${OVO_ABSENT_VAR}" },
        mistral: { type: "api_key", env: { MISTRAL_API_KEY: "sk-fixture-openai" } },
      },
      models: { providers: { mistral: { apiKey: "sk-fixture-models" } } },
      env: { SCOPED: "sk-fixture-env" },
      queries: [
        { provider: "groq", envVars: ["GROQ_API_KEY"] },
        { provider: "cerebras", envVars: ["CEREBRAS_API_KEY"] },
        { provider: "xai", envVars: ["XAI_API_KEY"] },
        { provider: "mistral", envVars: ["MISTRAL_API_KEY"] },
      ],
    },
  },
  {
    name: "stored/key-less-api-key-credential",
    upstream: "lane",
    input: {
      auth: {
        mistral: { type: "api_key", env: { MISTRAL_API_KEY: "sk-fixture-openai" } },
        groq: { type: "api_key" },
      },
      models: { providers: { groq: { apiKey: "sk-fixture-models" } } },
      env: { MISTRAL_API_KEY: "sk-fixture-env", GROQ_API_KEY: "sk-fixture-env" },
      queries: [
        { provider: "mistral", envVars: ["MISTRAL_API_KEY"] },
        { provider: "groq", envVars: ["GROQ_API_KEY"] },
      ],
    },
  },
  {
    name: "models-json/key-forms",
    upstream: "lane",
    input: {
      models: {
        providers: {
          groq: { apiKey: "$OVO_MODELS_KEY" },
          cerebras: { apiKey: "!printf 'command-key'" },
          xai: { apiKey: "${OVO_ABSENT_VAR}" },
          custom: {
            baseUrl: "https://custom.test/v1",
            api: "openai-completions",
            apiKey: "sk-fixture-models",
            models: [{ id: "c1" }],
          },
        },
      },
      env: { OVO_MODELS_KEY: "sk-fixture-env", XAI_API_KEY: "sk-fixture-openai" },
      queries: [
        { provider: "groq", envVars: ["GROQ_API_KEY"] },
        { provider: "cerebras", envVars: ["CEREBRAS_API_KEY"] },
        { provider: "xai", envVars: ["XAI_API_KEY"] },
        { provider: "custom", model: "c1", envVars: [] },
      ],
    },
  },
  {
    name: "oauth/stored-credential",
    upstream: "lane",
    input: {
      auth: {
        "github-copilot": {
          type: "oauth",
          access: "access-fixture",
          refresh: "refresh-fixture",
          expires: 4102444800000,
        },
      },
      queries: [{ provider: "github-copilot", envVars: ["COPILOT_GITHUB_TOKEN"] }],
    },
  },
];

async function resolutionCases(): Promise<Case[]> {
  const cases: Case[] = [];
  for (const s of RESOLUTION_SCENARIOS) {
    cases.push({
      name: s.name,
      upstream: s.upstream,
      input: s.input,
      expected: (await runResolution(s.input)) as JsonObject,
      ...(s.classes ? { classes: s.classes } : {}),
    });
  }
  return cases;
}

async function loadModelsConfig(file: string | undefined): Promise<Json> {
  const { root, roots } = makeRoot();
  try {
    const path = join(root, "agent", "models.json");
    if (file !== undefined) {
      makeEntry(path, file);
    }
    const config = await ModelConfig.load(path);
    const providers: JsonObject = {};
    for (const id of config.getProviderIds()) {
      providers[id] = toJson(config.getProvider(id));
    }
    return record(
      { providerIds: config.getProviderIds(), providers, error: config.getError() },
      roots,
    );
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

const FULL_MODELS_JSON = `{
  // a comment, stripped by stripJsonComments
  "$schema": "https://pi.dev/schemas/models.json",
  "providers": {
    "my-openai": {
      "name": "My OpenAI",
      "baseUrl": "https://example.test/v1",
      "apiKey": "$MY_KEY",
      "api": "openai-completions",
      "headers": { "X-Org": "!echo org", "X-Lit": "lit", },
      "authHeader": true,
      "compat": { "supportsDeveloperRole": false },
      "models": [
        {
          "id": "m-1",
          "name": "Model // not a comment",
          "reasoning": true,
          "input": ["text", "image"],
          "contextWindow": 200000,
          "maxTokens": 32768,
          "cost": { "input": 1, "output": 2, "cacheRead": 0.5, "cacheWrite": 3 },
          "samplingParams": { "temperature": 0.5 },
          "samplingParamsByThinkingLevel": { "high": { "temperature": 0.1 } },
          "headers": { "X-Model": "1" },
          "thinkingLevelMap": { "high": "high", "off": null }
        },
        { "id": "m-2" },
      ],
      "modelOverrides": {
        "builtin-1": { "name": "Renamed", "contextWindow": 1000, "cost": { "input": 9 } }
      }
    },
    "radius-like": { "oauth": "radius", "baseUrl": "https://radius.test" }
  }
}`;

const MODELS_LOAD_SCENARIOS: Array<{ name: string; file?: string; classes?: string[] }> = [
  { name: "missing-file" },
  { name: "empty-providers", file: pretty({ providers: {} }) },
  { name: "comments-trailing-commas-and-bom", file: `\uFEFF${FULL_MODELS_JSON}` },
  { name: "invalid-json", file: "{ providers: }", classes: ["engine-error-text"] },
  { name: "invalid-root-type", file: "[]" },
  { name: "missing-providers", file: pretty({}) },
  { name: "model-missing-id", file: pretty({ providers: { p: { models: [{ name: "no id" }] } } }) },
  {
    name: "empty-strings-and-types",
    file: pretty({
      providers: {
        p: {
          name: "",
          baseUrl: 7,
          apiKey: "",
          oauth: "other",
          authHeader: "yes",
          models: [{ id: "a", contextWindow: 0, maxTokens: -1 }],
        },
      },
    }),
  },
  {
    name: "nested-defs-and-unions",
    classes: ["schema-error-enumeration"],
    file: pretty({
      providers: {
        p: {
          api: "openai-completions",
          compat: { supportsTemperature: "yes", thinkingFormat: "bogus" },
          models: [
            {
              id: "a",
              input: ["text", "hologram"],
              thinkingLevelMap: { high: 7 },
              cost: { input: "free" },
              promptCache: { supported: "maybe" },
              inputLimits: { images: { maxBytes: "big" } },
              samplingParamsByThinkingLevel: { bogusLevel: {} },
            },
          ],
          modelOverrides: { b: { cost: { input: 1 }, id: "not-allowed" } },
        },
      },
    }),
  },
  {
    name: "unknown-fields-allowed",
    file: pretty({
      providers: {
        p: {
          api: "openai-completions",
          unknownProviderField: 1,
          models: [{ id: "a", unknownModelField: true }],
        },
      },
      unknownTopField: 2,
    }),
  },
];

type ComposeInput = { models: JsonObject; provider: string };

/** The provider's composed catalog under a models.json, next to its catalog without one. */
async function runCompose(input: ComposeInput): Promise<Json> {
  const { root, roots } = makeRoot();
  try {
    const agentDir = join(root, "agent");
    mkdirSync(agentDir, { recursive: true });
    const modelsPath = join(agentDir, "models.json");
    const authPath = join(agentDir, "auth.json");
    const base = new ModelRegistry(
      await ModelRuntime.create({ authPath, modelsPath: null as never }),
    );
    writeFileSync(modelsPath, pretty(input.models), "utf8");
    const composed = new ModelRegistry(await ModelRuntime.create({ authPath, modelsPath }));
    const of = (registry: ModelRegistry): unknown[] =>
      registry.getAll().filter((m) => m.provider === input.provider);
    return record(
      { baseModels: of(base), error: composed.getError() ?? null, models: of(composed) },
      roots,
    );
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

const COMPOSE_SCENARIOS: Array<Scenario<ComposeInput>> = [
  {
    name: "compose/base-url-headers-compat-overrides",
    upstream: "lane (provider-composer.ts applyModelsJson, applyModelOverride)",
    input: {
      provider: "groq",
      models: {
        providers: {
          groq: {
            baseUrl: "https://proxy.test/v1",
            compat: { supportsStore: false, openRouterRouting: { only: ["a"] } },
            modelOverrides: {
              "openai/gpt-oss-120b": {
                name: "Renamed",
                contextWindow: 1000,
                cost: { input: 9 },
                thinkingLevelMap: { high: "hi" },
                compat: { openRouterRouting: { order: ["b"] } },
              },
            },
          },
        },
      },
    },
  },
  {
    name: "compose/custom-models-upsert-and-defaults",
    upstream: "lane",
    input: {
      provider: "groq",
      models: {
        providers: {
          groq: {
            models: [
              { id: "openai/gpt-oss-120b", name: "Replaced", contextWindow: 5 },
              { id: "brand-new", reasoning: true, input: ["text", "image"] },
            ],
          },
        },
      },
    },
  },
  {
    name: "compose/custom-provider",
    upstream: "lane",
    input: {
      provider: "custom",
      models: {
        providers: {
          custom: {
            name: "Custom",
            baseUrl: "https://custom.test/v1",
            api: "openai-completions",
            apiKey: "k",
            compat: { supportsDeveloperRole: false },
            models: [
              { id: "c1" },
              { id: "c2", api: "anthropic-messages", baseUrl: "https://other.test" },
            ],
            modelOverrides: { c1: { maxTokens: 7 } },
          },
        },
      },
    },
  },
  {
    name: "compose/errors-oauth-without-base-url",
    upstream: "lane",
    input: { provider: "groq", models: { providers: { custom: { oauth: "radius" } } } },
  },
  {
    name: "compose/errors-nothing-specified",
    upstream: "lane",
    input: { provider: "groq", models: { providers: { custom: { name: "Only a name" } } } },
  },
  {
    name: "compose/errors-no-api",
    upstream: "lane",
    input: {
      provider: "groq",
      models: {
        providers: { custom: { baseUrl: "https://x.test", apiKey: "k", models: [{ id: "m" }] } },
      },
    },
  },
  {
    name: "compose/errors-no-base-url",
    upstream: "lane",
    input: {
      provider: "groq",
      models: {
        providers: { custom: { api: "openai-completions", apiKey: "k", models: [{ id: "m" }] } },
      },
    },
  },
];

function schemaDigestCase(): Case {
  const entry = fileURLToPath(import.meta.resolve("@earendil-works/pi-coding-agent"));
  const bytes = readFileSync(join(dirname(dirname(entry)), "schemas", "models.schema.json"));
  return {
    name: "schema/published-models-schema",
    upstream: "lane (packages/coding-agent/schemas/models.schema.json)",
    input: {},
    expected: {
      sha256: crypto.createHash("sha256").update(bytes).digest("hex"),
      byteLength: bytes.byteLength,
    },
  };
}

async function modelsCases(): Promise<Case[]> {
  const cases: Case[] = [schemaDigestCase()];
  for (const s of MODELS_LOAD_SCENARIOS) {
    cases.push({
      name: `load/${s.name}`,
      upstream: "lane (model-config.ts ModelConfig.load)",
      input: { file: s.file ?? null },
      expected: (await loadModelsConfig(s.file)) as JsonObject,
      ...(s.classes ? { classes: s.classes } : {}),
    });
  }
  for (const s of COMPOSE_SCENARIOS) {
    cases.push({
      name: s.name,
      upstream: s.upstream,
      input: s.input,
      expected: (await runCompose(s.input)) as JsonObject,
      ...(s.classes ? { classes: s.classes } : {}),
    });
  }
  return cases;
}

type TrustInput = {
  trustFile?: string;
  layout?: string[];
  homeLayout?: string[];
  steps: Step[];
};

/** Trust steps over $ROOT (cwd paths relative to it); HOME is $ROOT/home. */
async function runTrust(input: TrustInput): Promise<Json[]> {
  const { root, roots } = makeRoot();
  const realRoot = realpathSync(root);
  const savedHome = process.env["HOME"];
  try {
    const agentDir = join(root, "agent");
    const home = join(root, "home");
    mkdirSync(agentDir, { recursive: true });
    mkdirSync(home, { recursive: true });
    process.env["HOME"] = home;
    for (const entry of input.homeLayout ?? []) {
      makeEntry(join(home, entry));
    }
    for (const entry of input.layout ?? []) {
      const [path, target] = entry.split(" -> ");
      if (target === undefined) {
        makeEntry(join(root, entry));
      } else {
        mkdirSync(dirname(join(root, path ?? "")), { recursive: true });
        symlinkSync(target, join(root, path ?? ""));
      }
    }
    const trustPath = join(agentDir, "trust.json");
    if (input.trustFile !== undefined) {
      writeFileSync(trustPath, input.trustFile.split("$ROOT").join(realRoot), "utf8");
    }
    const store = new ProjectTrustStore(agentDir);
    const results: Json[] = [];
    let lastFiles = "";
    for (const step of input.steps) {
      const out: JsonObject = {};
      const cwd = step["cwd"] === undefined ? root : join(root, str(step["cwd"]));
      try {
        switch (step.op) {
          case "get":
            out["value"] = toJson(store.get(cwd));
            break;
          case "getEntry":
            out["value"] = toJson(store.getEntry(cwd));
            break;
          case "set":
            store.set(cwd, step["decision"] as boolean | null);
            break;
          case "setMany":
            store.setMany(
              (step["updates"] as Array<{ path: string; decision: boolean | null }>).map((u) => ({
                path: join(root, u.path),
                decision: u.decision,
              })),
            );
            break;
          case "hasResources":
            out["value"] = hasTrustRequiringProjectResources(cwd);
            break;
          case "options":
            out["value"] = toJson(
              getProjectTrustOptions(cwd, { includeSessionOnly: step["sessionOnly"] === true }),
            );
            out["parent"] = toJson(getProjectTrustParentPath(cwd));
            break;
          case "resolve":
            out["value"] = await resolveProjectTrusted({
              cwd,
              trustStore: store,
              ...(step["override"] === undefined
                ? {}
                : { trustOverride: step["override"] === true }),
              ...(step["defaultProjectTrust"] === undefined
                ? {}
                : { defaultProjectTrust: str(step["defaultProjectTrust"]) }),
              projectTrustContext: { hasUI: false },
            });
            break;
          case "writeFile":
            makeEntry(trustPath, str(step["content"]).split("$ROOT").join(realRoot));
            break;
          default:
            throw new Error(`unknown op ${step.op}`);
        }
      } catch (error) {
        out["error"] = errorMessage(error);
      }
      const files = { file: fileSnapshot(trustPath, false), agentDir: tree(agentDir) };
      if (j(files) !== lastFiles) {
        out["files"] = files;
      }
      lastFiles = j(files);
      results.push(record(out, roots));
    }
    return results;
  } finally {
    if (savedHome === undefined) {
      Reflect.deleteProperty(process.env, "HOME");
    } else {
      process.env["HOME"] = savedHome;
    }
    rmSync(root, { recursive: true, force: true });
  }
}

const TM = "trust-manager.test.ts";
const PT = "project-trust-saved-decision.test.ts";

const TRUST_SCENARIOS: Array<Scenario<TrustInput>> = [
  {
    name: "store/decisions-inherit-from-parents",
    upstream: `${TM}: stores decisions and inherits from parent directories`,
    input: {
      layout: ["parent/child/"],
      steps: [
        { op: "get", cwd: "parent/child" },
        { op: "set", cwd: "parent", decision: true },
        { op: "get", cwd: "parent/child" },
        { op: "getEntry", cwd: "parent/child" },
        { op: "set", cwd: "parent/child", decision: false },
        { op: "get", cwd: "parent/child" },
        { op: "get", cwd: "parent" },
      ],
    },
  },
  {
    name: "resources/detected",
    upstream: `${TM}: detects trust-requiring project resources`,
    input: {
      layout: [
        "p1/.pi/settings.json",
        "p2/.pi/mcp.json",
        "p3/.pi/extensions/",
        "p4/.pi/skills/",
        "p5/.pi/prompts/",
        "p6/.pi/themes/",
        "p7/.pi/SYSTEM.md",
        "p8/.pi/APPEND_SYSTEM.md",
        "p9/.pi/other.json",
        "p10/",
        "outer/.agents/skills/",
        "outer/inner/",
      ],
      homeLayout: [".agents/skills/", "work/"],
      steps: [
        ...[
          "p1",
          "p2",
          "p3",
          "p4",
          "p5",
          "p6",
          "p7",
          "p8",
          "p9",
          "p10",
          "outer",
          "outer/inner",
        ].map((cwd) => ({ op: "hasResources", cwd })),
        { op: "hasResources", cwd: "home" },
        { op: "hasResources", cwd: "home/work" },
      ],
    },
  },
  {
    name: "store/set-many-trust-parent",
    upstream: "lane (trust-manager.ts getProjectTrustOptions + setMany)",
    input: {
      layout: ["project/sub/"],
      steps: [
        { op: "set", cwd: "project/sub", decision: false },
        { op: "options", cwd: "project/sub", sessionOnly: true },
        { op: "options", cwd: "project/sub", sessionOnly: false },
        {
          op: "setMany",
          updates: [
            { path: "project", decision: true },
            { path: "project/sub", decision: null },
          ],
        },
        { op: "get", cwd: "project/sub" },
        { op: "getEntry", cwd: "project/sub" },
      ],
    },
  },
  {
    name: "store/sorted-keys-null-kept-trailing-newline",
    upstream: "lane",
    input: {
      trustFile: pretty({ "$ROOT/m": null, "$ROOT/Z": true }),
      layout: ["zeta/", "alpha/", "middle/", "m/", "Z/"],
      steps: [
        { op: "set", cwd: "zeta", decision: true },
        { op: "set", cwd: "alpha", decision: false },
        { op: "set", cwd: "middle", decision: null },
        { op: "get", cwd: "m" },
      ],
    },
  },
  {
    name: "store/symlinked-cwd-is-canonical",
    upstream: "lane (trust-manager.ts normalizeCwd)",
    input: {
      layout: ["real/project/", "link -> real/project"],
      steps: [
        { op: "set", cwd: "link", decision: true },
        { op: "get", cwd: "real/project" },
        { op: "getEntry", cwd: "link" },
      ],
    },
  },
  {
    name: "store/invalid-files",
    upstream: "lane",
    classes: ["engine-error-text"],
    input: {
      steps: [
        { op: "writeFile", content: "[]" },
        { op: "get" },
        { op: "writeFile", content: pretty({ "$ROOT/project": "yes" }) },
        { op: "get", cwd: "project" },
        { op: "set", cwd: "project", decision: true },
        { op: "writeFile", content: "{" },
        { op: "get" },
        { op: "writeFile", content: "\uFEFF{}" },
        { op: "get" },
      ],
    },
  },
  {
    name: "resolve/saved-do-not-trust",
    upstream: `${PT}: resolveProjectTrusted honors the saved decision before auto-trust`,
    input: {
      layout: ["plain/"],
      steps: [
        { op: "set", cwd: "plain", decision: false },
        { op: "resolve", cwd: "plain" },
      ],
    },
  },
  {
    name: "resolve/auto-trust-without-resources",
    upstream: `${PT}: auto-trusts when no decision is saved`,
    input: { layout: ["plain/"], steps: [{ op: "resolve", cwd: "plain" }] },
  },
  {
    name: "resolve/order",
    upstream: "lane (project-trust.ts resolveProjectTrusted, hasUI false)",
    input: {
      layout: ["res/.pi/settings.json", "res2/.pi/skills/"],
      steps: [
        { op: "resolve", cwd: "res", override: false },
        { op: "resolve", cwd: "res" },
        { op: "resolve", cwd: "res", defaultProjectTrust: "always" },
        { op: "resolve", cwd: "res", defaultProjectTrust: "never" },
        { op: "set", cwd: "res", decision: true },
        { op: "resolve", cwd: "res", defaultProjectTrust: "never" },
        { op: "resolve", cwd: "res", override: false },
        { op: "resolve", cwd: "res2", defaultProjectTrust: "ask" },
        { op: "options", cwd: "res2", sessionOnly: true },
      ],
    },
  },
];

async function trustCases(): Promise<Case[]> {
  const cases: Case[] = [];
  for (const s of TRUST_SCENARIOS) {
    cases.push({
      name: s.name,
      upstream: s.upstream,
      input: s.input,
      expected: { steps: await runTrust(s.input) },
      ...(s.classes ? { classes: s.classes } : {}),
    });
  }
  return cases;
}

/** The key-id grammar of the compiled upstream schema, with its base-key alternation unescaped. */
function keybindingGrammar(): { pattern: string; baseKeys: string[] } {
  const pattern =
    KeybindingValueSchema.anyOf.find((entry) => typeof entry.pattern === "string")?.pattern ?? "";
  const marker = "(?:[a-z0-9]|";
  const start = pattern.lastIndexOf(marker);
  const body = start === -1 ? "" : pattern.slice(start + marker.length, -2);
  const baseKeys: string[] = [];
  let current = "";
  for (let index = 0; index < body.length; index++) {
    const char = body[index];
    if (char === "\\" && index + 1 < body.length) {
      index += 1;
      current += body[index];
    } else if (char === "|") {
      baseKeys.push(current);
      current = "";
    } else {
      current += char;
    }
  }
  baseKeys.push(current);
  return { pattern, baseKeys };
}

const KEY_ID_SAMPLES = [
  "a",
  "9",
  "ctrl+a",
  "ctrl+shift+alt+super+a",
  "ctrl+ctrl+a",
  "shift+ctrl+shift+a",
  "ctrl+shift+alt+super+ctrl+a",
  "escape",
  "ctrl+escape",
  "enter",
  "up",
  "f12",
  "A",
  "ctrl+",
  "+a",
  "ctrl+aa",
  "meta+a",
  "",
  "ctrl+space",
  "backspace",
  "shift+backspace",
  "ctrl+-",
  "alt+`",
  "ctrl+]",
  "super+shift+z",
  "pageUp",
  "pageup",
];

/** Upstream's keybindings.json load result, with the temporary path masked. */
function keybindingsLoad(content: string | undefined): Json {
  const { root, roots } = makeRoot();
  try {
    const path = join(root, "agent", "keybindings.json");
    if (content !== undefined) {
      makeEntry(path, content);
    }
    const loaded = KeybindingsManager.loadFromFile(path) as {
      bindings: JsonObject;
      error?: string;
    };
    const raw =
      content === undefined || loaded.error !== undefined
        ? null
        : (JSON.parse(content.replace(/^\uFEFF/, "")) as JsonObject);
    return record(
      {
        bindings: loaded.bindings,
        error: loaded.error ?? null,
        migrated: raw === null ? null : migrateKeybindingsConfig(raw).migrated,
      },
      roots,
    );
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

const KB = "keybindings-migration.test.ts";
const KEYBINDINGS_LOAD: Array<Scenario<{ content?: string }>> = [
  { name: "load/missing", upstream: "lane", input: {} },
  {
    name: "load/legacy-names",
    upstream: `${KB}: loads old key names in memory before the file is rewritten`,
    classes: ["no-migrations"],
    input: { content: pretty({ interrupt: "escape", clear: "ctrl+c", "app.exit": "ctrl+d" }) },
  },
  {
    name: "load/legacy-and-new-name",
    upstream: `${KB}: keeps the namespaced value when old and new names both exist`,
    classes: ["no-migrations"],
    input: { content: pretty({ interrupt: "escape", "app.interrupt": "ctrl+q" }) },
  },
  {
    name: "load/invalid-values-dropped",
    upstream: "lane",
    input: {
      content: pretty({
        $schema: "./x.json",
        "app.clear": ["ctrl+c", "ctrl+x"],
        "app.exit": "ctrl+ctrl+d",
        "app.suspend": 7,
        "custom.thing": "ctrl+y",
      }),
    },
  },
  {
    name: "load/parse-error",
    upstream:
      "keybindings.test.ts: reports a parse error in keybindings.json and falls back to defaults",
    classes: ["engine-error-text"],
    input: { content: "{ not json" },
  },
  {
    name: "load/not-an-object",
    upstream: "lane",
    input: { content: "[]" },
  },
];

function keybindingsCases(): Case[] {
  const grammar = keybindingGrammar();
  const regex = new RegExp(grammar.pattern);
  const definitions = Object.entries(KEYBINDINGS).map(([id, def]) => ({
    id,
    defaultKeys: typeof def.defaultKeys === "string" ? [def.defaultKeys] : [...def.defaultKeys],
    description: def.description ?? null,
  }));
  for (const def of definitions) {
    // keybindings.ts orders the tree arrow keys by process.platform === "darwin"; this case is
    // the explicit non-Darwin platform, independent of the generating host.
    if (def.id === "app.tree.foldOrUp") {
      def.defaultKeys = ["ctrl+left", "alt+left"];
    }
    if (def.id === "app.tree.unfoldOrDown") {
      def.defaultKeys = ["ctrl+right", "alt+right"];
    }
  }
  const cases: Case[] = [
    { name: "key-id/grammar", upstream: "lane (key-id-schema.ts)", input: {}, expected: grammar },
    {
      name: "key-id/validation",
      upstream: "lane",
      input: { samples: KEY_ID_SAMPLES },
      expected: {
        accepted: KEY_ID_SAMPLES.filter((s) => regex.test(s)),
        rejected: KEY_ID_SAMPLES.filter((s) => !regex.test(s)),
      },
    },
    {
      name: "defaults/non-windows",
      upstream: "keybindings.test.ts: keeps non-Windows defaults on other platforms",
      input: { platform: { windows: false, wsl: false, macos: false } },
      expected: { definitions },
    },
  ];
  for (const s of KEYBINDINGS_LOAD) {
    cases.push({
      name: s.name,
      upstream: s.upstream,
      input: s.input,
      expected: keybindingsLoad(s.input.content) as JsonObject,
      ...(s.classes ? { classes: s.classes } : {}),
    });
  }
  return cases;
}

/** Upstream path helpers and getAgentDir on POSIX inputs (the Windows forms are Rust unit tests). */
function pathsCases(): Case[] {
  const { root, roots } = makeRoot();
  try {
    mkdirSync(join(root, "real", "dir"), { recursive: true });
    symlinkSync(join(root, "real"), join(root, "link"));
    symlinkSync("real/dir", join(root, "rel"));
    symlinkSync(join(root, "loop-b"), join(root, "loop-a"));
    symlinkSync(join(root, "loop-a"), join(root, "loop-b"));
    const inputs = [
      "~",
      "~/x/y",
      "~user/x",
      "./rel",
      "a/../b",
      "/abs//x/./y/",
      "file:///tmp/a%20b",
      "file://localhost/etc/x",
      "@at",
      "",
      String.raw`~\x`,
    ];
    const normalize = inputs.map((input) => ({ input, value: normalizePath(input) }));
    const resolve = inputs
      .filter((input) => input !== "")
      .map((input) => ({
        input,
        base: "$ROOT/base",
        value: resolvePath(input, join(root, "base")),
      }));
    const canonical = ["link/dir", "rel", "rel/../dir", "missing/x", "loop-a", "real/dir/"].map(
      (input) => ({
        input: `$ROOT/${input}`,
        value: canonicalizePath(join(root, input)),
      }),
    );
    const equal = [
      ["/a/b", "/a/b/"],
      ["/a/b", "/a/./b"],
      ["/a/B", "/a/b"],
      ["/a/b/..", "/a"],
    ].map(([left, right]) => ({
      left: left ?? "",
      right: right ?? "",
      value: pathsEqual(left ?? "", right ?? ""),
      key: getPathComparisonKey(left ?? ""),
    }));
    const agentDir = ["", "~/agent", "/custom/agent", "relative/agent", "file:///tmp/agent"].map(
      (env) => ({
        env,
        value: withEnv({ PI_CODING_AGENT_DIR: env }, () => getAgentDirFresh()),
      }),
    );
    const unsetAgentDir = getAgentDirFresh();
    return [
      {
        name: "helpers/posix",
        upstream:
          "paths.test.ts (normalizePath, resolvePath, canonicalizePath, pathsEqual; POSIX forms)",
        input: {},
        expected: record({ normalize, resolve, canonical, equal }, roots) as JsonObject,
      },
      {
        name: "agent-dir/env",
        upstream: "lane (config.ts getAgentDir)",
        input: {},
        expected: record({ withEnv: agentDir, unset: unsetAgentDir }, roots) as JsonObject,
      },
    ];
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

/** Config.ts getAgentDir: the env value through normalizePath, else ~/.pi/agent. */
function getAgentDirFresh(): string {
  const env = process.env["PI_CODING_AGENT_DIR"];
  return env !== undefined && env !== "" ? normalizePath(env) : join(homedir(), ".pi", "agent");
}

type LayoutInput = { agent: Record<string, string>; project: Record<string, string> };

/** RunMigrations over a layout: what upstream rewrites is what ovo reports as an old layout. */
function runLayout(input: LayoutInput): Json {
  const { root, roots } = makeRoot();
  try {
    const agentDir = join(root, "agent");
    const cwd = join(root, "project");
    mkdirSync(agentDir, { recursive: true });
    mkdirSync(cwd, { recursive: true });
    for (const [path, content] of Object.entries(input.agent)) {
      makeEntry(join(agentDir, path), content);
    }
    for (const [path, content] of Object.entries(input.project)) {
      makeEntry(join(cwd, path), content);
    }
    const before = { agent: tree(agentDir), project: tree(cwd) };
    const result = withEnv({ PI_CODING_AGENT_DIR: agentDir }, () => runMigrations(cwd));
    return record({ before, result, after: { agent: tree(agentDir), project: tree(cwd) } }, roots);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

const SESSION_HEADER = `${j({ type: "session", version: 3, id: "s", timestamp: "2026-01-01T00:00:00.000Z", cwd: "/w" })}\n`;
const LAYOUT_SCENARIOS: Array<Scenario<LayoutInput>> = [
  {
    name: "layout/current",
    upstream: "lane (migrations.ts runMigrations)",
    input: { agent: { "auth.json": "{}", "settings.json": "{}", "prompts/": "" }, project: {} },
  },
  {
    name: "layout/oauth-json-and-api-keys",
    upstream: "lane (migrations.ts migrateAuthToAuthJson)",
    input: {
      agent: {
        "oauth.json": j({ anthropic: { access: "a", refresh: "r", expires: 1 } }),
        "settings.json": j({ apiKeys: { anthropic: "k1", openai: "k2" }, theme: "dark" }),
      },
      project: {},
    },
  },
  {
    name: "layout/auth-json-present-blocks-auth-migration",
    upstream: "lane (migrations.ts migrateAuthToAuthJson)",
    input: {
      agent: { "auth.json": "{}", "oauth.json": "{}", "settings.json": j({ apiKeys: { a: "k" } }) },
      project: {},
    },
  },
  {
    name: "layout/root-sessions-tools-commands",
    upstream: "lane (migrations.ts sessions, tools→bin, commands→prompts)",
    input: {
      agent: {
        "s1.jsonl": SESSION_HEADER,
        "notes.jsonl": `${j({ type: "other" })}\n`,
        "tools/fd": "",
        "tools/rg": "",
        "tools/custom.ts": "",
        "commands/c.md": "",
      },
      project: { ".pi/commands/p.md": "", ".pi/hooks/": "" },
    },
  },
  {
    name: "layout/commands-with-prompts-kept",
    upstream: "lane",
    input: { agent: { "commands/c.md": "", "prompts/p.md": "" }, project: {} },
  },
];

function layoutCases(): Case[] {
  return LAYOUT_SCENARIOS.map((s) => ({
    name: s.name,
    upstream: s.upstream,
    input: s.input as unknown as JsonObject,
    expected: runLayout(s.input) as JsonObject,
  }));
}

const FIXTURE_ROOT = join(
  import.meta.dirname,
  "..",
  "..",
  "crates",
  "ovo-config",
  "tests",
  "fixtures",
);

/** Files pi wrote (with keys a newer pi might add) and pi's own view of them. */
async function piWrittenCase(): Promise<Case> {
  const { root, roots } = makeRoot();
  try {
    const agentDir = join(root, "agent");
    const cwd = join(root, "project");
    mkdirSync(join(cwd, ".pi"), { recursive: true });
    mkdirSync(join(root, "other"), { recursive: true });
    makeEntry(
      join(agentDir, "settings.json"),
      pretty({ futureTopLevel: { nested: [1, 2, 3] }, terminal: { futureTerminalKnob: "x" } }),
    );
    makeEntry(
      join(agentDir, "auth.json"),
      pretty({ zeta: { type: "api_key", key: "k", futureField: 1 } }),
    );
    const settings = SettingsManager.create(cwd, agentDir);
    settings.setDefaultModelAndProvider("anthropic", "claude");
    settings.setShowImages(false);
    settings.setCompactionEnabled(false);
    settings.setNotice("cacheMisses", true);
    settings.setProjectPackages(["npm:p"]);
    await settings.flush();
    const auth = AuthStorage.create(join(agentDir, "auth.json"));
    await auth.modify("anthropic", answer({ type: "api_key", key: "sk-fixture-anthropic" }));
    await auth.modify(
      "openai-codex",
      answer({
        type: "oauth",
        refresh: "refresh-fixture",
        access: "access-fixture",
        expires: 1730000000000,
        futureOauthField: "kept",
      }),
    );
    const trust = new ProjectTrustStore(agentDir);
    trust.set(cwd, true);
    trust.set(join(root, "other"), false);
    const fresh = SettingsManager.create(cwd, agentDir);
    const view = {
      settings: fresh.getSettings(),
      compactionSettings: fresh.getCompactionSettings(),
      showImages: fresh.getShowImages(),
      notices: fresh.getNotices(),
      packages: fresh.getPackages(),
      credentials: await auth.list(),
      anthropic: readStoredCredential("anthropic", join(agentDir, "auth.json")),
      codex: readStoredCredential("openai-codex", join(agentDir, "auth.json")),
      trustProject: trust.get(cwd),
      trustOther: trust.get(join(root, "other")),
    };
    const files = {
      "agent/settings.json": fileSnapshot(join(agentDir, "settings.json"), false),
      "agent/auth.json": fileSnapshot(join(agentDir, "auth.json"), true),
      "agent/trust.json": fileSnapshot(join(agentDir, "trust.json"), false),
      "project/.pi/settings.json": fileSnapshot(join(cwd, ".pi", "settings.json"), false),
    };
    return {
      name: "pi-written/view",
      upstream: "lane (interop)",
      input: {},
      expected: record({ files, view }, roots) as JsonObject,
    };
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

/**
 * Pi reads a directory ovo wrote (crates/ovo-config/tests/fixtures/ovo-written, produced by
 * `OVO_UPDATE_FIXTURES=1 cargo test -p ovo-config --test it interop`), records its view, writes
 * through its own stores, and records the files after. Absent until the Rust side exists.
 */
async function ovoWrittenCase(): Promise<Case | undefined> {
  const source = join(FIXTURE_ROOT, "ovo-written");
  if (!existsSync(source)) {
    console.warn(`generate-config: ${source} is missing; run the Rust fixture update first`);
    return undefined;
  }
  const { root, roots } = makeRoot();
  try {
    const realRoot = realpathSync(root);
    const inputs: JsonObject = {};
    const copy = (rel: string, target: string): void => {
      const path = join(source, rel);
      if (!existsSync(path)) {
        return;
      }
      const text = readFileSync(path, "utf8");
      inputs[rel] = text;
      makeEntry(join(root, target), text.split("$ROOT").join(realRoot));
    };
    copy("agent/settings.json", "agent/settings.json");
    copy("agent/auth.json", "agent/auth.json");
    copy("agent/trust.json", "agent/trust.json");
    copy("project/.ovo/settings.json", "project/.pi/settings.json");
    const agentDir = join(root, "agent");
    const cwd = join(root, "project");
    const authPath = join(agentDir, "auth.json");
    if (existsSync(authPath)) {
      chmodSync(authPath, 0o600);
    }
    const settings = SettingsManager.create(cwd, agentDir);
    const auth = AuthStorage.create(authPath);
    const trust = new ProjectTrustStore(agentDir);
    const view = {
      settings: settings.getSettings(),
      defaultModel: settings.getDefaultModel(),
      compactionSettings: settings.getCompactionSettings(),
      notices: settings.getNotices(),
      credentials: await auth.list(),
      anthropic: readStoredCredential("anthropic", authPath),
      trustProject: trust.get(cwd),
    };
    settings.setTheme("pi-theme");
    settings.setProjectSkillPaths(["./pi-skill"]);
    await settings.flush();
    await auth.modify("openai", answer({ type: "api_key", key: "sk-fixture-openai" }));
    // An existing directory: trust keys of missing paths keep the unresolved spelling, so a
    // missing `later` would sort by /var vs /private/var on macOS and by its name on Linux.
    mkdirSync(join(root, "later"), { recursive: true });
    trust.set(join(root, "later"), true);
    const after = {
      "agent/settings.json": fileSnapshot(join(agentDir, "settings.json"), false),
      "agent/auth.json": fileSnapshot(authPath, true),
      "agent/trust.json": fileSnapshot(join(agentDir, "trust.json"), false),
      "project/.pi/settings.json": fileSnapshot(join(cwd, ".pi", "settings.json"), false),
    };
    return {
      name: "ovo-written/pi-view-and-pi-writes",
      upstream: "lane (interop)",
      input: { files: inputs },
      expected: record({ view, after }, roots) as JsonObject,
    };
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

type McpInput = {
  files?: Partial<Record<"global" | "project" | "target", string>>;
  steps: Step[];
};

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const optionalString = (value: unknown): Json => (typeof value === "string" ? value : null);
const optionalNumber = (value: unknown): Json => (typeof value === "number" ? value : null);

function normalizeMcpOAuth(value: unknown): JsonObject {
  const oauth = isObject(value) ? value : {};
  return {
    clientId: optionalString(oauth["clientId"]),
    clientSecret: optionalString(oauth["clientSecret"]),
    callbackPort: optionalNumber(oauth["callbackPort"]),
    callbackUrl: optionalString(oauth["callbackUrl"]),
    scope: optionalString(oauth["scope"]),
    clientName: optionalString(oauth["clientName"]),
    clientRegistration: optionalString(oauth["clientRegistration"]) ?? "auto",
    authServerMetadataUrl: optionalString(oauth["authServerMetadataUrl"]),
  };
}

function orderedExposureEntries(value: unknown): Json[] {
  if (!isObject(value)) {
    return [];
  }
  return Object.entries(value).map(([tool, exposure]) => [tool, String(exposure)]);
}

/** The typed, normalized view ovo exposes of one upstream entry. */
function normalizeMcpServer(entry: {
  name: string;
  source: string;
  scope?: string;
  override?: string;
  config: unknown;
}): JsonObject {
  const config = entry.config as Record<string, unknown>;
  // The transport validation chose: a string url is validated as HTTP, anything else fell
  // through to stdio.
  const http = typeof config["url"] === "string";
  const auth = isObject(config["auth"]) ? config["auth"] : {};
  return {
    name: entry.name,
    source: entry.source,
    scope: entry.scope ?? null,
    override: entry.override ?? null,
    transport: http ? "http" : "stdio",
    command: http ? null : optionalString(config["command"]),
    args: http || !Array.isArray(config["args"]) ? [] : (config["args"] as Json[]),
    env: http || !isObject(config["env"]) ? {} : (config["env"] as JsonObject),
    cwd: http ? null : optionalString(config["cwd"]),
    url: http ? optionalString(config["url"]) : null,
    headers: !http || !isObject(config["headers"]) ? {} : (config["headers"] as JsonObject),
    oauth: http && config["oauth"] !== undefined ? normalizeMcpOAuth(config["oauth"]) : null,
    authProvider: http ? optionalString(auth["provider"]) : null,
    description: optionalString(config["description"]),
    enabled: typeof config["enabled"] === "boolean" ? config["enabled"] : true,
    timeout: typeof config["timeout"] === "number" ? config["timeout"] : 60,
    protocol: optionalString(config["protocol"]) ?? "auto",
    exposure: optionalString(config["exposure"]) ?? "codemode",
    toolExposure: orderedExposureEntries(config["toolExposure"]),
  };
}

function normalizeMcpLoad(loaded: ReturnType<typeof loadMcpConfig>, tools: string[]): JsonObject {
  return {
    servers: loaded.servers.map((entry) => normalizeMcpServer(entry)),
    autoEnableCodemode: loaded.autoEnableCodemode ?? true,
    errors: loaded.errors,
    exposures: loaded.servers.flatMap((entry) =>
      tools.map((tool) => ({
        server: entry.name,
        tool,
        exposure: getMcpToolExposure(entry.config, tool),
      })),
    ),
  };
}

function mcpVectorPaths(root: string): Record<"global" | "project" | "target", string> {
  return {
    global: join(root, "agent", "mcp.json"),
    project: join(root, "project", ".pi", "mcp.json"),
    target: join(root, "target", "mcp.json"),
  };
}

function mcpFileSnapshot(paths: Record<"global" | "project" | "target", string>): JsonObject {
  return {
    global: fileSnapshot(paths.global, false),
    project: fileSnapshot(paths.project, false),
    target: fileSnapshot(paths.target, false),
  };
}

/** Run load and file-edit steps through pi's own MCP config functions. */
function runMcp(input: McpInput): Json[] {
  const { root, roots } = makeRoot();
  try {
    const realRoot = realpathSync(root);
    const paths = mcpVectorPaths(root);
    for (const [scope, content] of Object.entries(input.files ?? {})) {
      if (content !== undefined) {
        makeEntry(
          paths[scope as "global" | "project" | "target"],
          content.split("$ROOT").join(realRoot),
        );
      }
    }
    const results: Json[] = [];
    let lastFiles = "";
    for (const step of input.steps) {
      const out: JsonObject = {};
      try {
        switch (step.op) {
          case "load": {
            const tools = Array.isArray(step["tools"])
              ? step["tools"].map((tool) => str(tool))
              : [];
            const loaded = loadMcpConfig({
              agentDir: join(root, "agent"),
              cwd: join(root, "project"),
              projectTrusted: step["trusted"] === true,
            });
            out["value"] = normalizeMcpLoad(loaded, tools);
            break;
          }
          case "add": {
            const name = str(step["name"]);
            const validated = validateMcpServerConfig(name, step["server"]);
            if (typeof validated === "string") {
              throw new TypeError(validated);
            }
            out["value"] = { replaced: addMcpServerConfig(paths.target, name, validated) };
            break;
          }
          case "remove":
            out["value"] = { removed: removeMcpServerConfig(paths.target, str(step["name"])) };
            break;
          case "update":
            updateMcpServerConfig(paths.target, str(step["name"]), asNever(step["patch"]));
            out["value"] = { updated: true };
            break;
          case "writeFile": {
            const scope = str(step["scope"]) as "global" | "project" | "target";
            makeEntry(paths[scope], str(step["content"]).split("$ROOT").join(realRoot));
            out["value"] = { written: true };
            break;
          }
          default:
            throw new Error(`unknown op ${step.op}`);
        }
      } catch (error) {
        out["error"] = errorMessage(error);
      }
      const files = mcpFileSnapshot(paths);
      if (j(files) !== lastFiles) {
        out["files"] = files;
      }
      lastFiles = j(files);
      results.push(record(out, roots));
    }
    return results;
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

const MCP_STDIO_ADD = {
  command: "run",
  args: ["--flag"],
  env: { TOKEN: "${TOKEN}" },
  cwd: "work",
  description: "Alpha server",
  timeout: 12.5,
  protocol: "2026-07-28",
  exposure: "direct",
  toolExposure: { "get_*": "deferred" },
};

const MCP_HTTP_ADD = {
  url: "https://example.com/mcp",
  headers: { Authorization: "Bearer ${TOKEN}" },
  oauth: {
    clientId: "client",
    clientSecret: "${CLIENT_SECRET}",
    callbackPort: 65535,
    callbackUrl: "http://127.0.0.1:65535/callback",
    scope: "read write",
    clientName: "test client",
    clientRegistration: "dcr",
    authServerMetadataUrl: "https://idp.example/metadata",
  },
  auth: { provider: "user-provider" },
  description: "HTTP server",
  timeout: 2.5,
  exposure: "hidden",
};

// Whole-field replacement makes the project toolExposure order alone decide
// wildcard precedence, so permuting that order must permute tool results.
function permutations<T>(items: T[]): T[][] {
  if (items.length <= 1) {
    return [items];
  }
  const out: T[][] = [];
  for (const [index, item] of items.entries()) {
    const rest = [...items.slice(0, index), ...items.slice(index + 1)];
    for (const tail of permutations(rest)) {
      out.push([item, ...tail]);
    }
  }
  return out;
}

function overrideOrderScenario(): Scenario<McpInput> {
  const exposures: Array<[string, string]> = [
    ["a_*", "direct"],
    ["*", "hidden"],
    ["exact", "deferred"],
  ];
  const orders = permutations(exposures);
  const globalServers: Record<string, Json> = {};
  const projectServers: Record<string, Json> = {};
  for (const [index, order] of orders.entries()) {
    const name = `perm${index}`;
    globalServers[name] = {
      command: `perm-${index}`,
      exposure: "direct",
      toolExposure: { global_only: "direct", "a_*": "deferred", "*": "deferred" },
    };
    const toolExposure: Record<string, string> = {};
    for (const [key, value] of order) {
      toolExposure[key] = value;
    }
    projectServers[name] = { exposure: "codemode", toolExposure };
  }
  globalServers["replaced"] = {
    command: "global-replaced",
    exposure: "hidden",
    toolExposure: { gone: "direct", "*": "hidden" },
  };
  projectServers["replaced"] = {
    command: "project-replaced",
    toolExposure: { kept: "direct" },
  };
  globalServers["untouched"] = { command: "untouched" };
  return {
    name: "load/override-order-permutations",
    upstream: "lane (extensions/mcp/config.ts whole-field override replacement)",
    input: {
      files: {
        global: pretty({ mcpServers: globalServers }),
        project: pretty({ mcpServers: projectServers }),
      },
      steps: [
        {
          op: "load",
          trusted: true,
          tools: ["a_x", "exact", "global_only", "gone", "kept", "other"],
        },
      ],
    },
  };
}

const MCP_SCENARIOS: Array<Scenario<McpInput>> = [
  {
    name: "load/missing-empty",
    upstream: "lane (extensions/mcp/config.ts loadMcpConfig)",
    input: {
      steps: [
        { op: "load", trusted: false },
        { op: "load", trusted: true },
      ],
    },
  },
  {
    name: "load/global-fields-and-entry-errors",
    upstream: "lane (pi-mcp config validation and pi exposure validation)",
    input: {
      files: {
        global: `\uFEFF${pretty({
          autoEnableCodemode: false,
          futureTopLevel: { kept: true },
          mcpServers: {
            stdio: {
              command: "server",
              args: ["--flag"],
              env: { TOKEN: "${TOKEN}" },
              cwd: "work",
              description: "stdio server",
              enabled: false,
              timeout: 12.5,
              protocol: "2026-07-28",
              exposure: "direct",
              toolExposure: { exact: "hidden", "get_*": "codemode-deferred" },
              future: { kept: true },
            },
            http: {
              url: "https://example.com/mcp",
              headers: { Authorization: "Bearer ${TOKEN}" },
              oauth: {
                clientId: "client",
                clientSecret: "${CLIENT_SECRET}",
                callbackPort: 65535,
                callbackUrl: "http://127.0.0.1:65535/callback",
                scope: "read write",
                clientName: "test client",
                clientRegistration: "auto",
                authServerMetadataUrl: "https://idp.example/metadata",
              },
              auth: { provider: "user-provider" },
            },
            bad: { args: ["no command"] },
            "bad name": { command: "x" },
          },
        })}`,
      },
      steps: [
        {
          op: "load",
          trusted: false,
          tools: ["exact", "get_thing", "other"],
        },
      ],
    },
  },
  {
    name: "load/trusted-project-layering",
    upstream: "lane (extensions/mcp/config.ts trusted layering)",
    input: {
      files: {
        global: pretty({
          autoEnableCodemode: false,
          mcpServers: {
            one: {
              url: "https://one.example/mcp",
              headers: { Authorization: "Bearer user" },
            },
            two: { command: "global-two" },
          },
        }),
        project: pretty({
          autoEnableCodemode: true,
          mcpServers: {
            one: {
              exposure: "hidden",
              toolExposure: { exact: "direct", "get_*": "deferred" },
            },
            two: { command: "project-two", exposure: "direct" },
            three: { command: "project-three" },
          },
        }),
      },
      steps: [
        { op: "load", trusted: false },
        {
          op: "load",
          trusted: true,
          tools: ["exact", "get_value", "other"],
        },
      ],
    },
  },
  {
    name: "load/invalid-project-keeps-prior-valid",
    upstream: "lane (extensions/mcp/config.ts replacement failure cases)",
    input: {
      files: {
        global: pretty({
          mcpServers: {
            keep: { command: "global-keep", exposure: "direct" },
            other: { command: "global-other" },
          },
        }),
        project: pretty({
          mcpServers: {
            keep: { command: "project-keep", timeout: 0 },
            other: { exposure: "hidden", description: "not allowed" },
            missing: { enabled: false },
          },
        }),
      },
      steps: [{ op: "load", trusted: true }],
    },
  },
  {
    name: "load/collisions-and-auth-scope",
    upstream: "lane (namespace collisions and auth provider scope)",
    input: {
      files: {
        global: pretty({
          mcpServers: {
            "dash-name": { command: "dash" },
            dash_name: { command: "collision" },
            "loop-auth": {
              url: "http://127.0.0.1/mcp",
              auth: { provider: "user-provider" },
            },
            "bad-auth": {
              url: "http://example.com/mcp",
              auth: { provider: "user-provider" },
            },
          },
        }),
        project: pretty({
          mcpServers: {
            "loop-auth": {
              url: "http://localhost/mcp",
              auth: { provider: "user-provider" },
            },
            // The raw url key decides the auth rejection even when the
            // validated transport is stdio.
            "dash-name": {
              type: "stdio",
              command: "project-dash",
              url: "https://dash.example/mcp",
              auth: { provider: "user-provider" },
            },
          },
        }),
      },
      steps: [{ op: "load", trusted: true }],
    },
  },
  {
    name: "load/oauth-validation-matrix",
    upstream: "lane (pi-mcp validateOAuth)",
    classes: ["url-normalization"],
    input: {
      files: {
        global: j({
          mcpServers: {
            "port-low": { url: "https://low.example/mcp", oauth: { callbackPort: 1 } },
            "port-high": { url: "https://high.example/mcp", oauth: { callbackPort: 65535 } },
            "port-zero": { url: "https://zero.example/mcp", oauth: { callbackPort: 0 } },
            "port-too-high": {
              url: "https://too-high.example/mcp",
              oauth: { callbackPort: 65536 },
            },
            "port-mismatch": {
              url: "https://mismatch.example/mcp",
              oauth: { callbackPort: 2, callbackUrl: "http://127.0.0.1:1/callback" },
            },
            "default-port": {
              url: "https://default.example/mcp",
              oauth: { callbackPort: 1, callbackUrl: "http://127.0.0.1:80/callback" },
            },
            "metadata-loopback": {
              url: "https://metadata.example/mcp",
              oauth: { authServerMetadataUrl: "http://[::1]:8080/metadata" },
            },
            "metadata-remote-http": {
              url: "https://metadata.example/mcp",
              oauth: { authServerMetadataUrl: "http://idp.example/metadata" },
            },
            cimd: {
              url: "https://cimd.example/mcp",
              oauth: { clientRegistration: "cimd", callbackUrl: "http://localhost/callback" },
            },
            "cimd-ipv6": {
              url: "https://cimd.example/mcp",
              oauth: { clientRegistration: "cimd", callbackUrl: "http://[::1]/callback" },
            },
            "cimd-conflict": {
              url: "https://cimd.example/mcp",
              oauth: { clientRegistration: "cimd", clientId: "client" },
            },
          },
        }),
      },
      steps: [{ op: "load", trusted: false }],
    },
  },
  {
    name: "load/transport-selection",
    upstream: "lane (pi-mcp transport selection)",
    input: {
      files: {
        global: j({
          mcpServers: {
            sse: { type: "sse", url: "https://sse.example/mcp" },
            mismatch: { type: "stdio", url: "https://wrong.example/mcp" },
            "explicit-http": { type: "http", url: "https://http.example/mcp" },
            "streamable-http": { type: "streamable-http", url: "https://stream.example/mcp" },
            "explicit-stdio": { type: "stdio", command: "run" },
            both: { command: "ignored", url: "https://both.example/mcp" },
            "wrong-stdio-type": { type: "http", command: "run" },
            "nonstring-url": { command: "run", url: 7 },
          },
        }),
      },
      steps: [{ op: "load", trusted: false }],
    },
  },
  {
    name: "load/exposure-order-and-wildcards",
    upstream: "lane (core/mcp-servers getMcpToolExposure)",
    input: {
      files: {
        global: j({
          mcpServers: {
            exposures: {
              command: "run",
              exposure: "codemode",
              toolExposure: {
                "z*": "direct",
                "*": "hidden",
                exact: "deferred",
                alias: "codemode-deferred",
              },
            },
          },
        }),
      },
      steps: [
        {
          op: "load",
          trusted: false,
          tools: ["exact", "zoo", "other", "line\rwrap", "line\nwrap", "line\u2028wrap", "alias"],
        },
      ],
    },
  },
  overrideOrderScenario(),
  {
    name: "load/numeric-server-order",
    upstream: "lane (Object.entries key order)",
    input: {
      files: {
        global:
          '{"mcpServers":{"2":{"command":"two"},"10":{"command":"ten"},"a":{"command":"a"},"02":{"command":"zero-two"},"1":{"command":"one"}}}',
      },
      steps: [{ op: "load", trusted: false }],
    },
  },
  {
    name: "load/auto-enable-last-valid-boolean",
    upstream: "lane (extensions/mcp/config.ts autoEnableCodemode)",
    input: {
      files: {
        global: j({ autoEnableCodemode: false }),
        project: j({ autoEnableCodemode: "yes" }),
      },
      steps: [
        { op: "load", trusted: true },
        { op: "writeFile", scope: "project", content: j({ autoEnableCodemode: true }) },
        { op: "load", trusted: true },
      ],
    },
  },
  {
    name: "load/malformed-json",
    upstream: "lane (JSON.parse file diagnostic)",
    classes: ["engine-error-text"],
    input: {
      files: { global: "{ invalid json" },
      steps: [{ op: "load", trusted: false }],
    },
  },
  {
    name: "load/document-shape",
    upstream: "lane (mcpServers document shape)",
    input: {
      files: {
        global: j({ mcpServers: [] }),
      },
      steps: [
        { op: "load", trusted: false },
        { op: "writeFile", scope: "global", content: j([]) },
        { op: "load", trusted: false },
      ],
    },
  },
  {
    name: "edit/add-create-and-replace",
    upstream: "lane (extensions/mcp/config.ts addMcpServerConfig)",
    input: {
      steps: [
        { op: "add", name: "alpha", server: MCP_STDIO_ADD },
        { op: "add", name: "alpha", server: MCP_HTTP_ADD },
      ],
    },
  },
  {
    name: "edit/update-preserves-indentation-and-unknown-keys",
    upstream: "lane (extensions/mcp/config.ts updateMcpServerConfig indentation)",
    input: {
      files: {
        target:
          '\uFEFF{\n\t"mcpServers": {\n\t\t"alpha": {\n\t\t\t"command": "run",\n\t\t\t"enabled": false,\n\t\t\t"exposure": "direct",\n\t\t\t"future": {"kept": true}\n\t\t}\n\t},\n\t"unrelated": {"kept": [1, 2]}\n}',
      },
      steps: [
        {
          op: "update",
          name: "alpha",
          patch: { enabled: true, exposure: "codemode" },
        },
      ],
    },
  },
  {
    name: "edit/override-keeps-default-values",
    upstream: "lane (extensions/mcp/config.ts bare override updates)",
    input: {
      files: {
        target: pretty({
          mcpServers: { alpha: { enabled: false, exposure: "hidden" } },
        }),
      },
      steps: [
        {
          op: "update",
          name: "alpha",
          patch: { enabled: true, exposure: "codemode" },
        },
      ],
    },
  },
  {
    name: "edit/remove-and-absent-rewrite",
    upstream: "lane (extensions/mcp/config.ts removeMcpServerConfig)",
    input: {
      files: {
        target:
          '{\n    "mcpServers": {"alpha": {"command": "alpha"}, "beta": {"command": "beta"}},\n    "unrelated": true\n}',
      },
      steps: [
        { op: "remove", name: "alpha" },
        { op: "remove", name: "alpha" },
      ],
    },
  },
  {
    name: "edit/replacement-position-and-external-edit",
    upstream: "lane (extensions/mcp/config.ts same-position replacement and unrelated keys)",
    input: {
      files: {
        target: pretty({
          mcpServers: {
            alpha: { command: "alpha" },
            beta: { command: "beta" },
          },
          unrelated: "before",
        }),
      },
      steps: [
        {
          op: "add",
          name: "alpha",
          server: { command: "replacement", exposure: "hidden" },
        },
        {
          op: "writeFile",
          scope: "target",
          content: pretty({
            mcpServers: {
              alpha: { command: "alpha" },
              beta: { command: "beta" },
            },
            unrelated: "external",
          }),
        },
        { op: "update", name: "beta", patch: { enabled: false } },
      ],
    },
  },
  {
    name: "edit/numeric-server-key-order",
    upstream: "lane (JSON.stringify object key order)",
    input: {
      steps: [
        { op: "add", name: "2", server: { command: "two" } },
        { op: "add", name: "10", server: { command: "ten" } },
        { op: "add", name: "1", server: { command: "one" } },
      ],
    },
  },
];

function mcpCases(): Case[] {
  const cases: Case[] = [];
  for (const scenario of MCP_SCENARIOS) {
    cases.push({
      name: scenario.name,
      upstream: scenario.upstream,
      input: scenario.input,
      expected: { steps: runMcp(scenario.input) },
      ...(scenario.classes ? { classes: scenario.classes } : {}),
    });
  }
  return cases;
}

const SETTINGS_FORMAT =
  "steps over SettingsManager.create($ROOT/project, $ROOT/agent) or inMemory; get → value|error, set → value?|thrown?|writeErrors?; files.{global,project,projectConfigDir} after a step, present only when they changed (first step always); env maps PI_* to OVO_*";

writeVectors("settings.json", SETTINGS_FORMAT, await settingsCases());
writeVectors(
  "mcp.json",
  "steps over pi loadMcpConfig/addMcpServerConfig/removeMcpServerConfig/updateMcpServerConfig; load values are ovo's typed normalized view; files.{global,project,target} after a step, present only when changed",
  mcpCases(),
);
writeVectors(
  "auth.json",
  "steps over $ROOT/agent/auth.json; read = AuthStorage.read (resolved), readStored = raw entry, strict* = ReadOnlyAuthStorage; files {file {text, mode}, agentDir {mode, entries}} after a step, present only when changed",
  await authCases(),
);
writeVectors(
  "resolution.json",
  "ModelRuntime over $ROOT/agent/{auth,models}.json with env and runtime keys; per query getApiKeyAndHeaders and getProviderAuthStatus; envVars are the provider's key variables in priority order",
  await resolutionCases(),
);
writeVectors(
  "models.json",
  "load: ModelConfig.load of input.file; compose: provider catalog without (baseModels) and with models.json (models), registry error",
  await modelsCases(),
);
writeVectors(
  "trust.json",
  "steps over ProjectTrustStore($ROOT/agent) with HOME=$ROOT/home; cwd relative to $ROOT; resolve uses hasUI false and no extensions; files {file, agentDir} present only when changed",
  await trustCases(),
);
writeVectors(
  "keybindings.json",
  "key-id grammar, KEYBINDINGS defaults, keybindings.json loading",
  keybindingsCases(),
);
writeVectors(
  "paths.json",
  "normalizePath/resolvePath/canonicalizePath/pathsEqual and getAgentDir; layout cases record runMigrations before/after trees",
  [...pathsCases(), ...layoutCases()],
);
const interop: Case[] = [await piWrittenCase()];
const ovoWritten = await ovoWrittenCase();
if (ovoWritten) {
  interop.push(ovoWritten);
}
writeVectors(
  "interop.json",
  "pi-written: files pi wrote and pi's view; ovo-written: pi's view of ovo's fixture files and the files after pi writes",
  interop,
);
