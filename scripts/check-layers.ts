// Layer gate (ARCHITECTURE §3): the dependency direction and what each
// layer may pull in. Every check reads `cargo tree` for one package alone,
// so features are resolved for that package and the workspace's feature
// unification cannot hide a leak.
import { execSync } from "node:child_process";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

const tree = (args: string) => execSync(`cargo tree ${args}`, { encoding: "utf8" });
const HTTP_STACK = /\b(reqwest|hyper|rustls|h2)\b/;
// Any async runtime or executor: tokio, tokio-util, and the futures
// family (futures-executor arrives with `futures`).
const RUNTIME = /\b(tokio|tokio-util|futures|futures-[a-z]+)\b/;
// The Bedrock SDK graph; aws-lc-rs is rustls cryptography, not an AWS SDK dependency.
const AWS_SDK_STACK =
  /\baws-(?:config|credential-types|sigv4|smithy-[a-z0-9-]+|sdk-[a-z0-9-]+|runtime|types)\b/;

function forbid(label: string, args: string, banned: RegExp, what: string): void {
  const out = tree(args);
  const hit = banned.exec(out);
  if (hit) {
    console.error(`${label} pulls ${hit[0]} (${what}):\n${out}`);
    process.exitCode = 1;
  } else {
    console.log(`layers: ${label} has no ${what}`);
  }
}

// Inverted tree: every feature edge that activates `tokio`, so the gate
// sees tokio's enabled features rather than the forward list.
const tokioBlock = /tokio feature "([a-z_-]+)"/g;
function forbidTokioHostFeatures(label: string, args: string): void {
  const features = tree(`${args} -e features,no-dev -i tokio --prefix none`);
  const enabled = [...features.matchAll(tokioBlock)].map((m) => m[1] ?? "");
  const leaks = enabled.filter((f) => ["process", "fs", "net"].includes(f));
  if (leaks.length > 0) {
    console.error(`${label} enables tokio ${leaks.join(", ")}:\n${features}`);
    process.exitCode = 1;
  }
}

// ovo-ai without default features is pi-ai's runtime-free half (types,
// json, text, transcript): no HTTP stack and no async runtime.
forbid(
  "ovo-ai --no-default-features",
  "-p ovo-ai --no-default-features -e normal",
  HTTP_STACK,
  "HTTP stack",
);
forbid(
  "ovo-ai --no-default-features",
  "-p ovo-ai --no-default-features -e normal",
  RUNTIME,
  "async runtime",
);
// Default ovo-ai features include HTTP and host support but never the opt-in
// Bedrock/AWS dependency graph.
forbid("ovo-ai default features", "-p ovo-ai -e normal", AWS_SDK_STACK, "AWS SDK dependency graph");

// `runtime` alone (no `http`/`host`) must not enable tokio process/fs/net.
forbidTokioHostFeatures(
  "ovo-ai --features runtime",
  "-p ovo-ai --no-default-features --features runtime",
);
forbid("ovo-schema", "-p ovo-schema -e normal", RUNTIME, "async runtime");

// ovo-agent is transport-agnostic, and without `runtime` it is only the
// message types.
forbid("ovo-agent", "-p ovo-agent -e normal", HTTP_STACK, "HTTP stack");
forbidTokioHostFeatures("ovo-agent", "-p ovo-agent");
forbid(
  "ovo-agent --no-default-features",
  "-p ovo-agent --no-default-features -e normal",
  RUNTIME,
  "async runtime",
);

const metadataJson = execSync("cargo metadata --format-version 1 --no-deps", { encoding: "utf8" });
// oxlint-disable-next-line no-unsafe-type-assertion -- cargo metadata JSON shape is inherent
const cargoMetadata = JSON.parse(metadataJson) as {
  packages: Array<{
    name: string;
    dependencies: Array<{
      name: string;
      kind: unknown;
      optional: boolean;
      features: string[];
      uses_default_features: boolean;
    }>;
  }>;
};

function checkWorkspaceDeps(
  pkgName: string,
  allowed: string[],
  requireNoDefaultFeatures: boolean,
): void {
  const pkg = cargoMetadata.packages.find((p) => p.name === pkgName);
  if (!pkg) {
    console.error(`${pkgName} not found in workspace metadata`);
    process.exitCode = 1;
    return;
  }
  const normal = pkg.dependencies.filter((d) => d.kind === null);
  const workspace = normal.filter((d) => d.name.startsWith("ovo-"));
  const badWorkspace = workspace
    .filter(
      (d) => !allowed.includes(d.name) || (requireNoDefaultFeatures && d.uses_default_features),
    )
    .map((d) => (d.uses_default_features ? `${d.name} (default features)` : d.name));
  if (badWorkspace.length > 0) {
    console.error(`${pkgName} workspace deps violate the layering: ${badWorkspace.join(", ")}`);
    process.exitCode = 1;
  } else {
    console.log(`layers: ${pkgName} workspace deps are clean`);
  }
}

// ovo-session is synchronous and runtime-free (ARCHITECTURE §9): it uses the
// runtime-free halves of ovo-ai and ovo-agent only, and its whole normal
// dependency tree holds no async runtime, executor or HTTP transport.
checkWorkspaceDeps("ovo-session", ["ovo-ai", "ovo-agent"], true);
forbid("ovo-session", "-p ovo-session -e normal", RUNTIME, "async runtime");
forbid("ovo-session", "-p ovo-session -e normal", HTTP_STACK, "HTTP stack");

checkWorkspaceDeps("ovo-mcp", ["ovo-ai", "ovo-config", "ovo-tools"], true);
forbid("ovo-mcp", "-p ovo-mcp -e normal", HTTP_STACK, "HTTP stack");

checkWorkspaceDeps("ovo-ext", ["ovo-ai", "ovo-agent", "ovo-session"], true);
forbid("ovo-ext", "-p ovo-ext -e normal", HTTP_STACK, "HTTP stack");
forbidTokioHostFeatures("ovo-ext", "-p ovo-ext");

// ovo-harness is the session runtime: a subset of the workspace crates only,
// with ovo-ai/ovo-agent used through exactly their runtime feature. Its own
// tokio dependency is sync+time only; process/fs host features arrive through
// ovo-tools, the host execution layer.
const harnessPkg = cargoMetadata.packages.find((p) => p.name === "ovo-harness");
if (harnessPkg) {
  const normal = harnessPkg.dependencies.filter((d) => d.kind === null);
  const workspace = normal.filter((d) => d.name.startsWith("ovo-"));
  const allowed = new Set([
    "ovo-ai",
    "ovo-agent",
    "ovo-session",
    "ovo-tools",
    "ovo-config",
    "ovo-ext",
  ]);
  const badWorkspace = workspace.filter((d) => !allowed.has(d.name)).map((d) => d.name);
  const badRuntime = ["ovo-ai", "ovo-agent"]
    .filter((name) => {
      const entry = workspace.find((d) => d.name === name);
      return (
        !entry ||
        entry.uses_default_features ||
        entry.features.length !== 1 ||
        entry.features[0] !== "runtime"
      );
    })
    .map((name) => `${name} (exactly the runtime feature)`);
  const tokioEntry = normal.find((d) => d.name === "tokio");
  const tokioFeatures = tokioEntry?.features ?? [];
  const badTokio = tokioEntry
    ? tokioFeatures.filter((feature) => !["sync", "time"].includes(feature))
    : ["missing tokio dependency"];
  const violations = [
    ...badWorkspace,
    ...badRuntime,
    ...badTokio.map((feature) => `tokio feature ${feature}`),
  ];
  if (violations.length > 0) {
    console.error(`ovo-harness deps violate the layering: ${violations.join(", ")}`);
    process.exitCode = 1;
  }
} else {
  console.error("ovo-harness not found in workspace metadata");
  process.exitCode = 1;
}
forbid("ovo-harness", "-p ovo-harness -e normal", HTTP_STACK, "HTTP stack");

// ovo-rpc owns the non-interactive modes downstream of the harness. It is
// transport-free and may combine the harness with its lower layers, but it
// never assembles host configuration or reaches ovo-host. The runtime-free
// halves of ovo-ai/ovo-agent are enough for its typed records; async runtime
// and process control arrive through the harness/tools layer it drives.
const rpcPkg = cargoMetadata.packages.find((p) => p.name === "ovo-rpc");
if (rpcPkg) {
  const normal = rpcPkg.dependencies.filter((d) => d.kind === null);
  const workspace = normal.filter((d) => d.name.startsWith("ovo-"));
  const allowed = new Set(["ovo-ai", "ovo-agent", "ovo-tools", "ovo-harness", "ovo-ext"]);
  const violations = workspace
    .filter(
      (d) =>
        !allowed.has(d.name) ||
        (["ovo-ai", "ovo-agent", "ovo-tools"].includes(d.name) && d.uses_default_features),
    )
    .map((d) => (d.uses_default_features ? `${d.name} (default features)` : d.name));
  if (violations.length > 0) {
    console.error(`ovo-rpc deps violate the layering: ${violations.join(", ")}`);
    process.exitCode = 1;
  } else {
    console.log("layers: ovo-rpc workspace deps are clean");
  }
} else {
  console.error("ovo-rpc not found in workspace metadata");
  process.exitCode = 1;
}
forbid("ovo-rpc", "-p ovo-rpc -e normal", HTTP_STACK, "HTTP stack");

// ovo-host is the host assembly layer: it is the one crate allowed to combine
// the HTTP client, process environment, credentials, settings, trust, models,
// resources, and session selection. Its workspace surface is the harness crate
// plus the harness layer's workspace set; ovo-ai enters only through the
// host/http features and ovo-agent only through its runtime feature.
const hostPkg = cargoMetadata.packages.find((p) => p.name === "ovo-host");
if (hostPkg) {
  const normal = hostPkg.dependencies.filter((d) => d.kind === null);
  const workspace = normal.filter((d) => d.name.startsWith("ovo-"));
  const allowed = new Set([
    "ovo-ai",
    "ovo-agent",
    "ovo-session",
    "ovo-tools",
    "ovo-config",
    "ovo-ext",
    "ovo-harness",
  ]);
  const badWorkspace = workspace.filter((d) => !allowed.has(d.name)).map((d) => d.name);
  const exactFeatures = (name: string, features: string[]): string[] => {
    const entry = workspace.find((d) => d.name === name);
    if (
      !entry ||
      entry.uses_default_features ||
      entry.features.length !== features.length ||
      !features.every((feature) => entry.features.includes(feature))
    ) {
      return [`${name} (exactly ${features.join("+")})`];
    }
    return [];
  };
  const violations = [
    ...badWorkspace,
    ...exactFeatures("ovo-ai", ["host", "http"]),
    ...exactFeatures("ovo-agent", ["runtime"]),
  ];
  if (violations.length > 0) {
    console.error(`ovo-host deps violate the layering: ${violations.join(", ")}`);
    process.exitCode = 1;
  } else {
    console.log("layers: ovo-host workspace deps are clean");
  }
} else {
  console.error("ovo-host not found in workspace metadata");
  process.exitCode = 1;
}

// ovo-cli is the binary: it may add the host assembly layer on top of the
// harness's set, and ovo-testkit only as a dev-dependency or behind test-faux.
// As with ovo-harness, `forbidTokioHostFeatures` is not called: ovo-cli
// legitimately pulls tokio process/fs through ovo-tools.
const cliPkg = cargoMetadata.packages.find((p) => p.name === "ovo-cli");
if (cliPkg) {
  const normal = cliPkg.dependencies.filter((d) => d.kind === null && !d.optional);
  const workspace = normal.filter((d) => d.name.startsWith("ovo-")).map((d) => d.name);
  const allowed = new Set([
    "ovo-ai",
    "ovo-agent",
    "ovo-session",
    "ovo-tools",
    "ovo-ext",
    "ovo-harness",
    "ovo-host",
    "ovo-rpc",
    "ovo-config",
  ]);
  const badWorkspace = workspace.filter((n) => !allowed.has(n));
  if (badWorkspace.length > 0) {
    console.error(`ovo-cli workspace deps violate the layering: ${badWorkspace.join(", ")}`);
    process.exitCode = 1;
  } else {
    console.log("layers: ovo-cli workspace deps are clean");
  }
  const testkitEntries = cliPkg.dependencies.filter((d) => d.name === "ovo-testkit");
  const allOptional = testkitEntries.every((d) => d.optional);
  if (allOptional) {
    console.log("layers: ovo-cli keeps ovo-testkit behind test-faux");
  } else {
    console.error("ovo-cli depends on ovo-testkit outside the test-faux feature");
    process.exitCode = 1;
  }
} else {
  console.error("ovo-cli not found in workspace metadata");
  process.exitCode = 1;
}

// ovo-tools is the host execution layer: it may use tokio `process` (and is
// the only one of ovo-agent/ovo-session/ovo-tools allowed to do so), while
// remaining transport-free and depending only on ovo-ai/ovo-agent internally.
checkWorkspaceDeps("ovo-tools", ["ovo-ai", "ovo-agent"], false);
const toolsTree = execSync("cargo tree -p ovo-tools -e normal", { encoding: "utf8" });
const toolsBanned = /\b(reqwest|hyper|rustls|h2)\b/.exec(toolsTree);
if (toolsBanned) {
  console.error(`ovo-tools pulls ${toolsBanned[0]}:\n${toolsTree}`);
  process.exitCode = 1;
} else {
  console.log("layers: ovo-tools tree is clean");
}

// ovo-config is the synchronous, runtime-free configuration layer: it may use
// only the runtime-free halves of ovo-ai and ovo-schema and must receive every
// host fact explicitly.
checkWorkspaceDeps("ovo-config", ["ovo-ai", "ovo-schema"], true);
forbid("ovo-config", "-p ovo-config -e normal", RUNTIME, "async runtime");
forbid("ovo-config", "-p ovo-config -e normal", HTTP_STACK, "HTTP stack");

const forbiddenConfigHostAccess =
  /\bstd::process\b|\bCommand::new\b|\bstd::env::(var|var_os|vars|home_dir|current_dir)\b|\benv::var\(/;

function rustFiles(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) {
      return rustFiles(path);
    }
    return entry.isFile() && entry.name.endsWith(".rs") ? [path] : [];
  });
}

let configHostAccessFound = false;
for (const file of rustFiles("crates/ovo-config/src")) {
  const text = readFileSync(file, "utf8");
  // Unit-test modules may spawn test binaries and inject test env; the host
  // prohibition applies to the library artifact, not to cfg(test) code.
  const testModule = /^#\[cfg\(test\)\]\s*(?:#\[[\s\S]*?\]\s*)*mod\s+tests/m.exec(text);
  const production = testModule ? text.slice(0, testModule.index) : text;
  const lines = production.split("\n");
  for (const [index, line] of lines.entries()) {
    if (forbiddenConfigHostAccess.test(line)) {
      console.error(`ovo-config host access is forbidden at ${file}:${index + 1}: ${line.trim()}`);
      process.exitCode = 1;
      configHostAccessFound = true;
    }
  }
}
if (!configHostAccessFound) {
  console.log("layers: ovo-config sources have no host access");
}
