// Layer gate: `ovo-ai --no-default-features` must not pull the HTTP
// transport stack (reqwest/hyper/rustls/h2) — part-B deps are optional.
import { execSync } from "node:child_process";

const out = execSync("cargo tree -p ovo-ai --no-default-features -e normal", {
  encoding: "utf8",
});
const banned = /\b(reqwest|hyper|rustls|h2)\b/.exec(out);
if (banned) {
  console.error(`no-default-features build pulls ${banned[0]}:\n${out}`);
  process.exitCode = 1;
} else {
  console.log("layers: no-default-features tree is clean");
}

// `host` gates process/fs: the default-free tree must not enable
// tokio's process/fs/net either.
// Inverted tree: every feature edge that activates `tokio`, so the
// gate sees tokio's enabled features rather than the forward list.
const features = execSync(
  "cargo tree -p ovo-ai --no-default-features -e features,no-dev -i tokio --prefix none",
  { encoding: "utf8" },
);
const tokioBlock = /tokio feature "([a-z_-]+)"/g;
const enabled = [...features.matchAll(tokioBlock)].map((m) => m[1] ?? "");
const hostLeaks = enabled.filter((f) => ["process", "fs", "net"].includes(f));
if (hostLeaks.length > 0) {
  console.error(`no-default-features enables tokio ${hostLeaks.join(", ")}:\n${features}`);
  process.exitCode = 1;
}

// ovo-agent is transport-agnostic: its normal dependency tree must not pull
// the HTTP stack or tokio process/fs/net features.
const agentTree = execSync("cargo tree -p ovo-agent -e normal", { encoding: "utf8" });
const agentBanned = /\b(reqwest|hyper|rustls|h2)\b/.exec(agentTree);
if (agentBanned) {
  console.error(`ovo-agent pulls ${agentBanned[0]}:\n${agentTree}`);
  process.exitCode = 1;
} else {
  console.log("layers: ovo-agent tree is clean");
}
const agentFeatures = execSync(
  "cargo tree -p ovo-agent -e features,no-dev -i tokio --prefix none",
  { encoding: "utf8" },
);
const agentEnabled = [...agentFeatures.matchAll(tokioBlock)].map((m) => m[1] ?? "");
const agentHostLeaks = agentEnabled.filter((f) => ["process", "fs", "net"].includes(f));
if (agentHostLeaks.length > 0) {
  console.error(`ovo-agent enables tokio ${agentHostLeaks.join(", ")}:\n${agentFeatures}`);
  process.exitCode = 1;
}

// ovo-session sits between ai and agent: only workspace deps, no async
// runtime or HTTP transport of its own, and it must not enable tokio
// host features either.
const sessionManifest = execSync("cargo metadata --format-version 1 --no-deps", {
  encoding: "utf8",
});
// oxlint-disable-next-line no-unsafe-type-assertion -- cargo metadata JSON shape is inherent
const cargoMetadata = JSON.parse(sessionManifest) as {
  packages: Array<{ name: string; dependencies: Array<{ name: string; kind: unknown }> }>;
};
const sessionPkg = cargoMetadata.packages.find((p) => p.name === "ovo-session");
if (sessionPkg) {
  const normal = sessionPkg.dependencies.filter((d) => d.kind === null);
  const workspace = normal.filter((d) => d.name.startsWith("ovo-")).map((d) => d.name);
  const badWorkspace = workspace.filter((n) => !["ovo-ai", "ovo-agent"].includes(n));
  const bannedDeps = normal.filter((d) =>
    ["tokio", "tokio-util", "futures", "reqwest"].includes(d.name),
  );
  if (badWorkspace.length > 0 || bannedDeps.length > 0) {
    console.error(
      `ovo-session deps violate the layering: workspace ${badWorkspace.join(", ") || "ok"}, banned ${bannedDeps.map((d) => d.name).join(", ") || "ok"}`,
    );
    process.exitCode = 1;
  }
} else {
  console.error("ovo-session not found in workspace metadata");
  process.exitCode = 1;
}
const sessionTree = execSync("cargo tree -p ovo-session -e normal", { encoding: "utf8" });
const sessionBanned = /\b(reqwest|hyper|rustls|h2)\b/.exec(sessionTree);
if (sessionBanned) {
  console.error(`ovo-session pulls ${sessionBanned[0]}:\n${sessionTree}`);
  process.exitCode = 1;
} else {
  console.log("layers: ovo-session tree is clean");
}
const sessionFeatures = execSync(
  "cargo tree -p ovo-session -e features,no-dev -i tokio --prefix none",
  { encoding: "utf8" },
);
const sessionEnabled = [...sessionFeatures.matchAll(tokioBlock)].map((m) => m[1] ?? "");
const sessionHostLeaks = sessionEnabled.filter((f) => ["process", "fs", "net"].includes(f));
if (sessionHostLeaks.length > 0) {
  console.error(`ovo-session enables tokio ${sessionHostLeaks.join(", ")}:\n${sessionFeatures}`);
  process.exitCode = 1;
}

// ovo-tools is the host execution layer: it may use tokio `process` (and is
// the only one of ovo-agent/ovo-session/ovo-tools allowed to do so), while
// remaining transport-free and depending only on ovo-ai/ovo-agent internally.
const toolsPkg = cargoMetadata.packages.find((p) => p.name === "ovo-tools");
if (toolsPkg) {
  const normal = toolsPkg.dependencies.filter((d) => d.kind === null);
  const workspace = normal.filter((d) => d.name.startsWith("ovo-")).map((d) => d.name);
  const badWorkspace = workspace.filter((n) => !["ovo-ai", "ovo-agent"].includes(n));
  if (badWorkspace.length > 0) {
    console.error(`ovo-tools workspace deps violate the layering: ${badWorkspace.join(", ")}`);
    process.exitCode = 1;
  } else {
    console.log("layers: ovo-tools workspace deps are clean");
  }
} else {
  console.error("ovo-tools not found in workspace metadata");
  process.exitCode = 1;
}
const toolsTree = execSync("cargo tree -p ovo-tools -e normal", { encoding: "utf8" });
const toolsBanned = /\b(reqwest|hyper|rustls|h2)\b/.exec(toolsTree);
if (toolsBanned) {
  console.error(`ovo-tools pulls ${toolsBanned[0]}:\n${toolsTree}`);
  process.exitCode = 1;
} else {
  console.log("layers: ovo-tools tree is clean");
}
