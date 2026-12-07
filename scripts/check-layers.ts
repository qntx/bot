// Layer gate (ARCHITECTURE §3): the dependency direction and what each
// layer may pull in. Every check reads `cargo tree` for one package alone,
// so features are resolved for that package and the workspace's feature
// unification cannot hide a leak.
import { execSync } from "node:child_process";

const tree = (args: string) => execSync(`cargo tree ${args}`, { encoding: "utf8" });
const HTTP_STACK = /\b(reqwest|hyper|rustls|h2)\b/;
// Any async runtime or executor: tokio, tokio-util, and the futures
// family (futures-executor arrives with `futures`).
const RUNTIME = /\b(tokio|tokio-util|futures|futures-[a-z]+)\b/;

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

// ovo-session is synchronous and runtime-free (ARCHITECTURE §9): it uses the
// runtime-free halves of ovo-ai and ovo-agent only, and its whole normal
// dependency tree holds no async runtime, executor or HTTP transport.
const sessionPkg = cargoMetadata.packages.find((p) => p.name === "ovo-session");
if (sessionPkg) {
  const normal = sessionPkg.dependencies.filter((d) => d.kind === null);
  const workspace = normal.filter((d) => d.name.startsWith("ovo-"));
  const badWorkspace = workspace
    .filter((d) => !["ovo-ai", "ovo-agent"].includes(d.name) || d.uses_default_features)
    .map((d) => (d.uses_default_features ? `${d.name} (default features)` : d.name));
  if (badWorkspace.length > 0) {
    console.error(`ovo-session deps violate the layering: ${badWorkspace.join(", ")}`);
    process.exitCode = 1;
  }
} else {
  console.error("ovo-session not found in workspace metadata");
  process.exitCode = 1;
}
forbid("ovo-session", "-p ovo-session -e normal", RUNTIME, "async runtime");
forbid("ovo-session", "-p ovo-session -e normal", HTTP_STACK, "HTTP stack");

// ovo-harness is the session runtime: a subset of the workspace crates only,
// no HTTP stack of its own. It opts into exactly the features it needs from
// ovo-ai and ovo-agent (runtime) rather than taking the default (which would
// pull http+host on ovo-ai). Its own tokio dependency is sync+time only; the
// process/fs host features arrive through ovo-tools, which is the host
// execution layer, so the tree-based `forbidTokioHostFeatures` check would be
// a false positive here — the gate is on the crate's own declared features.
const harnessPkg = cargoMetadata.packages.find((p) => p.name === "ovo-harness");
if (harnessPkg) {
  const normal = harnessPkg.dependencies.filter((d) => d.kind === null);
  const workspace = normal.filter((d) => d.name.startsWith("ovo-"));
  const allowed = new Set(["ovo-ai", "ovo-agent", "ovo-session", "ovo-tools"]);
  const badWorkspace = workspace.filter((d) => !allowed.has(d.name)).map((d) => d.name);
  if (badWorkspace.length > 0) {
    console.error(`ovo-harness workspace deps violate the layering: ${badWorkspace.join(", ")}`);
    process.exitCode = 1;
  } else {
    console.log("layers: ovo-harness workspace deps are clean");
  }
  for (const dep of ["ovo-ai", "ovo-agent"]) {
    const entry = workspace.find((d) => d.name === dep);
    if (entry && entry.uses_default_features) {
      console.error(`ovo-harness takes default features of ${dep}`);
      process.exitCode = 1;
    }
  }
  // The normal entry only: the dev-dependency on tokio does enable rt.
  const harnessTokio = normal.find((d) => d.name === "tokio");
  if (harnessTokio) {
    const hostFeatures = ["process", "fs", "net", "rt"].filter((f) =>
      harnessTokio.features.includes(f),
    );
    if (hostFeatures.length > 0) {
      console.error(`ovo-harness enables tokio ${hostFeatures.join(", ")} itself`);
      process.exitCode = 1;
    } else {
      console.log("layers: ovo-harness tokio features are clean");
    }
  }
} else {
  console.error("ovo-harness not found in workspace metadata");
  process.exitCode = 1;
}
forbid("ovo-harness", "-p ovo-harness -e normal", HTTP_STACK, "HTTP stack");

// ovo-cli is the binary: it may add ovo-harness on top of the harness's set,
// and ovo-testkit only as a dev-dependency or behind the test-faux feature.
// As with ovo-harness, `forbidTokioHostFeatures` is not called: ovo-cli
// legitimately pulls tokio process/fs through ovo-tools.
const cliPkg = cargoMetadata.packages.find((p) => p.name === "ovo-cli");
if (cliPkg) {
  const normal = cliPkg.dependencies.filter((d) => d.kind === null && !d.optional);
  const workspace = normal.filter((d) => d.name.startsWith("ovo-")).map((d) => d.name);
  const allowed = new Set(["ovo-ai", "ovo-agent", "ovo-session", "ovo-tools", "ovo-harness"]);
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
