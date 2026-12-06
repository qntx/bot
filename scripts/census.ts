// Panic/unsafe/blocking-call census for the library crates. Scans
// `crates/*/src/**` *.rs with comments, string/char literals and raw
// strings stripped, excluding `#[cfg(test)]`-gated modules (inline
// brace-matched `mod … { }` and files pulled in by `#[cfg(test)] mod x;`).
// Exits 1 when any count is non-zero:
//   .unwrap()  .expect( (not the attribute `#[expect(`)  panic!
//   unreachable!  todo!  unimplemented!  unsafe (blocks/fns/impls)
// and in crates/ovo-ai/src only, blocking tokens inside async fn bodies
// and async/async move blocks — except inside closures passed to
// spawn_blocking(. Short `std::sync::Mutex` sections are allowed:
// clippy's `await_holding_lock` already denies holding them across
// `.await`.

export type CensusMatch = {
  file: string;
  line: number;
  kind: string;
  text: string;
};

export type CensusReport = {
  matches: CensusMatch[];
  totals: Record<string, number>;
};

// Strip comments and literals, preserving newlines so line numbers stay.
export function stripRust(source: string): string {
  let out = "";
  let i = 0;
  const n = source.length;
  while (i < n) {
    const rest = source.slice(i);
    if (rest.startsWith("//")) {
      const end = source.indexOf("\n", i);
      const stop = end === -1 ? n : end;
      out += " ".repeat(stop - i);
      i = stop;
    } else if (rest.startsWith("/*")) {
      // nested block comments
      let depth = 1;
      let j = i + 2;
      while (j < n && depth > 0) {
        if (source.startsWith("/*", j)) {
          depth += 1;
          j += 2;
        } else if (source.startsWith("*/", j)) {
          depth -= 1;
          j += 2;
        } else {
          j += 1;
        }
      }
      const segment = source.slice(i, j);
      out += segment.replaceAll(/[^\n]/g, " ");
      i = j;
    } else if (/^r#*"/.test(rest)) {
      // raw string r".." r#".."# etc.
      const m = /^r(#*)"/.exec(rest);
      const hashes = m?.[1] ?? "";
      const closer = `"${hashes}`;
      const start = i + 1 + hashes.length + 1;
      const end = source.indexOf(closer, start);
      const stop = end === -1 ? n : end + closer.length;
      const segment = source.slice(i, stop);
      out += segment.replaceAll(/[^\n]/g, " ");
      i = stop;
    } else if (rest.startsWith('"')) {
      let j = i + 1;
      while (j < n && source[j] !== '"') {
        j += source[j] === "\\" ? 2 : 1;
      }
      const stop = Math.min(j + 1, n);
      out += source.slice(i, stop).replaceAll(/[^\n]/g, " ");
      i = stop;
    } else if (/^'(\\.|[^ '\\])/.test(rest)) {
      // char literal: '\\n' or 'x' — not a lifetime ('a with no closing quote)
      const m = /^'(\\.|[^'\\])'/.exec(rest);
      if (m) {
        out += " ".repeat(m[0].length);
        i += m[0].length;
      } else {
        out += source[i];
        i += 1;
      }
    } else {
      out += source[i];
      i += 1;
    }
  }
  return out;
}

type Span = {
  start: number;
  end: number;
};

// Match braces from the index of `{`, returning the index just past `}`.
function matchBrace(source: string, open: number): number {
  let depth = 1;
  let i = open + 1;
  while (i < source.length && depth > 0) {
    if (source[i] === "{") {
      depth += 1;
    } else if (source[i] === "}") {
      depth -= 1;
    }
    i += 1;
  }
  return i;
}

// Spans of `#[cfg(test)]`-gated inline modules: the attribute, then
// optional attributes/visibility, `mod name { … }`.
export function cfgTestSpans(source: string): Span[] {
  const spans: Span[] = [];
  const re = /#\[cfg\(test\)\]/g;
  for (let m = re.exec(source); m !== null; m = re.exec(source)) {
    let j = m.index + m[0].length;
    // skip whitespace and further attributes
    for (;;) {
      const ws = /^\s+/.exec(source.slice(j));
      if (ws) {
        j += ws[0].length;
      }
      if (source.startsWith("#[", j)) {
        const end = source.indexOf("]", j);
        if (end === -1) {
          break;
        }
        j = end + 1;
        continue;
      }
      break;
    }
    const modMatch = /^(pub(?:\([^)]*\))?\s+)?mod\s+[A-Za-z_][A-Za-z0-9_]*\s*/.exec(
      source.slice(j),
    );
    if (!modMatch) {
      continue;
    }
    j += modMatch[0].length;
    if (source[j] === ";") {
      continue;
    } // file module — handled by the file scan
    if (source[j] !== "{") {
      continue;
    }
    spans.push({ start: m.index, end: matchBrace(source, j) });
  }
  return spans;
}

function inSpans(spans: Span[], index: number): boolean {
  return spans.some((s) => index >= s.start && index < s.end);
}

const PANIC_PATTERNS: Array<{ kind: string; re: RegExp }> = [
  { kind: ".unwrap()", re: /\.unwrap\(\)/g },
  { kind: ".expect(", re: /(?<!#\[)\.expect\(/g },
  { kind: "panic!", re: /\bpanic!/g },
  { kind: "unreachable!", re: /\bunreachable!/g },
  { kind: "todo!", re: /\btodo!/g },
  { kind: "unimplemented!", re: /\bunimplemented!/g },
  { kind: "unsafe", re: /\bunsafe\s*[{({]|\bunsafe\s+fn|\bunsafe\s+impl/g },
];

const BLOCKING_TOKENS = [
  "std::fs::",
  "fs::",
  "File::",
  "OpenOptions",
  ".sync_all(",
  ".sync_data(",
  "std::thread::sleep",
  "std::process::Command",
];

// Spans of async fn bodies and async/async move blocks, minus the spans
// of closures passed to spawn_blocking(.
export function asyncSpans(source: string): Span[] {
  const spans: Span[] = [];
  const fnRe = /async\s+fn\s+[A-Za-z_][A-Za-z0-9_]*(?:<[^>]*>)?\s*\([^)]*\)[^{]*\{/g;
  for (let m = fnRe.exec(source); m !== null; m = fnRe.exec(source)) {
    const open = m.index + m[0].length - 1;
    spans.push({ start: m.index, end: matchBrace(source, open) });
  }
  const blockRe = /async(?:\s+move)?\s*\{/g;
  for (let m = blockRe.exec(source); m !== null; m = blockRe.exec(source)) {
    const open = m.index + m[0].length - 1;
    const end = matchBrace(source, open);
    // covered already when inside an async fn body
    if (!inSpans(spans, m.index)) {
      spans.push({ start: m.index, end });
    }
  }
  return spans;
}

export function spawnBlockingClosureSpans(source: string): Span[] {
  const spans: Span[] = [];
  const re = /spawn_blocking\s*\(/g;
  for (let m = re.exec(source); m !== null; m = re.exec(source)) {
    // the closure spans from the call to the closing paren; approximate by
    // scanning the balanced parens of the call
    let depth = 1;
    let j = m.index + m[0].length;
    while (j < source.length && depth > 0) {
      if (source[j] === "(") {
        depth += 1;
      } else if (source[j] === ")") {
        depth -= 1;
      }
      j += 1;
    }
    spans.push({ start: m.index, end: j });
  }
  return spans;
}

// Names of non-async fns/methods whose bodies contain a blocking token.
export function blockingFnNames(source: string): string[] {
  const names: string[] = [];
  const re =
    /(?:^|[^A-Za-z0-9_])(?<async>async\s+)?fn\s+(?<name>[A-Za-z_][A-Za-z0-9_]*)(?:<[^>{]*>)?\s*\([^)]*\)[^{]*\{/g;
  for (let m = re.exec(source); m !== null; m = re.exec(source)) {
    if (m.groups?.["async"] !== undefined) {
      continue;
    } // async fn — scanned directly
    const open = m.index + m[0].length - 1;
    const body = source.slice(open, matchBrace(source, open));
    // oxlint-disable-next-line prefer-includes -- includes() triggers prefer-set-has, which is wrong for strings
    if (BLOCKING_TOKENS.some((token) => body.indexOf(token) !== -1)) {
      const name = m.groups?.["name"];
      if (name !== undefined && !names.includes(name)) {
        names.push(name);
      }
    }
  }
  return names;
}

export function censusSource(file: string, source: string, isOvoAi: boolean): CensusMatch[] {
  const stripped = stripRust(source);
  const excluded = cfgTestSpans(stripped);
  const matches: CensusMatch[] = [];
  const lineOf = (index: number) => stripped.slice(0, index).split("\n").length;
  for (const { kind, re } of PANIC_PATTERNS) {
    re.lastIndex = 0;
    for (let m = re.exec(stripped); m !== null; m = re.exec(stripped)) {
      if (inSpans(excluded, m.index)) {
        continue;
      }
      matches.push({
        file,
        line: lineOf(m.index),
        kind,
        text: stripped.slice(m.index, m.index + m[0].length),
      });
    }
  }
  if (isOvoAi) {
    // One-level call check: non-async fns whose bodies carry a blocking
    // token are blocking; calling them from an async body blocks the
    // executor just the same.
    const blockingNames = blockingFnNames(stripped);
    const asyncs = asyncSpans(stripped);
    const closures = spawnBlockingClosureSpans(stripped);
    for (const name of blockingNames) {
      const callRe = new RegExp(`(?:\\.|^|[^A-Za-z0-9_:])${name}\\s*\\(`, "g");
      for (const span of asyncs) {
        const body = stripped.slice(span.start, span.end);
        for (let m = callRe.exec(body); m !== null; m = callRe.exec(body)) {
          const absolute = span.start + m.index;
          if (!inSpans(closures, absolute) && !inSpans(excluded, absolute)) {
            matches.push({
              file,
              line: lineOf(absolute),
              kind: "blocking-call-in-async",
              text: `${name}(`,
            });
          }
        }
      }
    }
    for (const span of asyncs) {
      const body = stripped.slice(span.start, span.end);
      for (const token of BLOCKING_TOKENS) {
        // bare `fs::` must not match inside `std::fs::` twice — report once
        if (token === "fs::" && body.includes("std::fs::")) {
          const withoutStd = body.replaceAll("std::fs::", "");
          if (!withoutStd.includes("fs::")) {
            continue;
          }
        }
        let idx = body.indexOf(token);
        while (idx !== -1) {
          const absolute = span.start + idx;
          if (!inSpans(closures, absolute) && !inSpans(excluded, absolute)) {
            matches.push({ file, line: lineOf(absolute), kind: `blocking ${token}`, text: token });
          }
          idx = body.indexOf(token, idx + 1);
        }
      }
    }
  }
  return matches;
}

export function censusFiles(files: Array<{ path: string; source: string }>): CensusReport {
  const matches: CensusMatch[] = [];
  for (const { path, source } of files) {
    matches.push(...censusSource(path, source, path.includes("crates/ovo-ai/src")));
  }
  const totals: Record<string, number> = {};
  for (const match of matches) {
    totals[match.kind] = (totals[match.kind] ?? 0) + 1;
  }
  return { matches, totals };
}

async function main() {
  const { execSync } = await import("node:child_process");
  const { readdirSync, readFileSync, statSync } = await import("node:fs");
  const root = execSync("git rev-parse --show-toplevel", { encoding: "utf8" }).trim();
  const walk = (dir: string): string[] => {
    const out: string[] = [];
    for (const entry of readdirSync(dir)) {
      const full = `${dir}/${entry}`;
      if (statSync(full).isDirectory()) {
        if (entry !== "target") {
          out.push(...walk(full));
        }
      } else if (entry.endsWith(".rs")) {
        out.push(full);
      }
    }
    return out;
  };
  const files: Array<{ path: string; source: string }> = [];
  const cratesDir = `${root}/crates`;
  for (const crate of readdirSync(cratesDir)) {
    // ovo-testkit is test infrastructure, not library code: its helpers
    // report failures by panicking.
    if (crate === "ovo-testkit") {
      continue;
    }
    const src = `${cratesDir}/${crate}/src`;
    try {
      if (!statSync(src).isDirectory()) {
        continue;
      }
    } catch {
      continue;
    }
    for (const full of walk(src)) {
      files.push({ path: full.slice(root.length + 1), source: readFileSync(full, "utf8") });
    }
  }
  // Drop files only ever included behind #[cfg(test)] mod x;
  const testOnly = new Set<string>();
  for (const { path, source } of files) {
    const stripped = stripRust(source);
    const re = /#\[cfg\(test\)\]\s*(?:#\[[^\]]*\]\s*)*mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;/g;
    const dir = path.slice(0, path.lastIndexOf("/"));
    for (let m = re.exec(stripped); m !== null; m = re.exec(stripped)) {
      const name = m[1] ?? "";
      testOnly.add(`${dir}/${name}.rs`);
      testOnly.add(`${dir}/${name}/mod.rs`);
    }
  }
  const report = censusFiles(files.filter((f) => !testOnly.has(f.path)));
  const byFile = new Map<string, CensusMatch[]>();
  for (const match of report.matches) {
    const list = byFile.get(match.file) ?? [];
    list.push(match);
    byFile.set(match.file, list);
  }
  for (const [file, list] of [...byFile.entries()].toSorted((a, b) => (a[0] < b[0] ? -1 : 1))) {
    for (const match of list) {
      console.log(`${file}:${match.line}: ${match.kind}`);
    }
  }
  const kinds = Object.keys(report.totals).toSorted((a, b) => (a < b ? -1 : 1));
  if (kinds.length === 0) {
    console.log("census: clean (0 matches)");
    return;
  }
  for (const kind of kinds) {
    console.log(`${kind}: ${report.totals[kind] ?? 0}`);
  }
  console.log(`total: ${report.matches.length}`);
  process.exitCode = 1;
}

if (import.meta.main) {
  await main();
}
