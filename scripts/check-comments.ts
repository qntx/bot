import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";

// A single doc star belongs to the marker, but a run of stars can be a banner.
const slashMarker = /^(?:\/\/[!/]?|\/\*(?:!|\*(?!\*))?)/;
const violation = /^\s*(?:([-─━═=*~#]{4,})|(?:TODO|FIXME|HACK|XXX)\b)/;

export function findings(path: string, text: string): string[] {
  const marker = path.endsWith(".toml") || path.endsWith(".yml") ? /^#/ : slashMarker;
  const errors: string[] = [];
  for (const [index, line] of text.split("\n").entries()) {
    const trimmed = line.trimStart();
    const prefix = marker.exec(trimmed);
    if (!prefix) {
      continue;
    }
    const body = trimmed.slice(prefix[0].length);
    const match = violation.exec(trimmed.startsWith("/*") ? body.replace(/\*\/.*/, "") : body);
    if (match) {
      const kind = match[1] === undefined ? "unfinished-work" : "banner";
      errors.push(`${path}:${index + 1}: ${kind} comment`);
    }
  }
  return errors;
}

if (import.meta.main) {
  const paths = execFileSync(
    "git",
    ["ls-files", "-z", "*.rs", "*.ts", "*.tsx", "*.toml", "*.yml"],
    {
      encoding: "utf8",
    },
  );
  for (const path of paths.split("\0")) {
    if (
      !path ||
      path.startsWith("vectors/") ||
      path.startsWith("3rdparty/") ||
      /\.gen\.[^/]*$/.test(path)
    ) {
      continue;
    }
    let text: string;
    try {
      text = readFileSync(path, "utf8");
    } catch {
      console.error(`check-comments: ${path}: unreadable`);
      process.exitCode = 1;
      continue;
    }
    for (const error of findings(path, text)) {
      console.error(`check-comments: ${error}`);
      process.exitCode = 1;
    }
  }
}
