import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";

const commentMarkers = ["///", "//!", "/**", "/*!", "//", "/*", "#"];
const banner = /^[-─━═=*~#]{4,}/;
const unfinished = /^(?:TODO|FIXME|HACK|XXX)\b/;

function commentText(line: string): string | undefined {
  const trimmed = line.trimStart();
  for (const marker of commentMarkers) {
    if (trimmed.startsWith(marker)) {
      return trimmed.slice(marker.length).trimStart();
    }
  }
  return undefined;
}

export function findings(path: string, text: string): string[] {
  const errors: string[] = [];
  const lines = text.split("\n");
  for (const [index, line] of lines.entries()) {
    const comment = commentText(line);
    if (comment === undefined) {
      continue;
    }
    const lineNumber = index + 1;
    if (banner.test(comment)) {
      errors.push(`${path}:${lineNumber}: banner comment`);
    } else if (unfinished.test(comment)) {
      errors.push(`${path}:${lineNumber}: unfinished-work comment`);
    }
  }
  return errors;
}

export function scanFiles(paths: string[], readText: (path: string) => string): string[] {
  const errors: string[] = [];
  for (const path of paths) {
    let text: string;
    try {
      text = readText(path);
    } catch {
      errors.push(`${path}: unreadable`);
      continue;
    }
    errors.push(...findings(path, text));
  }
  return errors;
}

function trackedFiles(): string[] {
  const output = execFileSync("git", ["ls-files", "*.rs", "*.ts", "*.tsx", "*.toml", "*.yml"], {
    encoding: "utf8",
  });
  return output
    .split("\n")
    .filter(
      (path) =>
        path.length > 0 &&
        !path.startsWith("vectors/") &&
        !path.startsWith("3rdparty/") &&
        !/(^|\/)[^/]*\.gen\.[^/]*$/.test(path),
    );
}

if (import.meta.main) {
  const errors = scanFiles(trackedFiles(), (path) => readFileSync(path, "utf8"));
  for (const error of errors) {
    console.error(`check-comments: ${error}`);
  }
  if (errors.length > 0) {
    process.exitCode = 1;
  }
}
