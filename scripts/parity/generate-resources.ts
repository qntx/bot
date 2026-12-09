/// <reference types="node" />
/* oxlint-disable no-restricted-types -- JSON data uses null for JS null */
/* oxlint-disable no-template-curly-in-string -- prompt templates use ${N:-default} placeholders */
import fs, {
  mkdirSync,
  mkdtempSync,
  realpathSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { syncBuiltinESMExports } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import { formatSkillsForPrompt, loadSkills, parseFrontmatter } from "pi-coding-agent-1.7.0";
import type { Skill } from "pi-coding-agent-1.7.0";

import {
  buildSystemPromptSections,
  expandPromptTemplate,
  loadPromptTemplates,
  parseCommandArgs,
  substituteArgs,
} from "./pi-resources-internal.js";

// HARNESS-RESOURCES vectors for crates/ovo-harness `resources`, from upstream's own functions of
// @earendil-works/pi-coding-agent@1.7.0 (alias pi-coding-agent-1.7.0; the lane's proof shows the
// files used here equal to fc505649): frontmatter parsing, prompt-template argument parsing,
// substitution and expansion, skill and prompt-template loading with their diagnostics (print
// mode never prints them, so they are proven here), the skills prompt block and the system-prompt
// sections that resources add. Directory listings are sorted (`readdirSync` patched): upstream
// iterates file-system order (APFS and ext4 differ) and ovo lists directories sorted by name.

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
type JsonObject = Record<string, Json>;
type Case = { name: string; input: JsonObject; expected: JsonObject; classes: string[] };

const UPSTREAM = "@earendil-works/pi-coding-agent@1.7.0";
const SCRIPT = "scripts/parity/generate-resources.ts";
const BASE_TMP = realpathSync(tmpdir());
// The docs section names pi's package directory; a fixed one keeps the vectors host-independent.
const PACKAGE_DIR = "/pi-package";
process.env["PI_PACKAGE_DIR"] = PACKAGE_DIR;

const nameOf = (entry: unknown): string =>
  typeof entry === "object" && entry !== null && "name" in entry
    ? String(entry.name)
    : String(entry);
const { readdirSync } = fs;
// oxlint-disable-next-line no-unsafe-type-assertion -- same signature, the listing is only reordered
fs.readdirSync = ((...args: Parameters<typeof readdirSync>) =>
  readdirSync(...args).toSorted((a: unknown, b: unknown) => {
    const left = nameOf(a);
    const right = nameOf(b);
    return left < right ? -1 : left > right ? 1 : 0;
  })) as typeof readdirSync;
syncBuiltinESMExports();

/** Trust boundary: upstream results are plain JSON data. */
function toJson(value: unknown): Json {
  // oxlint-disable-next-line no-unsafe-type-assertion, prefer-structured-clone -- the JSON round trip drops undefined fields exactly as a vector file does
  return JSON.parse(JSON.stringify(value ?? null)) as Json;
}

/** The JSON object form of a value known to be an object. */
function asJsonObject(value: Json): JsonObject {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("expected a JSON object");
  }
  return value;
}

const errorText = (error: unknown): string =>
  error instanceof Error ? error.message : String(error);

function frontmatterCases(): Case[] {
  const inputs: Array<[string, string]> = [
    ["no-frontmatter", "Just a body.\n"],
    ["no-frontmatter-keeps-whitespace", "\n  body  \n"],
    ["basic", "---\nname: alpha\ndescription: Does alpha.\n---\n\nBody text.\n\n"],
    ["crlf", "---\r\nname: alpha\r\n---\r\nBody\r\nline\r\n"],
    ["lone-cr", "---\rname: alpha\r---\rBody\r"],
    ["bom", "\uFEFF---\nname: alpha\n---\nBody\n"],
    ["unterminated", "---\nname: alpha\nBody without end\n"],
    ["empty-yaml", "---\n---\nBody\n"],
    ["dashes-in-body", "---\na: 1\n---\nx\n---\ny\n"],
    ["first-closing-wins", "---\na: 1\n---b\nrest\n"],
    ["scalar-document", "---\njust a string\n---\nBody\n"],
    ["sequence-document", "---\n- a\n- b\n---\nBody\n"],
    ["null-document", "---\n~\n---\nBody\n"],
    ["types", "---\nflag: true\nyes: yes\nnum: 12\nlist: [a, b]\nmap: {k: v}\nquoted: 'q'\n---\n"],
    ["disable-model-invocation", "---\ndisable-model-invocation: true\n---\nB\n"],
    ["multiline-description", "---\ndescription: >\n  folded\n  text\n---\nB\n"],
    ["block-literal", "---\ndescription: |\n  line one\n  line two\n---\nB\n"],
    ["duplicate-key", "---\na: 1\na: 2\n---\nB\n"],
    ["invalid-yaml", "---\na: [unclosed\n---\nB\n"],
    ["tab-indent-error", "---\na:\n\tb: 1\n---\nB\n"],
    ["leading-space-no-frontmatter", " ---\na: 1\n---\nB\n"],
    ["four-dashes", "----\na: 1\n---\nB\n"],
    ["surrogate-after-dashes", "---😀\n---\nB\n"],
    ["unicode-whitespace-trim", "---\na: 1\n---\n\u00A0\u2028Body\u3000\n"],
    ["anchors-aliases", "---\nbase: &b hello\ncopy: *b\n---\nB\n"],
    ["infinity", "---\nx: .inf\n---\nB\n"],
  ];
  return inputs.map(([name, content]) => {
    let expected: JsonObject;
    try {
      const { frontmatter, body } = parseFrontmatter(content);
      expected = { frontmatter: toJson(frontmatter), body };
    } catch (error) {
      expected = { error: errorText(error) };
    }
    const classes = ["engine-error-text"].filter(() => "error" in expected);
    return { name: `frontmatter/${name}`, input: { content }, expected, classes };
  });
}

function commandArgsCases(): Case[] {
  const inputs = [
    "",
    "a b  c",
    '"quoted arg" plain',
    "'single quoted' x",
    'mixed"quote"text',
    'unterminated "quote here',
    "tabs\tand\nnewlines",
    "  leading and trailing  ",
    '"" empty',
    "it's fine",
    "\u00A0nbsp\u00A0split",
  ];
  return inputs.map((argsString, index) => ({
    name: `command-args/${index}`,
    input: { argsString },
    expected: { args: parseCommandArgs(argsString) },
    classes: [],
  }));
}

function substituteCases(): Case[] {
  const inputs: Array<[string, string[]]> = [
    ["$1 and $2", ["a", "b"]],
    ["$ARGUMENTS | $@", ["a", "b c"]],
    ["${@:2}", ["a", "b", "c"]],
    ["${@:2:1}", ["a", "b", "c"]],
    ["${@:0}", ["a", "b"]],
    ["${@:5}", ["a"]],
    ["${1:-fallback} ${3:-none}", ["x"]],
    ["${ARGUMENTS:-empty} ${@:-none}", []],
    ["$0 ${0:-zero}", ["a"]],
    ["$10 $1", ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]],
    ["$99999999999999999999 end", ["a"]],
    ["literal $ sign and $x", ["a"]],
    ["$1 contains $2", ["$2", "two"]],
    ["${1:-multi\nline}", []],
    ["no placeholders", ["a"]],
  ];
  return inputs.map(([content, args], index) => ({
    name: `substitute/${index}`,
    input: { content, args },
    expected: { result: substituteArgs(content, args) },
    classes: [],
  }));
}

function expandCases(): Case[] {
  const templates = [
    { name: "review", description: "", content: "Review $1: ${@:2}", filePath: "/t/review.md" },
    { name: "review", description: "", content: "Shadowed", filePath: "/t/other/review.md" },
    { name: "plain", description: "", content: "Plain body", filePath: "/t/plain.md" },
  ];
  const inputs = [
    "/review a b c",
    "/review",
    "/plain anything",
    "/unknown x",
    "no slash",
    "/",
    "/ review",
    "/review\ta",
    "/review\n\nmulti\nline",
    "/review\u00A0nbsp",
  ];
  return inputs.map((text, index) => ({
    name: `expand/${index}`,
    input: { text, templates: toJson(templates) },
    expected: { result: expandPromptTemplate(text, templates) },
    classes: [],
  }));
}

type Tree = { files?: Record<string, string>; links?: Record<string, string> };

/** A fresh scenario root holding `tree`; `$ROOT` in file contents is the root. */
function makeRoot(tree: Tree): string {
  const root = mkdtempSync(join(BASE_TMP, "ovo-resources-"));
  for (const [path, content] of Object.entries(tree.files ?? {})) {
    mkdirSync(dirname(join(root, path)), { recursive: true });
    writeFileSync(join(root, path), content.replaceAll("$ROOT", root));
  }
  for (const [link, target] of Object.entries(tree.links ?? {})) {
    mkdirSync(dirname(join(root, link)), { recursive: true });
    symlinkSync(join(root, target), join(root, link));
  }
  for (const dir of ["agent", "work"]) {
    mkdirSync(join(root, dir), { recursive: true });
  }
  return root;
}

function normalize(value: Json, root: string): Json {
  if (typeof value === "string") {
    return value.replaceAll(root, "$ROOT");
  }
  if (Array.isArray(value)) {
    return value.map((item) => normalize(item, root));
  }
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value).map(([key, item]) => [key, normalize(item, root)]),
    );
  }
  return value;
}

const skillFile = (fields: string, body = "Body.\n"): string => `---\n${fields}---\n${body}`;

function skillCases(): Case[] {
  const scenarios: Array<{
    name: string;
    tree: Tree;
    skillPaths?: string[];
    includeDefaults?: boolean;
  }> = [
    {
      name: "validation",
      tree: {
        files: {
          "agent/skills/ok/SKILL.md": skillFile("name: ok\ndescription: Fine.\n"),
          "agent/skills/upper/SKILL.md": skillFile("name: Upper_Case\ndescription: Bad chars.\n"),
          "agent/skills/hyphens/SKILL.md": skillFile("name: -a--b-\ndescription: Hyphen rules.\n"),
          "agent/skills/long/SKILL.md": skillFile(`name: ${"a".repeat(65)}\ndescription: Long.\n`),
          "agent/skills/longdesc/SKILL.md": skillFile(
            `name: longdesc\ndescription: ${"d".repeat(1025)}\n`,
          ),
          "agent/skills/nodesc/SKILL.md": skillFile("name: nodesc\n"),
          "agent/skills/blankdesc/SKILL.md": skillFile("name: blankdesc\ndescription: '  '\n"),
          "agent/skills/numdesc/SKILL.md": skillFile("name: numdesc\ndescription: 42\n"),
          "agent/skills/dirname/SKILL.md": skillFile("description: Name from the directory.\n"),
          "agent/skills/mismatch/SKILL.md": skillFile(
            "name: other\ndescription: Name differs from dir.\n",
          ),
          "agent/skills/broken/SKILL.md": "---\nname: [broken\n---\nB\n",
          "agent/skills/nofront/SKILL.md": "No frontmatter at all.\n",
          "agent/skills/hidden/SKILL.md": skillFile(
            "name: hidden\ndescription: Not for the model.\ndisable-model-invocation: true\n",
          ),
          "agent/skills/notbool/SKILL.md": skillFile(
            "name: notbool\ndescription: String flag.\ndisable-model-invocation: 'true'\n",
          ),
          "agent/skills/root.md": skillFile("name: root\ndescription: Root file.\n"),
          "agent/skills/rootbroken.md": "---\nname: [x\n---\n",
          "agent/skills/rootnodesc.md": skillFile("name: rootnodesc\n"),
          "agent/skills/notes.txt": "ignored\n",
        },
      },
    },
    {
      name: "discovery-and-ignore",
      tree: {
        files: {
          "agent/skills/a/SKILL.md": skillFile("name: a\ndescription: A.\n"),
          "agent/skills/a/nested/SKILL.md": skillFile(
            "name: nested\ndescription: Below a skill root.\n",
          ),
          "agent/skills/a/extra.md": skillFile("name: extra\ndescription: Beside SKILL.md.\n"),
          "agent/skills/group/b/SKILL.md": skillFile("name: b\ndescription: B.\n"),
          "agent/skills/group/loose.md": skillFile("name: loose\ndescription: Non-root md.\n"),
          "agent/skills/.hidden/SKILL.md": skillFile("name: dot\ndescription: Dot dir.\n"),
          "agent/skills/node_modules/x/SKILL.md": skillFile(
            "name: nm\ndescription: node_modules.\n",
          ),
          "agent/skills/.gitignore": "ignored/\n# comment\n\\#literal\n!keep/\n",
          "agent/skills/ignored/SKILL.md": skillFile("name: ignored\ndescription: Ignored.\n"),
          "agent/skills/keep/SKILL.md": skillFile("name: keep\ndescription: Kept.\n"),
          "agent/skills/sub/.ignore": "/drop.md\n",
          "agent/skills/sub/drop.md": skillFile("name: drop\ndescription: Dropped.\n"),
          "agent/skills/sub/c/SKILL.md": skillFile("name: c\ndescription: C.\n"),
        },
      },
    },
    {
      name: "collisions-and-symlinks",
      tree: {
        files: {
          "agent/skills/dup/SKILL.md": skillFile("name: dup\ndescription: First.\n"),
          "work/.pi/skills/dup/SKILL.md": skillFile("name: dup\ndescription: Second.\n"),
          "shared/s/SKILL.md": skillFile("name: shared\ndescription: Shared.\n"),
        },
        links: { "agent/skills/link": "shared/s", "work/.pi/skills/link2": "shared/s" },
      },
    },
    {
      name: "explicit-paths",
      tree: {
        files: {
          "work/one.md": skillFile("name: one\ndescription: File path.\n"),
          "work/dir/two/SKILL.md": skillFile("name: two\ndescription: Dir path.\n"),
          "work/note.txt": "not markdown\n",
        },
      },
      skillPaths: ["one.md", "  dir  ", "missing", "note.txt"],
      includeDefaults: false,
    },
    {
      name: "symlink-cycle",
      tree: {
        files: { "agent/skills/loop/a/SKILL.md": skillFile("name: a\ndescription: In a cycle.\n") },
        links: { "agent/skills/loop/a/back": "agent/skills/loop" },
      },
    },
  ];
  const cases: Case[] = [];
  for (const scenario of scenarios) {
    const root = makeRoot(scenario.tree);
    let expected: JsonObject;
    try {
      const { skills, diagnostics } = loadSkills({
        cwd: join(root, "work"),
        agentDir: join(root, "agent"),
        skillPaths: scenario.skillPaths ?? [],
        includeDefaults: scenario.includeDefaults ?? true,
      });
      expected = {
        skills: skills.map((skill: Skill) => ({
          name: skill.name,
          description: skill.description,
          filePath: skill.filePath,
          baseDir: skill.baseDir,
          disableModelInvocation: skill.disableModelInvocation,
        })),
        diagnostics: toJson(diagnostics),
        prompt: formatSkillsForPrompt(skills),
        promptBash: formatSkillsForPrompt(skills, "bash"),
      };
    } catch (error) {
      expected = { error: errorText(error) };
    }
    cases.push({
      name: `skills/${scenario.name}`,
      input: {
        tree: toJson(scenario.tree),
        skillPaths: scenario.skillPaths ?? [],
        includeDefaults: scenario.includeDefaults ?? true,
      },
      expected: asJsonObject(normalize(expected, root)),
      classes: "error" in expected ? ["symlink-cycle"] : [],
    });
    rmSync(root, { recursive: true, force: true });
  }
  return cases;
}

function templateCases(): Case[] {
  const files: Record<string, string> = {
    "agent/prompts/fm.md":
      "---\ndescription: From frontmatter\nargument-hint: <a> [b]\n---\nBody $1\n",
    "agent/prompts/firstline.md": "\n\n   First non-empty line wins\nsecond\n",
    "agent/prompts/long.md": `${"x".repeat(61)}\n`,
    "agent/prompts/exact.md": `${"y".repeat(60)}\n`,
    "agent/prompts/emptydesc.md": "---\ndescription: ''\n---\nFallback line\n",
    "agent/prompts/numdesc.md": "---\ndescription: 7\nargument-hint: 3\n---\nNumeric fields\n",
    "agent/prompts/broken.md": "---\ndescription: [x\n---\nB\n",
    "agent/prompts/empty.md": "",
    "agent/prompts/name.md.md": "Double extension\n",
    "agent/prompts/sub/nested.md": "Not loaded (non-recursive)\n",
    "agent/prompts/notes.txt": "ignored\n",
    "work/.pi/prompts/fm.md": "Project duplicate name is kept too\n",
    "work/extra.md": "Explicit file\n",
    "work/dir/d.md": "Explicit dir file\n",
  };
  const root = makeRoot({ files, links: { "agent/prompts/link.md": "work/extra.md" } });
  const result = loadPromptTemplates({
    cwd: join(root, "work"),
    agentDir: join(root, "agent"),
    promptPaths: ["extra.md", "dir", "missing.md", " extra.md "],
    includeDefaults: true,
  });
  const expected = asJsonObject(
    normalize(
      toJson({
        templates: result.templates.map(
          ({ name, description, argumentHint, content, filePath }) => ({
            name,
            description,
            argumentHint: argumentHint ?? null,
            content,
            filePath,
          }),
        ),
        diagnostics: result.diagnostics,
      }),
      root,
    ),
  );
  rmSync(root, { recursive: true, force: true });
  return [
    {
      name: "templates/load",
      input: {
        files: toJson(files),
        links: { "agent/prompts/link.md": "work/extra.md" },
        promptPaths: ["extra.md", "dir", "missing.md", " extra.md "],
      },
      expected,
      classes: [],
    },
  ];
}

/** A loaded skill as `buildSystemPromptSections` receives it. */
const promptSkill = (name: string, disableModelInvocation = false) => ({
  name,
  description: `Use <${name}> & co.`,
  filePath: `/skills/${name}/SKILL.md`,
  baseDir: `/skills/${name}`,
  disableModelInvocation,
  sourceInfo: {
    path: `/skills/${name}/SKILL.md`,
    source: "local",
    scope: "user",
    origin: "top-level",
  },
});

function systemPromptCases(): Case[] {
  const contextFiles = [
    { path: "/a/AGENTS.md", content: "Rules A.\n" },
    { path: "/a/b/CLAUDE.md", content: "Rules B." },
  ];
  const snippets = {
    read: "Read file contents",
    bash: "Execute bash commands",
    edit: "Edit",
    write: "Write",
  };
  const inputs: Array<[string, Record<string, unknown>]> = [
    ["custom-prompt", { customPrompt: "Custom.", cwd: "/w" }],
    ["append-only", { appendSystemPrompt: "Extra rules.", cwd: "/w", toolSnippets: snippets }],
    ["context-files", { contextFiles, cwd: "/w", toolSnippets: snippets }],
    [
      "skills-with-read",
      { skills: [promptSkill("a"), promptSkill("b", true)], cwd: "/w", toolSnippets: snippets },
    ],
    [
      "skills-bash-only",
      { skills: [promptSkill("a")], selectedTools: ["bash"], cwd: "/w", toolSnippets: snippets },
    ],
    ["skills-without-reader", { skills: [promptSkill("a")], selectedTools: ["edit"], cwd: "/w" }],
    ["skills-all-hidden", { skills: [promptSkill("a", true)], cwd: "/w" }],
    [
      "everything-custom",
      {
        customPrompt: "C.",
        appendSystemPrompt: "A.",
        contextFiles,
        skills: [promptSkill("a")],
        cwd: String.raw`C:\w\x`,
      },
    ],
  ];
  return inputs.map(([name, input]) => ({
    name: `system-prompt/${name}`,
    input: asJsonObject(toJson({ ...input, packageDir: PACKAGE_DIR })),
    expected: asJsonObject(toJson(buildSystemPromptSections(input))),
    classes: [],
  }));
}

const cases = [
  ...frontmatterCases(),
  ...commandArgsCases(),
  ...substituteCases(),
  ...expandCases(),
  ...skillCases(),
  ...templateCases(),
  ...systemPromptCases(),
];
const path = "vectors/harness/resources.json";
writeFileSync(
  path,
  `${JSON.stringify({ generator: { script: SCRIPT, node: process.version, upstream: UPSTREAM }, cases }, null, 2)}\n`,
);
console.log(`${path}: ${cases.length} cases`);
