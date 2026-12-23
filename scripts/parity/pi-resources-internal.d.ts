// Typed facades for the upstream functions re-exported by pi-resources-internal.js.

/** A prompt template as `expandPromptTemplate` reads it. */
export type TemplateInput = {
  name: string;
  description: string;
  content: string;
  filePath: string;
};

export declare function parseCommandArgs(argsString: string): string[];

export declare function substituteArgs(content: string, args: string[]): string;

export declare function expandPromptTemplate(text: string, templates: unknown[]): string;

export declare function buildSystemPromptSections(input: unknown): Record<string, string>;

/** One loaded prompt template as `loadPromptTemplates` returns it. */
export type LoadedTemplate = {
  name: string;
  description: string;
  argumentHint?: string;
  content: string;
  filePath: string;
};

/** A resource diagnostic (`ResourceDiagnostic`). */
export type Diagnostic = { type: string; message: string; path?: string };

export declare function loadPromptTemplates(options: {
  cwd: string;
  agentDir: string;
  promptPaths: string[];
  includeDefaults: boolean;
}): { templates: LoadedTemplate[]; diagnostics: Diagnostic[] };

/** One entry of the built-in slash-command catalog (`BuiltinSlashCommand`). */
export type BuiltinSlashCommand = {
  name: string;
  description: string;
  argumentHint?: string;
};

export declare const BUILTIN_SLASH_COMMANDS: ReadonlyArray<BuiltinSlashCommand>;
