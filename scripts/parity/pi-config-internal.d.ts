// Typed facades for pi-config-internal.js. Values cross into JSON vectors, so results are `unknown`
// unless the generator branches on them.
export type StoredCredential = Record<string, unknown> & { type: string };

export declare class AuthStorage {
  static create(authPath?: string): AuthStorage;
  read(providerId: string): Promise<StoredCredential | undefined>;
  list(): Promise<ReadonlyArray<{ providerId: string; type: string }>>;
  modify(
    providerId: string,
    fn: (current: StoredCredential | undefined) => Promise<unknown>,
  ): Promise<unknown>;
  delete(providerId: string): Promise<void>;
}

export declare class ReadOnlyAuthStorage {
  constructor(authPath?: string);
  read(providerId: string): Promise<StoredCredential | undefined>;
  list(): Promise<ReadonlyArray<{ providerId: string; type: string }>>;
}

export declare function readStoredCredential(
  providerId: string,
  authPath?: string,
): StoredCredential | undefined;

export declare class FileModelsStore {
  constructor(path?: string);
  read(providerId: string): Promise<Record<string, unknown> | undefined>;
  write(providerId: string, entry: Record<string, unknown>): Promise<void>;
  delete(providerId: string): Promise<void>;
}

export declare class ModelConfig {
  static load(modelsJsonPath: string | undefined): Promise<ModelConfig>;
  getProvider(providerId: string): unknown;
  getProviderIds(): ReadonlyArray<string>;
  getError(): string | undefined;
}

export declare const KEYBINDINGS: Record<
  string,
  { defaultKeys: string | ReadonlyArray<string>; description?: string }
>;

export declare const KeybindingsManager: {
  loadFromFile: (path: string) => Record<string, unknown>;
};

export declare function migrateKeybindingsConfig(rawConfig: Record<string, unknown>): {
  config: Record<string, unknown>;
  migrated: boolean;
};

export declare const KeybindingValueSchema: { anyOf: ReadonlyArray<{ pattern?: string }> };

export type TrustUpdate = { path: string; decision: boolean | null };

export declare function getProjectTrustOptions(
  cwd: string,
  options?: { includeSessionOnly?: boolean },
): Array<{ label: string; trusted: boolean; updates: TrustUpdate[]; savedPath?: string }>;

export declare function getProjectTrustParentPath(cwd: string): string | undefined;

export declare function resolveProjectTrusted(options: {
  cwd: string;
  trustStore: unknown;
  trustOverride?: boolean;
  defaultProjectTrust?: string;
  projectTrustContext: unknown;
}): Promise<boolean>;

export type McpServerEntryFacade = {
  name: string;
  config: Record<string, unknown>;
  source: string;
  scope?: "global" | "project" | "extension";
  override?: string;
};

export declare function loadMcpConfig(options: {
  agentDir: string;
  cwd: string;
  projectTrusted: boolean;
}): {
  servers: McpServerEntryFacade[];
  autoEnableCodemode?: boolean;
  errors: string[];
  projectConfig?: string;
};

export declare function getMcpToolExposure(
  config: Record<string, unknown>,
  toolName: string,
): string;

export declare function validateMcpServerConfig(
  name: string,
  raw: unknown,
): Record<string, unknown> | string;

export declare function addMcpServerConfig(
  path: string,
  name: string,
  config: Record<string, unknown>,
): boolean;

export declare function removeMcpServerConfig(path: string, name: string): boolean;

export declare function updateMcpServerConfig(
  path: string,
  name: string,
  patch: { enabled?: boolean; exposure?: string },
  options?: { override?: boolean },
): void;

export declare function canonicalizePath(path: string): string;
export declare function getPathComparisonKey(path: string): string;
export declare function normalizePath(input: string, options?: { homeDir?: string }): string;
export declare function pathsEqual(left: string, right: string): boolean;
export declare function resolvePath(input: string, baseDir?: string): string;

export declare function runMigrations(cwd: string): {
  migratedAuthProviders: string[];
  deprecationWarnings: string[];
};
