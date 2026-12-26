# ovo-config

`ovo-config` is the blocking, runtime-free configuration storage crate of the
ovo agent harness. It owns the pi-compatible agent-directory layout, path
rules, atomic file replacement, lock directories, and the persisted
configuration formats shared with pi.

For the auth, trust, settings, catalog, and MCP stores, immediately before
replacing the file a writer verifies that its lock directory still has the
time recorded after creation. A removed or replaced lock fails the write with a
lost-lock error instead of overwriting the newer holder's bytes. The check
cannot exclude a takeover exactly between verification and rename, or one that
finishes while a suspended creator has not yet read the first directory time.

The public surface covers:

- `AgentDir`: agent/session/project layout resolution and read-only
  legacy-layout detection. ovo reports legacy layout items but never migrates
  or otherwise changes the tree.
- `SettingsManager`: layered global and project settings with typed accessors
  and unknown-key-preserving writes. `process_sandbox()` reads the boolean
  `processSandbox` only from `<agentDir>/settings.json`, even in trusted
  projects. Missing or empty files and absent keys default to false. A load
  failure or a nonboolean value (including null) blocks session commands.
- `AuthStore` and the `auth` resolution types: `auth.json` credentials, OAuth
  state, API-key resolution, and models.json/environment fallback.
- `CatalogStore`: the provider-keyed `models-store.json` document. Reads and
  writes initialize a missing file without overwriting existing data, reload
  under the file lock, preserve unrelated providers, replace the file
  atomically, and reject malformed data without rewriting it. Signed catalog
  timestamps keep their exact integer values. Credential-bearing model
  headers are rejected on read and write rather than persisted or restored.
  The cancellable operations stop before or during lock acquisition when
  cancelled; an atomic replacement that has already started finishes.
- `ModelsConfig` and the `models` module: JSONC-tolerant `models.json`
  loading, schema diagnostics, and catalog composition over a provider's base
  models.
- `TrustStore` and the trust prompt/decision helpers: project trust lookup,
  canonical path keys, and atomic trust updates.
- `keybindings`: platform-dependent default keybinding definitions and
  non-migrating keybindings-file loading.
- `mcp`: `mcp.json` loading, validation, and locked edits. The global file
  layers under the trusted project file, project entries replace or override
  global servers by name, and `add`/`remove`/`update` rewrite a file under a
  lock directory with its indentation and unknown keys preserved. Secrets in
  environment values, headers, and client secrets stay unresolved and are
  redacted in `Debug` output.

The crate performs synchronous `std::fs` I/O on the calling thread. It never
starts a process and never reads the process environment; callers pass home
directories, environment values, and working directories explicitly. It is
runtime-free and sits below the async agent crates in the workspace layering.

Behavior mirrors pi 1.10.0 at upstream commit `23b38e60`. ovo preserves
unknown object keys so independent pi and ovo writers can share a config
tree. Legacy keys and layout items are reported, never renamed, migrated, or
rewritten.
