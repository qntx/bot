# ovo-config

`ovo-config` is the synchronous, runtime-free configuration storage crate of
the ovo agent harness. It reads and writes the pi-compatible files below the
agent directory (`settings.json`, `auth.json`, `models.json`, `trust.json` and
`keybindings.json`) with blocking `std::fs` I/O and byte behavior matching the
TypeScript implementation at upstream commit `fc505649`.

The crate never starts a process, never reads the process environment, and has
no async runtime or HTTP stack. Callers pass the home directory, environment
values, and working directory explicitly. This separation lets the desktop
shell own host facts while keeping configuration logic portable and testable.

This layer provides the agent-directory locations, pi-compatible path
normalization and canonicalization, atomic file replacement, directory
creation, proper-lockfile-compatible lock directories, and the settings
manager. Auth, models, trust, and keybinding modules build on the same storage
primitives.
