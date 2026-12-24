# ovo-host

Host session assembly for ovo front ends.

`ovo-host` sits between `ovo-harness` and host processes. It resolves the
agent directory, project trust, settings, credentials, model registry,
resources, and session selection, then starts an `AgentSessionRuntime`
from typed host options. Hosts receive startup diagnostics through a
callback; the crate never writes to standard output or standard error.

Startup connects `<agentDir>/models-store.json` to the model registry and
restores persisted dynamic-provider catalogs before model selection with
network access disabled. A restore failure is reported through the startup
diagnostic callback even when model selection subsequently fails, leaves the
stored document unchanged, and does not remove embedded provider models.

Set `"processSandbox": true` in global `settings.json` to require sandboxed
commands. Each session snapshots the setting and grants writes beneath its
canonical working directory (including Git hooks), the system temporary
directory and, on Unix, `/tmp`. Commands cannot use direct networking.
Changing the search directory does not add a grant. Restarting or replacing
the session picks up changes. Reloading settings leaves this policy intact.

The local executor supports this on macOS. An unavailable sandbox, an
executor without policy support or an invalid global setting blocks commands
while leaving the session usable. Windows startup reports whether commands
are unrestricted or blocked.
