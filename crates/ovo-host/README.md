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

The local executor supports sandboxing on macOS and Linux. Linux requires
Landlock ABI 3 write restrictions and seccomp filtering. If the sandbox is
unavailable, the executor cannot enforce the policy or the global setting is
invalid, commands are blocked but the session remains usable. Windows refuses
sandboxed commands and reports at startup whether commands are unrestricted
or blocked.
