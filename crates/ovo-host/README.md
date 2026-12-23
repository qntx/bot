# ovo-host

Host session assembly for ovo front ends.

`ovo-host` sits between `ovo-harness` and host processes. It resolves the
agent directory, project trust, settings, credentials, model registry,
resources, and session selection, then starts an `AgentSessionRuntime`
from typed host options. Hosts receive startup diagnostics through a
callback; the crate never writes to standard output or standard error.
