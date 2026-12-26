# ovo-rpc

Print, RPC and event-stream modes for ovo front ends.

`ovo-rpc` owns the non-interactive print loop downstream of `ovo-harness`:
prompt ordering, text output, process signals, session disposal and — in JSON
mode — the typed session-event records.

`rpc::run_rpc_mode` observes signals while the host starts and handles
concurrent read-only queries over injected byte streams. Requests can read
session state, messages, usage, commands and branch history. Match replies by
the optional string `id` because they can finish out of order. `jsonl::JsonlLines` retains
partial records until LF or EOF. `jsonl::JsonlEncoder` writes a single LF
after each JSON value.

The caller supplies a yielding startup future, signals, diagnostics and a Tokio
handle. The CLI moves host startup onto the blocking pool, prepares model
listing text and owns process exit. On Unix it shares a scoped
`ProcessCommandRunner` through `HostOptions` and calls `shutdown` on the signal
stream to close helper admission and kill active groups. Embedders must connect
their own host cleanup to the stream. The scoped runner rejects more than
1 MiB of helper stdout and terminates the group without using a partial
credential. The RPC loop sweeps the supplied tool executor on each signal and
before normal return.

A queued signal takes priority even when it arrives during the final startup
poll. The loop disposes a late session, discards a late listing and keeps
the signal status on late failure. Once a listing is submitted, the writer
drains it once. A permanent write failure
reports one diagnostic and exits 1. EOF drains accepted queries and keeps
status 0 across one signal. TERM (143) skips the final flush and HUP (129)
waits for it. A second signal returns its own status immediately, even during
startup, disposal or a blocked write. Already written bytes remain visible.

JSON mode writes the session header before subscribing, forwards subscribed
events while each prompt runs, and reduces `message_update` to the wire shape
of pi's `toJsonEvent` (usage plus the assistant stream event, without partial
snapshots). Records are serialized with `ovo_ai::json` plus LF through one
bounded stdout writer; accepted writes are acknowledged before another event
is received. Prompt, projection and permanent write failures return control
to the mode owner, which aborts or stops the sequence, disposes the runtime
once and flushes stdout before reporting the process exit code to the CLI.
Signals close the live subscription before abort teardown, kill tracked tool
children and keep the 143/129/130 exit codes.
