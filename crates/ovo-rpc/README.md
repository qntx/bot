# ovo-rpc

Print, RPC and event-stream modes for ovo front ends.

`ovo-rpc` owns the non-interactive print loop downstream of `ovo-harness`:
prompt ordering, text output, process signals, session disposal and — in JSON
mode — the typed session-event records.

Give only trusted clients access to `rpc::run_rpc_mode`. It dispatches
concurrent commands over injected byte streams. Clients can query session
state, messages, usage, commands and branch history, change models and
settings, compact history and queue prompts. Prompts can run tools, and
`bash` executes shell commands directly.

Keep reading events and replies while sending requests. Replies can finish out
of order, so use the optional string `id` to distinguish overlapping commands.
Close input to cancel active work and drain output through session disposal.

`jsonl::JsonlLines` retains partial records until LF or EOF.
`jsonl::JsonlEncoder` writes a single LF after each JSON value.

Embedders must supply a startup future that yields during blocking work and
connect host cleanup to the signal stream. The CLI does both and exits the
process with the status returned by `run_rpc_mode`.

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
