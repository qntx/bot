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
after each JSON value. The caller supplies signals, diagnostics and a Tokio
handle and owns process exit. Startup must yield during blocking work.
A signal before readiness stops admission, including new credential helpers,
and kills active helper groups. Only a normal handoff publishes a requested
model listing. A late session is disposed and a late startup failure leaves
the signal status intact. EOF drains all accepted
queries. TERM skips the final flush and HUP waits for it. A second signal
forces immediate return with its own status, even during startup.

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
