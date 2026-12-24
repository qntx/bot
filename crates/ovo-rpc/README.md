# ovo-rpc

Print and event-stream modes for ovo front ends.

`ovo-rpc` owns the non-interactive print loop downstream of `ovo-harness`:
prompt ordering, text output, process signals, session disposal and — in JSON
mode — the typed session-event records. Transport RPC dispatch is outside
this crate.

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
