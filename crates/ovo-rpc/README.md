# ovo-rpc

Print and event-stream modes for ovo front ends.

`ovo-rpc` owns the non-interactive print loop downstream of `ovo-harness`:
prompt ordering, text output, process signals, session disposal and — in JSON
mode — the typed session-event records. Transport RPC dispatch is outside
this crate.
