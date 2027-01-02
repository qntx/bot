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

Embedders must supply a startup future factory `FnOnce(Arc<dyn ExtensionUi>)`
that yields during blocking work and connect host cleanup to the signal stream.
The CLI does both and exits the process with the status returned by
`run_rpc_mode`.

## Extension UI

`run_rpc_mode` reads stdin and writes stdout concurrently during startup, live
service, and session replacement so `project_trust`, `session_start`, and
command handlers can emit `extension_ui_request` records and receive matching
`extension_ui_response` answers without stalling.

- Dialog requests (`select`, `confirm`, `input`, `editor`) and notices
  (`notify`, `setStatus`, `setWidget`, `setTitle`, `set_editor_text`) carry a
  fresh UUID v4 `id`.
- At most 256 interactive dialogs can be in flight; excess dialogs resolve to
  `None` without emitting another frame.
- `extension_ui_response` accepts `value`, `confirmed`, or `cancelled: true`
  and never emits a `type: "response"` acknowledgement, even when unmatched,
  duplicate, or malformed. Responses continue draining while the command queue
  is full.
- Retirement cancels outgoing dialog waiters while leaving the bridge open
  for the incoming session. EOF, signals, and teardown close the bridge and
  cancel remaining waiters.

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
