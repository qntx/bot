# ovo-harness

Print-mode coding-agent session harness.

`ovo-harness` combines `ovo-agent`, `ovo-session`, `ovo-tools`, and
`ovo-ai` into the session runtime used by non-interactive coding-agent
front ends. It ports the print-mode-relevant parts of pi's
`core/sdk.ts` and `core/agent-session.ts`: structured system-prompt
sections, custom session-message conversion, built-in tool selection,
model selection, append-only session persistence, automatic retry, and
resource loading — project context files, system-prompt discovery,
skills, and prompt templates with `/skill:`/template expansion at prompt
time — and context compaction.

Each prompt, manual compaction, tree navigation and `AgentSession::subscribe()`
stream receives complete events in the same order. At 256 unread agent or
shell events on any stream, that producer waits. Read or drop the stream,
call the run's `outcome()`, or cancel the operation to release it. Commands,
queue updates and settlement never wait for readers. Cancellation delivers
remaining events even when the stream is full.

An active prompt accepts steering and follow-up input until `AgentSettled`,
including while the session saves shell output after `AgentEnd`. Steering
runs first, with FIFO order within each queue. Direct `steer` and `follow_up`
calls never start a run. Idle input waits for a later prompt or `clear_queue`.
A prompt with a streaming behavior starts normally when idle.
`Agent::pending_queue_counts` reports the full steering and follow-up counts
in one snapshot, regardless of polling mode. Once the driver claims an input,
it leaves those counts and `clear_queue` can no longer return it. The session
keeps it in `pending_message_count` and queue updates until its message
starts, even when another input has the same content and timestamp.

The runtime compacts automatically when projected context crosses the
model's threshold, and once compacts and retries after context-overflow
or recoverable truncated responses. Embedders can also drive manual
compaction through `AgentSession::compact`. `AgentSession::navigate_tree`
selects a branch and can summarize the branch being left using the
preparation and generation functions in `compaction`.

Before navigation queues its first branch, root reset or summary command,
`AgentSession::abort` cancels it without changing history. After that,
abort waits for navigation to finish. A requested label targets the new
summary when one was written, otherwise the selected entry. If the label
write fails, navigation keeps the selected branch, refreshes the live
messages and returns the label error.

Session names and the fork-message list are exposed through
`set_session_name`, `session_name`, and `user_messages_for_forking`.

`runtime::AgentSessionRuntime` owns the current session and replaces it
through a host-provided `SessionFactory`: new session, switch, fork
(before a user message or at an entry, upstream's clone), import of a
session file, and dispose. `AgentSession::session_stats` reports message
counts, token and cost totals, and the current context usage.

`providers::FileModelsStore` adapts the blocking
`ovo_config::CatalogStore` at `<agent>/models-store.json` to `ovo-ai`'s
async `ModelsStore`, running each locked filesystem operation in
`spawn_blocking` and propagating refresh cancellation into lock acquisition.
Hosts inject it through `CreateModelsOptions` so a
dynamic provider refresh persists pi's provider-keyed catalog bytes and a
later offline refresh restores them without network access. Store
failures are typed `model_source` errors and never rewrite corrupt data.
models.json composition is applied to the provider's current catalog, so
overrides still apply after an offline restore or network refresh.
