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

The runtime compacts automatically when projected context crosses the
model's threshold, and once compacts and retries after context-overflow
or recoverable truncated responses. Embedders can also drive manual
compaction through `AgentSession::compact`. `AgentSession::navigate_tree`
ports tree navigation with optional branch summaries; session names and
the fork-message list are exposed through `set_session_name`,
`session_name`, and `user_messages_for_forking`. The branch-summary
preparation and generation functions in `compaction` are library building
blocks used by that navigation.
