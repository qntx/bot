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
time.
