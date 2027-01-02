# ovo-ext

Statically linked Rust extensions run with the host's trust and permissions.
There is no stable Rust ABI. Give each factory a stable public id. Add the
factory to `ovo_host::HostOptions::extensions` before calling `ovo_host::start`.
Use `HostOptions::disabled_extensions` to exclude built-in ids before
registration. `AgentSession::reload` builds a fresh runner from the same
factories and disabled ids. Start a separate host when switching accounts.

If you manage dispatch yourself, use `Runner::load` or
`Runner::load_with_disabled`. The runner awaits linked extensions in host
order and then built-ins. A registrar is borrowed only during its own factory
call. Returning an error discards the whole factory's registrations and adds
an owner and operation to `Runner::diagnostics`.

## Inspecting contributions

Each contribution carries its owner id, source kind, lookup name and original
value. Within one factory the last registration for a key keeps the original
position. A replaceable built-in loses **all** its registrations if any tool,
command or flag name conflicts with a non-replaceable owner in the same
category. This produces one warning.

Tool schemas must declare `"type": "object"` at the root. A missing type or
a union alone can permit non-object arguments and fails registration.

Across the remaining factories the first tool, flag or renderer wins. Tool
conflicts produce diagnostics. Duplicate commands receive invocation names
like `search:1` and `search:2`, advancing past names already taken. Inspect
`command.name` for the invocation and `command.value.name` for the declaration.
Renderers return text or lines for the host to display.

## Dispatch

Register typed callbacks with `Registrar::on`. Run dispatch on Tokio with
time enabled. Each dispatch snapshots its listeners and awaits them in load
and registration order. Calling `Subscription::unsubscribe` repeatedly is
safe and affects subsequent snapshots. Dropping the handle alone does nothing.

- Start background work in `SessionStart`, not during registration. The
  callback receives the session header, start reason and previous file (if
  any) in `SessionStartEvent`. Use the borrowed `Bus` to publish JSON to
  other linked extensions. Hosts can dispatch `ExtensionEvent::Bus` directly.
  Messages have no history and never cross runners.
- `ResourcesDiscover` follows `SessionStart`. Return additional skill and
  prompt paths here. Release session resources in `SessionShutdown` before
  replacement, reload or exit.
- `SessionBeforeSwitch` gates new sessions and switches. `SessionBeforeFork`
  gates forks and clones. An explicit cancellation returns
  `ovo_harness::TransitionOutcome::Cancelled` without shutdown. An error or timeout
  rejects the transition instead.
- `Handler::Input` receives an `InputEvent` with text, images and source.
  Return `InputAction::Continue` to keep the input or `InputAction::Transform`
  to pass replacement text and images to the next listener. Return
  `InputAction::Handled` to stop without queuing input or starting a model
  request. A veto, error or timeout rejects the input.

Unlike gates, lifecycle and bus notifications continue after a listener fails.
Observe the latest failure through `Runner::notification_errors`. Release
watch borrows before dispatch. A slow observer can miss intervening errors.

The deadline is 30 seconds per callback. Expiry drops the pending future and
rejects results at or after the deadline. Linked code must yield cooperatively.
Keep ids and declaration names public and keep payloads out of diagnostics.

## Context, tools, and UI

Slash command handlers receive a generation-bound `CommandContext`, and
lifecycle hooks can inspect `ExtensionContext`. Calls made after a session
has been replaced or closed fail with `ExtensionError::StaleContext`.
Extensions can register tools via `Registrar::register_tool`, replace dynamic
tool definitions with `ExtensionContext::replace_tools`, and intercept calls
with `before_tool_call` / `after_tool_call` and `prepare_loadout`.

Interactive dialogs and notifications go through `ExtensionUi` (and restricted
`TrustUi` during `project_trust`). Print and JSON modes install `NoopUi`
(`has_ui() == false`). RPC mode supplies a duplex stdin/stdout bridge.
