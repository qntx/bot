# ovo-ext

Statically linked Rust extensions run with the host's trust and permissions.
There is no stable Rust ABI. Give each factory a stable public id and pass it
to `Runner::load`. The runner awaits linked extensions in host order and then
built-ins. Returning an error discards the whole factory's registrations and
adds an owner and operation to `Runner::diagnostics`.

Use `Runner::load_with_disabled` to exclude built-in ids before registration.
For reload, restart or account replacement, drop the runner and load a fresh
one. A registrar is borrowed only during its own factory call.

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

- Dispatch `SessionStart` with an in-memory session header after loading.
  Start background work only here. The callback can publish JSON to other
  linked extensions using the borrowed `Bus`. Hosts can dispatch `Bus`
  directly. Messages have no history and never cross runners.
- Dispatch `Input` with the starting text. Each callback returns the next
  text. A veto, error or timeout stops the chain and rejects the input.
- Session and bus failures leave later listeners running. Observe the latest
  failure through `Runner::notification_errors`. Release watch borrows before
  dispatch. A slow observer can miss intervening errors.

The deadline is 30 seconds per callback. Expiry drops the pending future and
rejects results at or after the deadline. Linked code must yield cooperatively.
Keep ids and declaration names public and keep payloads out of diagnostics.
