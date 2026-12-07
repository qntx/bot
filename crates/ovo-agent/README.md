# ovo-agent

`ovo-agent` is the Rust port of pi's agent core. It provides:

- the low-level `agent_loop` / `agent_loop_continue` tool-calling loop;
- `run_tool_call` for direct tool execution with the same preparation and hook pipeline;
- the stateful `Agent` runtime with steering/follow-up queues, cancellation, subscriptions, and run handles.

All of that is the default `runtime` feature. Without it (`default-features = false`) the crate is only the transcript message types `AgentMessage` and `CustomMessage`, with no async runtime in the dependency tree; `ovo-session` uses it that way.

## Events

Every run emits `agent_start`, then one or more turns. A turn starts with `turn_start`, contains message and tool execution events, and ends with `turn_end`. The run ends with `agent_end`; no event follows it. Assistant streaming is surfaced as `message_start`, zero or more `message_update` events, and `message_end`. Tool calls are bracketed by `tool_execution_start` and `tool_execution_end`; partial tool output uses `tool_execution_update`.

Events form a rendezvous stream: the loop future advances as the consumer polls `AgentEventStream`.

## Cancellation

Cancellation is structured. Cancelling the run cancellation token propagates to the model stream and tool requests. Dropping `AgentEventStream` cancels its child token and drops the loop future, the in-flight model stream, and tool streams. Dropping `Agent` cancels and aborts its active run driver.

## Subscriptions

`Agent::subscribe(capacity)` returns a bounded per-subscriber stream. When full, consecutive assistant or tool update events coalesce according to the documented update rules. Any other overflow clears the queue, yields `Err(Lagged)` once, and ends the subscription. Runs never wait for subscribers.
