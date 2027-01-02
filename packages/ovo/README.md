# @qntx/ovo

TypeScript SDK for [ovo](https://github.com/qntx/bot): protocol types, JSONL framing, RPC client.

## Protocol types

Generated TypeScript wire types for `RpcCommand`, `RpcResponse`, `RpcExtensionUiRequest`,
`RpcExtensionUiResponse`, `RpcSessionState`, `RpcSlashCommand`, `RpcTreeNode`, and
`JsonSessionEvent` (plus the nested message, model, tool, and compaction types they reference)
are re-exported as types from `@qntx/ovo`.

## RPC client

`OvoRpcClient` is a platform-neutral Web Streams client implementing all 33 camelCase RPC commands
over `ReadableStream<Uint8Array>` and `WritableStream<Uint8Array>`:

```ts
import { OvoRpcClient } from "@qntx/ovo";
import type { JsonSessionEvent } from "@qntx/ovo";

const client = new OvoRpcClient(readable, writable);
const unsubscribe = client.onEvent((event: JsonSessionEvent) => {
  if (event.type === "agent_settled") {
    console.log("settled", event.aborted);
  }
});
const unsubscribeUi = client.onExtensionUi((request) => {
  if (request.method === "confirm") {
    void client.respondExtensionUi({
      type: "extension_ui_response",
      id: request.id,
      confirmed: true,
    });
  }
});

try {
  const state = await client.getState();
  const events = await client.promptAndWait(`Summarize session ${state.sessionId}`);
} finally {
  unsubscribeUi();
  unsubscribe();
  await client.close();
}
```

Subscribe with `onExtensionUi` before starting work so startup and replacement dialogs are handled
immediately. `respondExtensionUi` validates the response shape locally, writes ahead of queued
commands under backpressure, creates no command waiter, and resolves on write with no server
acknowledgement. Extension UI requests never appear on `onEvent`, `waitForIdle`, `collectEvents`,
or `promptAndWait`.

Commands use sequential `req_1`… ids and time out after 30 s. `RpcTimeoutError.outcome` is
`not_sent` for an expired queued command or `unknown` after dispatch. Check session state before
retrying an operation that may already have taken effect. The client admits up to 2,048 outstanding
requests, counting dispatched timeouts until their replies arrive.

`waitForIdle`, `collectEvents` and `promptAndWait` settle on `agent_settled` and default to 60 s.
For `promptAndWait` this includes waiting for acceptance; collection starts at the matching reply.
Both collectors reject above 10,000 events or 64 MiB of framed events. Use `onEvent` to process
longer streams without collecting them.

Invalid wire records terminate the client with `Invalid RPC record`. Malformed JSON produces a
redacted `JsonlError`. Termination rejects pending calls and releases both locks without waiting for
underlying stream shutdown.

## JSONL framing

`JsonlDecoder` incrementally frames strict LF-delimited JSONL from `Uint8Array` UTF-8 bytes; a
caller with text encodes it first. Each incoming record is limited to 64 MiB (64 × 1024 × 1024
UTF-8 bytes) by default; pass `new JsonlDecoder(maxRecordBytes)` to choose another positive safe
integer byte limit. Records are framed on bytes, then decoded once at LF or end of input with no
BOM stripping, so multibyte sequences may split across chunks and U+FEFF is preserved as data.
Invalid or incomplete UTF-8 decodes as U+FFFD. The count excludes only the LF terminator and one CR
stripped immediately before it or at end of input. Whitespace is counted before empty records are
skipped.

When a record crosses the limit, `push` or `end` throws `JsonlLimitError` immediately, before the
first excess byte is buffered or a line terminator arrives. The error carries `limitBytes` and
`actualBytes` (the limit plus one) but no payload. A malformed record throws `JsonlError` carrying
its decoded line and parse failure cause. Either error is final: the decoder drops its buffered
input and rethrows the same error from every later call; it does not resynchronize, so create a
fresh decoder for a new connection, restart or account switch. Unlike pi's unbounded JSONL reader,
this SDK enforces the bound deliberately.

## License

MIT OR Apache-2.0
