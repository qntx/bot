# @qntx/ovo

TypeScript SDK for [ovo](https://github.com/qntx/bot): protocol types, JSONL framing, RPC client.

## Protocol types

Generated TypeScript wire types for `RpcCommand`, `RpcResponse`, `RpcSessionState`,
`RpcSlashCommand`, `RpcTreeNode`, and `JsonSessionEvent` (plus the nested message, model, tool, and
compaction types they reference) are re-exported as types from `@qntx/ovo`.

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

const state = await client.getState();
const events = await client.promptAndWait(`Summarize session ${state.sessionId}`);
unsubscribe();
await client.close();
```

Commands use sequential `req_1`… ids with a 30 s default timeout; `waitForIdle`, `collectEvents`,
and `promptAndWait` wait up to 60 s by default and settle only on `agent_settled`. Malformed
envelopes terminate the client with `Invalid RPC record`, clear timers, reject in-flight waiters,
and release both stream locks.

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
