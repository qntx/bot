# @qntx/ovo

TypeScript SDK for [ovo](https://github.com/qntx/bot): protocol types, JSONL framing, RPC client.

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
