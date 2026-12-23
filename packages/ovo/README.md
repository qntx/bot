# @qntx/ovo

TypeScript SDK for [ovo](https://github.com/qntx/bot): protocol types, JSONL framing, RPC client.

## JSONL framing

`JsonlDecoder` incrementally decodes strict LF-delimited JSONL from text or UTF-8 bytes. Each
incoming record is limited to 64 MiB (64 × 1024 × 1024 UTF-8 input bytes) by default; pass
`new JsonlDecoder(maxRecordBytes)` to choose another positive integer byte limit. Text chunks count
their UTF-8 size; an unpaired surrogate counts and decodes as U+FFFD, carrying only a trailing high
surrogate across consecutive text chunks. An incomplete UTF-8 byte sequence does not cross a text
chunk. The count excludes only the LF terminator and one CR stripped immediately before it or at end
of input. Whitespace is counted before empty records are skipped.

When a record crosses the limit, `push` or `end` throws `JsonlLimitError` immediately, before the
oversize input is buffered or a line terminator arrives. The error carries `limitBytes` and
`actualBytes` (the first byte over the limit) but no payload. The decoder then drops its buffered
input and rethrows the same error from every later call; it does not resynchronize, so create a
fresh decoder for a new connection, restart or account switch. Unlike pi's unbounded JSONL reader,
this SDK enforces the bound deliberately.

## License

MIT OR Apache-2.0
