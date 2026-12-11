# Fuzz targets

cargo-fuzz workspace for the ovo crates; excluded from the root workspace.

```bash
cargo +nightly fuzz run streaming_json   # build + run
cargo +nightly fuzz build                # build only
```

`sse_chunking` derives split points and bytes with `arbitrary` and
asserts chunked decoding equals one-shot decoding (events and cap
error).

`streaming_json` feeds arbitrary bytes (lossy UTF-8, random chunking) to
`StreamingJsonParser` and asserts the applied value equals the whole-text
result without panicking.

`session_import` feeds arbitrary bytes to the session-file `parentSession`
rewrite and asserts the bytes after the header line survive unchanged, the
rewritten header parses with its parent inside the destination tree, and a
second rewrite is a no-op.
