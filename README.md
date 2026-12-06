# bot

Local desktop AI bot built on ovo, a Rust port of the pi agent harness, with a TypeScript SDK.

Changes are tracked in [CHANGELOG.md](CHANGELOG.md); contributor invariants and the local gate live in [AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

## What is here

- **`crates/ovo-ai`** — a unified LLM API in Rust: a port of pi-ai 1.5.2
  (providers, streaming, auth, retries, schema validation), checked against
  upstream byte for byte through the frozen parity vectors in `vectors/`
  (`parity.json` maps each capability to its vectors and Rust tests).
- **`crates/ovo-testkit`** — test infrastructure: the faux provider (a
  deterministic in-memory model used by tests) and the shared vector-loading
  helpers.
- **`packages/ovo`** — `@qntx/ovo`, the platform-neutral TypeScript SDK;
  currently strict JSONL framing (`JsonlDecoder`, `JsonlError`,
  `encodeJsonl`) for the ovo RPC stream.
- **`apps/desktop`** — the Tauri 2 desktop shell: a React frontend talking to
  the `ovo-desktop` bin crate over typed tauri-specta commands (today the
  shell wires up the window and reports app name/version; the harness lands
  per milestone).

## Repository layout

```text
apps/desktop/       Tauri 2 shell — React frontend, ovo-desktop bin crate in src-tauri/
packages/ovo/       @qntx/ovo TypeScript SDK
crates/             ovo-ai, ovo-testkit
vectors/            frozen parity vectors (regenerate only with bun run vectors)
scripts/            repository checks and parity tooling
```

## Building and running

Prerequisites, the full local gate, and the parity rules are in
[AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md). Short version:

```bash
bun install --frozen-lockfile
bun run dev       # the desktop app (Tauri dev mode)
```

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT License ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this project shall be dual-licensed as above, without any additional terms or conditions.

---

<div align="center">

A **[QuantX](https://qntx.org)** open-source project.

<a href="https://qntx.org"><img alt="QuantX" width="369" src="https://raw.githubusercontent.com/qntx/.github/main/profile/qntx.svg" /></a>

Code is law. We write both.

</div>
