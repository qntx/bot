<!-- markdownlint-disable MD033 MD041 -->

# bot

bot is a local desktop AI bot built on the ovo Rust agent harness, with a TypeScript SDK.

User documentation lives in [docs/](docs/); changes are tracked in [CHANGELOG.md](CHANGELOG.md); contributor rules live in [AGENTS.md](AGENTS.md).

## CLI print modes

`ovo -p "task"` runs a non-interactive coding task and prints the final assistant text.
`ovo --mode json "task"` instead streams the session header and live runtime events as strict LF-delimited JSON on stdout; diagnostics stay on stderr, in-band assistant errors remain JSON events, and the runtime is disposed and stdout flushed before the process exits.
See [docs/cli.mdx](docs/cli.mdx) and `ovo --help` for flags, output records and lifecycle details.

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
