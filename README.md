# bot

Local desktop AI bot built on ovo, a Rust port of the pi agent harness, with a TypeScript SDK.

Changes are tracked in [CHANGELOG.md](CHANGELOG.md); contributor invariants and the local gate live in [AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

## What is here

- **`crates/ovo-ai`** — a unified LLM API in Rust: a port of pi-ai 1.5.2
  (providers, streaming, auth, retries, schema validation), checked against
  upstream byte for byte through the frozen parity vectors in `vectors/`
  (`parity.json` maps each capability to its vectors and Rust tests).
- **`crates/ovo-agent`** — the agent loop (turns, tool calls, steering and
  follow-up queues, events) and the stateful `Agent`.
- **`crates/ovo-session`** — the session store: pi's JSONL session tree,
  projection, listing and resume; files are interchangeable with pi 1.8.
- **`crates/ovo-tools`** — the built-in tools `read`, `bash`, `powershell`,
  `edit`, `write`, `grep`, `find`, `ls` and the process `Executor`.
- **`crates/ovo-harness`** — the coding-agent session runtime used by print
  mode: system prompt, tool selection, model selection, session persistence,
  resume and automatic retry.
- **`crates/ovo-cli`** — the `ovo` binary (print mode, see Quick start).
- **`crates/ovo-testkit`** — test infrastructure: the faux provider (a
  deterministic in-memory model used by tests) and the shared vector-loading
  helpers.
- **`packages/ovo`** — `@qntx/ovo`, the platform-neutral TypeScript SDK;
  currently strict JSONL framing (`JsonlDecoder`, `JsonlError`,
  `encodeJsonl`).
- **`apps/desktop`** — the Tauri 2 desktop shell: a React frontend talking to
  the `ovo-desktop` bin crate over typed tauri-specta commands (today the
  shell wires up the window and reports app name/version).

## Quick start: `ovo -p`

`ovo` runs one non-interactive coding task, prints the final answer on stdout
and saves the session where pi can open it:

```bash
cargo install --path crates/ovo-cli          # or: cargo run -p ovo-cli -- …
export ANTHROPIC_API_KEY=…                   # or OPENAI_API_KEY, XAI_API_KEY,
                                             # DEEPSEEK_API_KEY, GROQ_API_KEY,
                                             # OPENROUTER_API_KEY
cd my-project
ovo -p "Create hello.py that prints hi, then run it"
ovo --continue -p "Now make it print hello"  # resume the newest session here
git diff | ovo -p "Review this diff"         # piped stdin joins the prompt
ovo -p @notes.md @screenshot.png "Summarize"  # @file text and images
```

Flags (same names and semantics as pi's `cli/args.ts`): `-p/--print`,
positional messages, `@file`, `--`, `--model <pattern>` (`provider/id`,
`:<thinking>` suffix), `--provider`, `--api-key`, `--thinking <level>`,
`--tools/-t <list>` (names, `*` patterns, or only `+name`/`-name`),
`--no-tools/-nt`, `--continue/-c`, `--session <path|id>`, `--no-session`,
`--session-dir <dir>`, `--agent-dir <dir>` (extracted before argument
parsing, last one wins), `--models <patterns>` (model scope overrides
`enabledModels`), `--list-models [search]`, `--exclude-tools/-xt <list>`,
`--approve/-a`, `--no-approve/-na` (project trust override), `--version`,
`--help`. Any other pi flag or subcommand is rejected with a message naming
it. Without `-p` (and with a terminal on stdin and stdout) `ovo` exits with
"Interactive mode is not available in ovo yet". Exit codes: 0 success; 1 for
an error or aborted response, a truncated response, or invalid arguments;
143 SIGTERM, 129 SIGHUP, 130 SIGINT (ovo kills the tool process trees and
saves the session first).

Environment: `OVO_CODING_AGENT_DIR` (default `~/.ovo/agent`; pi's
`PI_CODING_AGENT_DIR` renamed — pointing it at `~/.pi/agent` reads and writes
pi's sessions), `OVO_CODING_AGENT_SESSION_DIR` (session directory override),
`OVO_PACKAGE_DIR` (the documentation directory the system prompt names;
default: the directory of the `ovo` executable), and the providers' API-key
variables. A key passed with `--api-key` is visible to other users in `ps`;
prefer the environment.

Implemented today: print mode with the six built-in providers of `ovo-ai`,
the tools `read`, `bash`, `edit` and `write` by default plus `grep`, `find`,
`ls` and `powershell` via `--tools` (`grep` and `find` need `rg`/`fd` on
`PATH` — ovo does not download them), sessions, resume, automatic retry of
transient provider errors, and context compaction: automatic compaction at
the model's threshold, one compact-and-retry recovery for context overflow
or recoverable truncation, and manual compaction through the embedding API.
Startup reads the same configuration surface as pi: the agent dir
(`settings.json` — default model/provider/thinking level, default tools,
retry, shell, image, queue-mode, proxy and timeout settings; `auth.json`
API-key credentials with `!command`/`$VAR` indirection; `models.json` custom
providers and overlays), the project trust store (untrusted project settings
are never read; `--approve`/`--no-approve` override), and the legacy-layout
warning for pi's old `~/.pi` paths. Resource loading is pi-compatible:
project context files (`AGENTS.override.md`/`AGENTS.md`/`CLAUDE.md`
discovery up the tree with git-worktree shadowing),
`SYSTEM.md`/`APPEND_SYSTEM.md` plus the
`--system-prompt`/`--append-system-prompt` flags, skills expanding
`/skill:name` and prompt templates expanding `/name args` — everything
gated by project trust, stricter than pi in one place: an untrusted
project yields only the agent-dir context file where pi still reads the
tree. Every resource file is capped at 4 MiB. Not yet implemented
(absent, not stubbed): interactive mode, JSON and RPC modes, extensions,
packages, themes, MCP, OAuth login/refresh (a stored OAuth credential
reads as unconfigured), slash commands other than template/skill
expansion, HTML export.

## Repository layout

```text
apps/desktop/       Tauri 2 shell — React frontend, ovo-desktop bin crate in src-tauri/
packages/ovo/       @qntx/ovo TypeScript SDK
crates/             ovo-ai, ovo-agent, ovo-session, ovo-tools, ovo-harness, ovo-cli, ovo-testkit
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
