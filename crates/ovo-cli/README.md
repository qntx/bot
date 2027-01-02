# ovo-cli

`ovo` — the non-interactive coding-agent binary.

`ovo` runs one non-interactive agent session per invocation: it reads a
prompt from the command line, piped stdin, and `@file` arguments, drives
the configured model with the read/bash/edit/write tools, prints the
final assistant text on stdout, and exits nonzero when the request fails.
With `--mode json` it instead writes the session header and live runtime
events as strict LF-delimited JSON on stdout; diagnostics stay on stderr,
in-band assistant errors remain JSON events, and every prompt drains before
the next one starts. Sessions persist as JSONL under the agent directory
and interoperate with pi's session files.

`--mode rpc` accepts LF-delimited JSON on stdin. Send `{"type":"get_state"}`
with an optional string `id` to query the local session without a model request.
Read responses on stdout and close stdin to finish. RPC ignores positional
messages and rejects `@file`.

```sh
ovo --provider anthropic --model claude-sonnet-4-5 -p "Summarize this repo."
```

The agent directory is `OVO_CODING_AGENT_DIR` or `~/.ovo/agent`; pointing it
at `~/.pi/agent` reads and writes pi's sessions. Startup reads the agent
dir's `settings.json` (default model/provider/thinking/tools, retry, shell,
image, queue-mode, proxy and timeout settings), `auth.json` (API-key and OAuth
credentials, including `!command` and `$VAR` indirection) and `models.json`
(custom providers and overlays over the built-in catalog), resolves project
trust before touching any project file (untrusted project settings are
never read), and warns about pi's legacy `~/.pi` layout without migrating
it. Resource loading is implemented: project context files
(`AGENTS.override.md`/`AGENTS.md`/`CLAUDE.md` up the tree with worktree
shadowing), `SYSTEM.md`/`APPEND_SYSTEM.md` and the
`--system-prompt`/`--append-system-prompt` flags, skills (`/skill:name`)
and prompt templates (`/name args`), all trust-gated (stricter than pi:
an untrusted project yields only the agent-dir context file) with a
4 MiB per-file cap. Compaction is implemented (automatic threshold
compaction and one overflow/truncation compact-and-retry).
`--session-id <id>` opens or creates an exact project-local session id.
`--fork <path|id>` forks a local or cross-project v3 session into the current
project. `--name`/`-n <text>` normalizes whitespace and records the initial
session name. `--no-builtin-tools`/`-nbt` disables the built-in tools while
keeping contributed extension tools active (`--no-tools` disables all tools).
Linked Rust extensions register tools, commands, hooks, UI handlers, and CLI
flags (shown by `--help` without running `session_start`); external dynamic
extensions, packages, themes, and interactive mode are not implemented yet.

Manage credentials and remote model catalogs with `ovo auth` and
`ovo update --models`:

```sh
ovo auth login anthropic
ovo auth check --provider anthropic --no-refresh
ovo update --models
```

`ovo sessions list [--all]` prints the sessions of the current directory
(or of every project) one per line, tab-separated; `ovo sessions delete
<path|id>` moves one to the trash (or deletes it). `ovo --export <file>
[output]` exports a session JSONL file to a self-contained offline HTML
viewer without starting a session, printing `Exported to: <path>` once on
stdout. `ovo import-pi` copies
pi's settings (legacy keys migrated), `models.json`, prompts, skills and
sessions from `~/.pi/agent` (or `PI_CODING_AGENT_DIR`) into ovo's agent
directory, never overwriting a file; `auth.json` is not copied.

Security note: `ovo auth print-api-key`, `ovo auth print-bearer-token`, and
`ovo auth check --credentials` deliberately write resolved secrets to stdout.
A key passed with `--api-key` is visible in `ps` output; prefer
`ovo auth login` or the provider's environment variable.
