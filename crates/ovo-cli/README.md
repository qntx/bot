# ovo-cli

`ovo` — the print-mode coding-agent binary.

`ovo` runs one non-interactive agent session per invocation: it reads a
prompt from the command line, piped stdin, and `@file` arguments, drives
the configured model with the read/bash/edit/write tools, prints the
final assistant text on stdout, and exits nonzero when the request fails.
Sessions persist as JSONL under the agent directory and interoperate with
pi's session files.

```sh
ovo --provider anthropic --model claude-sonnet-4-5 -p "Summarize this repo."
```

The agent directory is `OVO_CODING_AGENT_DIR` or `~/.ovo/agent`; pointing it
at `~/.pi/agent` reads and writes pi's sessions. Startup reads the agent
dir's `settings.json` (default model/provider/thinking/tools, retry, shell,
image, queue-mode, proxy and timeout settings), `auth.json` (API-key
credentials, including `!command` and `$VAR` indirection) and `models.json`
(custom providers and overlays over the built-in catalog), resolves project
trust before touching any project file (untrusted project settings are
never read), and warns about pi's legacy `~/.pi` layout without migrating
it. Resource loading (AGENTS.md, SYSTEM.md, skills, prompt templates),
compaction, extensions and OAuth login/refresh are not implemented yet.

Security note: a key passed with `--api-key` is visible in `ps` output;
prefer the provider's environment variable.
