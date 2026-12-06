# Security Policy

## Supported versions

| Version | Supported |
| ------- | --------- |
| 0.10.x  | Yes       |
| < 0.10  | No        |

## Reporting a vulnerability

Report security issues privately via GitHub Security Advisories on
[qntx/bot](https://github.com/qntx/bot/security/advisories/new), or email
`security@qntx.org` if that channel is unavailable.

Please include:

- Affected version and platform (macOS/Linux/Windows, Tauri shell or SDK)
- Minimal reproduction
- Impact assessment

Do not open public issues for unfixed vulnerabilities.

## Threat model (summary)

What exists today is the `ovo-ai` crate (a client library talking to model
providers), `ovo-testkit`, the `@qntx/ovo` TypeScript SDK, and a minimal
Tauri 2 desktop shell. There is no agent harness yet: nothing executes
model-generated instructions, spawns processes on a model's behalf, or
exposes an RPC server.

### ovo-ai

The crate handles provider credentials and untrusted provider responses:

- **Provider API keys** come from the process environment (injected through
  a `ProcessEnv`/config struct, never read behind the caller's back) or the
  per-user `auth.json`. Writes go through a 0600 temp file and atomic rename
  inside a 0700 directory on unix. API keys and OAuth tokens are
  `SecretString`s whose `Debug` output is redacted.
- **`!command` auth config values** execute a user-configured command through
  the host shell (`sh -c`/`cmd /C`) with a 10 s timeout; the shell runs in
  its own process group and is killed on timeout. This is a local-config
  feature: the command comes from the user's own auth configuration, not
  from the network.
- **Proxy env handling** (`HTTP_PROXY`/`HTTPS_PROXY`/`NO_PROXY`) is parsed,
  not passed to a shell; SOCKS and PAC URLs are rejected.
- **Untrusted provider responses**: SSE streams cap one pending line and one
  event at 16 MiB each (a malicious or broken provider cannot grow memory
  without bound), error-response bodies are read with a 64 KiB byte cap and
  rendered truncated, and provider JSON is parsed through `ovo_ai::json`
  (tool-call arguments with upstream's partial-JSON repair rules).

### Desktop shell

The Tauri shell exposes one typed command (`app_info`, returning the app
name/version) over tauri-specta IPC. The webview CSP is
`default-src 'self'; img-src 'self' asset: data:; style-src 'self' 'unsafe-inline'; connect-src ipc: http://ipc.localhost`,
no remote content is loaded, and the only granted capability is
`core:default` — the frontend has no filesystem, shell, or network access
beyond the typed commands.

Treat all data returned from provider APIs as untrusted.
