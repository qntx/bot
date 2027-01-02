// Ported from earendil-works/pi packages/coding-agent/src/cli/args.ts (MIT).
//! `--help` output — upstream's layout reduced to the supported slice.

use ovo_config::{APP_NAME, ENV_AGENT_DIR, ENV_SESSION_DIR};

/// The full `--help` text, including winning extension CLI flags when present.
#[must_use]
pub(crate) fn help_text(extension_flags: &[ovo_ext::Contribution<ovo_ext::Flag>]) -> String {
    let extension_flags_text = if extension_flags.is_empty() {
        String::new()
    } else {
        let mut section = String::from("\nExtension CLI Flags:\n");
        for flag in extension_flags {
            let value = match flag.value.kind {
                ovo_ext::FlagKind::String(_) => " <value>",
                ovo_ext::FlagKind::Boolean(_) => "",
            };
            let label = format!("  --{}{value}", flag.name);
            let pad = 30usize.saturating_sub(label.len()).max(1);
            let default_desc = format!("Registered by {}", flag.owner);
            let description = flag.value.description.as_deref().unwrap_or(&default_desc);
            section.push_str(&label);
            for _ in 0..pad {
                section.push(' ');
            }
            section.push_str(description);
            section.push('\n');
        }
        section
    };
    format!(
        "{APP_NAME} - AI coding assistant with read, bash, edit, write tools\n\
         \n\
         Usage:\n\
         \x20 {APP_NAME} [options] [--] [@files...] [messages...]\n\
         \n\
         Options:\n\
         \x20 --provider <name>              Provider to search for --model (requires --model)\n\
         \x20 --model <pattern>              Model pattern or ID (supports \"provider/id\" and optional \":<thinking>\")\n\
         \x20 --api-key <key>                API key (defaults to env vars)\n\
         \x20 --system-prompt <text>         System prompt (default: coding assistant prompt)\n\
         \x20 --append-system-prompt <text>  Append text or file contents to the system prompt (can be used multiple times)\n\
         \x20 --mode <mode>                  Output mode: text (default), json, or rpc\n\
         \x20 --print, -p                    Non-interactive mode: process prompt and exit\n\
         \x20 --continue, -c                 Continue the most recent session for the current directory\n\
         \x20 --session <path|id>            Open a session by file path or full/partial ID\n\
         \x20 --session-id <id>              Select an exact project-local session ID (creates it when absent)\n\
         \x20 --fork <path|id>               Fork a local or cross-project v3 session into the current project\n\
         \x20 --name, -n <text>              Set the session display name\n\
         \x20 --session-dir <dir>            Directory for session storage and lookup (overrides {ENV_SESSION_DIR} and the sessionDir setting)\n\
         \x20 --agent-dir <dir>              Config directory for settings, auth, and resources (overrides {ENV_AGENT_DIR})\n\
         \x20 --no-session                   Don't save session (ephemeral)\n\
         \x20 --models <patterns>            Comma-separated model patterns for the model scope\n\
         \x20                                Supports globs (anthropic/*, *sonnet*) and fuzzy matching\n\
         \x20 --list-models [search]         List available models (with optional fuzzy search)\n\
         \x20 --no-tools, -nt                Disable all tools\n\
         \x20 --no-builtin-tools, -nbt       Disable built-in tools while keeping extension tools active\n\
         \x20 --tools, -t <tools>            Comma-separated allowlist of tool names or patterns (*) to enable\n\
         \x20                                Only +name/-name entries add to or remove from the defaults\n\
         \x20 --exclude-tools, -xt <tools>   Comma-separated denylist of tool names or patterns (*) to disable\n\
         \x20 --thinking <level>             Set thinking level: off, minimal, low, medium, high, xhigh, max\n\
         \x20 --skill <path>                 Load a skill file or directory (can be used multiple times)\n\
         \x20 --no-skills, -ns               Disable skills discovery and loading\n\
         \x20 --prompt-template <path>       Load a prompt template file or directory (can be used multiple times)\n\
         \x20 --no-prompt-templates, -np     Disable prompt template discovery and loading\n\
         \x20 --no-context-files, -nc        Disable AGENTS.md and CLAUDE.md discovery and loading\n\
         \x20 --approve, -a                  Trust project-local files for this run\n\
         \x20 --no-approve, -na              Ignore project-local files for this run\n\
         \x20 --offline                      Skip the RPC startup model-catalog refresh\n\
         \x20 --export <file> [output]       Export a session file to standalone offline HTML\n\
         \x20 --                             End option parsing; treat remaining arguments as messages/files\n\
         \x20 --help, -h                     Show this help\n\
         \x20 --version, -v                  Show version number\n\
         {extension_flags_text}\
         \n\
         Commands:\n\
         \x20 auth <command>                 Manage provider credentials (login, logout, check, print-api-key, print-bearer-token)\n\
         \x20 sessions list [--all] [--session-dir <dir>]   List sessions (tab-separated: path, modified, count, [cwd,] title)\n\
         \x20 sessions delete <path|id> [--session-dir <dir>]  Move a session to trash (or delete it)\n\
         \x20 update --models                Refresh remote model catalogs and write models-store.json\n\
         \x20 import-pi                      Import a pi agent directory (never overwrites; auth.json,\n\
         \x20                                trust.json, extensions, packages, themes, and project .pi/ are not imported)\n\
         \n\
         JSON mode writes the session header, then every live session event as one JSON object\n\
         per line on stdout; provider errors and aborts stay in that stream. Diagnostics go to\n\
         stderr. RPC mode accepts LF-delimited JSON on stdin and streams events and replies\n\
         on stdout. Use only trusted clients: prompts can run tools and bash runs shell commands.\n\
         Send {{\"type\":\"get_state\"}} to query the session. Close stdin to cancel work and exit.\n\
         RPC ignores positional messages and rejects @file arguments.\n\
         \n\
         Not implemented yet: interactive mode, subcommands (install, remove,\n\
         list, config, mcp), and every other upstream flag; they are rejected when typed.\n\
         \n\
         Environment:\n\
         \x20 {ENV_AGENT_DIR}           Config directory for auth and sessions (default ~/.ovo/agent)\n\
         \x20 {ENV_SESSION_DIR}   Session storage directory override\n\
         \x20 OVO_OFFLINE                    Skip RPC catalog refresh (1, true or yes, case-insensitive)\n\
         \x20 PI_OFFLINE                     Skip RPC catalog refresh whenever set (including empty string)\n\
         \x20 OVO_PACKAGE_DIR                Package directory used in documentation paths\n",
    )
}
