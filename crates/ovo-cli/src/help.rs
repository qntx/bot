//! `--help` output — upstream's layout reduced to the supported slice.

/// The full `--help` text.
#[must_use]
pub(crate) fn help_text() -> String {
    String::from(
        "ovo - AI coding assistant with read, bash, edit, write tools\n\
         \n\
         Usage:\n\
         \x20 ovo [options] [--] [@files...] [messages...]\n\
         \n\
         Options:\n\
         \x20 --provider <name>              Provider to search for --model (requires --model)\n\
         \x20 --model <pattern>              Model pattern or ID (supports \"provider/id\" and optional \":<thinking>\")\n\
         \x20 --api-key <key>                API key (defaults to env vars)\n\
         \x20 --print, -p                    Non-interactive mode: process prompt and exit\n\
         \x20 --continue, -c                 Continue the most recent session for the current directory\n\
         \x20 --session <path|id>            Open a session by file path or full/partial ID\n\
         \x20 --session-dir <dir>            Directory for session storage and lookup (overrides OVO_CODING_AGENT_SESSION_DIR)\n\
         \x20 --no-session                   Don't save session (ephemeral)\n\
         \x20 --no-tools, -nt                Disable all tools\n\
         \x20 --tools, -t <tools>            Comma-separated allowlist of tool names or patterns (*) to enable\n\
         \x20                                Only +name/-name entries add to or remove from the defaults\n\
         \x20 --thinking <level>             Set thinking level: off, minimal, low, medium, high, xhigh, max\n\
         \x20 --                             End option parsing; treat remaining arguments as messages/files\n\
         \x20 --help, -h                     Show this help\n\
         \x20 --version, -v                  Show version number\n\
         \n\
         Not implemented yet: interactive mode, subcommands (install, remove, update, list,\n\
         config, auth, mcp), and every other upstream flag; they are rejected when typed.\n\
         \n\
         Environment:\n\
         \x20 OVO_CODING_AGENT_DIR           Config directory for auth and sessions (default ~/.ovo/agent)\n\
         \x20 OVO_CODING_AGENT_SESSION_DIR   Session storage directory override\n\
         \x20 OVO_PACKAGE_DIR                Package directory used in documentation paths\n",
    )
}
