// Ported from earendil-works/pi packages/coding-agent/src/cli/agent-dir-arg.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/cli/args.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/agent-dir-arg.test.ts (MIT).
//! `ca/cli/args.ts parseArgs` — the hand-written argument parser.
//!
//! A structural port of upstream `parseArgs` (L114-L321) restricted to the
//! print-mode slice: flags upstream knows but ovo does not implement are
//! rejected with `<flag> is not supported by ovo yet` after consuming the
//! value upstream's parser would consume; unknown long options — upstream's
//! extension flags — are rejected as typed except for inline API keys.
//! Bare long options consume a following value token like upstream.
//! `/// parity: JSON-MODE` covers the mode values this parser admits.

use ovo_ai::types::model::ModelThinkingLevel;
use secrecy::SecretString;

/// Diagnostic severity, upstream `type: "warning" | "error"`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DiagnosticKind {
    /// `warning`.
    Warning,
    /// `error`.
    Error,
}

/// One parser diagnostic.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Diagnostic {
    /// Severity.
    pub kind: DiagnosticKind,
    /// Message text without the `Error: ` / `Warning: ` prefix.
    pub message: String,
}

/// `--mode` values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Mode {
    /// Text print output.
    Text,
    /// JSON session-event output.
    Json,
    /// RPC command loop.
    Rpc,
}

impl Mode {
    /// Upstream's wire value.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Json => "json",
            Self::Rpc => "rpc",
        }
    }
}

/// `--list-models` modes: bare lists everything, a query filters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ListModels {
    /// `--list-models` without a search term.
    Bare,
    /// `--list-models <query>` — fuzzy search.
    Query(String),
}

/// The parsed command line, print-mode slice.
#[expect(
    clippy::struct_excessive_bools,
    reason = "the flat flag set mirrors upstream's parse result one field per flag"
)]
#[expect(
    clippy::struct_field_names,
    reason = "the field names mirror upstream's Args (fileArgs, messages, diagnostics)"
)]
#[derive(Clone, Debug, Default)]
pub(crate) struct Args {
    /// `--print` / `-p`.
    pub print: bool,
    /// `--mode`; the last valid value wins.
    pub mode: Option<Mode>,
    /// Positional messages, in order.
    pub messages: Vec<String>,
    /// `@file` arguments without the `@`.
    pub file_args: Vec<String>,
    /// `--provider`.
    pub provider: Option<String>,
    /// `--model`.
    pub model: Option<String>,
    /// `--api-key`.
    pub api_key: Option<SecretString>,
    /// `--thinking`.
    pub thinking: Option<ModelThinkingLevel>,
    /// `--tools` / `-t`.
    pub tools: Option<Vec<String>>,
    /// `--no-tools` / `-nt`.
    pub no_tools: bool,
    /// `--no-builtin-tools` / `-nbt`.
    pub no_builtin_tools: bool,
    /// `--continue` / `-c`.
    pub continue_: bool,
    /// `--session`.
    pub session: Option<String>,
    /// `--session-id`.
    pub session_id: Option<String>,
    /// `--fork`.
    pub fork: Option<String>,
    /// `--name` / `-n`.
    pub name: Option<String>,
    /// `--no-session`.
    pub no_session: bool,
    /// `--session-dir`.
    pub session_dir: Option<String>,
    /// `--models` — comma-separated scope patterns.
    pub models_patterns: Option<Vec<String>>,
    /// `--list-models` — `Some(None)` without a search, `Some(Some(_))` with.
    pub list_models: Option<ListModels>,
    /// `--exclude-tools` / `-xt`.
    pub exclude_tools: Option<Vec<String>>,
    /// `--system-prompt` — replaces the preamble; `Some("")` disables.
    pub system_prompt: Option<String>,
    /// `--append-system-prompt`, repeatable.
    pub append_system_prompt: Vec<String>,
    /// `--skill` paths, repeatable.
    pub skill_paths: Vec<String>,
    /// `--no-skills` / `-ns`.
    pub no_skills: bool,
    /// `--prompt-template` paths, repeatable.
    pub prompt_template_paths: Vec<String>,
    /// `--no-prompt-templates` / `-np`.
    pub no_prompt_templates: bool,
    /// `--no-context-files` / `-nc`.
    pub no_context_files: bool,
    /// `--offline` skips the background RPC catalog refresh.
    pub offline: bool,
    /// `--export <input> [output]`.
    pub export: Option<String>,
    /// `--approve` / `--no-approve` — the project-trust override.
    pub project_trust_override: Option<bool>,
    /// `--version` / `-v`.
    pub version: bool,
    /// `--help` / `-h`.
    pub help: bool,
    /// Unrecognized long options queued for resolution against extension flags.
    pub unknown_flags: Vec<ovo_ext::PendingFlag>,
    /// Collected diagnostics, in order.
    pub diagnostics: Vec<Diagnostic>,
}

const BUILTIN_LONG_FLAGS: [&str; 42] = [
    "help",
    "version",
    "continue",
    "no-session",
    "no-tools",
    "provider",
    "model",
    "api-key",
    "session",
    "session-dir",
    "agent-dir",
    "thinking",
    "tools",
    "models",
    "exclude-tools",
    "system-prompt",
    "append-system-prompt",
    "skill",
    "prompt-template",
    "mode",
    "print",
    "session-id",
    "fork",
    "name",
    "extension",
    "theme",
    "export",
    "use-theme",
    "tui-mode",
    "list-models",
    "no-skills",
    "no-prompt-templates",
    "no-context-files",
    "resume",
    "no-builtin-tools",
    "no-extensions",
    "no-mcp",
    "no-themes",
    "verbose",
    "offline",
    "approve",
    "no-approve",
];

const VALID_THINKING_LEVELS: [&str; 7] =
    ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

const SUBCOMMANDS: [&str; 6] = ["install", "remove", "uninstall", "list", "config", "auth"];

fn thinking_level(level: &str) -> Option<ModelThinkingLevel> {
    match level {
        "off" => Some(ModelThinkingLevel::Off),
        "minimal" => Some(ModelThinkingLevel::Minimal),
        "low" => Some(ModelThinkingLevel::Low),
        "medium" => Some(ModelThinkingLevel::Medium),
        "high" => Some(ModelThinkingLevel::High),
        "xhigh" => Some(ModelThinkingLevel::Xhigh),
        "max" => Some(ModelThinkingLevel::Max),
        _ => None,
    }
}

fn split_list(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Whether the token can serve as a consumed value (anything, like upstream:
/// `arg && i + 1 < args.length` consumes even a `-`-prefixed token).
fn unsupported(result: &mut Args, flag: &str) {
    let suffix = if flag == "--resume" || flag == "-r" {
        " (use --session <path|id>)"
    } else {
        ""
    };
    result.diagnostics.push(Diagnostic {
        kind: DiagnosticKind::Error,
        message: format!("{flag} is not supported by ovo yet{suffix}"),
    });
}

/// Assign one value-taking supported flag, collecting the upstream
/// warning/error diagnostics where the value is invalid.
fn assign_value_flag(result: &mut Args, arg: &str, value: &str) {
    match arg {
        "--provider" => result.provider = Some(value.to_owned()),
        "--model" => result.model = Some(value.to_owned()),
        "--api-key" => result.api_key = Some(SecretString::from(value.to_owned())),
        "--session" => result.session = Some(value.to_owned()),
        "--session-id" => result.session_id = Some(value.to_owned()),
        "--fork" => result.fork = Some(value.to_owned()),
        "--name" | "-n" => result.name = Some(value.to_owned()),
        "--session-dir" => result.session_dir = Some(value.to_owned()),
        "--thinking" => {
            if let Some(level) = thinking_level(value) {
                result.thinking = Some(level);
            } else {
                result.diagnostics.push(Diagnostic {
                    kind: DiagnosticKind::Warning,
                    message: format!(
                        "Invalid thinking level \"{value}\". Valid values: {}",
                        VALID_THINKING_LEVELS.join(", ")
                    ),
                });
            }
        }
        "--system-prompt" => result.system_prompt = Some(value.to_owned()),
        "--append-system-prompt" => result.append_system_prompt.push(value.to_owned()),
        "--skill" => result.skill_paths.push(value.to_owned()),
        "--prompt-template" => result.prompt_template_paths.push(value.to_owned()),
        "--export" => result.export = Some(value.to_owned()),
        "--models" => result.models_patterns = Some(split_list(value)),
        "--exclude-tools" | "-xt" => result.exclude_tools = Some(split_list(value)),
        _ => {
            let tools = split_list(value);
            if let Some(error) = ovo_config::settings::tool_list_error(&tools) {
                result.diagnostics.push(Diagnostic {
                    kind: DiagnosticKind::Error,
                    message: format!("{arg}: {error}"),
                });
            } else {
                result.tools = Some(tools);
            }
        }
    }
}

/// The argv without `--agent-dir <dir>`, and the directory it named
/// (cli/agent-dir-arg.ts: last wins, `--` stops the scan).
pub(crate) enum AgentDirArg {
    /// Extraction succeeded; the value is the raw text (expansion happens
    /// through `AgentDir` resolution).
    Ok {
        /// Remaining arguments.
        args: Vec<String>,
        /// The last `--agent-dir` value, when present.
        agent_dir: Option<String>,
    },
    /// Invalid or missing directory argument.
    Error(String),
}

/// Take `--agent-dir <dir>` out of argv before parsing (upstream applies it
/// before anything reads the agent directory).
#[must_use]
pub(crate) fn take_agent_dir_arg(args: &[String]) -> AgentDirArg {
    let mut rest = Vec::with_capacity(args.len());
    let mut agent_dir = None;
    let mut index = 0;
    while let Some(arg) = args.get(index) {
        if arg == "--" {
            rest.extend(args.get(index..).unwrap_or(&[]).iter().cloned());
            return AgentDirArg::Ok {
                args: rest,
                agent_dir,
            };
        }
        if arg != "--agent-dir" {
            rest.push(arg.clone());
            index += 1;
            continue;
        }
        index += 1;
        match flag_value(arg, args.get(index)) {
            Ok(value) => agent_dir = Some(value.to_owned()),
            Err(message) => return AgentDirArg::Error(message),
        }
        index += 1;
    }
    AgentDirArg::Ok {
        args: rest,
        agent_dir,
    }
}

/// Parse the process arguments (without argv\[0\]).
#[must_use]
pub(crate) fn parse_args(args: &[String]) -> Args {
    let mut result = Args::default();
    let mut index = 0;
    let mut seen_positional = false;
    while index < args.len() {
        match parse_one(&mut result, args, index, &mut seen_positional) {
            Step::Next(consumed) => index += consumed,
            Step::Done => break,
        }
    }
    result
}

enum Step {
    Next(usize),
    Done,
}

fn parse_one(result: &mut Args, args: &[String], index: usize, seen_positional: &mut bool) -> Step {
    let Some(arg) = args.get(index) else {
        return Step::Done;
    };
    let next = args.get(index + 1);
    let mut consumed = 1;
    match arg.as_str() {
        "--" => {
            for positional in args.get(index + 1..).unwrap_or(&[]) {
                if let Some(file) = positional.strip_prefix('@') {
                    result.file_args.push(file.to_owned());
                } else {
                    result.messages.push(positional.clone());
                }
            }
            return Step::Done;
        }
        "--help" | "-h" => result.help = true,
        "--version" | "-v" => result.version = true,
        "--continue" | "-c" => result.continue_ = true,
        "--no-session" => result.no_session = true,
        "--no-tools" | "-nt" => result.no_tools = true,
        "--provider"
        | "--model"
        | "--api-key"
        | "--session"
        | "--session-id"
        | "--fork"
        | "--name"
        | "-n"
        | "--session-dir"
        | "--thinking"
        | "--tools"
        | "-t"
        | "--models"
        | "--exclude-tools"
        | "-xt"
        | "--system-prompt"
        | "--append-system-prompt"
        | "--skill"
        | "--prompt-template"
        | "--export" => {
            match flag_value(arg, next) {
                Ok(value) => assign_value_flag(result, arg, value),
                Err(message) => result.diagnostics.push(Diagnostic {
                    kind: DiagnosticKind::Error,
                    message,
                }),
            }
            consumed += usize::from(next.is_some());
        }
        "--mode" => {
            let Some(mode) = next.filter(|value| !value.starts_with('-')) else {
                result.diagnostics.push(Diagnostic {
                    kind: DiagnosticKind::Error,
                    message: "--mode requires text, json, or rpc".to_owned(),
                });
                return Step::Next(consumed);
            };
            consumed += 1;
            match mode.as_str() {
                "text" => result.mode = Some(Mode::Text),
                "json" => result.mode = Some(Mode::Json),
                "rpc" => result.mode = Some(Mode::Rpc),
                _ => result.diagnostics.push(Diagnostic {
                    kind: DiagnosticKind::Error,
                    message: format!("Invalid mode \"{mode}\". Valid values: text, json, rpc"),
                }),
            }
        }
        "--print" | "-p" => {
            result.print = true;
            if let Some(value) = next
                && !value.starts_with('@')
                && (!value.starts_with('-') || value.starts_with("---"))
            {
                result.messages.push(value.clone());
                consumed += 1;
            }
        }
        // Flags upstream's parser knows, rejected in this slice; consume
        // the value upstream would consume.
        "--extension" | "-e" | "--theme" => {
            if next.is_some() {
                consumed += 1;
            }
            unsupported(result, arg);
        }
        "--use-theme" | "--tui-mode" => {
            if next.is_some_and(|value| !value.starts_with('-')) {
                consumed += 1;
            }
            unsupported(result, arg);
        }
        "--list-models" => {
            if let Some(value) = next
                && !value.starts_with('-')
                && !value.starts_with('@')
            {
                result.list_models = Some(ListModels::Query(value.clone()));
                consumed += 1;
            } else {
                result.list_models = Some(ListModels::Bare);
            }
        }
        "--no-skills" | "-ns" => result.no_skills = true,
        "--no-prompt-templates" | "-np" => result.no_prompt_templates = true,
        "--no-context-files" | "-nc" => result.no_context_files = true,
        "--no-builtin-tools" | "-nbt" => result.no_builtin_tools = true,
        "--resume" | "-r" | "--no-extensions" | "-ne" | "--no-mcp" | "--no-themes"
        | "--verbose" => {
            unsupported(result, arg);
        }
        "--offline" => result.offline = true,
        "--approve" | "-a" => result.project_trust_override = Some(true),
        "--no-approve" | "-na" => result.project_trust_override = Some(false),
        _ => {
            parse_fallback(result, arg, next, seen_positional, &mut consumed);
        }
    }
    Step::Next(consumed)
}

const INLINE_KEY: &str = "--api-key=";

/// Decode before subcommand dispatch without letting a conversion panic print argv.
pub(crate) fn process_args() -> AgentDirArg {
    let args = std::env::args_os()
        .skip(1)
        .map(|arg| {
            arg.into_string().map_err(|raw| {
                if raw.as_encoded_bytes().starts_with(INLINE_KEY.as_bytes()) {
                    unknown_option(INLINE_KEY)
                } else {
                    "Argument is not valid UTF-8".to_owned()
                }
            })
        })
        .collect::<Result<Vec<_>, _>>();
    args.map_or_else(AgentDirArg::Error, |args| take_agent_dir_arg(&args))
}

/// Value flags normally consume even option-shaped tokens. Never let a
/// misplaced inline key reach another flag's diagnostics or configuration.
pub(crate) fn flag_value<'a>(flag: &str, next: Option<&'a String>) -> Result<&'a str, String> {
    if let Some(value) = next {
        return if value.starts_with(INLINE_KEY) {
            Err(unknown_option(value))
        } else {
            Ok(value)
        };
    }
    let name = match flag {
        "--agent-dir" => return Err("--agent-dir requires a directory".to_owned()),
        "-n" => "--name",
        "-t" => "--tools",
        "-xt" => "--exclude-tools",
        _ => flag,
    };
    Err(format!("{name} requires a value"))
}

/// Omit inline credentials before the diagnostic is stored or displayed.
pub(crate) fn unknown_option(arg: &str) -> String {
    let name = if arg.starts_with(INLINE_KEY) {
        "--api-key"
    } else {
        arg
    };
    format!("Unknown option: {name}")
}

fn parse_fallback(
    result: &mut Args,
    arg: &str,
    next: Option<&String>,
    seen_positional: &mut bool,
    consumed: &mut usize,
) {
    if let Some(file) = arg.strip_prefix('@') {
        result.file_args.push(file.to_owned());
        *seen_positional = true;
    } else if arg.starts_with(INLINE_KEY) {
        result.diagnostics.push(Diagnostic {
            kind: DiagnosticKind::Error,
            message: unknown_option(arg),
        });
    } else if let Some(long) = arg.strip_prefix("--") {
        parse_long_fallback(result, arg, long, next, consumed);
    } else if arg.starts_with('-') {
        result.diagnostics.push(Diagnostic {
            kind: DiagnosticKind::Error,
            message: unknown_option(arg),
        });
    } else if !*seen_positional && SUBCOMMANDS.contains(&arg) {
        unsupported(result, arg);
        *seen_positional = true;
    } else {
        result.messages.push(arg.to_owned());
        *seen_positional = true;
    }
}

fn parse_long_fallback(
    result: &mut Args,
    arg: &str,
    long: &str,
    next: Option<&String>,
    consumed: &mut usize,
) {
    if let Some((name, value)) = long.split_once('=') {
        if name.is_empty() || BUILTIN_LONG_FLAGS.contains(&name) {
            result.diagnostics.push(Diagnostic {
                kind: DiagnosticKind::Error,
                message: unknown_option(arg),
            });
        } else {
            result.unknown_flags.push(ovo_ext::PendingFlag {
                name: name.to_owned(),
                value: ovo_ext::PendingFlagValue::Value(value.to_owned()),
            });
        }
        return;
    }
    if long.is_empty() {
        result.diagnostics.push(Diagnostic {
            kind: DiagnosticKind::Error,
            message: unknown_option(arg),
        });
        return;
    }
    let value = next
        .filter(|value| !value.starts_with('-') && !value.starts_with('@'))
        .map_or(ovo_ext::PendingFlagValue::Present, |token| {
            *consumed += 1;
            ovo_ext::PendingFlagValue::Value(token.clone())
        });
    result.unknown_flags.push(ovo_ext::PendingFlag {
        name: long.to_owned(),
        value,
    });
}

#[cfg(test)]
#[expect(
    clippy::shadow_unrelated,
    reason = "independent parser assertions reuse the binding name across cases"
)]
#[expect(clippy::panic, reason = "test assertions fail by panicking")]
#[allow(
    clippy::indexing_slicing,
    reason = "vector replay helpers index fixed shapes; the lint fires only with the test-faux feature"
)]
mod tests {
    use super::*;

    fn parse(argv: &[&str]) -> Args {
        parse_args(&argv.iter().map(ToString::to_string).collect::<Vec<_>>())
    }

    #[test]
    fn print_consumes_message_by_upstream_rules() {
        let parsed = parse(&["-p", "hello"]);
        assert!(parsed.print);
        assert_eq!(parsed.messages, ["hello"]);
        let parsed = parse(&["-p", "@a.txt", "go"]);
        assert_eq!(parsed.file_args, ["a.txt"]);
        assert_eq!(parsed.messages, ["go"]);
        let parsed = parse(&["-p", "---x"]);
        assert_eq!(parsed.messages, ["---x"]);
        let parsed = parse(&["-p", "--model", "m"]);
        assert_eq!(parsed.messages, Vec::<String>::new());
        assert_eq!(parsed.model.as_deref(), Some("m"));
    }

    #[test]
    fn end_of_options_keeps_file_args() {
        let parsed = parse(&["--", "@notes.md", "-p"]);
        assert_eq!(parsed.file_args, ["notes.md"]);
        assert_eq!(parsed.messages, ["-p"]);
        assert!(!parsed.print);
    }

    fn take(argv: &[&str]) -> AgentDirArg {
        take_agent_dir_arg(&argv.iter().map(ToString::to_string).collect::<Vec<_>>())
    }

    #[test]
    fn agent_dir_arg_returns_arguments_unchanged_without_the_flag() {
        // Upstream agent-dir-arg.test.ts `applyAgentDirArg`: "returns the
        // arguments unchanged and leaves the variable alone without
        // --agent-dir".
        let AgentDirArg::Ok { args, agent_dir } = take(&["--session", "abc"]) else {
            panic!("expected ok");
        };
        assert_eq!(args, ["--session", "abc"]);
        assert_eq!(agent_dir, None);
    }

    #[test]
    fn agent_dir_arg_takes_the_flag_out_in_any_position() {
        // Upstream: "takes the flag out in any position, so subcommands
        // still come first".
        let AgentDirArg::Ok { args, agent_dir } =
            take(&["--agent-dir", "/tmp/agent", "install", "npm:foo"])
        else {
            panic!("expected ok");
        };
        assert_eq!(args, ["install", "npm:foo"]);
        assert_eq!(agent_dir.as_deref(), Some("/tmp/agent"));
        let AgentDirArg::Ok { args, agent_dir } =
            take(&["--session", "abc", "--agent-dir", "/tmp/agent"])
        else {
            panic!("expected ok");
        };
        assert_eq!(args, ["--session", "abc"]);
        assert_eq!(agent_dir.as_deref(), Some("/tmp/agent"));
    }

    #[test]
    fn agent_dir_arg_last_wins() {
        // Upstream: "sets the variable to the last --agent-dir".
        let AgentDirArg::Ok { agent_dir, .. } = take(&["--agent-dir", "/a", "--agent-dir", "/b"])
        else {
            panic!("expected ok");
        };
        assert_eq!(agent_dir.as_deref(), Some("/b"));
    }

    #[test]
    fn agent_dir_arg_leaves_arguments_after_end_of_options() {
        // Upstream: "leaves arguments after -- as messages".
        let AgentDirArg::Ok { args, agent_dir } = take(&["-p", "--", "--agent-dir", "/a"]) else {
            panic!("expected ok");
        };
        assert_eq!(args, ["-p", "--", "--agent-dir", "/a"]);
        assert_eq!(agent_dir, None);
    }

    #[test]
    fn agent_dir_arg_reports_a_missing_directory() {
        // Upstream: "reports a missing directory".
        assert!(
            matches!(take(&["--agent-dir"]), AgentDirArg::Error(message) if message == "--agent-dir requires a directory")
        );
    }

    #[test]
    fn missing_value_is_a_typed_error() {
        let parsed = parse(&["--model"]);
        assert_eq!(
            parsed.diagnostics,
            [Diagnostic {
                kind: DiagnosticKind::Error,
                message: "--model requires a value".to_owned(),
            }]
        );
    }

    #[test]
    fn invalid_key_option_is_absent_from_debug() {
        for length in 0..=16 {
            let marker = format!("marker{}end", "=".repeat(length));
            let parsed = parse(&[&format!("--api-key={marker}")]);
            assert!(!format!("{parsed:?}").contains(&marker));
        }
    }

    #[test]
    fn equals_form_is_unknown_as_typed() {
        let parsed = parse(&["--model=gpt-x", "-p", "q"]);
        assert!(
            parsed
                .diagnostics
                .iter()
                .any(|d| d.message == "Unknown option: --model=gpt-x")
        );
    }

    #[test]
    fn mode_parsing_follows_upstream() {
        let parsed = parse(&["--mode", "json", "-p", "q"]);
        assert_eq!(parsed.mode, Some(Mode::Json));
        assert_eq!(parsed.diagnostics, Vec::new());
        assert_eq!(parsed.messages, ["q"]);
        assert!(parsed.print);

        let parsed = parse(&["--mode", "json", "--mode", "text", "-p", "q"]);
        assert_eq!(parsed.mode, Some(Mode::Text));

        let parsed = parse(&["--mode"]);
        assert_eq!(parsed.mode, None);
        assert_eq!(
            parsed.diagnostics,
            [Diagnostic {
                kind: DiagnosticKind::Error,
                message: "--mode requires text, json, or rpc".to_owned(),
            }]
        );

        let parsed = parse(&["--mode", "-p", "q"]);
        assert_eq!(parsed.mode, None);
        assert!(parsed.print);
        assert_eq!(parsed.messages, ["q"]);
        assert_eq!(parsed.diagnostics.len(), 1);

        let parsed = parse(&["--mode", "json", "--mode", "yaml"]);
        assert_eq!(parsed.mode, Some(Mode::Json));

        let parsed = parse(&["--mode", "yaml", "-p", "q"]);
        assert_eq!(parsed.mode, None);
        assert_eq!(
            parsed.diagnostics,
            [Diagnostic {
                kind: DiagnosticKind::Error,
                message: "Invalid mode \"yaml\". Valid values: text, json, rpc".to_owned(),
            }]
        );
    }

    #[test]
    fn unsupported_flags_consume_values() {
        let parsed = parse(&["-r"]);
        assert!(
            parsed
                .diagnostics
                .iter()
                .any(|d| d.message == "-r is not supported by ovo yet (use --session <path|id>)")
        );
    }

    #[test]
    fn unknown_long_consumes_a_value_token() {
        let parsed = parse(&["--plan", "fast", "-p", "q"]);
        assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
        assert_eq!(
            parsed.unknown_flags,
            [ovo_ext::PendingFlag {
                name: "plan".to_owned(),
                value: ovo_ext::PendingFlagValue::Value("fast".to_owned()),
            }]
        );
        assert_eq!(parsed.messages, ["q"]);
    }

    #[test]
    fn subcommand_is_rejected() {
        let parsed = parse(&["install", "x"]);
        assert!(
            parsed
                .diagnostics
                .iter()
                .any(|d| d.message == "install is not supported by ovo yet")
        );
    }

    /// parity: HARNESS-ARGS
    #[cfg(feature = "test-faux")]
    #[test]
    fn args_vectors() {
        for case in ovo_testkit::support::vector_cases("vectors/harness/args.json") {
            let name = case["name"].as_str().expect("name");
            let argv: Vec<String> = case["input"]["argv"]
                .as_array()
                .expect("argv")
                .iter()
                .map(|arg| arg.as_str().expect("arg").to_owned())
                .collect();
            let expected = &case["expected"];
            let parsed = parse_args(&argv);
            let strict = matches!(
                name,
                "unknown-long-option-with-value" | "unknown-long-option-boolean"
            ) || (expected["unknownFlags"]
                .as_array()
                .expect("unknownFlags")
                .is_empty()
                && !expected["resume"].as_bool().unwrap_or(false)
                && !expected["noExtensions"].as_bool().unwrap_or(false));
            assert_supported_fields(name, &parsed, expected);
            if matches!(
                name,
                "unknown-long-option-with-value" | "unknown-long-option-boolean"
            ) {
                let actual: Vec<serde_json::Value> = parsed
                    .unknown_flags
                    .iter()
                    .map(|flag| match &flag.value {
                        ovo_ext::PendingFlagValue::Present => serde_json::json!([flag.name, true]),
                        ovo_ext::PendingFlagValue::Value(v) => serde_json::json!([flag.name, v]),
                    })
                    .collect();
                assert_eq!(
                    serde_json::Value::Array(actual),
                    expected["unknownFlags"],
                    "{name}"
                );
            }
            // `missing-value-error`: upstream's parser falls through to its
            // unknown-flag branch when `--models`/`-xt` end the argv; ovo
            // deliberately errors `<flag> requires a value` instead.
            if let Some(flag) = missing_value_flag(name) {
                assert_missing_value_error(name, flag, &parsed);
                continue;
            }
            if strict {
                assert_diagnostics(name, &parsed, expected);
            } else {
                assert_rejection(name, &argv, &parsed);
            }
        }
    }

    /// `missing-value-error` cases name their flag; anything else is none.
    #[cfg(feature = "test-faux")]
    fn missing_value_flag(name: &str) -> Option<&'static str> {
        match name {
            "models-missing-value" => Some("--models"),
            "exclude-tools-missing-value" => Some("--exclude-tools"),
            "system-prompt-missing-value" => Some("--system-prompt"),
            _ => None,
        }
    }

    /// `missing-value-error`: upstream's parser falls through to its
    /// unknown-flag branch when `--models`/`-xt` end the argv; ovo
    /// deliberately errors `<flag> requires a value` instead.
    #[cfg(feature = "test-faux")]
    fn assert_missing_value_error(name: &str, flag: &str, parsed: &Args) {
        assert!(
            parsed
                .diagnostics
                .iter()
                .any(|d| d.kind == DiagnosticKind::Error
                    && d.message == format!("{flag} requires a value")),
            "{name}: {:?}",
            parsed.diagnostics
        );
    }

    /// The supported fields (and the diagnostics, for rejection cases) match
    /// upstream whether the case is strict or not.
    #[cfg(feature = "test-faux")]
    fn assert_supported_fields(name: &str, parsed: &Args, expected: &serde_json::Value) {
        assert_eq!(
            parsed.print,
            expected["print"].as_bool().unwrap_or(false),
            "{name}"
        );
        assert_eq!(
            parsed.mode.map(Mode::as_str),
            expected["mode"].as_str(),
            "{name}"
        );
        assert_list_fields(name, parsed, expected);
        assert_eq!(
            parsed.provider.as_deref(),
            expected["provider"].as_str(),
            "{name}"
        );
        assert_eq!(
            parsed.model.as_deref(),
            expected["model"].as_str(),
            "{name}"
        );
        assert_eq!(
            parsed.api_key.as_ref().map(|key| {
                use secrecy::ExposeSecret;
                key.expose_secret()
            }),
            expected["apiKey"].as_str(),
            "{name}"
        );
        assert_eq!(
            parsed.thinking.map(|t| serde_json::to_value(t)
                .expect("level")
                .as_str()
                .expect("s")
                .to_owned()),
            expected["thinking"].as_str().map(str::to_owned),
            "{name}"
        );
        assert_eq!(
            parsed.no_tools,
            expected["noTools"].as_bool().unwrap_or(false),
            "{name}"
        );
        assert_eq!(
            parsed.no_builtin_tools,
            expected["noBuiltinTools"].as_bool().unwrap_or(false),
            "{name}"
        );
        assert_session_and_resource_fields(name, parsed, expected);
    }

    #[cfg(feature = "test-faux")]
    fn assert_session_and_resource_fields(name: &str, parsed: &Args, expected: &serde_json::Value) {
        assert_eq!(
            parsed.continue_,
            expected["continue"].as_bool().unwrap_or(false),
            "{name}"
        );
        assert_eq!(
            parsed.session.as_deref(),
            expected["session"].as_str(),
            "{name}"
        );
        assert_eq!(
            parsed.session_id.as_deref(),
            expected["sessionId"].as_str(),
            "{name}"
        );
        assert_eq!(parsed.fork.as_deref(), expected["fork"].as_str(), "{name}");
        assert_eq!(parsed.name.as_deref(), expected["name"].as_str(), "{name}");
        assert_eq!(
            parsed.no_session,
            expected["noSession"].as_bool().unwrap_or(false),
            "{name}"
        );
        assert_eq!(
            parsed.session_dir.as_deref(),
            expected["sessionDir"].as_str(),
            "{name}"
        );
        assert_eq!(
            parsed.version,
            expected["version"].as_bool().unwrap_or(false),
            "{name}"
        );
        assert_eq!(
            parsed.help,
            expected["help"].as_bool().unwrap_or(false),
            "{name}"
        );
        assert_eq!(
            parsed.system_prompt.as_deref(),
            expected["systemPrompt"].as_str(),
            "{name}"
        );
        assert_eq!(
            parsed.no_skills,
            expected["noSkills"].as_bool().unwrap_or(false),
            "{name}"
        );
        assert_eq!(
            parsed.no_prompt_templates,
            expected["noPromptTemplates"].as_bool().unwrap_or(false),
            "{name}"
        );
        assert_eq!(
            parsed.no_context_files,
            expected["noContextFiles"].as_bool().unwrap_or(false),
            "{name}"
        );
        assert_eq!(
            parsed.project_trust_override,
            if expected["projectTrustOverride"].is_null() {
                None
            } else {
                Some(expected["projectTrustOverride"].as_bool().unwrap_or(false))
            },
            "{name}"
        );
    }

    /// The list-shaped supported fields: messages, file args, tools, the
    /// scope patterns, exclude-tools, list-models.
    #[cfg(feature = "test-faux")]
    fn assert_list_fields(name: &str, parsed: &Args, expected: &serde_json::Value) {
        let string_list = |key: &str| {
            expected[key]
                .as_array()
                .expect("list")
                .iter()
                .map(|m| m.as_str().expect("item").to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(parsed.messages, string_list("messages"), "{name}");
        assert_eq!(parsed.file_args, string_list("fileArgs"), "{name}");
        assert_eq!(
            parsed.tools,
            expected["tools"].as_array().map(|tools| tools
                .iter()
                .map(|t| t.as_str().expect("t").to_owned())
                .collect::<Vec<_>>()),
            "{name}"
        );
        let list_or_none = |key: &str| {
            if expected[key].is_null() {
                None
            } else {
                Some(string_list(key))
            }
        };
        assert_eq!(parsed.models_patterns, list_or_none("models"), "{name}");
        assert_eq!(parsed.exclude_tools, list_or_none("excludeTools"), "{name}");
        assert_eq!(
            parsed.append_system_prompt,
            list_or_none("appendSystemPrompt").unwrap_or_default(),
            "{name}"
        );
        assert_eq!(
            parsed.skill_paths,
            list_or_none("skills").unwrap_or_default(),
            "{name}"
        );
        assert_eq!(
            parsed.prompt_template_paths,
            list_or_none("promptTemplates").unwrap_or_default(),
            "{name}"
        );
        let expected_list_models = if expected["listModels"].is_null() {
            None
        } else if let Some(search) = expected["listModels"].as_str() {
            Some(ListModels::Query(search.to_owned()))
        } else {
            Some(ListModels::Bare)
        };
        assert_eq!(parsed.list_models, expected_list_models, "{name}");
    }

    #[cfg(feature = "test-faux")]
    fn assert_diagnostics(name: &str, parsed: &Args, expected: &serde_json::Value) {
        let diagnostics: Vec<serde_json::Value> = parsed
            .diagnostics
            .iter()
            .map(|d| {
                serde_json::json!({
                    "type": match d.kind {
                        DiagnosticKind::Warning => "warning",
                        DiagnosticKind::Error => "error",
                    },
                    "message": d.message,
                })
            })
            .collect();
        assert_eq!(
            serde_json::Value::Array(diagnostics),
            expected["diagnostics"],
            "{name} diagnostics"
        );
    }

    /// The case types a flag outside the supported slice (or an
    /// upstream-unknown form): at least one error diagnostic names the flag
    /// exactly as typed.
    #[cfg(feature = "test-faux")]
    fn assert_rejection(name: &str, argv: &[String], parsed: &Args) {
        let tokens: Vec<&str> = ["--model", "--model=gpt-x", "-r", "-ne", "--name"]
            .iter()
            .copied()
            .filter(|token| argv.iter().any(|arg| arg == token))
            .collect();
        assert!(
            parsed.diagnostics.iter().any(|d| {
                d.kind == DiagnosticKind::Error
                    && tokens.iter().any(|token| d.message.contains(token))
            }),
            "{name}: no error diagnostic names a typed flag: {:?}",
            parsed.diagnostics
        );
        assert!(
            parsed
                .diagnostics
                .iter()
                .all(|d| d.kind != DiagnosticKind::Error || !d.message.is_empty()),
            "{name}"
        );
    }
    mod properties {
        use proptest::prelude::*;

        use super::super::{DiagnosticKind, parse_args};

        fn parse_owned(argv: &[String]) -> super::super::Args {
            parse_args(argv)
        }

        const VALUE_FLAGS: [&str; 8] = [
            "--provider",
            "--model",
            "--api-key",
            "--session",
            "--session-dir",
            "--thinking",
            "--tools",
            "-t",
        ];
        const BOOL_FLAGS: [&str; 9] = [
            "--help",
            "-h",
            "--version",
            "-v",
            "--continue",
            "-c",
            "--no-session",
            "--no-tools",
            "-nt",
        ];

        /// One structured segment whose own consumption is fully determined,
        /// so unknown-flag tokens can never be swallowed as flag values.
        #[derive(Clone, Debug)]
        enum Segment {
            Value(&'static str, String),
            Bool(&'static str),
            Print(Option<String>),
            Message(String),
            File(String),
            UnknownLong(String),
            UnknownShort(String),
        }

        fn safe_text() -> impl Strategy<Value = String> {
            "[a-z0-9 ,.]{0,12}".prop_filter("no leading dash or @", |text| {
                !text.starts_with('-') && !text.starts_with('@')
            })
        }

        fn unknown_long() -> impl Strategy<Value = String> {
            "[a-z]{2,6}".prop_map(|tail| format!("--zz{tail}"))
        }

        fn unknown_short() -> impl Strategy<Value = String> {
            "[b-j]{1,2}".prop_map(|tail| format!("-z{tail}"))
        }

        fn segment() -> impl Strategy<Value = Segment> {
            prop_oneof![
                (prop::sample::select(&VALUE_FLAGS[..]), safe_text())
                    .prop_map(|(flag, value)| Segment::Value(flag, value)),
                prop::sample::select(&BOOL_FLAGS[..]).prop_map(Segment::Bool),
                prop::option::of(safe_text()).prop_map(Segment::Print),
                safe_text().prop_map(Segment::Message),
                safe_text().prop_map(Segment::File),
                unknown_long().prop_map(Segment::UnknownLong),
                unknown_short().prop_map(Segment::UnknownShort),
            ]
        }

        fn flatten_segment(segment: &Segment, argv: &mut Vec<String>, unknowns: &mut Vec<String>) {
            match segment {
                Segment::Value(flag, value) => {
                    argv.push((*flag).to_owned());
                    argv.push(value.clone());
                }
                Segment::Bool(flag) => argv.push((*flag).to_owned()),
                Segment::Print(message) => {
                    argv.push("--print".to_owned());
                    argv.extend(message.iter().cloned());
                }
                Segment::Message(text) => argv.push(text.clone()),
                Segment::File(name) => argv.push(format!("@{name}")),
                Segment::UnknownLong(token) | Segment::UnknownShort(token) => {
                    argv.push(token.clone());
                    unknowns.push(token.clone());
                }
            }
        }

        fn flatten(segments: &[Segment]) -> (Vec<String>, Vec<String>) {
            let mut argv = Vec::new();
            let mut unknowns = Vec::new();
            for segment in segments {
                flatten_segment(segment, &mut argv, &mut unknowns);
            }
            (argv, unknowns)
        }

        fn chaos_token() -> impl Strategy<Value = String> {
            prop_oneof![
                prop::sample::select(&VALUE_FLAGS[..]).prop_map(str::to_owned),
                prop::sample::select(&BOOL_FLAGS[..]).prop_map(str::to_owned),
                unknown_long(),
                unknown_short(),
                safe_text(),
                "[a-z=]{0,8}".prop_map(|text| format!("--{text}")),
                "(?s).{0,6}",
                Just(String::new()),
                Just("--".to_owned()),
                Just("@".to_owned()),
                "[a-z]{0,4}".prop_map(|text| format!("@{text}")),
            ]
        }

        proptest! {
            /// Arbitrary argv never panics.
            #[test]
            fn arbitrary_argv_never_panics(argv in prop::collection::vec(chaos_token(), 0..12)) {
                let _ = parse_owned(&argv);
            }

            /// Every unknown flag token yields an error diagnostic naming it
            /// (short unknowns immediately; long unknowns during extension resolution).
            #[test]
            fn unknown_tokens_yield_error_diagnostics(
                segments in prop::collection::vec(segment(), 0..8)
            ) {
                let (argv, unknowns) = flatten(&segments);
                let args = parse_owned(&argv);
                let mut runner = ovo_ext::Runner::empty();
                let resolved_errors = runner
                    .resolve_flags(&args.unknown_flags)
                    .err()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|error| error.to_string())
                    .collect::<Vec<_>>();
                for token in &unknowns {
                    let errors: Vec<&str> = args
                        .diagnostics
                        .iter()
                        .filter(|diagnostic| diagnostic.kind == DiagnosticKind::Error)
                        .map(|diagnostic| diagnostic.message.as_str())
                        .chain(resolved_errors.iter().map(String::as_str))
                        .collect();
                    prop_assert!(
                        errors.iter().any(|message| message.contains(token.as_str())),
                        "no error diagnostic names {token}: {errors:?}"
                    );
                }
            }
        }
    }
}
