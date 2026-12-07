//! `ca/cli/args.ts parseArgs` — the hand-written argument parser.
//!
//! A structural port of upstream `parseArgs` (L114-L321) restricted to the
//! print-mode slice: flags upstream knows but ovo does not implement are
//! rejected with `<flag> is not supported by ovo yet` after consuming the
//! value upstream's parser would consume; unknown long options — upstream's
//! extension flags — are rejected as `Unknown option: <arg as typed>` for
//! `--name=value` forms and `Unknown option: --<name>` otherwise, still
//! consuming a following value token the way upstream's unknown-flag branch
//! does.

use ovo_ai::types::model::ModelThinkingLevel;
use ovo_harness::tools::validate_tool_list;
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

/// The parsed command line, print-mode slice.
#[derive(Debug, Default)]
pub(crate) struct Args {
    /// `--print` / `-p`.
    pub print: bool,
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
    /// `--continue` / `-c`.
    pub continue_: bool,
    /// `--session`.
    pub session: Option<String>,
    /// `--no-session`.
    pub no_session: bool,
    /// `--session-dir`.
    pub session_dir: Option<String>,
    /// `--version` / `-v`.
    pub version: bool,
    /// `--help` / `-h`.
    pub help: bool,
    /// Collected diagnostics, in order.
    pub diagnostics: Vec<Diagnostic>,
}

const VALID_THINKING_LEVELS: [&str; 7] =
    ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

const SUBCOMMANDS: [&str; 7] = [
    "install",
    "remove",
    "uninstall",
    "update",
    "list",
    "config",
    "auth",
];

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

/// Parse the process arguments (without argv[0]).
#[must_use]
pub(crate) fn parse_args(args: &[String]) -> Args {
    let mut result = Args::default();
    let mut index = 0;
    let mut seen_positional = false;
    while index < args.len() {
        let arg = &args[index];
        let next = args.get(index + 1);
        match arg.as_str() {
            "--" => {
                for positional in &args[index + 1..] {
                    if let Some(file) = positional.strip_prefix('@') {
                        result.file_args.push(file.to_owned());
                    } else {
                        result.messages.push(positional.clone());
                    }
                }
                break;
            }
            "--help" | "-h" => result.help = true,
            "--version" | "-v" => result.version = true,
            "--continue" | "-c" => result.continue_ = true,
            "--no-session" => result.no_session = true,
            "--no-tools" | "-nt" => result.no_tools = true,
            "--provider" | "--model" | "--api-key" | "--session" | "--session-dir"
            | "--thinking" | "--tools" | "-t" => {
                let Some(value) = next else {
                    let name = if arg == "-t" { "--tools" } else { arg.as_str() };
                    result.diagnostics.push(Diagnostic {
                        kind: DiagnosticKind::Error,
                        message: format!("{name} requires a value"),
                    });
                    index += 1;
                    continue;
                };
                index += 1;
                match arg.as_str() {
                    "--provider" => result.provider = Some(value.clone()),
                    "--model" => result.model = Some(value.clone()),
                    "--api-key" => result.api_key = Some(SecretString::from(value.clone())),
                    "--session" => result.session = Some(value.clone()),
                    "--session-dir" => result.session_dir = Some(value.clone()),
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
                    _ => {
                        let tools = split_list(value);
                        if let Err(error) = validate_tool_list(&tools) {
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
            "--print" | "-p" => {
                result.print = true;
                if let Some(value) = next {
                    if !value.starts_with('@')
                        && (!value.starts_with('-') || value.starts_with("---"))
                    {
                        result.messages.push(value.clone());
                        index += 1;
                    }
                }
            }
            // Flags upstream's parser knows, rejected in this slice; consume
            // the value upstream would consume.
            "--mode"
            | "--session-id"
            | "--fork"
            | "--models"
            | "--system-prompt"
            | "--append-system-prompt"
            | "--name"
            | "-n"
            | "--exclude-tools"
            | "-xt"
            | "--extension"
            | "-e"
            | "--skill"
            | "--prompt-template"
            | "--theme"
            | "--export"
            | "--agent-dir" => {
                if next.is_some() {
                    index += 1;
                }
                unsupported(&mut result, arg);
            }
            "--use-theme" | "--tui-mode" => {
                if next.is_some_and(|value| !value.starts_with('-')) {
                    index += 1;
                }
                unsupported(&mut result, arg);
            }
            "--list-models" => {
                if next.is_some_and(|value| !value.starts_with('-') && !value.starts_with('@')) {
                    index += 1;
                }
                unsupported(&mut result, arg);
            }
            "--resume"
            | "-r"
            | "--no-builtin-tools"
            | "-nbt"
            | "--no-extensions"
            | "-ne"
            | "--no-mcp"
            | "--no-skills"
            | "-ns"
            | "--no-prompt-templates"
            | "-np"
            | "--no-themes"
            | "--no-context-files"
            | "-nc"
            | "--verbose"
            | "--approve"
            | "-a"
            | "--no-approve"
            | "-na"
            | "--offline" => {
                unsupported(&mut result, arg);
            }
            _ => {
                if let Some(file) = arg.strip_prefix('@') {
                    result.file_args.push(file.to_owned());
                    seen_positional = true;
                } else if arg.starts_with("--") {
                    let message = if arg.contains('=') {
                        format!("Unknown option: {arg}")
                    } else {
                        format!("Unknown option: {}", arg.split('=').next().unwrap_or(arg))
                    };
                    // Consume a following value token exactly like upstream's
                    // unknown-flag branch.
                    if !arg.contains('=')
                        && next
                            .is_some_and(|value| !value.starts_with('-') && !value.starts_with('@'))
                    {
                        index += 1;
                    }
                    result.diagnostics.push(Diagnostic {
                        kind: DiagnosticKind::Error,
                        message,
                    });
                } else if arg.starts_with('-') {
                    result.diagnostics.push(Diagnostic {
                        kind: DiagnosticKind::Error,
                        message: format!("Unknown option: {arg}"),
                    });
                } else if !seen_positional && SUBCOMMANDS.contains(&arg.as_str()) {
                    unsupported(&mut result, arg);
                    seen_positional = true;
                } else {
                    result.messages.push(arg.clone());
                    seen_positional = true;
                }
            }
        }
        index += 1;
    }
    result
}

#[cfg(test)]
#[allow(
    clippy::panic,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "vector replay asserts fixed shapes"
)]
mod tests {
    use super::*;

    fn parse(argv: &[&str]) -> Args {
        parse_args(&argv.iter().map(ToString::to_string).collect::<Vec<_>>())
    }

    #[test]
    fn print_consumes_message_by_upstream_rules() {
        let args = parse(&["-p", "hello"]);
        assert!(args.print);
        assert_eq!(args.messages, ["hello"]);
        let args = parse(&["-p", "@a.txt", "go"]);
        assert_eq!(args.file_args, ["a.txt"]);
        assert_eq!(args.messages, ["go"]);
        let args = parse(&["-p", "---x"]);
        assert_eq!(args.messages, ["---x"]);
        let args = parse(&["-p", "--model", "m"]);
        assert!(args.messages.is_empty());
        assert_eq!(args.model.as_deref(), Some("m"));
    }

    #[test]
    fn end_of_options_keeps_file_args() {
        let args = parse(&["--", "@notes.md", "-p"]);
        assert_eq!(args.file_args, ["notes.md"]);
        assert_eq!(args.messages, ["-p"]);
        assert!(!args.print);
    }

    #[test]
    fn missing_value_is_a_typed_error() {
        let args = parse(&["--model"]);
        assert_eq!(
            args.diagnostics,
            [Diagnostic {
                kind: DiagnosticKind::Error,
                message: "--model requires a value".to_owned(),
            }]
        );
    }

    #[test]
    fn equals_form_is_unknown_as_typed() {
        let args = parse(&["--model=gpt-x", "-p", "q"]);
        assert!(
            args.diagnostics
                .iter()
                .any(|d| d.message == "Unknown option: --model=gpt-x")
        );
    }

    #[test]
    fn unsupported_flags_consume_values() {
        let args = parse(&["--mode", "json", "-p", "q"]);
        assert!(
            args.diagnostics
                .iter()
                .any(|d| d.message == "--mode is not supported by ovo yet")
        );
        assert_eq!(args.messages, ["q"]);
        assert!(args.print);
        let args = parse(&["-r"]);
        assert!(
            args.diagnostics
                .iter()
                .any(|d| d.message == "-r is not supported by ovo yet (use --session <path|id>)")
        );
    }

    #[test]
    fn unknown_long_consumes_a_value_token() {
        let args = parse(&["--plan", "fast", "-p", "q"]);
        assert!(
            args.diagnostics
                .iter()
                .any(|d| d.message == "Unknown option: --plan")
        );
        assert_eq!(args.messages, ["q"]);
    }

    #[test]
    fn subcommand_is_rejected() {
        let args = parse(&["install", "x"]);
        assert!(
            args.diagnostics
                .iter()
                .any(|d| d.message == "install is not supported by ovo yet")
        );
    }

    /// `/// parity: HARNESS-ARGS` — replay `vectors/harness/args.json`.
    #[test]
    fn args_vectors() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let text =
            std::fs::read_to_string(root.join("vectors/harness/args.json")).expect("args vector");
        let vector: serde_json::Value = serde_json::from_str(&text).expect("vector json");
        let cases = vector["cases"].as_array().expect("cases");
        for case in cases {
            let name = case["name"].as_str().expect("name");
            let argv: Vec<String> = case["input"]["argv"]
                .as_array()
                .expect("argv")
                .iter()
                .map(|arg| arg.as_str().expect("arg").to_owned())
                .collect();
            let expected = &case["expected"];
            let parsed = parse_args(&argv);
            let strict = expected["unknownFlags"]
                .as_array()
                .expect("unknownFlags")
                .is_empty()
                && expected["mode"].is_null()
                && !expected["resume"].as_bool().unwrap_or(false)
                && expected["name"].is_null()
                && !expected["noExtensions"].as_bool().unwrap_or(false);

            if strict {
                assert_eq!(
                    parsed.print,
                    expected["print"].as_bool().unwrap_or(false),
                    "{name}"
                );
                assert_eq!(
                    parsed.messages,
                    expected["messages"]
                        .as_array()
                        .expect("messages")
                        .iter()
                        .map(|m| m.as_str().expect("m").to_owned())
                        .collect::<Vec<_>>(),
                    "{name}"
                );
                assert_eq!(
                    parsed.file_args,
                    expected["fileArgs"]
                        .as_array()
                        .expect("fileArgs")
                        .iter()
                        .map(|m| m.as_str().expect("f").to_owned())
                        .collect::<Vec<_>>(),
                    "{name}"
                );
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
                        key.expose_secret().clone()
                    }),
                    expected["apiKey"].as_str().map(str::to_owned),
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
                    parsed.tools,
                    expected["tools"].as_array().map(|tools| tools
                        .iter()
                        .map(|t| t.as_str().expect("t").to_owned())
                        .collect::<Vec<_>>()),
                    "{name}"
                );
                assert_eq!(
                    parsed.no_tools,
                    expected["noTools"].as_bool().unwrap_or(false),
                    "{name}"
                );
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
            } else {
                // The case types a flag outside the supported slice (or an
                // upstream-unknown form): at least one error diagnostic names
                // the flag exactly as typed.
                let tokens: Vec<&str> = [
                    "--plan",
                    "--model",
                    "--model=gpt-x",
                    "--mode",
                    "-r",
                    "-ne",
                    "--name",
                ]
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
                // Supported fields still match upstream.
                assert_eq!(
                    parsed.print,
                    expected["print"].as_bool().unwrap_or(false),
                    "{name}"
                );
                assert_eq!(
                    parsed.messages,
                    expected["messages"]
                        .as_array()
                        .expect("messages")
                        .iter()
                        .map(|m| m.as_str().expect("m").to_owned())
                        .collect::<Vec<_>>(),
                    "{name}"
                );
                assert_eq!(
                    parsed.model.as_deref(),
                    expected["model"].as_str(),
                    "{name}"
                );
            }
        }
    }
}
