//! `ca/main.ts` — mode decision, session selection, model resolution, the
//! print-mode loop, and signal handling.

#![allow(
    clippy::excessive_nesting,
    reason = "the session-resolution port mirrors upstream's switch nesting"
)]

use std::io::IsTerminal;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use futures::StreamExt;
use ovo_ai::models::CreateModelsOptions;
use ovo_harness::tools::parse_tools_option;
use ovo_harness::{RuntimeOptions, SessionRuntime};
use ovo_session::{CreateOptions, OpenOptions, SessionManager, SessionStore, SystemSources};

use crate::args::{Args, DiagnosticKind};
use crate::input::{build_initial_message, process_file_arguments, read_piped_stdin};

/// Top-level failure; printed as `Error: <message>` (or the bare message,
/// matching upstream) with exit 1.
#[derive(Debug, thiserror::Error)]
pub(crate) enum RunError {
    /// A plain fatal message, already in final form.
    #[error("{0}")]
    Message(String),
}

fn expand_tilde(path: &str) -> PathBuf {
    if (path == "~" || path.starts_with("~/"))
        && let Some(home) = std::env::var_os("HOME")
    {
        let home = PathBuf::from(home);
        return if path == "~" {
            home
        } else {
            home.join(&path[2..])
        };
    }
    PathBuf::from(path)
}

fn stderr_line(message: &str) {
    let mut stderr = std::io::stderr().lock();
    drop(writeln!(stderr, "{message}"));
    drop(stderr.flush());
}

fn stdout_write(text: &str) {
    let mut stdout = std::io::stdout().lock();
    drop(write!(stdout, "{text}"));
    drop(stdout.flush());
}

struct TokioSpawn;

impl ovo_agent::Spawn for TokioSpawn {
    fn spawn(&self, task: futures::future::BoxFuture<'static, ()>) {
        tokio::spawn(task);
    }
}

/// Application mode decision (`resolveAppMode`): print when `-p`, stdin is
/// not a terminal, or stdout is not a terminal.
#[must_use]
pub(crate) const fn print_mode(
    print_flag: bool,
    stdin_is_terminal: bool,
    stdout_is_terminal: bool,
) -> bool {
    print_flag || !stdin_is_terminal || !stdout_is_terminal
}

const INTERACTIVE_MESSAGE: &str =
    "Interactive mode is not available in ovo yet. Use -p \"<prompt>\".";

/// Run the process; the return value is the process exit code.
pub(crate) async fn run() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = crate::args::parse_args(&argv);

    for diagnostic in &args.diagnostics {
        let prefix = match diagnostic.kind {
            DiagnosticKind::Error => "Error",
            DiagnosticKind::Warning => "Warning",
        };
        stderr_line(&format!("{prefix}: {}", diagnostic.message));
    }
    if args
        .diagnostics
        .iter()
        .any(|d| d.kind == DiagnosticKind::Error)
    {
        return ExitCode::from(1);
    }

    if args.version {
        stdout_write(&format!("{}\n", env!("CARGO_PKG_VERSION")));
        return ExitCode::SUCCESS;
    }
    if args.help {
        stdout_write(&crate::help::help_text());
        return ExitCode::SUCCESS;
    }

    let stdin_is_terminal = std::io::stdin().is_terminal();
    let stdout_is_terminal = std::io::stdout().is_terminal();
    if !print_mode(args.print, stdin_is_terminal, stdout_is_terminal) {
        stderr_line(INTERACTIVE_MESSAGE);
        return ExitCode::from(1);
    }

    match run_print(&args, stdin_is_terminal).await {
        Ok(code) => code,
        Err(error) => {
            stderr_line(&format!("Error: {error}"));
            ExitCode::from(1)
        }
    }
}

/// Session-resolution failure carrying its exact upstream stderr text.
fn fatal(message: impl Into<String>) -> RunError {
    RunError::Message(message.into())
}

struct SelectedSession {
    manager: SessionManager,
}

fn agent_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("OVO_CODING_AGENT_DIR")
        && !dir.is_empty()
    {
        return expand_tilde(&dir);
    }
    expand_tilde("~/.ovo/agent")
}

fn session_dir(args: &Args, cwd: &Path, store: &SessionStore) -> Option<PathBuf> {
    if let Some(dir) = &args.session_dir {
        return Some(expand_tilde(dir));
    }
    if let Ok(dir) = std::env::var("OVO_CODING_AGENT_SESSION_DIR")
        && !dir.is_empty()
    {
        return Some(expand_tilde(&dir));
    }
    store.default_session_dir(&cwd.to_string_lossy()).ok()
}

fn package_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("OVO_PACKAGE_DIR")
        && !dir.is_empty()
    {
        return PathBuf::from(dir);
    }
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

#[expect(
    clippy::case_sensitive_file_extension_comparisons,
    reason = "upstream resolveSessionPath compares the literal lowercase suffix"
)]
fn looks_like_path(arg: &str) -> bool {
    arg.contains('/') || arg.contains('\\') || arg.ends_with(".jsonl")
}

/// `--session <arg>`: path, exact id, id prefix in this project, or a
/// different project's session (upstream's interactive fork prompt is an
/// error in ovo).
fn open_session_arg(
    store: &SessionStore,
    cwd: &str,
    session_dir: Option<&Path>,
    session_arg: &str,
) -> Result<SelectedSession, RunError> {
    let mut options = OpenOptions::default();
    options.session_dir = session_dir.map(Path::to_path_buf);
    if looks_like_path(session_arg) {
        let path = expand_tilde(session_arg);
        let path = if path.is_absolute() {
            path
        } else {
            std::env::current_dir()
                .map_err(|e| fatal(e.to_string()))?
                .join(path)
        };
        let manager = store
            .open(&path, options)
            .map_err(|e| fatal(e.to_string()))?;
        return Ok(SelectedSession { manager });
    }
    if let Some(path) = store.find_by_id(cwd, session_arg, session_dir) {
        let manager = store
            .open(&path, options)
            .map_err(|e| fatal(e.to_string()))?;
        return Ok(SelectedSession { manager });
    }
    let matches: Vec<PathBuf> = store
        .list(cwd, session_dir, None)
        .unwrap_or_default()
        .iter()
        .filter(|entry| entry.id.starts_with(session_arg))
        .map(|entry| entry.path.clone())
        .collect();
    let other_project = if matches.is_empty() {
        store
            .list_all(session_dir, None)
            .unwrap_or_default()
            .iter()
            .find(|entry| entry.id.starts_with(session_arg))
            .map(|entry| (entry.path.clone(), entry.cwd.clone()))
    } else {
        None
    };
    if let Some(path) = matches.into_iter().next() {
        let manager = store
            .open(&path, options)
            .map_err(|e| fatal(e.to_string()))?;
        return Ok(SelectedSession { manager });
    }
    if let Some((_path, other_cwd)) = other_project {
        return Err(fatal(format!(
            "Session found in different project: {other_cwd}. Forking a session into this directory is not available in ovo yet."
        )));
    }
    Err(fatal(format!("No session found matching '{session_arg}'")))
}

fn select_session(
    args: &Args,
    store: &SessionStore,
    cwd: &str,
    session_dir: Option<&Path>,
    sources: &Arc<dyn ovo_session::Sources>,
) -> Result<SelectedSession, RunError> {
    if args.no_session {
        let session = ovo_session::Session::new(
            cwd,
            ovo_session::NewSessionOptions::default(),
            Arc::clone(sources),
        )
        .map_err(|e| fatal(e.to_string()))?;
        return Ok(SelectedSession {
            manager: SessionManager::in_memory(session),
        });
    }
    let mut options = OpenOptions::default();
    options.session_dir = session_dir.map(Path::to_path_buf);
    if let Some(session_arg) = &args.session {
        return open_session_arg(store, cwd, session_dir, session_arg);
    }
    if args.continue_ {
        let manager = store
            .continue_recent(cwd, session_dir)
            .map_err(|e| fatal(e.to_string()))?;
        return Ok(SelectedSession { manager });
    }
    let manager = store
        .create(cwd, {
            let mut create_opts = CreateOptions::default();
            create_opts.session_dir = session_dir.map(Path::to_path_buf);
            create_opts
        })
        .map_err(|e| fatal(e.to_string()))?;
    Ok(SelectedSession { manager })
}

async fn run_print(args: &Args, stdin_is_terminal: bool) -> Result<ExitCode, RunError> {
    let cwd = std::env::current_dir().map_err(|e| fatal(e.to_string()))?;

    let stdin_content = read_piped_stdin(stdin_is_terminal);
    let processed = process_file_arguments(&args.file_args, &cwd)
        .await
        .map_err(|e| fatal(e.to_string()))?;
    let mut messages = args.messages.clone();
    let initial = build_initial_message(
        stdin_content.as_deref(),
        if processed.text.is_empty() {
            None
        } else {
            Some(processed.text.as_str())
        },
        &mut messages,
    );

    let frozen_ms = std::env::var("OVO_TEST_CLOCK_MS")
        .ok()
        .and_then(|v| v.parse::<i64>().ok());
    let executor = Arc::new(ovo_tools::LocalExecutor::new());
    let (runtime, sources) = assemble_runtime(args, &cwd, frozen_ms, &executor).await?;

    if runtime.model().is_none() {
        let message = ovo_harness::model::format_no_models_available_message(&package_dir());
        stderr_line(&message);
        return Ok(ExitCode::from(1));
    }
    if let Some(fallback) = runtime.model_fallback_message() {
        stderr_line(&format!("Warning: {fallback}"));
    }

    // Signals: first signal aborts the run and kills the tool process tree;
    // a second exits immediately. SIGTERM 143, SIGHUP 129, SIGINT 130.
    let signal_code = Arc::new(AtomicU8::new(0));
    spawn_signal_handlers(&runtime, &signal_code, &executor);
    drop(sources);

    let images = if processed.images.is_empty() {
        None
    } else {
        Some(processed.images)
    };
    let mut prompt_error: Option<String> = None;
    let mut prompts: Vec<(String, Option<Vec<ovo_ai::types::content::ImageContent>>)> = Vec::new();
    if let Some(initial) = initial {
        prompts.push((initial, images));
    }
    for message in &messages {
        prompts.push((message.clone(), None));
    }
    for (text, prompt_images) in prompts {
        if signal_code.load(Ordering::SeqCst) != 0 {
            break;
        }
        match runtime
            .prompt(text, prompt_images.unwrap_or_default())
            .await
        {
            Ok(mut run) => while run.next().await.is_some() {},
            Err(error) => {
                prompt_error = Some(error.to_string());
                break;
            }
        }
    }

    runtime.close().await;

    let outcome = compute_outcome(&runtime, prompt_error.as_deref());
    stdout_write(&outcome.stdout);
    if !outcome.stderr.is_empty() {
        let mut stderr = std::io::stderr().lock();
        drop(write!(stderr, "{}", outcome.stderr));
        drop(stderr.flush());
    }

    let signal = signal_code.load(Ordering::SeqCst);
    if signal != 0 {
        return Ok(ExitCode::from(signal));
    }
    Ok(ExitCode::from(outcome.exit_code))
}

/// Everything before the first prompt: clock sources, session selection,
/// validation, provider registration, model resolution, runtime creation.
async fn assemble_runtime(
    args: &Args,
    cwd: &Path,
    frozen_ms: Option<i64>,
    executor: &Arc<ovo_tools::LocalExecutor>,
) -> Result<(Arc<SessionRuntime>, Arc<dyn ovo_session::Sources>), RunError> {
    // Frozen-clock test environment or the wall clock.
    #[cfg(feature = "test-faux")]
    let sources: Arc<dyn ovo_session::Sources> = if let Some(ms) = frozen_ms {
        Arc::new(crate::test_faux::FrozenSources::new(ms))
    } else {
        Arc::new(SystemSources)
    };
    #[cfg(not(feature = "test-faux"))]
    let sources: Arc<dyn ovo_session::Sources> = Arc::new(SystemSources);

    let agent = agent_dir();
    let store = SessionStore::new(&agent, Arc::clone(&sources));
    let cwd_string = cwd.to_string_lossy().into_owned();
    let session_dir = session_dir(args, cwd, &store);
    let selected = select_session(args, &store, &cwd_string, session_dir.as_deref(), &sources)?;

    // `buildSessionOptions` validation order: provider/model/api-key.
    if args.provider.is_some() && args.model.is_none() {
        return Err(fatal(format!(
            "--provider requires --model (for example: --provider {} --model <pattern>)",
            args.provider.as_deref().unwrap_or_default()
        )));
    }
    if args.api_key.is_some() && args.model.is_none() {
        return Err(fatal(
            "--api-key requires a model to be specified via --model, --provider/--model, or --models",
        ));
    }

    let http =
        ovo_ai::http::client::HttpClient::new(ovo_ai::http::client::HttpClientConfig::default());
    let mut create = CreateModelsOptions::default();
    create.env = Some(Arc::new(ovo_ai::auth::env::ProcessEnv));
    let models = ovo_ai::providers::builtin_models(create, &Arc::new(http))
        .map_err(|e| fatal(e.to_string()))?;

    #[cfg(feature = "test-faux")]
    if let Some((script_models, responses)) = crate::test_faux::script_from_env().map_err(fatal)? {
        crate::test_faux::register(&models, &script_models, &responses, frozen_ms)
            .map_err(fatal)?;
    }

    let mut explicit_model = None;
    let mut cli_thinking = args.thinking.and_then(|level| match level {
        ovo_ai::types::model::ModelThinkingLevel::Off => None,
        other => serde_json::from_value(serde_json::to_value(other).ok()?).ok(),
    });
    let cli_level_off = args.thinking == Some(ovo_ai::types::model::ModelThinkingLevel::Off);
    if let Some(pattern) = &args.model {
        let resolved = ovo_harness::model::resolve_cli_model(
            &models,
            args.provider.as_deref(),
            pattern,
            cli_thinking,
            args.api_key.is_some(),
        )
        .await
        .map_err(|e| fatal(e.to_string()))?;
        if let Some(warning) = &resolved.warning {
            stderr_line(&format!("Warning: {warning}"));
        }
        cli_thinking = resolved.thinking_level.or(cli_thinking);
        explicit_model = Some(resolved.model);
    }

    let tools = parse_tools_option(args.tools.clone(), args.no_tools)
        .map_err(|e| fatal(format!("--tools: {e}")))?;

    let executor_clone: Arc<ovo_tools::LocalExecutor> = Arc::clone(executor);
    let trait_executor: Arc<dyn ovo_tools::Executor> = executor_clone;
    let mut options = RuntimeOptions::new(
        cwd.to_path_buf(),
        models,
        trait_executor,
        Arc::new(TokioSpawn),
        Arc::clone(&sources),
        package_dir(),
    );
    options.model = explicit_model;
    options.thinking_level = cli_thinking;
    options.tools = tools;
    options.api_key = args.api_key.clone();

    let runtime = Arc::new(
        SessionRuntime::new(options, selected.manager)
            .await
            .map_err(|e| fatal(e.to_string()))?,
    );

    if cli_level_off {
        runtime
            .set_thinking_level(ovo_ai::types::model::ModelThinkingLevel::Off)
            .await;
    } else if let Some(level) = cli_thinking {
        runtime.set_thinking_level(level.into()).await;
    }
    Ok((runtime, sources))
}

struct Outcome {
    stdout: String,
    stderr: String,
    exit_code: u8,
}

/// `print-mode.ts` outcome: inspect the last assistant message of the
/// session.
fn compute_outcome(runtime: &SessionRuntime, prompt_error: Option<&str>) -> Outcome {
    if let Some(error) = prompt_error {
        return Outcome {
            stdout: String::new(),
            stderr: format!("{error}\n"),
            exit_code: 1,
        };
    }
    let messages = runtime.messages();
    let last_assistant = messages.iter().rev().find_map(|message| match message {
        ovo_agent::AgentMessage::Assistant(assistant) => Some(assistant),
        _ => None,
    });
    let mut stdout = String::new();
    let mut stderr = String::new();
    let mut exit_code = 0u8;
    if let Some(assistant) = last_assistant {
        match assistant.stop_reason {
            ovo_ai::types::content::StopReason::Error
            | ovo_ai::types::content::StopReason::Aborted => {
                let text = assistant.error_message.clone().unwrap_or_else(|| {
                    format!("Request {}", stop_reason_text(assistant.stop_reason))
                });
                stderr = format!("{text}\n");
                exit_code = 1;
            }
            _ => {
                for block in &assistant.content {
                    if let ovo_ai::types::content::AssistantContentBlock::Text(text) = block {
                        stdout.push_str(&text.text);
                        stdout.push('\n');
                    }
                }
                if assistant.stop_reason == ovo_ai::types::content::StopReason::Length {
                    stderr = String::from(
                        "Response was truncated: the model reached its output token limit.\n",
                    );
                    exit_code = 1;
                }
            }
        }
    }
    Outcome {
        stdout,
        stderr,
        exit_code,
    }
}

const fn stop_reason_text(reason: ovo_ai::types::content::StopReason) -> &'static str {
    match reason {
        ovo_ai::types::content::StopReason::Aborted => "aborted",
        ovo_ai::types::content::StopReason::Error => "errored",
        _ => "stopped",
    }
}

/// A second signal exits immediately without unwinding, like upstream's
/// repeated-signal force exit.
#[expect(
    clippy::exit,
    reason = "a repeated signal must terminate the process even mid-cleanup"
)]
#[expect(
    clippy::disallowed_methods,
    reason = "a repeated signal must terminate the process even mid-cleanup"
)]
fn force_exit(code: u8) -> ! {
    std::process::exit(i32::from(code));
}

fn spawn_signal_handlers(
    runtime: &Arc<SessionRuntime>,
    code: &Arc<AtomicU8>,
    executor: &Arc<ovo_tools::LocalExecutor>,
) {
    use tokio::signal::unix::{SignalKind, signal};
    for (kind, exit) in [
        (SignalKind::terminate(), 143u8),
        (SignalKind::hangup(), 129u8),
        (SignalKind::interrupt(), 130u8),
    ] {
        let Ok(mut stream) = signal(kind) else {
            continue;
        };
        let code = Arc::clone(code);
        let runtime = Arc::clone(runtime);
        let executor = Arc::clone(executor);
        tokio::spawn(async move {
            stream.recv().await;
            let already = code.swap(exit, Ordering::SeqCst);
            if already != 0 {
                force_exit(exit);
            }
            executor.kill_all();
            runtime.abort().await;
        });
    }
}
