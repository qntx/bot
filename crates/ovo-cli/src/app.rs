//! `ca/main.ts` — mode decision, session selection, model resolution, the
//! print-mode loop, and signal handling.

use std::io::IsTerminal;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use futures::StreamExt;
use ovo_ai::models::CreateModelsOptions;
use ovo_ai::types::model::{Model, ModelThinkingLevel};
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

/// `CreateError` is `#[non_exhaustive]`; the persist variant carries the
/// typed `WriteError`, whose `Display` omits the session path, so the
/// operator-facing `detail()` is used for stderr. Every other variant falls
/// back to its `Display`.
fn create_error_detail(error: &ovo_harness::CreateError) -> String {
    match error {
        ovo_harness::CreateError::Persist(write) => write.detail(),
        other => other.to_string(),
    }
}

/// `PromptError` is `#[non_exhaustive]`; the persist variant carries the
/// typed `WriteError`, whose `Display` omits the session path, so the
/// operator-facing `detail()` is used for stderr. Every other variant falls
/// back to its `Display`.
fn prompt_error_detail(error: &ovo_harness::PromptError) -> String {
    match error {
        ovo_harness::PromptError::Persist(write) => write.detail(),
        other => other.to_string(),
    }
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
    // main.ts L320-L322: exact id first, then prefix.
    let other_project = if matches.is_empty() {
        let all = store.list_all(session_dir, None).unwrap_or_default();
        all.iter()
            .find(|entry| entry.id == session_arg)
            .or_else(|| all.iter().find(|entry| entry.id.starts_with(session_arg)))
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

    #[cfg(feature = "test-faux")]
    let frozen_ms = std::env::var("OVO_TEST_CLOCK_MS")
        .ok()
        .and_then(|v| v.parse::<i64>().ok());
    #[cfg(not(feature = "test-faux"))]
    let frozen_ms: Option<i64> = None;
    let executor = Arc::new(ovo_tools::LocalExecutor::new());
    let (runtime, sources) = assemble_runtime(args, &cwd, frozen_ms, &executor).await?;
    let Some(runtime) = runtime else {
        return Ok(ExitCode::from(1));
    };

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
                prompt_error = Some(prompt_error_detail(&error));
                break;
            }
        }
    }

    runtime.close().await;

    let outcome = compute_outcome(&runtime.messages(), prompt_error.as_deref());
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
) -> Result<(Option<Arc<SessionRuntime>>, Arc<dyn ovo_session::Sources>), RunError> {
    let sources = build_sources(frozen_ms);
    let agent = agent_dir();
    let store = SessionStore::new(&agent, Arc::clone(&sources));
    let cwd_string = cwd.to_string_lossy().into_owned();
    let session_dir = session_dir(args, cwd, &store);
    let selected = select_session(args, &store, &cwd_string, session_dir.as_deref(), &sources)?;
    let session_cwd = selected.manager.session().cwd().to_owned();

    if let Some(message) = stored_cwd_missing_message(&selected.manager, &session_cwd, &cwd_string)
    {
        stderr_line(&message);
        return Ok((None, sources));
    }

    validate_flag_combinations(args)?;

    let models = build_models(frozen_ms)?;

    let resolved = resolve_cli_model(args, &models).await?;

    let runtime = build_runtime(
        args,
        &session_cwd,
        executor,
        &sources,
        models,
        resolved,
        selected.manager,
    )
    .await?;

    Ok((runtime, sources))
}

/// Frozen-clock test environment or the wall clock.
fn build_sources(frozen_ms: Option<i64>) -> Arc<dyn ovo_session::Sources> {
    #[cfg(feature = "test-faux")]
    if let Some(ms) = frozen_ms {
        return Arc::new(crate::test_faux::FrozenSources::new(ms));
    }
    let _ = frozen_ms;
    Arc::new(SystemSources)
}

/// core/session-cwd.ts: a persisted session whose stored working directory
/// no longer exists fails before anything runs — printed without the
/// `Error: ` prefix (main.ts L766-L769 prints the error message itself).
/// Returns the message the caller prints, or `None` when the cwd exists.
fn stored_cwd_missing_message(
    manager: &SessionManager,
    session_cwd: &str,
    cwd_string: &str,
) -> Option<String> {
    let file = manager.session_file()?;
    if session_cwd.is_empty() || Path::new(session_cwd).exists() {
        return None;
    }
    Some(format!(
        "Stored session working directory does not exist: {session_cwd}\nSession file: {}\nCurrent working directory: {cwd_string}",
        file.display()
    ))
}

/// `buildSessionOptions` validation order: provider/model/api-key.
fn validate_flag_combinations(args: &Args) -> Result<(), RunError> {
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
    Ok(())
}

/// Build the model registry from the built-in providers, plus the test-faux
/// script registration when the feature is on.
fn build_models(frozen_ms: Option<i64>) -> Result<Arc<ovo_ai::models::Models>, RunError> {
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
    let _ = frozen_ms;

    Ok(models)
}

/// Resolve `--model`/`--thinking` into `(explicit_model, cli_thinking)`.
/// `--thinking` (off included) wins over the `--model <pattern>:<level>`
/// suffix, which applies only when `--thinking` is absent and the model
/// resolved (upstream `buildSessionOptions`).
async fn resolve_cli_model(
    args: &Args,
    models: &Arc<ovo_ai::models::Models>,
) -> Result<ResolvedModel, RunError> {
    let mut explicit_model = None;
    let mut cli_thinking = args.thinking;
    if let Some(pattern) = &args.model {
        let resolved = ovo_harness::model::resolve_cli_model(
            models,
            args.provider.as_deref(),
            pattern,
            args.thinking.and_then(ModelThinkingLevel::thinking),
            args.api_key.is_some(),
        )
        .await
        .map_err(|e| fatal(e.to_string()))?;
        if let Some(warning) = &resolved.warning {
            stderr_line(&format!("Warning: {warning}"));
        }
        if cli_thinking.is_none() {
            cli_thinking = resolved.thinking_level.map(ModelThinkingLevel::from);
        }
        explicit_model = Some(resolved.model);
    }
    Ok(ResolvedModel {
        model: explicit_model,
        thinking: cli_thinking,
    })
}

/// The model and thinking level resolved from the CLI flags.
struct ResolvedModel {
    model: Option<Model>,
    thinking: Option<ModelThinkingLevel>,
}

/// Assemble `RuntimeOptions` from the resolved pieces and construct the
/// runtime. main.ts L939-L942: with a CLI thinking level and a model, re-set
/// the runtime's own (clamped) level so the session records it.
async fn build_runtime(
    args: &Args,
    session_cwd: &str,
    executor: &Arc<ovo_tools::LocalExecutor>,
    sources: &Arc<dyn ovo_session::Sources>,
    models: Arc<ovo_ai::models::Models>,
    resolved: ResolvedModel,
    manager: SessionManager,
) -> Result<Option<Arc<SessionRuntime>>, RunError> {
    let tools = parse_tools_option(args.tools.clone(), args.no_tools)
        .map_err(|e| fatal(format!("--tools: {e}")))?;
    let executor_clone: Arc<ovo_tools::LocalExecutor> = Arc::clone(executor);
    let trait_executor: Arc<dyn ovo_tools::Executor> = executor_clone;
    let mut options = RuntimeOptions::new(
        PathBuf::from(session_cwd),
        models,
        trait_executor,
        Arc::new(TokioSpawn),
        Arc::clone(sources),
        package_dir(),
    );
    options.model = resolved.model;
    options.thinking_level = resolved.thinking;
    options.tools = tools;
    options.api_key = args.api_key.clone();

    let runtime = Arc::new(
        SessionRuntime::new(options, manager)
            .await
            .map_err(|e| fatal(create_error_detail(&e)))?,
    );
    if resolved.thinking.is_some() && runtime.model().is_some() {
        let level = runtime.thinking_level();
        runtime.set_thinking_level(level).await;
    }
    Ok(Some(runtime))
}

struct Outcome {
    stdout: String,
    stderr: String,
    exit_code: u8,
}

/// `print-mode.ts` outcome (L146-L148): inspect only the final message of
/// the session, and only when its role is assistant.
fn compute_outcome(messages: &[ovo_agent::AgentMessage], prompt_error: Option<&str>) -> Outcome {
    if let Some(error) = prompt_error {
        return Outcome {
            stdout: String::new(),
            stderr: format!("{error}\n"),
            exit_code: 1,
        };
    }
    let last_assistant = messages.last().and_then(|message| match message {
        ovo_agent::AgentMessage::Assistant(assistant) => Some(assistant),
        _ => None,
    });
    let Some(assistant) = last_assistant else {
        return Outcome {
            stdout: String::new(),
            stderr: String::new(),
            exit_code: 0,
        };
    };
    if matches!(
        assistant.stop_reason,
        ovo_ai::types::content::StopReason::Error | ovo_ai::types::content::StopReason::Aborted
    ) {
        let text = match &assistant.error_message {
            Some(message) if !message.is_empty() => message.clone(),
            _ => format!("Request {}", stop_reason_text(assistant.stop_reason)),
        };
        return Outcome {
            stdout: String::new(),
            stderr: format!("{text}\n"),
            exit_code: 1,
        };
    }
    let mut stdout = String::new();
    for block in &assistant.content {
        if let ovo_ai::types::content::AssistantContentBlock::Text(text) = block {
            stdout.push_str(&text.text);
            stdout.push('\n');
        }
    }
    let truncated = assistant.stop_reason == ovo_ai::types::content::StopReason::Length;
    Outcome {
        stdout,
        stderr: if truncated {
            String::from("Response was truncated: the model reached its output token limit.\n")
        } else {
            String::new()
        },
        exit_code: u8::from(truncated),
    }
}

const fn stop_reason_text(reason: ovo_ai::types::content::StopReason) -> &'static str {
    match reason {
        ovo_ai::types::content::StopReason::Aborted => "aborted",
        ovo_ai::types::content::StopReason::Error => "error",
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

#[cfg(unix)]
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

/// Non-unix fallback: only Ctrl-C, exiting 130 like SIGINT.
#[cfg(not(unix))]
fn spawn_signal_handlers(
    runtime: &Arc<SessionRuntime>,
    code: &Arc<AtomicU8>,
    executor: &Arc<ovo_tools::LocalExecutor>,
) {
    let code = Arc::clone(code);
    let runtime = Arc::clone(runtime);
    let executor = Arc::clone(executor);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_err() {
            return;
        }
        let already = code.swap(130, Ordering::SeqCst);
        if already != 0 {
            force_exit(130);
        }
        executor.kill_all();
        runtime.abort().await;
    });
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::indexing_slicing,
    reason = "unit tests assert fixed shapes"
)]
mod tests {
    use serde_json::json;

    use super::*;

    fn assistant(stop_reason: &str, error_message: Option<&str>) -> ovo_agent::AgentMessage {
        let mut value = json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "hi"}],
            "api": "faux-harness",
            "provider": "faux",
            "model": "faux-1",
            "usage": {"input": 0, "output": 1, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 1,
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}},
            "stopReason": stop_reason,
            "timestamp": 0,
        });
        if let Some(message) = error_message {
            value["errorMessage"] = json!(message);
        }
        ovo_agent::AgentMessage::Assistant(
            serde_json::from_value(value).expect("assistant message"),
        )
    }

    fn user() -> ovo_agent::AgentMessage {
        ovo_agent::AgentMessage::User(
            serde_json::from_value(json!({
                "role": "user",
                "content": [{"type": "text", "text": "go"}],
                "timestamp": 0,
            }))
            .expect("user message"),
        )
    }

    #[test]
    fn outcome_reads_only_the_final_message() {
        // An assistant error followed by a trailing user message prints
        // nothing: the final message is not an assistant (print-mode.ts
        // L146-L148).
        let messages = vec![assistant("error", Some("boom")), user()];
        let trailing_user = compute_outcome(&messages, None);
        assert_eq!(trailing_user.stdout, "");
        assert_eq!(trailing_user.stderr, "");
        assert_eq!(trailing_user.exit_code, 0);

        let ending_in_assistant = vec![user(), assistant("error", Some("boom"))];
        let ending = compute_outcome(&ending_in_assistant, None);
        assert_eq!(ending.stderr, "boom\n");
        assert_eq!(ending.exit_code, 1);
    }

    #[test]
    fn outcome_fallback_uses_the_wire_stop_reason() {
        let error = vec![assistant("error", None)];
        let error_outcome = compute_outcome(&error, None);
        assert_eq!(error_outcome.stderr, "Request error\n");
        assert_eq!(error_outcome.exit_code, 1);

        let aborted = vec![assistant("aborted", None)];
        let aborted_outcome = compute_outcome(&aborted, None);
        assert_eq!(aborted_outcome.stderr, "Request aborted\n");
        assert_eq!(aborted_outcome.exit_code, 1);

        // Upstream's `errorMessage || fallback` falls back on the empty string.
        let empty = vec![assistant("error", Some(""))];
        let empty_outcome = compute_outcome(&empty, None);
        assert_eq!(empty_outcome.stderr, "Request error\n");
    }
}
