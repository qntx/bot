//! `ca/main.ts` — mode decision, argument-to-host mapping, `--list-models`
//! output, the print-mode loop, signal handling, and exit codes.

use std::io::IsTerminal;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use ovo_ai::types::model::Model;
use ovo_harness::AgentSession;
use ovo_session::SystemSources;

use crate::args::{AgentDirArg, Args, DiagnosticKind};
use crate::input::{build_initial_message, process_file_arguments, read_piped_stdin};

/// Top-level failure; printed as `Error: <message>` (or the bare message,
/// matching upstream) with exit 1.
#[derive(Debug, thiserror::Error)]
pub(crate) enum RunError {
    /// A plain fatal message, already in final form.
    #[error("{0}")]
    Message(String),
}

pub(crate) fn stderr_line(message: &str) {
    let mut stderr = std::io::stderr().lock();
    drop(writeln!(stderr, "{message}"));
    drop(stderr.flush());
}

pub(crate) fn stdout_write(text: &str) {
    let mut stdout = std::io::stdout().lock();
    drop(write!(stdout, "{text}"));
    drop(stdout.flush());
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
    let (argv, agent_dir_flag) = match crate::args::take_agent_dir_arg(&argv) {
        AgentDirArg::Ok { args, agent_dir } => (args, agent_dir),
        AgentDirArg::Error => {
            stderr_line("Error: --agent-dir requires a directory");
            return ExitCode::from(1);
        }
    };
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let agent = ovo_host::resolve_agent_dir(agent_dir_flag.as_deref(), &cwd);
    // The legacy-layout warning precedes every other diagnostic; ovo never
    // migrates (deviation `no-migrations`).
    if let Err(legacy) = agent.check_layout(&cwd) {
        stderr_line(&format!("Warning: {legacy}"));
    }
    // Subcommands dispatch on the first positional argument, after the
    // agent-dir flag is taken out (upstream subcommands come first).
    if let Some((first, rest)) = argv.split_first() {
        match first.as_str() {
            "sessions" => return crate::sessions::run(rest, &agent, &cwd),
            "import-pi" => return crate::import_pi::run(rest, &agent),
            _ => {}
        }
    }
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

    match run_print(&args, stdin_is_terminal, &agent, &cwd).await {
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

/// `formatTokenCount` (list-models.ts): 200000 → `200K`, 16384 → `16.4K`.
fn format_token_count(count: u64) -> String {
    if count >= 1_000_000 {
        if count.is_multiple_of(1_000_000) {
            return format!("{}M", count / 1_000_000);
        }
        return format!("{:.1}M", count as f64 / 1_000_000.0);
    }
    if count >= 1_000 {
        if count.is_multiple_of(1_000) {
            return format!("{}K", count / 1_000);
        }
        return format!("{:.1}K", count as f64 / 1_000.0);
    }
    count.to_string()
}

/// JS `\s` (which `trim` and the token split share): Unicode `White_Space`
/// plus the zero-width no-break space Rust does not class as whitespace.
const fn js_whitespace(c: char) -> bool {
    c.is_whitespace() || c == '\u{feff}'
}

/// `matchQuery`'s predicate (tui fuzzy.ts): the query is a greedy
/// subsequence of the text, compared as UTF-16 code units like `indexOf`.
/// The score is irrelevant — list-models re-sorts afterwards.
fn match_query(query: &[u16], text: &[u16]) -> bool {
    if query.is_empty() {
        return true;
    }
    if query.len() > text.len() {
        return false;
    }
    let mut start = 0usize;
    query.iter().all(|unit| {
        text.get(start..)
            .unwrap_or(&[])
            .iter()
            .position(|u| u == unit)
            .is_some_and(|offset| {
                start += offset + 1;
                true
            })
    })
}

/// `fuzzyMatch`'s swap fallback: a whole token of `[a-z]+[0-9]+` or
/// `[0-9]+[a-z]+` (already lowercased) retries in the swapped order.
fn swapped_query(token: &str) -> Option<String> {
    let letters = token.chars().take_while(char::is_ascii_lowercase).count();
    if letters > 0 && letters < token.len() && token[letters..].chars().all(|c| c.is_ascii_digit())
    {
        return Some(format!("{}{}", &token[letters..], &token[..letters]));
    }
    let digits = token.chars().take_while(char::is_ascii_digit).count();
    if digits > 0 && digits < token.len() && token[digits..].chars().all(|c| c.is_ascii_lowercase())
    {
        return Some(format!("{}{}", &token[digits..], &token[..digits]));
    }
    None
}

/// `fuzzyFilter`'s match predicate (tui fuzzy.ts): the query trims and
/// splits into whitespace- or slash-separated tokens which must all match;
/// each token is a case-insensitive greedy subsequence, with the
/// alphanumeric swap fallback. The rows are re-sorted by provider/rank/id
/// afterwards, so the scoring never influences the output.
fn fuzzy_matches(text: &str, query: &str) -> bool {
    let trimmed = query.trim_matches(js_whitespace);
    if trimmed.is_empty() {
        return true;
    }
    let text_lower: Vec<u16> = text.to_lowercase().encode_utf16().collect();
    trimmed
        .split(|c: char| js_whitespace(c) || c == '/')
        .filter(|token| !token.is_empty())
        .all(|token| {
            let token_lower = token.to_lowercase();
            let units: Vec<u16> = token_lower.encode_utf16().collect();
            match_query(&units, &text_lower)
                || swapped_query(&token_lower).is_some_and(|swapped| {
                    let swapped_units: Vec<u16> = swapped.encode_utf16().collect();
                    match_query(&swapped_units, &text_lower)
                })
        })
}

fn rank_compare(left: Option<f64>, right: Option<f64>) -> std::cmp::Ordering {
    left.unwrap_or(0.0)
        .partial_cmp(&right.unwrap_or(0.0))
        .unwrap_or(std::cmp::Ordering::Equal)
}

/// `listModels` (cli/list-models.ts): the available models as a padded
/// table on stdout, the no-models guidance when empty, or
/// `No models matching "<s>"` for a fruitless search.
async fn list_models(models: &Arc<ovo_ai::models::Models>, search: Option<&str>) {
    let available = models.get_available(None).await.unwrap_or_default();
    if available.is_empty() {
        let message =
            ovo_harness::model::format_no_models_available_message(&ovo_host::package_dir());
        stdout_write(&format!("{message}\n"));
        stderr_line(&format!("Warning: {message}"));
        return;
    }
    let mut filtered: Vec<&Model> = available.iter().collect();
    if let Some(search) = search {
        filtered.retain(|model| {
            let mut text = format!("{} {}", model.provider, model.id);
            if let Some(label) = &model.label {
                text.push(' ');
                text.push_str(label);
            }
            fuzzy_matches(&text, search)
        });
    }
    if filtered.is_empty() {
        // `available` is non-empty here, so an empty filtered list means a
        // search was given.
        if let Some(search) = search {
            stdout_write(&format!("No models matching \"{search}\"\n"));
        }
        return;
    }
    filtered.sort_by(|a, b| {
        ovo_tools::locale_compare(a.provider.as_str(), b.provider.as_str())
            .then_with(|| rank_compare(a.rank, b.rank))
            .then_with(|| ovo_tools::locale_compare(&a.id, &b.id))
    });
    let rows: Vec<[String; 6]> = filtered
        .iter()
        .map(|model| {
            [
                model.provider.to_string(),
                model.id.clone(),
                format_token_count(model.context_window),
                format_token_count(model.max_tokens),
                if model.reasoning {
                    "yes".into()
                } else {
                    "no".into()
                },
                if model
                    .input
                    .contains(&ovo_ai::types::model::ModelInputModality::Image)
                {
                    "yes".into()
                } else {
                    "no".into()
                },
            ]
        })
        .collect();
    let headers = [
        "provider", "model", "context", "max-out", "thinking", "images",
    ];
    let mut widths = [0usize; 6];
    for (width, header) in widths.iter_mut().zip(headers.iter()) {
        *width = header.len();
    }
    for row in &rows {
        for (width, cell) in widths.iter_mut().zip(row.iter()) {
            *width = (*width).max(cell.len());
        }
    }
    let mut out = String::new();
    let line = |cells: &[String; 6], col_widths: &[usize; 6]| -> String {
        cells
            .iter()
            .zip(col_widths.iter())
            .map(|(cell, width)| format!("{cell:<width$}", width = *width))
            .collect::<Vec<_>>()
            .join("  ")
    };
    let header_cells: [String; 6] = headers.map(str::to_owned);
    out.push_str(&line(&header_cells, &widths));
    out.push('\n');
    for row in &rows {
        out.push_str(&line(row, &widths));
        out.push('\n');
    }
    stdout_write(&out);
}

async fn run_print(
    args: &Args,
    stdin_is_terminal: bool,
    agent: &ovo_config::AgentDir,
    cwd: &Path,
) -> Result<ExitCode, RunError> {
    let cwd = cwd.to_path_buf();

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
    let host = host_options(args, &cwd, agent, build_sources(frozen_ms), frozen_ms);
    let host_executor: Arc<dyn ovo_tools::Executor> =
        Arc::<ovo_tools::LocalExecutor>::clone(&executor);
    // Host errors are diagnostics, but their rendering depends on the typed
    // error returned at the end of startup (missing session cwds stay bare).
    // Buffer them so each is rendered exactly once after that type is known.
    let reported_errors: SharedStartupErrors = Arc::new(Mutex::new(Vec::new()));
    let callback_errors = Arc::clone(&reported_errors);
    let started = ovo_host::start(host, host_executor, move |diagnostic| {
        report_startup_diagnostic(&callback_errors, diagnostic);
    })
    .await;
    let runtime = match started {
        Ok(runtime) => {
            flush_startup_errors(&reported_errors);
            runtime
        }
        Err(error) => {
            render_startup_error(&reported_errors, &error);
            return Ok(ExitCode::from(1));
        }
    };
    let session = Arc::clone(runtime.session());

    // `--list-models` runs after runtime creation exactly like upstream
    // (main.ts L955-L968) and exits 0 regardless of model availability.
    if let Some(mode) = &args.list_models {
        let search = match mode {
            crate::args::ListModels::Bare => None,
            crate::args::ListModels::Query(query) => Some(query.as_str()),
        };
        list_models(session.models(), search).await;
        return Ok(ExitCode::SUCCESS);
    }

    if session.model().is_none() {
        let message =
            ovo_harness::model::format_no_models_available_message(&ovo_host::package_dir());
        stderr_line(&message);
        return Ok(ExitCode::from(1));
    }
    if let Some(fallback) = session.model_fallback_message() {
        stderr_line(&format!("Warning: {fallback}"));
    }

    // Signals: first signal aborts the run and kills the tool process tree;
    // a second exits immediately. SIGTERM 143, SIGHUP 129, SIGINT 130.
    let signal_code = Arc::new(AtomicU8::new(0));
    spawn_signal_handlers(&session, &signal_code, &executor);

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
        let mut options = ovo_harness::PromptOptions::default();
        options.images = prompt_images.unwrap_or_default();
        match session.prompt(text, options).await {
            Ok(ovo_harness::PromptOutcome::Started(mut run)) => {
                // print-mode.ts onError: a skill expansion failure writes
                // like an extension error before the run's output.
                if let Some(error) = &run.expansion_error {
                    stderr_line(&format!(
                        "Extension error ({}): {}",
                        error.skill_file.display(),
                        error.message
                    ));
                }
                while run.next().await.is_some() {}
            }
            Ok(_) => {
                // Print mode drains every run to its settle event before
                // the next prompt, so queueing and handling never happen.
            }
            Err(error) => {
                prompt_error = Some(match &error {
                    ovo_harness::PromptError::Persist(write) => write.operator_detail(),
                    other => other.to_string(),
                });
                break;
            }
        }
    }

    let final_messages = session.messages();
    runtime.dispose().await;

    let outcome = compute_outcome(&final_messages, prompt_error.as_deref());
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

/// Frozen-clock test environment or the wall clock.
fn build_sources(frozen_ms: Option<i64>) -> Arc<dyn ovo_session::Sources> {
    #[cfg(feature = "test-faux")]
    if let Some(ms) = frozen_ms {
        return Arc::new(crate::test_faux::FrozenSources::new(ms));
    }
    let _ = frozen_ms;
    Arc::new(SystemSources)
}

fn report_diagnostic(diagnostic: &ovo_harness::diagnostics::Diagnostic) {
    let prefix = match diagnostic.kind {
        ovo_harness::diagnostics::DiagnosticKind::Error => "Error",
        ovo_harness::diagnostics::DiagnosticKind::Warning => "Warning",
    };
    stderr_line(&format!("{prefix}: {}", diagnostic.message));
}

type SharedStartupErrors = Arc<Mutex<Vec<String>>>;

fn take_startup_errors(errors: &SharedStartupErrors) -> Vec<String> {
    std::mem::take(
        &mut *errors
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    )
}

fn report_startup_diagnostic(
    errors: &SharedStartupErrors,
    diagnostic: ovo_harness::diagnostics::Diagnostic,
) {
    if diagnostic.kind == ovo_harness::diagnostics::DiagnosticKind::Error {
        errors
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(diagnostic.message);
    } else {
        report_diagnostic(&diagnostic);
    }
}

fn flush_startup_errors(errors: &SharedStartupErrors) {
    for message in take_startup_errors(errors) {
        stderr_line(&format!("Error: {message}"));
    }
}

/// Render the host's terminal startup failure once. Missing session cwds
/// keep upstream's bare text; every other host error carries the `Error: `
/// prefix of the former fatal path.
fn render_startup_error(errors: &SharedStartupErrors, error: &ovo_host::HostError) {
    let mut reported = take_startup_errors(errors);
    if reported.is_empty() {
        reported.push(error.to_string());
    }
    let bare = match error {
        ovo_host::HostError::MissingSessionCwd(missing) => Some(missing.to_string()),
        _ => None,
    };
    for message in reported {
        if bare.as_deref() == Some(message.as_str()) {
            stderr_line(&message);
        } else {
            stderr_line(&format!("Error: {message}"));
        }
    }
}

#[cfg(feature = "test-faux")]
fn faux_provider_registration(frozen_ms: Option<i64>) -> ovo_host::ProviderRegistration {
    Arc::new(move |models| {
        let Some((script_models, responses)) = crate::test_faux::script_from_env()? else {
            return Ok(());
        };
        crate::test_faux::register(models, &script_models, &responses, frozen_ms)
    })
}

/// Map the parsed command line into the typed host session options. The
/// command line owns only this mapping; every assembly rule lives in
/// `ovo-host`.
fn host_options(
    args: &Args,
    cwd: &Path,
    agent: &ovo_config::AgentDir,
    sources: Arc<dyn ovo_session::Sources>,
    frozen_ms: Option<i64>,
) -> ovo_host::HostOptions {
    let _ = frozen_ms;
    let mut options = ovo_host::HostOptions::new(cwd.to_path_buf(), agent.clone(), sources);
    options.trust_override = args.project_trust_override;
    options.session.directory.clone_from(&args.session_dir);
    options.session.mode = if args.no_session {
        ovo_host::SessionMode::InMemory
    } else if let Some(session) = &args.session {
        ovo_host::SessionMode::Open(session.clone())
    } else if args.continue_ {
        ovo_host::SessionMode::Continue
    } else {
        ovo_host::SessionMode::Create
    };
    options.model.provider.clone_from(&args.provider);
    options.model.pattern.clone_from(&args.model);
    options.model.api_key.clone_from(&args.api_key);
    options.model.thinking = args.thinking;
    options
        .model
        .scope_patterns
        .clone_from(&args.models_patterns);
    options.tools.entries.clone_from(&args.tools);
    options.tools.none = args.no_tools;
    options.tools.exclude = args.exclude_tools.clone().unwrap_or_default();
    options.resources.no_context_files = args.no_context_files;
    options
        .resources
        .system_prompt
        .clone_from(&args.system_prompt);
    options
        .resources
        .append_system_prompt
        .clone_from(&args.append_system_prompt);
    options.resources.skill_paths.clone_from(&args.skill_paths);
    options.resources.no_skills = args.no_skills;
    options
        .resources
        .prompt_template_paths
        .clone_from(&args.prompt_template_paths);
    options.resources.no_prompt_templates = args.no_prompt_templates;
    #[cfg(feature = "test-faux")]
    options
        .providers
        .push(faux_provider_registration(frozen_ms));
    options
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
    runtime: &Arc<AgentSession>,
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
    runtime: &Arc<AgentSession>,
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
#[expect(clippy::indexing_slicing, reason = "unit tests assert fixed shapes")]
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

    #[test]
    fn fuzzy_filter_follows_upstream_token_rules() {
        let text = "openai gpt-6.2-sol";
        // Greedy subsequence, case-insensitive.
        assert!(fuzzy_matches(text, "sol"));
        assert!(fuzzy_matches(text, "SOL"));
        assert!(fuzzy_matches(text, "gpt62"));
        assert!(!fuzzy_matches(text, "xyz"));
        // Whitespace- and slash-separated tokens must all match.
        assert!(fuzzy_matches(text, "openai sol"));
        assert!(fuzzy_matches(text, "openai/sol"));
        assert!(!fuzzy_matches(text, "openai xyz"));
        // A whitespace-only query matches everything (unfiltered).
        assert!(fuzzy_matches(text, "   "));
        // The alphanumeric swap fallback: `sol6` does not subsequence-match
        // (no digit follows "sol"), but its swap `6sol` does.
        assert!(fuzzy_matches(text, "sol6"));
        assert!(fuzzy_matches(text, "6sol"));
        // The swap is whole-token: letters+digits+letters gets no fallback.
        assert!(!fuzzy_matches(text, "sol6x"));
        // Unicode lowercase applies before matching (Kelvin sign folds to k).
        let kelvin = "faux \u{212a}elvin";
        assert!(fuzzy_matches(kelvin, "kelvin"));
    }
}
