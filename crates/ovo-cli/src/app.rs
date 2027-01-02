// Ported from earendil-works/pi packages/coding-agent/src/cli/list-models.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/main.ts (MIT).
// Ported from earendil-works/pi packages/tui/src/fuzzy.ts (MIT).
//! `ca/main.ts` — mode decision, argument-to-host mapping, `--list-models`
//! output, print-mode startup, and process exit codes.

use std::io::IsTerminal;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use ovo_ai::text::{is_js_whitespace, js_trim};
use ovo_ai::types::model::Model;
use ovo_rpc::rpc::{CatalogStartup, Startup};
use ovo_session::SystemSources;

use crate::args::{AgentDirArg, Args, DiagnosticKind, Mode};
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

/// JSON always prints. Text follows `resolveAppMode`’s flag and terminal rules.
#[must_use]
const fn print_mode(
    mode: Option<Mode>,
    print_flag: bool,
    stdin_is_terminal: bool,
    stdout_is_terminal: bool,
) -> bool {
    matches!(mode, Some(Mode::Json)) || print_flag || !stdin_is_terminal || !stdout_is_terminal
}

const INTERACTIVE_MESSAGE: &str =
    "Interactive mode is not available in ovo yet. Use -p \"<prompt>\".";

/// Run the process; the return value is the process exit code.
pub(crate) async fn run() -> ExitCode {
    let (argv, agent_dir_flag) = match crate::args::process_args() {
        AgentDirArg::Ok { args, agent_dir } => (args, agent_dir),
        AgentDirArg::Error(message) => {
            stderr_line(&format!("Error: {message}"));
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
            "update" => return crate::auth::run_update(rest, &agent, &cwd).await,
            "auth" => return crate::auth::run_auth(rest, &agent, &cwd).await,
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
        let extensions = match linked_extensions() {
            Ok(extensions) => extensions,
            Err(error) => {
                stderr_line(&format!("Error: {error}"));
                return ExitCode::from(1);
            }
        };
        let runner = ovo_ext::Runner::load_with_disabled(extensions, &[]).await;
        for diagnostic in runner.diagnostics() {
            stderr_line(&format!("Warning: {diagnostic}"));
        }
        stdout_write(&crate::help::help_text(runner.flags()));
        return ExitCode::SUCCESS;
    }
    if let Some(input) = &args.export {
        return crate::export::run(input, args.messages.first().map(String::as_str), &cwd);
    }

    match run_session(&args, &agent, &cwd).await {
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
    let trimmed = js_trim(query);
    if trimmed.is_empty() {
        return true;
    }
    let text_lower: Vec<u16> = text.to_lowercase().encode_utf16().collect();
    trimmed
        .split(|c: char| is_js_whitespace(c) || c == '/')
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
async fn list_models(models: &Arc<ovo_ai::models::Models>, search: Option<&str>) -> String {
    let available = models.get_available(None).await.unwrap_or_default();
    if available.is_empty() {
        let message =
            ovo_harness::model::format_no_models_available_message(&ovo_host::package_dir());
        stderr_line(&format!("Warning: {message}"));
        return format!("{message}\n");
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
        if filtered.is_empty() {
            return format!("No models matching \"{search}\"\n");
        }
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
    out
}

enum Input {
    Prompts(Vec<ovo_rpc::PrintPrompt>),
    Rpc {
        signals: futures::stream::BoxStream<'static, ovo_rpc::rpc::ShutdownSignal>,
        output: Box<dyn std::io::Write + Send>,
    },
}

fn rpc_input() -> std::io::Result<Input> {
    #[cfg(unix)]
    {
        use std::os::fd::AsFd as _;
        // A blocked RPC write must not hold Rust's global stdout lock at exit.
        let output = std::fs::File::from(std::io::stdout().as_fd().try_clone_to_owned()?);
        Ok(Input::Rpc {
            signals: Box::pin(ovo_rpc::rpc::shutdown_signals()?),
            output: Box::new(output),
        })
    }
    #[cfg(not(unix))]
    Ok(Input::Rpc {
        signals: Box::pin(futures::stream::pending()),
        output: Box::new(std::io::stdout()),
    })
}

async fn prepare_prompts(
    args: &Args,
    stdin_is_terminal: bool,
    cwd: &Path,
) -> Result<Vec<ovo_rpc::PrintPrompt>, RunError> {
    let stdin_content = read_piped_stdin(stdin_is_terminal)
        .map_err(|error| fatal(format!("Could not read stdin: {error}")))?;
    let processed = process_file_arguments(&args.file_args, cwd)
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

    let mut prompts = Vec::new();
    if let Some(initial) = initial {
        prompts.push(ovo_rpc::PrintPrompt::new(initial, processed.images));
    }
    for message in &messages {
        prompts.push(ovo_rpc::PrintPrompt::new(message.clone(), Vec::new()));
    }
    Ok(prompts)
}

async fn validate_terminal_flags(unknown_flags: &[ovo_ext::PendingFlag]) -> Result<bool, RunError> {
    if unknown_flags.is_empty() {
        return Ok(true);
    }
    let extensions = linked_extensions().map_err(fatal)?;
    let mut runner = ovo_ext::Runner::load_with_disabled(extensions, &[]).await;
    if let Err(errors) = runner.resolve_flags(unknown_flags) {
        for diagnostic in runner.diagnostics() {
            stderr_line(&format!("Warning: {diagnostic}"));
        }
        print_host_error(&ovo_host::HostError::ExtensionFlags(errors));
        return Ok(false);
    }
    Ok(true)
}

fn validate_session_flags(args: &Args) -> Result<(), RunError> {
    if args.fork.is_some() {
        let mut conflicts = Vec::new();
        if args.session.is_some() {
            conflicts.push("--session");
        }
        if args.continue_ {
            conflicts.push("--continue");
        }
        if args.no_session {
            conflicts.push("--no-session");
        }
        if !conflicts.is_empty() {
            return Err(fatal(format!(
                "--fork cannot be combined with {}",
                conflicts.join(", ")
            )));
        }
    }
    if args.session_id.is_some() {
        let mut conflicts = Vec::new();
        if args.session.is_some() {
            conflicts.push("--session");
        }
        if args.continue_ {
            conflicts.push("--continue");
        }
        if !conflicts.is_empty() {
            return Err(fatal(format!(
                "--session-id cannot be combined with {}",
                conflicts.join(", ")
            )));
        }
    }
    if let Some(name) = &args.name
        && js_trim(name).is_empty()
    {
        return Err(fatal("--name requires a non-empty value"));
    }
    Ok(())
}

async fn await_rpc_startup(task: tokio::task::JoinHandle<Startup>) -> Startup {
    #[cfg(feature = "test-faux")]
    if std::env::var_os("OVO_TEST_RPC_HOLD_HANDOFF").is_some() {
        std::future::pending::<()>().await;
    }
    match task.await {
        Ok(result) => result,
        Err(error) => {
            stderr_line(&format!("Error: RPC startup task failed: {error}"));
            Startup::Failure
        }
    }
}

async fn run_session(
    args: &Args,
    agent: &ovo_config::AgentDir,
    cwd: &Path,
) -> Result<ExitCode, RunError> {
    validate_session_flags(args)?;
    let input = if args.mode == Some(Mode::Rpc) {
        if !args.file_args.is_empty() {
            return Err(fatal("@file arguments are not supported in RPC mode"));
        }
        rpc_input().map_err(|error| fatal(error.to_string()))?
    } else {
        let terminal = std::io::stdin().is_terminal();
        if !print_mode(
            args.mode,
            args.print,
            terminal,
            std::io::stdout().is_terminal(),
        ) {
            if !validate_terminal_flags(&args.unknown_flags).await? {
                return Ok(ExitCode::from(1));
            }
            stderr_line(INTERACTIVE_MESSAGE);
            return Ok(ExitCode::from(1));
        }
        Input::Prompts(prepare_prompts(args, terminal, cwd).await?)
    };

    #[cfg(feature = "test-faux")]
    let frozen_ms = std::env::var("OVO_TEST_CLOCK_MS")
        .ok()
        .and_then(|v| v.parse::<i64>().ok());
    #[cfg(not(feature = "test-faux"))]
    let frozen_ms: Option<i64> = None;
    let executor = Arc::new(ovo_tools::LocalExecutor::new());
    let extensions = linked_extensions().map_err(fatal)?;
    let mut host = host_options(args, cwd, agent, build_sources(frozen_ms), frozen_ms);
    host.extensions = extensions;
    host.extension_flags.clone_from(&args.unknown_flags);
    let host_executor: Arc<dyn ovo_tools::Executor> =
        Arc::<ovo_tools::LocalExecutor>::clone(&executor);
    #[cfg(unix)]
    let commands = Arc::clone(&host.command_runner);
    let refresh = catalog_startup(
        args.offline,
        std::env::var_os("PI_OFFLINE").is_some(),
        std::env::var("OVO_OFFLINE").ok().as_deref(),
    );
    let list_models_arg = args.list_models.clone();
    let prompts = match input {
        Input::Prompts(prompts) => prompts,
        Input::Rpc { signals, output } => {
            #[cfg(unix)]
            let signals = futures::StreamExt::inspect(signals, |_| commands.shutdown());
            #[cfg(all(unix, feature = "test-faux"))]
            let signals = futures::StreamExt::inspect(signals, |signal| {
                if std::env::var_os("OVO_TEST_RPC_SIGNALS").is_some() {
                    stderr_line(&format!("{signal:?}"));
                }
            });
            let outcome = ovo_rpc::rpc::run_rpc_mode(
                move |ui| {
                    host.ui = ui;
                    let startup = start_session(host, host_executor, list_models_arg, refresh);
                    // Host startup includes synchronous configuration reads.
                    let task = tokio::task::spawn_blocking(move || {
                        tokio::runtime::Handle::current().block_on(startup)
                    });
                    await_rpc_startup(task)
                },
                executor,
                tokio::runtime::Handle::current(),
                tokio::io::stdin(),
                output,
                signals,
                stderr_line,
            )
            .await;
            force_exit(outcome);
        }
    };
    let startup = start_session(host, host_executor, list_models_arg, refresh);
    let runtime = match startup.await {
        Startup::Session(runtime, _) => runtime,
        Startup::Failure => return Ok(ExitCode::FAILURE),
        Startup::Listing(text) => {
            stdout_write(&text);
            return Ok(ExitCode::SUCCESS);
        }
    };
    let force_exit: ovo_rpc::ForceExit = Arc::new(|code| force_exit(code));
    let outcome = ovo_rpc::run_print_mode(ovo_rpc::PrintModeInput::new(
        runtime,
        executor,
        tokio::runtime::Handle::current(),
        if args.mode == Some(Mode::Json) {
            ovo_rpc::PrintMode::Json
        } else {
            ovo_rpc::PrintMode::Text
        },
        prompts,
        ovo_rpc::PrintStreams::process(),
        force_exit,
    ))
    .await;
    Ok(ExitCode::from(outcome.exit_code))
}

pub(crate) fn is_offline_env(pi_offline_present: bool, ovo_offline: Option<&str>) -> bool {
    pi_offline_present
        || ovo_offline.is_some_and(|value| {
            value == "1" || value.eq_ignore_ascii_case("true") || value.eq_ignore_ascii_case("yes")
        })
}

pub(crate) fn is_offline(offline_flag: bool) -> bool {
    offline_flag
        || is_offline_env(
            std::env::var_os("PI_OFFLINE").is_some(),
            std::env::var("OVO_OFFLINE").ok().as_deref(),
        )
}

fn catalog_startup(
    offline: bool,
    pi_offline_present: bool,
    ovo_offline: Option<&str>,
) -> CatalogStartup {
    if offline || is_offline_env(pi_offline_present, ovo_offline) {
        CatalogStartup::RestoreOnly
    } else {
        CatalogStartup::Refresh
    }
}

async fn start_session(
    host: ovo_host::HostOptions,
    executor: Arc<dyn ovo_tools::Executor>,
    list: Option<crate::args::ListModels>,
    refresh: CatalogStartup,
) -> Startup {
    // The callback owns warnings. Terminal errors are also the returned
    // value, so print that value once after startup fails.
    let started = ovo_host::start(host, executor, move |diagnostic| {
        if diagnostic.kind == ovo_harness::diagnostics::DiagnosticKind::Warning {
            stderr_line(&diagnostic.to_string());
        }
    })
    .await;
    let runtime = match started {
        Ok(runtime) => runtime,
        Err(error) => {
            print_host_error(&error);
            return Startup::Failure;
        }
    };
    let session = runtime.session();

    // `--list-models` runs after runtime creation exactly like upstream
    // (main.ts L955-L968) and exits 0 regardless of model availability.
    if let Some(mode) = &list {
        let search = match mode {
            crate::args::ListModels::Bare => None,
            crate::args::ListModels::Query(query) => Some(query.as_str()),
        };
        let listing = list_models(session.models(), search).await;
        runtime.dispose().await;
        return Startup::Listing(listing);
    }

    if session.model().is_none() {
        let message =
            ovo_harness::model::format_no_models_available_message(&ovo_host::package_dir());
        stderr_line(&message);
        runtime.dispose().await;
        return Startup::Failure;
    }
    if let Some(fallback) = session.model_fallback_message() {
        stderr_line(&format!("Warning: {fallback}"));
    }

    Startup::Session(runtime, refresh)
}

/// RPC stdin and pending writes can block runtime teardown indefinitely.
#[expect(
    clippy::exit,
    reason = "exit on repeated signals or after RPC teardown without joining blocked stdio"
)]
#[expect(
    clippy::disallowed_methods,
    reason = "exit on repeated signals or after RPC teardown without joining blocked stdio"
)]
fn force_exit(code: u8) -> ! {
    std::process::exit(i32::from(code));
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

/// Print the typed startup failure once. Missing session cwds keep
/// upstream's bare text; every other host error carries the fatal prefix.
fn print_host_error(error: &ovo_host::HostError) {
    if let ovo_host::HostError::ExtensionFlags(errors) = error {
        for err in errors {
            stderr_line(&format!("Error: {err}"));
        }
    } else if matches!(
        error,
        ovo_host::HostError::MissingSessionCwd(_) | ovo_host::HostError::SessionSelection(_)
    ) {
        stderr_line(&error.to_string());
    } else {
        stderr_line(&format!("Error: {error}"));
    }
}

#[cfg_attr(
    not(feature = "test-faux"),
    expect(
        clippy::unnecessary_wraps,
        reason = "the test-faux build loads linked test extensions fallibly from the environment"
    )
)]
fn linked_extensions() -> Result<Vec<Arc<dyn ovo_ext::Extension>>, String> {
    #[cfg(feature = "test-faux")]
    {
        crate::test_faux::extensions_from_env()
    }
    #[cfg(not(feature = "test-faux"))]
    {
        Ok(Vec::new())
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
    #[cfg(unix)]
    if args.mode == Some(Mode::Rpc) {
        options.command_runner = Arc::new(ovo_ai::auth::resolve::ProcessCommandRunner::scoped());
    }
    options.trust_override = args.project_trust_override;
    options.mode = match args.mode {
        Some(Mode::Rpc) => ovo_host::Mode::Rpc,
        Some(Mode::Json) => ovo_host::Mode::Json,
        Some(Mode::Text) | None => ovo_host::Mode::Print,
    };
    options.session.directory.clone_from(&args.session_dir);
    options.session.session_id.clone_from(&args.session_id);
    options.session.name.clone_from(&args.name);
    options.session.mode = if args.no_session {
        ovo_host::SessionMode::InMemory
    } else if let Some(fork) = &args.fork {
        ovo_host::SessionMode::Fork(fork.clone())
    } else if let Some(session) = &args.session {
        ovo_host::SessionMode::Open(session.clone())
    } else if args.continue_ {
        ovo_host::SessionMode::Continue
    } else if let Some(session_id) = &args.session_id {
        ovo_host::SessionMode::ExactId(session_id.clone())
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
    options.tools.no_builtin = args.no_builtin_tools;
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
    {
        options.catalog_base_url = std::env::var("OVO_TEST_CATALOG_BASE_URL").ok();
        options
            .providers
            .push(faux_provider_registration(frozen_ms));
    }
    options
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_flag_and_environment() {
        let args = crate::args::parse_args(&["--offline".into()]);
        assert_eq!(
            catalog_startup(args.offline, false, None),
            CatalogStartup::RestoreOnly
        );
        assert_eq!(
            catalog_startup(false, true, None),
            CatalogStartup::RestoreOnly
        );
        for value in ["1", "TrUe", "YES"] {
            assert_eq!(
                catalog_startup(false, false, Some(value)),
                CatalogStartup::RestoreOnly
            );
        }
        for value in [None, Some("0"), Some("false"), Some("no")] {
            assert_eq!(
                catalog_startup(false, false, value),
                CatalogStartup::Refresh
            );
        }
    }

    #[test]
    fn only_json_forces_print_with_two_terminals() {
        assert!(!print_mode(None, false, true, true));
        assert!(print_mode(Some(Mode::Text), true, true, true));
        assert!(!print_mode(Some(Mode::Text), false, true, true));
        assert!(print_mode(Some(Mode::Json), false, true, true));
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
        // UTF-16 subsequence matching across astral characters.
        assert!(fuzzy_matches("faux 🦀-1", "🦀1"));
        assert!(!fuzzy_matches("faux 🦀-1", "🦀2"));
        assert_js_whitespace_rules();
    }

    fn assert_js_whitespace_rules() {
        // NEL (U+0085) is not JS whitespace: it neither splits nor trims.
        assert!(!fuzzy_matches("faux faux-1", "faux\u{0085}1"));
        assert!(!fuzzy_matches("faux faux-1", "\u{0085}"));
        assert!(!fuzzy_matches("faux faux-1", "\u{0085}faux\u{0085}"));
        // BOM (U+FEFF) is JS whitespace: it trims and splits tokens.
        assert!(fuzzy_matches("faux faux-1", "\u{feff}"));
        assert!(fuzzy_matches(
            "faux faux-1",
            "\u{feff}faux\u{feff}1\u{feff}"
        ));
        for c in '\0'..=char::MAX {
            let js = is_js_whitespace(c);
            if c.is_whitespace() || js {
                assert_eq!(
                    fuzzy_matches("faux faux-1", &format!("faux{c}1")),
                    js,
                    "split mismatch for U+{:04X}",
                    u32::from(c)
                );
                assert_eq!(
                    fuzzy_matches("faux faux-1", &c.to_string()),
                    js,
                    "trim mismatch for U+{:04X}",
                    u32::from(c)
                );
            }
        }
    }
}
