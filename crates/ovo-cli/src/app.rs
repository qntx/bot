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
use ovo_harness::{
    AgentSession, AgentSessionOptions, AgentSessionRuntime, CreatedSession, FactoryError,
    SessionFactory, SessionRequest,
};
use ovo_session::{CreateOptions, OpenOptions, SessionManager, SessionStore, SystemSources};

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

/// Agent directory resolution: upstream applies `--agent-dir` by setting the
/// variable to `resolve(expandTildePath(value))` — an absolute path, so the
/// resume command does not depend on the directory it runs in — and the
/// variable itself is fed through the env-value rules of
/// `OVO_CODING_AGENT_DIR`.
fn resolve_agent_dir(flag: Option<&str>, cwd: &Path) -> ovo_config::AgentDir {
    let home = home_dir();
    if let Some(flag) = flag {
        return ovo_config::AgentDir::new(ovo_config::paths::resolve(flag, cwd, &home));
    }
    ovo_config::AgentDir::resolve(std::env::var_os("OVO_CODING_AGENT_DIR").as_deref(), &home)
}

pub(crate) fn home_dir() -> PathBuf {
    std::env::var_os("HOME").map_or_default(PathBuf::from)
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
    let (argv, agent_dir_flag) = match crate::args::take_agent_dir_arg(&argv) {
        AgentDirArg::Ok { args, agent_dir } => (args, agent_dir),
        AgentDirArg::Error => {
            stderr_line("Error: --agent-dir requires a directory");
            return ExitCode::from(1);
        }
    };
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let agent = resolve_agent_dir(agent_dir_flag.as_deref(), &cwd);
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

/// Render the model-safe write error with the operator-facing details kept in
/// its source chain. Only persistence errors are chained: the other harness
/// variants already embed their source text in `Display`.
fn write_error_detail(error: &ovo_harness::WriteError) -> String {
    let mut detail = error.to_string();
    let mut source = std::error::Error::source(error);
    while let Some(source_error) = source {
        detail.push_str(": ");
        detail.push_str(&source_error.to_string());
        source = source_error.source();
    }
    detail
}

struct SelectedSession {
    manager: SessionManager,
}

/// `--session-dir` → env (`~`-expanded) → settings `sessionDir`; `None`
/// when none of them sets one — the store default is the caller's
/// fallback where the resolution needs one.
pub(crate) fn custom_session_dir(
    flag: Option<&str>,
    settings: &ovo_config::SettingsManager,
) -> Option<PathBuf> {
    if let Some(dir) = flag {
        return Some(ovo_config::paths::normalize(dir, &home_dir()));
    }
    if let Ok(dir) = std::env::var("OVO_CODING_AGENT_SESSION_DIR")
        && !dir.is_empty()
    {
        return Some(ovo_config::paths::normalize(&dir, &home_dir()));
    }
    settings.session_dir(&home_dir()).map(PathBuf::from)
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

/// A resolved session argument: the session file and whether it belongs
/// to the current working directory's project.
pub(crate) struct ResolvedSession {
    /// The session file path.
    pub path: PathBuf,
    /// False when the session was only found among another project's
    /// sessions.
    pub in_project: bool,
    /// The other project's cwd when `in_project` is false.
    pub other_cwd: Option<String>,
}

/// `<path|id>` resolution shared by `--session` and `ovo sessions delete`:
/// a path when `looks_like_path`, else exact id, id prefix among this
/// cwd's sessions, then exact id or prefix among all sessions.
pub(crate) fn resolve_session_arg(
    store: &SessionStore,
    cwd: &str,
    session_dir: Option<&Path>,
    session_arg: &str,
) -> Result<ResolvedSession, String> {
    if looks_like_path(session_arg) {
        return Ok(ResolvedSession {
            path: ovo_config::paths::resolve(session_arg, Path::new(cwd), &home_dir()),
            in_project: true,
            other_cwd: None,
        });
    }
    if let Some(path) = store.find_by_id(cwd, session_arg, session_dir) {
        return Ok(ResolvedSession {
            path,
            in_project: true,
            other_cwd: None,
        });
    }
    // main.ts L320-L322: exact id first, then prefix.
    let prefix_match = store
        .list(cwd, session_dir, None)
        .unwrap_or_default()
        .into_iter()
        .find(|entry| entry.id.starts_with(session_arg))
        .map(|entry| entry.path);
    if let Some(path) = prefix_match {
        return Ok(ResolvedSession {
            path,
            in_project: true,
            other_cwd: None,
        });
    }
    let all = store.list_all(session_dir, None).unwrap_or_default();
    if let Some(entry) = all
        .iter()
        .find(|entry| entry.id == session_arg)
        .or_else(|| all.iter().find(|entry| entry.id.starts_with(session_arg)))
    {
        return Ok(ResolvedSession {
            path: entry.path.clone(),
            in_project: false,
            other_cwd: Some(entry.cwd.clone()),
        });
    }
    Err(format!("No session found matching '{session_arg}'"))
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
    let resolved = resolve_session_arg(store, cwd, session_dir, session_arg).map_err(fatal)?;
    if !resolved.in_project {
        return Err(fatal(format!(
            "Session found in different project: {}. Forking a session into this directory is not available in ovo yet.",
            resolved.other_cwd.unwrap_or_default()
        )));
    }
    let mut options = OpenOptions::default();
    options.session_dir = session_dir.map(Path::to_path_buf);
    let manager = store
        .open(&resolved.path, options)
        .map_err(|e| fatal(e.to_string()))?;
    Ok(SelectedSession { manager })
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
        let message = ovo_harness::model::format_no_models_available_message(&package_dir());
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
    let (runtime, sources) = assemble_runtime(args, &cwd, frozen_ms, &executor, agent).await?;
    let Some(runtime) = runtime else {
        return Ok(ExitCode::from(1));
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
        let message = ovo_harness::model::format_no_models_available_message(&package_dir());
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
                    ovo_harness::PromptError::Persist(write) => write_error_detail(write),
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

/// Project-trust resolution for one directory (design §1.3): the
/// `--approve`/`--no-approve` override, then the stored decision, then the
/// global `defaultProjectTrust` policy; `ask` is denial in print mode, and
/// nothing is written or printed.
pub(crate) fn project_trust(
    cwd: &Path,
    trust_override: Option<bool>,
    trust_store: &ovo_config::TrustStore,
    default_policy: ovo_config::settings::DefaultProjectTrust,
) -> Result<bool, String> {
    let mut input = ovo_config::trust::TrustInput::new(cwd.to_path_buf(), home_dir());
    input.trust_override = trust_override;
    input.default_project_trust = default_policy;
    match ovo_config::trust::resolve_project_trust(&input, trust_store) {
        Ok(ovo_config::trust::TrustOutcome::Decided(trusted)) => Ok(trusted),
        // Print mode has no UI: an undecided project is untrusted.
        Ok(_) => Ok(false),
        // trust-manager.ts readTrustFile throws — an unreadable or invalid
        // trust store is a fatal startup error, never a silent denial.
        Err(error) => Err(error.to_string()),
    }
}

/// The string entries of a settings array key (`skills`/`prompts`):
/// non-strings drop out like upstream's typed settings validation.
fn settings_entries(
    document: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Vec<String> {
    document
        .get(key)
        .and_then(serde_json::Value::as_array)
        .map_or_else(Vec::new, |entries| {
            entries
                .iter()
                .filter_map(|entry| entry.as_str().map(str::to_owned))
                .collect()
        })
}

/// `collectSettingsDiagnostics` (settings-diagnostics.ts): the store's own
/// Display already carries upstream's text.
fn settings_diagnostics(
    manager: &mut ovo_config::SettingsManager,
) -> Vec<ovo_harness::diagnostics::Diagnostic> {
    manager
        .drain_errors()
        .iter()
        .map(|error| ovo_harness::diagnostics::Diagnostic::warning(error.to_string()))
        .collect()
}

/// Everything before the first prompt: clock sources, session selection,
/// and the runtime start. Trust, settings, resources, and model resolution
/// are scoped to the session cwd inside [`CliSessionFactory`], matching
/// upstream's `createAgentSessionRuntime` split (main.ts L810-L966).
/// The print path's startup-settings sequence, shared with the sessions
/// subcommands: the untrusted bootstrap load yields the trust policy,
/// project trust resolves against it, then the trusted cwd-scoped load.
pub(crate) struct StartupSettings {
    /// The trusted cwd-scoped settings.
    pub settings: ovo_config::SettingsManager,
    /// The resolved project trust.
    pub trusted: bool,
    /// The global default-project-trust policy.
    pub policy: ovo_config::settings::DefaultProjectTrust,
}

/// Load the startup settings for one working directory.
///
/// # Errors
/// Returns the trust-store failure (fatal upstream, never a silent
/// denial).
pub(crate) fn load_startup_settings(
    agent: &ovo_config::AgentDir,
    cwd: &Path,
    trust_override: Option<bool>,
) -> Result<StartupSettings, String> {
    let trust_store = ovo_config::TrustStore::new(agent);
    let bootstrap = ovo_config::SettingsManager::load(agent, cwd, false);
    let policy = bootstrap.default_project_trust();
    let trusted = project_trust(cwd, trust_override, &trust_store, policy)?;
    let settings = ovo_config::SettingsManager::load(agent, cwd, trusted);
    Ok(StartupSettings {
        settings,
        trusted,
        policy,
    })
}

async fn assemble_runtime(
    args: &Args,
    cwd: &Path,
    frozen_ms: Option<i64>,
    executor: &Arc<ovo_tools::LocalExecutor>,
    agent: &ovo_config::AgentDir,
) -> Result<(Option<AgentSessionRuntime>, Arc<dyn ovo_session::Sources>), RunError> {
    let sources = build_sources(frozen_ms);
    let store = SessionStore::new(agent.path(), Arc::clone(&sources));
    let cwd_string = cwd.to_string_lossy().into_owned();

    // Trust resolves before any project file is read; the policy comes from
    // the global settings only (an untrusted bootstrap load).
    let startup = load_startup_settings(agent, cwd, args.project_trust_override)
        .map_err(RunError::Message)?;
    let trusted = startup.trusted;
    let policy = startup.policy;
    let mut startup_settings = startup.settings;
    let mut startup_diagnostics = settings_diagnostics(&mut startup_settings);

    let session_dir = custom_session_dir(args.session_dir.as_deref(), &startup_settings)
        .or_else(|| store.default_session_dir(&cwd_string).ok());
    let selected = select_session(args, &store, &cwd_string, session_dir.as_deref(), &sources)?;
    let session_cwd = selected.manager.session().cwd().to_owned();

    // main.ts L752-L777: a persisted session whose stored working directory
    // no longer exists fails right after session selection, before the
    // factory builds anything. Print mode prints the error and exits 1.
    if let Err(missing) = ovo_session::assert_session_cwd_exists(&selected.manager, &cwd_string) {
        stderr_line(&missing.to_string());
        return Ok((None, sources));
    }

    let factory = Arc::new(CliSessionFactory {
        args: args.clone(),
        agent: agent.clone(),
        frozen_ms,
        executor: Arc::clone(executor),
        sources: Arc::clone(&sources),
        process_cwd: cwd_string,
        process_trusted: trusted,
        policy,
    });
    let request = SessionRequest::new(PathBuf::from(&session_cwd), selected.manager);
    let mut runtime = AgentSessionRuntime::start(store, factory, request)
        .await
        .map_err(|error| fatal(error.to_string()))?;

    // Diagnostics print after runtime creation in upstream order,
    // deduplicated by type+message, first wins: the startup settings
    // diagnostics first, then the unreported build diagnostics.
    startup_diagnostics.extend(runtime.take_unreported_diagnostics());
    for diagnostic in ovo_harness::diagnostics::deduplicate_diagnostics(startup_diagnostics) {
        let prefix = match diagnostic.kind {
            ovo_harness::diagnostics::DiagnosticKind::Error => "Error",
            ovo_harness::diagnostics::DiagnosticKind::Warning => "Warning",
        };
        stderr_line(&format!("{prefix}: {}", diagnostic.message));
    }

    Ok((Some(runtime), sources))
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

/// `applyHttpProxySettings` (http-dispatcher.ts L45-L50) as a pure snapshot:
/// the setting's proxy fills `HTTP_PROXY`/`HTTPS_PROXY` only where the
/// process environment does not already set them.
fn proxy_env_snapshot(
    proxy: &str,
    process_env: &[(String, String)],
) -> serde_json::Map<String, serde_json::Value> {
    let mut snapshot = serde_json::Map::new();
    for (key, value) in process_env {
        snapshot.insert(key.clone(), serde_json::Value::from(value.clone()));
    }
    for key in ["HTTP_PROXY", "HTTPS_PROXY"] {
        if !snapshot.contains_key(key) {
            snapshot.insert(key.to_owned(), serde_json::Value::from(proxy));
        }
    }
    snapshot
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

/// Build the model registry from the built-in providers over the auth.json
/// credential chain (runtime overrides → auth.json → models.json → env),
/// compose every models.json provider, plus the test-faux script
/// registration when the feature is on. Returns the startup diagnostics:
/// the `models.json error: …` warning and every composition error.
fn build_models(
    frozen_ms: Option<i64>,
    agent: &ovo_config::AgentDir,
    diagnostics: &mut Vec<ovo_harness::diagnostics::Diagnostic>,
    startup_settings: &ovo_config::SettingsManager,
) -> Result<
    (
        Arc<ovo_ai::models::Models>,
        Arc<ovo_ai::auth::store::RuntimeCredentials>,
    ),
    RunError,
> {
    let mut http_config = ovo_ai::http::client::HttpClientConfig::default();
    // `applyHttpProxySettings` (http-dispatcher.ts L45-L50): the setting
    // supplies the proxy only when the process environment does not;
    // ovo passes the pair into the client configuration instead of
    // mutating the process environment.
    if let Some(proxy) = startup_settings.http_proxy() {
        let process_env: Vec<(String, String)> = std::env::vars().collect();
        http_config.env = Some(proxy_env_snapshot(proxy.trim(), &process_env));
    }
    // `configureHttpDispatcher`: the idle timeout, `0` disabling it.
    if let Ok(idle) = startup_settings.http_idle_timeout_ms() {
        http_config.idle_timeout = if idle == 0.0 {
            None
        } else {
            Some(std::time::Duration::from_millis(
                ovo_config::settings::json_number_as_u64(idle),
            ))
        };
    }
    let http = ovo_ai::http::client::HttpClient::new(http_config);
    let env: Arc<dyn ovo_ai::auth::env::Env> = Arc::new(ovo_ai::auth::env::ProcessEnv);
    let runner: Arc<dyn ovo_ai::auth::config_value::CommandRunner> =
        Arc::new(ovo_ai::auth::resolve::ProcessCommandRunner::default());
    let cache = Arc::new(ovo_ai::auth::config_value::CommandCache::default());
    let auth_store = Arc::new(ovo_config::AuthStore::new(&agent.auth_path()));
    // pi writes `auth.json` = `{}` at startup; the store creates it on first
    // locked access, so startup performs one regardless of later use.
    drop(auth_store.list());
    let stored = ovo_harness::credentials::AuthStoreCredentials::new(
        auth_store,
        Arc::clone(&env),
        Arc::clone(&runner),
        Arc::clone(&cache),
    );
    let runtime_credentials = Arc::new(ovo_ai::auth::store::RuntimeCredentials::new(Box::new(
        stored,
    )));
    let credentials: Arc<dyn ovo_ai::auth::store::CredentialStore> =
        Arc::<ovo_ai::auth::store::RuntimeCredentials>::clone(&runtime_credentials);
    let mut create = CreateModelsOptions::default();
    create.env = Some(env);
    create.file_exists = Some(Arc::new(ovo_ai::auth::file_exists::ProcessFileExists));
    create.file_read = Some(Arc::new(ovo_ai::auth::file_exists::ProcessFileExists));
    create.credentials = Some(credentials);
    let models = ovo_ai::providers::builtin_models(create, &Arc::new(http))
        .map_err(|e| fatal(e.to_string()))?;

    // Extension-style providers register before the models.json overlay
    // composes, exactly like upstream's extension loading order.
    #[cfg(feature = "test-faux")]
    if let Some((script_models, responses)) = crate::test_faux::script_from_env().map_err(fatal)? {
        crate::test_faux::register(&models, &script_models, &responses, frozen_ms)
            .map_err(fatal)?;
    }
    let _ = frozen_ms;

    let load = ovo_config::ModelsConfig::load(&agent.models_path());
    for diagnostic in ovo_harness::providers::compose_providers(
        &models,
        &load,
        &runner,
        &cache,
        &std::collections::BTreeMap::new(),
    ) {
        diagnostics.push(diagnostic);
    }

    Ok((models, runtime_credentials))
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

/// The CLI's `CreateAgentSessionRuntimeFactory` (main.ts L810-L966):
/// everything downstream of session selection is scoped to the session's
/// own cwd, so a replacement session rebuilds trust, settings, resources,
/// and models for that cwd.
struct CliSessionFactory {
    args: Args,
    agent: ovo_config::AgentDir,
    frozen_ms: Option<i64>,
    executor: Arc<ovo_tools::LocalExecutor>,
    sources: Arc<dyn ovo_session::Sources>,
    process_cwd: String,
    process_trusted: bool,
    policy: ovo_config::settings::DefaultProjectTrust,
}

impl SessionFactory for CliSessionFactory {
    fn create(
        &self,
        request: SessionRequest,
    ) -> futures::future::BoxFuture<'_, Result<CreatedSession, FactoryError>> {
        Box::pin(async move {
            self.build(request).await.map_err(|error| {
                let boxed: FactoryError = Box::new(error);
                boxed
            })
        })
    }
}

impl CliSessionFactory {
    async fn build(&self, request: SessionRequest) -> Result<CreatedSession, RunError> {
        let args = &self.args;
        let agent = &self.agent;
        let session_cwd = request.cwd.to_string_lossy().into_owned();
        let trust_store = ovo_config::TrustStore::new(agent);

        // The same trust function applies again to the session cwd (a
        // `--session` from another project).
        let session_trusted = if session_cwd == self.process_cwd {
            self.process_trusted
        } else {
            project_trust(
                &request.cwd,
                args.project_trust_override,
                &trust_store,
                self.policy,
            )
            .map_err(RunError::Message)?
        };
        let mut settings = ovo_config::SettingsManager::load(agent, &request.cwd, session_trusted);
        let mut diagnostics = settings_diagnostics(&mut settings);

        // Resource loading (DefaultResourceLoader.reload): context files,
        // system prompts, skills, and prompt templates resolve against the
        // session working directory under its own trust state. The warnings
        // print where upstream's reload console.errors fire inside
        // createAgentSession.
        let mut resource_options = ovo_harness::resources::ResourceOptions::new(
            &request.cwd,
            agent.path(),
            &home_dir(),
            session_trusted,
        );
        resource_options.global_skills = settings_entries(settings.global_settings(), "skills");
        resource_options.project_skills = settings_entries(settings.project_settings(), "skills");
        resource_options.global_prompts = settings_entries(settings.global_settings(), "prompts");
        resource_options.project_prompts = settings_entries(settings.project_settings(), "prompts");
        resource_options.no_context_files = args.no_context_files;
        resource_options
            .system_prompt
            .clone_from(&args.system_prompt);
        resource_options
            .append_system_prompt
            .clone_from(&args.append_system_prompt);
        resource_options.skill_paths.clone_from(&args.skill_paths);
        resource_options.no_skills = args.no_skills;
        resource_options
            .prompt_template_paths
            .clone_from(&args.prompt_template_paths);
        resource_options.no_prompt_templates = args.no_prompt_templates;
        let resources = ovo_harness::resources::load_resources(&resource_options);

        validate_flag_combinations(args)?;

        let (models, runtime_credentials) =
            build_models(self.frozen_ms, agent, &mut diagnostics, &settings)?;

        let resolved = resolve_cli_model(args, &models).await?;

        // Model scope: `--models` overrides `enabledModels`; resolution runs
        // over the available models only (design §1.10).
        let patterns = args
            .models_patterns
            .clone()
            .or_else(|| settings.enabled_models());
        let scoped_models = if let Some(patterns) = patterns
            && !patterns.is_empty()
        {
            // main.ts never catches a modelRuntime.getAvailable failure: an
            // auth store or probe error here is a fatal startup error.
            let available = models
                .get_available(None)
                .await
                .map_err(|error| RunError::Message(error.to_string()))?;
            let scope = ovo_harness::model::resolve_model_scope(&patterns, &available);
            for diagnostic in scope.diagnostics {
                diagnostics.push(ovo_harness::diagnostics::Diagnostic::warning(
                    diagnostic.message,
                ));
            }
            scope.scoped_models
        } else {
            Vec::new()
        };

        let session = build_session(
            args,
            &session_cwd,
            RuntimeParts {
                executor: &self.executor,
                sources: &self.sources,
                models,
                resolved,
                manager: request.manager,
                settings,
                scoped_models,
                runtime_credentials: &runtime_credentials,
                resources: &resources,
                agent: &self.agent,
            },
        )
        .await?;
        Ok(CreatedSession::new(session, diagnostics))
    }
}

/// The model and thinking level resolved from the CLI flags.
struct ResolvedModel {
    model: Option<Model>,
    thinking: Option<ModelThinkingLevel>,
}

/// Assemble `AgentSessionOptions` from the resolved pieces and construct the
/// session. main.ts L939-L942: with a CLI thinking level and a model, re-set
/// the runtime's own (clamped) level so the session records it.
/// The assembled pieces `build_runtime` consumes, grouped so the runtime
/// constructor reads like upstream's single createAgentSession call.
struct RuntimeParts<'a> {
    executor: &'a Arc<ovo_tools::LocalExecutor>,
    sources: &'a Arc<dyn ovo_session::Sources>,
    models: Arc<ovo_ai::models::Models>,
    resolved: ResolvedModel,
    manager: SessionManager,
    settings: ovo_config::SettingsManager,
    scoped_models: Vec<ovo_harness::model::ScopedModel>,
    runtime_credentials: &'a Arc<ovo_ai::auth::store::RuntimeCredentials>,
    resources: &'a ovo_harness::resources::Resources,
    agent: &'a ovo_config::AgentDir,
}

async fn build_session(
    args: &Args,
    session_cwd: &str,
    parts: RuntimeParts<'_>,
) -> Result<AgentSession, RunError> {
    let RuntimeParts {
        executor,
        sources,
        models,
        resolved,
        manager,
        settings,
        scoped_models,
        runtime_credentials,
        resources,
        agent,
    } = parts;
    let tools = parse_tools_option(args.tools.clone(), args.no_tools)
        .map_err(|e| fatal(format!("--tools: {e}")))?;
    let executor_clone: Arc<ovo_tools::LocalExecutor> = Arc::clone(executor);
    let trait_executor: Arc<dyn ovo_tools::Executor> = executor_clone;
    let mut options = AgentSessionOptions::new(
        PathBuf::from(session_cwd),
        Arc::clone(&models),
        settings,
        trait_executor,
        Arc::new(TokioSpawn),
        Arc::clone(sources),
        package_dir(),
    );
    options.model = resolved.model.clone();
    options.thinking_level = resolved.thinking;
    options.tools = tools;
    options.exclude_tools = args.exclude_tools.clone().unwrap_or_default();
    options.scoped_models = scoped_models;
    options.home = home_dir();
    options.shell_bin_dir = Some(agent.path().join("bin"));

    // `--api-key` becomes a non-persistent runtime override on the resolved
    // model's provider, exactly where main.ts L907-L915 sets it.
    if let Some(key) = &args.api_key
        && let Some(model) = &resolved.model
    {
        use secrecy::ExposeSecret as _;
        runtime_credentials
            .set_runtime_api_key(model.provider.as_str(), key.expose_secret())
            .await;
    }

    options.context_files.clone_from(&resources.context_files);
    options.custom_prompt.clone_from(&resources.custom_prompt);
    options
        .append_system_prompt
        .clone_from(&resources.append_system_prompt);
    options.skills.clone_from(&resources.skills);
    options.prompt_templates.clone_from(&resources.templates);
    // Upstream's resource warnings print inside createAgentSession's
    // reload, before the diagnostics collected so far.
    for warning in &resources.warnings {
        stderr_line(&format!("Warning: {warning}"));
    }

    let session = AgentSession::new(options, manager).await.map_err(|e| {
        fatal(match e {
            ovo_harness::CreateError::Persist(write) => write_error_detail(&write),
            other => other.to_string(),
        })
    })?;
    if resolved.thinking.is_some() && session.model().is_some() {
        let level = session.thinking_level();
        session.set_thinking_level(level).await;
    }
    Ok(session)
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

    #[test]
    fn agent_dir_flag_resolves_to_an_absolute_path() {
        // Upstream agent-dir-arg.test.ts `applyAgentDirArg`: "sets an
        // absolute path, so a resume command does not depend on the
        // directory it runs in".
        let cwd = std::env::current_dir().expect("cwd");
        let relative = resolve_agent_dir(Some("relative/agent"), &cwd);
        assert_eq!(relative.path(), cwd.join("relative/agent"));
        let tilde = resolve_agent_dir(Some("~/custom-agent"), &cwd);
        assert_eq!(tilde.path(), home_dir().join("custom-agent"));
    }

    #[test]
    fn proxy_env_snapshot_fills_only_unset_proxy_variables() {
        let snapshot = proxy_env_snapshot(
            "http://proxy:8080",
            &[("HTTP_PROXY".to_owned(), "http://process:1".to_owned())],
        );
        assert_eq!(
            snapshot
                .get("HTTP_PROXY")
                .and_then(serde_json::Value::as_str),
            Some("http://process:1")
        );
        assert_eq!(
            snapshot
                .get("HTTPS_PROXY")
                .and_then(serde_json::Value::as_str),
            Some("http://proxy:8080")
        );
        let empty = proxy_env_snapshot("http://proxy:8080", &[]);
        assert_eq!(
            empty.get("HTTP_PROXY").and_then(serde_json::Value::as_str),
            Some("http://proxy:8080")
        );
    }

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
