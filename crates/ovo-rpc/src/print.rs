//! `/// parity: JSON-MODE` — text and JSON print modes.

use std::io::Write;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use futures::channel::oneshot;
use futures::future::BoxFuture;
use ovo_harness::{AgentSession, AgentSessionRuntime, RebindSession, SessionEvent};
use tokio::sync::{mpsc, watch};

use crate::event_json::to_json_event;
use crate::output::{StdoutWriteError, StdoutWriter};

/// The print output mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrintMode {
    /// Final assistant text only.
    Text,
    /// Session events as JSON lines.
    Json,
}

/// One prepared prompt. Images are valid only on the initial prompt; the
/// caller owns that input rule.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct PrintPrompt {
    /// Prompt text.
    pub text: String,
    /// Image attachments.
    pub images: Vec<ovo_ai::types::content::ImageContent>,
}

impl PrintPrompt {
    /// Build one prepared prompt.
    #[must_use]
    pub const fn new(text: String, images: Vec<ovo_ai::types::content::ImageContent>) -> Self {
        Self { text, images }
    }
}

/// Process streams used by the mode. They are injectable so write failures
/// are testable without relying on a platform pipe.
#[non_exhaustive]
pub struct PrintStreams {
    /// Standard output.
    pub stdout: Box<dyn Write + Send>,
    /// Standard error.
    pub stderr: Box<dyn Write + Send>,
}

impl std::fmt::Debug for PrintStreams {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PrintStreams")
            .finish_non_exhaustive()
    }
}

impl PrintStreams {
    /// Build streams from their writers.
    #[must_use]
    pub fn new(stdout: Box<dyn Write + Send>, stderr: Box<dyn Write + Send>) -> Self {
        Self { stdout, stderr }
    }

    /// The process standard streams.
    #[must_use]
    pub fn process() -> Self {
        Self::new(Box::new(std::io::stdout()), Box::new(std::io::stderr()))
    }
}

/// Process-forced exit action used only by a repeated signal.
pub type ForceExit = Arc<dyn Fn(u8) -> ! + Send + Sync>;

/// Everything the print loop needs from its host.
#[non_exhaustive]
pub struct PrintModeInput {
    /// The started session runtime; the mode owns and disposes it.
    pub runtime: AgentSessionRuntime,
    /// The executor whose tracked tool children are killed on a signal.
    pub executor: Arc<ovo_tools::LocalExecutor>,
    /// Runtime handle that owns the signal and writer tasks.
    pub task_handle: tokio::runtime::Handle,
    /// Output mode.
    pub mode: PrintMode,
    /// Prepared prompts in order.
    pub prompts: Vec<PrintPrompt>,
    /// Output streams.
    pub streams: PrintStreams,
    /// Forced exit action for a repeated signal.
    pub force_exit: ForceExit,
}

impl std::fmt::Debug for PrintModeInput {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PrintModeInput")
            .field("mode", &self.mode)
            .field("prompts", &self.prompts)
            .finish_non_exhaustive()
    }
}

impl PrintModeInput {
    /// Bundle the print-mode inputs.
    #[must_use]
    pub fn new(
        runtime: AgentSessionRuntime,
        executor: Arc<ovo_tools::LocalExecutor>,
        task_handle: tokio::runtime::Handle,
        mode: PrintMode,
        prompts: Vec<PrintPrompt>,
        streams: PrintStreams,
        force_exit: ForceExit,
    ) -> Self {
        Self {
            runtime,
            executor,
            task_handle,
            mode,
            prompts,
            streams,
            force_exit,
        }
    }
}

/// The process result after the streams have been flushed and the runtime
/// disposed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrintOutcome {
    /// Process exit code.
    pub exit_code: u8,
}

type SharedSession = Arc<Mutex<Arc<AgentSession>>>;
type SharedStderr = Arc<Mutex<Box<dyn Write + Send>>>;

fn shared_session(session: &Arc<AgentSession>) -> SharedSession {
    Arc::new(Mutex::new(Arc::clone(session)))
}

fn current_session(session: &SharedSession) -> Arc<AgentSession> {
    Arc::clone(
        &session
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    )
}

fn replace_current_session(slot: &SharedSession, session: Arc<AgentSession>) {
    *slot
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = session;
}

fn stderr_line(stderr: &SharedStderr, message: &str) {
    let mut stderr = stderr
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    drop(writeln!(stderr, "{message}"));
    drop(stderr.flush());
}

fn write_stderr(stderr: &SharedStderr, text: &str) {
    let mut stderr = stderr
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    drop(write!(stderr, "{text}"));
    drop(stderr.flush());
}

fn write_diagnostic(stderr: &SharedStderr, diagnostic: &ovo_harness::diagnostics::Diagnostic) {
    let prefix = match diagnostic.kind {
        ovo_harness::diagnostics::DiagnosticKind::Error => "Error",
        ovo_harness::diagnostics::DiagnosticKind::Warning => "Warning",
    };
    stderr_line(stderr, &format!("{prefix}: {}", diagnostic.message));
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

/// A terminal forwarding, projection, serialization, write, or task failure.
#[derive(Debug, thiserror::Error)]
enum ForwardError {
    /// The event violated a projection invariant.
    #[error(transparent)]
    Projection(#[from] crate::JsonEventError),
    /// The projected record could not serialize.
    #[error(transparent)]
    Serialize(#[from] ovo_ai::json::JsonError),
    /// Stdout failed permanently.
    #[error(transparent)]
    Stdout(#[from] StdoutWriteError),
    /// The forwarding task could not be joined.
    #[error("event forwarding task failed to join: {0}")]
    Join(String),
}

enum ForwarderCommand {
    Replace {
        receiver: mpsc::Receiver<SessionEvent>,
        done: oneshot::Sender<()>,
    },
    /// Unsubscribe and drain every already accepted event. The forwarder
    /// stays alive so its writer can be joined through `Finish` later.
    Close {
        done: oneshot::Sender<()>,
    },
    Finish,
}

struct ForwarderShutdown {
    result: Result<(), ForwardError>,
    writer: Option<StdoutWriter>,
}

struct EventForwarder {
    commands: mpsc::Sender<ForwarderCommand>,
    task: tokio::task::JoinHandle<ForwarderShutdown>,
    failures: watch::Receiver<Option<String>>,
}

impl EventForwarder {
    fn spawn(
        receiver: mpsc::Receiver<SessionEvent>,
        writer: StdoutWriter,
        handle: &tokio::runtime::Handle,
    ) -> Self {
        let (commands, command_receiver) = mpsc::channel(8);
        let (failure_sender, failures) = watch::channel(None::<String>);
        let task = handle.spawn(run_event_forwarder(
            receiver,
            command_receiver,
            writer,
            failure_sender,
        ));
        Self {
            commands,
            task,
            failures,
        }
    }

    fn failures(&self) -> watch::Receiver<Option<String>> {
        self.failures.clone()
    }

    async fn finish(self) -> ForwarderShutdown {
        drop(self.commands.send(ForwarderCommand::Finish).await);
        match self.task.await {
            Ok(shutdown) => shutdown,
            Err(error) => ForwarderShutdown {
                result: Err(ForwardError::Join(error.to_string())),
                writer: None,
            },
        }
    }
}

async fn write_session_event(
    writer: &mut StdoutWriter,
    event: &SessionEvent,
) -> Result<(), ForwardError> {
    let projected = to_json_event(event)?;
    let mut line = ovo_ai::json::to_string(&projected)?;
    line.push('\n');
    writer.write(line).await?;
    Ok(())
}

async fn drain_subscription(
    receiver: &mut mpsc::Receiver<SessionEvent>,
    writer: &mut StdoutWriter,
) -> Result<(), ForwardError> {
    receiver.close();
    while let Some(event) = receiver.recv().await {
        write_session_event(writer, &event).await?;
        writer.drain().await?;
    }
    writer.drain().await?;
    Ok(())
}

enum ForwarderControl {
    Continue,
    Finish,
}

async fn handle_forwarder_command(
    command: Option<ForwarderCommand>,
    receiver: &mut mpsc::Receiver<SessionEvent>,
    writer: &mut StdoutWriter,
) -> Result<ForwarderControl, ForwardError> {
    match command {
        Some(ForwarderCommand::Replace {
            receiver: replacement,
            done,
        }) => {
            drain_subscription(receiver, writer).await?;
            *receiver = replacement;
            #[expect(
                clippy::let_underscore_must_use,
                reason = "a cancelled rebind waiter must not stop subscription replacement"
            )]
            let _ = done.send(());
            Ok(ForwarderControl::Continue)
        }
        Some(ForwarderCommand::Close { done }) => {
            drain_subscription(receiver, writer).await?;
            #[expect(
                clippy::let_underscore_must_use,
                reason = "a cancelled signal waiter must not stop the unsubscribe"
            )]
            let _ = done.send(());
            Ok(ForwarderControl::Continue)
        }
        Some(ForwarderCommand::Finish) | None => {
            drain_subscription(receiver, writer).await?;
            Ok(ForwarderControl::Finish)
        }
    }
}

async fn forward_events(
    mut receiver: mpsc::Receiver<SessionEvent>,
    mut commands: mpsc::Receiver<ForwarderCommand>,
    writer: &mut StdoutWriter,
) -> Result<(), ForwardError> {
    loop {
        writer.drain().await?;
        tokio::select! {
            biased;
            command = commands.recv() => {
                if matches!(
                    handle_forwarder_command(command, &mut receiver, writer).await?,
                    ForwarderControl::Finish
                ) {
                    return Ok(());
                }
            }
            event = receiver.recv() => {
                if let Some(event) = event {
                    write_session_event(writer, &event).await?;
                } else {
                    let command = commands.recv().await;
                    if matches!(
                        handle_forwarder_command(command, &mut receiver, writer).await?,
                        ForwarderControl::Finish
                    ) {
                        return Ok(());
                    }
                }
            }
        }
    }
}

async fn run_event_forwarder(
    receiver: mpsc::Receiver<SessionEvent>,
    commands: mpsc::Receiver<ForwarderCommand>,
    mut writer: StdoutWriter,
    failures: watch::Sender<Option<String>>,
) -> ForwarderShutdown {
    let result = forward_events(receiver, commands, &mut writer).await;
    if let Err(error) = &result {
        drop(failures.send(Some(error.to_string())));
    }
    ForwarderShutdown {
        result,
        writer: Some(writer),
    }
}

type SharedCloseForwarding = Arc<Mutex<Option<mpsc::Sender<ForwarderCommand>>>>;

struct PrintRebind {
    session: SharedSession,
    subscriptions: Option<mpsc::Sender<ForwarderCommand>>,
    stderr: SharedStderr,
}

async fn replace_forwarded_session(
    subscriptions: &mpsc::Sender<ForwarderCommand>,
    session: &AgentSession,
) {
    let receiver = session.subscribe();
    let (done, wait) = oneshot::channel();
    if subscriptions
        .send(ForwarderCommand::Replace { receiver, done })
        .await
        .is_ok()
    {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "a forwarder that stopped before replacement is already terminal"
        )]
        let _ = wait.await;
    }
}

impl RebindSession for PrintRebind {
    fn rebind<'a>(&'a mut self, runtime: &'a mut AgentSessionRuntime) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let session = Arc::clone(runtime.session());
            replace_current_session(&self.session, Arc::clone(&session));
            if let Some(subscriptions) = &self.subscriptions {
                replace_forwarded_session(subscriptions, &session).await;
            }
            for diagnostic in runtime.take_unreported_diagnostics() {
                write_diagnostic(&self.stderr, &diagnostic);
            }
        })
    }
}

struct PromptRunResult {
    error: Option<String>,
    forwarding_failed: bool,
}

async fn drain_prompt_run(
    session: &AgentSession,
    run: &mut ovo_harness::PromptRun,
    failures: Option<&mut watch::Receiver<Option<String>>>,
) -> bool {
    let mut forwarding_failed = false;
    let mut monitor_enabled = failures.is_some();
    let mut failures = failures;
    loop {
        if forwarding_failed || !monitor_enabled {
            if run.next().await.is_none() {
                return forwarding_failed;
            }
            continue;
        }
        let Some(monitor) = failures.as_deref_mut() else {
            monitor_enabled = false;
            continue;
        };
        if monitor.borrow().is_some() {
            forwarding_failed = true;
            session.abort().await;
            continue;
        }
        tokio::select! {
            item = run.next() => {
                if item.is_none() {
                    return forwarding_failed;
                }
            }
            changed = monitor.changed() => {
                if changed.is_err() {
                    monitor_enabled = false;
                } else if monitor.borrow().is_some() {
                    forwarding_failed = true;
                    session.abort().await;
                }
            }
        }
    }
}

/// Drive one print-mode prompt: drain its run, then report a startup or
/// post-run failure the way upstream's `print-mode.ts` catch does — its plain
/// text on stderr with exit code 1, and no later message is sent.
async fn run_one_prompt(
    session: &AgentSession,
    prompt: PrintPrompt,
    stderr: &SharedStderr,
    failures: Option<&mut watch::Receiver<Option<String>>>,
) -> PromptRunResult {
    let mut options = ovo_harness::PromptOptions::default();
    options.images = prompt.images;
    let mut forwarding_failed = false;
    let error = match session.prompt(prompt.text, options).await {
        Ok(ovo_harness::PromptOutcome::Started(mut run)) => {
            // print-mode.ts onError: a skill expansion failure writes
            // like an extension error before the run's output.
            if let Some(error) = &run.expansion_error {
                stderr_line(
                    stderr,
                    &format!(
                        "Extension error ({}): {}",
                        error.skill_file.display(),
                        error.message
                    ),
                );
            }
            forwarding_failed = drain_prompt_run(session, &mut run, failures).await;
            run.outcome().await.err()
        }
        // Print mode drains every run to its settle event before
        // the next prompt, so queueing and handling never happen.
        Ok(_) => None,
        Err(error) => Some(error),
    };
    PromptRunResult {
        error: error.map(|error| match &error {
            ovo_harness::PromptError::Persist(write) => write.operator_detail(),
            other => other.to_string(),
        }),
        forwarding_failed,
    }
}

#[cfg(unix)]
fn spawn_signal_handlers(
    session: &SharedSession,
    code: &Arc<AtomicU8>,
    executor: &Arc<ovo_tools::LocalExecutor>,
    force_exit: &ForceExit,
    close_forwarding: Option<&SharedCloseForwarding>,
    handle: &tokio::runtime::Handle,
) -> Vec<tokio::task::JoinHandle<()>> {
    use tokio::signal::unix::{SignalKind, signal};
    let mut tasks = Vec::new();
    for (kind, exit) in [
        (SignalKind::terminate(), 143u8),
        (SignalKind::hangup(), 129u8),
        (SignalKind::interrupt(), 130u8),
    ] {
        let Ok(mut stream) = signal(kind) else {
            continue;
        };
        let code = Arc::clone(code);
        let session = Arc::clone(session);
        let executor = Arc::clone(executor);
        let force_exit = Arc::clone(force_exit);
        let close_forwarding = close_forwarding.cloned();
        tasks.push(handle.spawn(async move {
            stream.recv().await;
            let already = code.swap(exit, Ordering::SeqCst);
            if already != 0 {
                force_exit(exit);
            }
            let closing = begin_json_forwarding_close(close_forwarding.as_ref()).await;
            executor.kill_all();
            wait_json_forwarding_close(closing).await;
            current_session(&session).abort().await;
        }));
    }
    tasks
}

/// Non-unix fallback: only Ctrl-C, exiting 130 like SIGINT.
#[cfg(not(unix))]
fn spawn_signal_handlers(
    session: &SharedSession,
    code: &Arc<AtomicU8>,
    executor: &Arc<ovo_tools::LocalExecutor>,
    force_exit: &ForceExit,
    close_forwarding: Option<&SharedCloseForwarding>,
    handle: &tokio::runtime::Handle,
) -> Vec<tokio::task::JoinHandle<()>> {
    let code = Arc::clone(code);
    let session = Arc::clone(session);
    let executor = Arc::clone(executor);
    let force_exit = Arc::clone(force_exit);
    let close_forwarding = close_forwarding.cloned();
    vec![handle.spawn(async move {
        if tokio::signal::ctrl_c().await.is_err() {
            return;
        }
        let already = code.swap(130, Ordering::SeqCst);
        if already != 0 {
            force_exit(130);
        }
        let closing = begin_json_forwarding_close(close_forwarding.as_ref()).await;
        executor.kill_all();
        wait_json_forwarding_close(closing).await;
        current_session(&session).abort().await;
    })]
}

/// JSON mode mirrors the observable ordering of print-mode.ts disposal on a
/// signal: the live subscription closes before tool teardown can produce the
/// abort's events, while every already accepted event drains first. Sending
/// the close command and killing children are split so the command is queued
/// before teardown starts; waiting for the drain then happens before abort.
async fn begin_json_forwarding_close(
    close_forwarding: Option<&SharedCloseForwarding>,
) -> Option<oneshot::Receiver<()>> {
    let commands = close_forwarding.as_ref().and_then(|slot| {
        slot.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    })?;
    let (done, wait) = oneshot::channel();
    commands.send(ForwarderCommand::Close { done }).await.ok()?;
    Some(wait)
}

async fn wait_json_forwarding_close(closing: Option<oneshot::Receiver<()>>) {
    if let Some(wait) = closing {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "a terminal forwarder already finished the live stream"
        )]
        let _ = wait.await;
    }
}

fn abort_tasks(tasks: impl IntoIterator<Item = tokio::task::JoinHandle<()>>) {
    for task in tasks {
        task.abort();
    }
}

/// Run print mode to completion. The runtime is disposed exactly once and
/// stdout is flushed before this returns; process exit remains the binary's
/// conversion of [`PrintOutcome::exit_code`].
pub async fn run_print_mode(input: PrintModeInput) -> PrintOutcome {
    let PrintModeInput {
        runtime,
        executor,
        task_handle,
        mode,
        prompts,
        streams,
        force_exit,
    } = input;
    match mode {
        PrintMode::Text => {
            run_text_mode(runtime, executor, task_handle, prompts, streams, force_exit).await
        }
        PrintMode::Json => {
            run_json_mode(runtime, executor, task_handle, prompts, streams, force_exit).await
        }
    }
}

async fn run_text_mode(
    mut runtime: AgentSessionRuntime,
    executor: Arc<ovo_tools::LocalExecutor>,
    task_handle: tokio::runtime::Handle,
    prompts: Vec<PrintPrompt>,
    streams: PrintStreams,
    force_exit: ForceExit,
) -> PrintOutcome {
    let session_slot = shared_session(runtime.session());
    let signal_code = Arc::new(AtomicU8::new(0));
    let signal_tasks = spawn_signal_handlers(
        &session_slot,
        &signal_code,
        &executor,
        &force_exit,
        None,
        &task_handle,
    );
    let stderr = Arc::new(Mutex::new(streams.stderr));
    runtime.set_rebind_session(PrintRebind {
        session: Arc::clone(&session_slot),
        subscriptions: None,
        stderr: Arc::clone(&stderr),
    });
    let mut writer = StdoutWriter::spawn(streams.stdout, &task_handle);
    let mut prompt_error: Option<String> = None;
    for prompt in prompts {
        if signal_code.load(Ordering::SeqCst) != 0 {
            break;
        }
        let session = current_session(&session_slot);
        let result = run_one_prompt(&session, prompt, &stderr, None).await;
        if result.forwarding_failed {
            break;
        }
        if let Some(error) = result.error {
            prompt_error = Some(error);
            break;
        }
    }

    let final_messages = current_session(&session_slot).messages();
    runtime.dispose().await;
    abort_tasks(signal_tasks);

    let outcome = compute_outcome(&final_messages, prompt_error.as_deref());
    let mut write_failed = false;
    if !outcome.stdout.is_empty() {
        let written = match writer.write(outcome.stdout).await {
            Ok(()) => writer.drain().await,
            Err(error) => Err(error),
        };
        if written.is_err() {
            write_failed = true;
        }
    }
    if !outcome.stderr.is_empty() {
        write_stderr(&stderr, &outcome.stderr);
    }
    if writer.finish().await.is_err() {
        write_failed = true;
    }

    let signal = signal_code.load(Ordering::SeqCst);
    if signal != 0 {
        return PrintOutcome { exit_code: signal };
    }
    if write_failed {
        return PrintOutcome { exit_code: 1 };
    }
    PrintOutcome {
        exit_code: outcome.exit_code,
    }
}

enum JsonStartFailure {
    Report(String),
    Stdout,
}

async fn write_session_header(
    session: &AgentSession,
    writer: &mut StdoutWriter,
) -> Result<(), JsonStartFailure> {
    let header = session
        .read_session(|manager| manager.session().header().as_map().clone())
        .await
        .map_err(|error| JsonStartFailure::Report(error.to_string()))?;
    let mut line = ovo_ai::json::to_string(&header)
        .map_err(|error| JsonStartFailure::Report(error.to_string()))?;
    line.push('\n');
    writer
        .write(line)
        .await
        .map_err(|_error| JsonStartFailure::Stdout)?;
    writer
        .drain()
        .await
        .map_err(|_error| JsonStartFailure::Stdout)
}

async fn run_json_prompts(
    active: &EventForwarder,
    session_slot: &SharedSession,
    prompts: Vec<PrintPrompt>,
    stderr: &SharedStderr,
    signal_code: &AtomicU8,
) -> Option<String> {
    let mut forwarding_failed = false;
    for prompt in prompts {
        if signal_code.load(Ordering::SeqCst) != 0 || forwarding_failed {
            break;
        }
        let session = current_session(session_slot);
        let mut failures = active.failures();
        let result = run_one_prompt(&session, prompt, stderr, Some(&mut failures)).await;
        forwarding_failed = result.forwarding_failed;
        if forwarding_failed {
            break;
        }
        if let Some(error) = result.error {
            return Some(error);
        }
    }
    None
}

struct JsonShutdown {
    forward_result: Option<Result<(), ForwardError>>,
    final_flush_failed: bool,
}

/// Finish the live stream before disposal, then dispose once and flush the
/// one stdout writer exactly as the mode's lifecycle contract orders it.
async fn shutdown_json_mode(
    runtime: AgentSessionRuntime,
    forwarder: Option<EventForwarder>,
    writer: Option<StdoutWriter>,
    signal_tasks: Vec<tokio::task::JoinHandle<()>>,
) -> JsonShutdown {
    let shutdown = match forwarder {
        Some(forwarder) => Some(forwarder.finish().await),
        None => None,
    };
    runtime.dispose().await;
    abort_tasks(signal_tasks);
    let (forward_result, forward_writer) = match shutdown {
        Some(shutdown) => (Some(shutdown.result), shutdown.writer),
        None => (None, None),
    };
    let final_writer = forward_writer.or(writer);
    let final_flush_failed = match final_writer {
        Some(final_writer) => final_writer.finish().await.is_err(),
        None => true,
    };
    JsonShutdown {
        forward_result,
        final_flush_failed,
    }
}

async fn run_json_mode(
    mut runtime: AgentSessionRuntime,
    executor: Arc<ovo_tools::LocalExecutor>,
    task_handle: tokio::runtime::Handle,
    prompts: Vec<PrintPrompt>,
    streams: PrintStreams,
    force_exit: ForceExit,
) -> PrintOutcome {
    let initial_session = Arc::clone(runtime.session());
    let session_slot = shared_session(&initial_session);
    let signal_code = Arc::new(AtomicU8::new(0));
    let close_forwarding = Arc::new(Mutex::new(None));
    let signal_tasks = spawn_signal_handlers(
        &session_slot,
        &signal_code,
        &executor,
        &force_exit,
        Some(&close_forwarding),
        &task_handle,
    );
    let stderr = Arc::new(Mutex::new(streams.stderr));
    let mut writer = Some(StdoutWriter::spawn(streams.stdout, &task_handle));

    let start_failure = if let Some(active_writer) = writer.as_mut()
        && let Err(failure) = write_session_header(&initial_session, active_writer).await
    {
        Some(failure)
    } else {
        None
    };
    let mut forwarder = None;
    let mut prompt_error: Option<String> = None;
    if start_failure.is_none()
        && let Some(active_writer) = writer.take()
    {
        let receiver = initial_session.subscribe();
        forwarder = Some(EventForwarder::spawn(receiver, active_writer, &task_handle));
    }
    if let Some(active) = forwarder.as_ref() {
        *close_forwarding
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(active.commands.clone());
        runtime.set_rebind_session(PrintRebind {
            session: Arc::clone(&session_slot),
            subscriptions: Some(active.commands.clone()),
            stderr: Arc::clone(&stderr),
        });
        prompt_error =
            run_json_prompts(active, &session_slot, prompts, &stderr, &signal_code).await;
    }

    let shutdown = shutdown_json_mode(runtime, forwarder, writer, signal_tasks).await;
    let forward_result = shutdown.forward_result;
    let final_flush_failed = shutdown.final_flush_failed;

    let signal = signal_code.load(Ordering::SeqCst);
    if signal != 0 {
        return PrintOutcome { exit_code: signal };
    }
    if let Some(Err(error)) = forward_result {
        if !matches!(error, ForwardError::Stdout(_)) {
            stderr_line(&stderr, &error.to_string());
        }
        return PrintOutcome { exit_code: 1 };
    }
    if let Some(failure) = start_failure {
        if let JsonStartFailure::Report(message) = failure {
            stderr_line(&stderr, &message);
        }
        return PrintOutcome { exit_code: 1 };
    }
    if let Some(error) = prompt_error {
        stderr_line(&stderr, &error);
        return PrintOutcome { exit_code: 1 };
    }
    if final_flush_failed {
        return PrintOutcome { exit_code: 1 };
    }
    PrintOutcome { exit_code: 0 }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn assistant(stop_reason: &str, error_message: Option<&str>) -> ovo_agent::AgentMessage {
        serde_json::from_value(json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "answer"}],
            "api": "faux",
            "provider": "faux",
            "model": "faux-1",
            "usage": {
                "input": 0,
                "output": 0,
                "cacheRead": 0,
                "cacheWrite": 0,
                "totalTokens": 0,
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}
            },
            "stopReason": stop_reason,
            "errorMessage": error_message,
            "timestamp": 0
        }))
        .expect("assistant")
    }

    #[test]
    fn outcome_reads_only_the_final_message() {
        let error = assistant("error", Some("first failed"));
        let user: ovo_agent::AgentMessage = serde_json::from_value(json!({
            "role": "user",
            "content": "next",
            "timestamp": 0
        }))
        .expect("user");
        let messages = vec![error, user];
        let trailing_user = compute_outcome(&messages, None);
        assert_eq!(trailing_user.exit_code, 0);
        assert_eq!(trailing_user.stderr, "");

        let ending_in_assistant = vec![assistant("stop", None)];
        let ending = compute_outcome(&ending_in_assistant, None);
        assert_eq!(ending.stdout, "answer\n");
        assert_eq!(ending.exit_code, 0);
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

        let empty = vec![assistant("error", Some(""))];
        let empty_outcome = compute_outcome(&empty, None);
        assert_eq!(empty_outcome.stderr, "Request error\n");
    }
    struct BrokenStdout;

    impl Write for BrokenStdout {
        fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
            let _ = buffer;
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "broken pipe",
            ))
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn user_message() -> ovo_agent::AgentMessage {
        serde_json::from_value(json!({
            "role": "user",
            "content": "next",
            "timestamp": 0
        }))
        .expect("user")
    }

    #[test]
    fn forwarder_reports_a_projection_invariant_as_terminal() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        runtime.block_on(async {
            let (sender, receiver) = mpsc::channel(4);
            let writer = StdoutWriter::spawn(
                Box::new(std::io::sink()),
                &tokio::runtime::Handle::current(),
            );
            let forwarder =
                EventForwarder::spawn(receiver, writer, &tokio::runtime::Handle::current());
            sender
                .send(SessionEvent::MessageUpdate {
                    message: user_message(),
                    assistant_message_event: ovo_ai::stream::AssistantMessageEvent::Start,
                })
                .await
                .expect("send");
            drop(sender);
            let shutdown = forwarder.finish().await;
            assert!(matches!(
                shutdown.result,
                Err(ForwardError::Projection(
                    crate::JsonEventError::MessageUpdateNotAssistant
                ))
            ));
        });
    }

    #[test]
    fn forwarder_reports_a_permanent_stdout_failure_as_terminal() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        runtime.block_on(async {
            let (sender, receiver) = mpsc::channel(4);
            let writer =
                StdoutWriter::spawn(Box::new(BrokenStdout), &tokio::runtime::Handle::current());
            let forwarder =
                EventForwarder::spawn(receiver, writer, &tokio::runtime::Handle::current());
            sender.send(SessionEvent::AgentStart).await.expect("send");
            drop(sender);
            let shutdown = forwarder.finish().await;
            assert!(matches!(
                shutdown.result,
                Err(ForwardError::Stdout(StdoutWriteError::Write(_)))
            ));
        });
    }
    struct FailOnWrite {
        writes: usize,
        fail_on: usize,
    }

    impl Write for FailOnWrite {
        fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
            self.writes += 1;
            if self.writes == self.fail_on {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "broken pipe",
                ));
            }
            Ok(buffer.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    struct TokioSpawn;

    impl ovo_agent::Spawn for TokioSpawn {
        fn spawn(&self, task: BoxFuture<'static, ()>) {
            drop(tokio::spawn(task));
        }
    }

    struct TestSessionFactory {
        models: Arc<ovo_ai::models::Models>,
        executor: Arc<dyn ovo_tools::Executor>,
        sources: Arc<dyn ovo_session::Sources>,
        package_dir: std::path::PathBuf,
    }

    fn factory_error(error: ovo_harness::CreateError) -> ovo_harness::FactoryError {
        Box::new(error)
    }

    impl ovo_harness::SessionFactory for TestSessionFactory {
        fn create(
            &self,
            request: ovo_harness::SessionRequest,
        ) -> BoxFuture<'_, Result<ovo_harness::CreatedSession, ovo_harness::FactoryError>> {
            Box::pin(async move {
                let options = ovo_harness::AgentSessionOptions::new(
                    request.cwd.clone(),
                    Arc::clone(&self.models),
                    ovo_config::SettingsManager::in_memory(serde_json::Map::new()),
                    Arc::clone(&self.executor),
                    Arc::new(TokioSpawn),
                    Arc::clone(&self.sources),
                    self.package_dir.clone(),
                );
                let session = AgentSession::new(options, request.manager)
                    .await
                    .map_err(factory_error)?;
                Ok(ovo_harness::CreatedSession::new(session, Vec::new()))
            })
        }
    }

    async fn test_runtime(
        cwd: &std::path::Path,
        faux: &ovo_testkit::faux::FauxProvider,
        executor: &Arc<ovo_tools::LocalExecutor>,
    ) -> AgentSessionRuntime {
        let models = ovo_ai::models::create_models(ovo_ai::models::CreateModelsOptions::default());
        models.set_provider(Arc::clone(&faux.provider));
        let sources: Arc<dyn ovo_session::Sources> = Arc::new(ovo_session::SystemSources);
        let session = ovo_session::Session::new(
            &cwd.to_string_lossy(),
            ovo_session::NewSessionOptions::default(),
            Arc::clone(&sources),
        )
        .expect("in-memory session");
        let manager = ovo_session::SessionManager::in_memory(session);
        let store = ovo_session::SessionStore::new(cwd.join("agent"), Arc::clone(&sources));
        let factory = Arc::new(TestSessionFactory {
            models,
            executor: Arc::<ovo_tools::LocalExecutor>::clone(executor),
            sources,
            package_dir: cwd.to_path_buf(),
        });
        AgentSessionRuntime::start(
            store,
            factory,
            ovo_harness::SessionRequest::new(cwd.to_path_buf(), manager),
        )
        .await
        .expect("runtime")
    }

    #[test]
    fn json_stdout_failure_aborts_the_prompt_promptly() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        runtime.block_on(async {
            let temp = tempfile::tempdir().expect("tempdir");
            let cwd = temp.path().join("work");
            std::fs::create_dir_all(&cwd).expect("cwd");
            let faux_options = ovo_testkit::faux::FauxOptions {
                tokens_per_second: Some(1.0),
                ..Default::default()
            };
            let faux = ovo_testkit::faux::faux_provider(faux_options).expect("faux");
            faux.set_responses(vec![ovo_testkit::faux::FauxResponseStep::Message(
                Box::new(ovo_testkit::faux::faux_assistant_message_with(
                    vec![ovo_testkit::faux::faux_text("too late")],
                    &ovo_testkit::faux::FauxMessageOptions::default(),
                )),
            )]);
            let executor = Arc::new(ovo_tools::LocalExecutor::new());
            let agent_runtime = test_runtime(&cwd, &faux, &executor).await;
            let session = Arc::clone(agent_runtime.session());
            let outcome = run_print_mode(PrintModeInput::new(
                agent_runtime,
                executor,
                tokio::runtime::Handle::current(),
                PrintMode::Json,
                vec![PrintPrompt::new("hi".to_owned(), Vec::new())],
                PrintStreams::new(
                    Box::new(FailOnWrite {
                        writes: 0,
                        fail_on: 2,
                    }),
                    Box::new(std::io::sink()),
                ),
                Arc::new(|code| unreachable!("forced exit {code}")),
            ))
            .await;
            assert_eq!(outcome.exit_code, 1);
            let messages = session.messages();
            let last = messages.last().expect("aborted assistant");
            assert!(
                matches!(
                    last,
                    ovo_agent::AgentMessage::Assistant(assistant)
                        if assistant.stop_reason == ovo_ai::types::content::StopReason::Aborted
                ),
                "{last:?}"
            );
        });
    }
}
