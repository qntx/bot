// Ported from earendil-works/pi packages/coding-agent/src/modes/print-mode.ts (MIT).
//! `/// parity: JSON-MODE` — text and JSON print modes.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use futures::{FutureExt, Stream, StreamExt};
use ovo_harness::{AgentSession, AgentSessionRuntime, RebindSession, SessionEvent, SessionEvents};
use tokio::sync::watch;

use crate::event_json::to_json_event;
use crate::jsonl::JsonlEncoder;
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
    /// The executor whose tracked tool children are killed on cancellation.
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

type SharedStderr = Arc<Mutex<Box<dyn Write + Send>>>;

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
fn compute_outcome(messages: &[ovo_agent::AgentMessage]) -> Outcome {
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
    #[error("session subscription closed during a prompt")]
    Closed,
    #[error("{0}")]
    Prompt(String),
}

type Subscription = Arc<tokio::sync::Mutex<Option<SessionEvents>>>;

struct PrintRebind {
    subscription: Option<Subscription>,
    stderr: SharedStderr,
}

impl RebindSession for PrintRebind {
    fn rebind<'a>(&'a mut self, runtime: &'a mut AgentSessionRuntime) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            if let Some(subscription) = &self.subscription {
                *subscription.lock().await = Some(runtime.session().subscribe());
            }
            for diagnostic in runtime.take_unreported_diagnostics() {
                write_diagnostic(&self.stderr, &diagnostic);
            }
        })
    }
}

async fn write_session_event(
    writer: &mut StdoutWriter,
    event: &SessionEvent,
) -> Result<(), ForwardError> {
    let projected = to_json_event(event)?;
    writer.write(JsonlEncoder::encode(&projected)?).await?;
    Ok(())
}

async fn drain_subscription(
    receiver: &mut (impl Stream<Item = SessionEvent> + Unpin + Send),
    writer: &mut StdoutWriter,
) -> Result<(), ForwardError> {
    writer.drain().await?;
    while let Some(Some(event)) = receiver.next().now_or_never() {
        write_session_event(writer, &event).await?;
        writer.drain().await?;
    }
    Ok(())
}

async fn next_event(
    subscription: &mut Option<SessionEvents>,
    writer: &mut StdoutWriter,
) -> Result<SessionEvent, ForwardError> {
    let Some(events) = subscription else {
        return std::future::pending().await;
    };
    writer.drain().await?;
    events.next().await.ok_or(ForwardError::Closed)
}

async fn run_one_prompt(
    session: &AgentSession,
    prompt: PrintPrompt,
    stderr: &SharedStderr,
    stopping: &AtomicBool,
) -> Result<(), ovo_harness::PromptError> {
    let mut options = ovo_harness::PromptOptions::default();
    options.images = prompt.images;
    let disposition = session.prompt(prompt.text, options).await?;
    if let ovo_harness::PromptOutcome::Started(mut run) = disposition {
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
        // Pre-run compaction activates the session before the agent has
        // a token to cancel. Abort the new token if startup overlapped it.
        if stopping.load(Ordering::Relaxed) {
            let ((), outcome) = tokio::join!(session.abort(), run.outcome());
            return outcome;
        }
        while run.next().await.is_some() {}
        run.outcome().await?;
    }
    Ok(())
}

async fn drive_prompt(
    session: &AgentSession,
    prompt: PrintPrompt,
    subscription: &mut Option<SessionEvents>,
    writer: &mut StdoutWriter,
    stderr: &SharedStderr,
    signal: &mut watch::Receiver<u8>,
    executor: &ovo_tools::LocalExecutor,
) -> Result<(), ForwardError> {
    let stopping = AtomicBool::new(false);
    let run = run_one_prompt(session, prompt, stderr, &stopping);
    tokio::pin!(run);
    let result = loop {
        tokio::select! {
            biased;
            _ = signal.changed() => break Ok(()),
            event = next_event(subscription, writer) => {
                let result = match event {
                    Ok(event) => write_session_event(writer, &event).await,
                    Err(error) => Err(error),
                };
                if let Err(error) = result {
                    break Err(error);
                }
            }
            result = &mut run => return result.map_err(|error| ForwardError::Prompt(match error {
                ovo_harness::PromptError::Persist(write) => write.operator_detail(),
                other => other.to_string(),
            })),
        }
    };
    if let Some(stream) = subscription {
        stream.close();
    }
    // An inactive prompt may still be waiting for auth. Dropping it here
    // prevents dispatch after cancellation.
    if session.is_streaming() {
        stopping.store(true, Ordering::Relaxed);
        // Cancel before killing a tool can unblock the agent. Abort itself
        // waits for settlement, so the prompt must keep draining alongside it.
        let ((), (), _) =
            tokio::join!(biased; session.abort(), async { executor.kill_all(); }, run);
    }
    result
}

#[cfg(unix)]
fn listen(
    handle: &tokio::runtime::Handle,
    force_exit: ForceExit,
) -> std::io::Result<(watch::Receiver<u8>, tokio::task::JoinHandle<()>)> {
    use tokio::signal::unix::{SignalKind, signal};
    let mut shutdown = crate::rpc::shutdown_signals()?;
    let mut int = signal(SignalKind::interrupt())?;
    let (sender, code) = watch::channel(0);
    let task = handle.spawn(async move {
        loop {
            let exit = tokio::select! {
                Some(signal) = shutdown.next() => signal.code(),
                _ = int.recv() => 130,
            };
            if sender.send_replace(exit) != 0 {
                force_exit(exit);
            }
        }
    });
    Ok((code, task))
}

#[cfg(not(unix))]
fn listen(
    handle: &tokio::runtime::Handle,
    force_exit: ForceExit,
) -> std::io::Result<(watch::Receiver<u8>, tokio::task::JoinHandle<()>)> {
    let mut int = tokio::signal::windows::ctrl_c()?;
    let (sender, code) = watch::channel(0);
    let task = handle.spawn(async move {
        while int.recv().await.is_some() {
            if sender.send_replace(130) != 0 {
                force_exit(130);
            }
        }
    });
    Ok((code, task))
}

async fn run_prompts(
    runtime: &mut AgentSessionRuntime,
    mode: PrintMode,
    prompts: Vec<PrintPrompt>,
    writer: &mut StdoutWriter,
    stderr: &SharedStderr,
    signal: &mut watch::Receiver<u8>,
    executor: &ovo_tools::LocalExecutor,
) -> Result<(), ForwardError> {
    let subscription = if mode == PrintMode::Json {
        let header = runtime
            .session()
            .read_session(|manager| manager.session().header().as_map().clone())
            .await
            .map_err(|error| ForwardError::Prompt(error.to_string()))?;
        writer.write(JsonlEncoder::encode(&header)?).await?;
        writer.drain().await?;
        Some(Arc::new(tokio::sync::Mutex::new(Some(
            runtime.session().subscribe(),
        ))))
    } else {
        None
    };
    runtime.set_rebind_session(PrintRebind {
        subscription: subscription.as_ref().map(Arc::clone),
        stderr: Arc::clone(stderr),
    });
    let mut prompts = prompts.into_iter().peekable();
    while let Some(prompt) = prompts.next() {
        if *signal.borrow() != 0 {
            break;
        }
        let mut events = match &subscription {
            Some(stream) => stream.lock().await.take(),
            None => None,
        };
        let result = drive_prompt(
            runtime.session(),
            prompt,
            &mut events,
            writer,
            stderr,
            signal,
            executor,
        )
        .await;
        if let Some(stream) = &mut events
            && matches!(result, Ok(()) | Err(ForwardError::Prompt(_)))
        {
            drain_subscription(stream, writer).await?;
        }
        result?;
        if let Some(subscription) = &subscription
            && prompts.peek().is_some()
        {
            *subscription.lock().await = events;
        }
    }
    Ok(())
}

/// Run print mode to completion, dispose the runtime once and flush stdout.
pub async fn run_print_mode(input: PrintModeInput) -> PrintOutcome {
    let PrintModeInput {
        mut runtime,
        executor,
        task_handle,
        mode,
        prompts,
        streams,
        force_exit,
    } = input;
    let stderr = Arc::new(Mutex::new(streams.stderr));
    let mut writer = match StdoutWriter::spawn(streams.stdout, &task_handle) {
        Ok(writer) => writer,
        Err(error) => {
            stderr_line(&stderr, &error.to_string());
            runtime.dispose().await;
            return PrintOutcome { exit_code: 1 };
        }
    };
    let (mut signal, listener) = match listen(&task_handle, force_exit) {
        Ok(listener) => listener,
        Err(error) => {
            stderr_line(&stderr, &error.to_string());
            runtime.dispose().await;
            drop(writer.finish().await);
            return PrintOutcome { exit_code: 1 };
        }
    };
    let result = run_prompts(
        &mut runtime,
        mode,
        prompts,
        &mut writer,
        &stderr,
        &mut signal,
        &executor,
    )
    .await;
    let mut exit_code = 0;
    let mut stdout = String::new();
    match result {
        Err(error) => {
            if !matches!(error, ForwardError::Stdout(_)) {
                stderr_line(&stderr, &error.to_string());
            }
            exit_code = 1;
        }
        Ok(()) if mode == PrintMode::Text => {
            let outcome = compute_outcome(&runtime.session().messages());
            if !outcome.stderr.is_empty() {
                write_stderr(&stderr, &outcome.stderr);
            }
            stdout = outcome.stdout;
            exit_code = outcome.exit_code;
        }
        Ok(()) => {}
    }
    runtime.dispose().await;
    if !stdout.is_empty() && writer.write(stdout).await.is_err() {
        exit_code = 1;
    }
    if writer.finish().await.is_err() {
        exit_code = 1;
    }
    listener.abort();
    let code = *signal.borrow();
    PrintOutcome {
        exit_code: if code == 0 { exit_code } else { code },
    }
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
        let trailing_user = compute_outcome(&messages);
        assert_eq!(trailing_user.exit_code, 0);
        assert_eq!(trailing_user.stderr, "");

        let ending_in_assistant = vec![assistant("stop", None)];
        let ending = compute_outcome(&ending_in_assistant);
        assert_eq!(ending.stdout, "answer\n");
        assert_eq!(ending.exit_code, 0);
    }

    #[test]
    fn outcome_fallback_uses_the_wire_stop_reason() {
        let error = vec![assistant("error", None)];
        let error_outcome = compute_outcome(&error);
        assert_eq!(error_outcome.stderr, "Request error\n");
        assert_eq!(error_outcome.exit_code, 1);

        let aborted = vec![assistant("aborted", None)];
        let aborted_outcome = compute_outcome(&aborted);
        assert_eq!(aborted_outcome.stderr, "Request aborted\n");
        assert_eq!(aborted_outcome.exit_code, 1);

        let empty = vec![assistant("error", Some(""))];
        let empty_outcome = compute_outcome(&empty);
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
            let mut writer = StdoutWriter::spawn(
                Box::new(std::io::sink()),
                &tokio::runtime::Handle::current(),
            )
            .expect("writer");
            let mut receiver = futures::stream::iter([SessionEvent::MessageUpdate {
                message: user_message(),
                assistant_message_event: ovo_ai::stream::AssistantMessageEvent::Start,
            }]);
            let result = drain_subscription(&mut receiver, &mut writer).await;
            assert!(matches!(
                result,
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
            let mut writer =
                StdoutWriter::spawn(Box::new(BrokenStdout), &tokio::runtime::Handle::current())
                    .expect("writer");
            let mut receiver = futures::stream::iter([SessionEvent::AgentStart]);
            let result = drain_subscription(&mut receiver, &mut writer).await;
            assert!(matches!(
                result,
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
