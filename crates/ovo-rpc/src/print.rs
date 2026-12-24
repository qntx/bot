//! Non-interactive print mode (`modes/print-mode.ts`).

use std::io::Write;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use ovo_harness::{AgentSession, AgentSessionRuntime};

use crate::output::StdoutWriter;

/// The print output mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrintMode {
    /// Final assistant text only.
    Text,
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

fn stderr_line(stderr: &Arc<Mutex<Box<dyn Write + Send>>>, message: &str) {
    let mut stderr = stderr
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    drop(writeln!(stderr, "{message}"));
    drop(stderr.flush());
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

fn write_stderr(stderr: &Arc<Mutex<Box<dyn Write + Send>>>, text: &str) {
    let mut stderr = stderr
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    drop(write!(stderr, "{text}"));
    drop(stderr.flush());
}

/// Drive one print-mode prompt: drain its run, then report a startup or
/// post-run failure the way upstream's `print-mode.ts` catch does — its plain
/// text on stderr with exit code 1, and no later message is sent.
async fn run_one_prompt(
    session: &AgentSession,
    prompt: PrintPrompt,
    stderr: &Arc<Mutex<Box<dyn Write + Send>>>,
) -> Option<String> {
    let mut options = ovo_harness::PromptOptions::default();
    options.images = prompt.images;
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
            while run.next().await.is_some() {}
            run.outcome().await.err()
        }
        // Print mode drains every run to its settle event before
        // the next prompt, so queueing and handling never happen.
        Ok(_) => None,
        Err(error) => Some(error),
    };
    error.map(|error| match &error {
        ovo_harness::PromptError::Persist(write) => write.operator_detail(),
        other => other.to_string(),
    })
}

#[cfg(unix)]
fn spawn_signal_handlers(
    session: &Arc<AgentSession>,
    code: &Arc<AtomicU8>,
    executor: &Arc<ovo_tools::LocalExecutor>,
    force_exit: &ForceExit,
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
        tasks.push(handle.spawn(async move {
            stream.recv().await;
            let already = code.swap(exit, Ordering::SeqCst);
            if already != 0 {
                force_exit(exit);
            }
            executor.kill_all();
            session.abort().await;
        }));
    }
    tasks
}

/// Non-unix fallback: only Ctrl-C, exiting 130 like SIGINT.
#[cfg(not(unix))]
fn spawn_signal_handlers(
    session: &Arc<AgentSession>,
    code: &Arc<AtomicU8>,
    executor: &Arc<ovo_tools::LocalExecutor>,
    force_exit: &ForceExit,
    handle: &tokio::runtime::Handle,
) -> Vec<tokio::task::JoinHandle<()>> {
    let code = Arc::clone(code);
    let session = Arc::clone(session);
    let executor = Arc::clone(executor);
    let force_exit = Arc::clone(force_exit);
    vec![handle.spawn(async move {
        if tokio::signal::ctrl_c().await.is_err() {
            return;
        }
        let already = code.swap(130, Ordering::SeqCst);
        if already != 0 {
            force_exit(130);
        }
        executor.kill_all();
        session.abort().await;
    })]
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
    }
}

async fn run_text_mode(
    runtime: AgentSessionRuntime,
    executor: Arc<ovo_tools::LocalExecutor>,
    task_handle: tokio::runtime::Handle,
    prompts: Vec<PrintPrompt>,
    streams: PrintStreams,
    force_exit: ForceExit,
) -> PrintOutcome {
    let session = Arc::clone(runtime.session());
    let signal_code = Arc::new(AtomicU8::new(0));
    let signal_tasks =
        spawn_signal_handlers(&session, &signal_code, &executor, &force_exit, &task_handle);
    let stderr = Arc::new(Mutex::new(streams.stderr));
    let mut writer = StdoutWriter::spawn(streams.stdout, &task_handle);
    let mut prompt_error: Option<String> = None;
    for prompt in prompts {
        if signal_code.load(Ordering::SeqCst) != 0 {
            break;
        }
        if let Some(error) = run_one_prompt(&session, prompt, &stderr).await {
            prompt_error = Some(error);
            break;
        }
    }

    let final_messages = session.messages();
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
}
