// Ported from earendil-works/pi packages/coding-agent/src/core/tools/bash.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/tools/powershell.ts (MIT).
//! Shared streaming execution engine for the `bash` and `powershell` tools.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use futures::StreamExt as _;
use ovo_agent::{AgentToolResult, ToolCallRequest, ToolError, ToolRun, ToolRunEvent};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::context::ToolContext;
use crate::exec::{
    ExecCommand, ExecEnv, ExecError, ExecEvent, ExecExit, ExecPolicy, ExecRequest, ExecRun,
    OutputPolicy, Shell,
};
use crate::output::{OutputAccumulator, OutputFileResult, OutputSnapshot};
use crate::text::push_format;
use crate::truncate::{DEFAULT_MAX_BYTES, format_size};

/// `bashOutputSchema`: codemode's result type. Upstream's
/// `createShellToolDefinition` serves this for `powershell` too, so the bytes
/// are shared rather than copied.
pub(super) const OUTPUT_SCHEMA: &str = r#"{"type":"object","required":["output","truncated","exit_code","wall_time_seconds"],"properties":{"output":{"type":"string","description":"Combined stdout and stderr, possibly truncated"},"truncated":{"type":"boolean"},"full_output_path":{"type":"string","description":"Full output, when truncated"},"full_output_error":{"type":"string","description":"Why the full output could not be saved, when truncated and saving failed"},"exit_code":{"type":"number"},"wall_time_seconds":{"type":"number"}}}"#;
pub(super) const GUIDELINE: &str =
    "You can inspect PI_* environment variables for current model and session details.";

const THROTTLE: Duration = Duration::from_millis(100);
const MAX_TIMEOUT_MS: f64 = 2_147_483_647.0;
const STRUCTURED_OUTPUT_MAX_BYTES: u64 = 1024 * 1024;

pub(super) struct ShellExecution {
    pub context: ToolContext,
    pub shell: Shell,
    pub command_prefix: Option<String>,
    pub expose_session_environment: bool,
    pub spill_prefix: &'static str,
}

struct ToolRunStream {
    receiver: mpsc::UnboundedReceiver<ToolRunEvent>,
    driver: futures::future::BoxFuture<'static, ()>,
    driver_done: bool,
}

impl futures::Stream for ToolRunStream {
    type Item = ToolRunEvent;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Poll::Ready(event) = self.receiver.poll_recv(context) {
            return Poll::Ready(event);
        }
        if !self.driver_done {
            if self.driver.as_mut().poll(context) == Poll::Ready(()) {
                self.driver_done = true;
            }
            if let Poll::Ready(event) = self.receiver.poll_recv(context) {
                return Poll::Ready(event);
            }
        }
        if self.driver_done {
            Poll::Ready(None)
        } else {
            Poll::Pending
        }
    }
}

fn tool_stream<F, M>(make: M) -> ToolRun
where
    M: FnOnce(mpsc::UnboundedSender<ToolRunEvent>) -> F + Send + 'static,
    F: Future<Output = ()> + Send + 'static,
{
    let (sender, receiver) = mpsc::unbounded_channel();
    Box::pin(ToolRunStream {
        receiver,
        driver: Box::pin(make(sender)),
        driver_done: false,
    })
}

fn resolve_timeout(timeout: Option<f64>) -> Result<Option<Duration>, String> {
    let Some(timeout) = timeout else {
        return Ok(None);
    };
    if !timeout.is_finite() || timeout <= 0.0 {
        return Err(String::from(
            "Invalid timeout: must be a finite number of seconds",
        ));
    }
    if timeout * 1000.0 > MAX_TIMEOUT_MS {
        return Err(String::from(
            "Invalid timeout: maximum is 2147483.647 seconds",
        ));
    }
    Ok(Some(Duration::from_secs_f64(timeout)))
}

fn insert_output_file(
    map: &mut Map<String, Value>,
    snapshot: &OutputSnapshot,
    path_key: &str,
    error_key: &str,
) {
    let Some(file) = &snapshot.full_output_file else {
        return;
    };
    match file {
        OutputFileResult::Saved { path } => {
            map.insert(
                path_key.to_owned(),
                Value::String(path.to_string_lossy().into_owned()),
            );
        }
        OutputFileResult::Failed { error } => {
            map.insert(error_key.to_owned(), Value::String(error.clone()));
        }
    }
}

fn snapshot_details(snapshot: &OutputSnapshot) -> Value {
    let mut details = Map::new();
    if snapshot.truncation.truncated {
        details.insert(
            String::from("truncation"),
            serde_json::to_value(&snapshot.truncation).unwrap_or(Value::Null),
        );
    }
    insert_output_file(&mut details, snapshot, "fullOutputPath", "fullOutputError");
    Value::Object(details)
}

fn update_result(snapshot: &OutputSnapshot) -> AgentToolResult {
    let mut result = AgentToolResult::text(snapshot.content.clone());
    result.details = Some(snapshot_details(snapshot));
    result
}

async fn emit_output(output: &mut OutputAccumulator, sender: &mpsc::UnboundedSender<ToolRunEvent>) {
    let snapshot = output.snapshot(true).await;
    drop(sender.send(ToolRunEvent::Update(update_result(&snapshot))));
}

fn format_output(
    snapshot: &OutputSnapshot,
    output: &OutputAccumulator,
    empty_text: &str,
) -> (String, Option<Value>) {
    let truncation = &snapshot.truncation;
    let mut text = if snapshot.content.is_empty() {
        empty_text.to_owned()
    } else {
        snapshot.content.clone()
    };
    if !truncation.truncated {
        return (text, None);
    }
    let details = Some(snapshot_details(snapshot));
    let full_output = match &snapshot.full_output_file {
        Some(OutputFileResult::Failed { error }) => {
            format!("Could not save the full output: {error}")
        }
        Some(OutputFileResult::Saved { path }) => {
            format!("Full output: {}", path.to_string_lossy())
        }
        None => String::from("Full output: unavailable"),
    };
    let start_line = truncation.total_lines - truncation.output_lines + 1;
    let end_line = truncation.total_lines;
    if truncation.last_line_partial {
        let last_line_size = format_size(output.last_line_bytes() as u64);
        push_format(
            &mut text,
            format_args!(
                "\n\n[Showing last {} of line {start_line} (line is {last_line_size}). {full_output}]",
                format_size(truncation.output_bytes as u64)
            ),
        );
    } else if truncation.truncated_by == Some(crate::TruncatedBy::Lines) {
        push_format(
            &mut text,
            format_args!(
                "\n\n[Showing lines {start_line}-{end_line} of {}. {full_output}]",
                truncation.total_lines
            ),
        );
    } else {
        push_format(
            &mut text,
            format_args!(
                "\n\n[Showing lines {start_line}-{end_line} of {} ({} limit). {full_output}]",
                truncation.total_lines,
                format_size(DEFAULT_MAX_BYTES as u64)
            ),
        );
    }
    (text, details)
}

fn append_status(text: &str, status: &str) -> String {
    if text.is_empty() {
        status.to_owned()
    } else {
        format!("{text}\n\n{status}")
    }
}

fn session_env(context: &ToolContext, expose: bool) -> Vec<(String, String)> {
    let mut set = Vec::new();
    if !expose {
        return set;
    }
    if let Some(session) = &context.session {
        set.push((String::from("PI_SESSION_ID"), session.session_id()));
        if let Some(file) = session.session_file() {
            set.push((
                String::from("PI_SESSION_FILE"),
                file.to_string_lossy().into_owned(),
            ));
        }
        if let Some(model) = session.model() {
            set.push((String::from("PI_PROVIDER"), model.provider.to_string()));
            set.push((String::from("PI_MODEL"), model.id));
        }
        if let Some(level) = session.thinking_level() {
            set.push((String::from("PI_REASONING_LEVEL"), level));
        }
    }
    set
}

fn build_request(
    spec: ShellExecution,
    command: String,
    timeout: Option<Duration>,
    signal: CancellationToken,
) -> (ExecRequest, OutputAccumulator, std::sync::Arc<dyn crate::exec::Executor>) {
    let resolved_command = match &spec.command_prefix {
        Some(prefix) => format!("{prefix}\n{command}"),
        None => command,
    };
    let environment = ExecEnv {
        base: spec.context.env_base.clone(),
        path_prepend: spec.context.bin_dir.clone(),
        remove: vec![
            String::from("PI_SESSION_ID"),
            String::from("PI_SESSION_FILE"),
            String::from("PI_PROVIDER"),
            String::from("PI_MODEL"),
            String::from("PI_REASONING_LEVEL"),
        ],
        set: session_env(&spec.context, spec.expose_session_environment),
    };
    let policy = ExecPolicy {
        env: environment,
        timeout,
        output: OutputPolicy {
            spill_dir: spec.context.temp_dir.clone(),
            spill_prefix: String::from(spec.spill_prefix),
            ..OutputPolicy::default()
        },
        kill: crate::KillPolicy::ProcessTree,
        ..ExecPolicy::new(spec.context.cwd.clone())
    };
    let output = OutputAccumulator::new(
        policy.output.max_lines,
        policy.output.max_bytes,
        policy.output.spill_dir.clone(),
        policy.output.spill_prefix.clone(),
    );
    let request = ExecRequest::new(
        ExecCommand::Shell {
            shell: spec.shell,
            command: resolved_command,
        },
        policy,
        signal,
    );
    (request, output, spec.context.executor)
}

struct ThrottleState {
    dirty: bool,
    last_update: Option<Instant>,
    timer: Option<Pin<Box<tokio::time::Sleep>>>,
}

impl ThrottleState {
    const fn new() -> Self {
        Self {
            dirty: false,
            last_update: None,
            timer: None,
        }
    }

    async fn flush(
        &mut self,
        output: &mut OutputAccumulator,
        sender: &mpsc::UnboundedSender<ToolRunEvent>,
        now: Instant,
    ) {
        self.timer = None;
        emit_output(output, sender).await;
        self.dirty = false;
        self.last_update = Some(now);
    }

    async fn on_chunk(
        &mut self,
        bytes: &[u8],
        output: &mut OutputAccumulator,
        sender: &mpsc::UnboundedSender<ToolRunEvent>,
    ) {
        output.append(bytes).await;
        self.dirty = true;
        let now = Instant::now();
        let due = self
            .last_update
            .is_none_or(|last| now.duration_since(last) >= THROTTLE);
        if due {
            self.flush(output, sender, now).await;
        } else if self.timer.is_none() {
            let last = self.last_update.unwrap_or(now);
            self.timer = Some(Box::pin(tokio::time::sleep_until(last + THROTTLE)));
        }
    }
}

async fn drive_exec(
    exec: &mut ExecRun,
    output: &mut OutputAccumulator,
    sender: &mpsc::UnboundedSender<ToolRunEvent>,
) -> Result<ExecExit, ExecError> {
    let mut throttle = ThrottleState::new();
    let exit = loop {
        tokio::select! {
            item = exec.next() => match item {
                Some(ExecEvent::Output(bytes) | ExecEvent::Stderr(bytes)) => {
                    throttle.on_chunk(&bytes, output, sender).await;
                }
                Some(ExecEvent::Exit(result)) => break result,
                None => break Err(ExecError::Backend(String::from("executor ended without an exit"))),
            },
            () = async {
                if let Some(timer) = &mut throttle.timer {
                    timer.as_mut().await
                } else {
                    std::future::pending::<()>().await
                }
            }, if throttle.dirty => {
                throttle.flush(output, sender, Instant::now()).await;
            }
        }
    };
    output.finish().await;
    if throttle.dirty {
        emit_output(output, sender).await;
    }
    output.close_temp_file().await;
    exit
}

fn format_exec_error(
    error: ExecError,
    timeout_parameter: Option<f64>,
    snapshot: &OutputSnapshot,
    output: &OutputAccumulator,
) -> String {
    let (text, _) = format_output(snapshot, output, "");
    match error {
        ExecError::Aborted => append_status(&text, "Command aborted"),
        ExecError::TimedOut {
            timeout: elapsed_timeout,
            shell_exit,
        } => {
            let seconds = timeout_parameter.map_or_else(
                || ovo_ai::text::js_number_to_string(elapsed_timeout.as_secs_f64()),
                ovo_ai::text::js_number_to_string,
            );
            let mut status = format!("Command timed out after {seconds} seconds");
            if let Some(shell_exit) = shell_exit {
                push_format(
                    &mut status,
                    format_args!(
                        ". The shell exited with code {} after {} seconds, but background processes it started kept writing output until the timeout.",
                        shell_exit.exit_code,
                        ovo_ai::text::js_number_to_string(shell_exit.after_seconds)
                    ),
                );
            }
            append_status(&text, &status)
        }
        other => other.to_string(),
    }
}

async fn build_success_result(
    exit: ExecExit,
    snapshot: &OutputSnapshot,
    output: &OutputAccumulator,
    started_at: Instant,
) -> Result<AgentToolResult, String> {
    let (output_text, details) = format_output(snapshot, output, "(no output)");
    let Some(exit_code) = exit.code else {
        return Err(append_status(
            &output_text,
            "Command terminated without an exit code",
        ));
    };
    let wall_time_seconds = (started_at.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    let full_output = output.read_full_output(STRUCTURED_OUTPUT_MAX_BYTES).await;
    let truncated = full_output.truncated;
    let mut structured = Map::new();
    structured.insert(String::from("output"), Value::String(full_output.content));
    structured.insert(String::from("truncated"), Value::Bool(truncated));
    if truncated {
        insert_output_file(
            &mut structured,
            snapshot,
            "full_output_path",
            "full_output_error",
        );
    }
    structured.insert(String::from("exit_code"), json!(exit_code));
    structured.insert(String::from("wall_time_seconds"), json!(wall_time_seconds));
    let mut result = if exit_code == 0 {
        AgentToolResult::text(output_text)
    } else {
        AgentToolResult::text(append_status(
            &output_text,
            &format!("Command exited with code {exit_code}"),
        ))
    };
    result.details = details;
    result.structured_content = Some(Value::Object(structured));
    if exit_code != 0 {
        result.is_error = Some(true);
    }
    Ok(result)
}

pub(super) fn execute_shell(spec: ShellExecution, call: ToolCallRequest) -> ToolRun {
    tool_stream(move |sender| async move {
        drop(sender.send(ToolRunEvent::Update(AgentToolResult::default())));
        let command = call
            .params
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let timeout_parameter = call.params.get("timeout").and_then(Value::as_f64);
        let timeout = match resolve_timeout(timeout_parameter) {
            Ok(timeout) => timeout,
            Err(message) => {
                drop(sender.send(ToolRunEvent::Finished(Err(ToolError::new(message)))));
                return;
            }
        };
        let (request, mut output, executor) = build_request(spec, command, timeout, call.signal);
        let started_at = Instant::now();
        let mut exec = executor.exec(request);
        let exit = drive_exec(&mut exec, &mut output, &sender).await;
        let snapshot = output.snapshot(true).await;
        let outcome = match exit {
            Err(error) => Err(ToolError::new(format_exec_error(
                error,
                timeout_parameter,
                &snapshot,
                &output,
            ))),
            Ok(exit) => build_success_result(exit, &snapshot, &output, started_at)
                .await
                .map_err(ToolError::new),
        };
        drop(sender.send(ToolRunEvent::Finished(outcome)));
    })
}
