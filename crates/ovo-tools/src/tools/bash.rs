// Ported from earendil-works/pi packages/coding-agent/src/core/tools/bash.ts (MIT).
//! The `bash` shell execution tool.

use std::path::PathBuf;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use futures::StreamExt as _;
use ovo_agent::{AgentTool, AgentToolResult, ToolCallRequest, ToolRun, ToolRunEvent};
use ovo_ai::types::tool::Tool;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;
use tokio::time::Instant;

use crate::context::ToolContext;
use crate::exec::{
    ExecCommand, ExecEnv, ExecError, ExecEvent, ExecPolicy, ExecRequest, OutputPolicy, Shell,
};
use crate::output::{OutputAccumulator, OutputFileResult, OutputSnapshot};
use crate::text::push_format;
use crate::truncate::{DEFAULT_MAX_BYTES, format_size};

const DESCRIPTION: &str = "Execute a bash command in the current working directory. Returns stdout and stderr. Output is truncated to last 2000 lines or 50KB (whichever is hit first). If truncated, full output is saved to a temp file. Optionally provide a timeout in seconds.";
const SCHEMA: &str = r#"{"type":"object","required":["command"],"properties":{"command":{"type":"string","description":"Shell command to execute"},"timeout":{"type":"number","description":"Timeout in seconds (optional, no default timeout)"}}}"#;
/// `bashOutputSchema`: codemode's result type. Upstream's
/// `createShellToolDefinition` serves this for `powershell` too, so the bytes
/// are shared rather than copied.
pub(super) const OUTPUT_SCHEMA: &str = r#"{"type":"object","required":["output","truncated","exit_code","wall_time_seconds"],"properties":{"output":{"type":"string","description":"Combined stdout and stderr, possibly truncated"},"truncated":{"type":"boolean"},"full_output_path":{"type":"string","description":"Full output, when truncated"},"full_output_error":{"type":"string","description":"Why the full output could not be saved, when truncated and saving failed"},"exit_code":{"type":"number"},"wall_time_seconds":{"type":"number"}}}"#;
const SNIPPET: &str = "Execute bash commands (ls, grep, find, etc.)";
const GUIDELINE: &str =
    "You can inspect PI_* environment variables for current model and session details.";
const THROTTLE: Duration = Duration::from_millis(100);
const MAX_TIMEOUT_MS: f64 = 2_147_483_647.0;
const STRUCTURED_OUTPUT_MAX_BYTES: u64 = 1024 * 1024;

/// Bash tool construction options.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct BashOptions {
    /// Command prefix prepended to every command.
    pub command_prefix: Option<String>,
    /// Explicit shell path.
    pub shell_path: Option<PathBuf>,
    /// Expose session metadata as `PI_*` environment variables.
    pub expose_session_environment: bool,
}

impl Default for BashOptions {
    fn default() -> Self {
        Self {
            command_prefix: None,
            shell_path: None,
            expose_session_environment: true,
        }
    }
}

/// Built-in bash execution tool.
pub struct BashTool {
    context: ToolContext,
    options: BashOptions,
    declaration: Tool,
    output_schema: Map<String, Value>,
    guidelines: Vec<String>,
}

impl std::fmt::Debug for BashTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("BashTool").finish_non_exhaustive()
    }
}

impl BashTool {
    /// Construct the tool for a context.
    #[must_use]
    pub fn new(context: &ToolContext, options: BashOptions) -> Self {
        Self {
            context: context.clone(),
            options,
            declaration: super::tool_declaration("bash", DESCRIPTION, SCHEMA),
            output_schema: super::schema_map(OUTPUT_SCHEMA),
            guidelines: vec![GUIDELINE.to_owned()],
        }
    }

    /// System-prompt snippet.
    #[must_use]
    #[expect(
        clippy::unused_self,
        reason = "the method belongs to the upstream tool object interface although this implementation is constant"
    )]
    pub const fn prompt_snippet(&self) -> &str {
        SNIPPET
    }

    /// System-prompt guidelines. Empty when session-environment exposure is disabled.
    #[must_use]
    pub fn prompt_guidelines(&self) -> &[String] {
        if self.options.expose_session_environment {
            &self.guidelines
        } else {
            &[]
        }
    }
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

async fn emit_output(output: &mut OutputAccumulator, sender: &mpsc::UnboundedSender<ToolRunEvent>) {
    let snapshot = output.snapshot(true).await;
    drop(sender.send(ToolRunEvent::Update(update_result(&snapshot))));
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

fn output_file_details(snapshot: &OutputSnapshot) -> Map<String, Value> {
    let mut details = Map::new();
    if let Some(file) = &snapshot.full_output_file {
        match file {
            OutputFileResult::Saved { path } => {
                details.insert(
                    String::from("fullOutputPath"),
                    Value::String(path.to_string_lossy().into_owned()),
                );
            }
            OutputFileResult::Failed { error } => {
                details.insert(
                    String::from("fullOutputError"),
                    Value::String(error.clone()),
                );
            }
        }
    }
    details
}

fn snapshot_details(snapshot: &OutputSnapshot) -> Value {
    let mut details = Map::new();
    if snapshot.truncation.truncated {
        details.insert(
            String::from("truncation"),
            serde_json::to_value(&snapshot.truncation).unwrap_or(Value::Null),
        );
    }
    details.extend(output_file_details(snapshot));
    Value::Object(details)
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
    let mut details = None;
    if truncation.truncated {
        details = Some(snapshot_details(snapshot));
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

fn update_result(snapshot: &OutputSnapshot) -> AgentToolResult {
    let mut result = AgentToolResult::text(snapshot.content.clone());
    result.details = Some(snapshot_details(snapshot));
    result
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

impl AgentTool for BashTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }

    fn output_schema(&self) -> Option<&Map<String, Value>> {
        Some(&self.output_schema)
    }

    fn label(&self) -> &'static str {
        "bash"
    }

    #[expect(
        clippy::excessive_nesting,
        clippy::too_many_lines,
        reason = "tool execution keeps upstream's nested validation, cancellation, filesystem, and result branches in one operation"
    )]
    fn execute(&self, call: ToolCallRequest) -> ToolRun {
        let context = self.context.clone();
        let options = self.options.clone();
        tool_stream(move |sender| async move {
            let initial = AgentToolResult::default();
            drop(sender.send(ToolRunEvent::Update(initial)));
            let finish_error = |message: String| {
                drop(
                    sender.send(ToolRunEvent::Finished(Err(ovo_agent::ToolError::new(
                        message,
                    )))),
                );
            };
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
                    finish_error(message);
                    return;
                }
            };
            let resolved_command = options
                .command_prefix
                .as_ref()
                .map_or_else(|| command.clone(), |prefix| format!("{prefix}\n{command}"));
            let environment = ExecEnv {
                base: context.env_base.clone(),
                path_prepend: context.bin_dir.clone(),
                remove: vec![
                    String::from("PI_SESSION_ID"),
                    String::from("PI_SESSION_FILE"),
                    String::from("PI_PROVIDER"),
                    String::from("PI_MODEL"),
                    String::from("PI_REASONING_LEVEL"),
                ],
                set: session_env(&context, options.expose_session_environment),
            };
            let policy = ExecPolicy {
                env: environment,
                timeout,
                output: OutputPolicy {
                    spill_dir: context.temp_dir.clone(),
                    ..OutputPolicy::default()
                },
                kill: crate::KillPolicy::ProcessTree,
                ..ExecPolicy::new(context.cwd.clone())
            };
            let mut output = OutputAccumulator::new(
                policy.output.max_lines,
                policy.output.max_bytes,
                policy.output.spill_dir.clone(),
                policy.output.spill_prefix.clone(),
            );
            let request = ExecRequest::new(
                ExecCommand::Shell {
                    shell: Shell::Bash {
                        path: options.shell_path.clone(),
                    },
                    command: resolved_command,
                },
                policy,
                call.signal.clone(),
            );
            let started_at = Instant::now();
            let mut exec = context.executor.exec(request);
            let mut update_dirty = false;
            let mut last_update = None::<Instant>;
            let mut timer = None::<Pin<Box<tokio::time::Sleep>>>;
            let exit = loop {
                tokio::select! {
                    item = exec.next() => {
                        match item {
                            Some(ExecEvent::Output(bytes) | ExecEvent::Stderr(bytes)) => {
                                output.append(&bytes).await;
                                update_dirty = true;
                                let now = Instant::now();
                                let due = last_update.is_none_or(|last| now.duration_since(last) >= THROTTLE);
                                if due {
                                    timer = None;
                                    emit_output(&mut output, &sender).await;
                                    update_dirty = false;
                                    last_update = Some(now);
                                } else if timer.is_none() {
                                    let last = last_update.unwrap_or(now);
                                    timer = Some(Box::pin(tokio::time::sleep_until(last + THROTTLE)));
                                }
                            }
                            Some(ExecEvent::Exit(result)) => break result,
                            None => break Err(ExecError::Backend(String::from("executor ended without an exit"))),
                        }
                    }
                    () = async {
                        if let Some(timer) = &mut timer { timer.as_mut().await } else { std::future::pending::<()>().await }
                    }, if update_dirty => {
                        timer = None;
                        emit_output(&mut output, &sender).await;
                        update_dirty = false;
                        last_update = Some(Instant::now());
                    }
                }
            };

            output.finish().await;
            if update_dirty {
                emit_output(&mut output, &sender).await;
            }
            output.close_temp_file().await;
            let snapshot = output.snapshot(true).await;

            if let Err(error) = exit {
                let (text, _) = format_output(&snapshot, &output, "");
                let message = match error {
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
                };
                finish_error(message);
                return;
            }

            let Ok(exit) = exit else {
                finish_error(String::from("executor ended without an exit"));
                return;
            };
            let (output_text, details) = format_output(&snapshot, &output, "(no output)");
            let Some(exit_code) = exit.code else {
                finish_error(append_status(
                    &output_text,
                    "Command terminated without an exit code",
                ));
                return;
            };
            let wall_time_seconds = (started_at.elapsed().as_secs_f64() * 10.0).round() / 10.0;
            let full_output = output.read_full_output(STRUCTURED_OUTPUT_MAX_BYTES).await;
            let mut structured = Map::new();
            structured.insert(
                String::from("output"),
                Value::String(full_output.content.clone()),
            );
            structured.insert(
                String::from("truncated"),
                Value::Bool(full_output.truncated),
            );
            if full_output.truncated
                && let Some(OutputFileResult::Saved { path }) = &snapshot.full_output_file
            {
                structured.insert(
                    String::from("full_output_path"),
                    Value::String(path.to_string_lossy().into_owned()),
                );
            }
            if full_output.truncated
                && let Some(OutputFileResult::Failed { error }) = &snapshot.full_output_file
            {
                structured.insert(
                    String::from("full_output_error"),
                    Value::String(error.clone()),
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
            drop(sender.send(ToolRunEvent::Finished(Ok(result))));
        })
    }
}
