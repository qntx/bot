// Ported from earendil-works/pi packages/coding-agent/src/core/agent-session.ts (MIT).
//! User shell execution session surface (`agent-session.ts` L4091-L4184).

use std::path::PathBuf;
use std::sync::Arc;

use ovo_agent::AgentMessage;
use ovo_session::{BashExecutionMessage, SessionMessage};
use ovo_tools::{ExecCommand, ExecEnv, ExecPolicy, ExecRequest, Shell, UserBashResult};
use tokio_util::sync::CancellationToken;

use super::{AppendSource, Shared};
use crate::writer::message_entry;

/// Options of one `execute_bash` call (agent-session.ts L4095-L4099).
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct BashExecutionOptions {
    /// Exclude the command output from the model context (`!!` prefix).
    /// `Some(false)` serializes explicitly, like upstream's object literal.
    pub exclude_from_context: Option<bool>,
    /// Optional request identifier echoed on shell output updates, not stored in history.
    pub id: Option<String>,
}

/// Build the execution request for one user shell command, mirroring the
/// local `BashOperations` wiring: shell selection plus the session
/// environment of the bash tool without its timeout.
pub(super) fn bash_request(
    resolved_command: String,
    shell_path: Option<PathBuf>,
    cwd: PathBuf,
    executor_env: ExecEnv,
    temp_dir: PathBuf,
    token: CancellationToken,
) -> ExecRequest {
    let mut policy = ExecPolicy::new(cwd);
    policy.env = executor_env;
    policy.timeout = None;
    policy.output.spill_dir = temp_dir;
    policy.kill = ovo_tools::KillPolicy::ProcessTree;
    ExecRequest::new(
        ExecCommand::Shell {
            shell: Shell::Bash { path: shell_path },
            command: resolved_command,
        },
        policy,
        token,
    )
}

/// `recordBashResult` (agent-session.ts L4129-L4153): build the
/// `bashExecution` message and either defer it while streaming or append it
/// immediately. The original command text is recorded, not the
/// prefix-resolved one.
pub(super) async fn record_bash_result(
    shared: &Arc<Shared>,
    command: &str,
    result: &UserBashResult,
    exclude_from_context: Option<bool>,
) {
    let message = BashExecutionMessage {
        command: command.to_owned(),
        output: result.output.clone(),
        exit_code: result.exit_code.map(i64::from),
        cancelled: result.cancelled,
        truncated: result.truncated,
        full_output_path: result
            .full_output_path
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned()),
        full_output_error: result.full_output_error.clone(),
        timestamp: shared.sources.now_ms(),
        exclude_from_context,
    };
    let Ok(message) = SessionMessage::BashExecution(message).to_agent_message() else {
        // Serialization of plain strings and integers cannot fail; a
        // failure here is a porting bug the tests surface, and dropping
        // the record matches the writer's persist-error discipline.
        return;
    };
    // The streaming check and the push share one guard (review C6): a
    // result recorded while `post_run_loop` flushes must either join the
    // pending list before the flush re-checks it or take the direct path
    // after `active` cleared, never strand in between.
    {
        let mut state = shared.lock();
        if state.active {
            state.pending_bash_messages.push(message);
            drop(state);
            return;
        }
        drop(state);
    }
    flush_bash_messages(shared, vec![message]).await;
}

/// `_flushPendingBashMessages` (agent-session.ts L4176-L4184): append the
/// queued messages in order and rebuild the model context from the session
/// projection once.
pub(super) async fn flush_bash_messages(shared: &Arc<Shared>, messages: Vec<AgentMessage>) {
    if messages.is_empty() {
        return;
    }
    append_bash_messages(shared, messages).await;
    refresh_finalized_context(shared).await;
}

pub(super) async fn append_bash_messages(shared: &Arc<Shared>, messages: Vec<AgentMessage>) {
    for message in messages {
        drop(
            shared
                .append(AppendSource::Shell, message_entry(&message))
                .await,
        );
    }
}

/// Drain the pending list and flush it; the upstream flush points
/// (agent-session.ts L2012/L2019/L2045) call this.
pub(super) async fn flush_pending_bash_messages(shared: &Arc<Shared>) {
    let messages = std::mem::take(&mut shared.lock().pending_bash_messages);
    flush_bash_messages(shared, messages).await;
}

/// `_refreshFinalizedContext` (agent-session.ts L1026-L1032): rebuild the
/// agent transcript from the session projection.
pub(super) async fn refresh_finalized_context(shared: &Arc<Shared>) {
    let Some(messages) = shared.writer.projection_messages().await else {
        return;
    };
    let agent = shared
        .agent
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    if let Some(agent) = agent {
        agent.replace_messages(messages);
    }
}

/// In-process executor that replays an extension-provided [`ovo_ext::ShellOutput`]
/// through [`ovo_tools::execute_user_bash`] without spawning a subprocess.
struct SyntheticShellExecutor(std::sync::Mutex<Option<ovo_ext::ShellOutput>>);

impl ovo_tools::Executor for SyntheticShellExecutor {
    fn exec(&self, _request: ExecRequest) -> ovo_tools::ExecRun {
        let output = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        let mut events = Vec::with_capacity(2);
        let exit_code = match output {
            Some(out) => {
                if !out.output.is_empty() {
                    events.push(ovo_tools::ExecEvent::Output(out.output.into()));
                }
                out.exit_code
            }
            None => None,
        };
        events.push(ovo_tools::ExecEvent::Exit(Ok(ovo_tools::ExecExit::new(
            exit_code,
        ))));
        Box::pin(futures::stream::iter(events))
    }

    fn open_stdio(
        &self,
        _request: ExecRequest,
    ) -> ovo_ai::provider::BoxFuture<'static, Result<ovo_tools::StdioRun, ovo_tools::ExecError>>
    {
        Box::pin(async {
            Err(ovo_tools::ExecError::Backend(
                "stdio unsupported".to_owned(),
            ))
        })
    }
}

/// Replay an extension-supplied shell output through `ovo_tools::execute_user_bash`,
/// preserving its `cancelled` and `truncated` flags without spawning a process.
pub(super) async fn execute_synthetic_output<OnChunk, OnChunkFuture>(
    out: ovo_ext::ShellOutput,
    request: ExecRequest,
    on_chunk: OnChunk,
) -> Result<UserBashResult, ovo_tools::UserBashError>
where
    OnChunk: FnMut(String) -> OnChunkFuture,
    OnChunkFuture: Future<Output = ()>,
{
    let cancelled = out.cancelled;
    let truncated = out.truncated;
    let executor = SyntheticShellExecutor(std::sync::Mutex::new(Some(out)));
    let mut result = ovo_tools::execute_user_bash(&executor, request, on_chunk).await?;
    result.cancelled |= cancelled;
    result.truncated |= truncated;
    Ok(result)
}
