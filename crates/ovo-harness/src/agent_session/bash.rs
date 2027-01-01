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
    let batch = {
        let mut state = shared.lock();
        state.pending_bash_messages.push(message);
        if shared.writer.persist_error().is_some() {
            if state.writer_poison_noted {
                state.bash_recording_failures = state.bash_recording_failures.saturating_add(1);
            } else {
                state.note_writer_poison();
            }
            return;
        }
        if state.active {
            return;
        }
        std::mem::take(&mut state.pending_bash_messages)
    };
    drop(flush_bash_messages(shared, batch).await);
}

/// `_flushPendingBashMessages` (agent-session.ts L4176-L4184): append the
/// queued messages in order and rebuild the model context from the session
/// projection once.
pub(super) async fn flush_bash_messages(
    shared: &Arc<Shared>,
    messages: Vec<AgentMessage>,
) -> Result<(), crate::writer::WriteError> {
    if messages.is_empty() {
        return Ok(());
    }
    let result = append_bash_messages(shared, messages).await;
    refresh_finalized_context(shared).await;
    result
}

pub(super) async fn append_bash_messages(
    shared: &Arc<Shared>,
    messages: Vec<AgentMessage>,
) -> Result<(), crate::writer::WriteError> {
    let mut pending = messages.into_iter();
    while let Some(message) = pending.next() {
        if let Err(error) = shared
            .append(AppendSource::Shell, message_entry(&message))
            .await
        {
            let mut state = shared.lock();
            state.bash_recording_failures = state
                .bash_recording_failures
                .saturating_add(u64::try_from(pending.len()).unwrap_or(u64::MAX));
            let mut remaining =
                Vec::with_capacity(1 + pending.len() + state.pending_bash_messages.len());
            remaining.push(message);
            remaining.extend(pending);
            remaining.append(&mut state.pending_bash_messages);
            state.pending_bash_messages = remaining;
            drop(state);
            return Err(error);
        }
    }
    Ok(())
}

/// Drain the pending list and flush it; the upstream flush points
/// (agent-session.ts L2012/L2019/L2045) call this.
pub(super) async fn flush_pending_bash_messages(
    shared: &Arc<Shared>,
) -> Result<(), crate::writer::WriteError> {
    let messages = {
        let mut state = shared.lock();
        if let Some(error) = shared.writer.persist_error() {
            state.note_writer_poison();
            return Err(error);
        }
        std::mem::take(&mut state.pending_bash_messages)
    };
    flush_bash_messages(shared, messages).await
}

/// `_refreshFinalizedContext` (agent-session.ts L1026-L1032): rebuild the
/// agent transcript from the session projection.
pub(super) async fn refresh_finalized_context(shared: &Arc<Shared>) {
    let Some(messages) = shared.writer.projection_messages().await else {
        return;
    };
    if let Some(agent) = shared.agent() {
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

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    use ovo_agent::AgentMessage;
    use ovo_session::{BashExecutionMessage, SessionMessage, Sources, SystemSources};
    use serde_json::Value;

    use super::append_bash_messages;
    use crate::agent_session::Shared;
    use crate::writer::SessionWriter;

    struct FailAtSources {
        calls: AtomicUsize,
        target: usize,
        path: Arc<OnceLock<std::path::PathBuf>>,
    }

    impl Sources for FailAtSources {
        fn now_ms(&self) -> i64 {
            1_700_000_001_000
        }

        fn random_uuid(&self) -> String {
            if let Some(path) = self.path.get()
                && self.calls.fetch_add(1, Ordering::SeqCst) == self.target
            {
                std::fs::rename(path, path.with_extension("original")).expect("rename");
                std::fs::create_dir(path).expect("block append");
            }
            SystemSources.random_uuid()
        }

        fn uuid_v7(&self) -> String {
            SystemSources.uuid_v7()
        }
    }

    fn bash_message(command: &str) -> AgentMessage {
        SessionMessage::BashExecution(BashExecutionMessage {
            command: command.to_owned(),
            output: String::new(),
            exit_code: Some(0),
            cancelled: false,
            truncated: false,
            full_output_path: None,
            full_output_error: None,
            timestamp: 0,
            exclude_from_context: Some(false),
        })
        .to_agent_message()
        .expect("bash message")
    }

    fn pending_commands(shared: &Shared) -> Vec<String> {
        shared
            .lock()
            .pending_bash_messages
            .iter()
            .filter_map(|message| {
                let raw = ovo_ai::json::to_string(message).ok()?;
                let value: Value = ovo_ai::json::from_str(&raw).ok()?;
                value
                    .get("command")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .collect()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn append_bash_messages_preserves_suffix_order() {
        for (fail_at, expected) in [
            (0_usize, &["first", "second", "third", "fourth"][..]),
            (1_usize, &["second", "third", "fourth"][..]),
        ] {
            let temp = tempfile::tempdir().expect("tempdir");
            let root = temp.path().to_path_buf();
            let block_path = Arc::new(OnceLock::new());
            let sources: Arc<dyn Sources> = Arc::new(FailAtSources {
                calls: AtomicUsize::new(0),
                target: fail_at,
                path: Arc::clone(&block_path),
            });
            let store = ovo_session::SessionStore::new(root.join("agent"), Arc::clone(&sources));
            let mut session = store
                .create(
                    &root.join("work").to_string_lossy(),
                    ovo_session::CreateOptions::default(),
                )
                .expect("session");
            session
                .append(ovo_session::NewEntry::Message(bash_message("seed")))
                .expect("seed");
            block_path
                .set(session.session_file().expect("path").to_path_buf())
                .expect("arm path");
            let writer = Arc::new(SessionWriter::spawn(session).expect("writer"));
            let shared = Arc::new(Shared {
                writer,
                state: Arc::default(),
                agent: OnceLock::new(),
                settings: Arc::new(Mutex::new(ovo_config::SettingsManager::in_memory(
                    serde_json::Map::new(),
                ))),
                stream_fn: Mutex::new(None),
                base_stream_options: Mutex::new(None),
                sources,
                extensions: Arc::new(ovo_ext::Runner::empty()).into(),
            });
            shared
                .lock()
                .pending_bash_messages
                .push(bash_message("fourth"));
            let batch = vec![
                bash_message("first"),
                bash_message("second"),
                bash_message("third"),
            ];
            assert!(
                append_bash_messages(&shared, batch).await.is_err(),
                "fail_at={fail_at}: expected error"
            );
            assert_eq!(pending_commands(&shared), expected, "fail_at={fail_at}");
            assert_eq!(
                shared.lock().bash_recording_failures,
                u64::try_from(expected.len()).expect("fit"),
                "fail_at={fail_at}: failure count"
            );
        }
    }
}
