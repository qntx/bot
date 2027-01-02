//! Generation-bound [`ExtensionContext`] and [`CommandContext`] backed by [`AgentSession`].
//!
//! Host handles retain only [`Weak<AgentSession>`] so contexts never introduce
//! reference cycles that keep a retired session, agent, or writer alive.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};
use std::time::Duration;

use futures::StreamExt as _;
use futures::future::BoxFuture;
use ovo_ai::types::model::ModelThinkingLevel;
use ovo_ext::{
    CommandContext, CommandForkPosition, CommandHost, ContextGate, ContextSnapshot, ExecRequest,
    ExecResult, ExtensionContext, ExtensionError, FlagValue, HostContext, NavigateOptions,
    NavigateResult, TransitionResult,
};
use ovo_session::NewEntry;
use ovo_tools::{ExecCommand, ExecError, ExecEvent, ExecPolicy};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use super::compaction::CompactError;
use super::select::ModelSelectError;
use super::tree::NavigateTreeOptions;
use super::{AgentSession, AppendSource, ReloadError};
use crate::resources::slash::ExtensionCommand;
use crate::resources::source_info::{SourceInfo, SourceScope};
use crate::writer::WriteError;

const DEFAULT_MAX_BUFFER: usize = 1_048_576;

pub(crate) enum TransitionOp {
    NewSession {
        parent_session: Option<String>,
    },
    SwitchSession {
        path: PathBuf,
    },
    Fork {
        entry_id: String,
        position: CommandForkPosition,
    },
}

pub(crate) struct TransitionRequest {
    pub(crate) generation: u64,
    pub(crate) op: TransitionOp,
    pub(crate) reply: oneshot::Sender<Result<TransitionResult, ExtensionError>>,
}

pub(super) struct SessionHostContext {
    session: Weak<AgentSession>,
    gate: ContextGate,
}

impl SessionHostContext {
    pub(super) const fn new(session: Weak<AgentSession>, gate: ContextGate) -> Self {
        Self { session, gate }
    }
}

enum IdleWait {
    Idle,
    Yield,
    Settled(super::Settled),
}

impl SessionHostContext {
    fn live_session(&self) -> Result<Arc<AgentSession>, ExtensionError> {
        self.gate.check()?;
        let session = self.session.upgrade().ok_or(ExtensionError::StaleContext)?;
        session.context_gate.check()?;
        Ok(session)
    }
}

const fn map_write_error(error: &WriteError) -> ExtensionError {
    match error {
        WriteError::Closed => ExtensionError::StaleContext,
        _ => ExtensionError::Failed,
    }
}

fn resolve_exec_cwd(session_cwd: &Path, requested: Option<PathBuf>) -> PathBuf {
    let Some(path) = requested else {
        return session_cwd.to_path_buf();
    };
    if path.is_absolute() {
        path
    } else {
        session_cwd.join(path)
    }
}

/// Convert captured bytes into UTF-8 text without exceeding `bytes.len()` or
/// emitting a trailing U+FFFD when truncation slices a multi-byte scalar value.
fn truncate_utf8_bytes(bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        match std::str::from_utf8(rest) {
            Ok(valid) => {
                out.push_str(valid);
                break;
            }
            Err(error) => {
                let valid = error.valid_up_to();
                if valid > 0
                    && let Some(slice) = rest.get(..valid)
                    && let Ok(prefix) = std::str::from_utf8(slice)
                {
                    out.push_str(prefix);
                }
                let Some(bad_len) = error.error_len() else {
                    break;
                };
                let Some(next) = rest.get(valid + bad_len..) else {
                    break;
                };
                rest = next;
            }
        }
    }
    out
}

fn append_bounded(
    target: &mut Vec<u8>,
    chunk: &[u8],
    total: &mut usize,
    limit: usize,
    truncated: &mut bool,
    cancel: &CancellationToken,
) {
    if *truncated {
        return;
    }
    let remaining = limit.saturating_sub(*total);
    if chunk.len() <= remaining {
        target.extend_from_slice(chunk);
        *total += chunk.len();
    } else if let Some(prefix) = chunk.get(..remaining) {
        target.extend_from_slice(prefix);
        *total += remaining;
        *truncated = true;
        cancel.cancel();
    }
}

impl HostContext for SessionHostContext {
    fn snapshot(&self) -> BoxFuture<'_, Result<ContextSnapshot, ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            let (session_name, leaf_id) = session
                .read_session(|manager| {
                    (
                        manager.session().session_name(),
                        manager.session().leaf_id().map(str::to_owned),
                    )
                })
                .await
                .map_err(|error| map_write_error(&error))?;
            self.gate.check()?;
            let (model, thinking_level) = session.model_selection();
            Ok(ContextSnapshot {
                cwd: session.cwd.clone(),
                mode: session.mode,
                session_id: session.session_id(),
                session_file: session.session_file(),
                session_name,
                leaf_id,
                model_provider: model.as_ref().map(|m| m.provider.to_string()),
                model_id: model.map(|m| m.id),
                thinking_level,
                is_idle: session.is_idle(),
                is_project_trusted: session.project_trusted,
                has_pending_messages: session.pending_message_count() > 0,
                system_prompt: session.system_prompt(),
                active_tools: session.active_tool_names(),
            })
        })
    }

    fn append_entry(
        &self,
        custom_type: String,
        data: Option<Value>,
    ) -> BoxFuture<'_, Result<(), ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            if custom_type.is_empty() {
                return Err(ExtensionError::Failed);
            }
            session
                .append_custom_entry(custom_type, data)
                .await
                .map_err(|error| map_write_error(&error))
        })
    }

    fn set_session_name(&self, name: String) -> BoxFuture<'_, Result<(), ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            session
                .set_session_name(&name)
                .await
                .map_err(|error| map_write_error(&error))
        })
    }

    fn set_label(
        &self,
        target_id: String,
        label: Option<String>,
    ) -> BoxFuture<'_, Result<(), ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            match session.set_label(&target_id, label).await {
                Ok(true) => Ok(()),
                Ok(false) => Err(ExtensionError::Failed),
                Err(error) => Err(map_write_error(&error)),
            }
        })
    }

    fn set_model(
        &self,
        provider: String,
        model_id: String,
    ) -> BoxFuture<'_, Result<bool, ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            match session.set_model(&provider, &model_id).await {
                Ok(_) => Ok(true),
                Err(ModelSelectError::NotFound(..) | ModelSelectError::NoAuth(..)) => Ok(false),
                Err(ModelSelectError::Persist(error)) => Err(map_write_error(&error)),
                Err(_) => Err(ExtensionError::Failed),
            }
        })
    }

    fn set_thinking_level(
        &self,
        level: ModelThinkingLevel,
    ) -> BoxFuture<'_, Result<(), ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            session
                .set_thinking_level(level)
                .await
                .map_err(|error| map_write_error(&error))
        })
    }

    fn abort(&self) -> BoxFuture<'_, Result<(), ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            session.abort().await;
            self.gate.check()
        })
    }

    fn compact(
        &self,
        custom_instructions: Option<String>,
    ) -> BoxFuture<'_, Result<(), ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            match session.compact(custom_instructions).await.outcome().await {
                Ok(_) => Ok(()),
                Err(CompactError::Persist(error)) => Err(map_write_error(&error)),
                Err(_) => Err(ExtensionError::Failed),
            }
        })
    }

    fn exec(&self, request: ExecRequest) -> BoxFuture<'_, Result<ExecResult, ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            if request.command.is_empty() {
                return Err(ExtensionError::Failed);
            }
            let cwd = resolve_exec_cwd(&session.cwd, request.cwd);
            let max_buffer = request.max_buffer.unwrap_or(DEFAULT_MAX_BUFFER);
            let cancel = CancellationToken::new();
            let mut retired = self.gate.retired_rx();
            self.gate.check()?;
            let mut policy = ExecPolicy::new(cwd);
            policy.env.base = session.shell_environment().env_base;
            policy.timeout = request.timeout_ms.map(Duration::from_millis);
            let tool_request = ovo_tools::ExecRequest::new(
                ExecCommand::Program {
                    program: PathBuf::from(request.command),
                    args: request.args,
                },
                policy,
                cancel.clone(),
            );
            let mut stream = session.session_executor().exec(tool_request);
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            let mut total = 0usize;
            let mut truncated = false;
            let exit = loop {
                tokio::select! {
                    biased;
                    changed = retired.changed() => {
                        if changed.is_ok() || !self.gate.is_live() {
                            cancel.cancel();
                            return Err(ExtensionError::StaleContext);
                        }
                    }
                    event = stream.next() => {
                        let Some(event) = event else {
                            break Err(ExecError::Backend("missing exit event".into()));
                        };
                        match event {
                            ExecEvent::Output(chunk) => {
                                append_bounded(&mut stdout, &chunk, &mut total, max_buffer, &mut truncated, &cancel);
                            }
                            ExecEvent::Stderr(chunk) => {
                                append_bounded(&mut stderr, &chunk, &mut total, max_buffer, &mut truncated, &cancel);
                            }
                            ExecEvent::Exit(result) => break result,
                            _ => {}
                        }
                    }
                }
            };
            self.gate.check()?;
            let stdout = truncate_utf8_bytes(&stdout);
            let stderr = truncate_utf8_bytes(&stderr);
            match exit {
                Ok(status) => Ok(ExecResult {
                    stdout,
                    stderr,
                    exit_code: status.code,
                    killed: truncated,
                    truncated,
                }),
                Err(ExecError::Aborted) if !self.gate.is_live() => {
                    Err(ExtensionError::StaleContext)
                }
                Err(ExecError::TimedOut { .. } | ExecError::Aborted) => Ok(ExecResult {
                    stdout,
                    stderr,
                    exit_code: None,
                    killed: true,
                    truncated,
                }),
                Err(ExecError::SandboxUnavailable | ExecError::Backend(_)) => {
                    Err(ExtensionError::SandboxDenied)
                }
                Err(_) => Err(ExtensionError::Failed),
            }
        })
    }

    fn flag(&self, name: String) -> BoxFuture<'_, Result<Option<FlagValue>, ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            Ok(session.extensions().flag(&name).cloned())
        })
    }

    fn replace_tools(
        &self,
        owner: String,
        tools: Vec<ovo_ext::ToolDefinition>,
    ) -> BoxFuture<'_, Result<(), ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            session
                .replace_dynamic_tools(&owner, tools)
                .map_err(|_| ExtensionError::Failed)
        })
    }

    fn set_active_tools(&self, names: Vec<String>) -> BoxFuture<'_, Result<(), ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            session.set_active_tool_names(&names);
            Ok(())
        })
    }

    fn all_tools(&self) -> BoxFuture<'_, Result<Vec<String>, ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            Ok(session.registry().names())
        })
    }

    fn send_message(
        &self,
        message: ovo_ext::CustomMessageDraft,
        options: ovo_ext::SendOptions,
    ) -> BoxFuture<'_, Result<(), ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            session
                .send_message(message, options)
                .await
                .map_err(|error| match error {
                    super::PromptError::Persist(w) => map_write_error(&w),
                    _ => ExtensionError::Failed,
                })
        })
    }

    fn send_user_message(
        &self,
        text: String,
        images: Vec<ovo_ai::types::content::ImageContent>,
        options: ovo_ext::SendUserOptions,
    ) -> BoxFuture<'_, Result<(), ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            let outcome = session
                .send_user_message(text, images, options)
                .await
                .map_err(|error| match error {
                    super::PromptError::Persist(w) => map_write_error(&w),
                    _ => ExtensionError::Failed,
                })?;
            match outcome {
                super::PromptOutcome::Started(run) => {
                    run.outcome().await.map_err(|error| match error {
                        super::PromptError::Persist(w) => map_write_error(&w),
                        _ => ExtensionError::Failed,
                    })
                }
                super::PromptOutcome::Queued { .. } | super::PromptOutcome::Handled => Ok(()),
            }
        })
    }

    fn ui(&self) -> Arc<dyn ovo_ext::ExtensionUi> {
        let Ok(session) = self.live_session() else {
            return Arc::new(ovo_ext::NoopUi);
        };
        Arc::clone(&session.ui)
    }
}

struct SessionCommandHost {
    session: Weak<AgentSession>,
    gate: ContextGate,
    transitions: Option<mpsc::Sender<TransitionRequest>>,
}

impl SessionCommandHost {
    fn live_session(&self) -> Result<Arc<AgentSession>, ExtensionError> {
        self.gate.check()?;
        let session = self.session.upgrade().ok_or(ExtensionError::StaleContext)?;
        session.context_gate.check()?;
        Ok(session)
    }

    async fn send_transition(&self, op: TransitionOp) -> Result<TransitionResult, ExtensionError> {
        let _session = self.live_session()?;
        let Some(tx) = &self.transitions else {
            return Err(ExtensionError::Unsupported);
        };
        let (reply, wait) = oneshot::channel();
        tx.send(TransitionRequest {
            generation: self.gate.generation(),
            op,
            reply,
        })
        .await
        .map_err(|_| ExtensionError::StaleContext)?;
        wait.await.map_err(|_| ExtensionError::StaleContext)?
    }
}

impl CommandHost for SessionCommandHost {
    fn wait_for_idle(&self) -> BoxFuture<'_, Result<(), ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            session.wait_for_idle().await;
            self.gate.check()
        })
    }

    fn new_session(
        &self,
        parent_session: Option<String>,
    ) -> BoxFuture<'_, Result<TransitionResult, ExtensionError>> {
        Box::pin(async move {
            self.send_transition(TransitionOp::NewSession { parent_session })
                .await
        })
    }

    fn switch_session(
        &self,
        path: PathBuf,
    ) -> BoxFuture<'_, Result<TransitionResult, ExtensionError>> {
        Box::pin(async move {
            self.send_transition(TransitionOp::SwitchSession { path })
                .await
        })
    }

    fn fork(
        &self,
        entry_id: String,
        position: CommandForkPosition,
    ) -> BoxFuture<'_, Result<TransitionResult, ExtensionError>> {
        Box::pin(async move {
            self.send_transition(TransitionOp::Fork { entry_id, position })
                .await
        })
    }

    fn navigate_tree(
        &self,
        target_id: String,
        options: NavigateOptions,
    ) -> BoxFuture<'_, Result<NavigateResult, ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            let nav = NavigateTreeOptions {
                summarize: options.summarize,
                custom_instructions: options.custom_instructions,
                replace_instructions: options.replace_instructions,
                label: options.label,
            };
            match session.navigate_tree(&target_id, nav).await.outcome().await {
                Ok(result) => Ok(NavigateResult {
                    cancelled: result.cancelled,
                    editor_text: result.editor_text,
                }),
                Err(super::tree::NavigateTreeError::Persist(error)) => Err(map_write_error(&error)),
                Err(super::tree::NavigateTreeError::Extension(error)) => Err(error),
                Err(_) => Err(ExtensionError::Failed),
            }
        })
    }

    fn reload(&self) -> BoxFuture<'_, Result<(), ExtensionError>> {
        Box::pin(async move {
            let session = self.live_session()?;
            match session.reload().await {
                Ok(()) => Ok(()),
                Err(ReloadError::Closed) => Err(ExtensionError::StaleContext),
                Err(_) => Err(ExtensionError::Failed),
            }
        })
    }
}

/// Split `/<name> [args]` into `(name, trimmed_args)`.
pub(crate) fn parse_extension_command(text: &str) -> Option<(&str, &str)> {
    let rest = text.strip_prefix('/')?;
    let (name, args) = rest
        .find(char::is_whitespace)
        .map_or((rest, ""), |idx| (&rest[..idx], &rest[idx..]));
    if name.is_empty() {
        return None;
    }
    Some((name, ovo_ai::text::js_trim(args)))
}

impl AgentSession {
    /// Wrap a newly constructed session in an `Arc` and bind its weak self-reference
    /// so slash commands and contexts never introduce strong reference cycles.
    #[must_use]
    pub fn into_arc(self) -> Arc<Self> {
        let session = Arc::new(self);
        session.bind_arc();
        session
    }

    pub(crate) fn bind_arc(self: &Arc<Self>) {
        drop(self.self_weak.set(Arc::downgrade(self)));
    }

    pub(crate) const fn context_gate(&self) -> &ContextGate {
        &self.context_gate
    }

    pub(crate) const fn context_generation(&self) -> u64 {
        self.context_gate.generation()
    }

    /// Build a generation-bound [`ExtensionContext`] holding only a weak session reference.
    #[must_use]
    pub fn extension_context(self: &Arc<Self>) -> ExtensionContext {
        self.bind_arc();
        ExtensionContext::new(
            self.context_gate.clone(),
            Arc::new(SessionHostContext {
                session: Arc::downgrade(self),
                gate: self.context_gate.clone(),
            }),
        )
    }

    /// Build a standalone [`CommandContext`] (runtime-only session transitions return
    /// [`ExtensionError::Unsupported`]).
    #[must_use]
    pub fn command_context(self: &Arc<Self>) -> CommandContext {
        self.command_context_inner(None)
    }

    pub(crate) fn command_context_with_transitions(
        self: &Arc<Self>,
        transitions: mpsc::Sender<TransitionRequest>,
    ) -> CommandContext {
        self.command_context_inner(Some(transitions))
    }

    fn command_context_inner(
        self: &Arc<Self>,
        transitions: Option<mpsc::Sender<TransitionRequest>>,
    ) -> CommandContext {
        let base = self.extension_context();
        CommandContext::new(
            base,
            Arc::new(SessionCommandHost {
                session: Arc::downgrade(self),
                gate: self.context_gate.clone(),
                transitions,
            }),
        )
    }

    /// Whether no prompt run, compaction, or tree navigation is active.
    #[must_use]
    pub fn is_idle(&self) -> bool {
        let state = self.shared.lock();
        !state.active && state.compaction_token.is_none() && state.branch_summary_token.is_none()
    }

    /// Wait until active runs, compaction, and navigation finish.
    pub async fn wait_for_idle(&self) {
        loop {
            match self.next_idle_wait() {
                IdleWait::Idle => return,
                IdleWait::Yield => tokio::task::yield_now().await,
                IdleWait::Settled(settled) => settled.wait().await,
            }
        }
    }

    fn next_idle_wait(&self) -> IdleWait {
        let state = self.shared.lock();
        let busy = state.active
            || state.compaction_token.is_some()
            || state.branch_summary_token.is_some();
        let settled = busy.then(|| state.settled.clone());
        drop(state);
        match settled {
            None => IdleWait::Idle,
            Some(None) => IdleWait::Yield,
            Some(Some(settled)) => IdleWait::Settled(settled),
        }
    }

    /// Persist a `custom` entry without adding any message to the model transcript.
    ///
    /// # Errors
    /// Returns [`WriteError::Closed`] when the session is closing or the writer stopped.
    pub async fn append_custom_entry(
        &self,
        custom_type: String,
        data: Option<Value>,
    ) -> Result<(), WriteError> {
        let _activity = self.activity().await;
        let reply = {
            let state = self.shared.lock();
            if state.closing() {
                return Err(WriteError::Closed);
            }
            let write = self.shared.append(
                AppendSource::Session,
                NewEntry::Custom { custom_type, data },
            );
            drop(state);
            write
        };
        reply.await.map(drop)
    }

    /// Attach or clear a label on an existing session entry without poisoning
    /// the writer when the target entry does not exist. Returns `Ok(false)` when
    /// `target_id` is absent.
    ///
    /// # Errors
    /// Returns [`WriteError`] when the session is closing or persistence fails.
    pub async fn set_label(
        &self,
        target_id: &str,
        label: Option<String>,
    ) -> Result<bool, WriteError> {
        let _activity = self.activity().await;
        let found = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let found_flag = Arc::clone(&found);
        let target = target_id.to_owned();
        let reply = {
            let state = self.shared.lock();
            if state.closing() {
                return Err(WriteError::Closed);
            }
            let write = self.shared.append(
                AppendSource::Session,
                crate::writer::PendingEntry(Box::new(move |manager| {
                    manager.session().entry(&target)?;
                    found_flag.store(true, std::sync::atomic::Ordering::Release);
                    Some(NewEntry::Label {
                        target_id: target,
                        label,
                    })
                })),
            );
            drop(state);
            write
        };
        reply.await?;
        Ok(found.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Registered extension slash commands using resolved invocation names.
    #[must_use]
    pub fn extension_commands(&self) -> Vec<ExtensionCommand> {
        self.extensions()
            .commands()
            .iter()
            .map(|command| {
                ExtensionCommand::new(
                    command.name.clone(),
                    command.value.description.clone(),
                    SourceInfo::local(Path::new(&command.owner), SourceScope::User, None),
                )
            })
            .collect()
    }

    /// Return `(resolved_name, args)` when `text` invokes a registered extension command.
    #[must_use]
    pub fn match_extension_command(&self, text: &str) -> Option<(String, String)> {
        let (name, args) = parse_extension_command(text)?;
        self.extensions()
            .has_command(name)
            .then(|| (name.to_owned(), args.to_owned()))
    }
}
