// Ported from earendil-works/pi packages/coding-agent/src/core/agent-session.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/agent-session-compaction.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/8328-zero-usage-auto-compaction.test.ts (MIT).
//! Runtime compaction driver (`agent-session.ts` compaction paths).

use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};

use futures::FutureExt;
use futures::channel::oneshot;
use futures::future::{BoxFuture, Shared as SharedFuture};
use futures::stream::Stream;
use ovo_agent::{
    AgentContext, AgentHooks, AgentLoopTurnUpdate, AgentMessage, AgentRequestUpdate,
    AgentTurnContext, PrepareRequestContext, RunFailure,
};
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::retry::RetryCallbacks;
use ovo_ai::types::content::StopReason;
use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::model::Model;
use ovo_session::{Entry, LeafSelector, NewEntry, build_session_projection};
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::events::CompactionReason;
use super::{
    AppendSource, Route, SessionEvent, SessionEvents, SessionSettingsError, Shared, last_assistant,
};
use crate::compaction::{
    CompactionResult, CompactionSettings, SummarizationError, SummarizationRequest,
    estimate_context_tokens, estimate_projected_context_tokens, estimate_tokens,
    prepare_compaction, should_compact,
};

pub(super) fn raw_agent_message(message: &AgentMessage) -> Option<Value> {
    let text = ovo_ai::json::to_string(message).ok()?;
    ovo_ai::json::from_str(&text).ok()
}

fn raw_context_messages(messages: &[AgentMessage]) -> Vec<ovo_session::ContextMessage> {
    messages
        .iter()
        .filter_map(|message| match raw_agent_message(message) {
            Some(Value::Object(map)) => Some(ovo_session::ContextMessage::from_map(map)),
            _ => None,
        })
        .collect()
}

fn usage_is_stale(
    agent_messages: &[AgentMessage],
    usage_index: usize,
    compaction_time: Option<i64>,
) -> bool {
    agent_messages
        .get(usage_index)
        .is_some_and(|message| match message {
            AgentMessage::Assistant(assistant) => {
                compaction_time.is_some_and(|time| assistant.timestamp <= time)
            }
            _ => false,
        })
}

fn threshold_context_tokens(
    entries: &[&Entry],
    projection: &ovo_session::SessionProjection<'_>,
    assistant: &AssistantMessage,
    agent_messages: &[AgentMessage],
    compaction_time: Option<i64>,
) -> Option<u64> {
    let direct_tokens = ovo_ai::estimate::calculate_context_tokens(&assistant.usage);
    if projection
        .entries
        .iter()
        .any(|entry| entry.source.entry_type() == Some("context_edit"))
    {
        return Some(estimate_projected_context_tokens(projection, entries).tokens);
    }
    if assistant.stop_reason != StopReason::Error && direct_tokens != 0 {
        return Some(direct_tokens);
    }
    let raw_messages = raw_context_messages(agent_messages);
    let estimate = estimate_context_tokens(&raw_messages);
    if estimate
        .last_usage_index
        .is_some_and(|index| usage_is_stale(agent_messages, index, compaction_time))
    {
        return None;
    }
    Some(estimate.tokens)
}

pub(crate) fn threshold_decision(
    settings: &CompactionSettings,
    assistant: &AssistantMessage,
    context_window: u64,
    entries: &[&Entry],
    agent_messages: &[AgentMessage],
    compaction_time: Option<i64>,
) -> bool {
    let projection = build_session_projection(entries, LeafSelector::Last);
    let Some(context_tokens) = threshold_context_tokens(
        entries,
        &projection,
        assistant,
        agent_messages,
        compaction_time,
    ) else {
        return false;
    };
    should_compact(context_tokens, context_window, settings)
}

pub(super) fn stream_parts(
    shared: &Shared,
) -> Option<(Arc<dyn ovo_agent::StreamFn>, SimpleStreamOptions)> {
    let stream_fn = shared
        .stream_fn
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()?;
    let options = shared
        .base_stream_options
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()?;
    Some((stream_fn, options))
}

pub(super) fn current_model(shared: &Shared) -> Option<Model> {
    shared.agent()?.selected_model()
}

pub(super) fn summarization_request(
    shared: &Arc<Shared>,
    agent: &Arc<ovo_agent::Agent>,
    token: CancellationToken,
) -> Option<SummarizationRequest> {
    let (stream_fn, options) = stream_parts(shared)?;
    let (model, thinking_level) = shared.model_selection(agent);
    // Preparation needs a context budget, but split summaries and retries
    // can span a selection change. Route each attempt like a normal turn.
    let session = Arc::clone(shared);
    let agent = Arc::clone(agent);
    let stream_fn = Arc::new(
        move |_: &Model, context, mut attempt: SimpleStreamOptions| {
            let (selected, level) = session.model_selection(&agent);
            let selected = selected
                .ok_or_else(|| RunFailure("No model available for summarization".into()))?;
            attempt.reasoning = level.thinking();
            stream_fn.stream(&selected, context, attempt)
        },
    );
    Some(SummarizationRequest {
        stream_fn,
        model: model?,
        options,
        thinking_level,
        session_id: None,
        retry: Some(shared.summarization_retry()),
        sources: Arc::clone(&shared.sources),
        signal: token,
    })
}

fn retry_callbacks(
    sender: mpsc::UnboundedSender<SessionEvent>,
    reason: CompactionReason,
) -> RetryCallbacks {
    let scheduled_sender = sender.clone();
    let attempt_sender = sender.clone();
    let finished_sender = sender;
    RetryCallbacks {
        on_retry_scheduled: Some(Box::new(move |attempt, max_attempts, delay_ms, error| {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "the summarization drain may already have completed when the final callback fires"
            )]
            let _ = scheduled_sender.send(SessionEvent::SummarizationRetryScheduled {
                attempt,
                max_attempts,
                delay_ms,
                error_message: error.to_owned(),
            });
        })),
        on_retry_attempt_start: Some(Box::new(move || {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "the summarization drain may already have completed when the final callback fires"
            )]
            let _ = attempt_sender.send(SessionEvent::SummarizationRetryAttemptStart {
                source: "compaction".to_owned(),
                reason: Some(reason),
            });
        })),
        on_retry_finished: Some(Box::new(move |_success, _attempt, _error| {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "the summarization drain may already have completed when the final callback fires"
            )]
            let _ = finished_sender.send(SessionEvent::SummarizationRetryFinished);
        })),
    }
}

async fn summarize_with_retry_events(
    preparation: &crate::compaction::CompactionPreparation,
    request: &SummarizationRequest,
    custom_instructions: Option<&str>,
    shared: &Arc<Shared>,
    reason: CompactionReason,
) -> Result<CompactionResult, SummarizationError> {
    let (sender, mut receiver) = mpsc::unbounded_channel();
    let mut callbacks = retry_callbacks(sender, reason);
    let mut compaction = Box::pin(crate::compaction::compact(
        preparation,
        request,
        custom_instructions,
        &mut callbacks,
    ));
    let result = loop {
        tokio::select! {
            biased;
            result = &mut compaction => break result,
            event = receiver.recv() => {
                if let Some(event) = event {
                    shared.emit(&event);
                }
            }
        }
    };
    drop(compaction);
    drop(callbacks);
    while let Ok(event) = receiver.try_recv() {
        shared.emit(&event);
    }
    result
}

struct PreparedBranch {
    preparation: crate::compaction::CompactionPreparation,
    ids: Vec<String>,
}

async fn prepare_from_writer(
    shared: &Arc<Shared>,
    settings: CompactionSettings,
) -> Option<(Option<PreparedBranch>, bool)> {
    shared
        .writer
        .read(move |session| {
            let entries = session.session().branch_path(None);
            let already_compacted = entries
                .last()
                .is_some_and(|entry| entry.entry_type() == Some("compaction"));
            let branch = prepare_compaction(&entries, settings).map(|preparation| PreparedBranch {
                preparation,
                ids: entries
                    .iter()
                    .filter_map(|entry| entry.id().map(str::to_owned))
                    .collect(),
            });
            (branch, already_compacted)
        })
        .await
}

async fn projection_after_append(shared: &Arc<Shared>) -> Option<(Vec<AgentMessage>, u64)> {
    shared
        .writer
        .read(|session| {
            let projection = session.session().build_session_projection();
            let estimated = projection
                .messages
                .iter()
                .map(|message| estimate_tokens(message.as_map()))
                .sum();
            let messages = projection
                .messages
                .iter()
                .filter_map(|message| message.to_agent_message().ok())
                .collect::<Vec<_>>();
            (messages, estimated)
        })
        .await
}

pub(super) const fn compact_gate_reason(reason: CompactionReason) -> ovo_ext::CompactGateReason {
    match reason {
        CompactionReason::Manual => ovo_ext::CompactGateReason::Manual,
        CompactionReason::Threshold => ovo_ext::CompactGateReason::Threshold,
        CompactionReason::Overflow => ovo_ext::CompactGateReason::Overflow,
    }
}

async fn persist_compaction_result(
    shared: &Arc<Shared>,
    agent: &Arc<ovo_agent::Agent>,
    token: &CancellationToken,
    mut result: CompactionResult,
    source: AppendSource,
    from_hook: bool,
) -> Result<Option<CompactionResult>, crate::writer::WriteError> {
    let entry = NewEntry::Compaction {
        summary: result.summary.clone(),
        first_kept_entry_id: Some(result.first_kept_entry_id.clone()),
        tokens_before: result.tokens_before,
        details: result.details.clone(),
        from_hook: Some(from_hook),
        usage: result.usage,
    };
    let Some(reply) = shared.dispatch(token, || shared.append(source, entry)) else {
        return Ok(None);
    };
    reply.await?;
    let Some((messages, estimated)) = projection_after_append(shared).await else {
        return Err(crate::writer::WriteError::Closed);
    };
    agent.replace_messages(messages);
    result.estimated_tokens_after = Some(estimated);
    Ok(Some(result))
}

async fn execute_auto_compaction(
    shared: &Arc<Shared>,
    preparation: &PreparedBranch,
    request: &SummarizationRequest,
    token: &CancellationToken,
    agent: &Arc<ovo_agent::Agent>,
    reason: CompactionReason,
    will_retry: bool,
) -> Result<(CompactionResult, bool), CompactError> {
    if token.is_cancelled() {
        return Err(CompactError::Cancelled);
    }
    let (result, from_hook) = resolve_compaction_summary(
        shared,
        preparation,
        request,
        None,
        token,
        reason,
        will_retry,
    )
    .await?;
    let saved = persist_compaction_result(
        shared,
        agent,
        token,
        result,
        AppendSource::Prompt,
        from_hook,
    )
    .await?
    .ok_or(CompactError::Cancelled)?;
    Ok((saved, from_hook))
}

fn finish_auto_compaction(
    shared: &Arc<Shared>,
    result: Result<(CompactionResult, bool), CompactError>,
    token: &CancellationToken,
    reason: CompactionReason,
    will_retry: bool,
) -> bool {
    let mut state = shared.lock();
    state.compaction_token = None;
    let (result, aborted, will_retry, error_message) = match result {
        Ok((result, from_extension)) => {
            shared
                .extensions
                .current()
                .publish_observed(&ovo_ext::ObservedEvent::SessionCompact {
                    reason: compact_gate_reason(reason),
                    from_extension,
                });
            // Enqueue committed the checkpoint, not the continuation.
            let retry =
                will_retry && !token.is_cancelled() && shared.writer.persist_error().is_none();
            (Some(result), false, retry, None)
        }
        Err(error) => {
            let aborted = error.aborted(token);
            let message = if aborted {
                None
            } else if reason == CompactionReason::Overflow {
                Some(format!("Context overflow recovery failed: {error}"))
            } else {
                Some(format!("Auto-compaction failed: {error}"))
            };
            (None, aborted, false, message)
        }
    };
    state.push(
        &SessionEvent::CompactionEnd {
            reason,
            result,
            aborted,
            will_retry,
            error_message,
        },
        std::iter::empty(),
    );
    will_retry
}

/// `_runAutoCompaction`: prepare, summarize, persist, refresh, and report one
/// automatic compaction. Returns whether recovery requires a retry.
pub(crate) async fn run_auto_compaction(
    shared: &Arc<Shared>,
    reason: CompactionReason,
    will_retry: bool,
) -> Result<bool, SessionSettingsError> {
    let Some(model) = current_model(shared) else {
        return Ok(false);
    };
    let settings = shared.compaction_settings(Some(&model))?;
    let Some((Some(preparation), _)) = prepare_from_writer(shared, settings).await else {
        return Ok(false);
    };
    let Some(agent) = shared.agent() else {
        return Ok(false);
    };

    let token = {
        let mut state = shared.lock();
        if state.run_token.is_cancelled() || shared.writer.persist_error().is_some() {
            return Ok(false);
        }
        let token = state.run_token.child_token();
        state.compaction_token = Some(token.clone());
        state.push(
            &SessionEvent::CompactionStart { reason },
            std::iter::empty(),
        );
        token
    };
    let Some(request) = summarization_request(shared, &agent, token.clone()) else {
        shared.lock().compaction_token = None;
        return Ok(false);
    };
    let result = execute_auto_compaction(
        shared,
        &preparation,
        &request,
        &token,
        &agent,
        reason,
        will_retry,
    )
    .await;
    Ok(finish_auto_compaction(
        shared, result, &token, reason, will_retry,
    ))
}

/// Hooks that keep the agent context canonical and compact before the next
/// assistant response when the projection crosses the threshold.
pub(crate) struct Hooks {
    shared: Arc<Shared>,
}

impl Hooks {
    /// Construct hooks over shared runtime state.
    #[must_use]
    pub(crate) const fn new(shared: Arc<Shared>) -> Self {
        Self { shared }
    }
}

async fn threshold_exceeded(
    shared: &Arc<Shared>,
    model: &Model,
) -> Result<bool, SessionSettingsError> {
    if model.context_window == 0 {
        return Ok(false);
    }
    let settings = shared.compaction_settings(Some(model))?;
    let context_window = model.context_window;
    Ok(shared
        .writer
        .read(move |session| {
            let entries = session
                .session()
                .branch_path(None)
                .iter()
                .map(|entry| (*entry).clone())
                .collect::<Vec<_>>();
            let refs = entries.iter().collect::<Vec<_>>();
            let projection = build_session_projection(&refs, LeafSelector::Last);
            should_compact(
                estimate_projected_context_tokens(&projection, &refs).tokens,
                context_window,
                &settings,
            )
        })
        .await
        .unwrap_or(false))
}

async fn projected_turn_update(
    shared: &Arc<Shared>,
    turn: &AgentTurnContext<'_>,
) -> AgentLoopTurnUpdate {
    let messages = shared
        .writer
        .projection_messages()
        .await
        .unwrap_or_else(|| turn.context.messages.clone());
    let context = AgentContext::new(messages, turn.context.tools.clone());
    let mut update = AgentLoopTurnUpdate::new();
    update.context = Some(context);
    update
}

impl AgentHooks for Hooks {
    fn prepare_delivery(&self, message: AgentMessage) -> AgentMessage {
        self.shared
            .delivery_time_user_message(&message)
            .unwrap_or(message)
    }

    fn prepare_request<'a>(
        &'a self,
        _request: PrepareRequestContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<AgentRequestUpdate>> {
        Box::pin(async move {
            let mut update = AgentRequestUpdate::new();
            // The loop's initial config outlives model switches during tools,
            // steering and follow-ups. Bind each turn at request preparation.
            let agent = self.shared.agent()?;
            let (model, level) = self.shared.model_selection(&agent);
            update.model = model;
            update.thinking_level = Some(level);
            Some(update)
        })
    }

    fn transform_context<'a>(
        &'a self,
        messages: &'a [AgentMessage],
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Option<Vec<AgentMessage>>, RunFailure>> {
        Box::pin(async move {
            self.shared
                .extensions
                .current()
                .transform_context(messages)
                .await
                .map_err(|error| RunFailure(error.to_string()))
        })
    }

    fn finalize_message<'a>(
        &'a self,
        message: &'a AgentMessage,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Option<AgentMessage>, RunFailure>> {
        Box::pin(async move {
            self.shared
                .extensions
                .current()
                .message_end(message)
                .await
                .map_err(|error| RunFailure(error.to_string()))
        })
    }

    fn before_tool_call<'a>(
        &'a self,
        ctx: ovo_agent::BeforeToolCallContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<ovo_agent::BeforeToolCallResult>> {
        Box::pin(async move {
            let event = ovo_ext::ToolCallEvent {
                tool_name: ctx.tool_call.name.clone(),
                tool_call_id: ctx.tool_call.id.clone(),
                parent_tool_call_id: None,
                input: ctx.args.clone(),
            };
            match self
                .shared
                .extensions
                .current()
                .before_tool_call(event)
                .await
            {
                Ok(ovo_ext::ToolCallDecision::Allow) => None,
                Ok(ovo_ext::ToolCallDecision::Mutate(next)) => {
                    *ctx.args = next;
                    None
                }
                Ok(ovo_ext::ToolCallDecision::Block { reason, terminate }) => {
                    let mut result = ovo_agent::BeforeToolCallResult::new();
                    result.block = true;
                    result.reason = reason;
                    result.terminate = terminate;
                    Some(result)
                }
                Err(error) => {
                    let mut result = ovo_agent::BeforeToolCallResult::new();
                    result.block = true;
                    result.reason = Some(format!("Extension failed, blocking execution: {error}"));
                    Some(result)
                }
            }
        })
    }

    fn after_tool_call<'a>(
        &'a self,
        ctx: ovo_agent::AfterToolCallContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<ovo_agent::AfterToolCallResult>> {
        Box::pin(async move {
            let event = ovo_ext::ToolResultEvent {
                tool_call_id: ctx.tool_call.id.clone(),
                parent_tool_call_id: None,
                tool_name: ctx.tool_call.name.clone(),
                input: ctx.args.clone(),
                content: ctx.result.content.clone(),
                details: ctx.result.details.clone(),
                structured_content: ctx.result.structured_content.clone(),
                is_error: ctx.is_error,
                usage: ctx.result.usage,
                terminate: ctx.result.terminate,
            };
            let edit = self
                .shared
                .extensions
                .current()
                .after_tool_call(event)
                .await?;
            let mut result = ovo_agent::AfterToolCallResult::new();
            result.content = edit.content;
            result.details = edit.details;
            result.structured_content = edit.structured_content;
            result.is_error = edit.is_error;
            result.usage = edit.usage;
            result.terminate = edit.terminate;
            Some(result)
        })
    }

    fn convert_to_llm<'a>(
        &'a self,
        messages: &'a [AgentMessage],
    ) -> BoxFuture<'a, Vec<ovo_ai::types::message::Message>> {
        Box::pin(async move {
            let converted = crate::convert::convert_to_llm(messages);
            if self.shared.block_images() {
                crate::convert::filter_blocked_images(converted)
            } else {
                converted
            }
        })
    }

    fn finish_turn<'a>(
        &'a self,
        turn: AgentTurnContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<ovo_agent::AgentTurnDecision>> {
        Box::pin(async move {
            let outcome = super::boundary::run_turn_end_boundary(&self.shared, &turn).await;
            if outcome == super::boundary::TurnEndOutcome::End {
                return Some(ovo_agent::AgentTurnDecision::End);
            }
            if super::AgentSession::flush_pending_custom_messages(&self.shared)
                .await
                .is_err()
            {
                return Some(ovo_agent::AgentTurnDecision::End);
            }
            (outcome == super::boundary::TurnEndOutcome::Continue)
                .then_some(ovo_agent::AgentTurnDecision::Continue)
        })
    }

    fn prepare_next_turn<'a>(
        &'a self,
        turn: AgentTurnContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Option<AgentLoopTurnUpdate>, RunFailure>> {
        Box::pin(async move {
            let shared = Arc::clone(&self.shared);
            if let Some(model) = current_model(&shared)
                && threshold_exceeded(&shared, &model).await?
            {
                run_auto_compaction(&shared, CompactionReason::Threshold, false).await?;
            }
            Ok(Some(projected_turn_update(&shared, &turn).await))
        })
    }
}

/// The last assistant in agent state, used by post-run compaction dispatch.
pub(crate) fn run_last_assistant(shared: &Shared) -> Option<AssistantMessage> {
    shared
        .agent()
        .and_then(|agent| last_assistant(&agent.messages()))
}

/// Manual compaction failure. `compaction_end` adds the `Compaction failed: `
/// prefix to the same public error text.
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CompactError {
    /// No model is selected.
    #[error("{}", crate::model::format_no_model_selected_message(package_dir))]
    NoModel {
        /// Package directory used in the help paths.
        package_dir: PathBuf,
    },
    /// The last branch entry is already a compaction.
    #[error("Already compacted")]
    AlreadyCompacted,
    /// The session is too small for a useful cut point.
    #[error("Nothing to compact (session too small)")]
    NothingToCompact,
    /// Compaction was cancelled.
    #[error("Compaction cancelled")]
    Cancelled,
    /// Summary generation failed.
    #[error("{0}")]
    Summarization(#[from] SummarizationError),
    /// A compaction setting is invalid.
    #[error("{0}")]
    Settings(#[from] SessionSettingsError),
    /// Persisting the compaction entry failed.
    #[error("{0}")]
    Persist(#[from] crate::writer::WriteError),
    /// An extension failed rather than cancelling compaction.
    #[error("compaction extension failed")]
    Extension(#[from] ovo_ext::ExtensionError),
    /// An extension selected a cut outside the branch being compacted.
    #[error("invalid extension compaction cut")]
    InvalidCut,
}

impl CompactError {
    fn aborted(&self, token: &CancellationToken) -> bool {
        matches!(self, Self::Cancelled)
            || (!matches!(self, Self::Persist(_)) && token.is_cancelled())
    }
}

/// Event stream of one manual compaction. It closes after `compaction_end`.
/// Dropping the run or its pending outcome requests cancellation.
pub struct CompactionRun {
    _guard: super::RunGuard,
    receiver: SessionEvents,
    outcome: SharedFuture<oneshot::Receiver<Result<CompactionResult, CompactError>>>,
}

impl std::fmt::Debug for CompactionRun {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CompactionRun")
            .finish_non_exhaustive()
    }
}

impl Stream for CompactionRun {
    type Item = SessionEvent;

    fn poll_next(
        mut self: Pin<&mut Self>,
        context: &mut TaskContext<'_>,
    ) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.receiver).poll_next(context)
    }
}

impl CompactionRun {
    /// Wait for completion and return the persisted result.
    ///
    /// # Errors
    /// Returns cancellation, preparation, summarization, or persistence failures.
    pub async fn outcome(self) -> Result<CompactionResult, CompactError> {
        drop(self.receiver);
        self.outcome.await.unwrap_or(Err(CompactError::Cancelled))
    }

    pub(super) fn channel(
        guard: super::RunGuard,
    ) -> (
        Self,
        Route,
        oneshot::Sender<Result<CompactionResult, CompactError>>,
    ) {
        let (sender, receiver) = Route::channel();
        let (outcome_sender, outcome_receiver) = oneshot::channel();
        (
            Self {
                _guard: guard,
                receiver,
                outcome: outcome_receiver.shared(),
            },
            sender,
            outcome_sender,
        )
    }
}

async fn resolve_compaction_summary(
    shared: &Arc<Shared>,
    branch: &PreparedBranch,
    request: &SummarizationRequest,
    custom_instructions: Option<&str>,
    token: &CancellationToken,
    reason: CompactionReason,
    will_retry: bool,
) -> Result<(CompactionResult, bool), CompactError> {
    let preparation = &branch.preparation;
    let gate = shared
        .extensions
        .current()
        .before_compact(&ovo_ext::SessionBeforeCompactEvent {
            first_kept_entry_id: preparation.first_kept_entry_id.clone(),
            tokens_before: preparation.tokens_before,
            custom_instructions: custom_instructions.map(str::to_owned),
            reason: compact_gate_reason(reason),
            will_retry,
        })
        .await?;
    match gate {
        ovo_ext::CompactDecision::Continue => {
            let summarized = summarize_with_retry_events(
                preparation,
                request,
                custom_instructions,
                shared,
                reason,
            )
            .await;
            if let Some(error) = shared.writer.persist_error() {
                return Err(CompactError::Persist(error));
            }
            if token.is_cancelled() || matches!(summarized, Err(SummarizationError::Cancelled)) {
                return Err(CompactError::Cancelled);
            }
            Ok((summarized?, false))
        }
        ovo_ext::CompactDecision::Cancel => Err(CompactError::Cancelled),
        ovo_ext::CompactDecision::Replace(ov) => {
            if !branch.ids.contains(&ov.first_kept_entry_id) {
                return Err(CompactError::InvalidCut);
            }
            if let Some(error) = shared.writer.persist_error() {
                return Err(CompactError::Persist(error));
            }
            if token.is_cancelled() {
                return Err(CompactError::Cancelled);
            }
            Ok((
                CompactionResult {
                    summary: ov.summary,
                    first_kept_entry_id: ov.first_kept_entry_id,
                    tokens_before: ov.tokens_before,
                    details: ov.details,
                    usage: None,
                    estimated_tokens_after: None,
                },
                true,
            ))
        }
    }
}

pub(super) async fn run_manual_compaction(
    mut occupancy: super::CompactionOccupancy,
    package_dir: PathBuf,
    custom_instructions: Option<String>,
    token: CancellationToken,
    outcome: oneshot::Sender<Result<CompactionResult, CompactError>>,
) {
    let shared = &occupancy.shared;
    let agent = &occupancy.agent;
    shared.emit(&SessionEvent::CompactionStart {
        reason: CompactionReason::Manual,
    });

    let result: Result<(CompactionResult, bool), CompactError> = async {
        if token.is_cancelled() {
            return Err(CompactError::Cancelled);
        }
        let Some(model) = agent.selected_model() else {
            return Err(CompactError::NoModel { package_dir });
        };
        let settings = shared.compaction_settings(Some(&model))?;
        let Some((preparation, already_compacted)) = prepare_from_writer(shared, settings).await
        else {
            return Err(CompactError::Persist(crate::writer::WriteError::Closed));
        };
        if let Some(error) = shared.writer.persist_error() {
            return Err(CompactError::Persist(error));
        }
        if token.is_cancelled() {
            return Err(CompactError::Cancelled);
        }
        let Some(preparation) = preparation else {
            return Err(if already_compacted {
                CompactError::AlreadyCompacted
            } else {
                CompactError::NothingToCompact
            });
        };
        let Some(request) = summarization_request(shared, agent, token.clone()) else {
            return Err(CompactError::Cancelled);
        };
        let (result, from_hook) = resolve_compaction_summary(
            shared,
            &preparation,
            &request,
            custom_instructions.as_deref(),
            &token,
            CompactionReason::Manual,
            false,
        )
        .await?;
        persist_compaction_result(
            shared,
            agent,
            &token,
            result,
            AppendSource::Session,
            from_hook,
        )
        .await?
        .map(|saved| (saved, from_hook))
        .ok_or(CompactError::Cancelled)
    }
    .await;

    let (end_result, aborted, error_message, result) = match result {
        Ok((saved, from_extension)) => {
            shared
                .extensions
                .current()
                .publish_observed(&ovo_ext::ObservedEvent::SessionCompact {
                    reason: ovo_ext::CompactGateReason::Manual,
                    from_extension,
                });
            (Some(saved.clone()), false, None, Ok(saved))
        }
        Err(error) => {
            let aborted = error.aborted(&token);
            (
                None,
                aborted,
                (!aborted).then(|| format!("Compaction failed: {error}")),
                Err(error),
            )
        }
    };
    occupancy.end = Some(SessionEvent::CompactionEnd {
        reason: CompactionReason::Manual,
        result: end_result,
        aborted,
        will_retry: false,
        error_message,
    });
    drop(occupancy);
    drop(outcome.send(result));
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::shadow_unrelated,
        reason = "unit tests build independent fixed-shape cases in sequence"
    )]
    use ovo_ai::types::content::{StopReason, TextContent, UserContentBlock};
    use ovo_ai::types::message::UserMessage;
    use ovo_session::Entry;
    use ovo_testkit::faux::{
        FauxMessageOptions, FauxOptions, faux_assistant_message_with, faux_provider, faux_text,
    };
    use serde_json::json;

    use super::*;
    use crate::compaction::testutil::{entry, user};

    fn test_model(context_window: u64, max_tokens: u64) -> Model {
        let faux = faux_provider(FauxOptions::default()).expect("faux");
        let mut model = faux.get_model().clone();
        model.context_window = context_window;
        model.max_tokens = max_tokens;
        model
    }

    fn assistant(text: &str, stop: StopReason, timestamp: i64) -> AssistantMessage {
        faux_assistant_message_with(
            vec![faux_text(text)],
            &FauxMessageOptions {
                stop_reason: Some(stop),
                timestamp: Some(timestamp),
                ..FauxMessageOptions::default()
            },
        )
    }

    fn assistant_entry(id: &str, parent: Option<&str>, assistant: &AssistantMessage) -> Entry {
        let raw = ovo_ai::json::to_string(&AgentMessage::Assistant(Box::new(assistant.clone())))
            .expect("assistant json");
        let message: Value = ovo_ai::json::from_str(&raw).expect("assistant value");
        entry(json!({
            "type":"message","id":id,"parentId":parent,"timestamp":"2025-01-01T00:00:00.000Z","message":message
        }))
    }

    fn user_agent(text: &str, timestamp: i64) -> AgentMessage {
        AgentMessage::User(UserMessage {
            content: ovo_ai::types::content::TextOrBlocksWithImages::Blocks(vec![
                UserContentBlock::Text(TextContent {
                    text: text.to_owned(),
                    text_signature: None,
                }),
            ]),
            timestamp,
        })
    }

    fn compaction_at(id: &str, parent: Option<&str>, timestamp_ms: i64, first_kept: &str) -> Entry {
        entry(json!({
            "type":"compaction","id":id,"parentId":parent,"timestamp":timestamp_ms,
            "summary":"summary","firstKeptEntryId":first_kept,"tokensBefore":100
        }))
    }

    fn settings() -> CompactionSettings {
        CompactionSettings {
            enabled: true,
            reserve_tokens: 10,
            keep_recent_tokens: 1,
        }
    }

    fn decision_threshold(
        settings: &CompactionSettings,
        assistant: &AssistantMessage,
        model: &Model,
        entries: &[Entry],
        agent_messages: &[AgentMessage],
        compaction_time: Option<i64>,
    ) -> bool {
        let refs = entries.iter().collect::<Vec<_>>();
        threshold_decision(
            settings,
            assistant,
            model.context_window,
            &refs,
            agent_messages,
            compaction_time,
        )
    }

    #[test]
    fn decision_error_threshold_uses_last_successful_usage_and_rejects_missing_or_stale_usage() {
        // Ports agent-session-compaction.test.ts L889-L1000.
        let model = test_model(200_000, 100);
        let mut success = assistant("success", StopReason::Stop, 1_000);
        success.usage.input = 200_000;
        success.usage.total_tokens = 200_000;
        let mut error = assistant("", StopReason::Error, 2_000);
        error.error_message = Some("529 overloaded".to_owned());
        let agent_messages = vec![
            user_agent("hello", 500),
            AgentMessage::Assistant(Box::new(success.clone())),
            user_agent("retry", 1_500),
            AgentMessage::Assistant(Box::new(error.clone())),
        ];
        let entries = vec![
            assistant_entry("success", None, &success),
            assistant_entry("error", Some("success"), &error),
        ];
        assert!(decision_threshold(
            &settings(),
            &error,
            &model,
            &entries,
            &agent_messages,
            None
        ));

        let without_usage = vec![
            user_agent("hello", 500),
            AgentMessage::Assistant(Box::new(error.clone())),
        ];
        assert!(!decision_threshold(
            &settings(),
            &error,
            &model,
            &entries,
            &without_usage,
            None
        ));

        let entries = vec![
            user("u", None, "before compaction"),
            assistant_entry("success", Some("u"), &success),
            compaction_at("c", Some("success"), 1_500, "u"),
            assistant_entry("error", Some("c"), &error),
        ];
        assert!(!decision_threshold(
            &settings(),
            &error,
            &model,
            &entries,
            &agent_messages,
            Some(1_500)
        ));
    }

    #[test]
    fn decision_zero_usage_falls_back_to_message_estimate() {
        // Ports regressions/8328-zero-usage-auto-compaction.test.ts L45-L83.
        let model = test_model(100, 20);
        let zero = assistant("response", StopReason::Stop, 1_000);
        let entries = vec![assistant_entry("a", None, &zero)];
        let large = vec![
            user_agent(&"x".repeat(400), 999),
            AgentMessage::Assistant(Box::new(zero.clone())),
        ];
        assert!(decision_threshold(
            &settings(),
            &zero,
            &model,
            &entries,
            &large,
            None
        ));
        let small = vec![
            user_agent("short", 999),
            AgentMessage::Assistant(Box::new(zero.clone())),
        ];
        assert!(!decision_threshold(
            &settings(),
            &zero,
            &model,
            &entries,
            &small,
            None
        ));
    }
}
