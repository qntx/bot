//! Runtime compaction driver (`agent-session.ts` compaction paths).

use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};

use futures::FutureExt;
use futures::channel::oneshot;
use futures::future::{BoxFuture, Shared as SharedFuture};
use futures::stream::Stream;
use ovo_agent::{AgentContext, AgentHooks, AgentLoopTurnUpdate, AgentMessage, AgentTurnContext};
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::overflow::{is_context_overflow, is_recoverable_length};
use ovo_ai::retry::{RetryCallbacks, RetryPolicy};
use ovo_ai::types::content::StopReason;
use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::model::Model;
use ovo_session::{
    Entry, LeafSelector, NewEntry, build_session_projection, entry_context_messages,
    latest_compaction,
};
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::events::CompactionReason;
use super::{SessionEvent, Shared, last_assistant};
use crate::compaction::{
    CompactionResult, CompactionSettings, SummarizationError, SummarizationRequest,
    estimate_context_tokens, estimate_projected_context_tokens, estimate_tokens,
    prepare_compaction, should_compact,
};

fn summarization_retry() -> RetryPolicy {
    let mut policy = RetryPolicy::default();
    policy.enabled = true;
    policy.max_retries = 3;
    policy.base_delay_ms = 2_000.0;
    policy.max_agent_delay_ms = Some(60_000.0);
    policy
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CompactionDecision {
    None,
    Threshold,
    OverflowNoRetry,
    Recover,
    RecoveryExhausted(String),
}

fn raw_agent_message(message: &AgentMessage) -> Option<Value> {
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

fn exact_assistant_entry_id(entries: &[&Entry], assistant: &AssistantMessage) -> Option<String> {
    let raw = raw_agent_message(&AgentMessage::Assistant(Box::new(assistant.clone())))?;
    entries.iter().rev().find_map(|entry| {
        if entry.entry_type() == Some("message") && entry.as_map().get("message") == Some(&raw) {
            entry.id().map(str::to_owned)
        } else {
            None
        }
    })
}

fn projected_assistant_entry_id(
    entries: &[&Entry],
    assistant: &AssistantMessage,
) -> Option<String> {
    exact_assistant_entry_id(entries, assistant).or_else(|| {
        let projection = build_session_projection(entries, LeafSelector::Last);
        projection.entries.iter().rev().find_map(|entry| {
            entry
                .messages
                .iter()
                .any(|message| message.role() == Some("assistant"))
                .then(|| entry.source.id().map(str::to_owned))
                .flatten()
        })
    })
}

fn compaction_timestamp(entry: &Entry) -> Option<i64> {
    entry_context_messages(entry)
        .iter()
        .find(|message| message.role() == Some("compactionSummary"))
        .and_then(|message| message.as_map().get("timestamp"))
        .and_then(Value::as_i64)
}

fn latest_compaction_timestamp(entries: &[&Entry]) -> Option<i64> {
    latest_compaction(entries).and_then(compaction_timestamp)
}

fn assistant_entry_facts(
    entries: &[&Entry],
    assistant: &AssistantMessage,
) -> (Option<String>, bool, bool, bool) {
    let projection = build_session_projection(entries, LeafSelector::Last);
    let assistant_entry_id = exact_assistant_entry_id(entries, assistant);
    let assistant_is_projected = assistant_entry_id.as_ref().is_none_or(|id| {
        projection.entries.iter().any(|entry| {
            entry.source.id() == Some(id.as_str())
                && entry
                    .messages
                    .iter()
                    .any(|message| message.role() == Some("assistant"))
        })
    });
    let assistant_index = assistant_entry_id.as_ref().and_then(|id| {
        entries
            .iter()
            .position(|entry| entry.id() == Some(id.as_str()))
    });
    let after: &[&Entry] = assistant_index
        .and_then(|index| entries.get(index.saturating_add(1)..))
        .unwrap_or(&[]);
    let has_post_assistant_context_edit = after
        .iter()
        .any(|entry| entry.entry_type() == Some("context_edit"));
    let has_post_assistant_compaction = after
        .iter()
        .any(|entry| entry.entry_type() == Some("compaction"));
    let latest_replacement_null = assistant_entry_id.as_ref().and_then(|id| {
        after
            .iter()
            .rfind(|entry| {
                entry.entry_type() == Some("context_edit")
                    && entry.as_map().get("targetId").and_then(Value::as_str) == Some(id.as_str())
            })
            .map(|entry| matches!(entry.as_map().get("replacement"), Some(Value::Null)))
    });
    let retained = assistant_entry_id.is_none()
        || (!has_post_assistant_compaction && latest_replacement_null != Some(true));
    (
        assistant_entry_id,
        assistant_is_projected,
        has_post_assistant_context_edit,
        retained,
    )
}

struct ProjectionFacts {
    projected: bool,
    has_edits_after: bool,
    retained: bool,
}

struct RecoveryFacts {
    same_model: bool,
    overflow_window: Option<u64>,
    projection: ProjectionFacts,
    overflow_recovery_attempted: bool,
    max_tokens: Option<u64>,
}

fn recovery_decision(
    assistant: &AssistantMessage,
    facts: &RecoveryFacts,
) -> Option<CompactionDecision> {
    let explicit_overflow =
        assistant.stop_reason == StopReason::Error && is_context_overflow(assistant, None);
    let context_overflow = facts.same_model
        && ((explicit_overflow && facts.projection.retained)
            || (facts.projection.projected
                && !facts.projection.has_edits_after
                && is_context_overflow(assistant, facts.overflow_window)));
    let recoverable_length = facts.same_model
        && facts.projection.projected
        && facts
            .max_tokens
            .is_some_and(|max_tokens| is_recoverable_length(assistant, max_tokens));
    if !context_overflow && !recoverable_length {
        return None;
    }
    if assistant.stop_reason == StopReason::Stop {
        return Some(CompactionDecision::OverflowNoRetry);
    }
    if !facts.overflow_recovery_attempted {
        return Some(CompactionDecision::Recover);
    }
    let message = if context_overflow {
        "Context overflow recovery failed after one compact-and-retry attempt. Try reducing context or switching to a larger-context model."
    } else {
        "Truncated response recovery failed after one compact-and-retry attempt."
    };
    Some(CompactionDecision::RecoveryExhausted(message.to_owned()))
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

/// Pure `_checkCompaction` decision. Runtime I/O is only preparation of the
/// branch/projection inputs and execution of the returned action.
pub(crate) fn decide(
    settings: &CompactionSettings,
    assistant: &AssistantMessage,
    skip_aborted: bool,
    current_model: Option<&Model>,
    branch_entries: &[Entry],
    agent_messages: &[AgentMessage],
    overflow_recovery_attempted: bool,
) -> CompactionDecision {
    if !settings.enabled || (skip_aborted && assistant.stop_reason == StopReason::Aborted) {
        return CompactionDecision::None;
    }
    let entries = branch_entries.iter().collect::<Vec<_>>();
    let same_model = current_model
        .is_some_and(|model| model.provider == assistant.provider && model.id.eq(&assistant.model));
    let context_window = current_model.map_or(0, |model| model.context_window);
    let compaction_time = latest_compaction_timestamp(&entries);
    if compaction_time.is_some_and(|time| assistant.timestamp <= time) {
        return CompactionDecision::None;
    }

    let (_entry_id, projected, has_edits_after, retained) =
        assistant_entry_facts(&entries, assistant);
    let facts = RecoveryFacts {
        same_model,
        overflow_window: (context_window != 0).then_some(context_window),
        projection: ProjectionFacts {
            projected,
            has_edits_after,
            retained,
        },
        overflow_recovery_attempted,
        max_tokens: current_model.map(|model| model.max_tokens),
    };
    if let Some(decision) = recovery_decision(assistant, &facts) {
        return decision;
    }

    let projection = build_session_projection(&entries, LeafSelector::Last);
    let Some(context_tokens) = threshold_context_tokens(
        &entries,
        &projection,
        assistant,
        agent_messages,
        compaction_time,
    ) else {
        return CompactionDecision::None;
    };
    if should_compact(context_tokens, context_window, settings) {
        CompactionDecision::Threshold
    } else {
        CompactionDecision::None
    }
}

fn stream_parts(shared: &Shared) -> Option<(Arc<dyn ovo_agent::StreamFn>, SimpleStreamOptions)> {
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

fn current_model(shared: &Shared) -> Option<Model> {
    shared
        .current_model
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

fn summarization_request(
    shared: &Shared,
    model: Model,
    thinking_level: ovo_ai::types::model::ModelThinkingLevel,
    token: CancellationToken,
) -> Option<SummarizationRequest> {
    let (stream_fn, options) = stream_parts(shared)?;
    Some(SummarizationRequest {
        stream_fn,
        model,
        options,
        thinking_level,
        session_id: None,
        retry: Some(summarization_retry()),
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
                reason,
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
                    shared.emit(event).await;
                }
            }
        }
    };
    drop(compaction);
    drop(callbacks);
    while let Ok(event) = receiver.try_recv() {
        shared.emit(event).await;
    }
    result
}

#[derive(Debug, thiserror::Error)]
enum AutoCompactionError {
    #[error("Compaction cancelled")]
    Cancelled,
    #[error("{0}")]
    Summarization(#[from] SummarizationError),
    #[error("{0}")]
    Persist(#[from] crate::writer::WriteError),
}

async fn prepare_from_writer(
    shared: &Arc<Shared>,
    settings: CompactionSettings,
) -> Option<crate::compaction::CompactionPreparation> {
    shared
        .writer
        .read(move |session| {
            let entries = session
                .session()
                .branch_path(None)
                .iter()
                .map(|entry| (*entry).clone())
                .collect::<Vec<_>>();
            let refs = entries.iter().collect::<Vec<_>>();
            prepare_compaction(&refs, settings)
        })
        .await
        .flatten()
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

fn agent(shared: &Shared) -> Option<Arc<ovo_agent::Agent>> {
    shared
        .agent
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

async fn persist_compaction_result(
    shared: &Arc<Shared>,
    agent: &Arc<ovo_agent::Agent>,
    mut result: CompactionResult,
) -> Result<CompactionResult, AutoCompactionError> {
    shared
        .append(NewEntry::Compaction {
            summary: result.summary.clone(),
            first_kept_entry_id: Some(result.first_kept_entry_id.clone()),
            tokens_before: result.tokens_before,
            details: result.details.clone(),
            from_hook: Some(false),
            usage: result.usage,
        })
        .await?;
    let Some((messages, estimated)) = projection_after_append(shared).await else {
        return Err(AutoCompactionError::Persist(
            crate::writer::WriteError::Closed,
        ));
    };
    agent.replace_messages(messages);
    result.estimated_tokens_after = Some(estimated);
    Ok(result)
}

async fn execute_auto_compaction(
    shared: &Arc<Shared>,
    preparation: &crate::compaction::CompactionPreparation,
    request: &SummarizationRequest,
    token: &CancellationToken,
    agent: &Arc<ovo_agent::Agent>,
    reason: CompactionReason,
) -> Result<CompactionResult, AutoCompactionError> {
    if token.is_cancelled() {
        return Err(AutoCompactionError::Cancelled);
    }
    let result = summarize_with_retry_events(preparation, request, None, shared, reason).await?;
    if token.is_cancelled() {
        return Err(AutoCompactionError::Cancelled);
    }
    persist_compaction_result(shared, agent, result).await
}

async fn finish_auto_compaction(
    shared: &Arc<Shared>,
    result: Result<CompactionResult, AutoCompactionError>,
    token: &CancellationToken,
    agent: &Arc<ovo_agent::Agent>,
    reason: CompactionReason,
    will_retry: bool,
) -> bool {
    shared.lock().compaction_token = None;
    match result {
        Ok(result) => {
            shared
                .emit(SessionEvent::CompactionEnd {
                    reason,
                    result: Some(result),
                    aborted: false,
                    will_retry,
                    error_message: None,
                })
                .await;
            will_retry || agent.has_queued_messages()
        }
        Err(error) => {
            let aborted = matches!(error, AutoCompactionError::Cancelled) || token.is_cancelled();
            let message = if aborted {
                None
            } else if reason == CompactionReason::Overflow {
                Some(format!("Context overflow recovery failed: {error}"))
            } else {
                Some(format!("Auto-compaction failed: {error}"))
            };
            shared
                .emit(SessionEvent::CompactionEnd {
                    reason,
                    result: None,
                    aborted,
                    will_retry: false,
                    error_message: message,
                })
                .await;
            false
        }
    }
}

/// `_runAutoCompaction`: prepare, summarize, persist, refresh, and report one
/// automatic compaction. Returns whether the run should continue.
pub(crate) async fn run_auto_compaction(
    shared: &Arc<Shared>,
    reason: CompactionReason,
    will_retry: bool,
) -> bool {
    let Some(model) = current_model(shared) else {
        return false;
    };
    let settings = shared.compaction.settings_for(Some(&model));
    let Some(preparation) = prepare_from_writer(shared, settings).await else {
        return false;
    };
    let Some(agent) = agent(shared) else {
        return false;
    };

    let token = CancellationToken::new();
    shared.lock().compaction_token = Some(token.clone());
    shared.emit(SessionEvent::CompactionStart { reason }).await;
    let Some(request) =
        summarization_request(shared, model, agent.state().thinking_level, token.clone())
    else {
        shared.lock().compaction_token = None;
        return false;
    };
    let result =
        execute_auto_compaction(shared, &preparation, &request, &token, &agent, reason).await;
    finish_auto_compaction(shared, result, &token, &agent, reason, will_retry).await
}

fn recovery_targets(entries: &[&Entry], assistant: &AssistantMessage) -> Vec<String> {
    let Some(assistant_id) = projected_assistant_entry_id(entries, assistant) else {
        return Vec::new();
    };
    let projection = build_session_projection(entries, LeafSelector::Last);
    let Some(assistant_index) = projection
        .entries
        .iter()
        .position(|entry| entry.source.id() == Some(assistant_id.as_str()))
    else {
        return vec![assistant_id];
    };
    let tool_call_ids: std::collections::HashSet<&str> = assistant
        .content
        .iter()
        .filter_map(|block| match block {
            ovo_ai::types::content::AssistantContentBlock::ToolCall(call) => Some(call.id.as_str()),
            _ => None,
        })
        .collect();
    let mut targets = vec![assistant_id];
    for entry in projection
        .entries
        .iter()
        .skip(assistant_index.saturating_add(1))
    {
        if entry
            .messages
            .iter()
            .any(|message| message.role() == Some("assistant"))
        {
            break;
        }
        let matches_result = entry.messages.iter().any(|message| {
            message.role() == Some("toolResult")
                && message
                    .as_map()
                    .get("toolCallId")
                    .and_then(Value::as_str)
                    .is_some_and(|id| tool_call_ids.contains(id))
        });
        if matches_result && let Some(id) = entry.source.id() {
            targets.push(id.to_owned());
        }
    }
    targets
}

/// Persistently omit one failed assistant attempt and its matching tool
/// results, then refresh agent messages from the canonical projection.
pub(crate) async fn omit_recovery_attempt(shared: &Arc<Shared>, assistant: &AssistantMessage) {
    let assistant = assistant.clone();
    let Some(targets) = shared
        .writer
        .read(move |session| {
            let entries = session
                .session()
                .branch_path(None)
                .iter()
                .map(|entry| (*entry).clone())
                .collect::<Vec<_>>();
            let refs = entries.iter().collect::<Vec<_>>();
            recovery_targets(&refs, &assistant)
        })
        .await
    else {
        return;
    };
    for target_id in targets {
        if let Ok(appended) = shared
            .append(NewEntry::ContextEdit {
                target_id,
                replacement: None,
            })
            .await
        {
            for entry in appended {
                shared.emit(SessionEvent::EntryAppended { entry }).await;
            }
        }
    }
    if let Some(projected) = shared.writer.projection_messages().await
        && let Some(agent) = agent(shared)
    {
        agent.replace_messages(projected);
    }
}

/// Execute one pure compaction decision.
pub(crate) async fn check_compaction(
    shared: &Arc<Shared>,
    assistant: &AssistantMessage,
    skip_aborted: bool,
) -> bool {
    let Some(model) = current_model(shared) else {
        return false;
    };
    let Some(agent) = agent(shared) else {
        return false;
    };
    let agent_messages = agent.state().messages;
    let overflow_attempted = shared.lock().overflow_recovery_attempted;
    let branch_entries = shared
        .writer
        .read(|session| {
            session
                .session()
                .branch_path(None)
                .iter()
                .map(|entry| (*entry).clone())
                .collect::<Vec<_>>()
        })
        .await;
    let Some(branch_entries) = branch_entries else {
        return false;
    };
    let decision = decide(
        &shared.compaction.settings_for(Some(&model)),
        assistant,
        skip_aborted,
        Some(&model),
        &branch_entries,
        &agent_messages,
        overflow_attempted,
    );
    match decision {
        CompactionDecision::None => false,
        CompactionDecision::Threshold => {
            run_auto_compaction(shared, CompactionReason::Threshold, false).await
        }
        CompactionDecision::OverflowNoRetry => {
            run_auto_compaction(shared, CompactionReason::Overflow, false).await
        }
        CompactionDecision::Recover => {
            shared.lock().overflow_recovery_attempted = true;
            omit_recovery_attempt(shared, assistant).await;
            run_auto_compaction(shared, CompactionReason::Overflow, true).await
        }
        CompactionDecision::RecoveryExhausted(message) => {
            shared
                .emit(SessionEvent::CompactionEnd {
                    reason: CompactionReason::Overflow,
                    result: None,
                    aborted: false,
                    will_retry: false,
                    error_message: Some(message),
                })
                .await;
            false
        }
    }
}

/// Hooks that keep the agent context canonical and compact before the next
/// assistant response when the projection crosses the threshold.
pub(crate) struct Hooks {
    shared: Arc<Shared>,
    block_images: bool,
}

impl Hooks {
    /// Construct hooks over shared runtime state.
    #[must_use]
    pub(crate) const fn new(shared: Arc<Shared>, block_images: bool) -> Self {
        Self {
            shared,
            block_images,
        }
    }
}

async fn threshold_exceeded(shared: &Arc<Shared>, model: &Model) -> bool {
    if model.context_window == 0 {
        return false;
    }
    let settings = shared.compaction.settings_for(Some(model));
    let context_window = model.context_window;
    shared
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
        .unwrap_or(false)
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
    fn convert_to_llm<'a>(
        &'a self,
        messages: &'a [AgentMessage],
    ) -> BoxFuture<'a, Vec<ovo_ai::types::message::Message>> {
        let block_images = self.block_images;
        Box::pin(async move {
            let converted = crate::convert::convert_to_llm(messages);
            if block_images {
                crate::convert::filter_blocked_images(converted)
            } else {
                converted
            }
        })
    }

    fn prepare_next_turn<'a>(
        &'a self,
        turn: AgentTurnContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<AgentLoopTurnUpdate>> {
        Box::pin(async move {
            let shared = Arc::clone(&self.shared);
            if let Some(model) = current_model(&shared)
                && threshold_exceeded(&shared, &model).await
            {
                let _ = run_auto_compaction(&shared, CompactionReason::Threshold, false).await;
            }
            Some(projected_turn_update(&shared, &turn).await)
        })
    }
}

/// The last assistant in agent state, used by post-run compaction dispatch.
pub(crate) fn run_last_assistant(shared: &Shared) -> Option<AssistantMessage> {
    agent(shared).and_then(|agent| last_assistant(&agent.state().messages))
}

/// Manual compaction failure. The display text is the raw upstream error;
/// `compaction_end` adds the `Compaction failed: ` prefix separately.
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
    /// Persisting the compaction entry failed.
    #[error("{0}")]
    Persist(#[from] crate::writer::WriteError),
}

/// Event stream of one manual compaction. It closes after `compaction_end`.
pub struct CompactionRun {
    pub(crate) receiver: mpsc::Receiver<SessionEvent>,
    pub(crate) outcome: SharedFuture<oneshot::Receiver<Result<CompactionResult, CompactError>>>,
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
        self.receiver.poll_recv(context)
    }
}

impl CompactionRun {
    /// Wait for completion and return the persisted result.
    ///
    /// # Errors
    /// Returns cancellation, preparation, summarization, or persistence failures.
    pub async fn outcome(self) -> Result<CompactionResult, CompactError> {
        self.outcome.await.unwrap_or(Err(CompactError::Cancelled))
    }

    pub(crate) fn channel() -> (
        Self,
        mpsc::Sender<SessionEvent>,
        oneshot::Sender<Result<CompactionResult, CompactError>>,
    ) {
        let (sender, receiver) = mpsc::channel(256);
        let (outcome_sender, outcome_receiver) = oneshot::channel();
        (
            Self {
                receiver,
                outcome: outcome_receiver.shared(),
            },
            sender,
            outcome_sender,
        )
    }
}

async fn manual_preparation(
    shared: &Arc<Shared>,
    settings: CompactionSettings,
) -> Option<(Option<crate::compaction::CompactionPreparation>, bool)> {
    shared
        .writer
        .read(move |session| {
            let entries = session
                .session()
                .branch_path(None)
                .iter()
                .map(|entry| (*entry).clone())
                .collect::<Vec<_>>();
            let refs = entries.iter().collect::<Vec<_>>();
            let preparation = prepare_compaction(&refs, settings);
            let already_compacted = refs
                .last()
                .is_some_and(|entry| entry.entry_type() == Some("compaction"));
            (preparation, already_compacted)
        })
        .await
}

/// Manual `AgentSession::compact`: no automatic continuation, but otherwise
/// the same preparation, generation, persistence, and event sequence.
pub(crate) async fn run_manual_compaction(
    shared: Arc<Shared>,
    package_dir: PathBuf,
    custom_instructions: Option<String>,
    outcome: oneshot::Sender<Result<CompactionResult, CompactError>>,
    events: mpsc::Sender<SessionEvent>,
    settled: oneshot::Sender<()>,
) {
    let token = CancellationToken::new();
    shared.lock().compaction_token = Some(token.clone());
    shared
        .emit(SessionEvent::CompactionStart {
            reason: CompactionReason::Manual,
        })
        .await;

    let result: Result<CompactionResult, CompactError> = async {
        let Some(model) = current_model(&shared) else {
            return Err(CompactError::NoModel { package_dir });
        };
        if token.is_cancelled() {
            return Err(CompactError::Cancelled);
        }
        let settings = shared.compaction.settings_for(Some(&model));
        let Some((preparation, already_compacted)) = manual_preparation(&shared, settings).await
        else {
            return Err(CompactError::Persist(crate::writer::WriteError::Closed));
        };
        let Some(preparation) = preparation else {
            return Err(if already_compacted {
                CompactError::AlreadyCompacted
            } else {
                CompactError::NothingToCompact
            });
        };
        let Some(agent) = agent(&shared) else {
            return Err(CompactError::Cancelled);
        };
        let Some(request) =
            summarization_request(&shared, model, agent.state().thinking_level, token.clone())
        else {
            return Err(CompactError::Cancelled);
        };
        let mut result = summarize_with_retry_events(
            &preparation,
            &request,
            custom_instructions.as_deref(),
            &shared,
            CompactionReason::Manual,
        )
        .await?;
        if token.is_cancelled() {
            return Err(CompactError::Cancelled);
        }
        shared
            .append(NewEntry::Compaction {
                summary: result.summary.clone(),
                first_kept_entry_id: Some(result.first_kept_entry_id.clone()),
                tokens_before: result.tokens_before,
                details: result.details.clone(),
                from_hook: Some(false),
                usage: result.usage,
            })
            .await?;
        let Some((messages, estimated)) = projection_after_append(&shared).await else {
            return Err(CompactError::Persist(crate::writer::WriteError::Closed));
        };
        agent.replace_messages(messages);
        result.estimated_tokens_after = Some(estimated);
        Ok(result)
    }
    .await;

    shared.lock().compaction_token = None;
    let (end_result, aborted, error_message) = match &result {
        Ok(result) => (Some(result.clone()), false, None),
        Err(error) => {
            let aborted = matches!(error, CompactError::Cancelled) || token.is_cancelled();
            (
                None,
                aborted,
                (!aborted).then(|| format!("Compaction failed: {error}")),
            )
        }
    };
    // Upstream clears the manual-compaction gate before `compaction_end`:
    // listeners may immediately submit the next prompt.
    {
        let mut state = shared.lock();
        state.manual_compaction_active = false;
        state.manual_compaction_sender = None;
        state.manual_compaction_settled = None;
    }
    #[expect(
        clippy::let_underscore_must_use,
        reason = "the compaction stream may be dropped before compaction_end is received"
    )]
    let _ = events
        .send(SessionEvent::CompactionEnd {
            reason: CompactionReason::Manual,
            result: end_result,
            aborted,
            will_retry: false,
            error_message,
        })
        .await;
    #[expect(
        clippy::let_underscore_must_use,
        reason = "the compaction stream may be dropped before outcome() is awaited"
    )]
    let _ = outcome.send(result);
    #[expect(
        clippy::let_underscore_must_use,
        reason = "dropping the runtime may remove every abort waiter before manual compaction settles"
    )]
    let _ = settled.send(());
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::shadow_unrelated,
        clippy::redundant_clone,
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

    #[test]
    fn decision_overflow_recovers_once_then_reports_exact_exhaustion() {
        // Ports agent-session-compaction.test.ts L750-L779 and agent-session-auto-compaction-queue.test.ts L118-L174.
        let model = test_model(200_000, 100);
        let mut overflow = assistant("", StopReason::Error, 1_000);
        overflow.error_message = Some("prompt is too long".to_owned());
        let entries = vec![assistant_entry("a", None, &overflow)];
        assert_eq!(
            decide(
                &settings(),
                &overflow,
                true,
                Some(&model),
                &entries,
                &[],
                false
            ),
            CompactionDecision::Recover
        );
        assert_eq!(
            decide(&settings(), &overflow, true, Some(&model), &entries, &[], true),
            CompactionDecision::RecoveryExhausted(
                "Context overflow recovery failed after one compact-and-retry attempt. Try reducing context or switching to a larger-context model.".to_owned()
            )
        );
    }

    #[test]
    fn decision_length_recovery_depends_on_output_budget_and_overflow_wording_wins() {
        // Ports agent-session-compaction.test.ts L663-L748.
        let model = test_model(1_000_000, 100);
        let mut truncated = assistant(&"x".repeat(64), StopReason::Length, 1_000);
        truncated.usage.output = 64;
        truncated.usage.total_tokens = 64;
        let entries = vec![assistant_entry("a", None, &truncated)];
        assert_eq!(
            decide(
                &settings(),
                &truncated,
                true,
                Some(&model),
                &entries,
                &[],
                false
            ),
            CompactionDecision::Recover
        );
        assert_eq!(
            decide(
                &settings(),
                &truncated,
                true,
                Some(&model),
                &entries,
                &[],
                true
            ),
            CompactionDecision::RecoveryExhausted(
                "Truncated response recovery failed after one compact-and-retry attempt."
                    .to_owned()
            )
        );

        let mut full_output = truncated.clone();
        full_output.usage.output = 100;
        let entries = vec![assistant_entry("a", None, &full_output)];
        assert_eq!(
            decide(
                &settings(),
                &full_output,
                true,
                Some(&model),
                &entries,
                &[],
                false
            ),
            CompactionDecision::None
        );

        let filled_window_model = test_model(100, 100);
        let mut filled = assistant("", StopReason::Length, 1_000);
        filled.usage.input = 100;
        filled.usage.cache_read = 0;
        filled.usage.output = 0;
        filled.usage.total_tokens = 100;
        let entries = vec![assistant_entry("a", None, &filled)];
        assert_eq!(
            decide(&settings(), &filled, true, Some(&filled_window_model), &entries, &[], true),
            CompactionDecision::RecoveryExhausted(
                "Context overflow recovery failed after one compact-and-retry attempt. Try reducing context or switching to a larger-context model.".to_owned()
            )
        );
    }

    #[test]
    fn decision_successful_overflow_compacts_without_retry() {
        // Ports agent-session-compaction.test.ts L806-L842.
        let model = test_model(1, 100);
        let mut success = assistant("completed answer", StopReason::Stop, 1_000);
        success.usage.input = 2;
        success.usage.output = 1;
        success.usage.total_tokens = 3;
        let entries = vec![assistant_entry("a", None, &success)];
        assert_eq!(
            decide(
                &settings(),
                &success,
                true,
                Some(&model),
                &entries,
                &[],
                false
            ),
            CompactionDecision::OverflowNoRetry
        );
    }

    #[test]
    fn decision_ignores_stale_pre_compaction_assistant_usage() {
        // Ports agent-session-compaction.test.ts L844-L887 and agent-session-auto-compaction-queue.test.ts L176-L220.
        let model = test_model(200_000, 100);
        let mut stale = assistant("large response before compaction", StopReason::Stop, 1_000);
        stale.usage.input = 600_000;
        stale.usage.output = 10_000;
        stale.usage.total_tokens = 610_000;
        let entries = vec![
            user("u", None, "before compaction"),
            assistant_entry("a", Some("u"), &stale),
            compaction_at("c", Some("a"), 2_000, "u"),
            user("after", Some("c"), "after compaction"),
        ];
        assert_eq!(
            decide(
                &settings(),
                &stale,
                false,
                Some(&model),
                &entries,
                &[],
                false
            ),
            CompactionDecision::None
        );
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
        assert_eq!(
            decide(
                &settings(),
                &error,
                true,
                Some(&model),
                &entries,
                &agent_messages,
                false
            ),
            CompactionDecision::Threshold
        );

        let without_usage = vec![
            user_agent("hello", 500),
            AgentMessage::Assistant(Box::new(error.clone())),
        ];
        assert_eq!(
            decide(
                &settings(),
                &error,
                true,
                Some(&model),
                &entries,
                &without_usage,
                false
            ),
            CompactionDecision::None
        );

        let entries = vec![
            user("u", None, "before compaction"),
            assistant_entry("success", Some("u"), &success),
            compaction_at("c", Some("success"), 1_500, "u"),
            assistant_entry("error", Some("c"), &error),
        ];
        assert_eq!(
            decide(
                &settings(),
                &error,
                true,
                Some(&model),
                &entries,
                &agent_messages,
                false
            ),
            CompactionDecision::None
        );
    }

    #[test]
    fn decision_threshold_disabled_and_below_threshold_do_not_compact() {
        // Ports agent-session-compaction.test.ts L1002-L1018.
        let model = test_model(200_000, 100);
        let mut response = assistant("answer", StopReason::Stop, 1_000);
        response.usage.input = 1_000;
        response.usage.total_tokens = 1_000;
        let entries = vec![assistant_entry("a", None, &response)];
        let low_settings = CompactionSettings {
            enabled: true,
            reserve_tokens: 1_000,
            keep_recent_tokens: 20_000,
        };
        assert_eq!(
            decide(
                &low_settings,
                &response,
                true,
                Some(&model),
                &entries,
                &[],
                false
            ),
            CompactionDecision::None
        );
        let disabled = CompactionSettings {
            enabled: false,
            ..low_settings
        };
        assert_eq!(
            decide(
                &disabled,
                &response,
                true,
                Some(&model),
                &entries,
                &[],
                false
            ),
            CompactionDecision::None
        );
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
        assert_eq!(
            decide(
                &settings(),
                &zero,
                true,
                Some(&model),
                &entries,
                &large,
                false
            ),
            CompactionDecision::Threshold
        );
        let small = vec![
            user_agent("short", 999),
            AgentMessage::Assistant(Box::new(zero.clone())),
        ];
        assert_eq!(
            decide(
                &settings(),
                &zero,
                true,
                Some(&model),
                &entries,
                &small,
                false
            ),
            CompactionDecision::None
        );
    }

    #[test]
    fn decision_explicit_overflow_omitted_by_context_edit_is_not_recovered() {
        // Ports agent-session.ts _checkCompaction's retained-message guard (agent-session.ts L1178-L1198).
        use crate::compaction::testutil::context_edit;
        let model = test_model(200_000, 100);
        let mut overflow = assistant("", StopReason::Error, 1_000);
        overflow.error_message = Some("prompt is too long".to_owned());
        let entries = vec![
            assistant_entry("a", None, &overflow),
            context_edit("edit", Some("a"), "a", Value::Null),
        ];
        assert_eq!(
            decide(
                &settings(),
                &overflow,
                true,
                Some(&model),
                &entries,
                &[],
                false
            ),
            CompactionDecision::None
        );
    }
}
