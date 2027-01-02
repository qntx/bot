// Ported from earendil-works/pi packages/coding-agent/src/core/agent-session.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/agent-session-auto-compaction-queue.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/agent-session-compaction.test.ts (MIT).
//! Post-run recovery (`agent-session.ts` recovery paths).
//!
//! Recovery triggers (23b38e60 `agent-session.ts`):
//! 1. Retryable provider error → `_prepareRetry` (L2119 → L4012-L4052):
//!    `auto_retry_start`, omit the attempt (`_omitRecoveryAttempt` L1336-L1364:
//!    `context_edit` null for the assistant and its tool results +
//!    `entry_appended`), abortable backoff, `continue()`. `_isRetryableError`
//!    L3959-L3963 (overflow is not retryable). Exhaustion: `auto_retry_end
//!    {success:false}` L2129-L2137. Cancel: `_finishCancelledRetry`
//!    L3996-L4006 (`Retry cancelled`), `abortRetry` L4057. Implemented by
//!    `post_run_step`, `omit_recovery_attempt`, `retry_backoff`, and
//!    `retryable_assistant`.
//! 2. Explicit context-overflow error (`stopReason:error` +
//!    `isContextOverflow`) whose assistant is still retained (no later
//!    compaction, last edit not an omission) → omit + compact(overflow,
//!    willRetry) + continue (L3240-L3286). Implemented by `recovery_decision`,
//!    `omit_recovery_attempt`, and `check_compaction`.
//! 3. Silent overflow (usage > contextWindow, projected, no later context
//!    edit) on a completed response → compact(overflow, willRetry=false), no
//!    retry (L3252-L3259). Implemented by `recovery_decision` and
//!    `check_compaction`.
//! 4. Recoverable length stop (`isRecoverableLength(message,
//!    model.maxTokens)`, projected) → as 2. Implemented by
//!    `recovery_decision` and `check_compaction`.
//! 5. Second overflow/length in the same recovery → `compaction_end` with the
//!    exact exhaustion text, no compaction (L3261-L3279).
//!    `_overflowRecoveryAttempted` resets on a user `message_start`
//!    (L1210-L1211) and on a non-error/non-length assistant `message_end`
//!    (L1265-L1266). Implemented by `recovery_decision` and
//!    `check_compaction`.
//! 6. Different model, stale (pre-compaction) assistant → no recovery
//!    (L3204-L3217). Implemented by `decide` and `recovery_decision`.
//! 7. Pre-prompt check: `_prepareRun` (L2057-L2063) runs
//!    `_checkCompaction(last assistant, skipAbortedCheck=false)` before the
//!    new user message, without continuing. Implemented by `check_compaction`.

use std::sync::Arc;

use futures::channel::oneshot;
use ovo_agent::{Agent, AgentMessage};
use ovo_ai::overflow::{is_context_overflow, is_recoverable_length};
use ovo_ai::retry::is_retryable_assistant_error;
use ovo_ai::types::content::StopReason;
use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::model::Model;
use ovo_session::{
    Entry, LeafSelector, NewEntry, build_session_projection, entry_context_messages,
    latest_compaction,
};
use serde_json::Value;

use super::events::CompactionReason;
use super::{
    AppendSource, PromptError, SessionEvent, SessionSettingsError, Shared, bash, compaction,
};
use crate::compaction::CompactionSettings;

/// `retry` settings snapshot (agent-session.ts L1294/L4013): the automatic
/// retry switch, attempt cap, backoff base, and ceiling.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RetryConfig {
    pub(super) enabled: bool,
    pub(super) max_retries: u32,
    pub(super) base_delay_ms: u64,
    pub(super) max_agent_delay_ms: u64,
}

pub(super) fn retryable_assistant(
    messages: &[AgentMessage],
    context_window: u64,
    attempt: u32,
    aborted: bool,
    retry: RetryConfig,
) -> bool {
    if aborted || !retry.enabled || attempt >= retry.max_retries {
        return false;
    }
    let Some(assistant) = messages.iter().rev().find_map(|message| match message {
        AgentMessage::Assistant(assistant) => Some(assistant.as_ref()),
        _ => None,
    }) else {
        return false;
    };
    !is_context_overflow(assistant, Some(context_window)) && is_retryable_assistant_error(assistant)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CompactionDecision {
    None,
    Threshold,
    OverflowNoRetry,
    Recover,
    RecoveryExhausted(String),
}

fn exact_assistant_entry_id(entries: &[&Entry], assistant: &AssistantMessage) -> Option<String> {
    let raw = compaction::raw_agent_message(&AgentMessage::Assistant(Box::new(assistant.clone())))?;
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

    if compaction::threshold_decision(
        settings,
        assistant,
        context_window,
        &entries,
        agent_messages,
        compaction_time,
    ) {
        CompactionDecision::Threshold
    } else {
        CompactionDecision::None
    }
}

fn retry_delay(attempt: u32, retry: RetryConfig) -> u64 {
    let shift = attempt.saturating_sub(1).min(20);
    retry
        .base_delay_ms
        .saturating_mul(1_u64 << shift)
        .min(retry.max_agent_delay_ms)
}

enum PostRun {
    Continue,
    CheckQueues,
    Stop,
}

enum BashProjection {
    Unchanged,
    NeedsRead,
    Ready(Vec<AgentMessage>),
}

enum Next {
    Run(ovo_agent::RunHandle),
    Append(Vec<AgentMessage>),
    FlushCustom,
    Refresh,
    BeforeSettle { has_error: bool },
    Settled,
}

fn advance(
    shared: &Shared,
    agent: &Agent,
    decision: &mut Result<PostRun, PromptError>,
    projection: &mut BashProjection,
    before_settle_done: bool,
) -> Next {
    let mut state = shared.lock();
    let aborted = state.run_token.is_cancelled();
    let resume = match decision {
        Ok(PostRun::Continue) => true,
        Ok(PostRun::CheckQueues) => agent.has_queued_messages(),
        Ok(PostRun::Stop) | Err(_) => false,
    };
    if resume && !aborted && shared.writer.persist_error().is_none() {
        if let Ok(next) = agent.continue_run() {
            if matches!(projection, BashProjection::Ready(_)) {
                *projection = BashProjection::NeedsRead;
            }
            return Next::Run(next);
        }
        *decision = Err(PromptError::Agent);
    }
    if shared.writer.persist_error().is_none()
        && !matches!(decision, Err(PromptError::Persist(_)))
        && !state.pending_custom_messages.is_empty()
    {
        return Next::FlushCustom;
    }
    if shared.writer.persist_error().is_none()
        && !matches!(decision, Err(PromptError::Persist(_)))
        && !state.pending_bash_messages.is_empty()
    {
        return Next::Append(std::mem::take(&mut state.pending_bash_messages));
    }
    match projection {
        BashProjection::NeedsRead => return Next::Refresh,
        BashProjection::Ready(messages) => agent.replace_messages(std::mem::take(messages)),
        BashProjection::Unchanged => {}
    }
    if !aborted
        && !before_settle_done
        && shared.writer.persist_error().is_none()
        && !matches!(decision, Err(PromptError::Persist(_)))
        && shared
            .extensions
            .current()
            .has_agent_before_settle_handlers()
    {
        let has_error = decision.is_err()
            || state
                .run_last_assistant
                .as_ref()
                .is_some_and(|a| a.stop_reason == StopReason::Error);
        return Next::BeforeSettle { has_error };
    }
    if let Some(error) = shared.writer.persist_error() {
        state.note_writer_poison();
        *decision = Err(PromptError::Persist(error));
    }
    // A write failure or abort can win even after the backoff has elapsed.
    let attempt = std::mem::take(&mut state.retry_attempt);
    if attempt > 0 {
        let error = decision
            .as_ref()
            .err()
            .map_or_else(|| "Retry cancelled".to_owned(), ToString::to_string);
        state.push(
            &SessionEvent::AutoRetryEnd {
                success: false,
                attempt,
                final_error: Some(error),
            },
            std::iter::empty(),
        );
    }
    state.active = false;
    state.settled = None;
    state.push(&SessionEvent::AgentSettled { aborted }, std::iter::empty());
    state.active_sender = None;
    Next::Settled
}

pub(super) async fn post_run_loop(
    agent: Arc<Agent>,
    shared: Arc<Shared>,
    mut handle: ovo_agent::RunHandle,
    outcome: oneshot::Sender<Result<(), PromptError>>,
) {
    let mut projection = BashProjection::Unchanged;
    let result = 'runs: loop {
        let mut decision = post_run_step(&agent, &shared, &mut handle)
            .await
            .map_err(PromptError::Settings);
        let mut before_settle_done = false;
        loop {
            match advance(
                &shared,
                &agent,
                &mut decision,
                &mut projection,
                before_settle_done,
            ) {
                Next::Run(next) => {
                    handle = next;
                    continue 'runs;
                }
                Next::Append(batch) => {
                    decision = bash::append_bash_messages(&shared, batch)
                        .await
                        .map_err(PromptError::Persist)
                        .and(decision);
                    projection = BashProjection::NeedsRead;
                }
                Next::FlushCustom => {
                    decision = super::AgentSession::flush_pending_custom_messages(&shared)
                        .await
                        .map_err(PromptError::Persist)
                        .and(decision);
                    projection = BashProjection::NeedsRead;
                }
                Next::Refresh => {
                    // A bash tail would make continue_run request a reply before
                    // polling follow-ups. Recheck both queues before installation.
                    projection = shared
                        .writer
                        .projection_messages()
                        .await
                        .map_or(BashProjection::Unchanged, BashProjection::Ready);
                }
                Next::BeforeSettle { has_error } => {
                    apply_before_settle(&shared, has_error, &mut decision, &mut before_settle_done)
                        .await;
                }
                Next::Settled => break 'runs decision.map(|_| ()),
            }
        }
    };
    #[expect(
        clippy::let_underscore_must_use,
        reason = "the prompt stream may be dropped before outcome() is awaited"
    )]
    let _ = outcome.send(result);
}

async fn apply_before_settle(
    shared: &Arc<Shared>,
    has_error: bool,
    decision: &mut Result<PostRun, PromptError>,
    before_settle_done: &mut bool,
) {
    match super::boundary::run_before_settle_boundary(shared, has_error).await {
        super::boundary::BeforeSettleOutcome::Continue => {
            *decision = Ok(PostRun::Continue);
            *before_settle_done = false;
        }
        super::boundary::BeforeSettleOutcome::Stop => {
            *before_settle_done = true;
        }
        super::boundary::BeforeSettleOutcome::Failed(error) => {
            *decision = Err(error);
            *before_settle_done = true;
        }
    }
}

async fn after_compaction(
    shared: &Arc<Shared>,
    assistant: Option<&AssistantMessage>,
) -> Result<PostRun, SessionSettingsError> {
    if let Some(assistant) = assistant {
        if check_compaction(shared, assistant, true).await? {
            return Ok(PostRun::Continue);
        }
        if matches!(
            assistant.stop_reason,
            StopReason::Error | StopReason::Aborted
        ) {
            return Ok(PostRun::Stop);
        }
    }
    Ok(PostRun::CheckQueues)
}

async fn post_run_step(
    agent: &Arc<Agent>,
    shared: &Arc<Shared>,
    handle: &mut ovo_agent::RunHandle,
) -> Result<PostRun, SessionSettingsError> {
    handle.await;
    if shared.writer.persist_error().is_some() || shared.lock().run_token.is_cancelled() {
        return Ok(PostRun::Stop);
    }

    let assistant = shared.lock().run_last_assistant.take();
    let retry = shared.retry_config();
    let context_window = shared.context_window();
    let retryable = retry.enabled
        && assistant.as_ref().is_some_and(|assistant| {
            !is_context_overflow(assistant, Some(context_window))
                && is_retryable_assistant_error(assistant)
        });
    if !retryable {
        let (failed_attempt, final_error) = {
            let mut state = shared.lock();
            let failed_attempt = state.retry_attempt;
            if assistant
                .as_ref()
                .is_some_and(|assistant| assistant.stop_reason == StopReason::Error)
                && failed_attempt > 0
            {
                state.retry_attempt = 0;
                let result = (
                    failed_attempt,
                    assistant
                        .as_ref()
                        .and_then(|assistant| assistant.error_message.clone()),
                );
                drop(state);
                result
            } else {
                (0, None)
            }
        };
        if failed_attempt > 0 {
            shared.emit(&SessionEvent::AutoRetryEnd {
                success: false,
                attempt: failed_attempt,
                final_error,
            });
        }
        return after_compaction(shared, assistant.as_ref()).await;
    }

    let (retry_attempt, error_message) = {
        let mut state = shared.lock();
        if state.run_token.is_cancelled() {
            return Ok(PostRun::Stop);
        }
        state.retry_attempt += 1;
        let retry_attempt = state.retry_attempt;
        let error = assistant
            .as_ref()
            .and_then(|assistant| assistant.error_message.clone())
            .unwrap_or_else(|| "Unknown error".to_owned());
        let result = (retry_attempt, error);
        drop(state);
        result
    };
    if retry_attempt > retry.max_retries {
        // `_prepareRetry` returns false here and the post-run path emits
        // the final failure with the completed attempt count
        // (agent-session.ts, `message.stopReason === "error" &&
        // this._retryAttempt > 0`).
        shared.lock().retry_attempt = 0;
        let completed_attempt = retry_attempt - 1;
        let final_error = assistant
            .as_ref()
            .and_then(|assistant| assistant.error_message.clone());
        shared.emit(&SessionEvent::AutoRetryEnd {
            success: false,
            attempt: completed_attempt,
            final_error,
        });
        return after_compaction(shared, assistant.as_ref()).await;
    }
    let delay_ms = retry_delay(retry_attempt, retry);
    let cancel = Arc::new(tokio::sync::Notify::new());
    {
        // A successful abort_retry must always follow a visible start.
        let mut state = shared.lock();
        state.retry_cancel = Some(Arc::clone(&cancel));
        state.push(
            &SessionEvent::AutoRetryStart {
                attempt: retry_attempt,
                max_attempts: retry.max_retries,
                delay_ms,
                error_message,
            },
            std::iter::empty(),
        );
    }
    if let Some(assistant) = assistant.as_ref() {
        omit_recovery_attempt(shared, assistant, Omission::Retry).await;
    }
    if let Some(projected) = shared.writer.projection_messages().await {
        agent.replace_messages(projected);
    }
    if retry_backoff(shared, delay_ms, cancel).await {
        return Ok(PostRun::Stop);
    }
    Ok(PostRun::Continue)
}

/// Sleep for the retry backoff, returning `true` if the retry was cancelled
/// (by an abort before, during, or after the sleep). Mirrors upstream's
/// `_prepareRetry` cancellation: an abort landing in any window of the
/// backoff cancels the retry rather than continuing the run.
async fn retry_backoff(
    shared: &Arc<Shared>,
    delay_ms: u64,
    cancel: Arc<tokio::sync::Notify>,
) -> bool {
    // An abort that landed before the cancel was stored never reaches
    // the `Notify`; re-check the flag before sleeping.
    let pre_aborted = shared.lock().run_token.is_cancelled();
    let mut poison = shared.writer.poison.clone();
    let cancelled = pre_aborted
        || tokio::select! {
            _ = poison.wait_for(Option::is_some) => true,
            () = cancel.notified() => true,
            () = tokio::time::sleep(std::time::Duration::from_millis(delay_ms)) => false,
        };
    // A cancellation can take the handle as the timer fires. Retire it
    // under the same lock so either the timer or the abort wins, never both.
    let mut state = shared.lock();
    let claimed = state.retry_cancel.take().is_none();
    cancelled || claimed || state.run_token.is_cancelled()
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

enum Omission {
    Retry,
    Overflow,
}

/// Persistently omit one failed assistant attempt and its matching tool
/// results, then refresh agent messages from the canonical projection.
async fn omit_recovery_attempt(
    shared: &Arc<Shared>,
    assistant: &AssistantMessage,
    reason: Omission,
) {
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
    let mut edits = targets.into_iter().map(|target_id| NewEntry::ContextEdit {
        target_id,
        replacement: None,
    });
    let Some(first) = edits.next() else {
        return;
    };
    // Cancellation can still win during either read. The first enqueue
    // consumes the overflow attempt and commits the whole omission batch.
    let reply = match reason {
        Omission::Retry => shared.append(AppendSource::Prompt, first),
        Omission::Overflow => {
            let mut state = shared.lock();
            if state.run_token.is_cancelled() {
                return;
            }
            state.overflow_recovery_attempted = true;
            let reply = shared.append(AppendSource::Prompt, first);
            drop(state);
            reply
        }
    };
    for pending in
        std::iter::once(reply).chain(edits.map(|entry| shared.append(AppendSource::Prompt, entry)))
    {
        let Ok(entry) = pending.await else {
            break;
        };
        shared.emit(&SessionEvent::EntryAppended { entry });
    }
    if let Some(projected) = shared.writer.projection_messages().await
        && let Some(agent) = shared.agent()
    {
        agent.replace_messages(projected);
    }
}

/// Execute one pure compaction decision.
pub(crate) async fn check_compaction(
    shared: &Arc<Shared>,
    assistant: &AssistantMessage,
    skip_aborted: bool,
) -> Result<bool, SessionSettingsError> {
    // `_checkCompaction` resolves `getCompactionSettings` first: an invalid
    // value fails even when automatic compaction is off or nothing would
    // compact (agent-session.ts L3194).
    let model = compaction::current_model(shared);
    let settings = shared.compaction_settings(model.as_ref())?;
    let Some(model) = model else {
        return Ok(false);
    };
    let Some(agent) = shared.agent() else {
        return Ok(false);
    };
    let agent_messages = agent.messages();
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
        return Ok(false);
    };
    let decision = decide(
        &settings,
        assistant,
        skip_aborted,
        Some(&model),
        &branch_entries,
        &agent_messages,
        overflow_attempted,
    );
    match decision {
        CompactionDecision::None => Ok(false),
        CompactionDecision::Threshold => {
            compaction::run_auto_compaction(shared, CompactionReason::Threshold, false).await
        }
        CompactionDecision::OverflowNoRetry => {
            compaction::run_auto_compaction(shared, CompactionReason::Overflow, false).await
        }
        CompactionDecision::Recover => {
            omit_recovery_attempt(shared, assistant, Omission::Overflow).await;
            compaction::run_auto_compaction(shared, CompactionReason::Overflow, true).await
        }
        CompactionDecision::RecoveryExhausted(message) => {
            shared.emit(&SessionEvent::CompactionEnd {
                reason: CompactionReason::Overflow,
                result: None,
                aborted: false,
                will_retry: false,
                error_message: Some(message),
            });
            Ok(false)
        }
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::shadow_unrelated,
        clippy::redundant_clone,
        reason = "unit tests build independent fixed-shape cases in sequence"
    )]
    use ovo_ai::types::content::StopReason;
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
    fn decision_explicit_overflow_omitted_by_context_edit_is_not_recovered() {
        // Ports agent-session.ts _checkCompaction's retained-message guard (agent-session.ts L3240-L3243).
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
