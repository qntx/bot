//! Atomic boundary preview and commit for `turn_end` and `agent_before_settle`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ovo_agent::{AgentMessage, AgentTurnContext};
use ovo_ai::types::content::{StopReason, TextOrBlocksWithImages};
use ovo_ext::{
    AgentBeforeSettleEvent, BoundaryContext, BoundaryDraft, BoundaryOutcome, ExtensionError,
    TurnEndEvent,
};
use ovo_session::{NewEntry, NewSessionOptions, Session, SessionHeader, SessionManager, Sources};
use serde_json::Value;

use super::{PromptError, SessionEvent, Shared, compaction};
use crate::compaction::estimate_projected_context_tokens;
use crate::writer::{BoundaryCommit, WriteError, WriterSnapshot};

/// Synthetic in-memory sources so boundary previews never consume real IDs or clocks.
struct PreviewSources(AtomicU64);

impl PreviewSources {
    fn new() -> Arc<Self> {
        Arc::new(Self(AtomicU64::new(0)))
    }
}

impl Sources for PreviewSources {
    fn now_ms(&self) -> i64 {
        1_000 + self.0.fetch_add(1, Ordering::Relaxed).cast_signed()
    }

    fn random_uuid(&self) -> String {
        format!(
            "00000000-0000-4000-8000-{:012}",
            self.0.fetch_add(1, Ordering::Relaxed)
        )
    }

    fn uuid_v7(&self) -> String {
        format!(
            "00000000-0000-7000-8000-{:012}",
            self.0.fetch_add(1, Ordering::Relaxed)
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum BoundaryKind {
    TurnEnd,
    AgentBeforeSettle,
}

pub(super) struct BranchSnapshot {
    pub(super) marker: WriterSnapshot,
    pub(super) cwd: String,
    pub(super) header: SessionHeader,
    pub(super) entries: Vec<Value>,
}

fn snapshot_from_manager(manager: &SessionManager) -> BranchSnapshot {
    let session = manager.session();
    let entries = session
        .branch_path(None)
        .into_iter()
        .map(|entry| Value::Object(entry.as_map().clone()))
        .collect();
    BranchSnapshot {
        marker: WriterSnapshot {
            leaf_id: session.leaf_id().map(str::to_owned),
            entry_count: session.entry_count(),
        },
        cwd: session.cwd().to_owned(),
        header: session.header().clone(),
        entries,
    }
}

fn draft_to_entry(draft: &BoundaryDraft, session: &Session) -> Result<NewEntry, ExtensionError> {
    match draft {
        BoundaryDraft::Custom { custom_type, data } => {
            if custom_type.is_empty() {
                return Err(ExtensionError::Failed);
            }
            Ok(NewEntry::Custom {
                custom_type: custom_type.clone(),
                data: data.clone(),
            })
        }
        BoundaryDraft::CustomMessage(msg) => {
            if msg.custom_type.is_empty() {
                return Err(ExtensionError::Failed);
            }
            Ok(NewEntry::CustomMessage {
                custom_type: msg.custom_type.clone(),
                content: TextOrBlocksWithImages::Text(msg.content.clone()),
                display: msg.display,
                details: msg.details.clone(),
            })
        }
        BoundaryDraft::ContextEdit {
            target_id,
            replacement,
        } => {
            if target_id.is_empty() {
                return Err(ExtensionError::Failed);
            }
            Ok(NewEntry::ContextEdit {
                target_id: target_id.clone(),
                replacement: replacement.clone(),
            })
        }
        BoundaryDraft::Compaction {
            summary,
            first_kept_entry_id,
            details,
            usage,
        } => {
            let branch = session.branch_path(None);
            let on_branch = branch
                .iter()
                .any(|entry| entry.id() == Some(first_kept_entry_id.as_str()));
            if !on_branch {
                return Err(ExtensionError::Failed);
            }
            let projection = session.build_session_projection();
            let tokens_before = estimate_projected_context_tokens(&projection, &branch).tokens;
            Ok(NewEntry::Compaction {
                summary: summary.clone(),
                first_kept_entry_id: Some(first_kept_entry_id.clone()),
                tokens_before,
                details: details.clone(),
                from_hook: Some(true),
                usage: *usage,
            })
        }
    }
}

fn build_preview_session(snapshot: &BranchSnapshot) -> Result<Session, ExtensionError> {
    let mut records = Vec::with_capacity(snapshot.entries.len() + 1);
    records.push(Value::Object(snapshot.header.as_map().clone()));
    records.extend(snapshot.entries.iter().cloned());
    Session::from_records(
        &snapshot.cwd,
        NewSessionOptions::default(),
        records,
        PreviewSources::new(),
    )
    .map_err(|_| ExtensionError::Failed)
}

fn build_entries_for_session(
    session: &Session,
    drafts: &[BoundaryDraft],
) -> Result<(Session, Vec<NewEntry>), ExtensionError> {
    let mut preview = {
        let header = Value::Object(session.header().as_map().clone());
        let mut records = Vec::with_capacity(session.entry_count() + 1);
        records.push(header);
        for entry in session.branch_path(None) {
            records.push(Value::Object(entry.as_map().clone()));
        }
        Session::from_records(
            session.cwd(),
            NewSessionOptions::default(),
            records,
            PreviewSources::new(),
        )
        .map_err(|_| ExtensionError::Failed)?
    };
    let mut out = Vec::with_capacity(drafts.len());
    for draft in drafts {
        let entry = draft_to_entry(draft, &preview)?;
        let clone_for_output = draft_to_entry(draft, &preview)?;
        preview.append(entry).map_err(|_| ExtensionError::Failed)?;
        out.push(clone_for_output);
    }
    Ok((preview, out))
}

fn pending_boundary_messages(shared: &Shared) -> (Vec<AgentMessage>, bool) {
    let mut pending = shared
        .agent()
        .map_or_else(Vec::new, |agent| agent.peek_queued_messages());
    let custom = shared.lock().pending_custom_messages.clone();
    let has_pending_custom = !custom.is_empty();
    pending.extend(custom);
    (pending, has_pending_custom)
}

fn preview_context(
    snapshot: &BranchSnapshot,
    drafts: &[BoundaryDraft],
    pending_messages: &[AgentMessage],
    has_pending_custom: bool,
    has_queued: bool,
    boundary: BoundaryKind,
) -> Result<BoundaryContext, ExtensionError> {
    let mut preview = build_preview_session(snapshot)?;
    for draft in drafts {
        let entry = draft_to_entry(draft, &preview)?;
        preview.append(entry).map_err(|_| ExtensionError::Failed)?;
    }
    let projection = preview.build_session_projection();
    let context_entries = projection
        .entries
        .iter()
        .map(|entry| entry.source.as_map().clone())
        .collect();
    let context_messages: Vec<AgentMessage> = projection
        .messages
        .iter()
        .filter_map(|message| message.to_agent_message().ok())
        .collect();
    let llm_messages = crate::convert::convert_to_llm(&context_messages);
    let final_is_assistant = matches!(
        llm_messages.last(),
        Some(ovo_ai::types::message::Message::Assistant(_))
    );
    let has_non_system = llm_messages
        .iter()
        .any(|message| !matches!(message, ovo_ai::types::message::Message::System(_)));
    let context_can_continue = has_non_system && !final_is_assistant;
    let queue_can_continue = match boundary {
        BoundaryKind::TurnEnd => has_queued,
        BoundaryKind::AgentBeforeSettle => final_is_assistant && has_queued,
    };
    Ok(BoundaryContext {
        context_entries,
        context_messages,
        pending_messages: pending_messages.to_vec(),
        can_continue: context_can_continue || has_pending_custom || queue_can_continue,
    })
}

fn find_message_entry_id(snapshot: &BranchSnapshot, message: &AgentMessage) -> Option<String> {
    let raw = compaction::raw_agent_message(message)?;
    snapshot.entries.iter().rev().find_map(|entry| {
        if entry.get("type").and_then(Value::as_str) == Some("message")
            && entry.get("message") == Some(&raw)
        {
            entry.get("id").and_then(Value::as_str).map(str::to_owned)
        } else {
            None
        }
    })
}

const fn outcome_for_assistant(aborted: bool, stop_reason: Option<StopReason>) -> BoundaryOutcome {
    if aborted || matches!(stop_reason, Some(StopReason::Aborted)) {
        BoundaryOutcome::Aborted
    } else if matches!(stop_reason, Some(StopReason::Error)) {
        BoundaryOutcome::Error
    } else {
        BoundaryOutcome::Completed
    }
}

async fn commit_and_refresh(
    shared: &Arc<Shared>,
    expected: WriterSnapshot,
    drafts: Vec<BoundaryDraft>,
) -> Result<bool, WriteError> {
    if drafts.is_empty() {
        return Ok(true);
    }
    let result: BoundaryCommit<ExtensionError> = shared
        .writer
        .commit_boundary_batch(expected, move |manager| {
            let (_, entries) = build_entries_for_session(manager.session(), &drafts)?;
            Ok(entries)
        })
        .await?;
    match result {
        BoundaryCommit::Committed(committed) => {
            for entry in committed {
                shared.emit(&SessionEvent::EntryAppended { entry });
            }
            if let Some(projected) = shared.writer.projection_messages().await
                && let Some(agent) = shared.agent()
            {
                agent.replace_messages(projected);
            }
            Ok(true)
        }
        BoundaryCommit::Stale | BoundaryCommit::Invalid(_) => Ok(false),
        BoundaryCommit::PartialFailure { committed, error } => {
            for entry in committed {
                shared.emit(&SessionEvent::EntryAppended { entry });
            }
            if let Some(projected) = shared.writer.projection_messages().await
                && let Some(agent) = shared.agent()
            {
                agent.replace_messages(projected);
            }
            shared.lock().note_writer_poison();
            if let Some(agent) = shared.agent() {
                agent.abort();
            }
            Err(error)
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TurnEndOutcome {
    Continue,
    Normal,
    End,
}

/// Dispatch `turn_end` boundary handlers after a turn finishes.
pub(super) async fn run_turn_end_boundary(
    shared: &Arc<Shared>,
    turn: &AgentTurnContext<'_>,
) -> TurnEndOutcome {
    let runner = shared.extensions.current();
    let turn_index = {
        let mut state = shared.lock();
        let current = state.turn_index;
        state.turn_index = current.saturating_add(1);
        current
    };
    if shared.writer.persist_error().is_some() {
        return TurnEndOutcome::End;
    }
    if !runner.has_turn_end_handlers() {
        return TurnEndOutcome::Normal;
    }
    let Some(snapshot) = shared.writer.read(snapshot_from_manager).await else {
        return TurnEndOutcome::Normal;
    };
    let aborted = shared.lock().run_token.is_cancelled();
    let has_queued = shared.agent().is_some_and(|a| a.has_queued_messages());
    let assistant_msg = AgentMessage::Assistant(Box::new(turn.message.clone()));
    let message_entry_id = find_message_entry_id(&snapshot, &assistant_msg);
    let tool_result_entry_ids = turn
        .tool_results
        .iter()
        .filter_map(|result| {
            find_message_entry_id(&snapshot, &AgentMessage::ToolResult(result.clone()))
        })
        .collect();
    let event = TurnEndEvent {
        turn_index,
        message: turn.message.clone(),
        tool_results: turn.tool_results.to_vec(),
        message_entry_id,
        tool_result_entry_ids,
        outcome: outcome_for_assistant(aborted, Some(turn.message.stop_reason)),
    };
    let (pending, has_pending_custom) = pending_boundary_messages(shared);
    let Ok(state) = runner
        .turn_end(&event, |drafts| {
            preview_context(
                &snapshot,
                drafts,
                &pending,
                has_pending_custom,
                has_queued,
                BoundaryKind::TurnEnd,
            )
        })
        .await
    else {
        return TurnEndOutcome::Normal;
    };
    let expected = snapshot.marker;
    let wants_continue = state.continue_run && state.context.can_continue;
    match commit_and_refresh(shared, expected, state.entries).await {
        Ok(true) if wants_continue => TurnEndOutcome::Continue,
        Ok(_) => TurnEndOutcome::Normal,
        Err(_) => TurnEndOutcome::End,
    }
}

pub(super) enum BeforeSettleOutcome {
    Stop,
    Continue,
    Failed(PromptError),
}

/// Dispatch `agent_before_settle` boundary handlers before settling a run.
pub(super) async fn run_before_settle_boundary(
    shared: &Arc<Shared>,
    has_error: bool,
) -> BeforeSettleOutcome {
    let runner = shared.extensions.current();
    if !runner.has_agent_before_settle_handlers() {
        return BeforeSettleOutcome::Stop;
    }
    let aborted = shared.lock().run_token.is_cancelled();
    if aborted || shared.writer.persist_error().is_some() {
        return BeforeSettleOutcome::Stop;
    }
    let Some(snapshot) = shared.writer.read(snapshot_from_manager).await else {
        return BeforeSettleOutcome::Stop;
    };
    let has_queued = shared.agent().is_some_and(|a| a.has_queued_messages());
    let outcome = if has_error {
        BoundaryOutcome::Error
    } else {
        BoundaryOutcome::Completed
    };
    let event = AgentBeforeSettleEvent { outcome };
    let (pending, has_pending_custom) = pending_boundary_messages(shared);
    let Ok(state) = runner
        .agent_before_settle(&event, |drafts| {
            preview_context(
                &snapshot,
                drafts,
                &pending,
                has_pending_custom,
                has_queued,
                BoundaryKind::AgentBeforeSettle,
            )
        })
        .await
    else {
        return BeforeSettleOutcome::Stop;
    };
    let expected = snapshot.marker;
    let wants_continue = state.continue_run && state.context.can_continue;
    match commit_and_refresh(shared, expected, state.entries).await {
        Ok(true) => {
            if let Err(error) = super::AgentSession::flush_pending_custom_messages(shared).await {
                return BeforeSettleOutcome::Failed(PromptError::Persist(error));
            }
            if shared.lock().run_token.is_cancelled() {
                return BeforeSettleOutcome::Stop;
            }
            if wants_continue || shared.agent().is_some_and(|a| a.has_queued_messages()) {
                BeforeSettleOutcome::Continue
            } else {
                BeforeSettleOutcome::Stop
            }
        }
        Ok(false) => BeforeSettleOutcome::Stop,
        Err(error) => BeforeSettleOutcome::Failed(PromptError::Persist(error)),
    }
}
