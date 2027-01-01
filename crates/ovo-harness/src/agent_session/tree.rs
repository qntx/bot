// Ported from earendil-works/pi packages/coding-agent/src/core/agent-session.ts (MIT).
//! Tree navigation, session names, fork messages, and retry cancellation.

use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context as TaskContext, Poll};

use futures::FutureExt;
use futures::channel::oneshot;
use futures::future::Shared as SharedFuture;
use futures::stream::Stream;
use ovo_ai::retry::RetryCallbacks;
use ovo_session::{Entry, NewEntry, SessionManager};
use serde_json::{Map, Value};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::{AgentSession, AppendSource, Route, SessionEvent, SessionEvents, Settled, Shared};
use crate::compaction::{BranchSummaryOptions, collect_entries_for_branch_summary};
use crate::tools::{create_tool_name_matcher, restored_tool_names};
use crate::writer::WriteError;

/// `navigateTree` options.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct NavigateTreeOptions {
    /// Whether to summarize the abandoned branch.
    pub summarize: bool,
    /// Additional summarization instructions.
    pub custom_instructions: Option<String>,
    /// Replace the default summarization instructions.
    pub replace_instructions: bool,
    /// Label for the new summary entry, or for the target if no summary is written.
    pub label: Option<String>,
}

/// `navigateTree` result; serializes as upstream's `{editorText?, cancelled, aborted?, summaryEntry?}`.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct TreeNavigation {
    /// Text of a selected user or custom message, put back in the editor.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub editor_text: Option<String>,
    /// Whether navigation was cancelled before mutating the session.
    pub cancelled: bool,
    /// Whether an abort stopped navigation before its first mutating writer enqueue.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub aborted: bool,
    /// The appended branch-summary entry.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary_entry: Option<Map<String, Value>>,
}

impl TreeNavigation {
    const fn cancelled() -> Self {
        Self {
            editor_text: None,
            cancelled: true,
            aborted: true,
            summary_entry: None,
        }
    }
}

/// Why navigation failed (Display = upstream message, exact).
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum NavigateTreeError {
    /// The extension gate failed rather than vetoing the navigation.
    #[error("tree extension failed")]
    Extension(#[from] ovo_ext::ExtensionError),
    /// A run is active or a prompt is in preflight.
    #[error("Wait for the current response to finish before navigating the session tree.")]
    Streaming,
    /// Compaction or another navigation is active.
    #[error(
        "Wait for the current compaction or tree navigation to finish before navigating the session tree."
    )]
    Busy,
    /// The target entry does not exist.
    #[error("Entry {0} not found")]
    EntryNotFound(String),
    /// Summarization was requested without a selected model.
    #[error("No model available for summarization")]
    NoModel,
    /// `generateBranchSummary`'s `error` text, verbatim.
    #[error("{0}")]
    Summary(String),
    /// Persisting or reading the session failed.
    #[error("{0}")]
    Persist(#[from] WriteError),
}

/// The event stream and outcome of one `navigate_tree` call.
/// Dropping the run or its pending outcome requests cancellation before mutation.
pub struct NavigationRun {
    guard: Option<super::RunGuard>,
    receiver: SessionEvents,
    outcome: SharedFuture<oneshot::Receiver<Result<TreeNavigation, NavigateTreeError>>>,
}

impl std::fmt::Debug for NavigationRun {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NavigationRun")
            .finish_non_exhaustive()
    }
}

impl Stream for NavigationRun {
    type Item = SessionEvent;

    fn poll_next(
        mut self: Pin<&mut Self>,
        context: &mut TaskContext<'_>,
    ) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.receiver).poll_next(context)
    }
}

impl NavigationRun {
    /// Wait for completion and return the navigation result.
    ///
    /// # Errors
    /// Returns the preflight, summarization, or persistence failure.
    pub async fn outcome(self) -> Result<TreeNavigation, NavigateTreeError> {
        drop(self.receiver);
        self.outcome
            .await
            .unwrap_or(Err(NavigateTreeError::Persist(WriteError::Closed)))
    }

    fn channel() -> (
        Self,
        Route,
        oneshot::Sender<Result<TreeNavigation, NavigateTreeError>>,
    ) {
        let (sender, receiver) = Route::channel();
        let (outcome_sender, outcome_receiver) = oneshot::channel();
        (
            Self {
                guard: None,
                receiver,
                outcome: outcome_receiver.shared(),
            },
            sender,
            outcome_sender,
        )
    }

    fn finished(result: Result<TreeNavigation, NavigateTreeError>) -> Self {
        let (run, sender, outcome) = Self::channel();
        #[expect(
            clippy::let_underscore_must_use,
            reason = "the outcome receiver is owned by the run being returned, so the send cannot fail unless the caller drops it immediately"
        )]
        let _ = outcome.send(result);
        drop(sender);
        run
    }
}

/// `getUserMessagesForForking` item; serializes as `{entryId, text}`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct ForkMessage {
    /// Entry id of the user message.
    pub entry_id: String,
    /// Text content joined with an empty separator.
    pub text: String,
}

pub(crate) fn content_text(content: Option<&Value>, separator: &str) -> String {
    match content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|block| block.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(separator),
        _ => String::new(),
    }
}

pub(crate) fn resolve_tree_navigation_target(entry: &Entry) -> (Option<String>, Option<String>) {
    if entry.entry_type() == Some("message")
        && entry
            .as_map()
            .get("message")
            .and_then(|message| message.get("role"))
            .and_then(Value::as_str)
            == Some("user")
    {
        return (
            entry.parent_id().map(str::to_owned),
            Some(content_text(
                entry
                    .as_map()
                    .get("message")
                    .and_then(|message| message.get("content")),
                "",
            )),
        );
    }
    if entry.entry_type() == Some("custom_message") {
        return (
            entry.parent_id().map(str::to_owned),
            Some(content_text(entry.as_map().get("content"), "")),
        );
    }
    (entry.id().map(str::to_owned), None)
}

fn fork_message(entry: &Entry) -> Option<ForkMessage> {
    if entry.entry_type() != Some("message") {
        return None;
    }
    let message = entry.as_map().get("message")?;
    if message.get("role").and_then(Value::as_str) != Some("user") {
        return None;
    }
    let text = content_text(message.get("content"), "");
    if text.is_empty() {
        return None;
    }
    Some(ForkMessage {
        entry_id: entry.id()?.to_owned(),
        text,
    })
}

fn navigation_retry_callbacks(sender: mpsc::UnboundedSender<SessionEvent>) -> RetryCallbacks {
    let scheduled_sender = sender.clone();
    let attempt_sender = sender.clone();
    let finished_sender = sender;
    RetryCallbacks {
        on_retry_scheduled: Some(Box::new(move |attempt, max_attempts, delay_ms, error| {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "the navigation stream may already have been dropped by the caller"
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
                reason = "the navigation stream may already have been dropped by the caller"
            )]
            let _ = attempt_sender.send(SessionEvent::SummarizationRetryAttemptStart {
                source: "branchSummary".to_owned(),
                reason: None,
            });
        })),
        on_retry_finished: Some(Box::new(move |_success, _attempt, _error| {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "the navigation stream may already have been dropped by the caller"
            )]
            let _ = finished_sender.send(SessionEvent::SummarizationRetryFinished);
        })),
    }
}

async fn generate_with_retry_events(
    entries: &[Entry],
    mut options: BranchSummaryOptions,
    shared: &Arc<Shared>,
) -> crate::compaction::BranchSummaryResult {
    let (sender, mut receiver) = mpsc::unbounded_channel();
    options.callbacks = Some(navigation_retry_callbacks(sender));
    let refs = entries.iter().collect::<Vec<_>>();
    let mut generation = Box::pin(crate::compaction::generate_branch_summary(&refs, options));
    let result = loop {
        tokio::select! {
            biased;
            result = &mut generation => break result,
            event = receiver.recv() => {
                if let Some(event) = event {
                    shared.emit(&event);
                }
            }
        }
    };
    drop(generation);
    while let Ok(event) = receiver.try_recv() {
        shared.emit(&event);
    }
    result
}

fn details_value(read_files: Option<Vec<String>>, modified_files: Option<Vec<String>>) -> Value {
    let mut details = Map::new();
    details.insert(
        "readFiles".to_owned(),
        Value::Array(
            read_files
                .unwrap_or_default()
                .into_iter()
                .map(Value::String)
                .collect(),
        ),
    );
    details.insert(
        "modifiedFiles".to_owned(),
        Value::Array(
            modified_files
                .unwrap_or_default()
                .into_iter()
                .map(Value::String)
                .collect(),
        ),
    );
    Value::Object(details)
}

struct NavigationContext {
    shared: Arc<Shared>,
    agent: Arc<ovo_agent::Agent>,
    registry: Arc<crate::tools::ToolRegistry>,
    exclude_tools: Vec<String>,
    active_tools: Arc<Mutex<Vec<String>>>,
    target_id: String,
    new_leaf: Option<String>,
    editor_text: Option<String>,
    entries: Vec<Entry>,
    options: NavigateTreeOptions,
    token: CancellationToken,
}

impl NavigationContext {
    fn admit<T>(&self, enqueue: impl FnOnce() -> T) -> Option<T> {
        self.shared.dispatch(&self.token, enqueue)
    }
}

enum NavigationSummary {
    None,
    Aborted,
    Summary(Box<(String, Option<ovo_ai::types::usage::Usage>, Value, bool)>),
}

async fn summarize_navigation(
    context: &NavigationContext,
) -> Result<NavigationSummary, NavigateTreeError> {
    if !context.options.summarize || context.entries.is_empty() {
        return Ok(NavigationSummary::None);
    }
    let Some(request) = super::compaction::summarization_request(
        &context.shared,
        &context.agent,
        context.token.clone(),
    ) else {
        return Err(NavigateTreeError::Persist(WriteError::Closed));
    };
    let mut options = BranchSummaryOptions::new(request);
    options
        .custom_instructions
        .clone_from(&context.options.custom_instructions);
    options.replace_instructions = context.options.replace_instructions;
    options.reserve_tokens = Some(context.shared.branch_summary_reserve_tokens());
    let result = generate_with_retry_events(&context.entries, options, &context.shared).await;
    if let Some(error) = context.shared.writer.persist_error() {
        return Err(NavigateTreeError::Persist(error));
    }
    if result.aborted {
        return Ok(NavigationSummary::Aborted);
    }
    if let Some(error) = result.error {
        return Err(NavigateTreeError::Summary(error));
    }
    let Some(summary) = result.summary.filter(|summary| !summary.is_empty()) else {
        return Ok(NavigationSummary::None);
    };
    Ok(NavigationSummary::Summary(Box::new((
        summary,
        result.usage,
        details_value(result.read_files, result.modified_files),
        false,
    ))))
}

async fn mutate_navigation(
    mut context: NavigationContext,
    old_leaf: Option<String>,
) -> Result<TreeNavigation, NavigateTreeError> {
    let gate = context
        .shared
        .extensions
        .current()
        .before_tree(&ovo_ext::SessionBeforeTreeEvent {
            target_id: context.target_id.clone(),
            old_leaf_id: old_leaf.clone(),
            user_wants_summary: context.options.summarize,
            custom_instructions: context.options.custom_instructions.clone(),
            replace_instructions: context.options.replace_instructions,
            label: context.options.label.clone(),
        })
        .await;
    let nav_summary = match gate? {
        ovo_ext::TreeDecision::Cancel => {
            return Ok(TreeNavigation {
                editor_text: None,
                cancelled: true,
                aborted: false,
                summary_entry: None,
            });
        }
        ovo_ext::TreeDecision::Replace { summary, label } => {
            if let Some(label) = label {
                context.options.label = Some(label);
            }
            NavigationSummary::Summary(Box::new((
                summary.summary,
                None,
                summary.details.unwrap_or_else(|| details_value(None, None)),
                true,
            )))
        }
        ovo_ext::TreeDecision::Continue {
            custom_instructions,
            replace_instructions,
            label,
        } => {
            if let Some(custom) = custom_instructions {
                context.options.custom_instructions = Some(custom);
            }
            if let Some(replace) = replace_instructions {
                context.options.replace_instructions = replace;
            }
            if let Some(label) = label {
                context.options.label = Some(label);
            }
            summarize_navigation(&context).await?
        }
    };
    let mut from_extension = false;
    let summary_entry = match nav_summary {
        NavigationSummary::Aborted => return Ok(TreeNavigation::cancelled()),
        NavigationSummary::Summary(summary) => {
            let (summary, usage, details, from_hook) = *summary;
            from_extension = from_hook;
            let entry = NewEntry::BranchSummary {
                branch_from_id: context.new_leaf.clone(),
                summary,
                details: Some(details),
                from_hook: Some(from_hook),
                usage,
            };
            let Some(reply) = context.admit(|| context.shared.append(AppendSource::Session, entry))
            else {
                return Ok(TreeNavigation::cancelled());
            };
            Some(reply.await?)
        }
        NavigationSummary::None => {
            let leaf = context.new_leaf.clone();
            let select = move |session: &mut SessionManager| {
                Ok(if let Some(id) = leaf {
                    session.branch(&id)
                } else {
                    session.reset_leaf();
                    Ok(())
                })
            };
            let Some(reply) = context.admit(|| context.shared.writer.mutate(select)) else {
                return Ok(TreeNavigation::cancelled());
            };
            reply.await?.map_err(|error| match error {
                ovo_session::BranchError::EntryNotFound(id) => NavigateTreeError::EntryNotFound(id),
                other => NavigateTreeError::Summary(other.to_string()),
            })?;
            None
        }
    };
    let label = label_navigation(&context, summary_entry.as_ref()).await;
    let refresh = refresh_after_navigation(&context).await;
    label?;
    let new_leaf_id = refresh?;
    context
        .shared
        .extensions
        .current()
        .publish_observed(&ovo_ext::ObservedEvent::SessionTree {
            new_leaf_id,
            old_leaf_id: old_leaf,
            from_extension,
        });
    Ok(TreeNavigation {
        editor_text: context.editor_text,
        cancelled: false,
        aborted: false,
        summary_entry,
    })
}

async fn label_navigation(
    context: &NavigationContext,
    summary_entry: Option<&Map<String, Value>>,
) -> Result<(), WriteError> {
    if let Some(label) = context
        .options
        .label
        .as_ref()
        .filter(|label| !label.is_empty())
    {
        let target_id = match summary_entry {
            Some(entry) => entry
                .get("id")
                .and_then(Value::as_str)
                .ok_or(WriteError::Closed)?
                .to_owned(),
            None => context.target_id.clone(),
        };
        context
            .shared
            .append(
                AppendSource::Session,
                NewEntry::Label {
                    target_id,
                    label: Some(label.clone()),
                },
            )
            .await?;
    }
    Ok(())
}

async fn refresh_after_navigation(
    context: &NavigationContext,
) -> Result<Option<String>, NavigateTreeError> {
    let Some(messages) = context.shared.writer.projection_messages().await else {
        return Err(NavigateTreeError::Persist(WriteError::Closed));
    };
    context.agent.replace_messages(messages);
    let Some(branch_entries) = context.shared.writer.branch_entries().await else {
        return Err(NavigateTreeError::Persist(WriteError::Closed));
    };
    let leaf = branch_entries
        .last()
        .and_then(|entry| entry.get("id")?.as_str())
        .map(str::to_owned);
    let Some(names) = restored_tool_names(&branch_entries, &[]) else {
        return Ok(leaf);
    };
    let current = context
        .active_tools
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let mut tools = context.registry.apply_tool_loadout(&current, &names);
    if !context.exclude_tools.is_empty() {
        let excluded = create_tool_name_matcher(&context.exclude_tools);
        tools.retain(|tool| !excluded(&tool.tool().name));
    }
    let active_names = tools
        .iter()
        .map(|tool| tool.tool().name.clone())
        .collect::<Vec<_>>();
    context.agent.set_tools(tools);
    *context
        .active_tools
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = active_names;
    Ok(leaf)
}

/// The tree-navigation occupancy. Dropping it clears the cancellation token and
/// event sender and resolves the settled waiter so `abort()` wakes — also when
/// the `navigate_tree` future itself is dropped between its persistence reads.
struct NavigationOccupancy {
    shared: Arc<Shared>,
    settled: Option<oneshot::Sender<()>>,
}

impl Drop for NavigationOccupancy {
    fn drop(&mut self) {
        {
            let mut state = self.shared.lock();
            state.branch_summary_token = None;
            state.navigation_sender = None;
            state.settled = None;
        }
        if let Some(settled) = self.settled.take() {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "abort() may not be waiting; resolving the waiter is best-effort wakeup"
            )]
            let _ = settled.send(());
        }
    }
}

struct Rename {
    activity: Arc<super::reload::Activity>,
    name: String,
}

impl crate::writer::AppendEntry for Rename {
    type Receipt = ();

    fn append_to(self, manager: &mut SessionManager) -> Result<(), WriteError> {
        manager.append(NewEntry::SessionInfo { name: self.name })?;
        let name = manager.session().session_name();
        let mut state = self.activity.0.lock();
        if !state.closing() {
            state.push(
                &SessionEvent::SessionInfoChanged { name },
                std::iter::empty(),
            );
        }
        drop(state);
        Ok(())
    }
}

impl AgentSession {
    /// Navigate to a different node in the session tree.
    ///
    /// [`Self::abort`] cancels navigation without changing history until the
    /// first branch, root reset or summary command is enqueued. After enqueue,
    /// abort waits for navigation to finish. A requested label targets the new
    /// summary if one was written, otherwise the selected entry.
    ///
    /// If the label write fails, navigation keeps the destination selected and
    /// refreshes the live messages before reporting the label error. That error
    /// takes precedence over a refresh error.
    #[must_use]
    pub async fn navigate_tree(
        &self,
        target_id: &str,
        options: NavigateTreeOptions,
    ) -> NavigationRun {
        let activity = self.activity().await;
        let (mut run, events, outcome) = NavigationRun::channel();
        let (settled_sender, settled) = Settled::new();
        let token = CancellationToken::new();
        {
            let mut state = self.shared.lock();
            if state.closing() {
                return NavigationRun::finished(Err(NavigateTreeError::Persist(
                    WriteError::Closed,
                )));
            }
            if state.active || state.prompt_preflight > 0 {
                return NavigationRun::finished(Err(NavigateTreeError::Streaming));
            }
            if state.compaction_token.is_some() || state.branch_summary_token.is_some() {
                return NavigationRun::finished(Err(NavigateTreeError::Busy));
            }
            state.branch_summary_token = Some(token.clone());
            state.navigation_sender = Some(events);
            state.settled = Some(settled.clone());
        }
        drop(activity);
        let occupancy = NavigationOccupancy {
            shared: Arc::clone(&self.shared),
            settled: Some(settled_sender),
        };

        let target = target_id.to_owned();
        let read = self
            .shared
            .writer
            .read(move |session| {
                let old_leaf = session.session().leaf_id().map(str::to_owned);
                let entry = session.session().entry(&target).cloned();
                (old_leaf, entry)
            })
            .await;
        let Some((old_leaf, target_entry)) = read.filter(|_| !self.shared.lock().closing()) else {
            return NavigationRun::finished(Err(NavigateTreeError::Persist(WriteError::Closed)));
        };
        if token.is_cancelled() {
            return NavigationRun::finished(Ok(TreeNavigation::cancelled()));
        }
        let Some(target_entry) = target_entry else {
            return NavigationRun::finished(Err(NavigateTreeError::EntryNotFound(
                target_id.to_owned(),
            )));
        };
        let (new_leaf, editor_text) = resolve_tree_navigation_target(&target_entry);
        if target_id == old_leaf.as_deref().unwrap_or("") && new_leaf.as_deref() == Some(target_id)
        {
            return NavigationRun::finished(Ok(TreeNavigation {
                editor_text: None,
                cancelled: false,
                aborted: false,
                summary_entry: None,
            }));
        }
        if options.summarize && self.model().is_none() {
            return NavigationRun::finished(Err(NavigateTreeError::NoModel));
        }

        let leaf_for_entries = new_leaf.clone();
        let old_for_entries = old_leaf.clone();
        let entries = self
            .shared
            .writer
            .read(move |session| {
                collect_entries_for_branch_summary(
                    session.session(),
                    old_for_entries.as_deref(),
                    leaf_for_entries.as_deref(),
                )
                .0
            })
            .await;
        let Some(entries) = entries.filter(|_| !self.shared.lock().closing()) else {
            return NavigationRun::finished(Err(NavigateTreeError::Persist(WriteError::Closed)));
        };

        let context = NavigationContext {
            shared: Arc::clone(&self.shared),
            agent: Arc::clone(&self.agent),
            registry: self.registry(),
            exclude_tools: self.exclude_tools.clone(),
            active_tools: Arc::clone(&self.active_tools),
            target_id: target_id.to_owned(),
            new_leaf,
            editor_text,
            entries,
            options,
            token,
        };
        run.guard = Some(super::RunGuard::new(self, settled));
        self.spawner.spawn(Box::pin(async move {
            let result = mutate_navigation(context, old_leaf).await;
            drop(occupancy);
            #[expect(
                clippy::let_underscore_must_use,
                reason = "the caller may drop the navigation run without awaiting its outcome"
            )]
            let _ = outcome.send(result);
        }));
        run
    }

    /// Request cancellation before navigation enqueues its first mutation.
    pub fn abort_branch_summary(&self) {
        if let Some(token) = &self.shared.lock().branch_summary_token {
            token.cancel();
        }
    }

    /// Whether manual compaction, automatic compaction, or tree navigation is in flight.
    #[must_use]
    pub fn is_compacting(&self) -> bool {
        let state = self.shared.lock();
        state.compaction_token.is_some() || state.branch_summary_token.is_some()
    }

    /// Append and publish the sanitized display name in writer order, before
    /// any subsequent rename can change it.
    ///
    /// # Errors
    /// Returns the session persistence failure.
    pub async fn set_session_name(&self, name: &str) -> Result<(), WriteError> {
        // The writer owns the pin through publication, independent of the receipt.
        // Keep a local reference until unlock in case enqueue itself fails.
        let activity = Arc::new(self.activity().await);
        let reply = {
            let state = self.shared.lock();
            if state.closing() {
                return Err(WriteError::Closed);
            }
            let write = self.shared.append(
                AppendSource::Session,
                Rename {
                    activity: Arc::clone(&activity),
                    name: name.to_owned(),
                },
            );
            drop(state);
            write
        };
        drop(activity);
        reply.await
    }

    /// Current sanitized session name.
    ///
    /// # Errors
    /// Returns [`WriteError::Closed`] if the session writer has stopped.
    pub async fn session_name(&self) -> Result<Option<String>, WriteError> {
        self.read_session(|manager| manager.session().session_name())
            .await
    }

    /// Every user message in file order whose text is non-empty.
    ///
    /// # Errors
    /// Returns [`WriteError::Closed`] if the session writer has stopped.
    pub async fn user_messages_for_forking(&self) -> Result<Vec<ForkMessage>, WriteError> {
        self.read_session(|manager| {
            manager
                .session()
                .entries()
                .filter_map(fork_message)
                .collect()
        })
        .await
    }

    /// Cancel only the retry backoff. Returns whether a retry was pending.
    pub fn abort_retry(&self) -> bool {
        let Some(cancel) = self.shared.lock().retry_cancel.take() else {
            return false;
        };
        cancel.notify_one();
        true
    }

    /// Read the live session manager on the writer thread.
    ///
    /// # Errors
    /// Returns [`WriteError::Closed`] when the writer is gone.
    pub async fn read_session<R: Send + 'static>(
        &self,
        read: impl FnOnce(&SessionManager) -> R + Send + 'static,
    ) -> Result<R, WriteError> {
        self.shared
            .writer
            .read(read)
            .await
            .ok_or(WriteError::Closed)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::compaction::testutil::entry;

    #[test]
    fn resolve_user_message_moves_to_parent_and_returns_text() {
        let user = entry(json!({
            "type":"message","id":"u","parentId":"p","timestamp":"2025-01-01T00:00:00.000Z",
            "message":{"role":"user","content":[{"type":"text","text":"a"},{"type":"image","data":"x","mimeType":"image/png"},{"type":"text","text":"b"}],"timestamp":1}
        }));
        assert_eq!(
            resolve_tree_navigation_target(&user),
            (Some("p".to_owned()), Some("ab".to_owned()))
        );
    }

    #[test]
    fn resolve_custom_message_moves_to_parent_and_returns_text() {
        let custom = entry(json!({
            "type":"custom_message","id":"c","parentId":"p","timestamp":"2025-01-01T00:00:00.000Z",
            "customType":"note","content":"custom text","display":true
        }));
        assert_eq!(
            resolve_tree_navigation_target(&custom),
            (Some("p".to_owned()), Some("custom text".to_owned()))
        );
    }

    struct TokioSpawn;

    impl ovo_agent::Spawn for TokioSpawn {
        fn spawn(&self, task: futures::future::BoxFuture<'static, ()>) {
            tokio::spawn(task);
        }
    }

    struct TestFactory;

    impl crate::SessionFactory for TestFactory {
        fn create(
            &self,
            request: crate::SessionRequest,
        ) -> futures::future::BoxFuture<'_, Result<crate::CreatedSession, crate::FactoryError>>
        {
            Box::pin(async move {
                let session = build_session(request).await;
                Ok(crate::CreatedSession::new(session, Vec::new()))
            })
        }
    }

    async fn build_session(request: crate::SessionRequest) -> AgentSession {
        let faux = ovo_testkit::faux::faux_provider(ovo_testkit::faux::FauxOptions::default())
            .expect("faux");
        let models = ovo_ai::models::create_models(ovo_ai::models::CreateModelsOptions::default());
        models.set_provider(Arc::clone(&faux.provider));
        let options = crate::AgentSessionOptions::new(
            request.cwd.clone(),
            models,
            ovo_config::SettingsManager::in_memory(Map::new()),
            Arc::new(ovo_tools::LocalExecutor::new()),
            Arc::new(TokioSpawn),
            Arc::new(ovo_session::SystemSources),
            request.cwd,
        );
        AgentSession::new(options, request.manager)
            .await
            .expect("runtime")
    }

    fn fixture(temp: &tempfile::TempDir) -> (ovo_session::SessionStore, crate::SessionRequest) {
        let store = ovo_session::SessionStore::new(
            temp.path().join("agent"),
            Arc::new(ovo_session::SystemSources),
        );
        let manager = store
            .create(
                &temp.path().to_string_lossy(),
                ovo_session::CreateOptions::default(),
            )
            .expect("manager");
        (
            store,
            crate::SessionRequest::new(temp.path().to_path_buf(), manager),
        )
    }

    async fn session_for_test(temp: &tempfile::TempDir) -> AgentSession {
        build_session(fixture(temp).1).await
    }

    #[tokio::test]
    async fn replacement_releases_listener_and_hooks() {
        let temp = tempfile::tempdir().expect("temp");
        let (store, request) = fixture(&temp);
        let mut runtime = crate::AgentSessionRuntime::start(store, Arc::new(TestFactory), request)
            .await
            .expect("start");
        let retired = Arc::downgrade(&runtime.session().shared);
        runtime.new_session(None).await.expect("replace");
        assert!(retired.upgrade().is_none());
        runtime.dispose().await;
    }

    #[test]
    fn close_during_queue_expansion() {
        for close in [true, false] {
            queue_expansion(close);
        }
    }

    fn queue_expansion(closing: bool) {
        let temp = tempfile::tempdir().expect("tempdir");
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("runtime");
        let session = rt.block_on(session_for_test(&temp));
        let active = rt
            .block_on(session.prompt("first".into(), crate::PromptOptions::default()))
            .expect("start");
        let mut events = session.subscribe();
        let mut close = Box::pin(async {
            if closing {
                session.close().await;
            } else {
                session.abort().await;
            }
        });
        std::thread::scope(|scope| {
            let loader = session.resource_loader.lock().expect("loader");
            let queued = scope.spawn(|| {
                let options = crate::PromptOptions {
                    streaming_behavior: Some(crate::StreamingBehavior::Steer),
                    ..crate::PromptOptions::default()
                };
                futures::executor::block_on(session.prompt("/skill:queued".into(), options))
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while session.shared.lock().prompt_preflight == 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "expansion did not start"
                );
                std::thread::yield_now();
            }
            assert!(
                close.as_mut().now_or_never().is_none(),
                "close skipped active prompt"
            );
            drop(loader);
            assert!(
                matches!(
                    (closing, queued.join().expect("prompt")),
                    (true, Err(crate::PromptError::Persist(WriteError::Closed)))
                        | (false, Err(crate::PromptError::Cancelled))
                ),
                "preflight invalidation during expansion"
            );
        });
        assert_eq!(session.pending_message_count(), 0, "closed queue");
        assert!(
            futures::StreamExt::next(&mut events)
                .now_or_never()
                .is_none(),
            "late queue update"
        );
        rt.block_on(close);
        drop(active);
    }

    /// #9154: no public seam can hold `prompt()` in preflight, so this unit
    /// test sets the upstream-equivalent counter directly in runtime state.
    #[tokio::test(flavor = "current_thread")]
    async fn navigation_is_rejected_while_prompt_is_in_preflight() {
        let temp = tempfile::tempdir().expect("tempdir");
        let runtime = session_for_test(&temp).await;
        runtime.shared.lock().prompt_preflight = 1;

        let mut run = runtime
            .navigate_tree("target", NavigateTreeOptions::default())
            .await;
        while futures::StreamExt::next(&mut run).await.is_some() {}
        let error = run.outcome().await.expect_err("preflight rejection");

        assert!(matches!(error, NavigateTreeError::Streaming));
        runtime.shared.lock().prompt_preflight = 0;
        runtime.close().await;
    }

    /// Each early return of `navigate_tree` releases the occupancy it took
    /// before the persistence reads: no token or settled waiter survives, so
    /// a following navigation is not rejected as busy.
    #[tokio::test(flavor = "current_thread")]
    async fn navigation_early_returns_release_the_occupancy() {
        let temp = tempfile::tempdir().expect("tempdir");
        let runtime = session_for_test(&temp).await;

        let missing = runtime
            .navigate_tree("missing", NavigateTreeOptions::default())
            .await;
        let error = missing.outcome().await.expect_err("missing entry");
        assert!(matches!(error, NavigateTreeError::EntryNotFound(_)));
        assert!(!runtime.is_compacting());
        assert!(runtime.shared.lock().branch_summary_token.is_none());
        assert!(runtime.shared.lock().settled.is_none());

        runtime
            .shared
            .append(
                AppendSource::Session,
                NewEntry::ThinkingLevelChange {
                    thinking_level: "high".to_owned(),
                },
            )
            .await
            .expect("append");
        let leaf = runtime
            .read_session(|manager| manager.session().leaf_id().map(str::to_owned))
            .await
            .expect("read")
            .expect("leaf");
        let noop = runtime
            .navigate_tree(&leaf, NavigateTreeOptions::default())
            .await;
        let navigation = noop.outcome().await.expect("no-op navigation");
        assert!(navigation.summary_entry.is_none());
        assert!(!runtime.is_compacting());
        assert!(runtime.shared.lock().branch_summary_token.is_none());
        assert!(runtime.shared.lock().settled.is_none());

        let again = runtime
            .navigate_tree("missing", NavigateTreeOptions::default())
            .await;
        let repeat = again.outcome().await.expect_err("missing entry again");
        assert!(matches!(repeat, NavigateTreeError::EntryNotFound(_)));

        // A caller that drops the future between the persistence reads must
        // not leave the session occupied.
        let mut dropped =
            Box::pin(runtime.navigate_tree("missing", NavigateTreeOptions::default()));
        if futures::poll!(dropped.as_mut()).is_pending() {
            assert!(runtime.shared.lock().branch_summary_token.is_some());
        }
        drop(dropped);
        assert!(runtime.shared.lock().branch_summary_token.is_none());
        assert!(runtime.shared.lock().settled.is_none());
        runtime.close().await;
    }

    #[test]
    fn resolve_other_entry_selects_the_entry_itself() {
        let assistant = entry(json!({
            "type":"message","id":"a","parentId":"p","timestamp":"2025-01-01T00:00:00.000Z",
            "message":{"role":"assistant","content":[],"api":"faux","provider":"faux","model":"m","usage":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},"stopReason":"stop","timestamp":1}
        }));
        assert_eq!(
            resolve_tree_navigation_target(&assistant),
            (Some("a".to_owned()), None)
        );
    }
}
