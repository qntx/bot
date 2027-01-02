use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::Duration;

use ovo_agent::AgentMessage;
use ovo_ai::provider::BoxFuture;
use ovo_ai::types::content::ImageContent;
use ovo_ai::types::message::{AssistantMessage, ToolResultMessage};
use ovo_ai::types::usage::Usage;
use ovo_session::SessionHeader;
use serde_json::{Map, Value};
use tokio::sync::{Notify, watch};
use tokio::task::JoinSet;
use tokio::time::{self, Instant};

use crate::registrar::Registrations;
use crate::{
    Command, Contribution, Extension, ExtensionError, ExtensionKind, Flag, FlagError, FlagKind,
    FlagValue, PendingFlag, PendingFlagValue, Registrar, Renderer, ToolCallDecision, ToolCallEvent,
    ToolDefinition, ToolResultEdit, ToolResultEvent, TrustUi, UiPromptKind,
};

/// Why `session_start` fired.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionStartReason {
    /// Initial session start.
    Startup,
    /// In-place runtime reload.
    Reload,
    /// Replacement via `new_session`.
    New,
    /// Replacement via `switch_session` or import.
    Resume,
    /// Replacement via `fork` or `clone_session`.
    Fork,
}

/// Why `session_shutdown` fired.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionShutdownReason {
    /// Process or runtime disposal.
    Quit,
    /// In-place runtime reload.
    Reload,
    /// Replacement via `new_session`.
    New,
    /// Replacement via `switch_session` or import.
    Resume,
    /// Replacement via `fork` or `clone_session`.
    Fork,
}

/// Why `resources_discover` fired.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResourcesDiscoverReason {
    /// Initial start or session replacement.
    Startup,
    /// In-place reload.
    Reload,
}

/// Why `session_before_switch` fired.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SwitchReason {
    /// Starting a fresh session.
    New,
    /// Switching to or importing a session file.
    Resume,
}

/// Target position for `session_before_fork`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ForkGatePosition {
    /// Fork before the selected user message.
    Before,
    /// Fork/clone at the selected entry.
    At,
}

/// Why `session_before_compact` fired.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompactGateReason {
    /// Explicit manual compaction.
    Manual,
    /// Automatic threshold compaction.
    Threshold,
    /// Context overflow or truncated-response recovery.
    Overflow,
}

/// Payload for `session_start`.
#[derive(Clone, Debug)]
pub struct SessionStartEvent {
    /// New session header.
    pub header: SessionHeader,
    /// Transition reason.
    pub reason: SessionStartReason,
    /// Previous persisted session file, when replacing one.
    pub previous_session_file: Option<PathBuf>,
}

/// Payload for `session_shutdown`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SessionShutdownEvent {
    /// Shutdown reason.
    pub reason: SessionShutdownReason,
    /// Target session file for switch/fork transitions, when known.
    pub target_session_file: Option<PathBuf>,
}

/// Payload for `resources_discover`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResourcesDiscoverEvent {
    /// Working directory of the active session.
    pub cwd: PathBuf,
    /// Discovery reason.
    pub reason: ResourcesDiscoverReason,
}

/// Paths contributed by an extension during `resources_discover`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ResourcesDiscovery {
    /// Additional skill directories or files.
    pub skill_paths: Vec<String>,
    /// Additional prompt template directories or files.
    pub prompt_paths: Vec<String>,
}

/// Payload for `session_before_switch`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SessionBeforeSwitchEvent {
    /// Switch reason.
    pub reason: SwitchReason,
    /// Target file when switching or importing.
    pub target_session_file: Option<PathBuf>,
}

/// Payload for `session_before_fork`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SessionBeforeForkEvent {
    /// Selected entry id.
    pub entry_id: String,
    /// Fork position.
    pub position: ForkGatePosition,
}

/// Outcome returned by a switch gate handler.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransitionGate {
    /// Permit the transition.
    Allow,
    /// Cancel the transition without tearing down the active session.
    Cancel,
}

/// Outcome returned by a fork gate handler.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BeforeForkDecision {
    /// Permit the fork.
    Allow {
        /// Whether callers should skip restoring conversation text.
        skip_conversation_restore: bool,
    },
    /// Cancel the fork without tearing down the active session.
    Cancel,
}

/// Payload for `session_before_compact`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SessionBeforeCompactEvent {
    /// First entry id kept verbatim after compaction.
    pub first_kept_entry_id: String,
    /// Estimated token count before compaction.
    pub tokens_before: u64,
    /// Optional custom instructions.
    pub custom_instructions: Option<String>,
    /// Compaction trigger reason.
    pub reason: CompactGateReason,
    /// Whether the interrupted turn will be retried afterwards.
    pub will_retry: bool,
}

/// Extension-supplied compaction summary that suppresses LLM generation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompactOverride {
    /// Replacement summary text.
    pub summary: String,
    /// First kept entry id.
    pub first_kept_entry_id: String,
    /// Token count before compaction.
    pub tokens_before: u64,
    /// Optional opaque details stored on the entry.
    pub details: Option<Value>,
}

/// Outcome returned by a `session_before_compact` handler.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CompactDecision {
    /// Proceed with standard summarization.
    Continue,
    /// Cancel compaction without writing an entry.
    Cancel,
    /// Persist the provided summary without calling a provider.
    Replace(CompactOverride),
}

/// Payload for `session_before_tree`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SessionBeforeTreeEvent {
    /// Target entry id.
    pub target_id: String,
    /// Previous leaf id, if any.
    pub old_leaf_id: Option<String>,
    /// Whether the caller requested a branch summary.
    pub user_wants_summary: bool,
    /// Optional custom summarization instructions.
    pub custom_instructions: Option<String>,
    /// Whether custom instructions replace the default prompt.
    pub replace_instructions: bool,
    /// Optional label requested by the caller.
    pub label: Option<String>,
}

/// Extension-supplied branch summary that suppresses LLM generation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TreeSummaryOverride {
    /// Replacement summary text.
    pub summary: String,
    /// Optional opaque details stored on the entry.
    pub details: Option<Value>,
}

/// Outcome returned by a `session_before_tree` handler.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TreeDecision {
    /// Continue tree navigation with optional overrides.
    Continue {
        /// Replacement custom instructions.
        custom_instructions: Option<String>,
        /// Replacement instruction-override flag.
        replace_instructions: Option<bool>,
        /// Replacement label.
        label: Option<String>,
    },
    /// Cancel navigation without changing the leaf.
    Cancel,
    /// Persist the provided branch summary without calling a provider.
    Replace {
        /// Summary payload.
        summary: TreeSummaryOverride,
        /// Optional replacement label.
        label: Option<String>,
    },
}

/// Read-only notification events delivered to [`Runner::observe`] subscribers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ObservedEvent {
    /// A session started.
    SessionStart(SessionStartReason),
    /// A session shut down.
    SessionShutdown(SessionShutdownReason),
    /// Extension resource discovery ran.
    ResourcesDiscover(ResourcesDiscoverReason),
    /// An agent run started.
    AgentStart,
    /// An agent run ended.
    AgentEnd,
    /// An agent run settled.
    AgentSettled {
        /// Whether the run was aborted.
        aborted: bool,
    },
    /// A turn started.
    TurnStart,
    /// A turn ended.
    TurnEnd,
    /// A message started.
    MessageStart,
    /// Streaming message progress (coalesced when observers fall behind).
    MessageUpdate,
    /// A message completed.
    MessageEnd,
    /// A tool execution started.
    ToolExecutionStart {
        /// Tool call id.
        tool_call_id: String,
        /// Tool name.
        tool_name: String,
        /// Parent tool call id when invoked from another tool.
        parent_tool_call_id: Option<String>,
    },
    /// Streaming tool progress (coalesced when observers fall behind).
    ToolExecutionUpdate,
    /// A tool execution completed.
    ToolExecutionEnd {
        /// Tool call id.
        tool_call_id: String,
        /// Tool name.
        tool_name: String,
        /// Whether execution failed.
        is_error: bool,
        /// Parent tool call id when invoked from another tool.
        parent_tool_call_id: Option<String>,
    },
    /// Compaction completed.
    SessionCompact {
        /// Trigger reason.
        reason: CompactGateReason,
        /// Whether the summary came from an extension.
        from_extension: bool,
    },
    /// Compaction failed or was cancelled.
    SessionCompactFailed {
        /// Trigger reason.
        reason: CompactGateReason,
        /// Whether compaction was aborted or cancelled.
        aborted: bool,
    },
    /// Tree navigation completed.
    SessionTree {
        /// New leaf id.
        new_leaf_id: Option<String>,
        /// Previous leaf id.
        old_leaf_id: Option<String>,
        /// Whether the summary came from an extension.
        from_extension: bool,
    },
    /// Session display name changed.
    SessionInfoChanged {
        /// New name, if set.
        name: Option<String>,
    },
    /// Selected model changed.
    ModelSelect {
        /// Provider id.
        provider: String,
        /// Model id.
        model_id: String,
    },
    /// Selected thinking level changed.
    ThinkingLevelSelect {
        /// Wire thinking level name.
        level: String,
    },
    /// First interactive UI prompt opened (depth `0 -> 1`).
    UiPromptStart {
        /// Kind of the opening dialog.
        kind: UiPromptKind,
    },
    /// Last interactive UI prompt closed (depth `1 -> 0`).
    UiPromptEnd {
        /// Kind of the closing dialog.
        kind: UiPromptKind,
    },
}

impl ObservedEvent {
    const fn coalesce_key(&self) -> Option<u8> {
        match self {
            Self::MessageUpdate => Some(1),
            Self::ToolExecutionUpdate => Some(2),
            _ => None,
        }
    }
}

/// One item yielded by an [`Observer`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ObserveItem {
    /// A delivered notification.
    Event(ObservedEvent),
    /// The observer fell behind its bounded capacity and has been detached.
    /// Subsequent reads return `None`.
    Lagged,
}

struct ObserverState {
    queue: VecDeque<ObservedEvent>,
    capacity: usize,
    lagged: bool,
    closed: bool,
}

struct ObserverSlot {
    state: Mutex<ObserverState>,
    notify: Notify,
}

impl ObserverSlot {
    fn new(capacity: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(ObserverState {
                queue: VecDeque::with_capacity(capacity),
                capacity,
                lagged: false,
                closed: false,
            }),
            notify: Notify::new(),
        })
    }

    /// Returns `false` if this observer lagged and should be detached.
    fn push(&self, event: ObservedEvent) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.lagged || state.closed {
            return false;
        }
        if let Some(key) = event.coalesce_key()
            && state
                .queue
                .back()
                .and_then(ObservedEvent::coalesce_key)
                .is_some_and(|back| back == key)
        {
            if let Some(back) = state.queue.back_mut() {
                *back = event;
            }
            self.notify.notify_one();
            return true;
        }
        if state.queue.len() >= state.capacity {
            state.lagged = true;
            state.queue.clear();
            self.notify.notify_one();
            return false;
        }
        state.queue.push_back(event);
        drop(state);
        self.notify.notify_one();
        true
    }

    fn close(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.closed = true;
        drop(state);
        self.notify.notify_one();
    }
}

/// Bounded coalescing observer returned by [`Runner::observe`].
pub struct Observer {
    id: u64,
    registry: Weak<Mutex<Observers>>,
    slot: Arc<ObserverSlot>,
    lag_emitted: bool,
}

#[derive(Default)]
struct Observers {
    next: u64,
    slots: BTreeMap<u64, Arc<ObserverSlot>>,
}

impl Drop for Observer {
    fn drop(&mut self) {
        if let Some(registry) = self.registry.upgrade() {
            registry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .slots
                .remove(&self.id);
        }
    }
}

impl fmt::Debug for Observer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Observer")
            .field("lag_emitted", &self.lag_emitted)
            .finish_non_exhaustive()
    }
}

enum TakeResult {
    Item(ObserveItem),
    Closed,
    Pending,
}

impl Observer {
    fn try_take(slot: &ObserverSlot, lag_emitted: &mut bool) -> TakeResult {
        let mut state = slot
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.lagged {
            *lag_emitted = true;
            return TakeResult::Item(ObserveItem::Lagged);
        }
        if let Some(event) = state.queue.pop_front() {
            return TakeResult::Item(ObserveItem::Event(event));
        }
        if state.closed {
            TakeResult::Closed
        } else {
            TakeResult::Pending
        }
    }

    /// Wait for the next observed item. Returns `None` after lag EOF or runner drop.
    pub async fn next(&mut self) -> Option<ObserveItem> {
        if self.lag_emitted {
            return None;
        }
        loop {
            let notified = self.slot.notify.notified();
            match Self::try_take(&self.slot, &mut self.lag_emitted) {
                TakeResult::Item(item) => return Some(item),
                TakeResult::Closed => return None,
                TakeResult::Pending => notified.await,
            }
        }
    }
}

/// Payload for `project_trust`.
#[derive(Clone)]
pub struct ProjectTrustEvent {
    /// Working directory being evaluated.
    pub cwd: PathBuf,
    /// Restricted UI surface for optional trust confirmation.
    pub ui: Arc<dyn TrustUi>,
}

impl fmt::Debug for ProjectTrustEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProjectTrustEvent")
            .field("cwd", &self.cwd)
            .field("has_ui", &self.ui.has_ui())
            .finish()
    }
}

/// Decision returned by a `project_trust` handler.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrustDecision {
    /// Trust the project.
    Yes {
        /// Persist the decision if none is stored yet.
        remember: bool,
    },
    /// Deny trust for the project.
    No {
        /// Persist the decision if none is stored yet.
        remember: bool,
    },
    /// Defer to subsequent handlers or the host default.
    Undecided,
}

/// Payload for `user_bash`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UserBashEvent {
    /// Raw command text.
    pub command: String,
    /// Whether the command output should be excluded from model context.
    pub exclude_from_context: bool,
    /// Working directory of the session.
    pub cwd: PathBuf,
}

/// Process-free dispatch passed to [`BashOperations::exec`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShellDispatch {
    /// Command text.
    pub command: String,
    /// Working directory.
    pub cwd: PathBuf,
}

/// Process-free shell result returned by [`BashOperations`] or `user_bash`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ShellOutput {
    /// Combined command output.
    pub output: String,
    /// Exit status code when exited normally.
    pub exit_code: Option<i32>,
    /// Whether execution was cancelled.
    pub cancelled: bool,
    /// Whether output was truncated.
    pub truncated: bool,
}

/// Extension-supplied executor for user shell commands.
pub trait BashOperations: Send + Sync {
    /// Execute `dispatch` without spawning through the host's default shell.
    fn exec(&self, dispatch: ShellDispatch) -> Response<'_, ShellOutput>;
}

/// Decision returned by a `user_bash` handler.
pub enum BashDecision {
    /// Proceed with the default shell executor.
    Continue,
    /// Execute through the provided operations.
    Operations(Arc<dyn BashOperations>),
    /// Record the supplied output without executing any command.
    Result(ShellOutput),
}

impl fmt::Debug for BashDecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Continue => "Continue",
            Self::Operations(_) => "Operations",
            Self::Result(_) => "Result",
        })
    }
}

/// Origin of a user prompt entering `input` hooks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum InputSource {
    /// Interactive client input.
    #[default]
    Interactive,
    /// RPC command input.
    Rpc,
    /// Extension-originated input.
    Extension,
}

/// Payload for `input`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InputEvent {
    /// Prompt text.
    pub text: String,
    /// Attached images.
    pub images: Vec<ImageContent>,
    /// Input origin.
    pub source: InputSource,
}

/// Result returned by an `input` handler.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InputAction {
    /// Keep the current text and images unchanged.
    Continue,
    /// Replace text and images for downstream handlers and execution.
    Transform {
        /// Rewritten prompt text.
        text: String,
        /// Rewritten images.
        images: Vec<ImageContent>,
    },
    /// Stop processing immediately with zero provider requests.
    Handled,
}

/// Generic system-prompt edits contributed during `before_agent_start`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PromptEdits {
    /// Optional replacement preamble/custom prompt.
    pub custom_prompt: Option<String>,
    /// Optional appended system prompt text.
    pub append_system_prompt: Option<String>,
    /// Generic named system-prompt sections applied in order.
    pub sections: Vec<(String, String)>,
}

/// Draft custom message injected before the agent loop starts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CustomMessageDraft {
    /// Extension-defined message type.
    pub custom_type: String,
    /// Message text content.
    pub content: String,
    /// Whether the message is displayed to users.
    pub display: bool,
    /// Optional structured details.
    pub details: Option<Value>,
}

/// Draft entry staged by `turn_end` or `agent_before_settle` boundary handlers.
#[derive(Clone, Debug, PartialEq)]
pub enum BoundaryDraft {
    /// Extension state entry, invisible to LLM context.
    Custom {
        /// Extension-defined type discriminator.
        custom_type: String,
        /// Optional structured data.
        data: Option<Value>,
    },
    /// Extension message entry, visible in LLM context.
    CustomMessage(CustomMessageDraft),
    /// Append-only edit or omission of an existing context entry.
    ContextEdit {
        /// Target entry id on the active branch.
        target_id: String,
        /// Replacement content, or `None` to omit from context.
        replacement: Option<Value>,
    },
    /// Compaction boundary entry.
    Compaction {
        /// Summary text.
        summary: String,
        /// First kept entry id on the active branch.
        first_kept_entry_id: String,
        /// Optional extension-specific details.
        details: Option<Value>,
        /// Optional summarization usage.
        usage: Option<Usage>,
    },
}

/// Outcome reported to `turn_end` and `agent_before_settle` handlers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BoundaryOutcome {
    /// Turn or run completed normally.
    Completed,
    /// Turn or run was aborted.
    Aborted,
    /// Turn or run ended with an error.
    Error,
}

/// In-memory projection preview supplied to boundary handlers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoundaryContext {
    /// Projected entry records visible to the model.
    pub context_entries: Vec<Map<String, Value>>,
    /// Projected agent messages.
    pub context_messages: Vec<AgentMessage>,
    /// Messages currently queued for delivery.
    pub pending_messages: Vec<AgentMessage>,
    /// Whether the previewed context can continue another turn.
    pub can_continue: bool,
}

/// Accumulated state passed across sequential boundary handlers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoundaryState {
    /// Staged drafts accumulated so far.
    pub entries: Vec<BoundaryDraft>,
    /// Whether a continuation turn has been requested.
    pub continue_run: bool,
    /// Previewed context after applying `entries`.
    pub context: BoundaryContext,
}

/// Optional edits returned by a boundary handler.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoundaryResult {
    /// Replacement staged drafts, if updated.
    pub entries: Option<Vec<BoundaryDraft>>,
    /// Replacement continuation request, if updated.
    pub continue_run: Option<bool>,
}

/// Payload for `turn_end`.
#[derive(Clone, Debug, PartialEq)]
pub struct TurnEndEvent {
    /// Zero-based turn index within the current run.
    pub turn_index: usize,
    /// Assistant message ending the turn.
    pub message: AssistantMessage,
    /// Tool results produced during the turn.
    pub tool_results: Vec<ToolResultMessage>,
    /// Persisted entry id of the assistant message, when known.
    pub message_entry_id: Option<String>,
    /// Persisted entry ids of tool results, when known.
    pub tool_result_entry_ids: Vec<String>,
    /// Outcome classification of the turn.
    pub outcome: BoundaryOutcome,
}

/// Payload for `agent_before_settle`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AgentBeforeSettleEvent {
    /// Outcome classification of the run.
    pub outcome: BoundaryOutcome,
}

/// Payload for `before_agent_start`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BeforeAgentStartEvent {
    /// Expanded user prompt text.
    pub prompt: String,
    /// Attached images.
    pub images: Vec<ImageContent>,
    /// Current rendered system prompt.
    pub system_prompt: String,
}

/// Contributions returned by a `before_agent_start` handler.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BeforeAgentStartResult {
    /// Prompt edits applied for this run.
    pub edits: PromptEdits,
    /// Custom messages injected into the run.
    pub messages: Vec<CustomMessageDraft>,
    /// Optional full system prompt override (last wins).
    pub system_prompt: Option<String>,
}

impl BeforeAgentStartResult {
    fn merge(&mut self, next: Self) {
        if let Some(custom) = next.edits.custom_prompt {
            self.edits.custom_prompt = Some(custom);
        }
        if let Some(append) = next.edits.append_system_prompt {
            let text = self
                .edits
                .append_system_prompt
                .get_or_insert_with(String::new);
            if !text.is_empty() {
                text.push_str("\n\n");
            }
            text.push_str(&append);
        }
        self.edits.sections.extend(next.edits.sections);
        self.messages.extend(next.messages);
        if let Some(prompt) = next.system_prompt {
            self.system_prompt = Some(prompt);
        }
    }
}

/// A notification for [`Runner::dispatch`]. Use [`Runner::input`] for prompt actions.
#[derive(Debug)]
pub enum ExtensionEvent {
    /// Registration is complete and background work may begin.
    SessionStart(SessionStartEvent),
    /// Channel name and JSON payload.
    Bus(String, Value),
}

type Response<'a, T> = BoxFuture<'a, Result<T, ExtensionError>>;
type StartHandler =
    dyn for<'a> Fn(&'a SessionStartEvent, Bus<'a>) -> Response<'a, ()> + Send + Sync;
type ShutdownHandler = dyn Fn(&SessionShutdownEvent) -> Response<'_, ()> + Send + Sync;
type ResourcesDiscoverHandler =
    dyn Fn(&ResourcesDiscoverEvent) -> Response<'_, ResourcesDiscovery> + Send + Sync;
type BeforeSwitchHandler =
    dyn Fn(&SessionBeforeSwitchEvent) -> Response<'_, TransitionGate> + Send + Sync;
type BeforeForkHandler =
    dyn Fn(&SessionBeforeForkEvent) -> Response<'_, BeforeForkDecision> + Send + Sync;
type BeforeCompactHandler =
    dyn Fn(&SessionBeforeCompactEvent) -> Response<'_, CompactDecision> + Send + Sync;
type BeforeTreeHandler =
    dyn Fn(&SessionBeforeTreeEvent) -> Response<'_, TreeDecision> + Send + Sync;
type ProjectTrustHandler = dyn Fn(&ProjectTrustEvent) -> Response<'_, TrustDecision> + Send + Sync;
type UserBashHandler = dyn Fn(&UserBashEvent) -> Response<'_, BashDecision> + Send + Sync;
type InputHandler = dyn Fn(InputEvent) -> Response<'static, InputAction> + Send + Sync;
type BeforeAgentStartHandler =
    dyn Fn(&BeforeAgentStartEvent) -> Response<'_, BeforeAgentStartResult> + Send + Sync;
type ContextHandler =
    dyn Fn(&[AgentMessage]) -> Response<'_, Option<Vec<AgentMessage>>> + Send + Sync;
type HeadersHandler =
    dyn Fn(Map<String, Value>) -> Response<'static, Map<String, Value>> + Send + Sync;
type PayloadHandler = dyn Fn(&Value) -> Response<'_, Option<Value>> + Send + Sync;
type MessageEndHandler = dyn Fn(&AgentMessage) -> Response<'_, Option<AgentMessage>> + Send + Sync;
type ToolCallHandler = dyn Fn(&ToolCallEvent) -> Response<'_, ToolCallDecision> + Send + Sync;
type ToolResultHandler =
    dyn Fn(&ToolResultEvent) -> Response<'_, Option<ToolResultEdit>> + Send + Sync;
type TurnEndHandler = dyn for<'a> Fn(&'a TurnEndEvent, &'a BoundaryState) -> Response<'a, Option<BoundaryResult>>
    + Send
    + Sync;
type AgentBeforeSettleHandler = dyn for<'a> Fn(
        &'a AgentBeforeSettleEvent,
        &'a BoundaryState,
    ) -> Response<'a, Option<BoundaryResult>>
    + Send
    + Sync;
type BusHandler = dyn Fn(&Value) -> Response<'_, ()> + Send + Sync;

/// Callbacks are awaited sequentially. They must yield cooperatively.
pub enum Handler {
    /// Decide project trust before loading project-local resources.
    ProjectTrust(Box<ProjectTrustHandler>),
    /// Start session work with a scoped bus publisher.
    SessionStart(Box<StartHandler>),
    /// Clean up session resources before teardown or exit.
    SessionShutdown(Arc<ShutdownHandler>),
    /// Contribute extra skill and prompt paths after `session_start`.
    ResourcesDiscover(Box<ResourcesDiscoverHandler>),
    /// Gate session switches, new sessions, and imports.
    SessionBeforeSwitch(Box<BeforeSwitchHandler>),
    /// Gate session forks and clones.
    SessionBeforeFork(Box<BeforeForkHandler>),
    /// Gate or override compaction summaries.
    SessionBeforeCompact(Box<BeforeCompactHandler>),
    /// Gate or override tree navigation and branch summaries.
    SessionBeforeTree(Box<BeforeTreeHandler>),
    /// Intercept or replace user shell commands.
    UserBash(Box<UserBashHandler>),
    /// Rewrite, handle, or veto user input before template expansion.
    Input(Box<InputHandler>),
    /// Inject messages or prompt edits before the agent loop starts.
    BeforeAgentStart(Box<BeforeAgentStartHandler>),
    /// Transform agent messages before conversion to LLM format.
    Context(Box<ContextHandler>),
    /// Rewrite or reject outgoing provider request headers.
    BeforeProviderHeaders(Box<HeadersHandler>),
    /// Rewrite or reject outgoing provider request payloads.
    BeforeProviderRequest(Box<PayloadHandler>),
    /// Rewrite a finished message while preserving its role.
    MessageEnd(Box<MessageEndHandler>),
    /// Inspect, mutate arguments, or block a tool call before execution.
    ToolCall(Box<ToolCallHandler>),
    /// Rewrite a settled tool result field-wise.
    ToolResult(Box<ToolResultHandler>),
    /// Preview and stage atomic boundary drafts when a turn ends.
    TurnEnd(Box<TurnEndHandler>),
    /// Preview and stage atomic boundary drafts before a run settles.
    AgentBeforeSettle(Box<AgentBeforeSettleHandler>),
    /// Receive messages only on this channel.
    Bus(String, Box<BusHandler>),
}

impl fmt::Debug for Handler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ProjectTrust(_) => "ProjectTrust",
            Self::SessionStart(_) => "SessionStart",
            Self::SessionShutdown(_) => "SessionShutdown",
            Self::ResourcesDiscover(_) => "ResourcesDiscover",
            Self::SessionBeforeSwitch(_) => "SessionBeforeSwitch",
            Self::SessionBeforeFork(_) => "SessionBeforeFork",
            Self::SessionBeforeCompact(_) => "SessionBeforeCompact",
            Self::SessionBeforeTree(_) => "SessionBeforeTree",
            Self::UserBash(_) => "UserBash",
            Self::Input(_) => "Input",
            Self::BeforeAgentStart(_) => "BeforeAgentStart",
            Self::Context(_) => "Context",
            Self::BeforeProviderHeaders(_) => "BeforeProviderHeaders",
            Self::BeforeProviderRequest(_) => "BeforeProviderRequest",
            Self::MessageEnd(_) => "MessageEnd",
            Self::ToolCall(_) => "ToolCall",
            Self::ToolResult(_) => "ToolResult",
            Self::TurnEnd(_) => "TurnEnd",
            Self::AgentBeforeSettle(_) => "AgentBeforeSettle",
            Self::Bus(..) => "Bus",
        })
    }
}

/// Explicit cancellation handle scoped to a single registration.
#[derive(Clone, Debug)]
pub struct Subscription(Arc<AtomicBool>);

impl Subscription {
    /// Remove this listener from future snapshots. Safe to call repeatedly.
    pub fn unsubscribe(&self) {
        self.0.store(false, Ordering::Release);
    }
}

pub(super) struct Listener {
    owner: String,
    source: ExtensionKind,
    handler: Handler,
    active: Subscription,
}

impl Listener {
    pub(super) fn new(
        owner: String,
        source: ExtensionKind,
        handler: Handler,
    ) -> (Self, Subscription) {
        let active = Subscription(Arc::new(AtomicBool::new(true)));
        (
            Self {
                owner,
                source,
                handler,
                active: active.clone(),
            },
            active,
        )
    }
}

/// Publisher borrowed from a single runner. Cannot outlive the session.
#[derive(Clone, Copy, Debug)]
pub struct Bus<'a>(&'a Runner);

impl<'a> Bus<'a> {
    /// Await subscribed callbacks in order, isolating notification failures.
    pub async fn emit(self, channel: &str, payload: Value) {
        self.0.emit(channel, &payload).await;
    }

    /// Read a resolved extension flag value.
    #[must_use]
    pub fn flag(self, name: &str) -> Option<&'a FlagValue> {
        self.0.flag(name)
    }
}

fn merge_header_edits(
    previous: &Map<String, Value>,
    next: Map<String, Value>,
) -> Map<String, Value> {
    let changed_lower: std::collections::HashSet<String> = next
        .iter()
        .filter(|(k, v)| previous.get(*k) != Some(*v))
        .map(|(k, _)| k.to_ascii_lowercase())
        .collect();
    let mut out = Map::new();
    for (k, v) in next {
        let unchanged = previous.get(&k) == Some(&v);
        if unchanged && changed_lower.contains(&k.to_ascii_lowercase()) {
            continue;
        }
        out.insert(k, v);
    }
    out
}

async fn timed<'a, T>(
    owner: &str,
    event: &'static str,
    call: impl FnOnce() -> Response<'a, T> + Send,
) -> Result<T, ExtensionError> {
    let deadline = Instant::now() + Duration::from_secs(30);
    // Give expiry priority even if the handler becomes ready on the same tick.
    // A non-yielding final poll can also cross the deadline.
    let result = tokio::select! {
        biased;
        () = time::sleep_until(deadline) => Err(ExtensionError::Timeout),
        result = async { call().await } => {
            if Instant::now() >= deadline { Err(ExtensionError::Timeout) } else { result }
        }
    };
    result.map_err(|error| error.at(owner, event))
}

/// A session and its host share one replaceable generation of registrations.
#[derive(Clone, Debug)]
pub struct RunnerBinding(Arc<RwLock<Arc<Runner>>>);

impl From<Runner> for RunnerBinding {
    fn from(runner: Runner) -> Self {
        Self(Arc::new(RwLock::new(Arc::new(runner))))
    }
}

impl RunnerBinding {
    /// Take a snapshot without holding the binding lock during dispatch.
    #[must_use]
    pub fn current(&self) -> Arc<Runner> {
        Arc::clone(
            &self
                .0
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }

    /// Build registrations without changing the active generation. Safe to cancel.
    pub async fn stage(&self) -> Runner {
        let old = self.current();
        let disabled = old.disabled.iter().map(String::as_str).collect::<Vec<_>>();
        let mut next = Runner::load_with_disabled(old.factories.clone(), &disabled).await;
        for (name, value) in &old.cli_flags {
            let matches_kind = next
                .registrations
                .flags
                .iter()
                .find(|flag| flag.name == *name)
                .is_some_and(|flag| match (&flag.value.kind, value) {
                    (FlagKind::Boolean(_), FlagValue::Bool(_))
                    | (FlagKind::String(_), FlagValue::String(_)) => true,
                    (FlagKind::Boolean(_), FlagValue::String(_))
                    | (FlagKind::String(_), FlagValue::Bool(_)) => false,
                });
            if matches_kind {
                next.flag_values.insert(name.clone(), value.clone());
                next.cli_flags.push((name.clone(), value.clone()));
            }
        }
        next
    }

    /// Install staged registrations after the session has settled its old listeners.
    pub fn install(&self, next: Runner) {
        let old = std::mem::replace(
            &mut *self
                .0
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            Arc::new(next),
        );
        for listener in &old.registrations.listeners {
            listener.active.unsubscribe();
        }
        old.close_observers();
    }
}

/// One session's committed extension registrations.
pub struct Runner {
    factories: Vec<Arc<dyn Extension>>,
    disabled: Vec<String>,
    registrations: Registrations,
    flag_values: BTreeMap<String, FlagValue>,
    cli_flags: Vec<(String, FlagValue)>,
    diagnostics: Vec<ExtensionError>,
    errors: watch::Sender<Option<ExtensionError>>,
    observers: Arc<Mutex<Observers>>,
}

impl Drop for Runner {
    fn drop(&mut self) {
        self.close_observers();
    }
}

impl Runner {
    fn close_observers(&self) {
        let mut observers = self
            .observers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for slot in observers.slots.values() {
            slot.close();
        }
        observers.slots.clear();
    }
}

impl fmt::Debug for Runner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Runner")
            .field("diagnostics", &self.diagnostics)
            .finish_non_exhaustive()
    }
}

impl Runner {
    /// An empty runner with no extensions, diagnostics, or listeners.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            factories: Vec::new(),
            disabled: Vec::new(),
            registrations: Registrations::default(),
            flag_values: BTreeMap::new(),
            cli_flags: Vec::new(),
            diagnostics: Vec::new(),
            errors: watch::Sender::new(None),
            observers: Arc::default(),
        }
    }

    /// Await linked factories in host order, then built-ins in host order.
    pub async fn load(items: Vec<Arc<dyn Extension>>) -> Self {
        Self::load_with_disabled(items, &[]).await
    }

    /// Skip the named built-ins before invoking any of their factory code.
    pub async fn load_with_disabled(mut items: Vec<Arc<dyn Extension>>, disabled: &[&str]) -> Self {
        items.sort_by_key(|item| item.kind() != ExtensionKind::Linked);
        let mut diagnostics = Vec::new();
        let mut staged = Vec::new();
        for item in &items {
            if item.kind() != ExtensionKind::Linked && disabled.contains(&item.id()) {
                continue;
            }
            let mut r = Registrar::new(item.id(), item.kind());
            match item.register(&mut r).await {
                Ok(()) => staged.push(r),
                Err(error) => diagnostics.push(error.at(&r.owner, "register")),
            }
        }
        let registrations = Registrations::resolve(staged, &mut diagnostics);
        let mut flag_values = BTreeMap::new();
        for flag in &registrations.flags {
            match &flag.value.kind {
                FlagKind::Boolean(Some(default)) => {
                    flag_values.insert(flag.name.clone(), FlagValue::Bool(*default));
                }
                FlagKind::String(Some(default)) => {
                    flag_values.insert(flag.name.clone(), FlagValue::String(default.clone()));
                }
                FlagKind::Boolean(None) | FlagKind::String(None) => {}
            }
        }
        Self {
            factories: items,
            disabled: disabled.iter().map(|id| (*id).to_owned()).collect(),
            registrations,
            flag_values,
            cli_flags: Vec::new(),
            diagnostics,
            errors: watch::Sender::new(None),
            observers: Arc::default(),
        }
    }

    /// Subscribe a bounded observer. Capacity 0 is clamped to 1.
    /// Lagging observers are individually detached after yielding
    /// [`ObserveItem::Lagged`] and then EOF (`None`).
    #[must_use]
    pub fn observe(&self, capacity: usize) -> Observer {
        let slot = ObserverSlot::new(capacity.max(1));
        let mut registry = self
            .observers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = registry.next;
        registry.next += 1;
        registry.slots.insert(id, Arc::clone(&slot));
        drop(registry);
        Observer {
            id,
            registry: Arc::downgrade(&self.observers),
            slot,
            lag_emitted: false,
        }
    }

    /// Deliver one notification to active observers, coalescing adjacent
    /// progress events and detaching only observers that exceed capacity.
    pub fn publish_observed(&self, event: &ObservedEvent) {
        let mut observers = self
            .observers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        observers.slots.retain(|_, slot| slot.push(event.clone()));
    }

    /// Observe the latest notification failure. Slow observers skip older errors.
    #[must_use]
    pub fn notification_errors(&self) -> watch::Receiver<Option<ExtensionError>> {
        self.errors.subscribe()
    }

    fn snapshot(&self) -> Vec<&Listener> {
        self.registrations
            .listeners
            .iter()
            .filter(|listener| listener.active.0.load(Ordering::Acquire))
            .collect()
    }

    async fn emit(&self, channel: &str, payload: &Value) {
        for listener in self.snapshot() {
            if let Handler::Bus(name, on_message) = &listener.handler
                && name == channel
                && let Err(error) = timed(&listener.owner, "bus", || on_message(payload)).await
            {
                self.errors.send_replace(Some(error));
            }
        }
    }

    /// Dispatch `session_start` sequentially in load and registration order.
    /// Notification errors are isolated into [`Self::notification_errors`].
    pub async fn emit_session_start(&self, event: &SessionStartEvent) {
        self.publish_observed(&ObservedEvent::SessionStart(event.reason));
        for listener in self.snapshot() {
            if let Handler::SessionStart(start) = &listener.handler
                && let Err(error) =
                    timed(&listener.owner, "session_start", || start(event, Bus(self))).await
            {
                self.errors.send_replace(Some(error));
            }
        }
    }

    /// Dispatch `session_shutdown` sequentially in load and registration order.
    /// Notification errors are isolated into [`Self::notification_errors`].
    /// Each timed callback runs on the active Tokio runtime, never on the
    /// driver queue whose only worker may be awaiting this shutdown.
    pub async fn emit_session_shutdown(self: Arc<Self>, event: SessionShutdownEvent) {
        self.publish_observed(&ObservedEvent::SessionShutdown(event.reason));
        // Keep only the join receipt across recovery. Dropping the dispatch
        // aborts the in-flight callback rather than detaching it.
        let mut callbacks = JoinSet::new();
        for listener in self.snapshot() {
            let Handler::SessionShutdown(shutdown) = &listener.handler else {
                continue;
            };
            let failed = || ExtensionError::Failed.at(&listener.owner, "session_shutdown");
            let Ok(runtime) = tokio::runtime::Handle::try_current() else {
                self.errors.send_replace(Some(failed()));
                continue;
            };
            let shutdown = Arc::clone(shutdown);
            let event = event.clone();
            let owner = listener.owner.clone();
            callbacks.spawn_on(
                async move { timed(&owner, "session_shutdown", || shutdown(&event)).await },
                &runtime,
            );
            let result = callbacks
                .join_next()
                .await
                .and_then(Result::ok)
                .unwrap_or_else(|| Err(failed()));
            if let Err(error) = result {
                self.errors.send_replace(Some(error));
            }
        }
    }

    /// Dispatch `resources_discover` and accumulate contributed paths in order.
    /// Notification errors are isolated into [`Self::notification_errors`].
    pub async fn discover_resources(&self, event: &ResourcesDiscoverEvent) -> ResourcesDiscovery {
        self.publish_observed(&ObservedEvent::ResourcesDiscover(event.reason));
        let mut combined = ResourcesDiscovery::default();
        for listener in self.snapshot() {
            let Handler::ResourcesDiscover(discover) = &listener.handler else {
                continue;
            };
            match timed(&listener.owner, "resources_discover", || discover(event)).await {
                Ok(found) => {
                    combined.skill_paths.extend(found.skill_paths);
                    combined.prompt_paths.extend(found.prompt_paths);
                }
                Err(error) => {
                    self.errors.send_replace(Some(error));
                }
            }
        }
        combined
    }

    /// Dispatch `session_before_switch`. First `Cancel` stops; errors and
    /// timeouts fail closed.
    ///
    /// # Errors
    /// Returns the first handler error or timeout.
    pub async fn before_switch(
        &self,
        event: &SessionBeforeSwitchEvent,
    ) -> Result<TransitionGate, ExtensionError> {
        for listener in self.snapshot() {
            if let Handler::SessionBeforeSwitch(gate) = &listener.handler
                && timed(&listener.owner, "session_before_switch", || gate(event)).await?
                    == TransitionGate::Cancel
            {
                return Ok(TransitionGate::Cancel);
            }
        }
        Ok(TransitionGate::Allow)
    }

    /// Dispatch `session_before_fork`. First `Cancel` stops; errors and
    /// timeouts fail closed.
    ///
    /// # Errors
    /// Returns the first handler error or timeout.
    pub async fn before_fork(
        &self,
        event: &SessionBeforeForkEvent,
    ) -> Result<BeforeForkDecision, ExtensionError> {
        let mut skip_conversation_restore = false;
        for listener in self.snapshot() {
            let Handler::SessionBeforeFork(gate) = &listener.handler else {
                continue;
            };
            match timed(&listener.owner, "session_before_fork", || gate(event)).await? {
                BeforeForkDecision::Cancel => return Ok(BeforeForkDecision::Cancel),
                BeforeForkDecision::Allow {
                    skip_conversation_restore: skip,
                } => skip_conversation_restore |= skip,
            }
        }
        Ok(BeforeForkDecision::Allow {
            skip_conversation_restore,
        })
    }

    /// Dispatch `session_before_compact`. First `Cancel` or `Replace` stops;
    /// errors and timeouts fail closed.
    ///
    /// # Errors
    /// Returns the first handler error or timeout.
    pub async fn before_compact(
        &self,
        event: &SessionBeforeCompactEvent,
    ) -> Result<CompactDecision, ExtensionError> {
        for listener in self.snapshot() {
            let Handler::SessionBeforeCompact(gate) = &listener.handler else {
                continue;
            };
            let decision = timed(&listener.owner, "session_before_compact", || gate(event)).await?;
            if !matches!(decision, CompactDecision::Continue) {
                return Ok(decision);
            }
        }
        Ok(CompactDecision::Continue)
    }

    /// Dispatch `session_before_tree`. First `Cancel` or `Replace` stops;
    /// errors and timeouts fail closed.
    ///
    /// # Errors
    /// Returns the first handler error or timeout.
    pub async fn before_tree(
        &self,
        event: &SessionBeforeTreeEvent,
    ) -> Result<TreeDecision, ExtensionError> {
        let mut custom_instructions = None;
        let mut replace_instructions = None;
        let mut label = None;
        for listener in self.snapshot() {
            let Handler::SessionBeforeTree(gate) = &listener.handler else {
                continue;
            };
            match timed(&listener.owner, "session_before_tree", || gate(event)).await? {
                TreeDecision::Cancel => return Ok(TreeDecision::Cancel),
                TreeDecision::Replace {
                    summary,
                    label: next_label,
                } => {
                    return Ok(TreeDecision::Replace {
                        summary,
                        label: next_label.or(label),
                    });
                }
                TreeDecision::Continue {
                    custom_instructions: next_custom,
                    replace_instructions: next_replace,
                    label: next_label,
                } => {
                    custom_instructions = next_custom.or(custom_instructions);
                    replace_instructions = next_replace.or(replace_instructions);
                    label = next_label.or(label);
                }
            }
        }
        Ok(TreeDecision::Continue {
            custom_instructions,
            replace_instructions,
            label,
        })
    }

    /// Evaluate `project_trust` across linked extensions only.
    /// First decisive `Yes`/`No` wins; `Undecided` continues; errors and timeouts fail closed.
    ///
    /// # Errors
    /// Returns the first handler error or timeout.
    pub async fn project_trust(
        &self,
        event: &ProjectTrustEvent,
    ) -> Result<TrustDecision, ExtensionError> {
        for listener in self.snapshot() {
            if listener.source != ExtensionKind::Linked {
                continue;
            }
            let Handler::ProjectTrust(gate) = &listener.handler else {
                continue;
            };
            let decision = timed(&listener.owner, "project_trust", || gate(event)).await?;
            if !matches!(decision, TrustDecision::Undecided) {
                return Ok(decision);
            }
        }
        Ok(TrustDecision::Undecided)
    }

    /// Evaluate `user_bash`. First `Operations` or `Result` wins; errors and
    /// timeouts fail closed.
    ///
    /// # Errors
    /// Returns the first handler error, veto, or timeout.
    pub async fn user_bash(&self, event: &UserBashEvent) -> Result<BashDecision, ExtensionError> {
        for listener in self.snapshot() {
            let Handler::UserBash(gate) = &listener.handler else {
                continue;
            };
            let decision = timed(&listener.owner, "user_bash", || gate(event)).await?;
            if !matches!(decision, BashDecision::Continue) {
                return Ok(decision);
            }
        }
        Ok(BashDecision::Continue)
    }

    /// Run `input` handlers sequentially. `Transform` chains in order;
    /// `Handled` stops immediately; returns `Continue` when no handler transforms;
    /// errors and timeouts fail closed.
    ///
    /// # Errors
    /// Returns the first handler error, veto, timeout or host cancellation.
    pub async fn input(
        &self,
        mut event: InputEvent,
        cancelled: impl Future<Output = ()>,
    ) -> Result<InputAction, ExtensionError> {
        tokio::pin!(cancelled);
        let mut transformed = false;
        for listener in self.snapshot() {
            let Handler::Input(handler) = &listener.handler else {
                continue;
            };
            let current = event.clone();
            let action = tokio::select! {
                biased;
                () = &mut cancelled => return Err(ExtensionError::Cancelled),
                result = timed(&listener.owner, "input", || handler(current)) => result?,
            };
            match action {
                InputAction::Continue => {}
                InputAction::Transform { text, images } => {
                    transformed = true;
                    event.text = text;
                    event.images = images;
                }
                InputAction::Handled => return Ok(InputAction::Handled),
            }
        }
        if transformed {
            Ok(InputAction::Transform {
                text: event.text,
                images: event.images,
            })
        } else {
            Ok(InputAction::Continue)
        }
    }

    /// Run `before_agent_start` handlers, accumulating messages and prompt edits.
    /// Errors and timeouts fail closed.
    ///
    /// # Errors
    /// Returns the first handler error or timeout.
    pub async fn before_agent_start(
        &self,
        mut event: BeforeAgentStartEvent,
        render: impl Fn(&PromptEdits) -> String,
    ) -> Result<BeforeAgentStartResult, ExtensionError> {
        let mut combined = BeforeAgentStartResult::default();
        for listener in self.snapshot() {
            let Handler::BeforeAgentStart(handler) = &listener.handler else {
                continue;
            };
            let next = timed(&listener.owner, "before_agent_start", || handler(&event)).await?;
            combined.merge(next);
            event.system_prompt = combined
                .system_prompt
                .clone()
                .unwrap_or_else(|| render(&combined.edits));
        }
        Ok(combined)
    }

    /// Transform non-system context messages sequentially; rejects role changes
    /// and re-attaches the replayed leading system message when modified.
    ///
    /// # Errors
    /// Returns [`ExtensionError::RoleChange`] or the first handler error/timeout.
    pub async fn transform_context(
        &self,
        messages: &[AgentMessage],
    ) -> Result<Option<Vec<AgentMessage>>, ExtensionError> {
        let visible: Vec<AgentMessage> = messages
            .iter()
            .filter(|m| !matches!(m, AgentMessage::System(_)))
            .cloned()
            .collect();
        let mut current: Option<Vec<AgentMessage>> = None;
        for listener in self.snapshot() {
            let Handler::Context(handler) = &listener.handler else {
                continue;
            };
            let slice = current.as_deref().unwrap_or(&visible);
            let Some(next) = timed(&listener.owner, "context", || handler(slice)).await? else {
                continue;
            };
            // Filtering is allowed, but each replacement must consume a distinct
            // source of the same role in order. System state belongs to the host.
            let mut sources = slice.iter();
            if next.iter().any(|new| {
                matches!(new, AgentMessage::System(_))
                    || !sources.any(|old| old.role() == new.role())
            }) {
                return Err(ExtensionError::RoleChange.at(&listener.owner, "context"));
            }
            current = Some(next);
        }
        let Some(mut transformed) = current else {
            return Ok(None);
        };
        let llm: Vec<_> = messages.iter().filter_map(AgentMessage::to_llm).collect();
        if let Some(system) = ovo_ai::transcript::get_current_system_message(&llm) {
            transformed.insert(0, AgentMessage::System(system));
        }
        Ok(Some(transformed))
    }

    /// Whether any active listener rewrites provider headers.
    #[must_use]
    pub fn has_header_transforms(&self) -> bool {
        self.snapshot()
            .iter()
            .any(|l| matches!(l.handler, Handler::BeforeProviderHeaders(_)))
    }

    /// Whether any active listener rewrites provider payloads.
    #[must_use]
    pub fn has_payload_transforms(&self) -> bool {
        self.snapshot()
            .iter()
            .any(|l| matches!(l.handler, Handler::BeforeProviderRequest(_)))
    }

    /// Rewrite provider request headers sequentially. `Value::Null` tombstones
    /// are preserved so provider header merging suppresses default/model headers.
    ///
    /// # Errors
    /// Returns the first handler error or timeout.
    pub async fn before_provider_headers(
        &self,
        mut headers: Map<String, Value>,
    ) -> Result<Map<String, Value>, ExtensionError> {
        for listener in self.snapshot() {
            let Handler::BeforeProviderHeaders(handler) = &listener.handler else {
                continue;
            };
            let previous = headers.clone();
            let next = timed(&listener.owner, "before_provider_headers", || {
                handler(headers)
            })
            .await?;
            headers = merge_header_edits(&previous, next);
        }
        Ok(headers)
    }

    /// Rewrite provider request payloads sequentially.
    ///
    /// # Errors
    /// Returns the first handler error or timeout.
    pub async fn before_provider_request(
        &self,
        payload: &Value,
    ) -> Result<Option<Value>, ExtensionError> {
        let mut current: Option<Value> = None;
        for listener in self.snapshot() {
            let Handler::BeforeProviderRequest(handler) = &listener.handler else {
                continue;
            };
            let input = current.as_ref().unwrap_or(payload);
            if let Some(next) = timed(&listener.owner, "before_provider_request", || {
                handler(input)
            })
            .await?
            {
                current = Some(next);
            }
        }
        Ok(current)
    }

    /// Rewrite a completed message sequentially while preserving its role.
    ///
    /// # Errors
    /// Returns [`ExtensionError::RoleChange`] or the first handler error/timeout.
    pub async fn message_end(
        &self,
        message: &AgentMessage,
    ) -> Result<Option<AgentMessage>, ExtensionError> {
        let mut current: Option<AgentMessage> = None;
        for listener in self.snapshot() {
            let Handler::MessageEnd(handler) = &listener.handler else {
                continue;
            };
            let input = current.as_ref().unwrap_or(message);
            let Some(next) = timed(&listener.owner, "message_end", || handler(input)).await? else {
                continue;
            };
            if next.role() != input.role() {
                return Err(ExtensionError::RoleChange.at(&listener.owner, "message_end"));
            }
            current = Some(next);
        }
        Ok(current)
    }

    /// Notify a snapshot in load and registration order with 30 seconds per
    /// handler. Failures go to [`Self::notification_errors`] without stopping delivery.
    pub async fn dispatch(&self, event: ExtensionEvent) {
        match event {
            ExtensionEvent::SessionStart(start) => self.emit_session_start(&start).await,
            ExtensionEvent::Bus(channel, value) => self.emit(&channel, &value).await,
        }
    }

    /// Registration failures and conflict warnings.
    #[must_use]
    pub fn diagnostics(&self) -> &[ExtensionError] {
        &self.diagnostics
    }

    /// Winning tools in load order.
    #[must_use]
    pub fn tools(&self) -> &[Contribution<ToolDefinition>] {
        &self.registrations.tools
    }

    /// Run `tool_call` handlers sequentially. First `Block` wins; handler
    /// errors and timeouts fail closed.
    ///
    /// # Errors
    /// Returns the first handler error or timeout.
    pub async fn before_tool_call(
        &self,
        mut event: ToolCallEvent,
    ) -> Result<ToolCallDecision, ExtensionError> {
        let mut mutated = false;
        for listener in self.snapshot() {
            let Handler::ToolCall(handler) = &listener.handler else {
                continue;
            };
            match timed(&listener.owner, "tool_call", || handler(&event)).await? {
                ToolCallDecision::Allow => {}
                ToolCallDecision::Mutate(next) => {
                    event.input = next;
                    mutated = true;
                }
                ToolCallDecision::Block { reason, terminate } => {
                    return Ok(ToolCallDecision::Block { reason, terminate });
                }
            }
        }
        if mutated {
            Ok(ToolCallDecision::Mutate(event.input))
        } else {
            Ok(ToolCallDecision::Allow)
        }
    }

    /// Run `tool_result` handlers sequentially, merging field-wise edits.
    /// Replacing `content` without specifying `structured_content` clears
    /// stale `structured_content`. Errors are isolated into
    /// [`Self::notification_errors`].
    pub async fn after_tool_call(&self, mut event: ToolResultEvent) -> Option<ToolResultEdit> {
        let mut merged = ToolResultEdit::default();
        let mut changed = false;
        for listener in self.snapshot() {
            let Handler::ToolResult(handler) = &listener.handler else {
                continue;
            };
            let edit = match timed(&listener.owner, "tool_result", || handler(&event)).await {
                Ok(Some(edit)) => edit,
                Ok(None) => continue,
                Err(error) => {
                    self.errors.send_replace(Some(error));
                    continue;
                }
            };
            changed = true;
            let keep_existing_structured = edit.content.is_none();
            let fallback_structured = keep_existing_structured
                .then(|| event.structured_content.clone())
                .flatten();
            let next_structured = edit.structured_content.or(fallback_structured);
            if let Some(content) = edit.content {
                event.content.clone_from(&content);
                merged.content = Some(content);
            }
            if let Some(details) = edit.details {
                event.details = Some(details.clone());
                merged.details = Some(details);
            }
            if let Some(is_error) = edit.is_error {
                event.is_error = is_error;
                merged.is_error = Some(is_error);
            }
            if let Some(usage) = edit.usage {
                event.usage = Some(usage);
                merged.usage = Some(usage);
            }
            if let Some(terminate) = edit.terminate {
                event.terminate = Some(terminate);
                merged.terminate = Some(terminate);
            }
            event.structured_content.clone_from(&next_structured);
            merged.structured_content = next_structured;
        }
        changed.then_some(merged)
    }

    /// Whether any active listener handles `turn_end`.
    #[must_use]
    pub fn has_turn_end_handlers(&self) -> bool {
        self.snapshot()
            .iter()
            .any(|l| matches!(l.handler, Handler::TurnEnd(_)))
    }

    /// Whether any active listener handles `agent_before_settle`.
    #[must_use]
    pub fn has_agent_before_settle_handlers(&self) -> bool {
        self.snapshot()
            .iter()
            .any(|l| matches!(l.handler, Handler::AgentBeforeSettle(_)))
    }

    async fn run_boundary<E: Sync>(
        &self,
        event_name: &'static str,
        event: &E,
        preview: impl Fn(&[BoundaryDraft]) -> Result<BoundaryContext, ExtensionError> + Sync,
        match_handler: impl Fn(
            &Handler,
        ) -> Option<
            &(
                 dyn for<'a> Fn(&'a E, &'a BoundaryState) -> Response<'a, Option<BoundaryResult>>
                     + Send
                     + Sync
             ),
        >,
    ) -> Result<BoundaryState, ExtensionError> {
        let mut state = BoundaryState {
            entries: Vec::new(),
            continue_run: false,
            context: preview(&[])?,
        };
        for listener in self.snapshot() {
            let Some(handler) = match_handler(&listener.handler) else {
                continue;
            };
            let Some(result) =
                timed(&listener.owner, event_name, || handler(event, &state)).await?
            else {
                continue;
            };
            if let Some(entries) = result.entries {
                let context =
                    preview(&entries).map_err(|error| error.at(&listener.owner, event_name))?;
                state.entries = entries;
                state.context = context;
            }
            if let Some(continue_run) = result.continue_run {
                state.continue_run = continue_run;
            }
        }
        Ok(state)
    }

    /// Dispatch `turn_end` boundary handlers with in-memory previewing.
    /// Any invalid draft, error, or timeout fails closed.
    ///
    /// # Errors
    /// Returns the first handler error, preview validation error, or timeout.
    pub async fn turn_end(
        &self,
        event: &TurnEndEvent,
        preview: impl Fn(&[BoundaryDraft]) -> Result<BoundaryContext, ExtensionError> + Sync,
    ) -> Result<BoundaryState, ExtensionError> {
        self.run_boundary("turn_end", event, preview, |handler| match handler {
            Handler::TurnEnd(cb) => Some(cb.as_ref()),
            _ => None,
        })
        .await
    }

    /// Dispatch `agent_before_settle` boundary handlers with in-memory previewing.
    /// Any invalid draft, error, or timeout fails closed.
    ///
    /// # Errors
    /// Returns the first handler error, preview validation error, or timeout.
    pub async fn agent_before_settle(
        &self,
        event: &AgentBeforeSettleEvent,
        preview: impl Fn(&[BoundaryDraft]) -> Result<BoundaryContext, ExtensionError> + Sync,
    ) -> Result<BoundaryState, ExtensionError> {
        self.run_boundary(
            "agent_before_settle",
            event,
            preview,
            |handler| match handler {
                Handler::AgentBeforeSettle(cb) => Some(cb.as_ref()),
                _ => None,
            },
        )
        .await
    }

    /// Commands keyed by resolved invocation name.
    #[must_use]
    pub fn commands(&self) -> &[Contribution<Command>] {
        &self.registrations.commands
    }

    /// Whether a resolved slash command name is registered.
    #[must_use]
    pub fn has_command(&self, name: &str) -> bool {
        self.registrations.commands.iter().any(|c| c.name == name)
    }

    /// Invoke a registered command by its resolved invocation name under the
    /// handler timeout. Returns `Ok(false)` when no command matches.
    ///
    /// # Errors
    /// Propagates handler failures or [`ExtensionError::Timeout`] wrapped with
    /// the owning extension id.
    pub async fn invoke_command(
        &self,
        name: &str,
        args: String,
        ctx: crate::CommandContext,
    ) -> Result<bool, ExtensionError> {
        let Some(command) = self.registrations.commands.iter().find(|c| c.name == name) else {
            return Ok(false);
        };
        let handler = Arc::clone(&command.value.handler);
        timed(&command.owner, "command", move || handler(args, ctx)).await?;
        Ok(true)
    }

    /// Winning flags in load order.
    #[must_use]
    pub fn flags(&self) -> &[Contribution<Flag>] {
        &self.registrations.flags
    }

    /// Look up the resolved value of a registered extension flag.
    #[must_use]
    pub fn flag(&self, name: &str) -> Option<&FlagValue> {
        self.flag_values.get(name)
    }

    /// Resolved extension flag values keyed by flag name.
    #[must_use]
    pub const fn flag_values(&self) -> &BTreeMap<String, FlagValue> {
        &self.flag_values
    }

    /// Resolve pending CLI flags against winning registrations atomically.
    ///
    /// Repeated occurrences collapse in first-seen order with the last value
    /// winning. On any error, no flag values are modified.
    ///
    /// # Errors
    /// Returns [`FlagError::MissingValue`] for bare string flags and a single
    /// [`FlagError::Unknown`] containing all unrecognized names in first-seen
    /// order.
    pub fn resolve_flags(&mut self, pending: &[PendingFlag]) -> Result<(), Vec<FlagError>> {
        let mut collapsed: Vec<(&str, &PendingFlagValue)> = Vec::new();
        for flag in pending {
            if let Some((_, slot)) = collapsed.iter_mut().find(|(name, _)| *name == flag.name) {
                *slot = &flag.value;
            } else {
                collapsed.push((flag.name.as_str(), &flag.value));
            }
        }
        let mut resolved = Vec::new();
        let mut errors = Vec::new();
        let mut unknowns = Vec::new();
        for (name, value) in collapsed {
            let Some(declaration) = self
                .registrations
                .flags
                .iter()
                .find(|entry| entry.name == name)
            else {
                unknowns.push(name.to_owned());
                continue;
            };
            match (&declaration.value.kind, value) {
                (FlagKind::Boolean(_), PendingFlagValue::Present | PendingFlagValue::Value(_)) => {
                    resolved.push((name.to_owned(), FlagValue::Bool(true)));
                }
                (FlagKind::String(_), PendingFlagValue::Value(text)) => {
                    resolved.push((name.to_owned(), FlagValue::String(text.clone())));
                }
                (FlagKind::String(_), PendingFlagValue::Present) => {
                    errors.push(FlagError::MissingValue {
                        name: name.to_owned(),
                    });
                }
            }
        }
        if !unknowns.is_empty() {
            errors.push(FlagError::Unknown { names: unknowns });
        }
        if !errors.is_empty() {
            return Err(errors);
        }
        for (name, value) in resolved {
            self.flag_values.insert(name.clone(), value.clone());
            if let Some((_, slot)) = self.cli_flags.iter_mut().find(|(k, _)| k == &name) {
                *slot = value;
            } else {
                self.cli_flags.push((name, value));
            }
        }
        Ok(())
    }

    /// Custom message renderers by type.
    #[must_use]
    pub fn message_renderers(&self) -> &[Contribution<Renderer>] {
        &self.registrations.messages
    }

    /// Custom entry renderers by type.
    #[must_use]
    pub fn entry_renderers(&self) -> &[Contribution<Renderer>] {
        &self.registrations.entries
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::Runner;

    /// parity: EXT-EVENTS
    #[test]
    fn observer_drop_releases_queue() {
        let runner = Runner::empty();
        for capacity in [0, 1, 1024] {
            let observer = runner.observe(capacity);
            let slot = Arc::downgrade(&observer.slot);
            drop(observer);
            assert!(slot.upgrade().is_none(), "abandoned queue still allocated");
        }
    }
}
