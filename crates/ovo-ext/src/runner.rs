use std::collections::VecDeque;
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ovo_agent::AgentTool;
use ovo_ai::provider::BoxFuture;
use ovo_session::SessionHeader;
use serde_json::Value;
use tokio::sync::{Notify, watch};
use tokio::time::{self, Instant};

use crate::registrar::Registrations;
use crate::{
    Command, Contribution, Extension, ExtensionError, ExtensionKind, Flag, Registrar, Renderer,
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
#[derive(Clone, Debug, PartialEq)]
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
#[derive(Clone, Debug, PartialEq)]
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
#[derive(Clone, Debug, PartialEq)]
pub struct TreeSummaryOverride {
    /// Replacement summary text.
    pub summary: String,
    /// Optional opaque details stored on the entry.
    pub details: Option<Value>,
}

/// Outcome returned by a `session_before_tree` handler.
#[derive(Clone, Debug, PartialEq)]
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
        self.notify.notify_one();
        true
    }

    fn close(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.closed = true;
        self.notify.notify_one();
    }
}

/// Bounded coalescing observer returned by [`Runner::observe`].
pub struct Observer {
    slot: Arc<ObserverSlot>,
    lag_emitted: bool,
}

impl fmt::Debug for Observer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Observer")
            .field("lag_emitted", &self.lag_emitted)
            .finish_non_exhaustive()
    }
}

impl Observer {
    /// Wait for the next observed item. Returns `None` after lag EOF or runner drop.
    pub async fn next(&mut self) -> Option<ObserveItem> {
        if self.lag_emitted {
            return None;
        }
        loop {
            let notified = self.slot.notify.notified();
            {
                let mut state = self
                    .slot
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if state.lagged {
                    self.lag_emitted = true;
                    return Some(ObserveItem::Lagged);
                }
                if let Some(event) = state.queue.pop_front() {
                    return Some(ObserveItem::Event(event));
                }
                if state.closed {
                    return None;
                }
            }
            notified.await;
        }
    }
}

/// A host notification, an input rewrite or a runner-local message.
#[derive(Debug)]
pub enum ExtensionEvent {
    /// Registration is complete and background work may begin.
    SessionStart(SessionStartEvent),
    /// Text to transform or veto.
    Input(String),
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
type BusHandler = dyn Fn(&Value) -> Response<'_, ()> + Send + Sync;

/// Callbacks are awaited sequentially. They must yield cooperatively.
pub enum Handler {
    /// Start session work with a scoped bus publisher.
    SessionStart(Box<StartHandler>),
    /// Clean up session resources before teardown or exit.
    SessionShutdown(Box<ShutdownHandler>),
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
    /// Return the next input text or an error, including [`ExtensionError::Veto`].
    Input(Box<dyn Fn(String) -> Response<'static, String> + Send + Sync>),
    /// Receive messages only on this channel.
    Bus(String, Box<BusHandler>),
}

impl fmt::Debug for Handler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::SessionStart(_) => "SessionStart",
            Self::SessionShutdown(_) => "SessionShutdown",
            Self::ResourcesDiscover(_) => "ResourcesDiscover",
            Self::SessionBeforeSwitch(_) => "SessionBeforeSwitch",
            Self::SessionBeforeFork(_) => "SessionBeforeFork",
            Self::SessionBeforeCompact(_) => "SessionBeforeCompact",
            Self::SessionBeforeTree(_) => "SessionBeforeTree",
            Self::Input(_) => "Input",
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
    handler: Handler,
    active: Subscription,
}

impl Listener {
    pub(super) fn new(owner: String, handler: Handler) -> (Self, Subscription) {
        let active = Subscription(Arc::new(AtomicBool::new(true)));
        (
            Self {
                owner,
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

impl Bus<'_> {
    /// Await subscribed callbacks in order, isolating notification failures.
    pub async fn emit(self, channel: &str, payload: Value) {
        self.0.emit(channel, &payload).await;
    }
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

/// One session's committed extension registrations.
pub struct Runner {
    registrations: Registrations,
    diagnostics: Vec<ExtensionError>,
    errors: watch::Sender<Option<ExtensionError>>,
    observers: Mutex<Vec<Arc<ObserverSlot>>>,
}

impl Drop for Runner {
    fn drop(&mut self) {
        let observers = self
            .observers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for slot in observers.iter() {
            slot.close();
        }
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
            registrations: Registrations::default(),
            diagnostics: Vec::new(),
            errors: watch::Sender::new(None),
            observers: Mutex::new(Vec::new()),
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
        for item in items {
            if item.kind() != ExtensionKind::Linked && disabled.contains(&item.id()) {
                continue;
            }
            let mut r = Registrar::new(item.id(), item.kind());
            match item.register(&mut r).await {
                Ok(()) => staged.push(r),
                Err(error) => diagnostics.push(error.at(&r.owner, "register")),
            }
        }
        Self {
            registrations: Registrations::resolve(staged, &mut diagnostics),
            diagnostics,
            errors: watch::Sender::new(None),
            observers: Mutex::new(Vec::new()),
        }
    }

    /// Subscribe a bounded observer. Capacity 0 is clamped to 1.
    /// Lagging observers are individually detached after yielding
    /// [`ObserveItem::Lagged`] and then EOF (`None`).
    #[must_use]
    pub fn observe(&self, capacity: usize) -> Observer {
        let slot = ObserverSlot::new(capacity.max(1));
        self.observers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(Arc::clone(&slot));
        Observer {
            slot,
            lag_emitted: false,
        }
    }

    /// Deliver one notification to active observers, coalescing adjacent
    /// progress events and detaching only observers that exceed capacity.
    pub fn publish_observed(&self, event: ObservedEvent) {
        let mut observers = self
            .observers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        observers.retain(|slot| slot.push(event.clone()));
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
        self.publish_observed(ObservedEvent::SessionStart(event.reason));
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
    pub async fn emit_session_shutdown(&self, event: &SessionShutdownEvent) {
        self.publish_observed(ObservedEvent::SessionShutdown(event.reason));
        for listener in self.snapshot() {
            if let Handler::SessionShutdown(shutdown) = &listener.handler
                && let Err(error) =
                    timed(&listener.owner, "session_shutdown", || shutdown(event)).await
            {
                self.errors.send_replace(Some(error));
            }
        }
    }

    /// Dispatch `resources_discover` and accumulate contributed paths in order.
    /// Notification errors are isolated into [`Self::notification_errors`].
    pub async fn discover_resources(&self, event: &ResourcesDiscoverEvent) -> ResourcesDiscovery {
        self.publish_observed(ObservedEvent::ResourcesDiscover(event.reason));
        let mut combined = ResourcesDiscovery::default();
        for listener in self.snapshot() {
            if let Handler::ResourcesDiscover(discover) = &listener.handler {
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
            if let Handler::SessionBeforeFork(gate) = &listener.handler {
                match timed(&listener.owner, "session_before_fork", || gate(event)).await? {
                    BeforeForkDecision::Cancel => return Ok(BeforeForkDecision::Cancel),
                    BeforeForkDecision::Allow {
                        skip_conversation_restore: skip,
                    } => skip_conversation_restore |= skip,
                }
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
            if let Handler::SessionBeforeCompact(gate) = &listener.handler {
                match timed(&listener.owner, "session_before_compact", || gate(event)).await? {
                    CompactDecision::Continue => {}
                    decision => return Ok(decision),
                }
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
            if let Handler::SessionBeforeTree(gate) = &listener.handler {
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
                        if next_custom.is_some() {
                            custom_instructions = next_custom;
                        }
                        if next_replace.is_some() {
                            replace_instructions = next_replace;
                        }
                        if next_label.is_some() {
                            label = next_label;
                        }
                    }
                }
            }
        }
        Ok(TreeDecision::Continue {
            custom_instructions,
            replace_instructions,
            label,
        })
    }

    async fn rewrite(&self, mut text: String) -> Result<ExtensionEvent, ExtensionError> {
        for listener in self.snapshot() {
            if let Handler::Input(rewrite) = &listener.handler {
                text = timed(&listener.owner, "input", || rewrite(text)).await?;
            }
        }
        Ok(ExtensionEvent::Input(text))
    }

    /// Dispatch a snapshot in load and registration order with 30 seconds
    /// per handler. Notification errors go to [`Self::notification_errors`].
    ///
    /// # Errors
    /// Input vetoes, failures and timeouts reject the operation immediately.
    pub async fn dispatch(&self, event: ExtensionEvent) -> Result<ExtensionEvent, ExtensionError> {
        match event {
            ExtensionEvent::Input(text) => return self.rewrite(text).await,
            ExtensionEvent::SessionStart(ref start) => self.emit_session_start(start).await,
            ExtensionEvent::Bus(ref channel, ref value) => self.emit(channel, value).await,
        }
        Ok(event)
    }

    /// Registration failures and conflict warnings.
    #[must_use]
    pub fn diagnostics(&self) -> &[ExtensionError] {
        &self.diagnostics
    }

    /// Winning tools in load order.
    #[must_use]
    pub fn tools(&self) -> &[Contribution<Arc<dyn AgentTool>>] {
        &self.registrations.tools
    }

    /// Commands keyed by resolved invocation name.
    #[must_use]
    pub fn commands(&self) -> &[Contribution<Command>] {
        &self.registrations.commands
    }

    /// Winning flags in load order.
    #[must_use]
    pub fn flags(&self) -> &[Contribution<Flag>] {
        &self.registrations.flags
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
