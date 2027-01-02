//! Generation-bound extension and command contexts.
//!
//! All operations verify that the owning session generation is still live
//! before delegating to the host, returning [`ExtensionError::StaleContext`]
//! once the session has been replaced or closed.

use std::ops::Deref;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ovo_ai::provider::BoxFuture;
use ovo_ai::types::content::ImageContent;
use ovo_ai::types::model::ModelThinkingLevel;
use serde_json::Value;
use tokio::sync::watch;

use crate::{CustomMessageDraft, ExtensionError, ExtensionUi, FlagValue, NoopUi, ToolDefinition};

/// Host mode exposed to extension contexts.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Mode {
    /// Non-interactive print mode.
    #[default]
    Print,
    /// Structured JSON event stream mode.
    Json,
    /// Bidirectional line-delimited RPC mode.
    Rpc,
}

/// Public session snapshot exposed to extensions.
///
/// Explicitly omits API keys, authentication headers, and configured shell or
/// credential commands.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ContextSnapshot {
    /// Session working directory.
    pub cwd: PathBuf,
    /// Host interaction mode.
    pub mode: Mode,
    /// Active session identifier.
    pub session_id: String,
    /// Persisted session file path, when stored on disk.
    pub session_file: Option<PathBuf>,
    /// Current sanitized session display name.
    pub session_name: Option<String>,
    /// Active branch leaf entry identifier.
    pub leaf_id: Option<String>,
    /// Provider of the currently selected model.
    pub model_provider: Option<String>,
    /// Identifier of the currently selected model.
    pub model_id: Option<String>,
    /// Effective thinking level.
    pub thinking_level: ModelThinkingLevel,
    /// Whether the session has no active run, compaction, or navigation.
    pub is_idle: bool,
    /// Whether project-scoped resources are trusted.
    pub is_project_trusted: bool,
    /// Whether steering or follow-up messages are queued.
    pub has_pending_messages: bool,
    /// Current system prompt text.
    pub system_prompt: String,
    /// Active tool names.
    pub active_tools: Vec<String>,
}

/// Direct program execution request routed through the session executor.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ExecRequest {
    /// Program executable or command name.
    pub command: String,
    /// Program arguments.
    pub args: Vec<String>,
    /// Optional working directory (relative paths resolve against session cwd).
    pub cwd: Option<PathBuf>,
    /// Optional wall-clock timeout in milliseconds.
    pub timeout_ms: Option<u64>,
    /// Optional combined stdout/stderr byte limit.
    pub max_buffer: Option<usize>,
}

impl ExecRequest {
    /// Build a direct program request with no arguments or overrides.
    #[must_use]
    pub fn new(command: impl Into<String>) -> Self {
        Self {
            command: command.into(),
            args: Vec::new(),
            cwd: None,
            timeout_ms: None,
            max_buffer: None,
        }
    }
}

/// Result of a completed extension program execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecResult {
    /// Captured standard output (UTF-8 safe, capped by `max_buffer`).
    pub stdout: String,
    /// Captured standard error (UTF-8 safe, capped by `max_buffer`).
    pub stderr: String,
    /// Exit code when the process terminated normally.
    pub exit_code: Option<i32>,
    /// Whether execution was killed due to timeout, truncation, or cancellation.
    pub killed: bool,
    /// Whether combined output exceeded `max_buffer`.
    pub truncated: bool,
}

/// Options for tree navigation initiated from a slash command.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct NavigateOptions {
    /// Whether to summarize the abandoned branch.
    pub summarize: bool,
    /// Additional summarization instructions.
    pub custom_instructions: Option<String>,
    /// Replace default summarization instructions when true.
    pub replace_instructions: bool,
    /// Optional label applied to the summary or target entry.
    pub label: Option<String>,
}

/// Result of tree navigation initiated from a slash command.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NavigateResult {
    /// Whether navigation was cancelled before mutating the session.
    pub cancelled: bool,
    /// Optional text restored to the editor.
    pub editor_text: Option<String>,
}

/// Fork placement requested by a slash command.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CommandForkPosition {
    /// Move leaf to the selected user message's parent.
    #[default]
    Before,
    /// Clone the branch at the selected entry itself.
    At,
}

/// Result of a gateable session transition initiated by a slash command.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TransitionResult {
    /// Whether an extension vetoed the transition.
    pub cancelled: bool,
    /// Optional selected text returned by a fork.
    pub editor_text: Option<String>,
}

static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Monotonic liveness token shared by all contexts of one session generation.
#[derive(Clone, Debug)]
pub struct ContextGate {
    generation: u64,
    live: Arc<AtomicBool>,
    retired: Arc<watch::Sender<bool>>,
}

impl Default for ContextGate {
    fn default() -> Self {
        Self::new()
    }
}

impl ContextGate {
    /// Allocate a fresh live generation gate.
    #[must_use]
    pub fn new() -> Self {
        let (retired, _) = watch::channel(false);
        Self {
            generation: NEXT_GENERATION.fetch_add(1, Ordering::Relaxed),
            live: Arc::new(AtomicBool::new(true)),
            retired: Arc::new(retired),
        }
    }

    /// Unique generation number for this session instance.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Whether this generation is still accepting context operations.
    #[must_use]
    pub fn is_live(&self) -> bool {
        self.live.load(Ordering::Acquire)
    }

    /// Permanently invalidate all contexts bound to this generation.
    pub fn retire(&self) {
        self.live.store(false, Ordering::Release);
        self.retired.send_replace(true);
    }

    /// Fail with [`ExtensionError::StaleContext`] once retired.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] if this generation is no longer live.
    pub fn check(&self) -> Result<(), ExtensionError> {
        if self.is_live() {
            Ok(())
        } else {
            Err(ExtensionError::StaleContext)
        }
    }

    /// Receiver notified when this generation is retired.
    #[must_use]
    pub fn retired_rx(&self) -> watch::Receiver<bool> {
        self.retired.subscribe()
    }
}

/// Delivery lane for extension-originated messages.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Delivery {
    /// Interrupt after the current turn's tool calls.
    Steer,
    /// Run after the current work settles.
    FollowUp,
    /// Defer until the next real prompt run starts.
    NextTurn,
}

/// Options for [`ExtensionContext::send_message`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SendOptions {
    /// Whether to start or queue a turn for this message.
    pub trigger_turn: bool,
    /// Optional delivery mode when streaming or deferring to the next turn.
    pub deliver_as: Option<Delivery>,
}

/// Options for [`ExtensionContext::send_user_message`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SendUserOptions {
    /// Delivery mode when a run is already active.
    pub deliver_as: Option<Delivery>,
    /// Whether to dispatch extension commands and expand templates. Defaults to `false`.
    pub expand_templates: bool,
}

/// Host backing for [`ExtensionContext`].
pub trait HostContext: Send + Sync {
    /// Return a public snapshot of the live session.
    fn snapshot(&self) -> BoxFuture<'_, Result<ContextSnapshot, ExtensionError>>;

    /// Persist a `custom` entry without adding a model message.
    fn append_entry(
        &self,
        custom_type: String,
        data: Option<Value>,
    ) -> BoxFuture<'_, Result<(), ExtensionError>>;

    /// Set the session's display name.
    fn set_session_name(&self, name: String) -> BoxFuture<'_, Result<(), ExtensionError>>;

    /// Attach or clear a label on an existing entry.
    fn set_label(
        &self,
        target_id: String,
        label: Option<String>,
    ) -> BoxFuture<'_, Result<(), ExtensionError>>;

    /// Select a model. Returns `Ok(false)` when unconfigured or unauthenticated.
    fn set_model(
        &self,
        provider: String,
        model_id: String,
    ) -> BoxFuture<'_, Result<bool, ExtensionError>>;

    /// Set the effective thinking level.
    fn set_thinking_level(
        &self,
        level: ModelThinkingLevel,
    ) -> BoxFuture<'_, Result<(), ExtensionError>>;

    /// Abort the active run, compaction, or tree navigation.
    fn abort(&self) -> BoxFuture<'_, Result<(), ExtensionError>>;

    /// Run manual compaction with optional custom instructions.
    fn compact(
        &self,
        custom_instructions: Option<String>,
    ) -> BoxFuture<'_, Result<(), ExtensionError>>;

    /// Execute a program through the session's sandboxed executor.
    fn exec(&self, request: ExecRequest) -> BoxFuture<'_, Result<ExecResult, ExtensionError>>;

    /// Read a resolved extension flag value.
    fn flag(&self, name: String) -> BoxFuture<'_, Result<Option<FlagValue>, ExtensionError>>;

    /// Atomically replace the dynamic tool set contributed by `owner`.
    fn replace_tools(
        &self,
        owner: String,
        tools: Vec<ToolDefinition>,
    ) -> BoxFuture<'_, Result<(), ExtensionError>>;

    /// Replace the active tool names (unknown and hidden tools are ignored).
    fn set_active_tools(&self, names: Vec<String>) -> BoxFuture<'_, Result<(), ExtensionError>>;

    /// Return all registered tool names in registry order.
    fn all_tools(&self) -> BoxFuture<'_, Result<Vec<String>, ExtensionError>>;

    /// Deliver a custom extension message.
    fn send_message(
        &self,
        message: CustomMessageDraft,
        options: SendOptions,
    ) -> BoxFuture<'_, Result<(), ExtensionError>>;

    /// Deliver a user message through the session prompt pipeline.
    fn send_user_message(
        &self,
        text: String,
        images: Vec<ImageContent>,
        options: SendUserOptions,
    ) -> BoxFuture<'_, Result<(), ExtensionError>>;

    /// Interactive UI handle bound to this session (returns [`NoopUi`] in non-interactive modes).
    fn ui(&self) -> Arc<dyn ExtensionUi> {
        Arc::new(NoopUi)
    }
}

/// Host backing for slash-command-only actions on [`CommandContext`].
pub trait CommandHost: Send + Sync {
    /// Wait until active runs, compaction, and navigation finish.
    fn wait_for_idle(&self) -> BoxFuture<'_, Result<(), ExtensionError>>;

    /// Start a new session, optionally recording `parent_session`.
    fn new_session(
        &self,
        parent_session: Option<String>,
    ) -> BoxFuture<'_, Result<TransitionResult, ExtensionError>>;

    /// Switch to a persisted session file.
    fn switch_session(
        &self,
        path: PathBuf,
    ) -> BoxFuture<'_, Result<TransitionResult, ExtensionError>>;

    /// Fork the active session relative to `entry_id`.
    fn fork(
        &self,
        entry_id: String,
        position: CommandForkPosition,
    ) -> BoxFuture<'_, Result<TransitionResult, ExtensionError>>;

    /// Navigate the session tree to `target_id`.
    fn navigate_tree(
        &self,
        target_id: String,
        options: NavigateOptions,
    ) -> BoxFuture<'_, Result<NavigateResult, ExtensionError>>;

    /// Reload settings, resources, and extension registrations.
    fn reload(&self) -> BoxFuture<'_, Result<(), ExtensionError>>;
}

/// Generation-bound session context passed to extensions.
#[derive(Clone)]
pub struct ExtensionContext {
    gate: ContextGate,
    host: Arc<dyn HostContext>,
}

impl std::fmt::Debug for ExtensionContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtensionContext")
            .field("generation", &self.gate.generation())
            .field("live", &self.gate.is_live())
            .finish_non_exhaustive()
    }
}

impl ExtensionContext {
    /// Bind a host implementation to a session generation gate.
    #[must_use]
    pub fn new(gate: ContextGate, host: Arc<dyn HostContext>) -> Self {
        Self { gate, host }
    }

    /// Monotonic generation identifier of the owning session.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.gate.generation()
    }

    /// Whether the owning session generation is still live.
    #[must_use]
    pub fn is_live(&self) -> bool {
        self.gate.is_live()
    }

    /// Read a public snapshot of the session.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once the session is retired.
    pub async fn snapshot(&self) -> Result<ContextSnapshot, ExtensionError> {
        self.gate.check()?;
        self.host.snapshot().await
    }

    /// Persist a `custom` entry without creating a model message.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired, or [`ExtensionError::Failed`]
    /// for an empty type or persistence error.
    pub async fn append_entry(
        &self,
        custom_type: String,
        data: Option<Value>,
    ) -> Result<(), ExtensionError> {
        self.gate.check()?;
        self.host.append_entry(custom_type, data).await
    }

    /// Set the session's display name.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired, or [`ExtensionError::Failed`]
    /// if persistence fails.
    pub async fn set_session_name(&self, name: String) -> Result<(), ExtensionError> {
        self.gate.check()?;
        self.host.set_session_name(name).await
    }

    /// Attach or clear a label on an existing entry.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired, or [`ExtensionError::Failed`]
    /// if the target entry is missing or persistence fails.
    pub async fn set_label(
        &self,
        target_id: String,
        label: Option<String>,
    ) -> Result<(), ExtensionError> {
        self.gate.check()?;
        self.host.set_label(target_id, label).await
    }

    /// Select a model by provider and id.
    ///
    /// Returns `Ok(false)` when the model is unconfigured or unauthenticated.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired, or [`ExtensionError::Failed`]
    /// for unexpected selection or persistence errors.
    pub async fn set_model(
        &self,
        provider: String,
        model_id: String,
    ) -> Result<bool, ExtensionError> {
        self.gate.check()?;
        self.host.set_model(provider, model_id).await
    }

    /// Set the effective thinking level.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired, or [`ExtensionError::Failed`]
    /// if persistence fails.
    pub async fn set_thinking_level(
        &self,
        level: ModelThinkingLevel,
    ) -> Result<(), ExtensionError> {
        self.gate.check()?;
        self.host.set_thinking_level(level).await
    }

    /// Abort the active run, compaction, or tree navigation.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired.
    pub async fn abort(&self) -> Result<(), ExtensionError> {
        self.gate.check()?;
        self.host.abort().await
    }

    /// Trigger manual compaction.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired, or [`ExtensionError::Failed`]
    /// if compaction fails.
    pub async fn compact(&self, custom_instructions: Option<String>) -> Result<(), ExtensionError> {
        self.gate.check()?;
        self.host.compact(custom_instructions).await
    }

    /// Execute a program through the session executor.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired, [`ExtensionError::SandboxDenied`]
    /// when sandbox policy blocks execution, or [`ExtensionError::Failed`] for invalid or failed runs.
    pub async fn exec(&self, request: ExecRequest) -> Result<ExecResult, ExtensionError> {
        self.gate.check()?;
        self.host.exec(request).await
    }

    /// Read a resolved extension flag value from the live session runner.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once the session is retired.
    pub async fn flag(&self, name: impl Into<String>) -> Result<Option<FlagValue>, ExtensionError> {
        self.gate.check()?;
        self.host.flag(name.into()).await
    }

    /// Replace all dynamic tools contributed by `owner`.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired, or
    /// [`ExtensionError::InvalidSchema`] if any tool lacks a root object schema.
    pub async fn replace_tools(
        &self,
        owner: impl Into<String>,
        tools: Vec<ToolDefinition>,
    ) -> Result<(), ExtensionError> {
        self.gate.check()?;
        for definition in &tools {
            if definition
                .tool
                .tool()
                .parameters
                .get("type")
                .and_then(Value::as_str)
                != Some("object")
            {
                return Err(ExtensionError::InvalidSchema);
            }
        }
        self.host.replace_tools(owner.into(), tools).await
    }

    /// Replace the active tool names; unknown and hidden names are ignored.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once the session is retired.
    pub async fn set_active_tools(&self, names: Vec<String>) -> Result<(), ExtensionError> {
        self.gate.check()?;
        self.host.set_active_tools(names).await
    }

    /// Return all registered tool names in registry order.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once the session is retired.
    pub async fn all_tools(&self) -> Result<Vec<String>, ExtensionError> {
        self.gate.check()?;
        self.host.all_tools().await
    }

    /// Deliver a custom extension message.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired or [`ExtensionError::Failed`] on failure.
    pub async fn send_message(
        &self,
        message: CustomMessageDraft,
        options: SendOptions,
    ) -> Result<(), ExtensionError> {
        self.gate.check()?;
        self.host.send_message(message, options).await
    }

    /// Deliver a user message through the session prompt pipeline.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired or [`ExtensionError::Failed`] on failure.
    pub async fn send_user_message(
        &self,
        text: impl Into<String>,
        images: Vec<ImageContent>,
        options: SendUserOptions,
    ) -> Result<(), ExtensionError> {
        self.gate.check()?;
        self.host
            .send_user_message(text.into(), images, options)
            .await
    }

    /// Return the UI handle bound to this context (`NoopUi` when stale or non-interactive).
    #[must_use]
    pub fn ui(&self) -> Arc<dyn ExtensionUi> {
        if !self.gate.is_live() {
            return Arc::new(NoopUi);
        }
        self.host.ui()
    }

    /// Whether an interactive UI is available on this context.
    #[must_use]
    pub fn has_ui(&self) -> bool {
        self.gate.is_live() && self.host.ui().has_ui()
    }
}

/// Generation-bound context passed to extension slash command handlers.
#[derive(Clone)]
pub struct CommandContext {
    base: ExtensionContext,
    host: Arc<dyn CommandHost>,
}

impl std::fmt::Debug for CommandContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommandContext")
            .field("generation", &self.base.gate.generation())
            .field("live", &self.base.gate.is_live())
            .finish_non_exhaustive()
    }
}

impl Deref for CommandContext {
    type Target = ExtensionContext;

    fn deref(&self) -> &Self::Target {
        &self.base
    }
}

impl CommandContext {
    /// Wrap an [`ExtensionContext`] with slash-command runtime actions.
    #[must_use]
    pub fn new(base: ExtensionContext, host: Arc<dyn CommandHost>) -> Self {
        Self { base, host }
    }

    /// Wait until active runs, compaction, and navigation finish.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired.
    pub async fn wait_for_idle(&self) -> Result<(), ExtensionError> {
        self.base.gate.check()?;
        self.host.wait_for_idle().await
    }

    /// Start a new session, optionally recording `parent_session`.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired, [`ExtensionError::Unsupported`]
    /// when no runtime owns the session, or [`ExtensionError::Failed`] on failure.
    pub async fn new_session(
        &self,
        parent_session: Option<String>,
    ) -> Result<TransitionResult, ExtensionError> {
        self.base.gate.check()?;
        self.host.new_session(parent_session).await
    }

    /// Switch to a persisted session file.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired, [`ExtensionError::Unsupported`]
    /// when no runtime owns the session, or [`ExtensionError::Failed`] on failure.
    pub async fn switch_session(&self, path: PathBuf) -> Result<TransitionResult, ExtensionError> {
        self.base.gate.check()?;
        self.host.switch_session(path).await
    }

    /// Fork the active session relative to `entry_id`.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired, [`ExtensionError::Unsupported`]
    /// when no runtime owns the session, or [`ExtensionError::Failed`] on failure.
    pub async fn fork(
        &self,
        entry_id: String,
        position: CommandForkPosition,
    ) -> Result<TransitionResult, ExtensionError> {
        self.base.gate.check()?;
        self.host.fork(entry_id, position).await
    }

    /// Navigate the session tree to `target_id`.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired, or [`ExtensionError::Failed`]
    /// on failure.
    pub async fn navigate_tree(
        &self,
        target_id: String,
        options: NavigateOptions,
    ) -> Result<NavigateResult, ExtensionError> {
        self.base.gate.check()?;
        self.host.navigate_tree(target_id, options).await
    }

    /// Reload settings, resources, and extension registrations.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired, or [`ExtensionError::Failed`]
    /// on failure.
    pub async fn reload(&self) -> Result<(), ExtensionError> {
        self.base.gate.check()?;
        self.host.reload().await
    }
}
