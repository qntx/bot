//! In-process extensions for Rust hosts. See [Runner] for loading.

use ovo_ai::provider::BoxFuture;

mod context;
mod registrar;
mod runner;
mod tools;
mod ui;

pub use context::{
    CommandContext, CommandForkPosition, CommandHost, ContextGate, ContextSnapshot, Delivery,
    ExecRequest, ExecResult, ExtensionContext, HostContext, Mode, NavigateOptions, NavigateResult,
    SendOptions, SendUserOptions, TransitionResult,
};
pub use registrar::{
    Command, CommandHandler, Contribution, Flag, FlagError, FlagKind, FlagValue, PendingFlag,
    PendingFlagValue, Registrar, Renderer, View,
};
pub use runner::{
    AgentBeforeSettleEvent, BashDecision, BashOperations, BeforeAgentStartEvent,
    BeforeAgentStartResult, BeforeForkDecision, BoundaryContext, BoundaryDraft, BoundaryOutcome,
    BoundaryResult, BoundaryState, Bus, CompactDecision, CompactGateReason, CompactOverride,
    CustomMessageDraft, ExtensionEvent, ForkGatePosition, Handler, InputAction, InputEvent,
    InputSource, ObserveItem, ObservedEvent, Observer, ProjectTrustEvent, PromptEdits,
    ResourcesDiscoverEvent, ResourcesDiscoverReason, ResourcesDiscovery, Runner, RunnerBinding,
    SessionBeforeCompactEvent, SessionBeforeForkEvent, SessionBeforeSwitchEvent,
    SessionBeforeTreeEvent, SessionShutdownEvent, SessionShutdownReason, SessionStartEvent,
    SessionStartReason, ShellDispatch, ShellOutput, Subscription, SwitchReason, TransitionGate,
    TreeDecision, TreeSummaryOverride, TrustDecision, TurnEndEvent, UserBashEvent,
};
pub use tools::{
    ExecuteToolOptions, ExtensionTool, ExtensionToolContext, LoadoutTool, LoadoutUpdate,
    NestedToolHost, PrepareLoadoutFn, ToolAnnotations, ToolCallDecision, ToolCallEvent,
    ToolDefinition, ToolExposure, ToolNamespace, ToolResultEdit, ToolResultEvent,
    ToolUpdateCallback,
};
pub use ui::{
    ConfirmRequest, DialogAnswer, EditorRequest, ExtensionUi, InputRequest, NoopUi, NotifyKind,
    PromptDepthUi, SelectRequest, TrustUi, UiPromptKind, WidgetPlacement,
};

/// A statically linked factory. Start background work only on session start.
pub trait Extension: Send + Sync {
    /// Stable, public owner identifier for contributions and diagnostics.
    fn id(&self) -> &str;

    /// Load phase and collision policy.
    fn kind(&self) -> ExtensionKind {
        ExtensionKind::Linked
    }

    /// Stage contributions. Returning an error discards the whole batch.
    fn register<'a>(&'a self, r: &'a mut Registrar) -> BoxFuture<'a, Result<(), ExtensionError>>;
}

/// Source of an extension.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExtensionKind {
    /// Explicitly linked by the host.
    Linked,
    /// Built-in loaded after linked factories.
    Builtin,
    /// Built-in that yields its entire registration on a name conflict.
    Replaceable,
}

/// Failures contain public metadata only, never operation arguments.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ExtensionError {
    /// The factory or handler could not complete.
    #[error("extension failed")]
    Failed,
    /// Commands need a nonempty invocation name.
    #[error("command name cannot be empty")]
    EmptyCommand,
    /// Tool arguments must be objects.
    #[error("tool parameters require an object schema")]
    InvalidSchema,
    /// A replaceable built-in lost a tool, command or flag name.
    #[error("built-in displaced by another extension")]
    Replaced,
    /// Another extension already registered this tool.
    #[error("tool {name} already belongs to {winner}")]
    ToolConflict {
        /// Tool name.
        name: String,
        /// First owner in load order.
        winner: String,
    },
    /// The host cancelled input before dispatch completed.
    #[error("input cancelled")]
    Cancelled,
    /// The handler declined the operation.
    #[error("operation vetoed")]
    Veto,
    /// A rewrite attempted to change a message's role.
    #[error("message role cannot be changed")]
    RoleChange,
    /// The handler did not finish before the host deadline.
    #[error("handler timed out")]
    Timeout,
    /// The extension context belongs to a retired session generation.
    #[error("extension context belongs to a retired session")]
    StaleContext,
    /// The session sandbox refused or could not enforce execution.
    #[error("extension command execution denied by session sandbox")]
    SandboxDenied,
    /// The requested action is unavailable in this context.
    #[error("operation unsupported in this context")]
    Unsupported,
    /// The runner adds the owner and operation to the failure.
    #[error("{owner} ({event}): {source}")]
    At {
        /// Extension identifier.
        owner: String,
        /// Registration phase or event type.
        event: &'static str,
        /// Cause.
        source: Box<Self>,
    },
}

impl ExtensionError {
    fn at(self, owner: &str, event: &'static str) -> Self {
        Self::At {
            owner: owner.into(),
            event,
            source: Box::new(self),
        }
    }
}
