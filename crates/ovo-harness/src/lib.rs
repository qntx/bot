//! Print-mode coding-agent session harness.
//!
//! `ovo-harness` combines `ovo-agent`, `ovo-session`, `ovo-tools`, and
//! `ovo-ai` into the session runtime used by non-interactive coding-agent
//! front ends. It ports the print-mode-relevant parts of pi's
//! `core/sdk.ts` and `core/agent-session.ts`: structured system-prompt
//! sections, custom session-message conversion, built-in tool selection,
//! model selection, append-only session persistence, automatic retry, and
//! context compaction.
//!
//! The runtime compacts automatically when projected context crosses the
//! model's threshold, and once compacts and retries after context-overflow
//! or recoverable truncated responses. Embedders can also drive manual
//! compaction through [`AgentSession::compact`]. [`AgentSession::navigate_tree`]
//! ports tree navigation with optional branch summaries, and session names
//! plus the fork-message list mirror the upstream session runtime. The
//! branch-summary preparation and generation functions in [`compaction`] are
//! library building blocks used by that navigation.

#![forbid(unsafe_code)]

#[cfg(test)]
use proptest as _;

pub mod agent_session;
pub mod compaction;
pub mod convert;
pub mod credentials;
pub mod diagnostics;
pub mod export;
pub mod model;
pub mod providers;
pub mod resources;
pub mod runtime;
pub mod system_prompt;
pub mod tools;
pub mod writer;

pub use agent_session::events::SessionEvent;
pub use agent_session::{
    AgentSession, AgentSessionOptions, BashExecutionOptions, CacheMiss, CacheWaste,
    CacheWasteError, ClearedQueues, CompactError, CompactionRun, ContextUsage, CreateError,
    ForkMessage, NavigateTreeError, NavigateTreeOptions, NavigationRun, PromptError, PromptOptions,
    PromptOutcome, PromptRun, QueueOutcome, ReloadError, SessionEvents, SessionStats,
    StreamingBehavior, TokenTotals, TreeNavigation,
};
pub use ovo_ext::{InputSource, Mode};
pub use runtime::{
    AgentSessionRuntime, CreatedSession, FactoryError, ForkPosition, RebindSession, RuntimeError,
    SessionFactory, SessionRequest, TransitionOutcome,
};
pub use writer::WriteError;
