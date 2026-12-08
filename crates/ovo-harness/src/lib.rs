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
//! compaction through [`SessionRuntime::compact`]. The branch-summary
//! preparation and generation functions in [`compaction`] are library
//! building blocks; this print-mode runtime has no branch-navigation caller
//! for them.

#![forbid(unsafe_code)]

#[cfg(test)]
use proptest as _;

pub mod compaction;
pub mod convert;
pub mod credentials;
pub mod diagnostics;
pub mod model;
pub mod providers;
pub mod resources;
pub mod runtime;
pub mod system_prompt;
pub mod tools;
pub mod writer;

pub use runtime::events::SessionEvent;
pub use runtime::{
    CompactError, CompactionRun, CreateError, PromptError, PromptRun, RuntimeOptions,
    SessionRuntime,
};
pub use writer::WriteError;
