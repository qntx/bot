//! Print-mode coding-agent session harness.
//!
//! `ovo-harness` combines `ovo-agent`, `ovo-session`, `ovo-tools`, and
//! `ovo-ai` into the session runtime used by non-interactive coding-agent
//! front ends. It ports the print-mode-relevant parts of pi's
//! `core/sdk.ts` and `core/agent-session.ts`: structured system-prompt
//! sections, custom session-message conversion, built-in tool selection,
//! model selection, append-only session persistence, and automatic retry.

#![forbid(unsafe_code)]

#[cfg(test)]
use proptest as _;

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
pub use runtime::{CreateError, PromptError, PromptRun, RuntimeOptions, SessionRuntime};
pub use writer::WriteError;
