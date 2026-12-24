//! `ovo-agent` is the Rust port of pi's agent core: a tool-calling agent
//! loop plus the stateful `Agent` lifecycle wrapper.
//!
//! The loop emits the upstream event sequence verbatim. Cancellation is
//! structured: dropping [`AgentEventStream`] cancels the run token and drops
//! the in-flight model stream and tool streams.
//!
//! # Features
//!
//! - `runtime` (default) — the agent loop, the `Agent` lifecycle, events and
//!   tools. Without it only the transcript message types
//!   ([`AgentMessage`], [`CustomMessage`]) remain, with no async runtime in
//!   the dependency tree.

#![forbid(unsafe_code)]

#[cfg(test)]
use proptest as _;
#[cfg(test)]
use tokio as _;

#[cfg(feature = "runtime")]
mod agent;
#[cfg(feature = "runtime")]
mod agent_loop;
#[cfg(feature = "runtime")]
mod config;
#[cfg(feature = "runtime")]
mod event;
mod message;
#[cfg(feature = "runtime")]
mod queue;
#[cfg(feature = "runtime")]
mod subscribe;
#[cfg(feature = "runtime")]
mod tool;
#[cfg(feature = "runtime")]
mod tool_exec;

#[cfg(feature = "runtime")]
pub use agent::{
    Agent, AgentContinueError, AgentInitialState, AgentListener, AgentOptions, AgentState, Lagged,
    PromptError, ResetError, RunHandle, Spawn, Subscription,
};
#[cfg(feature = "runtime")]
pub use agent_loop::{AgentEventStream, ContinueError, agent_loop, agent_loop_continue};
#[cfg(feature = "runtime")]
pub use config::{
    AfterToolCallContext, AfterToolCallResult, AgentContext, AgentHooks, AgentLoopConfig,
    AgentLoopTurnUpdate, AgentRequestUpdate, AgentTurnContext, AgentTurnDecision,
    BeforeToolCallContext, BeforeToolCallResult, NoHooks, PrepareRequestContext, QueueMode,
    RunFailure, StreamFn,
};
#[cfg(feature = "runtime")]
pub use event::AgentEvent;
pub use message::{AgentMessage, CustomMessage, CustomMessageError};
#[cfg(feature = "runtime")]
pub use tool::{
    AgentTool, AgentToolResult, ToolCallRequest, ToolError, ToolExecutionMode, ToolRun,
    ToolRunEvent,
};
#[cfg(feature = "runtime")]
pub use tool_exec::{AgentToolCallOutcome, RunToolCallOptions, run_tool_call};
