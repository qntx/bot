//! `ovo-agent` is the Rust port of pi's agent core: a tool-calling agent
//! loop plus the stateful `Agent` lifecycle wrapper.
//!
//! The loop emits the upstream event sequence verbatim. Cancellation is
//! structured: dropping [`AgentEventStream`] cancels the run token and drops
//! the in-flight model stream and tool streams.

#![forbid(unsafe_code)]

#[cfg(test)]
use proptest as _;
#[cfg(test)]
use tokio as _;

mod agent;
mod agent_loop;
mod config;
mod event;
mod message;
mod queue;
mod subscribe;
mod tool;
mod tool_exec;

pub use agent::{
    Agent, AgentContinueError, AgentInitialState, AgentOptions, AgentState, Lagged, PromptError,
    ResetError, RunHandle, Spawn, Subscription,
};
pub use agent_loop::{AgentEventStream, ContinueError, agent_loop, agent_loop_continue};
pub use config::{
    AfterToolCallContext, AfterToolCallResult, AgentContext, AgentHooks, AgentLoopConfig,
    AgentLoopTurnUpdate, AgentRequestUpdate, AgentTurnContext, AgentTurnDecision,
    BeforeToolCallContext, BeforeToolCallResult, NoHooks, PrepareRequestContext, QueueMode,
    StreamFn,
};
pub use event::AgentEvent;
pub use message::{AgentMessage, CustomMessage, CustomMessageError};
pub use tool::{
    AgentTool, AgentToolResult, ToolCallRequest, ToolError, ToolExecutionMode, ToolRun,
    ToolRunEvent,
};
pub use tool_exec::{AgentToolCallOutcome, RunToolCallOptions, run_tool_call};
