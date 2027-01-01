// Ported from earendil-works/pi packages/agent/src/types.ts (MIT).
//! Loop configuration and extension hooks.

use std::fmt;
use std::sync::Arc;

use futures::future::BoxFuture;
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::stream::AssistantStream;
use ovo_ai::transcript::TranscriptContext;
use ovo_ai::types::content::{ToolCall, UserContentBlock};
use ovo_ai::types::message::{AssistantMessage, Message, ToolResultMessage};
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use ovo_ai::types::usage::Usage;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::message::AgentMessage;
use crate::tool::{AgentTool, AgentToolResult, ToolExecutionMode};

/// A failure that ends one run before the provider stream starts.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct RunFailure(pub String);

/// Provider stream factory used by the loop.
pub trait StreamFn: Send + Sync {
    /// Start streaming one assistant response.
    ///
    /// # Errors
    /// Returns the failure that ends the run before the stream starts.
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> Result<AssistantStream, RunFailure>;
}

impl<F> StreamFn for F
where
    F: Fn(&Model, TranscriptContext, SimpleStreamOptions) -> Result<AssistantStream, RunFailure>
        + Send
        + Sync,
{
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> Result<AssistantStream, RunFailure> {
        self(model, context, options)
    }
}

/// Extension hooks for the agent loop. Every method defaults to upstream's
/// behaviour when the hook is not configured.
pub trait AgentHooks: Send + Sync {
    /// Convert agent messages to the model-facing transcript.
    fn convert_to_llm<'a>(&'a self, messages: &'a [AgentMessage]) -> BoxFuture<'a, Vec<Message>> {
        Box::pin(async move { messages.iter().filter_map(AgentMessage::to_llm).collect() })
    }

    /// Optionally replace the context before conversion. `Ok(None)` means not configured.
    fn transform_context<'a>(
        &'a self,
        _messages: &'a [AgentMessage],
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Option<Vec<AgentMessage>>, RunFailure>> {
        Box::pin(async { Ok(None) })
    }

    /// Normalize an incoming message at delivery, before its start event and finalizer.
    fn prepare_delivery(&self, message: AgentMessage) -> AgentMessage {
        message
    }

    /// Return the unstarted suffix of the most recently claimed batch on failure.
    fn restore_undelivered(&self, _messages: Vec<AgentMessage>) {}

    /// Optionally rewrite a completed message before `message_end` is emitted.
    fn finalize_message<'a>(
        &'a self,
        _message: &'a AgentMessage,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Option<AgentMessage>, RunFailure>> {
        Box::pin(async { Ok(None) })
    }

    /// Resolve a provider API key. `None` and empty strings fall back to the configured key.
    fn get_api_key<'a>(&'a self, _provider: &'a str) -> BoxFuture<'a, Option<String>> {
        Box::pin(async { None })
    }

    /// Drain steering messages for the next interruption point.
    fn get_steering_messages(&self) -> BoxFuture<'_, Vec<AgentMessage>> {
        Box::pin(async { Vec::new() })
    }

    /// Drain follow-up messages when the run would otherwise finish.
    fn get_follow_up_messages(&self) -> BoxFuture<'_, Vec<AgentMessage>> {
        Box::pin(async { Vec::new() })
    }

    /// Inspect or block one tool call before execution.
    fn before_tool_call<'a>(
        &'a self,
        _ctx: BeforeToolCallContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<BeforeToolCallResult>> {
        Box::pin(async { None })
    }

    /// Rewrite one settled tool result.
    fn after_tool_call<'a>(
        &'a self,
        _ctx: AfterToolCallContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<AfterToolCallResult>> {
        Box::pin(async { None })
    }

    /// Decide whether a turn continues despite otherwise terminating conditions.
    fn finish_turn<'a>(
        &'a self,
        _turn: AgentTurnContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<AgentTurnDecision>> {
        Box::pin(async { None })
    }

    /// Replace the context, model, or thinking level before a model request.
    fn prepare_request<'a>(
        &'a self,
        _request: PrepareRequestContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<AgentRequestUpdate>> {
        Box::pin(async { None })
    }

    /// Inject a next-turn update after a completed turn.
    fn prepare_next_turn<'a>(
        &'a self,
        _turn: AgentTurnContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Option<AgentLoopTurnUpdate>, RunFailure>> {
        Box::pin(async { Ok(None) })
    }
}

/// Hook collection with every hook absent.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoHooks;

impl AgentHooks for NoHooks {}

/// Context passed to `before_tool_call`.
#[non_exhaustive]
pub struct BeforeToolCallContext<'a> {
    /// Assistant message containing the call.
    pub assistant_message: &'a AssistantMessage,
    /// Raw tool-call block, before `prepare_arguments`.
    pub tool_call: &'a ToolCall,
    /// Validated arguments. Mutations reach execute without revalidation.
    pub args: &'a mut Value,
    /// Current agent context.
    pub context: &'a AgentContext,
}

/// Context passed to `after_tool_call`.
#[non_exhaustive]
pub struct AfterToolCallContext<'a> {
    /// Assistant message containing the call.
    pub assistant_message: &'a AssistantMessage,
    /// Raw tool-call block.
    pub tool_call: &'a ToolCall,
    /// Validated and possibly mutated arguments.
    pub args: &'a Value,
    /// Settled tool result.
    pub result: &'a AgentToolResult,
    /// Whether the result is currently an error.
    pub is_error: bool,
    /// Current agent context.
    pub context: &'a AgentContext,
}

/// Completed-turn context passed to turn hooks.
#[non_exhaustive]
pub struct AgentTurnContext<'a> {
    /// Assistant message that ended the turn.
    pub message: &'a AssistantMessage,
    /// Tool results produced by the turn.
    pub tool_results: &'a [ToolResultMessage],
    /// Context used by the turn.
    pub context: &'a AgentContext,
    /// Messages produced by the current run so far.
    pub new_messages: &'a [AgentMessage],
}

/// Request-preparation hook input.
#[non_exhaustive]
pub struct PrepareRequestContext<'a> {
    /// Current context.
    pub context: &'a AgentContext,
    /// Current model.
    pub model: &'a Model,
    /// Effective thinking level (`Off` when reasoning is unset).
    pub thinking_level: ModelThinkingLevel,
}

impl fmt::Debug for BeforeToolCallContext<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BeforeToolCallContext")
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for AfterToolCallContext<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AfterToolCallContext")
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for AgentTurnContext<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AgentTurnContext")
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for PrepareRequestContext<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PrepareRequestContext")
            .finish_non_exhaustive()
    }
}

/// Result of the before-tool hook.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct BeforeToolCallResult {
    /// Block execution and turn the result into `Tool execution was blocked` or `reason`.
    pub block: bool,
    /// Optional block reason.
    pub reason: Option<String>,
    /// Stop the run after this tool batch.
    pub terminate: bool,
}

impl BeforeToolCallResult {
    /// Construct an empty result.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

fn deserialize_some<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

/// Result rewrite returned by the after-tool hook.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(rename_all = "camelCase", default)]
#[non_exhaustive]
pub struct AfterToolCallResult {
    /// Replacement content.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Vec<UserContentBlock>>,
    /// Replacement details.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    pub details: Option<Value>,
    /// Replacement structured content.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    pub structured_content: Option<Value>,
    /// Replacement error flag.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
    /// Replacement usage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// Replacement terminate hint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub terminate: Option<bool>,
}

impl AfterToolCallResult {
    /// Construct an empty result.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Whether a turn should continue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AgentTurnDecision {
    /// Continue the run.
    Continue,
    /// End the run.
    End,
}

/// Context/model update before one request.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct AgentRequestUpdate {
    /// Replacement context.
    pub context: Option<AgentContext>,
    /// Replacement model.
    pub model: Option<Model>,
    /// Replacement thinking level.
    pub thinking_level: Option<ModelThinkingLevel>,
}

impl AgentRequestUpdate {
    /// Construct an empty update.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Injected next-turn update.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct AgentLoopTurnUpdate {
    /// Replacement context.
    pub context: Option<AgentContext>,
    /// Messages appended to the context.
    pub messages: Vec<AgentMessage>,
    /// Replacement model.
    pub model: Option<Model>,
    /// Replacement thinking level.
    pub thinking_level: Option<ModelThinkingLevel>,
}

impl AgentLoopTurnUpdate {
    /// Construct an empty update.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Agent transcript and executable tool loadout.
#[derive(Clone)]
#[non_exhaustive]
pub struct AgentContext {
    /// Transcript messages.
    pub messages: Vec<AgentMessage>,
    /// Executable tools.
    pub tools: Vec<Arc<dyn AgentTool>>,
}

impl AgentContext {
    /// Construct a context.
    #[must_use]
    pub fn new(messages: Vec<AgentMessage>, tools: Vec<Arc<dyn AgentTool>>) -> Self {
        Self { messages, tools }
    }
}

impl fmt::Debug for AgentContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AgentContext")
            .field("messages", &self.messages)
            .field(
                "tools",
                &self
                    .tools
                    .iter()
                    .map(|tool| tool.tool().name.as_str())
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

/// Configuration shared by loop entry points.
#[derive(Clone)]
#[non_exhaustive]
pub struct AgentLoopConfig {
    /// Model used for assistant responses.
    pub model: Model,
    /// Options passed to every request. `reasoning` is the thinking level;
    /// api key, identity, and signal are overwritten per request.
    pub stream_options: SimpleStreamOptions,
    /// Tool execution strategy.
    pub tool_execution: ToolExecutionMode,
    /// Hook collection.
    pub hooks: Arc<dyn AgentHooks>,
}

impl AgentLoopConfig {
    /// Construct a config with empty stream options, parallel execution, and no hooks.
    #[must_use]
    pub fn new(model: Model) -> Self {
        Self {
            model,
            stream_options: SimpleStreamOptions::default(),
            tool_execution: ToolExecutionMode::Parallel,
            hooks: Arc::new(NoHooks),
        }
    }
}

impl fmt::Debug for AgentLoopConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AgentLoopConfig")
            .field("model", &self.model)
            .field("stream_options", &self.stream_options)
            .field("tool_execution", &self.tool_execution)
            .finish_non_exhaustive()
    }
}

/// Queue draining mode.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[non_exhaustive]
pub enum QueueMode {
    /// Drain all queued messages at once.
    #[serde(rename = "all")]
    All,
    /// Drain one message at a time.
    #[default]
    #[serde(rename = "one-at-a-time")]
    OneAtATime,
}
