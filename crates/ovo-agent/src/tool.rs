// Ported from earendil-works/pi packages/agent/src/types.ts (MIT).
//! Executable agent tools and their streaming results.

use futures::stream::BoxStream;
use ovo_ai::types::content::UserContentBlock;
use ovo_ai::types::tool::Tool;
use ovo_ai::types::usage::Usage;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

/// A tool the agent can execute.
pub trait AgentTool: Send + Sync + 'static {
    /// The model-facing declaration (name, description, parameters).
    fn tool(&self) -> &Tool;
    /// Human-readable label for UI display.
    fn label(&self) -> &str;
    /// Per-tool execution-mode override; one sequential tool makes a batch sequential.
    fn execution_mode(&self) -> Option<ToolExecutionMode> {
        None
    }
    /// JSON Schema of `structured_content` in successful results (upstream
    /// `AgentTool.outputSchema`), for programmatic callers such as codemode;
    /// a tool that declares it should always set `structured_content`.
    ///
    /// It is not part of the model-facing declaration: upstream's
    /// `toToolDeclaration` drops it and [`AgentTool::tool`] has no place for
    /// it, so no transcript system message or provider request carries it.
    fn output_schema(&self) -> Option<&Map<String, Value>> {
        None
    }
    /// Upstream `prepareArguments`: shim applied to raw arguments before validation.
    fn prepare_arguments(&self, arguments: Map<String, Value>) -> Map<String, Value> {
        arguments
    }
    /// Start executing one call.
    fn execute(&self, call: ToolCallRequest) -> ToolRun;
}

/// Input to one tool execution.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ToolCallRequest {
    /// Provider tool-call identifier.
    pub tool_call_id: String,
    /// Validated and hook-mutated arguments.
    pub params: Value,
    /// Run cancellation token.
    pub signal: CancellationToken,
}

impl ToolCallRequest {
    /// Construct a request.
    #[must_use]
    pub const fn new(tool_call_id: String, params: Value, signal: CancellationToken) -> Self {
        Self {
            tool_call_id,
            params,
            signal,
        }
    }
}

/// The stream of one tool execution. Items after `Finished` are never polled;
/// a stream ending without `Finished` becomes the ovo-only error
/// `Tool "<name>" finished without a result`.
pub type ToolRun = BoxStream<'static, ToolRunEvent>;

/// One tool execution stream item.
#[derive(Debug)]
#[non_exhaustive]
pub enum ToolRunEvent {
    /// A partial result.
    Update(AgentToolResult),
    /// The settled result or thrown error.
    Finished(Result<AgentToolResult, ToolError>),
}

/// A tool execution failure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct ToolError {
    message: String,
}

impl ToolError {
    /// Construct an error with the model-visible message.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

fn deserialize_some<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

/// Final or partial result produced by a tool.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct AgentToolResult {
    /// Text or image content returned to the model.
    #[serde(default)]
    pub content: Vec<UserContentBlock>,
    /// Arbitrary structured details; absent is `None`, JSON null is `Some(Value::Null)`.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    #[cfg_attr(feature = "specta", specta(type = Option<Value>))]
    pub details: Option<Value>,
    /// Machine-readable result, not sent to the model.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    #[cfg_attr(feature = "specta", specta(type = Option<Value>))]
    pub structured_content: Option<Value>,
    /// Usage of the tool execution itself.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// Report a failure without throwing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
    /// Hint that the agent should stop after this batch.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub terminate: Option<bool>,
    /// Bounded record of nested calls made while executing this tool.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nested_calls: Option<ovo_ai::types::message::NestedToolCalls>,
}

impl AgentToolResult {
    /// A text-only result.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            content: vec![UserContentBlock::Text(
                ovo_ai::types::content::TextContent {
                    text: text.into(),
                    text_signature: None,
                },
            )],
            details: None,
            structured_content: None,
            usage: None,
            is_error: None,
            terminate: None,
            nested_calls: None,
        }
    }
}

/// How tool calls from one assistant message execute.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ToolExecutionMode {
    /// Prepare, execute, and finalize each call before the next starts.
    Sequential,
    /// Prepare in source order, execute concurrently, end in completion order.
    #[default]
    Parallel,
}
