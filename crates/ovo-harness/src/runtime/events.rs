//! Runtime event union (`AgentSessionEvent`).

use ovo_agent::{AgentEvent, AgentMessage, AgentToolResult};
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::types::message::ToolResultMessage;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// One event emitted by [`crate::SessionRuntime`].
///
/// Agent lifecycle payloads use upstream `AgentEvent` JSON field names;
/// harness-only events use upstream `AgentSessionEvent` names.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
#[non_exhaustive]
pub enum SessionEvent {
    /// A run started.
    #[serde(rename = "agent_start")]
    AgentStart,
    /// A run ended.
    #[serde(rename = "agent_end")]
    AgentEnd {
        /// Messages produced by this run.
        messages: Vec<AgentMessage>,
        /// Whether the runtime will automatically retry it.
        #[serde(rename = "willRetry")]
        will_retry: bool,
    },
    /// A turn started.
    #[serde(rename = "turn_start")]
    TurnStart,
    /// A turn ended.
    #[serde(rename = "turn_end")]
    TurnEnd {
        /// The assistant message that ended the turn.
        message: AgentMessage,
        /// Tool results emitted for the turn.
        #[serde(rename = "toolResults", serialize_with = "serialize_tool_results")]
        tool_results: Vec<ToolResultMessage>,
    },
    /// A message entered the transcript or stream.
    #[serde(rename = "message_start")]
    MessageStart {
        /// The message snapshot.
        message: AgentMessage,
    },
    /// A streamed assistant message advanced.
    #[serde(rename = "message_update")]
    MessageUpdate {
        /// The assistant partial.
        message: AgentMessage,
        /// The underlying assistant stream event.
        #[serde(rename = "assistantMessageEvent")]
        assistant_message_event: AssistantMessageEvent,
    },
    /// A message is complete.
    #[serde(rename = "message_end")]
    MessageEnd {
        /// The final message.
        message: AgentMessage,
    },
    /// A tool call started preparation/execution.
    #[serde(rename = "tool_execution_start")]
    ToolExecutionStart {
        /// Tool call identifier.
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        /// Tool name.
        #[serde(rename = "toolName")]
        tool_name: String,
        /// Raw call arguments.
        args: Value,
    },
    /// A tool reported a partial result.
    #[serde(rename = "tool_execution_update")]
    ToolExecutionUpdate {
        /// Tool call identifier.
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        /// Tool name.
        #[serde(rename = "toolName")]
        tool_name: String,
        /// Raw call arguments.
        args: Value,
        /// Partial result.
        #[serde(rename = "partialResult")]
        partial_result: AgentToolResult,
    },
    /// A tool call finished.
    #[serde(rename = "tool_execution_end")]
    ToolExecutionEnd {
        /// Tool call identifier.
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        /// Tool name.
        #[serde(rename = "toolName")]
        tool_name: String,
        /// Final result.
        result: AgentToolResult,
        /// Whether the result is an error.
        #[serde(rename = "isError")]
        is_error: bool,
        /// Execution duration in milliseconds.
        #[serde(rename = "durationMs", skip_serializing_if = "Option::is_none")]
        duration_ms: Option<u64>,
    },
    /// Automatic retry is about to sleep.
    #[serde(rename = "auto_retry_start")]
    AutoRetryStart {
        /// One-based retry attempt.
        attempt: u32,
        /// Maximum retry count.
        #[serde(rename = "maxAttempts")]
        max_attempts: u32,
        /// Sleep in milliseconds.
        #[serde(rename = "delayMs")]
        delay_ms: u64,
        /// Provider error being retried.
        #[serde(rename = "errorMessage")]
        error_message: String,
    },
    /// Automatic retry finished, either through success or final failure.
    #[serde(rename = "auto_retry_end")]
    AutoRetryEnd {
        /// Whether retrying succeeded.
        success: bool,
        /// Attempt count at settlement.
        attempt: u32,
        /// Final provider error or cancellation reason.
        #[serde(rename = "finalError", skip_serializing_if = "Option::is_none")]
        final_error: Option<String>,
    },
    /// A session entry was appended.
    #[serde(rename = "entry_appended")]
    EntryAppended {
        /// Raw appended entry.
        entry: Map<String, Value>,
    },
    /// The effective thinking level changed.
    #[serde(rename = "thinking_level_changed")]
    ThinkingLevelChanged {
        /// Wire level name.
        level: String,
    },
    /// The prompt lifecycle settled and the stream closes after this event.
    #[serde(rename = "agent_settled")]
    AgentSettled {
        /// Whether the run was aborted.
        aborted: bool,
    },
}

impl SessionEvent {
    /// Forward a non-`agent_end` agent event unchanged in meaning.
    #[must_use]
    #[expect(
        clippy::match_same_arms,
        reason = "ovo_agent::AgentEvent is #[non_exhaustive] across the crate boundary, so the wildcard must repeat the AgentEnd return None"
    )]
    pub(crate) fn from_agent(event: &AgentEvent) -> Option<Self> {
        Some(match event.clone() {
            AgentEvent::AgentStart => Self::AgentStart,
            AgentEvent::AgentEnd { .. } => return None,
            AgentEvent::TurnStart => Self::TurnStart,
            AgentEvent::TurnEnd {
                message,
                tool_results,
            } => Self::TurnEnd {
                message,
                tool_results,
            },
            AgentEvent::MessageStart { message } => Self::MessageStart { message },
            AgentEvent::MessageUpdate {
                message,
                assistant_message_event,
            } => Self::MessageUpdate {
                message,
                assistant_message_event,
            },
            AgentEvent::MessageEnd { message } => Self::MessageEnd { message },
            AgentEvent::ToolExecutionStart {
                tool_call_id,
                tool_name,
                args,
            } => Self::ToolExecutionStart {
                tool_call_id,
                tool_name,
                args,
            },
            AgentEvent::ToolExecutionUpdate {
                tool_call_id,
                tool_name,
                args,
                partial_result,
            } => Self::ToolExecutionUpdate {
                tool_call_id,
                tool_name,
                args,
                partial_result,
            },
            AgentEvent::ToolExecutionEnd {
                tool_call_id,
                tool_name,
                result,
                is_error,
                duration_ms,
            } => Self::ToolExecutionEnd {
                tool_call_id,
                tool_name,
                result,
                is_error,
                duration_ms,
            },
            _ => return None,
        })
    }
}

/// Standalone `ToolResultMessage` serializes without a `role`; upstream's
/// object always carries `role: "toolResult"`. Wrapping each result in the
/// `Message` enum injects the tag.
fn serialize_tool_results<S: serde::Serializer>(
    results: &[ToolResultMessage],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeSeq;
    let mut seq = serializer.serialize_seq(Some(results.len()))?;
    for result in results {
        seq.serialize_element(&ovo_ai::types::message::Message::ToolResult(result.clone()))?;
    }
    seq.end()
}
