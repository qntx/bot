// Ported from earendil-works/pi packages/coding-agent/src/core/agent-session.ts (MIT).
//! Runtime event union (`AgentSessionEvent`).

use ovo_agent::{AgentEvent, AgentMessage, AgentToolResult};
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::types::message::ToolResultMessage;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::compaction::CompactionResult;

/// Why compaction ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum CompactionReason {
    /// Manual `/compact`-style compaction.
    Manual,
    /// Context crossed the configured threshold.
    Threshold,
    /// Context overflow or truncated-response recovery.
    Overflow,
}

/// One event emitted by [`crate::AgentSession`].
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
        /// Parent tool call identifier for nested calls.
        #[serde(rename = "parentToolCallId", skip_serializing_if = "Option::is_none")]
        parent_tool_call_id: Option<String>,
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
        /// Parent tool call identifier for nested calls.
        #[serde(rename = "parentToolCallId", skip_serializing_if = "Option::is_none")]
        parent_tool_call_id: Option<String>,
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
        /// Parent tool call identifier for nested calls.
        #[serde(rename = "parentToolCallId", skip_serializing_if = "Option::is_none")]
        parent_tool_call_id: Option<String>,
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
    /// Compaction started.
    #[serde(rename = "compaction_start")]
    CompactionStart {
        /// Why compaction ran.
        reason: CompactionReason,
    },
    /// Compaction finished.
    #[serde(rename = "compaction_end")]
    CompactionEnd {
        /// Why compaction ran.
        reason: CompactionReason,
        /// Successful result.
        #[serde(skip_serializing_if = "Option::is_none")]
        result: Option<CompactionResult>,
        /// Whether compaction was cancelled.
        aborted: bool,
        /// Whether the interrupted turn will be retried.
        #[serde(rename = "willRetry")]
        will_retry: bool,
        /// Failure text; absent for cancellation.
        #[serde(rename = "errorMessage", skip_serializing_if = "Option::is_none")]
        error_message: Option<String>,
    },
    /// A summarization retry is about to sleep.
    #[serde(rename = "summarization_retry_scheduled")]
    SummarizationRetryScheduled {
        /// One-based retry attempt.
        attempt: u32,
        /// Maximum retry count.
        #[serde(rename = "maxAttempts")]
        max_attempts: u32,
        /// Sleep in milliseconds.
        #[serde(rename = "delayMs", serialize_with = "serialize_js_delay")]
        delay_ms: f64,
        /// Transient error being retried.
        #[serde(rename = "errorMessage")]
        error_message: String,
    },
    /// A summarization retry attempt started.
    #[serde(rename = "summarization_retry_attempt_start")]
    SummarizationRetryAttemptStart {
        /// Retry source (`compaction` or `branchSummary`).
        source: String,
        /// Why compaction ran; absent for branch summaries.
        #[serde(skip_serializing_if = "Option::is_none")]
        reason: Option<CompactionReason>,
    },
    /// Summarization retrying finished.
    #[serde(rename = "summarization_retry_finished")]
    SummarizationRetryFinished,
    /// The display name stored in the session changed.
    #[serde(rename = "session_info_changed")]
    SessionInfoChanged {
        /// Sanitized session name; absent when cleared.
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    /// The steering/follow-up queue mirrors changed (`queue_update`,
    /// agent-session.ts `_emitQueueUpdate`): emitted on enqueue, on
    /// delivery-time removal, and on `clearQueue`.
    #[serde(rename = "queue_update")]
    QueueUpdate {
        /// Steering queue text copies.
        steering: Vec<String>,
        /// Follow-up queue text copies.
        #[serde(rename = "followUp")]
        follow_up: Vec<String>,
    },
    /// One output chunk of a user shell execution
    /// (`bash_execution_update`, agent-session.ts L4103-L4108).
    #[serde(rename = "bash_execution_update")]
    BashExecutionUpdate {
        /// Execution identifier; absent in ovo, present when upstream
        /// extensions supply one.
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// Output bytes since the previous chunk, ANSI-stripped.
        delta: String,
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
                parent_tool_call_id,
            } => Self::ToolExecutionStart {
                tool_call_id,
                tool_name,
                args,
                parent_tool_call_id,
            },
            AgentEvent::ToolExecutionUpdate {
                tool_call_id,
                tool_name,
                args,
                partial_result,
                parent_tool_call_id,
            } => Self::ToolExecutionUpdate {
                tool_call_id,
                tool_name,
                args,
                partial_result,
                parent_tool_call_id,
            },
            AgentEvent::ToolExecutionEnd {
                tool_call_id,
                tool_name,
                result,
                is_error,
                duration_ms,
                parent_tool_call_id,
            } => Self::ToolExecutionEnd {
                tool_call_id,
                tool_name,
                result,
                is_error,
                duration_ms,
                parent_tool_call_id,
            },
            _ => return None,
        })
    }
}

/// Serialize retry delays the way `JSON.stringify` prints them: integral
/// f64 values are integers, fractional delays stay fractional.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::trivially_copy_pass_by_ref,
    reason = "the finite nonnegative safe-integer range is checked before conversion; serialize_with requires a reference"
)]
fn serialize_js_delay<S: serde::Serializer>(
    delay_ms: &f64,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if delay_ms.is_finite()
        && delay_ms.fract() == 0.0
        && *delay_ms >= 0.0
        && *delay_ms <= 9_007_199_254_740_991.0
    {
        serializer.serialize_u64(*delay_ms as u64)
    } else {
        serializer.serialize_f64(*delay_ms)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integral_summarization_retry_delay_serializes_as_integer() {
        let value = serde_json::to_value(SessionEvent::SummarizationRetryScheduled {
            attempt: 1,
            max_attempts: 3,
            delay_ms: 2_000.0,
            error_message: "terminated".to_owned(),
        })
        .expect("event json");
        assert_eq!(value.get("delayMs"), Some(&Value::Number(2_000.into())));
    }
}
