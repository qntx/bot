// Ported from earendil-works/pi packages/agent/src/types.ts (MIT).
//! Agent lifecycle events and their upstream JSON shape.

use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::types::message::ToolResultMessage;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::message::AgentMessage;
use crate::tool::AgentToolResult;

/// One event emitted by the agent loop.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum AgentEvent {
    /// A run started.
    AgentStart,
    /// A run ended; `messages` are the messages produced by this run.
    AgentEnd {
        /// Messages produced by this run.
        messages: Vec<AgentMessage>,
    },
    /// A turn started.
    TurnStart,
    /// A turn ended.
    TurnEnd {
        /// The assistant message that ended the turn.
        message: AgentMessage,
        /// Tool results emitted for the turn.
        tool_results: Vec<ToolResultMessage>,
    },
    /// A message entered the transcript or stream.
    MessageStart {
        /// The message snapshot.
        message: AgentMessage,
    },
    /// A streamed assistant message advanced.
    MessageUpdate {
        /// The assistant partial.
        message: AgentMessage,
        /// The underlying assistant stream event. On the wire it also carries
        /// `partial`, equal to `message`.
        assistant_message_event: AssistantMessageEvent,
    },
    /// A message is complete.
    MessageEnd {
        /// The final message.
        message: AgentMessage,
    },
    /// A tool call started preparation/execution.
    ToolExecutionStart {
        /// Tool call identifier.
        tool_call_id: String,
        /// Tool name.
        tool_name: String,
        /// Raw call arguments.
        args: Value,
        /// Parent tool call identifier for nested calls.
        parent_tool_call_id: Option<String>,
    },
    /// A tool reported a partial result.
    ToolExecutionUpdate {
        /// Tool call identifier.
        tool_call_id: String,
        /// Tool name.
        tool_name: String,
        /// Raw call arguments.
        args: Value,
        /// Partial result.
        partial_result: AgentToolResult,
        /// Parent tool call identifier for nested calls.
        parent_tool_call_id: Option<String>,
    },
    /// A tool call finished.
    ToolExecutionEnd {
        /// Tool call identifier.
        tool_call_id: String,
        /// Tool name.
        tool_name: String,
        /// Final result.
        result: AgentToolResult,
        /// Whether the result is an error.
        is_error: bool,
        /// Execution duration in milliseconds, absent for immediate outcomes.
        duration_ms: Option<u64>,
        /// Parent tool call identifier for nested calls.
        parent_tool_call_id: Option<String>,
    },
}

fn message_event_value(
    event: &AssistantMessageEvent,
    message: &AgentMessage,
) -> Result<Value, serde_json::Error> {
    let mut value = serde_json::to_value(event)?;
    let partial = serde_json::to_value(message)?;
    if let Value::Object(map) = &mut value {
        map.insert(String::from("partial"), partial);
    }
    Ok(value)
}

struct ToolResultsWire<'a>(&'a [ToolResultMessage]);

impl Serialize for ToolResultsWire<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut sequence = serializer.serialize_seq(Some(self.0.len()))?;
        for message in self.0 {
            let mut value = serde_json::to_value(message).map_err(serde::ser::Error::custom)?;
            if let Some(object) = value.as_object_mut() {
                object.insert(
                    String::from("role"),
                    Value::String(String::from("toolResult")),
                );
            }
            sequence.serialize_element(&value)?;
        }
        sequence.end()
    }
}

impl Serialize for AgentEvent {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        macro_rules! keyed {
            ($type:expr, $count:expr, $($key:literal => $value:expr),*) => {{
                let mut map = serializer.serialize_map(Some($count))?;
                SerializeMap::serialize_entry(&mut map, "type", $type)?;
                $(SerializeMap::serialize_entry(&mut map, $key, $value)?;)*
                SerializeMap::end(map)
            }};
        }
        match self {
            Self::AgentStart => keyed!("agent_start", 1,),
            Self::AgentEnd { messages } => keyed!("agent_end", 2, "messages" => messages),
            Self::TurnStart => keyed!("turn_start", 1,),
            Self::TurnEnd {
                message,
                tool_results,
            } => {
                keyed!("turn_end", 3, "message" => message, "toolResults" => &ToolResultsWire(tool_results))
            }
            Self::MessageStart { message } => keyed!("message_start", 2, "message" => message),
            Self::MessageUpdate {
                message,
                assistant_message_event,
            } => {
                let stream_event = message_event_value(assistant_message_event, message)
                    .map_err(serde::ser::Error::custom)?;
                keyed!(
                    "message_update",
                    3,
                    "message" => message,
                    "assistantMessageEvent" => &stream_event
                )
            }
            Self::MessageEnd { message } => keyed!("message_end", 2, "message" => message),
            Self::ToolExecutionStart {
                tool_call_id,
                tool_name,
                args,
                parent_tool_call_id,
            } => {
                let count = 4 + usize::from(parent_tool_call_id.is_some());
                let mut map = serializer.serialize_map(Some(count))?;
                SerializeMap::serialize_entry(&mut map, "type", "tool_execution_start")?;
                SerializeMap::serialize_entry(&mut map, "toolCallId", tool_call_id)?;
                SerializeMap::serialize_entry(&mut map, "toolName", tool_name)?;
                SerializeMap::serialize_entry(&mut map, "args", args)?;
                if let Some(parent) = parent_tool_call_id {
                    SerializeMap::serialize_entry(&mut map, "parentToolCallId", parent)?;
                }
                SerializeMap::end(map)
            }
            Self::ToolExecutionUpdate {
                tool_call_id,
                tool_name,
                args,
                partial_result,
                parent_tool_call_id,
            } => {
                let count = 5 + usize::from(parent_tool_call_id.is_some());
                let mut map = serializer.serialize_map(Some(count))?;
                SerializeMap::serialize_entry(&mut map, "type", "tool_execution_update")?;
                SerializeMap::serialize_entry(&mut map, "toolCallId", tool_call_id)?;
                SerializeMap::serialize_entry(&mut map, "toolName", tool_name)?;
                SerializeMap::serialize_entry(&mut map, "args", args)?;
                SerializeMap::serialize_entry(&mut map, "partialResult", partial_result)?;
                if let Some(parent) = parent_tool_call_id {
                    SerializeMap::serialize_entry(&mut map, "parentToolCallId", parent)?;
                }
                SerializeMap::end(map)
            }
            Self::ToolExecutionEnd {
                tool_call_id,
                tool_name,
                result,
                is_error,
                duration_ms,
                parent_tool_call_id,
            } => {
                let count = 5
                    + usize::from(duration_ms.is_some())
                    + usize::from(parent_tool_call_id.is_some());
                let mut map = serializer.serialize_map(Some(count))?;
                SerializeMap::serialize_entry(&mut map, "type", "tool_execution_end")?;
                SerializeMap::serialize_entry(&mut map, "toolCallId", tool_call_id)?;
                SerializeMap::serialize_entry(&mut map, "toolName", tool_name)?;
                SerializeMap::serialize_entry(&mut map, "result", result)?;
                SerializeMap::serialize_entry(&mut map, "isError", is_error)?;
                if let Some(duration) = duration_ms {
                    SerializeMap::serialize_entry(&mut map, "durationMs", duration)?;
                }
                if let Some(parent) = parent_tool_call_id {
                    SerializeMap::serialize_entry(&mut map, "parentToolCallId", parent)?;
                }
                SerializeMap::end(map)
            }
        }
    }
}

impl<'de> Deserialize<'de> for AgentEvent {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| serde::de::Error::custom("event type must be a string"))?;
        let field = |name: &'static str| -> Result<Value, D::Error> {
            value
                .get(name)
                .cloned()
                .ok_or_else(|| serde::de::Error::missing_field(name))
        };
        let message = |name: &'static str| -> Result<AgentMessage, D::Error> {
            serde_json::from_value(field(name)?).map_err(serde::de::Error::custom)
        };
        match kind {
            "agent_start" => Ok(Self::AgentStart),
            "agent_end" => Ok(Self::AgentEnd {
                messages: serde_json::from_value(field("messages")?)
                    .map_err(serde::de::Error::custom)?,
            }),
            "turn_start" => Ok(Self::TurnStart),
            "turn_end" => Ok(Self::TurnEnd {
                message: message("message")?,
                tool_results: serde_json::from_value(field("toolResults")?)
                    .map_err(serde::de::Error::custom)?,
            }),
            "message_start" => Ok(Self::MessageStart {
                message: message("message")?,
            }),
            "message_update" => Ok(Self::MessageUpdate {
                message: message("message")?,
                assistant_message_event: serde_json::from_value(field("assistantMessageEvent")?)
                    .map_err(serde::de::Error::custom)?,
            }),
            "message_end" => Ok(Self::MessageEnd {
                message: message("message")?,
            }),
            "tool_execution_start" => Ok(Self::ToolExecutionStart {
                tool_call_id: serde_json::from_value(field("toolCallId")?)
                    .map_err(serde::de::Error::custom)?,
                tool_name: serde_json::from_value(field("toolName")?)
                    .map_err(serde::de::Error::custom)?,
                args: field("args")?,
                parent_tool_call_id: value
                    .get("parentToolCallId")
                    .cloned()
                    .map(serde_json::from_value)
                    .transpose()
                    .map_err(serde::de::Error::custom)?,
            }),
            "tool_execution_update" => Ok(Self::ToolExecutionUpdate {
                tool_call_id: serde_json::from_value(field("toolCallId")?)
                    .map_err(serde::de::Error::custom)?,
                tool_name: serde_json::from_value(field("toolName")?)
                    .map_err(serde::de::Error::custom)?,
                args: field("args")?,
                partial_result: serde_json::from_value(field("partialResult")?)
                    .map_err(serde::de::Error::custom)?,
                parent_tool_call_id: value
                    .get("parentToolCallId")
                    .cloned()
                    .map(serde_json::from_value)
                    .transpose()
                    .map_err(serde::de::Error::custom)?,
            }),
            "tool_execution_end" => Ok(Self::ToolExecutionEnd {
                tool_call_id: serde_json::from_value(field("toolCallId")?)
                    .map_err(serde::de::Error::custom)?,
                tool_name: serde_json::from_value(field("toolName")?)
                    .map_err(serde::de::Error::custom)?,
                result: serde_json::from_value(field("result")?)
                    .map_err(serde::de::Error::custom)?,
                is_error: serde_json::from_value(field("isError")?)
                    .map_err(serde::de::Error::custom)?,
                duration_ms: value
                    .get("durationMs")
                    .cloned()
                    .map(serde_json::from_value)
                    .transpose()
                    .map_err(serde::de::Error::custom)?,
                parent_tool_call_id: value
                    .get("parentToolCallId")
                    .cloned()
                    .map(serde_json::from_value)
                    .transpose()
                    .map_err(serde::de::Error::custom)?,
            }),
            _ => Err(serde::de::Error::custom(format!(
                "unknown agent event type {kind}"
            ))),
        }
    }
}
