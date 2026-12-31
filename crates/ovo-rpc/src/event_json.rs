// Ported from earendil-works/pi packages/coding-agent/src/modes/json-event.ts (MIT).
//! `/// parity: JSON-EVENTS` — JSON-mode event projection.
//! (`modes/json-event.ts`).

use ovo_ai::stream::{AssistantMessageEvent, DoneReason, ErrorReason};
use ovo_ai::types::content::{AssistantContentBlock, ToolCall};
use ovo_ai::types::message::{AssistantMessage, Message};
use ovo_ai::types::usage::Usage;
use ovo_harness::SessionEvent;
use serde::Serialize;

/// An invariant of the harness event stream was broken.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum JsonEventError {
    /// A `message_update` carried a non-assistant snapshot.
    #[error("message_update message is not an assistant message")]
    MessageUpdateNotAssistant,
    /// A `toolcall_start` content index did not select a tool-call block.
    #[error("toolcall_start content at index {index} is not a tool call")]
    ToolcallStartNotToolCall {
        /// The event's content index.
        index: usize,
    },
    /// A future assistant stream event has no JSON wire representation yet.
    #[error("unsupported assistant message event")]
    UnsupportedAssistantMessageEvent,
}

/// An assistant snapshot embedded in a terminal assistant stream event.
///
/// The `Message` union is constructed once at projection so the embedded
/// object carries `role: "assistant"` exactly like upstream, while the
/// constructor cannot build another role. Serialization passes the stored
/// union through by reference.
#[derive(Clone, Debug, PartialEq)]
struct JsonAssistantSnapshot(Message);

impl JsonAssistantSnapshot {
    fn new(message: AssistantMessage) -> Self {
        Self(Message::Assistant(Box::new(message)))
    }
}

impl Serialize for JsonAssistantSnapshot {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

/// A complete tool call embedded in a `toolcall_end` wire event.
///
/// The `AssistantContentBlock` union is constructed once at projection so the
/// embedded object carries `type: "toolCall"` exactly like upstream, while the
/// constructor cannot build another block kind. Serialization passes the
/// stored union through by reference.
#[derive(Clone, Debug, PartialEq)]
struct JsonToolCallBlock(AssistantContentBlock);

impl JsonToolCallBlock {
    const fn new(call: ToolCall) -> Self {
        Self(AssistantContentBlock::ToolCall(call))
    }
}

impl Serialize for JsonToolCallBlock {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

/// One assistant stream event as JSON mode writes it. Stream-owned partial
/// snapshots are absent; terminal events carry the snapshot supplied by the
/// outer `message_update`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "type")]
#[non_exhaustive]
enum JsonAssistantMessageEvent {
    /// The response has started.
    #[serde(rename = "start")]
    Start,
    /// A text block opened.
    #[serde(rename = "text_start")]
    TextStart {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
    },
    /// Text advanced.
    #[serde(rename = "text_delta")]
    TextDelta {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
        /// Text appended to the block.
        delta: String,
    },
    /// A text block closed.
    #[serde(rename = "text_end")]
    TextEnd {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
        /// The block's complete text.
        content: String,
    },
    /// A thinking block opened.
    #[serde(rename = "thinking_start")]
    ThinkingStart {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
    },
    /// Thinking advanced.
    #[serde(rename = "thinking_delta")]
    ThinkingDelta {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
        /// Thinking text appended to the block.
        delta: String,
    },
    /// A thinking block closed.
    #[serde(rename = "thinking_end")]
    ThinkingEnd {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
        /// The block's complete thinking text.
        content: String,
    },
    /// A tool call opened; id and name are resolved from the snapshot.
    #[serde(rename = "toolcall_start")]
    ToolcallStart {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
        /// Tool call identifier.
        id: String,
        /// Tool name.
        #[serde(rename = "toolName")]
        tool_name: String,
    },
    /// Tool-call arguments advanced.
    #[serde(rename = "toolcall_delta")]
    ToolcallDelta {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
        /// Argument text appended.
        delta: String,
    },
    /// A tool call closed.
    #[serde(rename = "toolcall_end")]
    ToolcallEnd {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
        /// The complete tool call.
        #[serde(rename = "toolCall")]
        tool_call: JsonToolCallBlock,
    },
    /// The response finished normally.
    #[serde(rename = "done")]
    Done {
        /// Why the turn ended.
        reason: DoneReason,
        /// The terminal assistant snapshot.
        message: JsonAssistantSnapshot,
    },
    /// The response failed or was aborted.
    #[serde(rename = "error")]
    Error {
        /// Why the turn ended.
        reason: ErrorReason,
        /// The terminal assistant snapshot.
        error: JsonAssistantSnapshot,
    },
}

#[derive(Clone, Debug, PartialEq)]
enum JsonSessionEventKind {
    /// Every event except `message_update` is preserved unchanged.
    Preserved(Box<SessionEvent>),
    /// The reduced `message_update` wire shape.
    MessageUpdate {
        usage: Usage,
        assistant_message_event: Box<JsonAssistantMessageEvent>,
    },
}

/// One session event as JSON mode writes it.
///
/// This is a distinct wire type even when it preserves a harness event:
/// callers cannot accidentally write the internal stream shape, while future
/// harness-only events pass through exactly as upstream's object passthrough.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonSessionEvent(JsonSessionEventKind);

impl Serialize for JsonSessionEvent {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match &self.0 {
            JsonSessionEventKind::Preserved(event) => event.serialize(serializer),
            JsonSessionEventKind::MessageUpdate {
                usage,
                assistant_message_event,
            } => {
                use serde::ser::SerializeStruct;
                let mut wire = serializer.serialize_struct("message_update", 3)?;
                wire.serialize_field("type", "message_update")?;
                wire.serialize_field("usage", usage)?;
                wire.serialize_field("assistantMessageEvent", assistant_message_event)?;
                wire.end()
            }
        }
    }
}

fn assistant_event(
    snapshot: &AssistantMessage,
    event: &AssistantMessageEvent,
) -> Result<JsonAssistantMessageEvent, JsonEventError> {
    Ok(match event {
        AssistantMessageEvent::Start => JsonAssistantMessageEvent::Start,
        AssistantMessageEvent::TextStart { content_index } => {
            JsonAssistantMessageEvent::TextStart {
                content_index: *content_index,
            }
        }
        AssistantMessageEvent::TextDelta {
            content_index,
            delta,
        } => JsonAssistantMessageEvent::TextDelta {
            content_index: *content_index,
            delta: delta.clone(),
        },
        AssistantMessageEvent::TextEnd {
            content_index,
            content,
        } => JsonAssistantMessageEvent::TextEnd {
            content_index: *content_index,
            content: content.clone(),
        },
        AssistantMessageEvent::ThinkingStart { content_index } => {
            JsonAssistantMessageEvent::ThinkingStart {
                content_index: *content_index,
            }
        }
        AssistantMessageEvent::ThinkingDelta {
            content_index,
            delta,
        } => JsonAssistantMessageEvent::ThinkingDelta {
            content_index: *content_index,
            delta: delta.clone(),
        },
        AssistantMessageEvent::ThinkingEnd {
            content_index,
            content,
        } => JsonAssistantMessageEvent::ThinkingEnd {
            content_index: *content_index,
            content: content.clone(),
        },
        AssistantMessageEvent::ToolcallStart { content_index } => {
            let Some(AssistantContentBlock::ToolCall(call)) = snapshot.content.get(*content_index)
            else {
                return Err(JsonEventError::ToolcallStartNotToolCall {
                    index: *content_index,
                });
            };
            JsonAssistantMessageEvent::ToolcallStart {
                content_index: *content_index,
                id: call.id.clone(),
                tool_name: call.name.clone(),
            }
        }
        AssistantMessageEvent::ToolcallDelta {
            content_index,
            delta,
        } => JsonAssistantMessageEvent::ToolcallDelta {
            content_index: *content_index,
            delta: delta.clone(),
        },
        AssistantMessageEvent::ToolcallEnd {
            content_index,
            tool_call,
        } => JsonAssistantMessageEvent::ToolcallEnd {
            content_index: *content_index,
            tool_call: JsonToolCallBlock::new(tool_call.clone()),
        },
        AssistantMessageEvent::Done { reason } => JsonAssistantMessageEvent::Done {
            reason: *reason,
            message: JsonAssistantSnapshot::new(snapshot.clone()),
        },
        AssistantMessageEvent::Error { reason, .. } => JsonAssistantMessageEvent::Error {
            reason: *reason,
            error: JsonAssistantSnapshot::new(snapshot.clone()),
        },
        // `AssistantMessageEvent` is closed today. Its `non_exhaustive`
        // marker leaves a future variant no truthful wire representation;
        // serialization would otherwise silently become upstream's internal
        // shape, so construction fails rather than guessing.
        _ => return Err(JsonEventError::UnsupportedAssistantMessageEvent),
    })
}

/// Project one harness event into JSON mode's wire union.
///
/// # Errors
/// Returns the exact upstream invariant error when a `message_update` is not
/// assistant-shaped or a `toolcall_start` index does not select a tool call.
/// A future assistant stream variant without an upstream wire shape is a
/// typed unsupported-projection error rather than an unchecked cast.
pub fn to_json_event(event: &SessionEvent) -> Result<JsonSessionEvent, JsonEventError> {
    if let SessionEvent::MessageUpdate {
        message,
        assistant_message_event,
    } = event
    {
        let ovo_agent::AgentMessage::Assistant(assistant) = message else {
            return Err(JsonEventError::MessageUpdateNotAssistant);
        };
        return Ok(JsonSessionEvent(JsonSessionEventKind::MessageUpdate {
            usage: assistant.usage,
            assistant_message_event: Box::new(assistant_event(assistant, assistant_message_event)?),
        }));
    }
    Ok(JsonSessionEvent(JsonSessionEventKind::Preserved(Box::new(
        event.clone(),
    ))))
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::indexing_slicing,
        reason = "wire assertions require these JSON fields"
    )]

    use ovo_ai::types::message::ToolResultMessage;
    use serde_json::json;

    use super::*;

    fn assistant(
        content: Vec<serde_json::Value>,
        stop_reason: &str,
        error: Option<&str>,
    ) -> Box<AssistantMessage> {
        let mut value = json!({
            "content": serde_json::to_value(content).expect("content json"),
            "api": "faux",
            "provider": "faux",
            "model": "faux-1",
            "usage": {
                "input": 1,
                "output": 2,
                "cacheRead": 3,
                "cacheWrite": 4,
                "totalTokens": 10,
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}
            },
            "stopReason": stop_reason,
            "timestamp": 0
        });
        if let Some(error) = error {
            value
                .as_object_mut()
                .expect("assistant object")
                .insert("errorMessage".to_owned(), json!(error));
        }
        Box::new(serde_json::from_value(value).expect("assistant"))
    }

    fn agent_message(assistant: Box<AssistantMessage>) -> ovo_agent::AgentMessage {
        ovo_agent::AgentMessage::Assistant(assistant)
    }

    fn json(event: &JsonSessionEvent) -> String {
        ovo_ai::json::to_string(event).expect("json")
    }

    #[test]
    fn message_update_carries_only_usage_and_the_stream_event() {
        let message = agent_message(assistant(
            vec![json!({"type":"text","text":"he"})],
            "pending",
            None,
        ));
        let projected = to_json_event(&SessionEvent::MessageUpdate {
            message,
            assistant_message_event: AssistantMessageEvent::TextDelta {
                content_index: 0,
                delta: "he".to_owned(),
            },
        })
        .expect("projection");
        assert_eq!(
            json(&projected),
            r#"{"type":"message_update","usage":{"input":1,"output":2,"cacheRead":3,"cacheWrite":4,"totalTokens":10,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},"assistantMessageEvent":{"type":"text_delta","contentIndex":0,"delta":"he"}}"#
        );
    }

    #[test]
    fn toolcall_start_resolves_id_and_name_by_content_index() {
        let call = json!({
            "type": "toolCall",
            "id": "call-1",
            "name": "bash",
            "arguments": {"command": "true"}
        });
        let message = agent_message(assistant(vec![call], "pending", None));
        let projected = to_json_event(&SessionEvent::MessageUpdate {
            message,
            assistant_message_event: AssistantMessageEvent::ToolcallStart { content_index: 0 },
        })
        .expect("projection");
        assert_eq!(
            json(&projected),
            r#"{"type":"message_update","usage":{"input":1,"output":2,"cacheRead":3,"cacheWrite":4,"totalTokens":10,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},"assistantMessageEvent":{"type":"toolcall_start","contentIndex":0,"id":"call-1","toolName":"bash"}}"#
        );
    }

    #[test]
    fn invariant_errors_are_exact_and_typed() {
        let user: ovo_agent::AgentMessage = serde_json::from_value(json!({
            "role": "user",
            "content": "x",
            "timestamp": 0
        }))
        .expect("user");
        let role_error = to_json_event(&SessionEvent::MessageUpdate {
            message: user,
            assistant_message_event: AssistantMessageEvent::Start,
        })
        .expect_err("non-assistant invariant");
        assert_eq!(
            role_error.to_string(),
            "message_update message is not an assistant message"
        );

        let message = agent_message(assistant(
            vec![json!({"type":"text","text":"x"})],
            "pending",
            None,
        ));
        let index_error = to_json_event(&SessionEvent::MessageUpdate {
            message,
            assistant_message_event: AssistantMessageEvent::ToolcallStart { content_index: 7 },
        })
        .expect_err("toolcall invariant");
        assert_eq!(
            index_error.to_string(),
            "toolcall_start content at index 7 is not a tool call"
        );
    }

    fn key_set(value: &serde_json::Value) -> std::collections::BTreeSet<&str> {
        value
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect()
    }

    // pi writes `done`/`error` through the union's own shape plus the terminal
    // snapshot. The exact key sets reject both a trailing stream `partial`
    // field and pi's pre-refactor `errorMessage` sibling on the event object.
    #[test]
    fn terminal_events_embed_the_snapshot_without_an_error_sibling() {
        let message = agent_message(assistant(
            vec![json!({"type":"text","text":"done"})],
            "stop",
            None,
        ));
        let projected = to_json_event(&SessionEvent::MessageUpdate {
            message,
            assistant_message_event: AssistantMessageEvent::Done {
                reason: DoneReason::Stop,
            },
        })
        .expect("projection");
        let text = json(&projected);
        let record: serde_json::Value = serde_json::from_str(&text).expect("wire JSON");
        assert_eq!(
            key_set(&record),
            ["type", "usage", "assistantMessageEvent"]
                .into_iter()
                .collect()
        );
        let done = &record["assistantMessageEvent"];
        assert_eq!(done["type"], json!("done"));
        assert_eq!(done["reason"], json!("stop"));
        assert_eq!(
            key_set(done),
            ["type", "reason", "message"].into_iter().collect(),
            "{text}"
        );
        assert_eq!(done["message"]["role"], json!("assistant"), "{text}");
        assert_eq!(done["message"]["stopReason"], json!("stop"), "{text}");

        let error_message = agent_message(assistant(
            vec![json!({"type":"text","text":"bad"})],
            "error",
            Some("provider failed"),
        ));
        let error_projection = to_json_event(&SessionEvent::MessageUpdate {
            message: error_message,
            assistant_message_event: AssistantMessageEvent::Error {
                reason: ErrorReason::Error,
                error_message: "provider failed".to_owned(),
            },
        })
        .expect("projection");
        let error_text = json(&error_projection);
        let error_record: serde_json::Value = serde_json::from_str(&error_text).expect("wire JSON");
        assert_eq!(key_set(&error_record), key_set(&record));
        let error = &error_record["assistantMessageEvent"];
        assert_eq!(error["type"], json!("error"));
        assert_eq!(error["reason"], json!("error"));
        assert_eq!(
            key_set(error),
            ["type", "reason", "error"].into_iter().collect(),
            "{error_text}"
        );
        assert_eq!(error["error"]["role"], json!("assistant"), "{error_text}");
        assert_eq!(
            error["error"]["errorMessage"],
            json!("provider failed"),
            "{error_text}"
        );
    }

    // Serialization must be a pure function of the projection: no state is
    // consumed or drained by one encoding pass, and two projections of the
    // same stream input encode byte-identically.
    #[test]
    fn repeated_terminal_encoding_is_byte_identical() {
        let build = || {
            let content = vec![
                json!({"type":"text","text":"done"}),
                json!({"type":"toolCall","id":"call-1","name":"bash","arguments":{"command":"true"}}),
            ];
            (
                agent_message(assistant(content, "stop", None)),
                agent_message(assistant(
                    vec![json!({"type":"text","text":"bad"})],
                    "error",
                    Some("provider failed"),
                )),
            )
        };
        let tool_call: ToolCall = serde_json::from_value(json!({
            "id": "call-1",
            "name": "bash",
            "arguments": {"command": "true"}
        }))
        .expect("tool call");
        let events =
            move |(message, error_message): (ovo_agent::AgentMessage, ovo_agent::AgentMessage)| {
                [
                    SessionEvent::MessageUpdate {
                        message: message.clone(),
                        assistant_message_event: AssistantMessageEvent::Done {
                            reason: DoneReason::Stop,
                        },
                    },
                    SessionEvent::MessageUpdate {
                        message,
                        assistant_message_event: AssistantMessageEvent::ToolcallEnd {
                            content_index: 1,
                            tool_call: tool_call.clone(),
                        },
                    },
                    SessionEvent::MessageUpdate {
                        message: error_message,
                        assistant_message_event: AssistantMessageEvent::Error {
                            reason: ErrorReason::Error,
                            error_message: "provider failed".to_owned(),
                        },
                    },
                ]
            };
        let first: Vec<String> = events(build())
            .iter()
            .map(|event| json(&to_json_event(event).expect("projection")))
            .collect();
        let second: Vec<String> = events(build())
            .iter()
            .map(|event| {
                let projected = to_json_event(event).expect("projection");
                let repeated = json(&projected);
                assert_eq!(json(&projected), repeated);
                repeated
            })
            .collect();
        assert_eq!(first, second);
        assert!(
            first[1].contains(r#""toolcall_end","contentIndex":1,"toolCall":{"type":"toolCall","id":"call-1","name":"bash","arguments":{"command":"true"}}"#),
            "{}",
            first[1]
        );
    }

    #[test]
    fn turn_end_tool_results_keep_their_role() {
        let result: ToolResultMessage = serde_json::from_value(json!({
            "toolCallId": "call-1",
            "toolName": "bash",
            "content": [{"type": "text", "text": "ok"}],
            "isError": false,
            "timestamp": 1
        }))
        .expect("tool result");
        let projected = to_json_event(&SessionEvent::TurnEnd {
            message: agent_message(assistant(Vec::new(), "toolUse", None)),
            tool_results: vec![result],
        })
        .expect("projection");
        let text = json(&projected);
        assert!(
            text.contains(r#""toolResults":[{"role":"toolResult","toolCallId":"call-1""#),
            "{text}"
        );
    }
}
