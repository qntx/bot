//! A hook sees a copy. Only generated leaves in their protocol containers
//! bypass matching; malformed containers lose their content privileges.

use serde_json::{Map, Value};

use super::{CredentialPublication, RecordCut};
use crate::http::sse::{RecordEnd, SseEvent};

#[derive(Clone, Copy)]
pub(crate) enum ProviderEvent<'a> {
    Anthropic {
        event: &'a Value,
        sse: &'a SseEvent,
        end: &'a RecordEnd,
    },
    Google(&'a Value),
}

#[derive(Clone, Copy)]
enum Part {
    Anthropic,
    Message,
    MessageDelta,
    BlockStart,
    BlockDelta,
    Google,
    Candidates,
    Candidate,
    Content,
    Parts,
    Segment,
    FunctionCall,
    GeneratedText,
    Arguments,
    SdkResponse,
    Headers,
    Field,
    Metadata,
}

impl Part {
    fn child(self, kind: Option<&str>, key: &str) -> Self {
        match (self, kind, key) {
            (Self::BlockStart, Some("text"), "text")
            | (Self::BlockStart, Some("thinking"), "thinking" | "signature")
            | (Self::BlockStart, Some("redacted_thinking"), "data")
            | (Self::BlockDelta, Some("text_delta"), "text")
            | (Self::BlockDelta, Some("thinking_delta"), "thinking")
            | (Self::BlockDelta, Some("signature_delta"), "signature")
            | (Self::BlockDelta, Some("input_json_delta"), "partial_json")
            | (Self::Segment, _, "text" | "thoughtSignature") => Self::GeneratedText,
            (Self::BlockStart, Some("tool_use"), "input") | (Self::FunctionCall, _, "args") => {
                Self::Arguments
            }
            (Self::Anthropic, Some("content_block_start"), "content_block") => Self::BlockStart,
            (Self::Anthropic, Some("content_block_delta"), "delta") => Self::BlockDelta,
            (Self::Anthropic, Some("message_start"), "message") => Self::Message,
            (Self::Anthropic, Some("message_delta"), "delta") => Self::MessageDelta,
            (Self::Google, _, "candidates") => Self::Candidates,
            (Self::Candidate, _, "content") => Self::Content,
            (Self::Content, _, "parts") => Self::Parts,
            (Self::Segment, _, "functionCall") => Self::FunctionCall,
            (Self::Anthropic, _, "type" | "index" | "usage" | "input_transformations")
            | (
                Self::Google,
                _,
                "responseId" | "modelVersion" | "promptFeedback" | "usageMetadata",
            )
            | (Self::Message, _, "id" | "model" | "usage" | "input_transformations")
            | (Self::MessageDelta, _, "stop_reason" | "stop_details")
            | (Self::BlockStart | Self::BlockDelta, _, "type")
            | (Self::Candidate, _, "finishReason") => Self::Field,
            (_, _, "sdkHttpResponse") => Self::SdkResponse,
            (Self::SdkResponse, _, "headers") => Self::Headers,
            _ => Self::Metadata,
        }
    }
}

impl CredentialPublication {
    pub(crate) fn provider_event(&self, source: ProviderEvent<'_>) -> Value {
        let (event, root) = match source {
            ProviderEvent::Google(event) => (event, Part::Google),
            ProviderEvent::Anthropic { event, sse, end } => {
                if matches!(self.record_cut(sse, end), RecordCut::Data) {
                    return Value::from("<redacted>");
                }
                let kind = event.get("type").and_then(Value::as_str);
                let root = if kind == sse.event.as_deref() {
                    Part::Anthropic
                } else {
                    Part::Metadata
                };
                (event, root)
            }
        };
        self.event_part(event, root)
    }

    pub(super) fn redact_metadata(&self, value: &mut Value) {
        if self.verify_containers {
            *value = self.event_part(value, Part::Metadata);
        } else {
            self.matcher.redact_json(value);
        }
    }

    fn event_part(&self, value: &Value, part: Part) -> Value {
        let copy = match (value, part) {
            (Value::String(_), Part::GeneratedText) | (Value::Object(_), Part::Arguments) => {
                value.clone()
            }
            (Value::Array(items), Part::Candidates) => {
                return self.content_list(items, Part::Candidate);
            }
            (Value::Array(items), Part::Parts) => return self.content_list(items, Part::Segment),
            (Value::Array(items), _) => Value::Array(
                items
                    .iter()
                    .map(|item| self.event_part(item, Part::Metadata))
                    .collect(),
            ),
            (Value::Object(fields), _) => self.event_object(fields, part),
            _ => {
                let mut copy = value.clone();
                self.matcher.redact_json(&mut copy);
                return copy;
            }
        };
        // Check bottom-up so an unsafe container loses only its own field.
        // Never render an envelope that can contain generated model output.
        if self.verify_containers
            && (copy.is_array() || matches!(part, Part::Field | Part::Metadata))
            && !self.safe_container(&copy)
        {
            return Value::from("<redacted>");
        }
        copy
    }

    fn content_list(&self, items: &[Value], element: Part) -> Value {
        let mut copy: Vec<_> = items
            .iter()
            .map(|item| self.event_part(item, element))
            .collect();
        // Only objects can hold generated parts. Check adjacent malformed
        // entries together without inspecting the content on either side.
        if !self.verify_containers {
            return Value::Array(copy);
        }
        for run in copy
            .split_mut(Value::is_object)
            .filter(|run| !run.is_empty())
        {
            if !self.safe_container(&Value::Array(run.to_vec())) {
                run.fill(Value::from("<redacted>"));
            }
        }
        Value::Array(copy)
    }

    fn safe_container(&self, value: &Value) -> bool {
        crate::json::to_string(value).is_ok_and(|text| !self.matcher.contains_form(&text))
            && !self.matcher.contains_form(&value.to_string())
            && !self.matcher.contains_form(&format!("{value:?}"))
    }

    fn event_object(&self, fields: &Map<String, Value>, part: Part) -> Value {
        let kind = fields.get("type").and_then(Value::as_str);
        let mut copy = Map::with_capacity(fields.len());
        for (key, entry) in fields {
            let child = part.child(kind, key);
            let mut name = key.clone();
            if matches!(part, Part::Headers) {
                self.header_names.redact_field(&mut name);
            }
            if matches!(child, Part::Metadata) {
                self.matcher.redact_field(&mut name);
            }
            copy.insert(name, self.event_part(entry, child));
        }
        Value::Object(copy)
    }
}
