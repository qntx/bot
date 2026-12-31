// Ported from earendil-works/pi packages/ai/src/api/google-interactions.ts (MIT).
use std::collections::HashMap;

use futures::TryStreamExt;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::super::stream_support::{bounded_sse, on_provider_stream_event};
use crate::auth::redact::ReplayFragment;
use crate::json::is_truthy;
use crate::options::StreamOptions;
use crate::stream::{AssistantStreamSender, DoneReason, Metadata};
use crate::types::content::{AssistantContentBlock, TextContent, ThinkingContent, ToolCall};
use crate::types::model::Model;

/// Fold one successful SSE response through pi's `StepConverter`.
pub(super) async fn fold_response(
    response: reqwest::Response,
    model: &Model,
    base: &StreamOptions,
    signal: &CancellationToken,
    sender: &mut AssistantStreamSender,
) -> Result<DoneReason, String> {
    let mut converter = StepConverter::default();
    let mut events = bounded_sse(response, "Google Interactions");
    while let Some(event) = events.try_next().await? {
        if event.data.is_empty() || event.data == "[DONE]" {
            continue;
        }
        let (parsed, frame) = crate::json::from_str_with_source::<Value>(&event.data)
            .map_err(|error| error.to_string())?;
        on_provider_stream_event(base, &parsed, model).await;
        // A hook can cancel and return ready in the same poll as the terminal frame.
        if signal.is_cancelled() {
            return Err(String::from("This operation was aborted"));
        }
        converter.handle(&parsed, &frame, model, sender).await?;
        if converter.status.is_some() {
            break;
        }
    }
    let Some(status) = converter.status else {
        return Err(String::from(
            "Google stream ended before interaction.completed",
        ));
    };
    // A completed interaction need not include a stop for every thought.
    for block in converter.blocks.into_values() {
        if let OpenBlock::Thinking {
            index,
            thinking,
            signature: pending @ Signature::Pending(_),
        } = block
        {
            let content = pending.finish(sender).content(thinking);
            sender
                .patch(index, AssistantContentBlock::Thinking(content))
                .await
                .map_err(|_| super::stream_support::closed())?;
        }
    }
    if let Some(raw) = status.as_str() {
        sender
            .metadata(Metadata::RawStopReason(raw.to_owned()))
            .await
            .map_err(|_| super::stream_support::closed())?;
    }
    match status.as_str() {
        Some("completed") => Ok(DoneReason::Stop),
        Some("requires_action") => Ok(DoneReason::ToolUse),
        Some("incomplete") => Ok(DoneReason::Length),
        _ => Err(format!(
            "Interaction ended with status {}",
            crate::json::try_js_string(&status)?
        )),
    }
}

/// The fold state upstream keeps in `StepConverter`.
#[derive(Default)]
struct StepConverter {
    blocks: HashMap<StepKey, OpenBlock>,
    next_object_key: u64,
    response_id_truthy: bool,
    status: Option<Value>,
}

/// JavaScript `Map` keys use the wire value's type and numeric value, not
/// the schema's intended integer type. Object and array keys use identity,
/// so separately parsed events can never share one.
#[derive(Eq, Hash, PartialEq)]
enum StepKey {
    Undefined,
    Null,
    Bool(bool),
    Number(u64),
    String(String),
    ObjectIdentity(u64),
}

enum OpenBlock {
    Text {
        index: usize,
        text: String,
    },
    Thinking {
        index: usize,
        thinking: String,
        signature: Signature,
    },
    ToolCall {
        index: usize,
    },
}

/// Deltas are not independently replayable: a credential can cross any
/// fragment boundary. Only publish the intact field, never a masked signature.
enum Signature {
    Ready(Option<String>),
    Pending(String),
    Withheld,
}

impl Signature {
    fn classify(value: Option<String>, sender: &AssistantStreamSender) -> Self {
        let Some(text) = value else {
            return Self::Ready(None);
        };
        match sender.redactor().replay_fragment(&text) {
            ReplayFragment::Safe => Self::Ready(Some(text)),
            ReplayFragment::Pending => Self::Pending(text),
            ReplayFragment::Withhold => Self::Withheld,
        }
    }

    fn finish(self, sender: &AssistantStreamSender) -> Self {
        match self {
            Self::Pending(value) if sender.redactor().safe_to_replay(&value) => {
                Self::Ready(Some(value))
            }
            Self::Pending(_) => Self::Withheld,
            other => other,
        }
    }

    fn content(&self, thinking: String) -> ThinkingContent {
        ThinkingContent {
            thinking,
            thinking_signature: match self {
                Self::Ready(value) => value.clone(),
                Self::Pending(_) | Self::Withheld => None,
            },
            redacted: None,
        }
    }

    async fn append(
        &mut self,
        piece: &str,
        index: usize,
        thinking: &str,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        let published = matches!(self, Self::Ready(Some(_)));
        let mut combined = match std::mem::replace(self, Self::Withheld) {
            Self::Withheld => return Ok(()),
            Self::Pending(value) | Self::Ready(Some(value)) => value,
            Self::Ready(None) => String::new(),
        };
        combined.push_str(piece);
        *self = Self::classify(Some(combined), sender);
        if published || matches!(self, Self::Ready(Some(_))) {
            sender
                .patch(
                    index,
                    AssistantContentBlock::Thinking(self.content(thinking.to_owned())),
                )
                .await
                .map_err(|_| super::stream_support::closed())?;
        }
        Ok(())
    }
}

fn number_key(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else if value.is_nan() {
        f64::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

/// Reading `.type` throws only for `undefined` and `null`; other primitive
/// values merely have no `type` property.
fn type_read_error(value: Option<&Value>) -> Option<String> {
    match value {
        None => Some(String::from(
            "Cannot read properties of undefined (reading 'type')",
        )),
        Some(Value::Null) => Some(String::from(
            "Cannot read properties of null (reading 'type')",
        )),
        _ => None,
    }
}

impl StepConverter {
    fn step_key(&mut self, value: Option<&Value>) -> StepKey {
        match value {
            None => StepKey::Undefined,
            Some(Value::Null) => StepKey::Null,
            Some(Value::Bool(value)) => StepKey::Bool(*value),
            Some(Value::Number(value)) => {
                StepKey::Number(number_key(value.as_f64().unwrap_or(f64::NAN)))
            }
            Some(Value::String(value)) => StepKey::String(value.clone()),
            Some(Value::Array(_) | Value::Object(_)) => {
                self.next_object_key = self.next_object_key.wrapping_add(1);
                StepKey::ObjectIdentity(self.next_object_key)
            }
        }
    }

    async fn handle(
        &mut self,
        event: &Value,
        frame: &str,
        model: &Model,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        if event.is_null() {
            return Err(String::from(
                "Cannot read properties of null (reading 'event_type')",
            ));
        }
        match event.get("event_type").and_then(Value::as_str) {
            Some("step.start") => {
                let key = self.step_key(event.get("index"));
                self.start(key, event.get("step"), sender).await?;
            }
            Some("step.delta") => {
                let key = self.step_key(event.get("index"));
                self.delta(key, event.get("delta"), sender).await?;
            }
            Some("step.stop") => {
                let key = self.step_key(event.get("index"));
                self.stop(key, sender).await?;
            }
            Some("interaction.completed") => {
                self.complete(event.get("interaction"), frame, model, sender)
                    .await?;
            }
            Some("error") => {
                let message = event.get("error").and_then(|error| error.get("message"));
                return Err(match message {
                    None | Some(Value::Null) => String::from("Google stream error"),
                    Some(value) => crate::json::try_js_string(value)?,
                });
            }
            _ => {}
        }
        Ok(())
    }

    async fn start(
        &mut self,
        wire_index: StepKey,
        step: Option<&Value>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        if let Some(error) = type_read_error(step) {
            return Err(error);
        }
        let Some(step_type) = step
            .and_then(|step| step.get("type"))
            .and_then(Value::as_str)
        else {
            return Ok(());
        };
        match step_type {
            "thought" => {
                let signature = step
                    .and_then(|step| step.get("signature"))
                    .and_then(Value::as_str)
                    .filter(|signature| !signature.is_empty())
                    .map(str::to_owned);
                let signature = Signature::classify(signature, sender);
                let index = sender
                    .thinking_start_with(signature.content(String::new()))
                    .await
                    .map_err(|_| super::stream_support::closed())?;
                self.blocks.insert(
                    wire_index,
                    OpenBlock::Thinking {
                        index,
                        thinking: String::new(),
                        signature,
                    },
                );
            }
            "model_output" => {
                let index = sender
                    .text_start()
                    .await
                    .map_err(|_| super::stream_support::closed())?;
                self.blocks.insert(
                    wire_index,
                    OpenBlock::Text {
                        index,
                        text: String::new(),
                    },
                );
            }
            "function_call" => {
                let identity = |key: &str| {
                    step.and_then(|step| step.get(key))
                        .and_then(Value::as_str)
                        .filter(|text| !text.is_empty() && sender.redactor().safe_to_replay(text))
                        .map(str::to_owned)
                        .ok_or("Invalid Google function call identity")
                };
                let call = ToolCall {
                    id: identity("id")?,
                    name: identity("name")?,
                    arguments: Map::new(),
                    thought_signature: None,
                    namespace: None,
                    arguments_error: None,
                };
                let index = sender
                    .toolcall_start(call)
                    .await
                    .map_err(|_| super::stream_support::closed())?;
                self.blocks
                    .insert(wire_index, OpenBlock::ToolCall { index });
            }
            _ => {}
        }
        Ok(())
    }

    async fn delta(
        &mut self,
        wire_index: StepKey,
        delta: Option<&Value>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        let Some(block) = self.blocks.get_mut(&wire_index) else {
            return Ok(());
        };
        if let Some(error) = type_read_error(delta) {
            return Err(error);
        }
        let Some(delta_type) = delta
            .and_then(|delta| delta.get("type"))
            .and_then(Value::as_str)
        else {
            return Ok(());
        };
        match (block, delta_type) {
            (OpenBlock::Text { index, text }, "text") => {
                let piece = delta
                    .and_then(|delta| delta.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                text.push_str(piece);
                sender
                    .text_delta(*index, piece)
                    .await
                    .map_err(|_| super::stream_support::closed())?;
            }
            (
                OpenBlock::Thinking {
                    index, thinking, ..
                },
                "thought_summary",
            ) => {
                let piece = delta
                    .and_then(|delta| delta.get("content"))
                    .filter(|content| content.get("type").and_then(Value::as_str) == Some("text"))
                    .and_then(|content| content.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if piece.is_empty() {
                    return Ok(());
                }
                thinking.push_str(piece);
                sender
                    .thinking_delta(*index, piece)
                    .await
                    .map_err(|_| super::stream_support::closed())?;
            }
            (
                OpenBlock::Thinking {
                    index,
                    thinking,
                    signature,
                },
                "thought_signature",
            ) => {
                let piece = delta
                    .and_then(|delta| delta.get("signature"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                signature.append(piece, *index, thinking, sender).await?;
            }
            (OpenBlock::ToolCall { index }, "arguments_delta") => {
                let piece = delta
                    .and_then(|delta| delta.get("arguments"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if piece.is_empty() {
                    return Ok(());
                }
                sender
                    .toolcall_delta(*index, piece)
                    .await
                    .map_err(|_| super::stream_support::closed())?;
            }
            _ => {}
        }
        Ok(())
    }

    async fn stop(
        &mut self,
        wire_index: StepKey,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        let Some(block) = self.blocks.remove(&wire_index) else {
            return Ok(());
        };
        match block {
            OpenBlock::Text { index, text } => {
                sender
                    .text_end(
                        index,
                        TextContent {
                            text,
                            text_signature: None,
                        },
                    )
                    .await
                    .map_err(|_| super::stream_support::closed())?;
            }
            OpenBlock::Thinking {
                index,
                thinking,
                signature,
            } => {
                let content = signature.finish(sender).content(thinking);
                sender
                    .thinking_end(index, content)
                    .await
                    .map_err(|_| super::stream_support::closed())?;
            }
            OpenBlock::ToolCall { index } => {
                sender
                    .toolcall_end(index)
                    .await
                    .map_err(|_| super::stream_support::closed())?;
            }
        }
        Ok(())
    }

    async fn complete(
        &mut self,
        interaction: Option<&Value>,
        frame: &str,
        model: &Model,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        match interaction {
            None => {
                return Err(String::from(
                    "Cannot destructure property 'status' of 'event.interaction' as it is undefined.",
                ));
            }
            Some(Value::Null) => {
                return Err(String::from(
                    "Cannot destructure property 'status' of 'event.interaction' as it is null.",
                ));
            }
            _ => {}
        }
        if !self.response_id_truthy
            && let Some(id_value) = interaction.and_then(|interaction| interaction.get("id"))
        {
            // `output.responseId ||= id`: once a truthy value is present,
            // later completed frames cannot replace it. Only string values
            // are representable in the typed metadata channel, but every
            // wire type still participates in JavaScript truthiness.
            self.response_id_truthy = is_truthy(id_value);
            if let Value::String(id) = id_value {
                sender
                    .metadata(Metadata::ResponseId(id.clone()))
                    .await
                    .map_err(|_| super::stream_support::closed())?;
            }
        }
        if interaction
            .and_then(|interaction| interaction.get("usage"))
            .is_some_and(|usage| !usage.is_null())
        {
            let usage_out = super::usage::decode(frame, model)?;
            sender
                .metadata(Metadata::Usage(usage_out))
                .await
                .map_err(|_| super::stream_support::closed())?;
        }
        if let Some(status) = interaction.and_then(|interaction| interaction.get("status")) {
            self.status = Some(status.clone());
        }
        Ok(())
    }
}
