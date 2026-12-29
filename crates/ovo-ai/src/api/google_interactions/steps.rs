use std::collections::HashMap;

use futures::TryStreamExt;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::super::stream_support::{bounded_sse, on_provider_stream_event};
use crate::cost::calculate_cost;
use crate::json::is_truthy;
use crate::options::StreamOptions;
use crate::stream::{AssistantStreamSender, DoneReason, Metadata};
use crate::types::content::{TextContent, ThinkingContent, ToolCall};
use crate::types::model::Model;
use crate::types::usage::Usage;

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
        let parsed: Value =
            crate::json::from_str(&event.data).map_err(|error| error.to_string())?;
        on_provider_stream_event(base, &parsed, model).await;
        // A hook can cancel and return ready in the same poll as the terminal frame.
        if signal.is_cancelled() {
            return Err(String::from("This operation was aborted"));
        }
        converter.handle(&parsed, model, sender).await?;
        if converter.status.is_some() {
            break;
        }
    }
    let Some(status) = converter.status else {
        return Err(String::from(
            "Google stream ended before interaction.completed",
        ));
    };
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
            crate::json::js_string(&status)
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
        signature: Option<String>,
    },
    ToolCall {
        index: usize,
    },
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

fn decode_usage(record: &Value, model: &Model) -> Result<Usage, String> {
    let fields = record.as_object().ok_or("Invalid Google usage record")?;
    let count = |key: &str| match fields.get(key) {
        None | Some(Value::Null) => Ok(0),
        Some(value) => {
            token_count(value).ok_or_else(|| format!("Invalid Google usage count: {key}"))
        }
    };
    let cached = count("total_cached_tokens")?;
    let thought = count("total_thought_tokens")?;
    let mut usage = Usage {
        input: count("total_input_tokens")?
            .checked_sub(cached)
            .ok_or("Google cached tokens exceed input")?,
        output: count("total_output_tokens")?
            .checked_add(thought)
            .ok_or("Google output token count overflow")?,
        cache_read: cached,
        reasoning: Some(thought),
        total_tokens: count("total_tokens")?,
        ..Usage::default()
    };
    calculate_cost(model, &mut usage);
    Ok(usage)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "only integral f64s strictly below 2^64 and at least zero are converted"
)]
fn token_count(value: &Value) -> Option<u64> {
    if let Some(integer) = value.as_u64() {
        return Some(integer);
    }
    let number = value.as_f64()?;
    if (0.0..18_446_744_073_709_551_616.0).contains(&number) && number.fract() == 0.0 {
        Some(number as u64)
    } else {
        None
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
                self.complete(event.get("interaction"), model, sender)
                    .await?;
            }
            Some("error") => {
                let message = event
                    .get("error")
                    .and_then(|error| error.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or("Google stream error");
                return Err(message.to_owned());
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
                let index = sender
                    .thinking_start_with(ThinkingContent {
                        thinking: String::new(),
                        thinking_signature: signature.clone(),
                        redacted: None,
                    })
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
                let call = ToolCall {
                    id: step
                        .and_then(|step| step.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    name: step
                        .and_then(|step| step.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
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
                    thinking: _,
                    signature,
                },
                "thought_signature",
            ) => {
                let piece = delta
                    .and_then(|delta| delta.get("signature"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                signature.get_or_insert_with(String::new).push_str(piece);
                sender
                    .thinking_signature_append(*index, piece)
                    .await
                    .map_err(|_| super::stream_support::closed())?;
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
                sender
                    .thinking_end(
                        index,
                        ThinkingContent {
                            thinking,
                            thinking_signature: signature,
                            redacted: None,
                        },
                    )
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
        if let Some(usage) = interaction
            .and_then(|interaction| interaction.get("usage"))
            .filter(|usage| !usage.is_null())
        {
            let usage_out = decode_usage(usage, model)?;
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
