//! Shared Responses stream folding (`processResponsesStream` in upstream
//! `openai-responses-shared.ts`): SDK record iteration, raw event hooks,
//! output blocks, usage, signatures and terminal errors.
//!
//! Both the `OpenAI` Responses adapter and the Azure `OpenAI` Responses adapter
//! fold the same wire events through this state.

use std::collections::{BTreeMap, HashMap};

use futures::StreamExt;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::ServiceTier;
use crate::api::constrained_sampling::GrammarToolInputJsonBuffer;
use crate::api::openai_sdk::{SdkError, SdkRecord, read_record};
use crate::api::stream_support::{closed, send};
use crate::auth::redact::Published;
use crate::cost::calculate_cost;
use crate::http::error_body::{NormalizedProviderError, format_provider_error};
use crate::http::sse::{EndOfStream, SseEventStream};
use crate::json::is_truthy;
use crate::json::streaming::ToolCallArgumentsStream;
use crate::options::StreamOptions;
use crate::stream::{AssistantStreamSender, DoneReason, Metadata};
use crate::types::content::{
    AssistantContentBlock, StopReason, TextContent, ThinkingContent, ToolCall,
};
use crate::types::model::Model;
use crate::types::usage::Usage;

/// `processResponsesStream`: the event loop and its end-of-stream checks.
pub(crate) async fn process(
    mut state: ResponsesState<'_>,
    response: reqwest::Response,
    signal: &CancellationToken,
    sender: &mut AssistantStreamSender,
    base: &StreamOptions,
) -> Result<DoneReason, String> {
    let mut events = SseEventStream::new(response.bytes_stream(), EndOfStream::Flush);
    loop {
        // An abort ends the SDK's iteration quietly; the checks below report it.
        let next = tokio::select! {
            biased;
            () = signal.cancelled() => break,
            next = events.next() => next,
        };
        let Some(next) = next else { break };
        let sse = next.map_err(|error| error.to_string())?;
        let model = state.model;
        let event = match read_record(&sse).map_err(|error| {
            let hint = stream_hint(model, &error.original().message);
            error.normalized(sender.redactor()).0.message + hint
        })? {
            SdkRecord::Done => break,
            SdkRecord::Skip => continue,
            SdkRecord::Data(event) => event,
        };
        crate::api::stream_support::on_provider_stream_event(base, &event, state.model).await;
        match event.get("type").and_then(Value::as_str) {
            Some("error" | "response.failed") => return Err(state.failed(&event, sender).await?),
            Some("response.created") => {
                if let Some(id) = event.pointer("/response/id").and_then(Value::as_str) {
                    let ([id], _) = sender.redactor().publish([id], Value::Null);
                    send(sender, id.id()).await?;
                }
            }
            _ => state.apply(&event, sender).await?,
        }
    }
    if state.stop_reason == StopReason::Pending {
        return Err(String::from(
            "OpenAI Responses stream ended before a terminal response event",
        ));
    }
    // The agent runs every tool call in the final message; one whose
    // `output_item.done` never arrived may carry cut-off arguments.
    if state.stop_reason == StopReason::ToolUse
        && let Some((name, id)) = state.unfinished.first()
    {
        let hint = stream_hint(state.model, &format!("{name} ({id})"));
        let ([name, id], _) = sender.redactor().publish([name, id], Value::Null);
        return Err(name.render(|name| {
            format!(
                "OpenAI Responses stream completed with an unfinished tool call: {name} ({})",
                id.text()
            )
        }) + hint);
    }
    if signal.is_cancelled() {
        return Err("Request was aborted".into());
    }
    match state.stop_reason {
        StopReason::Error | StopReason::Aborted => Err(state.error_message.map_or_else(
            || "An unknown error occurred".into(),
            |(msg, hint)| msg.text() + hint,
        )),
        StopReason::Length => Ok(DoneReason::Length),
        StopReason::ToolUse => Ok(DoneReason::ToolUse),
        _ => Ok(DoneReason::Stop),
    }
}

fn stream_hint(model: &Model, message: &str) -> &'static str {
    if model.api.as_str() == "openai-responses" {
        super::stream::usage_limit_hint(message)
    } else {
        ""
    }
}

/// pi's `catch` for an SDK error: `formatProviderError` with the provider's
/// `API error` prefix.
pub(crate) fn catch_message(
    error: SdkError<'_>,
    model: &Model,
    redactor: &crate::auth::redact::CredentialRedactor,
) -> String {
    format_error(&error.normalized(redactor).0, model)
}

pub(super) fn format_error(error: &NormalizedProviderError, model: &Model) -> String {
    let provider = model.provider.as_str();
    let name = if provider == "openai" {
        "OpenAI"
    } else if provider == "azure" {
        "Azure OpenAI"
    } else {
        provider
    };
    format_provider_error(error, Some(&format!("{name} API error")))
}

/// The stream state of a tool call, kept off the content block.
#[derive(Debug)]
enum ToolInput {
    /// JSON arguments, folded by the sender.
    Json,
    /// A grammar tool's input, sent as JSON arguments text.
    Custom {
        property: String,
        buffer: GrammarToolInputJsonBuffer,
        /// JSON text of the item's initial input, sent with the first piece.
        unsent: String,
        /// A piece has been sent; before that the block shows its
        /// `{property: input}` placeholder.
        sent: bool,
    },
}

/// An output item being streamed, by `output_index`.
#[derive(Debug)]
enum Slot {
    Thinking {
        index: usize,
        thinking: String,
    },
    Text {
        index: usize,
        text: String,
    },
    ToolCall {
        index: usize,
        call: Box<ToolCall>,
        input: ToolInput,
    },
}

/// A finished reasoning block, kept for the terminal signature backfill.
#[derive(Debug)]
struct Reasoning {
    index: usize,
    thinking: String,
    signature: String,
}

/// Upstream's `output` fields plus the streaming slots.
pub(crate) struct ResponsesState<'a> {
    model: &'a Model,
    grammar_properties: &'a BTreeMap<String, String>,
    service_tier: Option<ServiceTier>,
    service_tier_pricing: bool,
    /// Keyed like upstream's `Map`: a missing `output_index` is a key too.
    slots: HashMap<Option<u64>, Slot>,
    /// Tool calls whose `output_item.done` has not arrived, in start order.
    unfinished: Vec<(String, String)>,
    reasoning_by_id: HashMap<String, Reasoning>,
    has_tool_calls: bool,
    stop_reason: StopReason,
    error_message: Option<(Published<String>, &'static str)>,
}

impl<'a> ResponsesState<'a> {
    pub(crate) fn new(
        model: &'a Model,
        grammar_properties: &'a BTreeMap<String, String>,
        service_tier: Option<ServiceTier>,
    ) -> Self {
        Self::with_pricing(model, grammar_properties, service_tier, true)
    }

    /// Azure shares the fold without upstream's service-tier pricing callback.
    pub(crate) fn without_service_tier_pricing(
        model: &'a Model,
        grammar_properties: &'a BTreeMap<String, String>,
    ) -> Self {
        Self::with_pricing(model, grammar_properties, None, false)
    }

    fn with_pricing(
        model: &'a Model,
        grammar_properties: &'a BTreeMap<String, String>,
        service_tier: Option<ServiceTier>,
        service_tier_pricing: bool,
    ) -> Self {
        Self {
            model,
            grammar_properties,
            service_tier,
            service_tier_pricing,
            slots: HashMap::new(),
            unfinished: Vec::new(),
            reasoning_by_id: HashMap::new(),
            has_tool_calls: false,
            stop_reason: StopReason::Pending,
            error_message: None,
        }
    }

    /// Fold one Responses stream event.
    async fn apply(
        &mut self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        let key = event.get("output_index").and_then(Value::as_u64);
        let text = |name: &str| event.get(name).and_then(Value::as_str).unwrap_or_default();
        match event.get("type").and_then(Value::as_str) {
            Some("response.output_item.added") => {
                if let Some(item) = event.get("item") {
                    self.create_slot(key, item, sender).await?;
                }
            }
            Some("response.reasoning_summary_text.delta" | "response.reasoning_text.delta") => {
                self.thinking_delta(key, text("delta"), sender).await?;
            }
            Some("response.reasoning_summary_part.done") => {
                self.thinking_delta(key, "\n\n", sender).await?;
            }
            Some("response.output_text.delta" | "response.refusal.delta") => {
                if let Some(Slot::Text { index, text: block }) = self.slots.get_mut(&key) {
                    let delta = text("delta");
                    block.push_str(delta);
                    sender
                        .text_delta(*index, delta)
                        .await
                        .map_err(|_| closed())?;
                }
            }
            Some("response.function_call_arguments.delta") => {
                if let Some(Slot::ToolCall {
                    index,
                    input: ToolInput::Json,
                    ..
                }) = self.slots.get(&key)
                {
                    sender
                        .toolcall_delta(*index, text("delta"))
                        .await
                        .map_err(|_| closed())?;
                }
            }
            Some("response.function_call_arguments.done") => {
                if let Some(Slot::ToolCall {
                    index,
                    input: ToolInput::Json,
                    ..
                }) = self.slots.get(&key)
                {
                    sender
                        .toolcall_replace(*index, text("arguments"))
                        .await
                        .map_err(|_| closed())?;
                }
            }
            Some("response.custom_tool_call_input.delta") => {
                if let Some(Slot::ToolCall { index, call, input }) = self.slots.get_mut(&key) {
                    let piece = input.append(text("delta"))?;
                    send_piece(sender, *index, call, input, piece).await?;
                }
            }
            Some("response.custom_tool_call_input.done") => {
                if let Some(Slot::ToolCall { index, call, input }) = self.slots.get_mut(&key) {
                    let piece = input.close(event.get("input").and_then(Value::as_str))?;
                    send_piece(sender, *index, call, input, piece).await?;
                }
            }
            Some("response.output_item.done") => {
                if let Some(item) = event.get("item") {
                    self.item_done(key, item, sender).await?;
                }
            }
            Some("response.completed" | "response.incomplete") => {
                let response = event.get("response").unwrap_or(&Value::Null);
                self.finalize(response, sender).await?;
            }
            _ => {}
        }
        Ok(())
    }

    async fn thinking_delta(
        &mut self,
        key: Option<u64>,
        delta: &str,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        if let Some(Slot::Thinking { index, thinking }) = self.slots.get_mut(&key) {
            thinking.push_str(delta);
            sender
                .thinking_delta(*index, delta)
                .await
                .map_err(|_| closed())?;
        }
        Ok(())
    }

    /// `createSlot`: open the block of an output item; unknown item types
    /// get none.
    async fn create_slot(
        &mut self,
        key: Option<u64>,
        item: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        let field = |name: &str| item.get(name).and_then(Value::as_str);
        let slot = match field("type") {
            Some("reasoning") => Slot::Thinking {
                index: sender.thinking_start().await.map_err(|_| closed())?,
                thinking: String::new(),
            },
            Some("message") => Slot::Text {
                index: sender.text_start().await.map_err(|_| closed())?,
                text: String::new(),
            },
            Some("function_call") => {
                let arguments = field("arguments").map_or_else(Map::new, initial_arguments);
                let call = tool_call(item, arguments);
                let index = sender
                    .toolcall_start(call.clone())
                    .await
                    .map_err(|_| closed())?;
                if let Some(argument_text) = field("arguments").filter(|text| !text.is_empty()) {
                    sender
                        .toolcall_arguments(index, argument_text)
                        .await
                        .map_err(|_| closed())?;
                }
                self.start_tool_call(&call);
                Slot::ToolCall {
                    index,
                    call: Box::new(call),
                    input: ToolInput::Json,
                }
            }
            Some("custom_tool_call") => {
                // `"input"` only stashes the input of a tool the model made up.
                let property = self
                    .grammar_properties
                    .get(field("name").unwrap_or_default())
                    .cloned()
                    .unwrap_or_else(|| String::from("input"));
                let initial = field("input").unwrap_or_default();
                let mut buffer = GrammarToolInputJsonBuffer::default();
                let unsent = buffer
                    .append_delta(&property, initial)
                    .map_err(|error| error.to_string())?
                    .unwrap_or_default();
                let mut arguments = Map::new();
                arguments.insert(property.clone(), Value::from(initial));
                let call = tool_call(item, arguments);
                let index = sender
                    .toolcall_start(call.clone())
                    .await
                    .map_err(|_| closed())?;
                self.start_tool_call(&call);
                Slot::ToolCall {
                    index,
                    call: Box::new(call),
                    input: ToolInput::Custom {
                        property,
                        buffer,
                        unsent,
                        sent: false,
                    },
                }
            }
            _ => return Ok(()),
        };
        self.slots.insert(key, slot);
        Ok(())
    }

    fn start_tool_call(&mut self, call: &ToolCall) {
        self.has_tool_calls = true;
        self.unfinished.push((call.name.clone(), call.id.clone()));
    }

    /// `response.output_item.done`: the item's authoritative content ends
    /// its block; a block that never started starts here.
    async fn item_done(
        &mut self,
        key: Option<u64>,
        item: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        if !self.slots.contains_key(&key) {
            self.create_slot(key, item, sender).await?;
        }
        let kind = item.get("type").and_then(Value::as_str);
        let matches = matches!(
            (kind, self.slots.get(&key)),
            (Some("reasoning"), Some(Slot::Thinking { .. }))
                | (Some("message"), Some(Slot::Text { .. }))
                | (
                    Some("function_call"),
                    Some(Slot::ToolCall {
                        input: ToolInput::Json,
                        ..
                    })
                )
                | (
                    Some("custom_tool_call"),
                    Some(Slot::ToolCall {
                        input: ToolInput::Custom { .. },
                        ..
                    })
                )
        );
        if !matches {
            return Ok(());
        }
        let Some(slot) = self.slots.remove(&key) else {
            return Ok(());
        };
        match slot {
            Slot::Thinking { index, thinking } => {
                self.reasoning_done(index, thinking, item, sender).await
            }
            Slot::Text { index, .. } => {
                let block = TextContent {
                    text: message_text(item),
                    text_signature: Some(text_signature(item)?),
                };
                sender.text_end(index, block).await.map_err(|_| closed())
            }
            Slot::ToolCall {
                index,
                mut call,
                mut input,
            } => {
                // The item's arguments replace the streamed text; a grammar
                // call closes with the provider's final input.
                let arguments = item.get("arguments").and_then(Value::as_str);
                match (&input, arguments) {
                    (ToolInput::Json, Some(arguments)) if !arguments.is_empty() => sender
                        .toolcall_arguments(index, arguments)
                        .await
                        .map_err(|_| closed())?,
                    (ToolInput::Json, _) => {}
                    (ToolInput::Custom { .. }, _) => {
                        let piece = input.close(item.get("input").and_then(Value::as_str))?;
                        send_piece(sender, index, &call, &mut input, piece).await?;
                    }
                }
                if let Some(namespace) = item.get("namespace").and_then(Value::as_str) {
                    call.namespace = Some(namespace.to_owned());
                    sender
                        .toolcall_fields(index, (*call).clone())
                        .await
                        .map_err(|_| closed())?;
                }
                if let Some(position) = self
                    .unfinished
                    .iter()
                    .position(|(name, id)| *name == call.name && *id == call.id)
                {
                    self.unfinished.remove(position);
                }
                sender.toolcall_end(index).await.map_err(|_| closed())
            }
        }
    }

    /// A reasoning item's summary (else its reasoning text) ends the block;
    /// the whole item is the signature replayed on the next turn.
    async fn reasoning_done(
        &mut self,
        index: usize,
        streamed: String,
        item: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        let joined = |name: &str| {
            item.get(name)
                .and_then(Value::as_array)
                .map_or_default(|parts| {
                    parts
                        .iter()
                        .map(|part| part.get("text").and_then(Value::as_str).unwrap_or_default())
                        .collect::<Vec<_>>()
                        .join("\n\n")
                })
        };
        let summary = joined("summary");
        let content = joined("content");
        let thinking = [summary, content]
            .into_iter()
            .find(|text| !text.is_empty())
            .unwrap_or(streamed);
        let signature = crate::json::to_string(item).map_err(|error| error.to_string())?;
        self.reasoning_by_id.insert(
            js_template(item.get("id")),
            Reasoning {
                index,
                thinking: thinking.clone(),
                signature: signature.clone(),
            },
        );
        let block = ThinkingContent {
            thinking,
            thinking_signature: Some(signature),
            redacted: None,
        };
        sender
            .thinking_end(index, block)
            .await
            .map_err(|_| closed())
    }

    /// `finalizeResponse`: backfill reasoning signatures, then the response
    /// id, usage, service-tier pricing and stop reason.
    async fn finalize(
        &mut self,
        response: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        self.backfill_reasoning_signatures(response, sender).await?;
        let id = response
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty());
        let status = response.get("status").and_then(Value::as_str);
        let reason = response
            .pointer("/incomplete_details/reason")
            .and_then(Value::as_str)
            .filter(|reason| !reason.is_empty());
        let hint_source = match status {
            Some("incomplete") => reason,
            _ => status,
        };
        let hint = stream_hint(self.model, hint_source.unwrap_or_default());
        let fields = [id, status, reason].map(Option::unwrap_or_default);
        let ([safe_id, safe_status, safe_reason], _) =
            sender.redactor().publish(fields, Value::Null);
        if id.is_some() {
            send(sender, safe_id.id()).await?;
        }
        let mut usage = response
            .get("usage")
            .filter(|usage| is_truthy(usage))
            .map_or_default(parse_usage);
        calculate_cost(self.model, &mut usage);
        if self.service_tier_pricing {
            let tier = response
                .get("service_tier")
                .and_then(Value::as_str)
                .or_else(|| self.service_tier.map(ServiceTier::as_str));
            apply_service_tier_pricing(&mut usage, tier, self.model);
        }
        send(sender, Metadata::Usage(usage)).await?;

        // An incomplete response keeps the provider's reason, so output
        // truncation and content filtering stay distinct.
        if reason.is_some() {
            let prefix =
                status.map_or_else(|| "undefined".to_owned(), |_| safe_status.clone().text());
            send(
                sender,
                safe_reason.clone().map(|s| format!("{prefix}.{s}")).stop(),
            )
            .await?;
        } else if status.is_some() {
            send(sender, safe_status.clone().stop()).await?;
        }
        self.error_message = None;
        self.stop_reason = match status {
            None | Some("completed" | "in_progress" | "queued") => {
                if self.has_tool_calls {
                    StopReason::ToolUse
                } else {
                    StopReason::Stop
                }
            }
            Some("incomplete") if reason == Some("max_output_tokens") => StopReason::Length,
            Some("incomplete") => {
                self.error_message = Some((
                    safe_reason.map(|s| match reason {
                        Some(_) => format!("Response incomplete: {s}"),
                        None => "Response incomplete without a provider reason".into(),
                    }),
                    hint,
                ));
                StopReason::Error
            }
            Some("failed" | "cancelled") => StopReason::Error,
            _ => return Err(safe_status.render(|s| format!("Unhandled stop reason: {s}")) + hint),
        };
        Ok(())
    }

    /// Azure `OpenAI` can omit `encrypted_content` from
    /// `output_item.done` and send it only in the terminal response; it is
    /// copied into the stored signature so `store: false` replay stays
    /// stateless.
    async fn backfill_reasoning_signatures(
        &mut self,
        response: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        let items = response.get("output").and_then(Value::as_array);
        for item in items.into_iter().flatten() {
            let Some(encrypted) = item
                .get("encrypted_content")
                .filter(|content| is_truthy(content))
                .filter(|_| item.get("type").and_then(Value::as_str) == Some("reasoning"))
            else {
                continue;
            };
            let Some(reasoning) = self.reasoning_by_id.get_mut(&js_template(item.get("id"))) else {
                continue;
            };
            let mut stored: Map<String, Value> =
                crate::json::from_str(&reasoning.signature).map_err(|error| error.to_string())?;
            if stored.get("encrypted_content").is_some_and(is_truthy) {
                continue;
            }
            stored.insert("encrypted_content".into(), encrypted.clone());
            reasoning.signature =
                crate::json::to_string(&stored).map_err(|error| error.to_string())?;
            let block = ThinkingContent {
                thinking: reasoning.thinking.clone(),
                thinking_signature: Some(reasoning.signature.clone()),
                redacted: None,
            };
            sender
                .patch(reasoning.index, AssistantContentBlock::Thinking(block))
                .await
                .map_err(|_| closed())?;
        }
        Ok(())
    }

    /// `response.failed`: the raw status, then the provider's error text.
    async fn failed(
        &self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<String, String> {
        let direct = event.get("type").and_then(Value::as_str) == Some("error");
        let response = event.get("response").unwrap_or(&Value::Null);
        let status = response
            .get("status")
            .and_then(Value::as_str)
            .filter(|_| !direct);
        let error = if direct {
            Some(event)
        } else {
            response.get("error").filter(|v| is_truthy(v))
        };
        let field = |key| error?.get(key).filter(|v| direct || is_truthy(v));
        let code = field("code");
        let message = field("message");
        let reason = response
            .pointer("/incomplete_details/reason")
            .filter(|v| error.is_none() && is_truthy(v));
        let fields = serde_json::json!([code, message, reason]);
        let render = |v: &Value| match error {
            Some(_) if direct => format!(
                "Error Code {}: {}",
                js_template(code.and_then(|_| v.get(0))),
                js_template(message.and_then(|_| v.get(1)))
            ),
            Some(_) => format!(
                "{}: {}",
                code.map_or_else(|| "unknown".into(), |_| js_template(v.get(0))),
                message.map_or_else(|| "no message".into(), |_| js_template(v.get(1)))
            ),
            None if reason.is_some() => format!("incomplete: {}", js_template(v.get(2))),
            None => "Unknown error (no error details in response)".into(),
        };
        let hint = stream_hint(self.model, &render(&fields));
        let ([stop], safe) = sender
            .redactor()
            .publish([status.unwrap_or_default()], fields);
        if status.is_some() {
            send(sender, stop.stop()).await?;
        }
        Ok(safe.render(|v| render(&v)) + hint)
    }
}

impl ToolInput {
    /// `appendCustomInput`: the JSON piece for a grammar input delta.
    fn append(&mut self, delta: &str) -> Result<Option<String>, String> {
        let Self::Custom {
            property,
            buffer,
            unsent,
            ..
        } = self
        else {
            return Ok(None);
        };
        let piece = buffer
            .append_delta(property, delta)
            .map_err(|error| error.to_string())?;
        Ok(take_unsent(unsent, piece))
    }

    /// `closeCustomInput`: the closing JSON piece, with the provider's final
    /// input when it sent one.
    fn close(&mut self, final_input: Option<&str>) -> Result<Option<String>, String> {
        let Self::Custom {
            property,
            buffer,
            unsent,
            ..
        } = self
        else {
            return Ok(None);
        };
        let piece = buffer
            .close(property, final_input)
            .map_err(|error| error.to_string())?;
        Ok(take_unsent(unsent, piece))
    }
}

/// `sendCustomInput`: the initial input's JSON goes out with the first piece.
fn take_unsent(unsent: &mut String, piece: Option<String>) -> Option<String> {
    if unsent.is_empty() {
        return piece;
    }
    let mut sent = std::mem::take(unsent);
    sent.push_str(&piece.unwrap_or_default());
    Some(sent)
}

/// Send a grammar call's JSON piece; before the first one the block's
/// `{property: input}` placeholder is emptied, so the folded text parses
/// to `{property: input}` like upstream's block.
async fn send_piece(
    sender: &mut AssistantStreamSender,
    index: usize,
    call: &ToolCall,
    input: &mut ToolInput,
    piece: Option<String>,
) -> Result<(), String> {
    let Some(piece) = piece else {
        return Ok(());
    };
    if let ToolInput::Custom { sent, .. } = input
        && !*sent
    {
        *sent = true;
        let block = ToolCall {
            arguments: Map::new(),
            ..call.clone()
        };
        sender
            .patch(index, AssistantContentBlock::ToolCall(block))
            .await
            .map_err(|_| closed())?;
    }
    sender
        .toolcall_delta(index, &piece)
        .await
        .map_err(|_| closed())
}

/// Parse an item's initial argument text with the streaming parser, the
/// partial value upstream's `args.append(item.arguments)` puts on the block.
fn initial_arguments(text: &str) -> Map<String, Value> {
    let mut stream = ToolCallArgumentsStream::new();
    let mut value = Value::Object(Map::new());
    for change in stream.append(text) {
        change.apply(&mut value);
    }
    value.as_object().cloned().unwrap_or_default()
}

/// A tool call block for a function or custom call item: `call_id|id`.
fn tool_call(item: &Value, arguments: Map<String, Value>) -> ToolCall {
    ToolCall {
        id: format!(
            "{}|{}",
            js_template(item.get("call_id")),
            js_template(item.get("id"))
        ),
        name: item
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        arguments,
        thought_signature: None,
        namespace: item
            .get("namespace")
            .and_then(Value::as_str)
            .map(str::to_owned),
        arguments_error: None,
    }
}

/// A message item's text: output text and refusals, joined.
fn message_text(item: &Value) -> String {
    item.get("content")
        .and_then(Value::as_array)
        .map_or_default(|parts| {
            parts
                .iter()
                .map(|part| {
                    let field = if part.get("type").and_then(Value::as_str) == Some("output_text") {
                        "text"
                    } else {
                        "refusal"
                    };
                    part.get(field).and_then(Value::as_str).unwrap_or_default()
                })
                .collect::<String>()
        })
}

/// `encodeTextSignatureV1`: the item id and phase.
fn text_signature(item: &Value) -> Result<String, String> {
    let mut payload = Map::new();
    payload.insert("v".into(), Value::from(1));
    if let Some(id) = item.get("id").filter(|id| !id.is_null()) {
        payload.insert("id".into(), id.clone());
    }
    if let Some(phase) = item.get("phase").filter(|phase| is_truthy(phase)) {
        payload.insert("phase".into(), phase.clone());
    }
    crate::json::to_string(&payload).map_err(|error| error.to_string())
}

/// Responses usage to pi's: input excludes cached and cache-write tokens,
/// which `input_tokens` includes.
fn parse_usage(raw: &Value) -> Usage {
    let count = |pointer: &str| raw.pointer(pointer).and_then(Value::as_u64).unwrap_or(0);
    let cache_read = count("/input_tokens_details/cached_tokens");
    let cache_write = count("/input_tokens_details/cache_write_tokens");
    Usage {
        input: count("/input_tokens")
            .saturating_sub(cache_read)
            .saturating_sub(cache_write),
        output: count("/output_tokens"),
        cache_read,
        cache_write,
        total_tokens: count("/total_tokens"),
        reasoning: Some(count("/output_tokens_details/reasoning_tokens")),
        ..Usage::default()
    }
}

/// `applyServiceTierPricing`: flex costs half, priority and fast double
/// (2.5x on `gpt-5.5`).
fn apply_service_tier_pricing(usage: &mut Usage, tier: Option<&str>, model: &Model) {
    let multiplier = match tier {
        Some("flex") => 0.5,
        Some("priority" | "fast") if model.id == "gpt-5.5" => 2.5,
        Some("priority" | "fast") => 2.0,
        _ => return,
    };
    let cost = &mut usage.cost;
    cost.input *= multiplier;
    cost.output *= multiplier;
    cost.cache_read *= multiplier;
    cost.cache_write *= multiplier;
    cost.total = cost.input + cost.output + cost.cache_read + cost.cache_write;
}

/// A JSON value as a JavaScript template literal renders it.
fn js_template(value: Option<&Value>) -> String {
    match value {
        None => String::from("undefined"),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Object(_)) => String::from("[object Object]"),
        Some(other) => crate::json::to_string(other).unwrap_or_default(),
    }
}
