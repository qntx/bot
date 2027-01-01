// Ported from earendil-works/pi packages/ai/src/api/openai-codex-responses.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/api/openai-responses-shared.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/api/openai-responses.ts (MIT).
//! Shared Responses stream folding (`processResponsesStream` in upstream
//! `openai-responses-shared.ts`): SDK record iteration, raw event hooks,
//! output blocks, usage, signatures and terminal errors.
//!
//! `OpenAI`, Azure and Codex fold Responses events through the same state.

use std::collections::{BTreeMap, HashMap};

use futures::StreamExt;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::ServiceTier;
use crate::api::constrained_sampling::GrammarToolInputJsonBuffer;
use crate::api::openai_sdk::{SdkError, SdkRecord, read_record};
use crate::api::stream_support::{closed, send};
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
    state: &mut ResponsesState<'_>,
    response: reqwest::Response,
    signal: &CancellationToken,
    sender: &mut AssistantStreamSender,
    base: &StreamOptions,
) -> Result<(), String> {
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
        let event = match read_record(&sse)
            .map_err(|error| catch_message(&error, state.model, sender.redactor()))?
        {
            SdkRecord::Done => break,
            SdkRecord::Skip => continue,
            SdkRecord::Data(event) => event,
        };
        crate::api::stream_support::on_provider_stream_event(base, &event, state.model).await;
        state.apply(&event, sender).await?;
    }
    state.finish_checks()
}

/// pi's `catch` for an SDK error: `formatProviderError` with the provider's
/// `API error` prefix.
pub(crate) fn catch_message(
    error: &SdkError,
    model: &Model,
    redactor: &crate::auth::redact::CredentialRedactor,
) -> String {
    match error.normalized(redactor) {
        Ok(value) => format_error(&value, model),
        Err(error) => error.to_string(),
    }
}

pub(crate) fn format_error(error: &NormalizedProviderError, model: &Model) -> String {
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
    // None is permanent: a later encrypted backfill cannot restore a withheld item.
    signature: Option<String>,
}

#[derive(Clone, Copy)]
enum Provider {
    OpenAi(Option<ServiceTier>),
    Azure,
    Codex(Option<ServiceTier>),
}

impl Provider {
    const fn stream_label(self) -> &'static str {
        match self {
            Self::OpenAi(_) => "OpenAI Responses",
            Self::Azure => "Azure OpenAI Responses",
            Self::Codex(_) => "Codex",
        }
    }

    fn replay_metadata(self, value: String, sender: &AssistantStreamSender) -> Option<String> {
        (!matches!(self, Self::Codex(_)) || sender.redactor().safe_to_replay(&value))
            .then_some(value)
    }

    /// Only the call ID and name identify the invocation. The item suffix
    /// and namespace are optional replay metadata, never display strings.
    fn tool_call(self, item: &Value, sender: &AssistantStreamSender) -> Result<ToolCall, String> {
        let field = |name: &str| item.get(name).and_then(Value::as_str);
        let required = |value| {
            self.replay_metadata(value, sender)
                .ok_or_else(|| String::from("Unsafe Codex tool call identifier"))
        };
        let call_id = required(js_template(item.get("call_id")))?;
        let id = format!("{call_id}|{}", js_template(item.get("id")));
        Ok(ToolCall {
            id: self.replay_metadata(id, sender).unwrap_or(call_id),
            name: required(field("name").unwrap_or_default().to_owned())?,
            arguments: Map::new(),
            thought_signature: None,
            namespace: field("namespace")
                .and_then(|ns| self.replay_metadata(ns.to_owned(), sender)),
            arguments_error: None,
        })
    }
}

fn codex_service_tier<'a>(
    response_tier: Option<&'a str>,
    request_tier: Option<&'a str>,
) -> Option<&'a str> {
    let preserve_request =
        response_tier == Some("default") && matches!(request_tier, Some("flex" | "priority"));
    if preserve_request {
        request_tier
    } else {
        response_tier.or(request_tier)
    }
}

/// Upstream's `output` fields plus the streaming slots.
pub(crate) struct ResponsesState<'a> {
    model: &'a Model,
    grammar_properties: &'a BTreeMap<String, String>,
    provider: Provider,
    /// Keyed like upstream's `Map`: a missing `output_index` is a key too.
    slots: HashMap<Option<u64>, Slot>,
    /// Tool calls whose `output_item.done` has not arrived, in start order.
    unfinished: Vec<(String, String)>,
    reasoning_by_id: HashMap<String, Reasoning>,
    has_tool_calls: bool,
    stop_reason: StopReason,
    error_message: Option<String>,
    saw_terminal: bool,
}

impl<'a> ResponsesState<'a> {
    pub(crate) fn new(
        model: &'a Model,
        grammar_properties: &'a BTreeMap<String, String>,
        service_tier: Option<ServiceTier>,
    ) -> Self {
        Self::with_provider(model, grammar_properties, Provider::OpenAi(service_tier))
    }

    /// Azure shares the fold without upstream's service-tier pricing callback.
    pub(crate) fn without_service_tier_pricing(
        model: &'a Model,
        grammar_properties: &'a BTreeMap<String, String>,
    ) -> Self {
        Self::with_provider(model, grammar_properties, Provider::Azure)
    }

    /// Codex shares the fold, with its response-tier fallback rule.
    pub(crate) fn codex(
        model: &'a Model,
        grammar_properties: &'a BTreeMap<String, String>,
        tier: Option<ServiceTier>,
    ) -> Self {
        Self::with_provider(model, grammar_properties, Provider::Codex(tier))
    }

    fn with_provider(
        model: &'a Model,
        grammar_properties: &'a BTreeMap<String, String>,
        provider: Provider,
    ) -> Self {
        Self {
            model,
            grammar_properties,
            provider,
            slots: HashMap::new(),
            unfinished: Vec::new(),
            reasoning_by_id: HashMap::new(),
            has_tool_calls: false,
            stop_reason: StopReason::Pending,
            error_message: None,
            saw_terminal: false,
        }
    }

    /// Fold one Responses stream event.
    pub(crate) async fn apply(
        &mut self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        let key = event.get("output_index").and_then(Value::as_u64);
        let text = |name: &str| event.get(name).and_then(Value::as_str).unwrap_or_default();
        match event.get("type").and_then(Value::as_str) {
            Some("response.created") => {
                if let Some(id) = event.pointer("/response/id").and_then(Value::as_str) {
                    send(sender, Metadata::ResponseId(id.to_owned())).await?;
                }
            }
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
                if let Some(Slot::Text { index }) = self.slots.get(&key) {
                    sender
                        .text_delta(*index, text("delta"))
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
            Some("error") => {
                return Err(format!(
                    "Error Code {}: {}",
                    js_template(event.get("code")),
                    js_template(event.get("message"))
                ));
            }
            Some("response.failed") => return Err(self.failed(event, sender).await?),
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
            },
            Some("function_call") => {
                let mut call = self.provider.tool_call(item, sender)?;
                call.arguments = field("arguments").map_or_else(Map::new, initial_arguments);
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
                let mut call = self.provider.tool_call(item, sender)?;
                // `"input"` only stashes the input of a tool the model made up.
                let property = self
                    .grammar_properties
                    .get(&call.name)
                    .cloned()
                    .unwrap_or_else(|| String::from("input"));
                let initial = field("input").unwrap_or_default();
                let mut buffer = GrammarToolInputJsonBuffer::default();
                let unsent = buffer
                    .append_delta(&property, initial)
                    .map_err(|error| error.to_string())?
                    .unwrap_or_default();
                call.arguments
                    .insert(property.clone(), Value::from(initial));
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
        let started = self.slots.contains_key(&key);
        if !started {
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
            Slot::Text { index } => {
                let block = TextContent {
                    text: message_text(item),
                    text_signature: self.provider.replay_metadata(text_signature(item)?, sender),
                };
                sender.text_end(index, block).await.map_err(|_| closed())
            }
            Slot::ToolCall {
                index,
                mut call,
                mut input,
            } => {
                let fields = started
                    .then(|| self.provider.tool_call(item, sender))
                    .transpose()?;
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
                if let Some(fields) = fields
                    && item.get("namespace").is_some_and(Value::is_string)
                {
                    call.namespace = fields.namespace;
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
        let signature = self.provider.replay_metadata(signature, sender);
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
            thinking_signature: signature,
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
        self.saw_terminal = true;
        self.backfill_reasoning_signatures(response, sender).await?;
        if let Some(id) = response
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        {
            send(sender, Metadata::ResponseId(id.to_owned())).await?;
        }
        let mut usage = response
            .get("usage")
            .filter(|usage| is_truthy(usage))
            .map_or_default(parse_usage);
        calculate_cost(self.model, &mut usage);
        let response_tier = response.get("service_tier").and_then(Value::as_str);
        apply_service_tier_pricing(&mut usage, response_tier, self.model, self.provider);
        send(sender, Metadata::Usage(usage)).await?;

        // An incomplete response keeps the provider's reason, so output
        // truncation and content filtering stay distinct.
        let status = response.get("status").and_then(Value::as_str);
        let reason = response
            .pointer("/incomplete_details/reason")
            .and_then(Value::as_str)
            .filter(|reason| !reason.is_empty());
        let raw = match (status, reason) {
            (_, Some(reason)) => Some(format!("{}.{reason}", status.unwrap_or("undefined"))),
            (Some(status), None) => Some(status.to_owned()),
            (None, None) => None,
        };
        if let Some(raw) = raw {
            send(sender, Metadata::RawStopReason(raw)).await?;
        }
        let (stop_reason, error_message) = map_stop_reason(status, reason)?;
        self.stop_reason = if stop_reason == StopReason::Stop && self.has_tool_calls {
            StopReason::ToolUse
        } else {
            stop_reason
        };
        self.error_message = error_message;
        Ok(())
    }

    /// Map the final stop reason and error message to a turn outcome.
    pub(crate) fn finish_turn(self) -> Result<DoneReason, String> {
        match self.stop_reason {
            StopReason::Pending => Err(format!(
                "{} stream ended without a stop reason",
                self.provider.stream_label()
            )),
            StopReason::Aborted | StopReason::Error => Err(self
                .error_message
                .unwrap_or_else(|| String::from("An unknown error occurred"))),
            StopReason::Length => Ok(DoneReason::Length),
            StopReason::ToolUse => Ok(DoneReason::ToolUse),
            StopReason::Stop | StopReason::Deferred => Ok(DoneReason::Stop),
        }
    }

    /// Terminal-event and unfinished-tool-call validation.
    pub(crate) fn finish_checks(&self) -> Result<(), String> {
        if !self.saw_terminal {
            return Err(String::from(
                "OpenAI Responses stream ended before a terminal response event",
            ));
        }
        // The agent runs every tool call in the final message; one whose
        // `output_item.done` never arrived may carry cut-off arguments.
        if self.stop_reason == StopReason::ToolUse
            && let Some((name, id)) = self.unfinished.first()
        {
            return Err(format!(
                "OpenAI Responses stream completed with an unfinished tool call: {name} ({id})"
            ));
        }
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
            let Some(signature) = &reasoning.signature else {
                continue;
            };
            let mut stored: Map<String, Value> =
                crate::json::from_str(signature).map_err(|error| error.to_string())?;
            if stored.get("encrypted_content").is_some_and(is_truthy) {
                continue;
            }
            stored.insert("encrypted_content".into(), encrypted.clone());
            let patched = crate::json::to_string(&stored).map_err(|error| error.to_string())?;
            reasoning.signature = self.provider.replay_metadata(patched, sender);
            let block = ThinkingContent {
                thinking: reasoning.thinking.clone(),
                thinking_signature: reasoning.signature.clone(),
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
        &mut self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<String, String> {
        self.saw_terminal = true;
        let response = event.get("response").unwrap_or(&Value::Null);
        if let Some(status) = response.get("status").and_then(Value::as_str) {
            send(sender, Metadata::RawStopReason(status.to_owned())).await?;
        }
        let truthy_text = |value: Option<&Value>, fallback: &str| {
            value
                .filter(|value| is_truthy(value))
                .map_or_else(|| fallback.to_owned(), |value| js_template(Some(value)))
        };
        let reason = response
            .pointer("/incomplete_details/reason")
            .filter(|reason| is_truthy(reason));
        let unknown = || {
            reason.map_or_else(
                || String::from("Unknown error (no error details in response)"),
                |reason| format!("incomplete: {}", js_template(Some(reason))),
            )
        };
        Ok(response
            .get("error")
            .filter(|error| is_truthy(error))
            .map_or_else(unknown, |error| {
                format!(
                    "{}: {}",
                    truthy_text(error.get("code"), "unknown"),
                    truthy_text(error.get("message"), "no message")
                )
            }))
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

/// `applyServiceTierPricing`: flex costs half and priority doubles
/// (2.5x on `gpt-5.5`). `OpenAI` Responses prices `fast` like priority;
/// Codex leaves `fast` and every other tier unchanged.
fn apply_service_tier_pricing(
    usage: &mut Usage,
    response_tier: Option<&str>,
    model: &Model,
    provider: Provider,
) {
    let tier = match provider {
        Provider::Azure => None,
        Provider::OpenAi(request) => response_tier.or_else(|| request.map(ServiceTier::as_str)),
        Provider::Codex(tier) => codex_service_tier(response_tier, tier.map(ServiceTier::as_str)),
    };
    let priority_like = matches!(tier, Some("priority"))
        || (matches!(provider, Provider::OpenAi(_)) && matches!(tier, Some("fast")));
    let multiplier = match tier {
        Some("flex") => 0.5,
        _ if priority_like && model.id == "gpt-5.5" => 2.5,
        _ if priority_like => 2.0,
        _ => return,
    };
    let cost = &mut usage.cost;
    cost.input *= multiplier;
    cost.output *= multiplier;
    cost.cache_read *= multiplier;
    cost.cache_write *= multiplier;
    cost.total = cost.input + cost.output + cost.cache_read + cost.cache_write;
}

/// `mapStopReason`: a response status to pi's stop reason.
///
/// # Errors
/// Returns upstream's message for a status it does not know.
fn map_stop_reason(
    status: Option<&str>,
    incomplete_reason: Option<&str>,
) -> Result<(StopReason, Option<String>), String> {
    Ok(match status {
        None | Some("completed" | "in_progress" | "queued") => (StopReason::Stop, None),
        Some("incomplete") => match incomplete_reason {
            Some("max_output_tokens") => (StopReason::Length, None),
            Some(reason) => (
                StopReason::Error,
                Some(format!("Response incomplete: {reason}")),
            ),
            None => (
                StopReason::Error,
                Some(String::from(
                    "Response incomplete without a provider reason",
                )),
            ),
        },
        Some("failed" | "cancelled") => (StopReason::Error, None),
        Some(other) => return Err(format!("Unhandled stop reason: {other}")),
    })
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
