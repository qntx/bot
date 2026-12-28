//! Native Mistral Chat Completions transport and stream fold.

use std::collections::HashMap;
use std::time::Duration;

use futures::StreamExt;
use serde::Deserialize;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::{MistralConversationsApi, MistralOptions, derive_tool_call_id};
use crate::api::stream_support::{
    STREAM_CAPACITY, closed, finish, header_pairs, initial_message, notify_response,
    on_provider_stream_event, send,
};
use crate::auth::redact::redact_api_key_and_bearer_header_values;
use crate::cost::calculate_cost;
use crate::http::client::{MAX_ERROR_BODY_BYTES, SendError, read_capped_body};
use crate::http::error_body::{MAX_PROVIDER_ERROR_BODY_CHARS, truncate_error_text};
use crate::http::sse::{EndOfStream, SseEventStream};
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::provider::ChatApi;
use crate::stream::{AssistantStream, AssistantStreamSender, DoneReason, Metadata};
use crate::text::{js_trim, sanitize_surrogates};
use crate::transcript::TranscriptContext;
use crate::types::content::{TextContent, ThinkingContent, ToolCall};
use crate::types::model::Model;
use crate::types::usage::Usage;

impl ChatApi for MistralConversationsApi {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.stream_with(
            model,
            context,
            MistralOptions {
                base: options,
                ..MistralOptions::default()
            },
        )
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        match MistralOptions::from_simple(model, &context, &options) {
            Ok(options) => self.stream_with(model, context, options),
            Err(error) => AssistantStream::failed(initial_message(model), error),
        }
    }
}

impl MistralConversationsApi {
    /// Stream a single native request with Mistral-specific reasoning and tool controls.
    ///
    /// The folded stream preserves text, thinking, interleaved tool calls and
    /// usage. The adapter sends one POST and reports redirects as errors so
    /// credentials stay on the original host. `timeout_ms` applies to response
    /// headers (60 seconds by default); the shared idle timeout and
    /// cancellation signal cover the response body. Cached prompt tokens are
    /// split into `cache_read` before cost calculation.
    #[must_use]
    pub fn stream_with(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: MistralOptions,
    ) -> AssistantStream {
        let api = self.clone();
        let initial = initial_message(model);
        let model = model.clone();
        AssistantStream::spawn(
            initial.clone(),
            STREAM_CAPACITY,
            move |mut sender| async move {
                let signal = options.base.signal.clone().unwrap_or_default();
                let outcome = tokio::select! {
                    biased;
                    () = signal.cancelled() => Err(String::from("Request was aborted")),
                    result = api.run(&model, &context, &options, &signal, &mut sender) => result,
                };
                finish(sender, outcome, signal.is_cancelled()).await;
            },
        )
        .unwrap_or_else(|error| AssistantStream::failed(initial, error.to_string()))
    }

    async fn run(
        &self,
        model: &Model,
        context: &TranscriptContext,
        options: &MistralOptions,
        signal: &CancellationToken,
        sender: &mut AssistantStreamSender,
    ) -> Result<DoneReason, String> {
        let request = self.prepare(model, context, options).await?;
        let timeout = options.base.timeout_ms.unwrap_or(60_000);
        let mut response = self
            .http
            .send_single(
                &request.url,
                &request.body.into(),
                &header_pairs(&request.headers),
                Duration::from_millis(timeout),
                signal,
            )
            .await
            .map_err(|error| match error {
                SendError::Timeout { .. } => {
                    format!("Mistral response headers timed out after {timeout}ms")
                }
                SendError::InvalidProxy { .. } => String::from("Invalid proxy URL"),
                other => other.to_string(),
            })?;
        notify_response(&options.base, &response, model).await;
        let status = response.status();
        if !status.is_success() {
            let body = read_capped_body(&mut response, MAX_ERROR_BODY_BYTES, signal)
                .await
                .map_err(|error| error.to_string())?;
            let prefix = format!("Mistral API error ({}): ", status.as_u16());
            let body = js_trim(&body);
            if !body.is_empty() {
                let detail = truncate_error_text(body, MAX_PROVIDER_ERROR_BODY_CHARS);
                sender.classify_terminal(&format!("{prefix}{detail}"));
            }
            let detail = error_detail(&response, body, &request.headers);
            return Err(format!("{prefix}{detail}"));
        }
        if matches!(status.as_u16(), 204 | 205) {
            return Err(String::from("Mistral response has no body"));
        }
        sender.start().await.map_err(|_| closed())?;
        let mut events = SseEventStream::new(response.bytes_stream(), EndOfStream::Flush);
        let mut state = State::default();
        while let Some(event) = events.next().await {
            let event = event.map_err(|e| e.to_string())?;
            let data = match js_trim(&event.data) {
                "" => continue,
                "[DONE]" => break,
                data => data,
            };
            let mut chunk: Value = crate::json::from_str(data).map_err(|e| e.to_string())?;
            if !chunk.get("choices").is_some_and(Value::is_array) {
                return Err(invalid_event());
            }
            on_provider_stream_event(&options.base, &chunk, model).await;
            state.apply(&mut chunk, model, sender).await?;
        }
        state.finish(sender).await
    }
}

fn error_detail(response: &reqwest::Response, body: &str, headers: &Map<String, Value>) -> String {
    let status = response.status();
    if body.is_empty() {
        // Hyper stores only noncanonical HTTP/1 reason phrases. Fetch
        // exposes statusText as a ByteString, one character per byte.
        let phrase = response
            .extensions()
            .get::<hyper::ext::ReasonPhrase>()
            .map(|phrase| {
                phrase
                    .as_bytes()
                    .iter()
                    .copied()
                    .map(char::from)
                    .collect::<String>()
            });
        match phrase.as_deref().or_else(|| status.canonical_reason()) {
            None | Some("") => format!("Request failed with status {}", status.as_u16()),
            Some(text) => text.to_owned(),
        }
    } else {
        let clean = redact_api_key_and_bearer_header_values(body, headers);
        truncate_error_text(&clean, MAX_PROVIDER_ERROR_BODY_CHARS)
    }
}

fn invalid_event() -> String {
    String::from("Invalid Mistral streaming event")
}

#[derive(Deserialize)]
struct Choice {
    finish_reason: Option<String>,
    delta: Delta,
}

#[derive(Deserialize)]
struct Delta {
    content: Option<Value>,
    tool_calls: Option<Vec<Call>>,
}

#[derive(Deserialize)]
struct Call {
    id: Option<String>,
    index: Option<u64>,
    function: Function,
}

#[derive(Deserialize)]
struct Function {
    name: Option<String>,
    arguments: Option<Value>,
}

#[derive(Hash, Eq, PartialEq)]
enum CallKey {
    Index(u64),
    Id(String),
}

#[derive(Default)]
struct State {
    response_id_seen: bool,
    outcome: Option<Result<DoneReason, String>>,
    current: Option<Block>,
    tools: HashMap<CallKey, usize>,
}

enum Block {
    Text(usize, String),
    Thinking(usize, String),
}

impl State {
    async fn apply(
        &mut self,
        chunk: &mut Value,
        model: &Model,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        if !self.response_id_seen
            && let Some(id) = chunk
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
        {
            self.response_id_seen = true;
            send(sender, Metadata::ResponseId(id.to_owned())).await?;
        }
        if let Some(usage) = chunk.get("usage").filter(|usage| !usage.is_null()) {
            send(sender, Metadata::Usage(parse_usage(model, usage)?)).await?;
        }
        let Some(choice) = chunk
            .get_mut("choices")
            .and_then(|choices| choices.get_mut(0))
        else {
            return Ok(());
        };
        let choice: Choice = serde_json::from_value(choice.take()).map_err(|_| invalid_event())?;
        if let Some(reason) = choice.finish_reason.filter(|reason| !reason.is_empty()) {
            let (raw, outcome) = match reason.as_str() {
                "stop" => (reason, Ok(DoneReason::Stop)),
                "length" | "model_length" => (reason, Ok(DoneReason::Length)),
                "tool_calls" => (reason, Ok(DoneReason::ToolUse)),
                other => {
                    let message = format!("Provider stopped with: {other}");
                    (reason, Err(message))
                }
            };
            send(sender, Metadata::RawStopReason(raw)).await?;
            self.outcome = Some(outcome);
        }
        match choice.delta.content {
            Some(Value::String(text)) => self.piece(sender, false, &text).await?,
            Some(Value::Array(parts)) => {
                for part in &parts {
                    self.part(sender, part).await?;
                }
            }
            Some(_) => return Err(invalid_event()),
            None => {}
        }
        for call in choice.delta.tool_calls.into_iter().flatten() {
            self.close(sender).await?;
            self.call(sender, call).await?;
        }
        Ok(())
    }

    async fn part(
        &mut self,
        sender: &mut AssistantStreamSender,
        part: &Value,
    ) -> Result<(), String> {
        if let Some(text) = part.as_str() {
            return self.piece(sender, false, text).await;
        }
        match part.get("type").and_then(Value::as_str) {
            Some("thinking") => {
                let text: String = part
                    .get("thinking")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .collect();
                self.piece(sender, true, &text).await
            }
            Some("text") => {
                self.piece(
                    sender,
                    false,
                    part.get("text").and_then(Value::as_str).unwrap_or_default(),
                )
                .await
            }
            _ => Ok(()),
        }
    }

    async fn piece(
        &mut self,
        sender: &mut AssistantStreamSender,
        thinking: bool,
        text: &str,
    ) -> Result<(), String> {
        let text = sanitize_surrogates(text);
        if text.is_empty() {
            return Ok(());
        }
        match (&mut self.current, thinking) {
            (Some(Block::Text(index, content)), false) => {
                content.push_str(text);
                sender.text_delta(*index, text).await
            }
            (Some(Block::Thinking(index, content)), true) => {
                content.push_str(text);
                sender.thinking_delta(*index, text).await
            }
            _ => {
                self.close(sender).await?;
                if thinking {
                    let index = sender.thinking_start().await.map_err(|_| closed())?;
                    self.current = Some(Block::Thinking(index, text.to_owned()));
                    sender.thinking_delta(index, text).await
                } else {
                    let index = sender.text_start().await.map_err(|_| closed())?;
                    self.current = Some(Block::Text(index, text.to_owned()));
                    sender.text_delta(index, text).await
                }
            }
        }
        .map_err(|_| closed())
    }

    async fn close(&mut self, sender: &mut AssistantStreamSender) -> Result<(), String> {
        match self.current.take() {
            Some(Block::Text(index, text)) => {
                sender
                    .text_end(
                        index,
                        TextContent {
                            text,
                            text_signature: None,
                        },
                    )
                    .await
            }
            Some(Block::Thinking(index, thinking)) => {
                sender
                    .thinking_end(
                        index,
                        ThinkingContent {
                            thinking,
                            thinking_signature: None,
                            redacted: None,
                        },
                    )
                    .await
            }
            None => Ok(()),
        }
        .map_err(|_| closed())
    }

    async fn call(&mut self, sender: &mut AssistantStreamSender, call: Call) -> Result<(), String> {
        let id = call
            .id
            .filter(|id| !id.is_empty() && id != "null")
            .unwrap_or_else(|| {
                derive_tool_call_id(&format!("toolcall:{}", call.index.unwrap_or_default()), 0)
            });
        let key = call
            .index
            .map_or_else(|| CallKey::Id(id.clone()), CallKey::Index);
        let index = if let Some(index) = self.tools.get(&key) {
            *index
        } else {
            let index = sender
                .toolcall_start(ToolCall {
                    id,
                    name: call.function.name.ok_or_else(invalid_event)?,
                    arguments: Map::new(),
                    thought_signature: None,
                    namespace: None,
                    arguments_error: None,
                })
                .await
                .map_err(|_| closed())?;
            self.tools.insert(key, index);
            index
        };
        let args = match call.function.arguments {
            Some(Value::String(text)) => text,
            Some(value) => crate::json::to_string(&value).map_err(|e| e.to_string())?,
            None => String::from("{}"),
        };
        sender
            .toolcall_delta(index, &args)
            .await
            .map_err(|_| closed())
    }

    async fn finish(mut self, sender: &mut AssistantStreamSender) -> Result<DoneReason, String> {
        self.close(sender).await?;
        let mut indices: Vec<_> = self.tools.into_values().collect();
        indices.sort_unstable();
        for index in indices {
            sender.toolcall_end(index).await.map_err(|_| closed())?;
        }
        self.outcome
            .unwrap_or_else(|| Err(String::from("Mistral stream ended without a finish reason")))
    }
}

fn parse_usage(model: &Model, raw: &Value) -> Result<Usage, String> {
    let fields = raw.as_object().ok_or_else(invalid_event)?;
    let count = |key: &str| match fields.get(key) {
        None | Some(Value::Null) => Ok(0),
        Some(value) => value.as_u64().ok_or_else(invalid_event),
    };
    let prompt = count("prompt_tokens")?;
    let cached = [
        "/promptTokensDetails/cachedTokens",
        "/prompt_tokens_details/cached_tokens",
        "/promptTokenDetails/cachedTokens",
        "/prompt_token_details/cached_tokens",
        "/numCachedTokens",
        "/num_cached_tokens",
    ]
    .iter()
    .find_map(|key| raw.pointer(key).filter(|v| !v.is_null()))
    .and_then(Value::as_u64)
    .unwrap_or_default()
    .min(prompt);
    let output = count("completion_tokens")?;
    let total_tokens = match count("total_tokens")? {
        0 => prompt.checked_add(output).ok_or_else(invalid_event)?,
        total => total,
    };
    let mut usage = Usage {
        input: prompt - cached,
        output,
        cache_read: cached,
        total_tokens,
        ..Usage::default()
    };
    calculate_cost(model, &mut usage);
    Ok(usage)
}
