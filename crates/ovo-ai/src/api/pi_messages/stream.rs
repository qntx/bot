//! pi-messages SSE transport and event conversion.

use std::time::Duration;

use futures::StreamExt;
use serde::Deserialize;
use serde_json::{Map, Number, Value};
use tokio_util::sync::CancellationToken;

use super::{PiMessagesApi, PiMessagesOptions};
use crate::api::stream_support::{
    STREAM_CAPACITY, closed, header_pairs, initial_message, notify_response,
    on_provider_stream_event, send,
};
use crate::auth::redact::redact_key_and_bearer_header_values;
use crate::http::client::{MAX_ERROR_BODY_BYTES, SendError, read_capped_body};
use crate::http::sse::{EndOfStream, SseEventStream};
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::provider::ChatApi;
use crate::stream::accumulator::wall_ms;
use crate::stream::{AssistantStream, AssistantStreamSender, DoneReason, ErrorReason, Metadata};
use crate::text::{js_len, js_trim, owned_slice};
use crate::transcript::TranscriptContext;
use crate::types::content::{StopReason, TextContent, ThinkingContent, ToolCall};
use crate::types::diagnostic::{AssistantMessageDiagnostic, DiagnosticCode, DiagnosticErrorInfo};
use crate::types::model::Model;
use crate::types::usage::Usage;

impl ChatApi for PiMessagesApi {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.stream_with(
            model,
            context,
            PiMessagesOptions {
                base: options,
                ..PiMessagesOptions::default()
            },
        )
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        self.stream_with(model, context, PiMessagesOptions::from_simple(&options))
    }
}

impl PiMessagesApi {
    /// Stream one pi-messages request without retries.
    #[must_use]
    pub fn stream_with(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: PiMessagesOptions,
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
                    () = signal.cancelled() => Err(LocalFailure::new("This operation was aborted")),
                    result = api.run(&model, &context, &options, &signal, &mut sender) => result,
                };
                finish_stream(sender, outcome, &model, signal.is_cancelled()).await;
            },
        )
        .unwrap_or_else(|error| AssistantStream::failed(initial, error.to_string()))
    }

    async fn run(
        &self,
        model: &Model,
        context: &TranscriptContext,
        options: &PiMessagesOptions,
        signal: &CancellationToken,
        sender: &mut AssistantStreamSender,
    ) -> Result<ServerTerminal, LocalFailure> {
        let request = self
            .prepare(model, context, options)
            .await
            .map_err(LocalFailure::new)?;
        let timeout = options.base.timeout_ms.unwrap_or(60_000);
        let mut response = self
            .http
            .send_single(
                &request.url,
                &request.body.clone().into(),
                &header_pairs(&request.headers),
                Duration::from_millis(timeout),
                signal,
            )
            .await
            .map_err(|error| LocalFailure::new(transport_error(error)))?;
        notify_response(&options.base, &response, model).await;
        let status = response.status();
        if !status.is_success() {
            let body = read_capped_body(&mut response, MAX_ERROR_BODY_BYTES, signal)
                .await
                .map_err(|error| LocalFailure::new(transport_error(error)))?;
            return Err(response_failure(
                model,
                &request.url,
                &response,
                &body,
                &request.headers,
            ));
        }
        if matches!(status.as_u16(), 204 | 205) {
            return Err(LocalFailure::new(format!(
                "{} response has no body",
                model.provider.as_str()
            )));
        }

        let mut events = SseEventStream::new(response.bytes_stream(), EndOfStream::Flush);
        let mut converter = EventConverter::default();
        while let Some(sse_event) = events.next().await {
            let sse_event = sse_event.map_err(|error| LocalFailure::new(error.to_string()))?;
            let data = match js_trim(&sse_event.data) {
                "" | "[DONE]" => continue,
                data => data,
            };
            let raw: Value = crate::json::from_str(data)
                .map_err(|error| LocalFailure::new(error.to_string()))?;
            on_provider_stream_event(&options.base, &raw, model).await;
            let wire_event: PiMessagesEvent = serde_json::from_value(raw)
                .map_err(|error| LocalFailure::new(error.to_string()))?;
            if let Some(terminal) = converter
                .apply(wire_event, sender)
                .await
                .map_err(LocalFailure::new)?
            {
                return Ok(terminal);
            }
        }
        Err(LocalFailure::new(format!(
            "{} stream ended without a terminal event",
            model.provider.as_str()
        )))
    }
}

fn transport_error(error: SendError) -> String {
    match error {
        SendError::InvalidProxy { .. } => String::from("Invalid proxy URL"),
        SendError::Aborted => String::from("This operation was aborted"),
        other => other.to_string(),
    }
}

/// The terminal server record after its message metadata has been applied.
enum ServerTerminal {
    Done {
        reason: DoneReason,
    },
    Error {
        reason: ErrorReason,
        error_message: String,
    },
}

/// A local failure: upstream's `catch` replaces the partial with an empty
/// terminal message, carrying a response diagnostic only for HTTP errors.
struct LocalFailure {
    message: String,
    diagnostic: Option<Box<AssistantMessageDiagnostic>>,
}

impl LocalFailure {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            diagnostic: None,
        }
    }
}

async fn finish_stream(
    sender: AssistantStreamSender,
    outcome: Result<ServerTerminal, LocalFailure>,
    model: &Model,
    aborted: bool,
) {
    let sent = match outcome {
        Ok(ServerTerminal::Done { reason }) => sender.done(reason).await,
        Ok(ServerTerminal::Error {
            reason,
            error_message,
        }) => sender.error(reason, error_message).await,
        Err(failure) => {
            let reason = if aborted {
                ErrorReason::Aborted
            } else {
                ErrorReason::Error
            };
            let mut message = initial_message(model);
            message.stop_reason = StopReason::from(reason);
            message.error_message = Some(failure.message.clone());
            if let Some(diagnostic) = failure.diagnostic {
                message
                    .diagnostics
                    .get_or_insert_with(Vec::new)
                    .push(*diagnostic);
            }
            sender
                .replace_then_error(message, reason, failure.message)
                .await
        }
    };
    sent.ok();
}

/// Preserve the response reason phrase as fetch's `ByteString` `statusText`:
/// one Unicode character per byte for a noncanonical HTTP/1 phrase.
fn response_status_text(response: &reqwest::Response) -> String {
    response
        .extensions()
        .get::<hyper::ext::ReasonPhrase>()
        .map(|phrase| {
            phrase
                .as_bytes()
                .iter()
                .copied()
                .map(char::from)
                .collect::<String>()
        })
        .or_else(|| response.status().canonical_reason().map(str::to_owned))
        .unwrap_or_default()
}

fn redact(text: &str, headers: &Map<String, Value>) -> String {
    redact_key_and_bearer_header_values(text, headers, &["api-key", "x-api-key"])
}

/// `parsePiMessagesErrorBody`: only a top-level object whose `error` is a
/// non-array object is structured.
fn parse_error_body(body: &str) -> Option<Map<String, Value>> {
    let Value::Object(parsed) = crate::json::from_str::<Value>(body).ok()? else {
        return None;
    };
    match parsed.get("error") {
        Some(Value::Object(error)) => Some(error.clone()),
        _ => None,
    }
}

fn truncate_diagnostic_string(value: &str) -> String {
    if js_len(value) > 8192 {
        format!("{}…", owned_slice(value, 0, 8192))
    } else {
        value.to_owned()
    }
}

/// Build the exact upstream error text and `pi_messages_response_failure`
/// diagnostic for a non-2xx response. Body and reason phrase are redacted
/// before either is stored or truncated.
fn response_failure(
    model: &Model,
    url: &str,
    response: &reqwest::Response,
    body: &str,
    headers: &Map<String, Value>,
) -> LocalFailure {
    let body = redact(body, headers);
    let status_text = redact(&response_status_text(response), headers);
    let error = parse_error_body(&body);
    let error_message = error
        .as_ref()
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str);
    let code = error
        .as_ref()
        .and_then(|error| error.get("code"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let suffix = error_message.unwrap_or(&body);
    let code_suffix = code
        .as_deref()
        .filter(|code| !code.is_empty())
        .map_or_else(String::new, |code| format!(" ({code})"));
    let message = format!(
        "{} {}: {suffix}{code_suffix}",
        response.status().as_u16(),
        status_text
    );

    let mut details = Map::new();
    details.insert(String::from("version"), Value::from(1));
    details.insert(
        String::from("provider"),
        Value::from(model.provider.as_str()),
    );
    details.insert(String::from("model"), Value::from(model.id.clone()));
    details.insert(String::from("url"), Value::from(url.to_owned()));
    details.insert(
        String::from("status"),
        Value::from(response.status().as_u16()),
    );
    details.insert(String::from("statusText"), Value::from(status_text));
    if let Some(error) = error {
        details.insert(String::from("error"), Value::Object(error));
    } else {
        details.insert(
            String::from("body"),
            Value::from(truncate_diagnostic_string(&body)),
        );
    }
    details.insert(String::from("timestampMs"), Value::from(wall_ms()));

    let diagnostic = AssistantMessageDiagnostic {
        kind: String::from("pi_messages_response_failure"),
        timestamp: wall_ms(),
        error: Some(DiagnosticErrorInfo {
            name: Some(String::from("PiMessagesResponseError")),
            message: message.clone(),
            stack: None,
            code: code.map(DiagnosticCode::Text),
        }),
        details: Some(details),
    };
    LocalFailure {
        message,
        diagnostic: Some(Box::new(diagnostic)),
    }
}

#[derive(Clone, Copy, Debug, Deserialize)]
enum PiDoneReason {
    #[serde(rename = "stop")]
    Stop,
    #[serde(rename = "length")]
    Length,
    #[serde(rename = "toolUse")]
    ToolUse,
}

impl From<PiDoneReason> for DoneReason {
    fn from(reason: PiDoneReason) -> Self {
        match reason {
            PiDoneReason::Stop => Self::Stop,
            PiDoneReason::Length => Self::Length,
            PiDoneReason::ToolUse => Self::ToolUse,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize)]
enum PiErrorReason {
    #[serde(rename = "aborted")]
    Aborted,
    #[serde(rename = "error")]
    Error,
}

impl From<PiErrorReason> for ErrorReason {
    fn from(reason: PiErrorReason) -> Self {
        match reason {
            PiErrorReason::Aborted => Self::Aborted,
            PiErrorReason::Error => Self::Error,
        }
    }
}

/// `PiMessagesRewriteImpact`; `Number` keeps the wire integer/floating
/// representation instead of rounding it through a Rust integer type.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PiMessagesRewriteImpact {
    policy_id: String,
    policy_version: Number,
    changed: bool,
    token_count_change: Number,
    message_count_change: Number,
    system_prompt_changed: bool,
}

impl PiMessagesRewriteImpact {
    fn details(&self) -> Map<String, Value> {
        let mut details = Map::new();
        details.insert(
            String::from("policyId"),
            Value::from(self.policy_id.clone()),
        );
        details.insert(
            String::from("policyVersion"),
            Value::Number(self.policy_version.clone()),
        );
        details.insert(String::from("changed"), Value::from(self.changed));
        details.insert(
            String::from("tokenCountChange"),
            Value::Number(self.token_count_change.clone()),
        );
        details.insert(
            String::from("messageCountChange"),
            Value::Number(self.message_count_change.clone()),
        );
        details.insert(
            String::from("systemPromptChanged"),
            Value::from(self.system_prompt_changed),
        );
        details
    }
}

/// A wire `contentIndex`, distinguishing a missing field (`undefined` in
/// upstream's error text) from JSON null.
#[derive(Clone, Debug, Default)]
enum WireContentIndex {
    #[default]
    Undefined,
    Value(Value),
}

impl<'de> Deserialize<'de> for WireContentIndex {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Value::deserialize(deserializer).map(Self::Value)
    }
}

/// Terminal metadata common to pi's `done` and `error` records.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TerminalFields {
    usage: Usage,
    response_id: Option<String>,
    response_model: Option<String>,
    provider_thinking_level: Option<String>,
    rewrite: Option<PiMessagesRewriteImpact>,
}

/// An error record is the common terminal metadata plus its optional message.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ErrorTerminalFields {
    #[serde(flatten)]
    terminal: TerminalFields,
    error_message: Option<String>,
}

/// `PiMessagesEvent` from the private protocol. `contentIndex` stays a raw
/// value until validation so range errors can keep pi's exact message for
/// strings, nulls, fractions and negative numbers.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum PiMessagesEvent {
    #[serde(rename = "start")]
    Start,
    #[serde(rename = "text_start")]
    TextStart {
        #[serde(rename = "contentIndex")]
        #[serde(default)]
        content_index: WireContentIndex,
    },
    #[serde(rename = "text_delta")]
    TextDelta {
        #[serde(rename = "contentIndex")]
        #[serde(default)]
        content_index: WireContentIndex,
        delta: String,
    },
    #[serde(rename = "text_end")]
    TextEnd {
        #[serde(rename = "contentIndex")]
        #[serde(default)]
        content_index: WireContentIndex,
        content: String,
        #[serde(rename = "contentSignature")]
        content_signature: Option<String>,
    },
    #[serde(rename = "thinking_start")]
    ThinkingStart {
        #[serde(rename = "contentIndex")]
        #[serde(default)]
        content_index: WireContentIndex,
    },
    #[serde(rename = "thinking_delta")]
    ThinkingDelta {
        #[serde(rename = "contentIndex")]
        #[serde(default)]
        content_index: WireContentIndex,
        delta: String,
    },
    #[serde(rename = "thinking_end")]
    ThinkingEnd {
        #[serde(rename = "contentIndex")]
        #[serde(default)]
        content_index: WireContentIndex,
        content: String,
        #[serde(rename = "contentSignature")]
        content_signature: Option<String>,
        redacted: Option<bool>,
    },
    #[serde(rename = "toolcall_start")]
    ToolcallStart {
        #[serde(rename = "contentIndex")]
        #[serde(default)]
        content_index: WireContentIndex,
        id: String,
        #[serde(rename = "toolName")]
        tool_name: String,
    },
    #[serde(rename = "toolcall_delta")]
    ToolcallDelta {
        #[serde(rename = "contentIndex")]
        #[serde(default)]
        content_index: WireContentIndex,
        delta: String,
    },
    #[serde(rename = "toolcall_end")]
    ToolcallEnd {
        #[serde(rename = "contentIndex")]
        #[serde(default)]
        content_index: WireContentIndex,
        #[serde(rename = "toolCall")]
        tool_call: ToolCall,
    },
    #[serde(rename = "done")]
    Done {
        reason: PiDoneReason,
        #[serde(flatten)]
        fields: TerminalFields,
    },
    #[serde(rename = "error")]
    Error {
        reason: PiErrorReason,
        #[serde(flatten)]
        fields: ErrorTerminalFields,
    },
}

impl PiMessagesEvent {
    const fn type_name(&self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::TextStart { .. } => "text_start",
            Self::TextDelta { .. } => "text_delta",
            Self::TextEnd { .. } => "text_end",
            Self::ThinkingStart { .. } => "thinking_start",
            Self::ThinkingDelta { .. } => "thinking_delta",
            Self::ThinkingEnd { .. } => "thinking_end",
            Self::ToolcallStart { .. } => "toolcall_start",
            Self::ToolcallDelta { .. } => "toolcall_delta",
            Self::ToolcallEnd { .. } => "toolcall_end",
            Self::Done { .. } => "done",
            Self::Error { .. } => "error",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WireBlockKind {
    Text,
    Thinking,
    ToolCall,
}

impl WireBlockKind {
    const fn name(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Thinking => "thinking",
            Self::ToolCall => "tool call",
        }
    }
}

struct WireBlock {
    kind: WireBlockKind,
    open: bool,
}

fn empty_tool_call(id: String, name: String) -> ToolCall {
    ToolCall {
        id,
        name,
        arguments: Map::new(),
        thought_signature: None,
        namespace: None,
        arguments_error: None,
    }
}

struct IndexedEvent {
    content_index: WireContentIndex,
    event_type: &'static str,
    action: IndexedAction,
}

enum IndexedAction {
    Start(StartBlock),
    Delta { kind: WireBlockKind, delta: String },
    End(EndBlock),
}

enum WireAction {
    StreamStart,
    Indexed(IndexedEvent),
    Done {
        reason: PiDoneReason,
        fields: TerminalFields,
    },
    Error {
        reason: PiErrorReason,
        error_message: Option<String>,
        fields: TerminalFields,
    },
}

const fn indexed(
    content_index: WireContentIndex,
    event_type: &'static str,
    action: IndexedAction,
) -> WireAction {
    WireAction::Indexed(IndexedEvent {
        content_index,
        event_type,
        action,
    })
}

impl PiMessagesEvent {
    /// Normalize the twelve wire variants into the four operations the
    /// converter performs: stream start, indexed block operations and the
    /// two terminal records.
    fn into_action(self) -> WireAction {
        match self {
            Self::Start => WireAction::StreamStart,
            Self::TextStart { content_index } => indexed(
                content_index,
                "text_start",
                IndexedAction::Start(StartBlock::Text),
            ),
            Self::ThinkingStart { content_index } => indexed(
                content_index,
                "thinking_start",
                IndexedAction::Start(StartBlock::Thinking),
            ),
            Self::ToolcallStart {
                content_index,
                id,
                tool_name,
            } => indexed(
                content_index,
                "toolcall_start",
                IndexedAction::Start(StartBlock::ToolCall(empty_tool_call(id, tool_name))),
            ),
            Self::TextDelta {
                content_index,
                delta,
            } => indexed(
                content_index,
                "text_delta",
                IndexedAction::Delta {
                    kind: WireBlockKind::Text,
                    delta,
                },
            ),
            Self::ThinkingDelta {
                content_index,
                delta,
            } => indexed(
                content_index,
                "thinking_delta",
                IndexedAction::Delta {
                    kind: WireBlockKind::Thinking,
                    delta,
                },
            ),
            Self::ToolcallDelta {
                content_index,
                delta,
            } => indexed(
                content_index,
                "toolcall_delta",
                IndexedAction::Delta {
                    kind: WireBlockKind::ToolCall,
                    delta,
                },
            ),
            Self::TextEnd {
                content_index,
                content,
                content_signature,
            } => indexed(
                content_index,
                "text_end",
                IndexedAction::End(EndBlock::Text {
                    content,
                    content_signature,
                }),
            ),
            Self::ThinkingEnd {
                content_index,
                content,
                content_signature,
                redacted,
            } => indexed(
                content_index,
                "thinking_end",
                IndexedAction::End(EndBlock::Thinking {
                    content,
                    content_signature,
                    redacted,
                }),
            ),
            Self::ToolcallEnd {
                content_index,
                tool_call,
            } => indexed(
                content_index,
                "toolcall_end",
                IndexedAction::End(EndBlock::ToolCall(tool_call)),
            ),
            Self::Done { reason, fields } => WireAction::Done { reason, fields },
            Self::Error { reason, fields } => {
                let ErrorTerminalFields {
                    terminal,
                    error_message,
                } = fields;
                WireAction::Error {
                    reason,
                    error_message,
                    fields: terminal,
                }
            }
        }
    }
}

/// Stateful validation of the content-index protocol before the sender's
/// ordering assertions can be reached.
#[derive(Default)]
struct EventConverter {
    started: bool,
    blocks: Vec<WireBlock>,
}

impl EventConverter {
    async fn apply(
        &mut self,
        event: PiMessagesEvent,
        sender: &mut AssistantStreamSender,
    ) -> Result<Option<ServerTerminal>, String> {
        let stream_start = matches!(event, PiMessagesEvent::Start);
        let type_name = event.type_name();
        if !stream_start && !self.started {
            return Err(format!(
                "pi-messages {type_name} event before the start event"
            ));
        }
        match event.into_action() {
            WireAction::StreamStart => self.start(sender).await,
            WireAction::Indexed(event) => self.indexed(sender, event).await,
            WireAction::Done { reason, fields } => {
                terminal_metadata(sender, fields).await?;
                Ok(Some(ServerTerminal::Done {
                    reason: DoneReason::from(reason),
                }))
            }
            WireAction::Error {
                reason,
                error_message,
                fields,
            } => {
                terminal_metadata(sender, fields).await?;
                Ok(Some(ServerTerminal::Error {
                    reason: ErrorReason::from(reason),
                    error_message: error_message.unwrap_or_default(),
                }))
            }
        }
    }

    async fn indexed(
        &mut self,
        sender: &mut AssistantStreamSender,
        event: IndexedEvent,
    ) -> Result<Option<ServerTerminal>, String> {
        match event.action {
            IndexedAction::Start(block) => {
                self.start_block(sender, block, &event.content_index, event.event_type)
                    .await
            }
            IndexedAction::Delta { kind, delta } => {
                self.delta(sender, kind, &event.content_index, &delta, event.event_type)
                    .await
            }
            IndexedAction::End(block) => {
                self.end_block(sender, block, &event.content_index, event.event_type)
                    .await
            }
        }
    }

    async fn start(
        &mut self,
        sender: &mut AssistantStreamSender,
    ) -> Result<Option<ServerTerminal>, String> {
        if self.started {
            return Err(String::from("pi-messages start event repeated"));
        }
        self.started = true;
        sender.start().await.map_err(|_| closed())?;
        Ok(None)
    }

    async fn start_block(
        &mut self,
        sender: &mut AssistantStreamSender,
        block: StartBlock,
        raw_index: &WireContentIndex,
        event_type: &str,
    ) -> Result<Option<ServerTerminal>, String> {
        self.start_index(raw_index, event_type)?;
        let kind = block.kind();
        self.blocks.push(WireBlock { kind, open: true });
        match block {
            StartBlock::Text => sender.text_start().await.map(|_| ()),
            StartBlock::Thinking => sender.thinking_start().await.map(|_| ()),
            StartBlock::ToolCall(call) => sender.toolcall_start(call).await.map(|_| ()),
        }
        .map_err(|_| closed())?;
        Ok(None)
    }

    async fn delta(
        &self,
        sender: &mut AssistantStreamSender,
        kind: WireBlockKind,
        raw_index: &WireContentIndex,
        delta: &str,
        event_type: &str,
    ) -> Result<Option<ServerTerminal>, String> {
        let index = self.open_index(raw_index, kind, event_type)?;
        match kind {
            WireBlockKind::Text => sender.text_delta(index, delta).await,
            WireBlockKind::Thinking => sender.thinking_delta(index, delta).await,
            WireBlockKind::ToolCall => sender.toolcall_delta(index, delta).await,
        }
        .map_err(|_| closed())?;
        Ok(None)
    }

    async fn end_block(
        &mut self,
        sender: &mut AssistantStreamSender,
        block: EndBlock,
        raw_index: &WireContentIndex,
        event_type: &str,
    ) -> Result<Option<ServerTerminal>, String> {
        let index = self.end_index(raw_index, block.kind(), event_type)?;
        match block {
            EndBlock::Text {
                content,
                content_signature,
            } => {
                sender
                    .text_end(
                        index,
                        TextContent {
                            text: content,
                            text_signature: content_signature,
                        },
                    )
                    .await
            }
            EndBlock::Thinking {
                content,
                content_signature,
                redacted,
            } => {
                sender
                    .thinking_end(
                        index,
                        ThinkingContent {
                            thinking: content,
                            thinking_signature: content_signature,
                            redacted,
                        },
                    )
                    .await
            }
            EndBlock::ToolCall(call) => sender.toolcall_end_direct(index, call).await,
        }
        .map_err(|_| closed())?;
        Ok(None)
    }

    /// pi's range rule: a start may add the next block; every other indexed
    /// record must address an existing one. Non-numbers, fractions, negative
    /// numbers, sparse starts and oversized indexes keep upstream's text.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "number is checked as a nonnegative integer no greater than the block count before conversion"
    )]
    fn content_index(
        &self,
        raw: &WireContentIndex,
        start: bool,
        event_type: &str,
    ) -> Result<usize, String> {
        let WireContentIndex::Value(value) = raw else {
            return invalid_content_index(raw, event_type);
        };
        let number = value
            .as_f64()
            .filter(|index| index.is_finite() && index.fract() == 0.0 && *index >= 0.0);
        let Some(number) = number else {
            return invalid_content_index(raw, event_type);
        };
        let length = self.blocks.len() as f64;
        let out_of_range = if start {
            number > length
        } else {
            number >= length
        };
        if out_of_range {
            return invalid_content_index(raw, event_type);
        }
        let index = number as usize;
        if start && index != self.blocks.len() {
            return Err(format!(
                "pi-messages {event_type} event repeats contentIndex {index}"
            ));
        }
        Ok(index)
    }

    fn start_index(&self, raw: &WireContentIndex, event_type: &str) -> Result<usize, String> {
        self.content_index(raw, true, event_type)
    }

    fn open_index(
        &self,
        raw: &WireContentIndex,
        kind: WireBlockKind,
        event_type: &str,
    ) -> Result<usize, String> {
        let index = self.content_index(raw, false, event_type)?;
        let Some(block) = self.blocks.get(index) else {
            return invalid_content_index(raw, event_type);
        };
        validate_open(block, index, kind, event_type)?;
        Ok(index)
    }

    /// Validate an end record and close its block in the same lookup, so no
    /// unchecked indexing stands between validation and the state change.
    fn end_index(
        &mut self,
        raw: &WireContentIndex,
        kind: WireBlockKind,
        event_type: &str,
    ) -> Result<usize, String> {
        let index = self.content_index(raw, false, event_type)?;
        let Some(block) = self.blocks.get_mut(index) else {
            return invalid_content_index(raw, event_type);
        };
        validate_open(block, index, kind, event_type)?;
        block.open = false;
        Ok(index)
    }
}

fn validate_open(
    block: &WireBlock,
    index: usize,
    kind: WireBlockKind,
    event_type: &str,
) -> Result<(), String> {
    if block.kind != kind {
        return Err(format!(
            "pi-messages {event_type} event at contentIndex {index} does not match the {} block",
            block.kind.name()
        ));
    }
    if !block.open {
        return Err(format!(
            "pi-messages {event_type} event at contentIndex {index} uses a closed {} block",
            kind.name()
        ));
    }
    Ok(())
}

enum StartBlock {
    Text,
    Thinking,
    ToolCall(ToolCall),
}

impl StartBlock {
    const fn kind(&self) -> WireBlockKind {
        match self {
            Self::Text => WireBlockKind::Text,
            Self::Thinking => WireBlockKind::Thinking,
            Self::ToolCall(_) => WireBlockKind::ToolCall,
        }
    }
}

enum EndBlock {
    Text {
        content: String,
        content_signature: Option<String>,
    },
    Thinking {
        content: String,
        content_signature: Option<String>,
        redacted: Option<bool>,
    },
    ToolCall(ToolCall),
}

impl EndBlock {
    const fn kind(&self) -> WireBlockKind {
        match self {
            Self::Text { .. } => WireBlockKind::Text,
            Self::Thinking { .. } => WireBlockKind::Thinking,
            Self::ToolCall(_) => WireBlockKind::ToolCall,
        }
    }
}

fn invalid_content_index<T>(raw: &WireContentIndex, event_type: &str) -> Result<T, String> {
    let printed = match raw {
        WireContentIndex::Undefined => String::from("undefined"),
        WireContentIndex::Value(value) => {
            crate::json::to_string(value).map_err(|error| error.to_string())?
        }
    };
    Err(format!(
        "Invalid contentIndex {printed} in pi-messages {event_type} event"
    ))
}

async fn terminal_metadata(
    sender: &mut AssistantStreamSender,
    fields: TerminalFields,
) -> Result<(), String> {
    send(sender, Metadata::Usage(fields.usage)).await?;
    if let Some(response_id) = fields.response_id {
        send(sender, Metadata::ResponseId(response_id)).await?;
    }
    if let Some(response_model) = fields.response_model {
        send(sender, Metadata::ResponseModel(response_model)).await?;
    }
    if let Some(level) = fields.provider_thinking_level {
        send(sender, Metadata::ProviderThinkingLevel(level)).await?;
    }
    if let Some(rewrite) = fields.rewrite {
        send(
            sender,
            Metadata::Diagnostic(AssistantMessageDiagnostic {
                kind: String::from("pi_messages_rewrite"),
                timestamp: wall_ms(),
                error: None,
                details: Some(rewrite.details()),
            }),
        )
        .await?;
    }
    Ok(())
}
