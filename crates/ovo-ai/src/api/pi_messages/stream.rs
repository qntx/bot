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
use crate::auth::redact::{
    redact_api_key_and_bearer_header_values, redact_api_key_and_bearer_json_object,
};
use crate::http::client::{MAX_ERROR_BODY_BYTES, SendError, read_capped_body};
use crate::http::sse::{EndOfStream, SseEventStream};
use crate::http::url::redact_url_for_diagnostics;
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

/// Total bytes of SSE record lines accepted from one pi-messages response.
/// Per-line and per-record caps leave multi-record growth unbounded; this
/// aggregate budget keeps converter state, partials and queued events bounded.
const MAX_PI_MESSAGES_STREAM_BYTES: usize = 16 * 1024 * 1024;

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
        let mut stream_bytes = 0usize;
        while let Some(sse_event) = events.next().await {
            let sse_event = sse_event.map_err(|error| LocalFailure::new(error.to_string()))?;
            stream_bytes = stream_bytes.saturating_add(
                sse_event
                    .raw
                    .iter()
                    .map(String::len)
                    .fold(0usize, usize::saturating_add),
            );
            if stream_bytes > MAX_PI_MESSAGES_STREAM_BYTES {
                return Err(LocalFailure::new(format!(
                    "pi-messages response exceeded the {MAX_PI_MESSAGES_STREAM_BYTES} byte limit"
                )));
            }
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
                .apply(wire_event, sender, &request.headers)
                .await
                .map_err(|error| {
                    LocalFailure::new(redact_api_key_and_bearer_header_values(
                        &error,
                        &request.headers,
                    ))
                })?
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
    let body = redact_api_key_and_bearer_header_values(body, headers);
    let status_text =
        redact_api_key_and_bearer_header_values(&response_status_text(response), headers);
    let error = parse_error_body(&body).map(|mut error| {
        redact_api_key_and_bearer_json_object(&mut error, headers);
        error
    });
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
    details.insert(
        String::from("url"),
        Value::from(redact_url_for_diagnostics(url)),
    );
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

/// The terminal `toolCall` object. Its discriminator is part of the wire
/// type even though the accumulator stores the block under its own tag.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireToolCall {
    #[serde(rename = "type")]
    kind: WireToolCallKind,
    id: String,
    name: String,
    arguments: Map<String, Value>,
    thought_signature: Option<String>,
    namespace: Option<String>,
    arguments_error: Option<String>,
}

#[derive(Debug, Deserialize)]
enum WireToolCallKind {
    #[serde(rename = "toolCall")]
    ToolCall,
}

impl From<WireToolCall> for ToolCall {
    fn from(call: WireToolCall) -> Self {
        let WireToolCall {
            kind: WireToolCallKind::ToolCall,
            id,
            name,
            arguments,
            thought_signature,
            namespace,
            arguments_error,
        } = call;
        Self {
            id,
            name,
            arguments,
            thought_signature,
            namespace,
            arguments_error,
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

/// `PiMessagesEvent` from the private protocol, split at the edge into
/// indexed stream records and terminal records. `contentIndex` stays a raw
/// value until validation so range errors can keep pi's exact message for
/// strings, nulls, fractions and negative numbers.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum PiMessagesEvent {
    Indexed(IndexedEvent),
    Terminal(TerminalEvent),
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum IndexedEvent {
    #[serde(rename = "start")]
    Start {
        #[serde(rename = "contentIndex")]
        #[serde(default)]
        content_index: WireContentIndex,
    },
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
        tool_call: WireToolCall,
    },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum TerminalEvent {
    #[serde(rename = "done")]
    Done {
        reason: PiDoneReason,
        #[serde(rename = "contentIndex")]
        #[serde(default)]
        content_index: WireContentIndex,
        #[serde(flatten)]
        fields: TerminalFields,
    },
    #[serde(rename = "error")]
    Error {
        reason: ErrorReason,
        #[serde(rename = "contentIndex")]
        #[serde(default)]
        content_index: WireContentIndex,
        #[serde(flatten)]
        fields: ErrorTerminalFields,
    },
}

impl IndexedEvent {
    const fn type_name(&self) -> &'static str {
        match self {
            Self::Start { .. } => "start",
            Self::TextStart { .. } => "text_start",
            Self::TextDelta { .. } => "text_delta",
            Self::TextEnd { .. } => "text_end",
            Self::ThinkingStart { .. } => "thinking_start",
            Self::ThinkingDelta { .. } => "thinking_delta",
            Self::ThinkingEnd { .. } => "thinking_end",
            Self::ToolcallStart { .. } => "toolcall_start",
            Self::ToolcallDelta { .. } => "toolcall_delta",
            Self::ToolcallEnd { .. } => "toolcall_end",
        }
    }

    const fn extra_content_index(&self) -> Option<&WireContentIndex> {
        match self {
            Self::Start { content_index } => Some(content_index),
            _ => None,
        }
    }
}

impl TerminalEvent {
    const fn type_name(&self) -> &'static str {
        match self {
            Self::Done { .. } => "done",
            Self::Error { .. } => "error",
        }
    }

    const fn extra_content_index(&self) -> &WireContentIndex {
        match self {
            Self::Done { content_index, .. } | Self::Error { content_index, .. } => content_index,
        }
    }
}

impl PiMessagesEvent {
    const fn type_name(&self) -> &'static str {
        match self {
            Self::Indexed(event) => event.type_name(),
            Self::Terminal(event) => event.type_name(),
        }
    }

    /// `contentIndex` is not part of start/done/error, but upstream still
    /// validates one when present because its check keys only off presence.
    const fn extra_content_index(&self) -> Option<&WireContentIndex> {
        match self {
            Self::Indexed(event) => event.extra_content_index(),
            Self::Terminal(event) => Some(event.extra_content_index()),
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
        headers: &Map<String, Value>,
    ) -> Result<Option<ServerTerminal>, String> {
        let stream_start = matches!(event, PiMessagesEvent::Indexed(IndexedEvent::Start { .. }));
        let type_name = event.type_name();
        if let Some(raw_index) = event.extra_content_index() {
            self.validate_extra_content_index(raw_index, type_name)?;
        }
        if !stream_start && !self.started {
            return Err(format!(
                "pi-messages {type_name} event before the start event"
            ));
        }
        match event {
            PiMessagesEvent::Indexed(event) => {
                self.indexed(sender, event).await?;
                Ok(None)
            }
            PiMessagesEvent::Terminal(event) => {
                Self::terminal(sender, event, headers).await.map(Some)
            }
        }
    }

    async fn terminal(
        sender: &mut AssistantStreamSender,
        event: TerminalEvent,
        headers: &Map<String, Value>,
    ) -> Result<ServerTerminal, String> {
        match event {
            TerminalEvent::Done { reason, fields, .. } => {
                terminal_metadata(sender, fields, headers).await?;
                Ok(ServerTerminal::Done {
                    reason: DoneReason::from(reason),
                })
            }
            TerminalEvent::Error { reason, fields, .. } => {
                let ErrorTerminalFields {
                    terminal,
                    error_message,
                } = fields;
                terminal_metadata(sender, terminal, headers).await?;
                Ok(ServerTerminal::Error {
                    reason,
                    error_message: redact_api_key_and_bearer_header_values(
                        &error_message.unwrap_or_default(),
                        headers,
                    ),
                })
            }
        }
    }

    async fn indexed(
        &mut self,
        sender: &mut AssistantStreamSender,
        event: IndexedEvent,
    ) -> Result<(), String> {
        match event {
            IndexedEvent::Start { .. } => self.start(sender).await?,
            IndexedEvent::TextStart { content_index } => {
                self.start_block(sender, StartBlock::Text, &content_index, "text_start")
                    .await?;
            }
            IndexedEvent::ThinkingStart { content_index } => {
                self.start_block(
                    sender,
                    StartBlock::Thinking,
                    &content_index,
                    "thinking_start",
                )
                .await?;
            }
            IndexedEvent::ToolcallStart {
                content_index,
                id,
                tool_name,
            } => {
                self.start_block(
                    sender,
                    StartBlock::ToolCall {
                        id,
                        name: tool_name,
                    },
                    &content_index,
                    "toolcall_start",
                )
                .await?;
            }
            IndexedEvent::TextDelta {
                content_index,
                delta,
            } => {
                self.delta(
                    sender,
                    WireBlockKind::Text,
                    &content_index,
                    &delta,
                    "text_delta",
                )
                .await?;
            }
            IndexedEvent::ThinkingDelta {
                content_index,
                delta,
            } => {
                self.delta(
                    sender,
                    WireBlockKind::Thinking,
                    &content_index,
                    &delta,
                    "thinking_delta",
                )
                .await?;
            }
            IndexedEvent::ToolcallDelta {
                content_index,
                delta,
            } => {
                self.delta(
                    sender,
                    WireBlockKind::ToolCall,
                    &content_index,
                    &delta,
                    "toolcall_delta",
                )
                .await?;
            }
            IndexedEvent::TextEnd {
                content_index,
                content,
                content_signature,
            } => {
                self.end_block(
                    sender,
                    EndBlock::Text {
                        content,
                        content_signature,
                    },
                    &content_index,
                    "text_end",
                )
                .await?;
            }
            IndexedEvent::ThinkingEnd {
                content_index,
                content,
                content_signature,
                redacted,
            } => {
                self.end_block(
                    sender,
                    EndBlock::Thinking {
                        content,
                        content_signature,
                        redacted,
                    },
                    &content_index,
                    "thinking_end",
                )
                .await?;
            }
            IndexedEvent::ToolcallEnd {
                content_index,
                tool_call,
            } => {
                self.end_block(
                    sender,
                    EndBlock::ToolCall(tool_call),
                    &content_index,
                    "toolcall_end",
                )
                .await?;
            }
        }
        Ok(())
    }

    async fn start(&mut self, sender: &mut AssistantStreamSender) -> Result<(), String> {
        if self.started {
            return Err(String::from("pi-messages start event repeated"));
        }
        self.started = true;
        sender.start().await.map_err(|_| closed())
    }

    async fn start_block(
        &mut self,
        sender: &mut AssistantStreamSender,
        block: StartBlock,
        raw_index: &WireContentIndex,
        event_type: &str,
    ) -> Result<(), String> {
        self.content_index(raw_index, true, event_type)?;
        let kind = block.kind();
        self.blocks.push(WireBlock { kind, open: true });
        match block {
            StartBlock::Text => sender.text_start().await.map(|_| ()),
            StartBlock::Thinking => sender.thinking_start().await.map(|_| ()),
            StartBlock::ToolCall { id, name } => sender
                .toolcall_start(ToolCall {
                    id,
                    name,
                    arguments: Map::new(),
                    thought_signature: None,
                    namespace: None,
                    arguments_error: None,
                })
                .await
                .map(|_| ()),
        }
        .map_err(|_| closed())
    }

    async fn delta(
        &self,
        sender: &mut AssistantStreamSender,
        kind: WireBlockKind,
        raw_index: &WireContentIndex,
        delta: &str,
        event_type: &str,
    ) -> Result<(), String> {
        let index = self.open_index(raw_index, kind, event_type)?;
        match kind {
            WireBlockKind::Text => sender.text_delta(index, delta).await,
            WireBlockKind::Thinking => sender.thinking_delta(index, delta).await,
            WireBlockKind::ToolCall => sender.toolcall_delta(index, delta).await,
        }
        .map_err(|_| closed())
    }

    async fn end_block(
        &mut self,
        sender: &mut AssistantStreamSender,
        block: EndBlock,
        raw_index: &WireContentIndex,
        event_type: &str,
    ) -> Result<(), String> {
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
            EndBlock::ToolCall(call) => sender.toolcall_end_direct(index, call.into()).await,
        }
        .map_err(|_| closed())
    }

    fn validate_extra_content_index(
        &self,
        raw: &WireContentIndex,
        event_type: &str,
    ) -> Result<(), String> {
        if matches!(raw, WireContentIndex::Undefined) {
            return Ok(());
        }
        self.content_index(raw, false, event_type).map(|_| ())
    }

    /// pi's range rule: a start may add the next block; every other indexed
    /// record must address an existing one. Non-numbers, fractions, negative
    /// numbers, sparse starts and oversized indexes keep upstream's text.
    fn content_index(
        &self,
        raw: &WireContentIndex,
        start: bool,
        event_type: &str,
    ) -> Result<usize, String> {
        let number = Self::content_index_number(raw, event_type)?;
        let length = self.blocks.len() as f64;
        let out_of_range = if start {
            number > length
        } else {
            number >= length
        };
        if out_of_range {
            return invalid_content_index(raw, event_type);
        }
        let index = content_index_as_usize(number);
        if start && index != self.blocks.len() {
            return Err(format!(
                "pi-messages {event_type} event repeats contentIndex {index}"
            ));
        }
        Ok(index)
    }

    /// The numeric part of pi's content-index rule. JSON numbers cannot be
    /// non-finite; fractions, negative numbers and non-numbers keep
    /// upstream's invalid-index text.
    fn content_index_number(raw: &WireContentIndex, event_type: &str) -> Result<f64, String> {
        let WireContentIndex::Value(value) = raw else {
            return invalid_content_index(raw, event_type);
        };
        let Some(number) = value
            .as_f64()
            .filter(|index| index.fract() == 0.0 && *index >= 0.0)
        else {
            return invalid_content_index(raw, event_type);
        };
        Ok(number)
    }

    fn open_index(
        &self,
        raw: &WireContentIndex,
        kind: WireBlockKind,
        event_type: &str,
    ) -> Result<usize, String> {
        let number = Self::content_index_number(raw, event_type)?;
        let index = content_index_as_usize(number);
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
        let number = Self::content_index_number(raw, event_type)?;
        let index = content_index_as_usize(number);
        let Some(block) = self.blocks.get_mut(index) else {
            return invalid_content_index(raw, event_type);
        };
        validate_open(block, index, kind, event_type)?;
        block.open = false;
        Ok(index)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the number is already nonnegative and integral; an oversized value cannot index the bounded block vector, so the checked range or lookup rejects it"
)]
const fn content_index_as_usize(number: f64) -> usize {
    number as usize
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
    ToolCall { id: String, name: String },
}

impl StartBlock {
    const fn kind(&self) -> WireBlockKind {
        match self {
            Self::Text => WireBlockKind::Text,
            Self::Thinking => WireBlockKind::Thinking,
            Self::ToolCall { .. } => WireBlockKind::ToolCall,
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
    ToolCall(WireToolCall),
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
    headers: &Map<String, Value>,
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
        let mut details = rewrite.details();
        redact_api_key_and_bearer_json_object(&mut details, headers);
        send(
            sender,
            Metadata::Diagnostic(AssistantMessageDiagnostic {
                kind: String::from("pi_messages_rewrite"),
                timestamp: wall_ms(),
                error: None,
                details: Some(details),
            }),
        )
        .await?;
    }
    Ok(())
}
