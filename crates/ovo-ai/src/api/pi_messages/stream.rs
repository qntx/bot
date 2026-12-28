//! pi-messages SSE transport and event conversion.

use std::time::Duration;

use futures::{Stream, StreamExt, TryStreamExt};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Map, Number, Value};
use tokio_util::sync::CancellationToken;

use super::{PiMessagesApi, PiMessagesOptions, PiMessagesRequest};
use crate::api::stream_support::{
    STREAM_CAPACITY, closed, header_pairs, initial_message, notify_response,
    on_provider_stream_event, send,
};
use crate::auth::redact::{CredentialRedactor, Published};
use crate::http::client::{ErrorBody, OVERFLOW, SendError, custom_status_text, read_error_body};
use crate::http::sse::{EndOfStream, SseEvent, SseEventStream, SseStreamError};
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

/// Count the entire response body, including heartbeats discarded by the decoder.
const MAX_PI_MESSAGES_STREAM_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug)]
enum BodyError {
    Read(reqwest::Error),
    TooLarge,
}

fn response_events(
    response: reqwest::Response,
) -> impl Stream<Item = Result<SseEvent, LocalFailure>> {
    let mut remaining = MAX_PI_MESSAGES_STREAM_BYTES;
    let chunks = response.bytes_stream().flat_map(move |chunk| {
        // A terminal in the allowed prefix wins. Queue overflow after it
        // as an error, because EOF would flush a truncated record.
        let mut overflow = None;
        let accepted = chunk.map_err(BodyError::Read).map(|mut bytes| {
            if bytes.len() > remaining {
                bytes.truncate(remaining);
                overflow = Some(Err(BodyError::TooLarge));
            }
            remaining -= bytes.len();
            bytes
        });
        futures::stream::iter(std::iter::once(accepted).chain(overflow))
    });
    SseEventStream::new(chunks, EndOfStream::Flush).map_err(|error| {
        LocalFailure::new(match error {
            SseStreamError::Source(BodyError::TooLarge) => format!(
                "pi-messages response exceeded the {MAX_PI_MESSAGES_STREAM_BYTES} byte limit"
            ),
            SseStreamError::Source(BodyError::Read(error)) => {
                SseStreamError::Source(error).to_string()
            }
            SseStreamError::Limit(error) => error.to_string(),
        })
    })
}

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
    ///
    /// Echoes withhold the entire denial and its diagnostic details. Otherwise
    /// unstructured diagnostics preserve formatting through 8,192 UTF-16 units
    /// and append `…` on overflow.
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
                let outcome = api
                    .run(&model, &context, &options, &signal, &mut sender)
                    .await;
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
        let request = tokio::select! {
            biased;
            () = signal.cancelled() => return Err(LocalFailure::new("This operation was aborted")),
            result = self.prepare(model, context, options) => result.map_err(LocalFailure::new)?,
        };
        tokio::select! {
            biased;
            () = signal.cancelled() => Err(LocalFailure::new("This operation was aborted")),
            result = self.exchange_records(&request, model, options, signal, sender) => result,
        }
    }

    async fn exchange_records(
        &self,
        request: &PiMessagesRequest,
        model: &Model,
        options: &PiMessagesOptions,
        signal: &CancellationToken,
        sender: &mut AssistantStreamSender,
    ) -> Result<ServerTerminal, LocalFailure> {
        let timeout = options.base.timeout_ms.unwrap_or(60_000);
        let headers = byte_string_headers(&request.headers);
        sender.set_request_headers(&request.headers);
        let mut response = self
            .http
            .send_single(
                &request.url,
                &request.body.clone().into(),
                &headers,
                Duration::from_millis(timeout),
                signal,
            )
            .await
            .map_err(transport_error)?;
        notify_response(&options.base, &response, model).await;
        let status = response.status();
        if !status.is_success() {
            let reason = custom_status_text(&response);
            let body = read_error_body(&mut response, signal)
                .await
                .map_err(transport_error)?;
            return Err(http_failure(
                status,
                reason,
                &body,
                model,
                &request.url,
                sender.redactor(),
            ));
        }
        if matches!(status.as_u16(), 204 | 205) {
            return Err(LocalFailure::new(format!(
                "{} response has no body",
                model.provider.as_str()
            )));
        }

        let mut events = response_events(response);
        let mut converter = EventConverter::default();
        while let Some(sse_event) = events.try_next().await? {
            let data = match js_trim(&sse_event.data) {
                "" | "[DONE]" => continue,
                data => data,
            };
            let raw: Value = crate::json::from_str(data).map_err(|error| {
                let ([message, _], _) = sender
                    .redactor()
                    .publish([&error.to_string(), &sse_event.data], Value::Null);
                LocalFailure::new(message.text())
            })?;
            on_provider_stream_event(&options.base, &raw, model).await;
            let decoder = Decoder {
                object: json_object(&raw, "record")?,
                redactor: sender.redactor(),
            };
            let (tag, event) = decoder.event()?;
            if let Some(terminal) = converter
                .apply(tag, event, raw.get("contentIndex"), sender)
                .await?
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

/// Fetch sends one byte per UTF-16 code unit. Preparation has already
/// rejected units above 255, so the low byte is the complete value.
fn byte_string_headers(headers: &Map<String, Value>) -> Vec<(&str, Vec<u8>)> {
    header_pairs(headers)
        .into_iter()
        .map(|(name, value)| {
            let bytes = value
                .encode_utf16()
                .map(|unit| unit.to_le_bytes()[0])
                .collect();
            (name, bytes)
        })
        .collect()
}

fn transport_error(error: SendError) -> LocalFailure {
    LocalFailure::new(match error {
        SendError::InvalidProxy { .. } => String::from("Invalid proxy URL"),
        SendError::Aborted => String::from("This operation was aborted"),
        other => other.to_string(),
    })
}

/// The terminal server record after its message metadata has been applied.
enum ServerTerminal {
    Done {
        reason: DoneReason,
    },
    Error {
        reason: ErrorReason,
        error_message: Option<Published<String>>,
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
        }) => {
            sender
                .publish_error(reason, error_message.map_or_default(Published::text))
                .await
        }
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

fn truncate_diagnostic_string(value: &str) -> String {
    if js_len(value) > 8192 {
        format!("{}…", owned_slice(value, 0, 8192))
    } else {
        value.to_owned()
    }
}

fn http_failure(
    status: reqwest::StatusCode,
    phrase: Option<String>,
    body: &ErrorBody,
    model: &Model,
    url: &str,
    redactor: &CredentialRedactor,
) -> LocalFailure {
    let raw = body.provider();
    let mut parsed = crate::json::from_str::<Value>(raw).unwrap_or_default();
    let fallback = parsed
        .pointer("/error/message")
        .and_then(Value::as_str)
        .is_none();
    if !fallback && let Some(map) = parsed.as_object_mut() {
        map.retain(|k, _| k == "error");
    }
    let fields = [phrase.as_deref(), fallback.then_some(raw)].map(Option::unwrap_or_default);
    let ([reason, safe_body], data) = redactor.publish(fields, parsed);
    let status_text = phrase
        .and_then(|_| reason.into_inner())
        .unwrap_or_else(|| status.canonical_reason().unwrap_or_default().to_owned());
    let data = data.into_inner();
    let withheld = data.is_none();
    let body = match body {
        ErrorBody::Overflow if !withheld => OVERFLOW.to_owned(),
        _ => safe_body.text(),
    };
    let error = data
        .and_then(|mut v| v.as_object_mut()?.shift_remove("error"))
        .filter(Value::is_object);
    let field = |name: &str| error.as_ref()?.get(name)?.as_str();
    let code = field("code").map(str::to_owned);
    let suffix = field("message").unwrap_or(&body);
    let code_suffix = code
        .as_deref()
        .filter(|code| !code.is_empty())
        .map_or_else(String::new, |code| format!(" ({code})"));
    let status = status.as_u16();
    let message = format!("{status} {status_text}: {suffix}{code_suffix}");

    let details = (!withheld).then(|| {
        let detail = error.map_or_else(
            || ("body".into(), truncate_diagnostic_string(&body).into()),
            |v| ("error".into(), v),
        );
        Map::from_iter([
            ("version".into(), 1.into()),
            ("provider".into(), model.provider.as_str().into()),
            ("model".into(), model.id.as_str().into()),
            ("url".into(), redact_url_for_diagnostics(url).into()),
            ("status".into(), status.into()),
            ("statusText".into(), status_text.into()),
            detail,
            ("timestampMs".into(), wall_ms().into()),
        ])
    });

    let diagnostic = AssistantMessageDiagnostic {
        kind: String::from("pi_messages_response_failure"),
        timestamp: wall_ms(),
        error: Some(DiagnosticErrorInfo {
            name: Some(String::from("PiMessagesResponseError")),
            message: message.clone(),
            stack: None,
            code: code.map(DiagnosticCode::Text),
        }),
        details,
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

/// `PiMessagesRewriteImpact`; `Number` keeps the wire integer/floating
/// representation instead of rounding it through a Rust integer type.
#[derive(Debug, Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct PiMessagesRewriteImpact {
    policy_id: String,
    policy_version: Number,
    changed: bool,
    token_count_change: Number,
    message_count_change: Number,
    system_prompt_changed: bool,
}

/// Protocol errors contain only local names and numbers. A foreign decoder
/// error or a nonnumeric index must instead pass through the disclosure gate.
#[derive(Debug, thiserror::Error)]
enum ProtocolError {
    #[error("pi-messages {0} must be a JSON object")]
    Object(&'static str),
    #[error("pi-messages field {0} must be a string")]
    StringField(&'static str),
    #[error("missing field `{0}`")]
    Missing(&'static str),
    #[error("pi-messages toolCall field type must be the string \"toolCall\"")]
    ToolType,
    #[error("pi-messages {0} event before the start event")]
    BeforeStart(&'static str),
    #[error("pi-messages start event repeated")]
    RepeatedStart,
    #[error("Invalid contentIndex undefined in pi-messages {0} event")]
    MissingIndex(&'static str),
    #[error("Invalid contentIndex {number} in pi-messages {0} event", number = crate::text::js_number_to_string(*.1))]
    InvalidIndex(&'static str, f64),
    #[error("pi-messages {0} event repeats contentIndex {1}")]
    RepeatedIndex(&'static str, usize),
    #[error("pi-messages {0} event at contentIndex {1} does not match the {2} block")]
    WrongBlock(&'static str, usize, &'static str),
    #[error("pi-messages {0} event at contentIndex {1} uses a closed {2} block")]
    ClosedBlock(&'static str, usize, &'static str),
}

impl From<ProtocolError> for LocalFailure {
    fn from(error: ProtocolError) -> Self {
        Self::new(error.to_string())
    }
}

/// Terminal metadata common to pi's `done` and `error` records. The error
/// message is present only for `error` records in practice, but keeping it
/// in this one shape lets one destructuring function publish every terminal
/// string.
struct TerminalFields {
    outcome: Result<PiDoneReason, ErrorReason>,
    usage: Usage,
    response_id: Option<Published<String>>,
    response_model: Option<Published<String>>,
    provider_thinking_level: Option<Published<String>>,
    rewrite: Option<Box<AssistantMessageDiagnostic>>,
    error_message: Option<Published<String>>,
}

enum PiMessagesEvent {
    Start,
    Open(StartBlock),
    Delta(WireBlockKind, String),
    End(EndBlock),
    Terminal(TerminalFields),
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum PiMessagesRecordType {
    Start,
    TextStart,
    TextDelta,
    TextEnd,
    ThinkingStart,
    ThinkingDelta,
    ThinkingEnd,
    ToolcallStart,
    ToolcallDelta,
    ToolcallEnd,
    Done,
    Error,
}

/// Require a JSON value to be an object before handing it to serde. Serde's
/// derived structs otherwise accept positional arrays as well.
fn json_object<'a>(
    value: &'a Value,
    path: &'static str,
) -> Result<&'a Map<String, Value>, ProtocolError> {
    value.as_object().ok_or(ProtocolError::Object(path))
}

struct Decoder<'a> {
    object: &'a Map<String, Value>,
    redactor: &'a CredentialRedactor,
}

impl Decoder<'_> {
    fn decode<T: DeserializeOwned>(&self, value: &Value) -> Result<T, LocalFailure> {
        T::deserialize(value).map_err(|error| {
            let ([message], _) = self.redactor.publish([&error.to_string()], value.clone());
            LocalFailure::new(message.text())
        })
    }

    fn value(&self, key: &'static str) -> Result<&Value, ProtocolError> {
        self.object.get(key).ok_or(ProtocolError::Missing(key))
    }

    fn required<T: DeserializeOwned>(&self, key: &'static str) -> Result<T, LocalFailure> {
        self.decode(self.value(key)?)
    }

    fn optional<T: DeserializeOwned>(&self, key: &str) -> Result<Option<T>, LocalFailure> {
        self.object.get(key).map_or(Ok(None), |v| self.decode(v))
    }

    // Serde would also accept externally tagged objects for unit variants.
    fn string_enum<T: DeserializeOwned>(&self, key: &'static str) -> Result<T, LocalFailure> {
        let value = self.value(key)?;
        if !value.is_string() {
            return Err(ProtocolError::StringField(key).into());
        }
        self.decode(value)
    }

    fn tool_call(&self) -> Result<ToolCall, LocalFailure> {
        let value = self.value("toolCall")?;
        let call = json_object(value, "toolCall")?;
        if call.get("type").and_then(Value::as_str) != Some("toolCall") {
            return Err(ProtocolError::ToolType.into());
        }
        self.decode(value)
    }

    fn terminal(
        &self,
        outcome: Result<PiDoneReason, ErrorReason>,
    ) -> Result<TerminalFields, LocalFailure> {
        let usage_value = self.value("usage")?;
        json_object(usage_value, "usage")?;
        let usage = self.decode(usage_value)?;
        if let Some(v) = self.object.get("rewrite") {
            json_object(v, "rewrite")?;
        }
        let impact = self.optional::<PiMessagesRewriteImpact>("rewrite")?;
        let field = |key| self.optional::<String>(key);
        let id = field("responseId")?;
        let model = field("responseModel")?;
        let level = field("providerThinkingLevel")?;
        let error = outcome
            .is_err()
            .then(|| field("errorMessage"))
            .transpose()?
            .flatten();
        let policy = impact.as_ref().map(|r| &r.policy_id);
        let fields = [
            id.as_ref(),
            model.as_ref(),
            level.as_ref(),
            error.as_ref(),
            policy,
        ]
        .map(|s| s.map_or_default(String::as_str));
        let ([safe_id, safe_model, safe_level, safe_error, safe_policy], _) =
            self.redactor.publish(fields, Value::Null);
        let rewrite = impact.map(|mut r| {
            Box::new(AssistantMessageDiagnostic {
                kind: "pi_messages_rewrite".into(),
                timestamp: wall_ms(),
                error: None,
                details: safe_policy.into_inner().and_then(|s| {
                    r.policy_id = s;
                    serde_json::to_value(r).ok()?.as_object().cloned()
                }),
            })
        });
        Ok(TerminalFields {
            outcome,
            usage,
            response_id: id.map(|_| safe_id),
            response_model: model.map(|_| safe_model),
            provider_thinking_level: level.map(|_| safe_level),
            rewrite,
            error_message: error.map(|_| safe_error),
        })
    }

    fn event(&self) -> Result<(&'static str, PiMessagesEvent), LocalFailure> {
        use PiMessagesEvent::{Delta, End, Open, Start, Terminal};
        use PiMessagesRecordType as Tag;
        let delta = |kind| self.required("delta").map(|s| Delta(kind, s));
        Ok(match self.string_enum("type")? {
            Tag::Start => ("start", Start),
            Tag::TextStart => ("text_start", Open(StartBlock::Text)),
            Tag::TextDelta => ("text_delta", delta(WireBlockKind::Text)?),
            Tag::TextEnd => (
                "text_end",
                End(EndBlock::Text {
                    content: self.required("content")?,
                    content_signature: self.optional("contentSignature")?,
                }),
            ),
            Tag::ThinkingStart => ("thinking_start", Open(StartBlock::Thinking)),
            Tag::ThinkingDelta => ("thinking_delta", delta(WireBlockKind::Thinking)?),
            Tag::ThinkingEnd => (
                "thinking_end",
                End(EndBlock::Thinking {
                    content: self.required("content")?,
                    content_signature: self.optional("contentSignature")?,
                    redacted: self.optional("redacted")?,
                }),
            ),
            Tag::ToolcallStart => (
                "toolcall_start",
                Open(StartBlock::ToolCall {
                    id: self.required("id")?,
                    name: self.required("toolName")?,
                }),
            ),
            Tag::ToolcallDelta => ("toolcall_delta", delta(WireBlockKind::ToolCall)?),
            Tag::ToolcallEnd => ("toolcall_end", End(EndBlock::ToolCall(self.tool_call()?))),
            Tag::Done => (
                "done",
                Terminal(self.terminal(Ok(self.string_enum("reason")?))?),
            ),
            Tag::Error => (
                "error",
                Terminal(self.terminal(Err(self.string_enum("reason")?))?),
            ),
        })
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
        tag: &'static str,
        event: PiMessagesEvent,
        raw: Option<&Value>,
        sender: &mut AssistantStreamSender,
    ) -> Result<Option<ServerTerminal>, LocalFailure> {
        use PiMessagesEvent::{Delta, End, Open, Start, Terminal};
        // On start and terminal records pi checks an optional index before ordering.
        if matches!(event, Start | Terminal(_)) && raw.is_some() {
            self.existing(raw, tag, sender.redactor())?;
        }
        if !self.started && !matches!(event, Start) {
            return Err(ProtocolError::BeforeStart(tag).into());
        }
        match event {
            Start => {
                if self.started {
                    return Err(ProtocolError::RepeatedStart.into());
                }
                self.started = true;
                sender.start().await.map_err(|_| closed())
            }
            Terminal(fields) => {
                return terminal_metadata(sender, fields)
                    .await
                    .map(Some)
                    .map_err(LocalFailure::new);
            }
            Open(block) => {
                let number = Self::index_number(raw, tag, sender.redactor())?;
                let index = content_index_as_usize(number);
                if index > self.blocks.len() {
                    return Err(ProtocolError::InvalidIndex(tag, number).into());
                }
                if index < self.blocks.len() {
                    return Err(ProtocolError::RepeatedIndex(tag, index).into());
                }
                self.start_block(sender, block).await
            }
            Delta(kind, text) => {
                let (index, _) = self.open_block(raw, tag, kind, sender.redactor())?;
                match kind {
                    WireBlockKind::Text => sender.text_delta(index, &text).await,
                    WireBlockKind::Thinking => sender.thinking_delta(index, &text).await,
                    WireBlockKind::ToolCall => sender.toolcall_delta(index, &text).await,
                }
                .map_err(|_| closed())
            }
            End(block) => {
                let (index, state) = self.open_block(raw, tag, block.kind(), sender.redactor())?;
                state.open = false;
                Self::end_block(sender, block, index).await
            }
        }
        .map_err(LocalFailure::new)?;
        Ok(None)
    }

    async fn start_block(
        &mut self,
        sender: &mut AssistantStreamSender,
        block: StartBlock,
    ) -> Result<(), String> {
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

    async fn end_block(
        sender: &mut AssistantStreamSender,
        block: EndBlock,
        index: usize,
    ) -> Result<(), String> {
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
        .map_err(|_| closed())
    }

    fn index_number(
        raw: Option<&Value>,
        tag: &'static str,
        redactor: &CredentialRedactor,
    ) -> Result<f64, LocalFailure> {
        let value = raw.ok_or(ProtocolError::MissingIndex(tag))?;
        let Some(number) = value.as_f64() else {
            let printed =
                crate::json::to_string(value).map_err(|e| LocalFailure::new(e.to_string()))?;
            let ([index], _) = redactor.publish([&printed], value.clone());
            return Err(LocalFailure::new(index.render(|i| {
                format!("Invalid contentIndex {i} in pi-messages {tag} event")
            })));
        };
        if number < 0.0 || number.fract() != 0.0 {
            return Err(ProtocolError::InvalidIndex(tag, number).into());
        }
        Ok(number)
    }

    fn existing(
        &mut self,
        raw: Option<&Value>,
        tag: &'static str,
        redactor: &CredentialRedactor,
    ) -> Result<(usize, &mut WireBlock), LocalFailure> {
        let number = Self::index_number(raw, tag, redactor)?;
        let index = content_index_as_usize(number);
        let block = self
            .blocks
            .get_mut(index)
            .ok_or(ProtocolError::InvalidIndex(tag, number))?;
        Ok((index, block))
    }

    fn open_block(
        &mut self,
        raw: Option<&Value>,
        tag: &'static str,
        kind: WireBlockKind,
        redactor: &CredentialRedactor,
    ) -> Result<(usize, &mut WireBlock), LocalFailure> {
        let (index, block) = self.existing(raw, tag, redactor)?;
        if block.kind != kind {
            return Err(ProtocolError::WrongBlock(tag, index, block.kind.name()).into());
        }
        if !block.open {
            return Err(ProtocolError::ClosedBlock(tag, index, kind.name()).into());
        }
        Ok((index, block))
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

async fn terminal_metadata(
    sender: &mut AssistantStreamSender,
    fields: TerminalFields,
) -> Result<ServerTerminal, String> {
    let TerminalFields {
        outcome,
        usage,
        response_id,
        response_model,
        provider_thinking_level,
        rewrite,
        error_message,
    } = fields;
    send(sender, Metadata::Usage(usage)).await?;
    if let Some(response_id) = response_id {
        send(sender, response_id.id()).await?;
    }
    if let Some(response_model) = response_model {
        send(sender, Metadata::ResponseModel(response_model.text())).await?;
    }
    if let Some(level) = provider_thinking_level {
        send(sender, Metadata::ProviderThinkingLevel(level.text())).await?;
    }
    if let Some(rewrite) = rewrite {
        send(sender, Metadata::Diagnostic(*rewrite)).await?;
    }
    Ok(outcome.map_or_else(
        |reason| ServerTerminal::Error {
            reason,
            error_message,
        },
        |reason| ServerTerminal::Done {
            reason: reason.into(),
        },
    ))
}
