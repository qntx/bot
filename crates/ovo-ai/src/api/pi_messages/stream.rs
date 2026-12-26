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
use crate::auth::redact::{
    canonical_secret_values, key_and_bearer_header_secrets, redact_with_canonical_secrets,
};
use crate::http::client::{MAX_ERROR_BODY_BYTES, SendError};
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
) -> impl Stream<Item = Result<SseEvent, RawFailure>> {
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
        RawFailure::Local(match error {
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
        let redactor = CredentialRedactor::new(&request.headers);
        self.exchange(&request, model, options, signal, sender, &redactor)
            .await
            .map_err(|failure| local_failure(failure, model, &request.url, &redactor))
    }

    /// The post-prepare exchange: every failure after preparation originates
    /// here as a raw, unredacted value and leaves only through the single
    /// conversion in `run`.
    async fn exchange(
        &self,
        request: &PiMessagesRequest,
        model: &Model,
        options: &PiMessagesOptions,
        signal: &CancellationToken,
        sender: &mut AssistantStreamSender,
        redactor: &CredentialRedactor,
    ) -> Result<ServerTerminal, RawFailure> {
        tokio::select! {
            biased;
            () = signal.cancelled() => Err(RawFailure::Local(String::from("This operation was aborted"))),
            result = self.exchange_records(request, model, options, signal, sender, redactor) => result,
        }
    }

    async fn exchange_records(
        &self,
        request: &PiMessagesRequest,
        model: &Model,
        options: &PiMessagesOptions,
        signal: &CancellationToken,
        sender: &mut AssistantStreamSender,
        redactor: &CredentialRedactor,
    ) -> Result<ServerTerminal, RawFailure> {
        let timeout = options.base.timeout_ms.unwrap_or(60_000);
        let mut response = self
            .http
            .send_single(
                &request.url,
                &request.body.clone().into(),
                &byte_string_headers(&request.headers),
                Some(Duration::from_millis(timeout)),
                signal,
            )
            .await
            .map_err(|error| RawFailure::Local(transport_error(error)))?;
        notify_response(&options.base, &response, model).await;
        let status = response.status();
        if !status.is_success() {
            let reason = response_status_text(&response);
            let (body, truncated) = read_error_body(&mut response, signal)
                .await
                .map_err(|error| RawFailure::Local(transport_error(error)))?;
            return Err(RawFailure::Http(RawHttpFailure {
                status: status.as_u16(),
                reason,
                body,
                truncated,
            }));
        }
        if matches!(status.as_u16(), 204 | 205) {
            return Err(RawFailure::Local(format!(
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
            let raw: Value = crate::json::from_str(data)
                .map_err(|error| RawFailure::Local(error.to_string()))?;
            on_provider_stream_event(&options.base, &raw, model).await;
            let wire_event = decode_wire_event(&raw).map_err(RawFailure::Local)?;
            if let Some(terminal) = converter
                .apply(wire_event, sender, redactor)
                .await
                .map_err(RawFailure::Local)?
            {
                return Ok(terminal);
            }
        }
        Err(RawFailure::Local(format!(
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

/// pi-messages reads an error body whole or not at all, a stricter rule
/// than the shared capped reader: more than `MAX_ERROR_BODY_BYTES` received
/// is over-cap and stops the read at once, a read error anywhere is a
/// transport failure with no part of the body, and Content-Length is not
/// consulted. Cancellation ends the read as aborted.
async fn read_error_body(
    response: &mut reqwest::Response,
    signal: &CancellationToken,
) -> Result<(String, bool), SendError> {
    let mut out: Vec<u8> = Vec::new();
    let mut received = 0usize;
    loop {
        let next = tokio::select! {
            biased;
            () = signal.cancelled() => return Err(SendError::Aborted),
            next = response.chunk() => next,
        };
        match next {
            Ok(Some(chunk)) => {
                received = received.saturating_add(chunk.len());
                if received > MAX_ERROR_BODY_BYTES {
                    return Ok((String::new(), true));
                }
                out.extend(chunk.iter().copied());
            }
            Ok(None) => return Ok((String::from_utf8_lossy(&out).into_owned(), false)),
            Err(source) => return Err(SendError::Request(source)),
        }
    }
}

fn transport_error(error: SendError) -> String {
    match error {
        SendError::InvalidProxy { .. } => String::from("Invalid proxy URL"),
        SendError::Aborted => String::from("This operation was aborted"),
        other => other.to_string(),
    }
}

/// An unredacted failure produced by the exchange. It deliberately has no
/// `Debug` implementation: every string in it is server-controlled until the
/// single conversion to `LocalFailure` runs.
enum RawFailure {
    Local(String),
    Http(RawHttpFailure),
}

/// The response data needed for a non-2xx pi-messages failure diagnostic.
struct RawHttpFailure {
    status: u16,
    reason: String,
    body: String,
    truncated: bool,
}

/// Credential forms canonicalized once from the prepared request headers.
struct CredentialRedactor {
    secrets: Vec<String>,
}

impl CredentialRedactor {
    fn new(headers: &Map<String, Value>) -> Self {
        let secrets = key_and_bearer_header_secrets(headers, &["api-key", "x-api-key"]);
        Self {
            secrets: canonical_secret_values(secrets.iter().map(String::as_str)),
        }
    }

    /// Redact one server-controlled string. The canonical replacement and
    /// the escape-level search inside it never depend on a JSON parser.
    fn redact_text(&self, text: &str) -> String {
        redact_with_canonical_secrets(text.to_owned(), &self.secrets)
    }

    fn redact_json(&self, value: &mut Value) {
        match value {
            Value::String(text) => *text = self.redact_text(text),
            Value::Array(entries) => {
                for entry in entries {
                    self.redact_json(entry);
                }
            }
            Value::Object(entries) => {
                let entries_vec = std::mem::take(entries);
                for (key, mut entry) in entries_vec {
                    self.redact_json(&mut entry);
                    entries.insert(self.redact_text(&key), entry);
                }
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
        }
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

fn truncate_diagnostic_string(value: &str) -> String {
    if js_len(value) > 8192 {
        format!("{}…", owned_slice(value, 0, 8192))
    } else {
        value.to_owned()
    }
}

const ERROR_BODY_TOO_LARGE: &str = "response body exceeded 65536 bytes";

/// Select by protocol field names before redaction can rename those keys.
fn structured_error(body: &str) -> Option<Value> {
    crate::json::from_str::<Map<String, Value>>(body)
        .ok()?
        .shift_remove("error")
        .filter(Value::is_object)
}

/// The single post-prepare failure exit. Every server-controlled string in
/// the raw failure is redacted here, before it can reach a message,
/// diagnostic, serialized output or `Debug` representation.
fn local_failure(
    failure: RawFailure,
    model: &Model,
    url: &str,
    redactor: &CredentialRedactor,
) -> LocalFailure {
    let http = match failure {
        RawFailure::Local(message) => {
            return LocalFailure::new(redactor.redact_text(&message));
        }
        RawFailure::Http(http) => http,
    };
    let RawHttpFailure {
        status,
        reason,
        body,
        truncated,
    } = http;
    let status_text = redactor.redact_text(&reason);
    let (body, error) = if truncated {
        (String::from(ERROR_BODY_TOO_LARGE), None)
    } else {
        (redactor.redact_text(&body), structured_error(&body))
    };
    let error_message = error
        .as_ref()
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str);
    let code = error
        .as_ref()
        .and_then(|error| error.get("code"))
        .and_then(Value::as_str)
        .map(|code| redactor.redact_text(code));
    let suffix = error_message.unwrap_or(&body);
    let code_suffix = code
        .as_deref()
        .filter(|code| !code.is_empty())
        .map_or_else(String::new, |code| format!(" ({code})"));
    let message = redactor.redact_text(&format!("{status} {status_text}: {suffix}{code_suffix}"));

    let mut details = Map::new();
    details.insert(String::from("version"), Value::from(1));
    details.insert(
        String::from("provider"),
        Value::from(redactor.redact_text(model.provider.as_str())),
    );
    details.insert(
        String::from("model"),
        Value::from(redactor.redact_text(&model.id)),
    );
    details.insert(
        String::from("url"),
        Value::from(redactor.redact_text(&redact_url_for_diagnostics(url))),
    );
    details.insert(String::from("status"), Value::from(status));
    details.insert(String::from("statusText"), Value::from(status_text));
    if let Some(mut error) = error {
        redactor.redact_json(&mut error);
        details.insert(String::from("error"), error);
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

/// A wire `contentIndex`, distinguishing a missing field (`undefined` in
/// upstream's error text) from JSON null.
#[derive(Clone, Debug, Default)]
enum WireContentIndex {
    #[default]
    Undefined,
    Value(Value),
}

/// Terminal metadata common to pi's `done` and `error` records. The error
/// message is present only for `error` records in practice, but keeping it
/// in this one shape lets one destructuring function redact every terminal
/// string.
struct TerminalFields {
    usage: Usage,
    response_id: Option<String>,
    response_model: Option<String>,
    provider_thinking_level: Option<String>,
    rewrite: Option<PiMessagesRewriteImpact>,
    error_message: Option<String>,
}

/// `PiMessagesEvent` from the private protocol, split at the edge into
/// indexed stream records and terminal records. `contentIndex` stays a raw
/// value until validation so range errors can keep pi's exact message for
/// strings, nulls, fractions and negative numbers.
enum PiMessagesEvent {
    Indexed(IndexedEvent),
    Terminal(TerminalEvent),
}

enum IndexedEvent {
    Start {
        content_index: WireContentIndex,
    },
    TextStart {
        content_index: WireContentIndex,
    },
    TextDelta {
        content_index: WireContentIndex,
        delta: String,
    },
    TextEnd {
        content_index: WireContentIndex,
        content: String,
        content_signature: Option<String>,
    },
    ThinkingStart {
        content_index: WireContentIndex,
    },
    ThinkingDelta {
        content_index: WireContentIndex,
        delta: String,
    },
    ThinkingEnd {
        content_index: WireContentIndex,
        content: String,
        content_signature: Option<String>,
        redacted: Option<bool>,
    },
    ToolcallStart {
        content_index: WireContentIndex,
        id: String,
        tool_name: String,
    },
    ToolcallDelta {
        content_index: WireContentIndex,
        delta: String,
    },
    ToolcallEnd {
        content_index: WireContentIndex,
        tool_call: ToolCall,
    },
}

enum TerminalEvent {
    Done {
        reason: PiDoneReason,
        content_index: WireContentIndex,
        fields: TerminalFields,
    },
    Error {
        reason: ErrorReason,
        content_index: WireContentIndex,
        fields: TerminalFields,
    },
}

#[derive(Clone, Copy, Debug, Deserialize)]
enum PiMessagesRecordType {
    #[serde(rename = "start")]
    Start,
    #[serde(rename = "text_start")]
    TextStart,
    #[serde(rename = "text_delta")]
    TextDelta,
    #[serde(rename = "text_end")]
    TextEnd,
    #[serde(rename = "thinking_start")]
    ThinkingStart,
    #[serde(rename = "thinking_delta")]
    ThinkingDelta,
    #[serde(rename = "thinking_end")]
    ThinkingEnd,
    #[serde(rename = "toolcall_start")]
    ToolcallStart,
    #[serde(rename = "toolcall_delta")]
    ToolcallDelta,
    #[serde(rename = "toolcall_end")]
    ToolcallEnd,
    #[serde(rename = "done")]
    Done,
    #[serde(rename = "error")]
    Error,
}

/// Require a JSON value to be an object before handing it to serde. Serde's
/// derived structs otherwise accept positional arrays as well.
fn json_object<'a>(value: &'a Value, path: &str) -> Result<&'a Map<String, Value>, String> {
    value
        .as_object()
        .ok_or_else(|| format!("pi-messages {path} must be a JSON object"))
}

/// Require an enum wire field to be a string before serde maps it to a unit
/// enum. Serde otherwise also accepts externally tagged object and array
/// spellings of unit variants.
fn string_enum<T>(object: &Map<String, Value>, key: &str) -> Result<T, String>
where
    T: DeserializeOwned,
{
    let value = required_value(object, key)?;
    let Some(text) = value.as_str() else {
        return Err(format!("pi-messages field {key} must be a string"));
    };
    serde_json::from_value(Value::String(text.to_owned())).map_err(|error| error.to_string())
}

fn required_value<'a>(object: &'a Map<String, Value>, key: &str) -> Result<&'a Value, String> {
    object
        .get(key)
        .ok_or_else(|| format!("missing field `{key}`"))
}

fn required<T>(object: &Map<String, Value>, key: &str) -> Result<T, String>
where
    T: DeserializeOwned,
{
    serde_json::from_value(required_value(object, key)?.clone()).map_err(|error| error.to_string())
}

fn optional<T>(object: &Map<String, Value>, key: &str) -> Result<Option<T>, String>
where
    T: DeserializeOwned,
{
    object.get(key).map_or_else(
        || Ok(None),
        |value| serde_json::from_value(value.clone()).map_err(|error| error.to_string()),
    )
}

fn wire_content_index(object: &Map<String, Value>) -> WireContentIndex {
    object
        .get("contentIndex")
        .cloned()
        .map_or_else(WireContentIndex::default, WireContentIndex::Value)
}

fn decode_tool_call(object: &Map<String, Value>) -> Result<ToolCall, String> {
    let value = required_value(object, "toolCall")?;
    let call = json_object(value, "toolCall")?;
    if call.get("type").and_then(Value::as_str) != Some("toolCall") {
        return Err(String::from(
            "pi-messages toolCall field type must be the string \"toolCall\"",
        ));
    }
    serde_json::from_value(Value::Object(call.clone())).map_err(|error| error.to_string())
}

fn decode_terminal_fields(
    object: &Map<String, Value>,
    error_record: bool,
) -> Result<TerminalFields, String> {
    let usage_value = required_value(object, "usage")?;
    let usage_object = json_object(usage_value, "usage")?;
    let usage = serde_json::from_value(Value::Object(usage_object.clone()))
        .map_err(|error| error.to_string())?;
    let rewrite = object
        .get("rewrite")
        .map(|value| {
            let rewrite = json_object(value, "rewrite")?;
            serde_json::from_value(Value::Object(rewrite.clone()))
                .map_err(|error| error.to_string())
        })
        .transpose()?;
    Ok(TerminalFields {
        usage,
        response_id: optional(object, "responseId")?,
        response_model: optional(object, "responseModel")?,
        provider_thinking_level: optional(object, "providerThinkingLevel")?,
        rewrite,
        error_message: if error_record {
            optional(object, "errorMessage")?
        } else {
            None
        },
    })
}

fn decode_wire_event(raw: &Value) -> Result<PiMessagesEvent, String> {
    let object = json_object(raw, "record")?;
    let record_type: PiMessagesRecordType = string_enum(object, "type")?;
    match record_type {
        PiMessagesRecordType::Start => Ok(PiMessagesEvent::Indexed(IndexedEvent::Start {
            content_index: wire_content_index(object),
        })),
        PiMessagesRecordType::TextStart => Ok(PiMessagesEvent::Indexed(IndexedEvent::TextStart {
            content_index: wire_content_index(object),
        })),
        PiMessagesRecordType::TextDelta => Ok(PiMessagesEvent::Indexed(IndexedEvent::TextDelta {
            content_index: wire_content_index(object),
            delta: required(object, "delta")?,
        })),
        PiMessagesRecordType::TextEnd => Ok(PiMessagesEvent::Indexed(IndexedEvent::TextEnd {
            content_index: wire_content_index(object),
            content: required(object, "content")?,
            content_signature: optional(object, "contentSignature")?,
        })),
        PiMessagesRecordType::ThinkingStart => {
            Ok(PiMessagesEvent::Indexed(IndexedEvent::ThinkingStart {
                content_index: wire_content_index(object),
            }))
        }
        PiMessagesRecordType::ThinkingDelta => {
            Ok(PiMessagesEvent::Indexed(IndexedEvent::ThinkingDelta {
                content_index: wire_content_index(object),
                delta: required(object, "delta")?,
            }))
        }
        PiMessagesRecordType::ThinkingEnd => {
            Ok(PiMessagesEvent::Indexed(IndexedEvent::ThinkingEnd {
                content_index: wire_content_index(object),
                content: required(object, "content")?,
                content_signature: optional(object, "contentSignature")?,
                redacted: optional(object, "redacted")?,
            }))
        }
        PiMessagesRecordType::ToolcallStart => {
            Ok(PiMessagesEvent::Indexed(IndexedEvent::ToolcallStart {
                content_index: wire_content_index(object),
                id: required(object, "id")?,
                tool_name: required(object, "toolName")?,
            }))
        }
        PiMessagesRecordType::ToolcallDelta => {
            Ok(PiMessagesEvent::Indexed(IndexedEvent::ToolcallDelta {
                content_index: wire_content_index(object),
                delta: required(object, "delta")?,
            }))
        }
        PiMessagesRecordType::ToolcallEnd => {
            Ok(PiMessagesEvent::Indexed(IndexedEvent::ToolcallEnd {
                content_index: wire_content_index(object),
                tool_call: decode_tool_call(object)?,
            }))
        }
        PiMessagesRecordType::Done => Ok(PiMessagesEvent::Terminal(TerminalEvent::Done {
            reason: string_enum(object, "reason")?,
            content_index: wire_content_index(object),
            fields: decode_terminal_fields(object, false)?,
        })),
        PiMessagesRecordType::Error => Ok(PiMessagesEvent::Terminal(TerminalEvent::Error {
            reason: string_enum(object, "reason")?,
            content_index: wire_content_index(object),
            fields: decode_terminal_fields(object, true)?,
        })),
    }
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
        redactor: &CredentialRedactor,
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
                Self::terminal(sender, event, redactor).await.map(Some)
            }
        }
    }

    async fn terminal(
        sender: &mut AssistantStreamSender,
        event: TerminalEvent,
        redactor: &CredentialRedactor,
    ) -> Result<ServerTerminal, String> {
        match event {
            TerminalEvent::Done {
                reason,
                content_index: _,
                fields,
            } => {
                terminal_metadata(sender, fields, redactor).await?;
                Ok(ServerTerminal::Done {
                    reason: DoneReason::from(reason),
                })
            }
            TerminalEvent::Error {
                reason,
                content_index: _,
                fields,
            } => {
                let error_message = terminal_metadata(sender, fields, redactor)
                    .await?
                    .unwrap_or_default();
                Ok(ServerTerminal::Error {
                    reason,
                    error_message,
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
            EndBlock::ToolCall(call) => sender.toolcall_end_direct(index, call).await,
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
    redactor: &CredentialRedactor,
) -> Result<Option<String>, String> {
    let TerminalFields {
        usage,
        response_id,
        response_model,
        provider_thinking_level,
        rewrite,
        error_message,
    } = fields;
    send(sender, Metadata::Usage(usage)).await?;
    if let Some(response_id) = response_id {
        send(
            sender,
            Metadata::ResponseId(redactor.redact_text(&response_id)),
        )
        .await?;
    }
    if let Some(response_model) = response_model {
        send(
            sender,
            Metadata::ResponseModel(redactor.redact_text(&response_model)),
        )
        .await?;
    }
    if let Some(level) = provider_thinking_level {
        send(
            sender,
            Metadata::ProviderThinkingLevel(redactor.redact_text(&level)),
        )
        .await?;
    }
    if let Some(rewrite) = rewrite {
        let PiMessagesRewriteImpact {
            policy_id,
            policy_version,
            changed,
            token_count_change,
            message_count_change,
            system_prompt_changed,
        } = rewrite;
        let mut details = Map::new();
        details.insert(
            String::from("policyId"),
            Value::from(redactor.redact_text(&policy_id)),
        );
        details.insert(String::from("policyVersion"), Value::Number(policy_version));
        details.insert(String::from("changed"), Value::from(changed));
        details.insert(
            String::from("tokenCountChange"),
            Value::Number(token_count_change),
        );
        details.insert(
            String::from("messageCountChange"),
            Value::Number(message_count_change),
        );
        details.insert(
            String::from("systemPromptChanged"),
            Value::from(system_prompt_changed),
        );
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
    Ok(error_message.map(|message| redactor.redact_text(&message)))
}
