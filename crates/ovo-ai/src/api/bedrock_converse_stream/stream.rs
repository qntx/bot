//! Bearer-token transport, AWS `EventStream` decoding and the Bedrock stream fold.

use std::sync::Arc;

use aws_smithy_eventstream::frame::{DecodedFrame, MessageFrameDecoder};
use aws_smithy_types::event_stream::Message;
use base64::Engine as _;
use bytes::{Buf, BytesMut};
use futures::{Stream, StreamExt};
use indexmap::IndexMap;
use indexmap::map::Entry;
use secrecy::ExposeSecret;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use super::{BedrockOptions, prepare_payload};
use crate::api::stream_support::{
    STREAM_CAPACITY, closed, finish, header_pairs, initial_message, notify_response,
    on_provider_stream_event, request_policy, send,
};
use crate::auth::env::{Env, env_value};
use crate::auth::redact::redact_key_and_bearer_header_values;
use crate::cost::calculate_cost;
use crate::http::client::{HttpClient, MAX_ERROR_BODY_BYTES, SendError, read_capped_body};
use crate::http::error_body::{format_provider_error, normalize_provider_error};
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::provider::ChatApi;
use crate::stream::{AssistantStream, AssistantStreamSender, DoneReason, Metadata};
use crate::transcript::TranscriptContext;
use crate::types::content::{AssistantContentBlock, TextContent, ThinkingContent, ToolCall};
use crate::types::diagnostic::AssistantMessageDiagnostic;
use crate::types::model::Model;
use crate::types::usage::Usage;

/// The largest frame accepted before its bytes are retained: 16 MiB of
/// payload, 128 KiB of headers and 16 framing bytes.
const MAX_FRAME_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
const MAX_FRAME_HEADERS_BYTES: usize = 128 * 1024;
const FRAME_OVERHEAD_BYTES: usize = 16;
const MAX_FRAME_BYTES: usize =
    MAX_FRAME_PAYLOAD_BYTES + MAX_FRAME_HEADERS_BYTES + FRAME_OVERHEAD_BYTES;
const PRELUDE_BYTES: usize = 12;
const REDACTED_THINKING_PLACEHOLDER: &str = "[Reasoning redacted]";
const DATA_RETENTION_DOCS: &str =
    "https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html";
const MAX_DIAGNOSTIC_VALUE_CHARS: usize = 200;
const MAX_OPEN_BLOCKS: usize = 1024;
const MAX_RETAINED_REDACTED_BYTES: usize = MAX_FRAME_PAYLOAD_BYTES;

/// The bearer-transport `bedrock-converse-stream` chat API.
#[derive(Clone)]
pub struct BedrockConverseStreamApi {
    http: Arc<HttpClient>,
    env: Arc<dyn Env>,
}

impl std::fmt::Debug for BedrockConverseStreamApi {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BedrockConverseStreamApi")
            .field("http", &self.http)
            .finish_non_exhaustive()
    }
}

impl BedrockConverseStreamApi {
    /// An adapter sending requests through the shared `http` pool, with `env`
    /// as the injected ambient environment for bearer resolution.
    #[must_use]
    pub fn new(http: Arc<HttpClient>, env: Arc<dyn Env>) -> Self {
        Self { http, env }
    }

    /// `stream` with Bedrock-specific options.
    #[must_use]
    pub fn stream_with(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: BedrockOptions,
    ) -> AssistantStream {
        let api = self.clone();
        let initial = initial_message(model);
        let fallback = initial.clone();
        let model = model.clone();
        AssistantStream::spawn(initial, STREAM_CAPACITY, move |mut sender| async move {
            let signal = options.base.signal.clone().unwrap_or_default();
            let outcome = api
                .run(&model, &context, &options, &signal, &mut sender)
                .await;
            let outcome = match outcome {
                Ok(reason) => Ok(reason),
                Err(error) => Err(send_failure_diagnostic(&mut sender, error).await),
            };
            finish(sender, outcome, signal.is_cancelled()).await;
        })
        .unwrap_or_else(|error| AssistantStream::failed(fallback, error.to_string()))
    }

    async fn run(
        &self,
        model: &Model,
        context: &TranscriptContext,
        options: &BedrockOptions,
        signal: &CancellationToken,
        sender: &mut AssistantStreamSender,
    ) -> Result<DoneReason, BedrockStreamError> {
        if signal.is_cancelled() {
            return Err(BedrockStreamError::plain("Request aborted"));
        }
        let bearer = resolve_bearer(options, self.env.as_ref()).ok_or_else(|| {
            BedrockStreamError::plain("No Bedrock bearer token for provider: amazon-bedrock")
        })?;
        let headers = request_headers(&bearer, &options.base, model);
        let payload = prepare_payload(model, context, options, self.env.as_ref(), false)
            .await
            .map_err(|error| {
                BedrockStreamError::plain(redact_request_text(&error.to_string(), &headers))
            })?;
        let url = format!("{}{}", model.base_url, payload.path);
        let request_body = bytes::Bytes::from(payload.body);
        let header_list = header_pairs(&headers);
        let response = self
            .http
            .send_single(
                &url,
                &request_body,
                &header_list,
                request_policy(&options.base).timeout,
                signal,
            )
            .await;
        let mut response = match response {
            Ok(response) => response,
            Err(SendError::Aborted) => {
                return Err(BedrockStreamError::plain("Request aborted"));
            }
            Err(error) => {
                let message = crate::http::error_body::with_cause_detail(&error);
                return Err(BedrockStreamError::plain(redact_request_text(
                    &message, &headers,
                )));
            }
        };
        notify_response(&options.base, &response, model).await;
        let response_request_id = ["x-amzn-requestid", "x-amzn-request-id", "x-amz-request-id"]
            .iter()
            .find_map(|name| response.headers().get(*name))
            .and_then(|value| value.to_str().ok())
            .and_then(normalize_diagnostic_value)
            .map(|value| redact_request_text(&value, &headers));
        let response_error_type = response
            .headers()
            .get("x-amzn-errortype")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let status = response.status().as_u16();
        if !response.status().is_success() {
            let error_body = read_capped_body(&mut response, MAX_ERROR_BODY_BYTES, signal)
                .await
                .map_err(|error| BedrockStreamError::plain(error.to_string()))?;
            return Err(http_error(
                status,
                &error_body,
                response_request_id.as_deref(),
                response_error_type.as_deref(),
                &headers,
            ));
        }

        let mut frames = EventStreamFrames::default();
        let mut state = FoldState::new(model);
        let fold_context = StreamFoldContext {
            base: &options.base,
            model,
            response_request_id: response_request_id.as_deref(),
            request_headers: &headers,
        };
        let mut bytes = response.bytes_stream();
        let read_result = read_response_stream(
            &mut bytes,
            signal,
            &mut frames,
            &mut state,
            &fold_context,
            sender,
        )
        .await;
        let flush_result = state.flush_redacted(sender).await;
        let result = match (read_result, flush_result) {
            (Err(error), _) | (Ok(()), Err(error)) => Err(error),
            (Ok(()), Ok(())) => state.settle(),
        };
        match result {
            Ok(reason) => Ok(reason),
            Err(mut error) => {
                if error.diagnostic.is_none() {
                    error.diagnostic =
                        failure_diagnostic(None, None, response_request_id.as_deref(), &headers);
                }
                error.message = redact_request_text(&error.message, &headers);
                Err(error)
            }
        }
    }
}

impl ChatApi for BedrockConverseStreamApi {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.stream_with(
            model,
            context,
            BedrockOptions {
                base: options,
                ..BedrockOptions::default()
            },
        )
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        let options = BedrockOptions::from_simple(model, &context, &options);
        self.stream_with(model, context, options)
    }
}

/// One terminal stream failure plus the diagnostic metadata pi attaches in
/// its catch path.
struct BedrockStreamError {
    message: String,
    diagnostic: Option<Box<AssistantMessageDiagnostic>>,
}

impl BedrockStreamError {
    fn plain(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            diagnostic: None,
        }
    }
}

async fn send_failure_diagnostic(
    sender: &mut AssistantStreamSender,
    error: BedrockStreamError,
) -> String {
    if let Some(diagnostic) = error.diagnostic {
        sender
            .metadata(Metadata::Diagnostic(*diagnostic))
            .await
            .ok();
    }
    error.message
}

async fn read_response_stream(
    bytes: &mut (impl Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Unpin),
    signal: &CancellationToken,
    frames: &mut EventStreamFrames,
    state: &mut FoldState,
    context: &StreamFoldContext<'_>,
    sender: &mut AssistantStreamSender,
) -> Result<(), BedrockStreamError> {
    loop {
        let next = tokio::select! {
            biased;
            () = signal.cancelled() => return Err(BedrockStreamError::plain("Request aborted")),
            next = bytes.next() => next,
        };
        let Some(chunk) = next else {
            break;
        };
        let chunk = chunk.map_err(|error| stream_chunk_error(&error, context.request_headers))?;
        frames.push(&chunk);
        fold_available_frames(frames, state, context, sender).await?;
    }
    frames.finish()?;
    if signal.is_cancelled() {
        return Err(BedrockStreamError::plain("Request was aborted"));
    }
    Ok(())
}

fn stream_chunk_error(error: &impl ToString, headers: &Map<String, Value>) -> BedrockStreamError {
    BedrockStreamError::plain(redact_request_text(&error.to_string(), headers))
}

fn redact_request_text(text: &str, headers: &Map<String, Value>) -> String {
    redact_key_and_bearer_header_values(text, headers, &["x-api-key"])
}

/// Resolve the bearer at the start of every attempt: explicit Bedrock token,
/// then the resolved API key, then `AWS_BEARER_TOKEN_BEDROCK` through the
/// scoped and injected environments.
fn resolve_bearer(options: &BedrockOptions, ambient: &dyn Env) -> Option<secrecy::SecretString> {
    if let Some(token) = &options.bearer_token
        && !token.expose_secret().is_empty()
    {
        return Some(token.clone());
    }
    if let Some(key) = &options.base.api_key
        && !key.expose_secret().is_empty()
    {
        return Some(key.clone());
    }
    env_value(
        "AWS_BEARER_TOKEN_BEDROCK",
        options.base.env.as_ref(),
        ambient,
    )
    .map(secrecy::SecretString::from)
}

/// Headers owned by the bearer transport. Caller headers cannot overwrite
/// authorization, host or `x-amz-*`, matching pi's middleware.
fn request_headers(
    bearer: &secrecy::SecretString,
    base: &StreamOptions,
    model: &Model,
) -> Map<String, Value> {
    let target = crate::identity::ClientIdentityTarget {
        provider: model.provider.as_str().to_owned(),
        base_url: model.base_url.clone(),
    };
    let mut identity = Map::new();
    for (name, value) in crate::identity::get_identity_headers(
        &target,
        base.identity.as_ref(),
        crate::identity::OVO_PRODUCT,
        crate::identity::OVO_VERSION,
    ) {
        identity.insert(name, Value::from(value));
    }
    let mut merged: Map<String, Value> =
        crate::http::headers::provider_headers_to_record(&[Some(&identity), base.headers.as_ref()])
            .unwrap_or_default()
            .into_iter()
            .filter(|(name, _)| !is_reserved_header(name))
            .collect();
    merged.insert(
        "authorization".into(),
        Value::from(format!("Bearer {}", bearer.expose_secret())),
    );
    merged
}

fn is_reserved_header(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "authorization" || lower == "host" || lower.starts_with("x-amz-")
}

/// Incremental frame input. Advertised total, header and payload lengths are
/// checked as soon as their prelude bytes arrive, before the frame can make
/// the accumulation buffer grow.
struct EventStreamFrames {
    buffer: BytesMut,
    decoder: MessageFrameDecoder,
    frame_started: bool,
}

impl Default for EventStreamFrames {
    fn default() -> Self {
        Self {
            buffer: BytesMut::new(),
            decoder: MessageFrameDecoder::new(),
            frame_started: false,
        }
    }
}

impl EventStreamFrames {
    fn push(&mut self, chunk: &[u8]) {
        self.buffer.extend_from_slice(chunk);
    }

    fn next_item(&mut self) -> Result<Option<FrameItem>, BedrockStreamError> {
        if !self.frame_started
            && let Some(prefix) = self.buffer.first_chunk::<4>()
        {
            let advertised = u32::from_be_bytes(*prefix) as usize;
            if advertised > MAX_FRAME_BYTES {
                return Err(BedrockStreamError::plain(format!(
                    "Bedrock event frame length {advertised} exceeds the {MAX_FRAME_BYTES} byte limit"
                )));
            }
        }
        if !self.frame_started
            && let Some(prefix) = self.buffer.first_chunk::<8>()
        {
            let headers = u32::from_be_bytes([prefix[4], prefix[5], prefix[6], prefix[7]]) as usize;
            let advertised =
                u32::from_be_bytes([prefix[0], prefix[1], prefix[2], prefix[3]]) as usize;
            if headers > MAX_FRAME_HEADERS_BYTES {
                return Err(BedrockStreamError::plain(format!(
                    "Bedrock event frame header length {headers} exceeds the {MAX_FRAME_HEADERS_BYTES} byte limit"
                )));
            }
            let payload = advertised.saturating_sub(headers.saturating_add(FRAME_OVERHEAD_BYTES));
            if payload > MAX_FRAME_PAYLOAD_BYTES {
                return Err(BedrockStreamError::plain(format!(
                    "Bedrock event frame payload length {payload} exceeds the {MAX_FRAME_PAYLOAD_BYTES} byte limit"
                )));
            }
        }
        let can_start = !self.frame_started && self.buffer.remaining() >= PRELUDE_BYTES;
        let decoded = self
            .decoder
            .decode_frame(&mut self.buffer)
            .map_err(|error| BedrockStreamError::plain(error.to_string()))?;
        match decoded {
            DecodedFrame::Incomplete => {
                self.frame_started |= can_start;
                Ok(None)
            }
            DecodedFrame::Complete(message) => {
                self.frame_started = false;
                decode_message(&message).map(Some)
            }
        }
    }

    fn finish(&self) -> Result<(), BedrockStreamError> {
        if self.frame_started || !self.buffer.is_empty() {
            return Err(BedrockStreamError::plain(
                "Bedrock event stream ended in a truncated frame",
            ));
        }
        Ok(())
    }
}

/// A typed stream event decoded once at the wire boundary, an exception item
/// thrown by the SDK unmarshaller, or an unmodeled event the SDK skips.
enum FrameItem {
    Event(BedrockEvent),
    Exception(StreamException),
    Skip,
}

struct BedrockEvent {
    hook: Value,
    kind: BedrockEventKind,
}

enum BedrockEventKind {
    MessageStart {
        role: String,
    },
    ContentBlockStart {
        index: usize,
        tool: Option<WireToolUseStart>,
    },
    ContentBlockDelta {
        index: usize,
        delta: WireDelta,
    },
    ContentBlockStop {
        index: usize,
    },
    MessageStop {
        reason: String,
    },
    Metadata {
        usage: Option<WireUsage>,
    },
}

struct WireToolUseStart {
    id: String,
    name: String,
}

enum WireDelta {
    Empty,
    Text(String),
    ToolUse {
        input: Option<String>,
    },
    Reasoning {
        text: Option<String>,
        signature: Option<String>,
        redacted: Option<WireRedactedContent>,
    },
}

struct WireRedactedContent {
    canonical: String,
    bytes: Vec<u8>,
}

struct WireUsage {
    input: Option<u64>,
    output: Option<u64>,
    total: Option<u64>,
    cache_read: Option<u64>,
    cache_write: Option<u64>,
    cache_details: Option<Vec<WireCacheDetail>>,
}

struct WireCacheDetail {
    ttl: Option<String>,
    input_tokens: Option<u64>,
}

enum StreamException {
    Modeled { code: String, message: String },
    Unknown { error_type: String, payload: Value },
    Error { code: String, message: String },
}

fn malformed_wire(detail: impl Into<String>) -> BedrockStreamError {
    BedrockStreamError::plain(format!("Malformed Bedrock event stream: {}", detail.into()))
}

/// Decode one binary frame into the SDK union shape `{eventType: payload}`.
/// Unmodeled events never reach the provider hook, as in the SDK union.
fn decode_message(message: &Message) -> Result<FrameItem, BedrockStreamError> {
    let mut message_type = None;
    let mut error_code = None;
    let mut error_message = None;
    for header in message.headers() {
        let Ok(value) = header.value().as_string() else {
            continue;
        };
        let value = value.as_str().to_owned();
        match header.name().as_str() {
            ":message-type" => message_type = Some(value),
            ":error-code" => error_code = Some(value),
            ":error-message" => error_message = Some(value),
            _ => {}
        }
    }
    if message_type.as_deref() == Some("error") {
        let code = error_code.ok_or_else(|| malformed_wire("error frame without :error-code"))?;
        let text = error_message.unwrap_or_else(|| "UnknownError".to_owned());
        return Ok(FrameItem::Exception(StreamException::Error {
            code,
            message: text,
        }));
    }
    let parsed = aws_smithy_eventstream::smithy::parse_response_headers(message)
        .map_err(|error| malformed_wire(error.to_string()))?;
    let kind = parsed.smithy_type.as_str().to_owned();
    if parsed.message_type.as_str() == "event"
        && !matches!(
            kind.as_str(),
            "messageStart"
                | "contentBlockStart"
                | "contentBlockDelta"
                | "contentBlockStop"
                | "messageStop"
                | "metadata"
        )
    {
        return Ok(FrameItem::Skip);
    }

    let payload_bytes = message.payload();
    let payload: Value = if payload_bytes.is_empty() {
        Value::Object(Map::new())
    } else {
        let text = std::str::from_utf8(payload_bytes)
            .map_err(|error| malformed_wire(format!("payload is not UTF-8: {error}")))?;
        crate::json::from_str(text)
            .map_err(|error| malformed_wire(format!("payload is not JSON: {error}")))?
    };
    let object = payload
        .as_object()
        .ok_or_else(|| malformed_wire("payload is not a JSON object"))?;

    if parsed.message_type.as_str() == "exception" {
        let code = match kind.as_str() {
            "internalServerException" => "InternalServerException",
            "modelStreamErrorException" => "ModelStreamErrorException",
            "validationException" => "ValidationException",
            "throttlingException" => "ThrottlingException",
            "serviceUnavailableException" => "ServiceUnavailableException",
            _ => {
                return Ok(FrameItem::Exception(StreamException::Unknown {
                    error_type: kind,
                    payload,
                }));
            }
        };
        let text = object
            .get("message")
            .or_else(|| object.get("Message"))
            .and_then(Value::as_str)
            .unwrap_or("Unknown")
            .to_owned();
        return Ok(FrameItem::Exception(StreamException::Modeled {
            code: code.to_owned(),
            message: text,
        }));
    }

    parse_event(&kind, object).map(FrameItem::Event)
}

fn parse_event(
    kind: &str,
    object: &Map<String, Value>,
) -> Result<BedrockEvent, BedrockStreamError> {
    let event_type = kind;
    let (hook, kind) = match kind {
        "messageStart" => {
            let role = required_string(object, "role", "messageStart.role")?;
            (
                json!({ "role": role }),
                BedrockEventKind::MessageStart { role },
            )
        }
        "contentBlockStart" => {
            let index = wire_content_index(object)?;
            let tool = parse_tool_start(object)?;
            let start = tool.as_ref().map(|tool| {
                json!({
                    "toolUse": {
                        "toolUseId": tool.id,
                        "name": tool.name,
                    }
                })
            });
            let mut body = Map::new();
            if let Some(start) = start {
                body.insert("start".into(), start);
            }
            body.insert("contentBlockIndex".into(), Value::from(index));
            (
                Value::Object(body),
                BedrockEventKind::ContentBlockStart { index, tool },
            )
        }
        "contentBlockDelta" => {
            let index = wire_content_index(object)?;
            let (delta_hook, delta) = parse_delta(object)?;
            let mut body = Map::new();
            if let Some(delta_hook) = delta_hook {
                body.insert("delta".into(), delta_hook);
            }
            body.insert("contentBlockIndex".into(), Value::from(index));
            (
                Value::Object(body),
                BedrockEventKind::ContentBlockDelta { index, delta },
            )
        }
        "contentBlockStop" => {
            let index = wire_content_index(object)?;
            (
                json!({ "contentBlockIndex": index }),
                BedrockEventKind::ContentBlockStop { index },
            )
        }
        "messageStop" => {
            let reason = required_string(object, "stopReason", "messageStop.stopReason")?;
            (
                json!({ "stopReason": reason }),
                BedrockEventKind::MessageStop { reason },
            )
        }
        "metadata" => {
            let usage = parse_usage(object)?;
            let mut body = Map::new();
            if let Some(usage) = &usage {
                body.insert("usage".into(), usage_hook(usage));
            }
            (Value::Object(body), BedrockEventKind::Metadata { usage })
        }
        _ => return Err(malformed_wire(format!("unhandled modeled event {kind}"))),
    };
    let mut outer = Map::new();
    outer.insert(event_type.to_owned(), hook);
    Ok(BedrockEvent {
        hook: Value::Object(outer),
        kind,
    })
}

fn parse_tool_start(
    object: &Map<String, Value>,
) -> Result<Option<WireToolUseStart>, BedrockStreamError> {
    let Some(start) = object.get("start") else {
        return Ok(None);
    };
    let start = start
        .as_object()
        .ok_or_else(|| malformed_wire("contentBlockStart.start is not an object"))?;
    let Some(tool) = start.get("toolUse") else {
        return Ok(None);
    };
    let tool = tool
        .as_object()
        .ok_or_else(|| malformed_wire("contentBlockStart.start.toolUse is not an object"))?;
    let id = optional_string(
        tool,
        "toolUseId",
        "contentBlockStart.start.toolUse.toolUseId",
    )?
    .unwrap_or_default();
    let name =
        optional_string(tool, "name", "contentBlockStart.start.toolUse.name")?.unwrap_or_default();
    Ok(Some(WireToolUseStart { id, name }))
}

fn parse_delta(
    object: &Map<String, Value>,
) -> Result<(Option<Value>, WireDelta), BedrockStreamError> {
    let Some(delta) = object.get("delta") else {
        return Ok((None, WireDelta::Empty));
    };
    let delta = delta
        .as_object()
        .ok_or_else(|| malformed_wire("contentBlockDelta.delta is not an object"))?;
    let members = ["text", "toolUse", "reasoningContent"]
        .iter()
        .filter(|key| delta.contains_key(**key))
        .count();
    if members > 1 {
        return Err(malformed_wire(
            "contentBlockDelta.delta has more than one union member",
        ));
    }
    if let Some(text) = delta.get("text") {
        let text = text
            .as_str()
            .ok_or_else(|| malformed_wire("contentBlockDelta.delta.text is not a string"))?;
        return Ok((
            Some(json!({ "text": text })),
            WireDelta::Text(text.to_owned()),
        ));
    }
    if let Some(tool_use) = delta.get("toolUse") {
        let tool_use = tool_use
            .as_object()
            .ok_or_else(|| malformed_wire("contentBlockDelta.delta.toolUse is not an object"))?;
        let input = optional_string(tool_use, "input", "contentBlockDelta.delta.toolUse.input")?;
        let mut body = Map::new();
        if let Some(input) = &input {
            body.insert("input".into(), Value::from(input.clone()));
        }
        return Ok((
            Some(json!({ "toolUse": Value::Object(body) })),
            WireDelta::ToolUse { input },
        ));
    }
    if let Some(reasoning) = delta.get("reasoningContent") {
        let reasoning = reasoning.as_object().ok_or_else(|| {
            malformed_wire("contentBlockDelta.delta.reasoningContent is not an object")
        })?;
        let text = optional_string(
            reasoning,
            "text",
            "contentBlockDelta.delta.reasoningContent.text",
        )?;
        let signature = optional_string(
            reasoning,
            "signature",
            "contentBlockDelta.delta.reasoningContent.signature",
        )?;
        let redacted = match reasoning.get("redactedContent") {
            None => None,
            Some(value) => {
                let redacted_text = value.as_str().ok_or_else(|| {
                    malformed_wire(
                        "contentBlockDelta.delta.reasoningContent.redactedContent is not a string",
                    )
                })?;
                Some(decode_stream_blob(redacted_text)?)
            }
        };
        let mut body = Map::new();
        if let Some(redacted) = &redacted {
            body.insert(
                "redactedContent".into(),
                Value::from(redacted.canonical.clone()),
            );
        }
        if let Some(signature) = &signature {
            body.insert("signature".into(), Value::from(signature.clone()));
        }
        if let Some(text) = &text {
            body.insert("text".into(), Value::from(text.clone()));
        }
        return Ok((
            Some(json!({ "reasoningContent": Value::Object(body) })),
            WireDelta::Reasoning {
                text,
                signature,
                redacted,
            },
        ));
    }
    Ok((Some(Value::Object(Map::new())), WireDelta::Empty))
}

/// Stream blobs are strict padded base64 at the wire edge. The request-side
/// decoder accepts browser `atob` spellings, but AWS's response blobs do not.
fn decode_stream_blob(text: &str) -> Result<WireRedactedContent, BedrockStreamError> {
    if !text.is_ascii() {
        return Err(malformed_wire("redactedContent is not ASCII base64"));
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(text)
        .map_err(|_| malformed_wire("redactedContent is not valid padded base64"))?;
    let canonical = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Ok(WireRedactedContent { canonical, bytes })
}

fn parse_usage(object: &Map<String, Value>) -> Result<Option<WireUsage>, BedrockStreamError> {
    let Some(usage) = object.get("usage") else {
        return Ok(None);
    };
    let usage = usage
        .as_object()
        .ok_or_else(|| malformed_wire("metadata.usage is not an object"))?;
    let input = optional_u64(usage, "inputTokens", "metadata.usage.inputTokens")?;
    let output = optional_u64(usage, "outputTokens", "metadata.usage.outputTokens")?;
    let total = optional_u64(usage, "totalTokens", "metadata.usage.totalTokens")?;
    let cache_read = optional_u64(
        usage,
        "cacheReadInputTokens",
        "metadata.usage.cacheReadInputTokens",
    )?;
    let cache_write = optional_u64(
        usage,
        "cacheWriteInputTokens",
        "metadata.usage.cacheWriteInputTokens",
    )?;
    let cache_details = match usage.get("cacheDetails") {
        None => None,
        Some(Value::Array(entries)) => Some(
            entries
                .iter()
                .map(|entry| {
                    let entry = entry
                        .as_object()
                        .ok_or_else(|| malformed_wire("cacheDetails entry is not an object"))?;
                    Ok(WireCacheDetail {
                        ttl: optional_string(entry, "ttl", "cacheDetails.ttl")?,
                        input_tokens: optional_u64(
                            entry,
                            "inputTokens",
                            "cacheDetails.inputTokens",
                        )?,
                    })
                })
                .collect::<Result<Vec<_>, BedrockStreamError>>()?,
        ),
        Some(_) => {
            return Err(malformed_wire(
                "metadata.usage.cacheDetails is not an array",
            ));
        }
    };
    Ok(Some(WireUsage {
        input,
        output,
        total,
        cache_read,
        cache_write,
        cache_details,
    }))
}

fn usage_hook(usage: &WireUsage) -> Value {
    let mut body = Map::new();
    if let Some(input) = usage.input {
        body.insert("inputTokens".into(), Value::from(input));
    }
    if let Some(output) = usage.output {
        body.insert("outputTokens".into(), Value::from(output));
    }
    if let Some(total) = usage.total {
        body.insert("totalTokens".into(), Value::from(total));
    }
    if let Some(cache_read) = usage.cache_read {
        body.insert("cacheReadInputTokens".into(), Value::from(cache_read));
    }
    if let Some(cache_write) = usage.cache_write {
        body.insert("cacheWriteInputTokens".into(), Value::from(cache_write));
    }
    if let Some(details) = &usage.cache_details {
        body.insert(
            "cacheDetails".into(),
            Value::Array(
                details
                    .iter()
                    .map(|detail| {
                        let mut object = Map::new();
                        if let Some(ttl) = &detail.ttl {
                            object.insert("ttl".into(), Value::from(ttl.clone()));
                        }
                        if let Some(tokens) = detail.input_tokens {
                            object.insert("inputTokens".into(), Value::from(tokens));
                        }
                        Value::Object(object)
                    })
                    .collect(),
            ),
        );
    }
    Value::Object(body)
}

fn required_string(
    object: &Map<String, Value>,
    key: &str,
    path: &str,
) -> Result<String, BedrockStreamError> {
    optional_string(object, key, path)?.ok_or_else(|| malformed_wire(format!("{path} is missing")))
}

fn optional_string(
    object: &Map<String, Value>,
    key: &str,
    path: &str,
) -> Result<Option<String>, BedrockStreamError> {
    object.get(key).map_or_else(
        || Ok(None),
        |value| {
            value
                .as_str()
                .map(str::to_owned)
                .map(Some)
                .ok_or_else(|| malformed_wire(format!("{path} is not a string")))
        },
    )
}

fn optional_u64(
    object: &Map<String, Value>,
    key: &str,
    path: &str,
) -> Result<Option<u64>, BedrockStreamError> {
    object.get(key).map_or_else(
        || Ok(None),
        |value| {
            value
                .as_u64()
                .map(Some)
                .ok_or_else(|| malformed_wire(format!("{path} is not a nonnegative integer")))
        },
    )
}

fn wire_content_index(object: &Map<String, Value>) -> Result<usize, BedrockStreamError> {
    optional_u64(object, "contentBlockIndex", "contentBlockIndex")?
        .and_then(|index| usize::try_from(index).ok())
        .ok_or_else(|| malformed_wire("contentBlockIndex is not a nonnegative integer"))
}

async fn fold_available_frames(
    frames: &mut EventStreamFrames,
    state: &mut FoldState,
    context: &StreamFoldContext<'_>,
    sender: &mut AssistantStreamSender,
) -> Result<(), BedrockStreamError> {
    while let Some(item) = frames.next_item()? {
        state.fold_item(item, context, sender).await?;
    }
    Ok(())
}

struct StreamFoldContext<'a> {
    base: &'a StreamOptions,
    model: &'a Model,
    response_request_id: Option<&'a str>,
    request_headers: &'a Map<String, Value>,
}

/// Fold one SDK-shaped provider event with pi's `handleContentBlock*` rules.
struct FoldState {
    model: Model,
    started: bool,
    open: IndexMap<usize, OpenBlock>,
    stop: Option<StopState>,
    retained_redacted_bytes: usize,
}

enum StopState {
    Done(DoneReason),
    Error(String),
}

struct OpenBlock {
    content_index: usize,
    kind: OpenKind,
}

enum OpenKind {
    Text { text: String },
    Thinking(ThinkingState),
    Tool,
}

struct ThinkingState {
    thinking: String,
    signature: String,
    redacted: bool,
    redacted_chunks: Vec<Vec<u8>>,
}

impl FoldState {
    fn new(model: &Model) -> Self {
        Self {
            model: model.clone(),
            started: false,
            open: IndexMap::new(),
            stop: None,
            retained_redacted_bytes: 0,
        }
    }

    fn require_started(&self, event: &str) -> Result<(), BedrockStreamError> {
        if self.started {
            return Ok(());
        }
        Err(malformed_wire(format!("{event} before messageStart")))
    }

    fn ensure_open_slot(&self, provider_index: usize) -> Result<(), BedrockStreamError> {
        if self.open.contains_key(&provider_index) || self.open.len() < MAX_OPEN_BLOCKS {
            return Ok(());
        }
        Err(malformed_wire(format!(
            "more than {MAX_OPEN_BLOCKS} open content blocks"
        )))
    }

    async fn fold_item(
        &mut self,
        item: FrameItem,
        context: &StreamFoldContext<'_>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        match item {
            FrameItem::Event(event) => {
                on_provider_stream_event(context.base, &event.hook, context.model).await;
                self.fold_event(event.kind, context, sender).await
            }
            FrameItem::Exception(exception) => Err(stream_exception_error(
                exception,
                context.response_request_id,
                context.request_headers,
            )),
            FrameItem::Skip => Ok(()),
        }
    }

    async fn fold_event(
        &mut self,
        event: BedrockEventKind,
        context: &StreamFoldContext<'_>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        match event {
            BedrockEventKind::MessageStart { role } => self.message_start(&role, sender).await,
            BedrockEventKind::ContentBlockStart { index, tool } => {
                self.content_block_start(index, tool, sender).await
            }
            BedrockEventKind::ContentBlockDelta { index, delta } => {
                self.content_block_delta(index, delta, sender).await
            }
            BedrockEventKind::ContentBlockStop { index } => {
                self.content_block_stop(index, sender).await
            }
            BedrockEventKind::MessageStop { reason } => {
                self.message_stop(&reason, context.request_headers, sender)
                    .await
            }
            BedrockEventKind::Metadata { usage } => self.metadata(usage, sender).await,
        }
    }

    async fn message_start(
        &mut self,
        role: &str,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        if role != "assistant" {
            return Err(BedrockStreamError::plain(
                "Unexpected assistant message start but got user message start instead",
            ));
        }
        if self.started {
            return Err(malformed_wire("duplicate messageStart"));
        }
        self.started = true;
        sender
            .start()
            .await
            .map_err(|_| BedrockStreamError::plain(closed()))
    }

    async fn content_block_start(
        &mut self,
        index: usize,
        tool: Option<WireToolUseStart>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("contentBlockStart")?;
        let Some(tool) = tool else {
            return Ok(());
        };
        self.ensure_open_slot(index)?;
        let call = ToolCall {
            id: tool.id,
            name: tool.name,
            arguments: Map::new(),
            thought_signature: None,
            namespace: None,
            arguments_error: None,
        };
        let content_index = sender
            .toolcall_start(call)
            .await
            .map_err(|_| BedrockStreamError::plain(closed()))?;
        self.open.insert(
            index,
            OpenBlock {
                content_index,
                kind: OpenKind::Tool,
            },
        );
        Ok(())
    }

    async fn content_block_delta(
        &mut self,
        provider_index: usize,
        delta: WireDelta,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("contentBlockDelta")?;
        match delta {
            WireDelta::Empty => Ok(()),
            WireDelta::Text(text) => self.text_delta(provider_index, &text, sender).await,
            WireDelta::ToolUse { input } => {
                self.tool_delta(provider_index, input.as_deref().unwrap_or_default(), sender)
                    .await
            }
            WireDelta::Reasoning {
                text,
                signature,
                redacted,
            } => {
                self.reasoning_delta(provider_index, text, signature, redacted, sender)
                    .await
            }
        }
    }

    async fn text_delta(
        &mut self,
        provider_index: usize,
        text: &str,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.ensure_open_slot(provider_index)?;
        let open = match self.open.entry(provider_index) {
            Entry::Vacant(entry) => {
                let content_index = sender
                    .text_start()
                    .await
                    .map_err(|_| BedrockStreamError::plain(closed()))?;
                entry.insert(OpenBlock {
                    content_index,
                    kind: OpenKind::Text {
                        text: String::new(),
                    },
                })
            }
            Entry::Occupied(entry) => entry.into_mut(),
        };
        let OpenKind::Text { text: block } = &mut open.kind else {
            return Ok(());
        };
        block.push_str(text);
        let index = open.content_index;
        sender
            .text_delta(index, text)
            .await
            .map_err(|_| BedrockStreamError::plain(closed()))
    }

    async fn tool_delta(
        &self,
        provider_index: usize,
        input: &str,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        let Some(open) = self.open.get(&provider_index) else {
            return Ok(());
        };
        if !matches!(open.kind, OpenKind::Tool) {
            return Ok(());
        }
        sender
            .toolcall_delta(open.content_index, input)
            .await
            .map_err(|_| BedrockStreamError::plain(closed()))
    }

    async fn reasoning_delta(
        &mut self,
        provider_index: usize,
        text: Option<String>,
        signature: Option<String>,
        redacted: Option<WireRedactedContent>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.ensure_open_slot(provider_index)?;
        let open = match self.open.entry(provider_index) {
            Entry::Vacant(entry) => {
                let content_index = sender
                    .thinking_start()
                    .await
                    .map_err(|_| BedrockStreamError::plain(closed()))?;
                entry.insert(OpenBlock {
                    content_index,
                    kind: OpenKind::Thinking(ThinkingState {
                        thinking: String::new(),
                        signature: String::new(),
                        redacted: false,
                        redacted_chunks: Vec::new(),
                    }),
                })
            }
            Entry::Occupied(entry) => entry.into_mut(),
        };
        let OpenKind::Thinking(block) = &mut open.kind else {
            return Ok(());
        };
        let index = open.content_index;
        if let Some(text) = text
            && !text.is_empty()
        {
            block.thinking.push_str(&text);
            sender
                .thinking_delta(index, &text)
                .await
                .map_err(|_| BedrockStreamError::plain(closed()))?;
        }
        if let Some(signature) = signature
            && !signature.is_empty()
            && !block.redacted
        {
            block.signature.push_str(&signature);
            patch_thinking(index, block, sender).await?;
        }
        if let Some(redacted) = redacted
            && !redacted.bytes.is_empty()
        {
            let total = self
                .retained_redacted_bytes
                .checked_add(redacted.bytes.len())
                .ok_or_else(|| malformed_wire("retained redactedContent length overflows"))?;
            if total > MAX_RETAINED_REDACTED_BYTES {
                return Err(malformed_wire(format!(
                    "retained redactedContent exceeds the {MAX_RETAINED_REDACTED_BYTES} byte limit"
                )));
            }
            self.retained_redacted_bytes = total;
            if !block.redacted {
                block.redacted = true;
                block.signature.clear();
                patch_thinking(index, block, sender).await?;
                block.thinking.push_str(REDACTED_THINKING_PLACEHOLDER);
                sender
                    .thinking_delta(index, REDACTED_THINKING_PLACEHOLDER)
                    .await
                    .map_err(|_| BedrockStreamError::plain(closed()))?;
            }
            block.redacted_chunks.push(redacted.bytes);
        }
        Ok(())
    }

    async fn content_block_stop(
        &mut self,
        provider_index: usize,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("contentBlockStop")?;
        let Some(open) = self.open.shift_remove(&provider_index) else {
            return Ok(());
        };
        let index = open.content_index;
        match open.kind {
            OpenKind::Text { text } => {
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
            OpenKind::Thinking(mut state) => {
                take_redacted_signature(&mut state, &mut self.retained_redacted_bytes);
                sender.thinking_end(index, thinking_content(&state)).await
            }
            OpenKind::Tool => sender.toolcall_end(index).await,
        }
        .map_err(|_| BedrockStreamError::plain(closed()))
    }

    async fn message_stop(
        &mut self,
        reason: &str,
        request_headers: &Map<String, Value>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("messageStop")?;
        let published_reason = redact_request_text(reason, request_headers);
        send(sender, Metadata::RawStopReason(published_reason.clone()))
            .await
            .map_err(BedrockStreamError::plain)?;
        self.stop = Some(match reason {
            "end_turn" | "stop_sequence" => StopState::Done(DoneReason::Stop),
            "max_tokens" | "model_context_window_exceeded" => StopState::Done(DoneReason::Length),
            "tool_use" => StopState::Done(DoneReason::ToolUse),
            _ => StopState::Error(format!("Provider stopped with: {published_reason}")),
        });
        Ok(())
    }

    async fn metadata(
        &self,
        wire_usage: Option<WireUsage>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("metadata")?;
        let Some(raw) = wire_usage else {
            return Ok(());
        };
        let input = raw.input.unwrap_or_default();
        let output = raw.output.unwrap_or_default();
        let cache_read = raw.cache_read.unwrap_or_default();
        let cache_write = raw.cache_write.unwrap_or_default();
        let cache_write1h = raw.cache_details.map(cache_write_1h).transpose()?;
        if cache_write1h.unwrap_or_default() > cache_write {
            return Err(malformed_wire(
                "cacheDetails inputTokens exceed cacheWriteInputTokens",
            ));
        }
        input
            .checked_add(cache_read)
            .and_then(|sum| sum.checked_add(cache_write))
            .ok_or_else(|| malformed_wire("metadata.usage billed input token count overflows"))?;
        let reported_total = raw.total.unwrap_or_default();
        let fallback_total = input
            .checked_add(output)
            .ok_or_else(|| malformed_wire("metadata.usage total token count overflows"))?;
        let mut usage = Usage {
            input,
            output,
            cache_read,
            cache_write,
            total_tokens: if reported_total == 0 {
                fallback_total
            } else {
                reported_total
            },
            cache_write1h,
            ..Usage::default()
        };
        calculate_cost(&self.model, &mut usage);
        send(sender, Metadata::Usage(usage))
            .await
            .map_err(BedrockStreamError::plain)
    }

    async fn flush_redacted(
        &mut self,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        let retained = &mut self.retained_redacted_bytes;
        for open in self.open.values_mut() {
            let OpenKind::Thinking(state) = &mut open.kind else {
                continue;
            };
            if take_redacted_signature(state, retained).is_some() {
                patch_thinking(open.content_index, state, sender).await?;
            }
        }
        Ok(())
    }

    fn settle(self) -> Result<DoneReason, BedrockStreamError> {
        match self.stop {
            None => Err(BedrockStreamError::plain(
                "Bedrock stream ended without a stop reason",
            )),
            Some(StopState::Error(message)) => Err(BedrockStreamError::plain(message)),
            Some(StopState::Done(reason)) => Ok(reason),
        }
    }
}

fn cache_write_1h(details: Vec<WireCacheDetail>) -> Result<u64, BedrockStreamError> {
    let mut sum = 0u64;
    for detail in details {
        if detail.ttl.as_deref() != Some("1h") {
            continue;
        }
        sum = sum
            .checked_add(detail.input_tokens.unwrap_or_default())
            .ok_or_else(|| malformed_wire("cacheDetails token count overflows"))?;
    }
    Ok(sum)
}

fn thinking_content(state: &ThinkingState) -> ThinkingContent {
    ThinkingContent {
        thinking: state.thinking.clone(),
        thinking_signature: Some(state.signature.clone()),
        redacted: state.redacted.then_some(true),
    }
}

async fn patch_thinking(
    index: usize,
    state: &ThinkingState,
    sender: &mut AssistantStreamSender,
) -> Result<(), BedrockStreamError> {
    sender
        .patch(
            index,
            AssistantContentBlock::Thinking(thinking_content(state)),
        )
        .await
        .map_err(|_| BedrockStreamError::plain(closed()))
}

/// Move retained chunks into the block signature. Returns whether chunks were
/// present; an already-flushed block needs no second patch.
fn take_redacted_signature(state: &mut ThinkingState, retained: &mut usize) -> Option<String> {
    if state.redacted_chunks.is_empty() {
        return None;
    }
    let length = state.redacted_chunks.iter().map(Vec::len).sum::<usize>();
    let mut bytes = Vec::with_capacity(length);
    for chunk in state.redacted_chunks.drain(..) {
        bytes.extend_from_slice(&chunk);
    }
    *retained = retained.saturating_sub(length);
    let signature = base64::engine::general_purpose::STANDARD.encode(bytes);
    state.signature.clone_from(&signature);
    Some(signature)
}

fn normalize_diagnostic_value(value: &str) -> Option<String> {
    let trimmed = crate::text::js_trim(value);
    if trimmed.is_empty() || crate::text::js_len(trimmed) > MAX_DIAGNOSTIC_VALUE_CHARS {
        return None;
    }
    Some(trimmed.to_owned())
}

fn failure_diagnostic(
    status: Option<u16>,
    error_code: Option<&str>,
    request_id: Option<&str>,
    request_headers: &Map<String, Value>,
) -> Option<Box<AssistantMessageDiagnostic>> {
    let mut details = Map::new();
    if let Some(status) = status {
        details.insert("status".into(), Value::from(status));
    }
    if let Some(code) = error_code.filter(|code| code.ends_with("Exception"))
        && let Some(code) = normalize_diagnostic_value(code)
    {
        details.insert(
            "errorCode".into(),
            Value::from(redact_request_text(&code, request_headers)),
        );
    }
    if let Some(request_id) = request_id.and_then(normalize_diagnostic_value) {
        details.insert(
            "requestId".into(),
            Value::from(redact_request_text(&request_id, request_headers)),
        );
    }
    if details.is_empty() {
        return None;
    }
    Some(Box::new(AssistantMessageDiagnostic {
        kind: "bedrock_response_failure".into(),
        timestamp: crate::stream::accumulator::wall_ms(),
        error: None,
        details: Some(details),
    }))
}

fn format_bedrock_error(
    core: &str,
    prefix: Option<&str>,
    status: Option<u16>,
    body: Option<&str>,
) -> String {
    let mut fields = Map::new();
    if let Some(status) = status {
        fields.insert("status".into(), Value::from(status));
    }
    if let Some(body) = body {
        fields.insert("body".into(), Value::from(body));
    }
    let normalized = normalize_provider_error(core, Some(&Value::Object(fields)));
    let normalized_core = format_provider_error(&normalized, None);
    let hint = if normalized_core
        .to_lowercase()
        .contains("data retention mode")
    {
        format!(" See {DATA_RETENTION_DOCS} for supported data retention modes.")
    } else {
        String::new()
    };
    prefix.map_or_else(
        || format!("{normalized_core}{hint}"),
        |prefix| format!("{prefix}: {normalized_core}{hint}"),
    )
}

fn sanitize_error_code(raw: &str) -> String {
    let without_list = raw.split(',').next().unwrap_or(raw);
    let without_suffix = without_list.split(':').next().unwrap_or(without_list);
    without_suffix
        .split_once('#')
        .map_or(without_suffix, |(_, code)| code)
        .to_owned()
}

fn exception_prefix(code: &str) -> &str {
    match code {
        "InternalServerException" => "Internal server error",
        "ModelStreamErrorException" => "Model stream error",
        "ValidationException" => "Validation error",
        "ThrottlingException" => "Throttling error",
        "ServiceUnavailableException" => "Service unavailable",
        other => other,
    }
}

fn stream_exception_error(
    exception: StreamException,
    response_request_id: Option<&str>,
    request_headers: &Map<String, Value>,
) -> BedrockStreamError {
    let (code, message) = match exception {
        StreamException::Modeled { code, message } => {
            let message = format_bedrock_error(&message, Some(exception_prefix(&code)), None, None);
            (Some(code), message)
        }
        StreamException::Unknown {
            error_type,
            payload,
        } => {
            let message = crate::json::to_string(&payload).unwrap_or_default();
            (Some(error_type), message)
        }
        StreamException::Error { code, message } => (Some(code), message),
    };
    let diagnostic =
        failure_diagnostic(None, code.as_deref(), response_request_id, request_headers);
    BedrockStreamError {
        message: redact_request_text(&message, request_headers),
        diagnostic,
    }
}

fn http_error(
    status: u16,
    body: &str,
    response_request_id: Option<&str>,
    response_error_type: Option<&str>,
    request_headers: &Map<String, Value>,
) -> BedrockStreamError {
    let parsed = crate::json::from_str::<Value>(body)
        .ok()
        .and_then(|value| value.as_object().cloned());
    let parsed_json = parsed.is_some();
    let core = parsed.as_ref().map_or_else(
        || {
            "expected JSON response body\n  Deserialization error: to see the raw response, inspect the hidden field {error}.$response on this object."
                .to_owned()
        },
        |object| {
            object
                .get("message")
                .or_else(|| object.get("Message"))
                .and_then(Value::as_str)
                .unwrap_or("UnknownError")
                .to_owned()
        },
    );
    let body_code = parsed.as_ref().and_then(|object| {
        object
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case("code"))
            .and_then(|(_, value)| error_code_value(value))
            .or_else(|| object.get("__type").and_then(error_code_value))
    });
    let code = response_error_type
        .map(str::to_owned)
        .or(body_code)
        .map(|kind| sanitize_error_code(&kind))
        .or_else(|| parsed_json.then(|| "Unknown".to_owned()));
    let prefix = code.as_deref().map(exception_prefix);
    let raw_body = if parsed_json {
        None
    } else {
        Some(redact_request_text(body, request_headers))
    };
    let message = format_bedrock_error(&core, prefix, Some(status), raw_body.as_deref());
    let diagnostic = failure_diagnostic(
        Some(status),
        code.as_deref(),
        response_request_id,
        request_headers,
    );
    BedrockStreamError {
        message: redact_request_text(&message, request_headers),
        diagnostic,
    }
}

fn error_code_value(value: &Value) -> Option<String> {
    value
        .as_str()
        .map(str::to_owned)
        .or_else(|| value.as_f64().map(|number| number.to_string()))
}
