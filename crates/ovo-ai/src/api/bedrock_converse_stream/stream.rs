//! Bearer-token transport, AWS `EventStream` decoding and the Bedrock stream fold.

use std::sync::Arc;

use aws_smithy_eventstream::frame::{DecodedFrame, MessageFrameDecoder};
use aws_smithy_types::event_stream::Message;
use base64::Engine as _;
use bytes::{Buf, BytesMut};
use futures::StreamExt;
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
use crate::auth::redact::redact_secret_values;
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
            let outcome = tokio::select! {
                biased;
                () = signal.cancelled() => Err(BedrockStreamError::plain("Request aborted")),
                result = api.run(&model, &context, &options, &signal, &mut sender) => result,
            };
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
        let bearer = resolve_bearer(options, self.env.as_ref()).ok_or_else(|| {
            BedrockStreamError::plain("No Bedrock bearer token for provider: amazon-bedrock")
        })?;
        let payload = prepare_payload(model, context, options, self.env.as_ref(), false)
            .await
            .map_err(|error| {
                BedrockStreamError::plain(redact_secret_values(
                    error.to_string(),
                    [bearer.expose_secret()],
                ))
            })?;
        let url = format!("{}{}", model.base_url, payload.path);
        let request_body = bytes::Bytes::from(payload.body);
        let headers = request_headers(&bearer, &options.base, model);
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
                return Err(BedrockStreamError::plain(redact_secret_values(
                    message,
                    [bearer.expose_secret()],
                )));
            }
        };
        notify_response(&options.base, &response, model).await;
        let response_request_id = response
            .headers()
            .get("x-amzn-requestid")
            .and_then(|value| value.to_str().ok())
            .and_then(normalize_diagnostic_value)
            .map(|value| redact_secret_values(value, [bearer.expose_secret()]));
        let status = response.status().as_u16();
        if !response.status().is_success() {
            let error_body = read_capped_body(&mut response, MAX_ERROR_BODY_BYTES, signal)
                .await
                .map_err(|error| BedrockStreamError::plain(error.to_string()))?;
            return Err(http_error(
                status,
                &error_body,
                response_request_id.as_deref(),
                &bearer,
            ));
        }

        let mut frames = EventStreamFrames::default();
        let mut state = FoldState::new(model);
        let fold_context = StreamFoldContext {
            base: &options.base,
            model,
            response_request_id: response_request_id.as_deref(),
            bearer: &bearer,
        };
        let mut bytes = response.bytes_stream();
        let read_result: Result<(), BedrockStreamError> = async {
            while let Some(chunk) = bytes.next().await {
                let chunk =
                    chunk.map_err(|error| stream_chunk_error(&error, bearer.expose_secret()))?;
                frames.push(&chunk);
                fold_available_frames(&mut frames, &mut state, &fold_context, sender).await?;
            }
            frames.finish()
        }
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
                        failure_diagnostic(None, None, response_request_id.as_deref(), &bearer);
                }
                error.message = redact_secret_values(error.message, [bearer.expose_secret()]);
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

fn stream_chunk_error(error: &impl ToString, bearer: &str) -> BedrockStreamError {
    BedrockStreamError::plain(redact_secret_values(error.to_string(), [bearer]))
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

/// A modeled stream event, or one exception item thrown by the SDK unmarshaller.
enum FrameItem {
    Event(Value),
    Exception(StreamException),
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
    let payload_bytes = message.payload();
    let payload = if payload_bytes.is_empty() {
        Value::Object(Map::new())
    } else {
        let text = std::str::from_utf8(payload_bytes)
            .map_err(|error| malformed_wire(format!("payload is not UTF-8: {error}")))?;
        let mut payload: Value = crate::json::from_str(text)
            .map_err(|error| malformed_wire(format!("payload is not JSON: {error}")))?;
        canonicalize_redacted_content(&mut payload)?;
        payload
    };
    if !payload.is_object() {
        return Err(malformed_wire("payload is not a JSON object"));
    }
    let kind = parsed.smithy_type.as_str().to_owned();
    let item = json!({ kind.clone(): payload });
    if parsed.message_type.as_str() == "exception" {
        let modeled = matches!(
            kind.as_str(),
            "internalServerException"
                | "modelStreamErrorException"
                | "validationException"
                | "throttlingException"
                | "serviceUnavailableException"
        );
        if !modeled {
            return Ok(FrameItem::Exception(StreamException::Unknown {
                error_type: kind,
                payload,
            }));
        }
        let exception_payload = payload
            .as_object()
            .ok_or_else(|| malformed_wire("exception payload is not a JSON object"))?;
        let text = exception_payload
            .get("message")
            .or_else(|| exception_payload.get("Message"))
            .and_then(Value::as_str)
            .unwrap_or("Unknown")
            .to_owned();
        return Ok(FrameItem::Exception(StreamException::Modeled {
            code: exception_code(&kind),
            message: text,
        }));
    }
    Ok(FrameItem::Event(item))
}

/// Canonicalize every blob field named `redactedContent` in the payload. At
/// the wire edge invalid base64 is malformed input, not a partial stream.
fn canonicalize_redacted_content(value: &mut Value) -> Result<(), BedrockStreamError> {
    match value {
        Value::Object(map) => {
            for (key, entry) in map.iter_mut() {
                if key == "redactedContent" {
                    canonicalize_redacted_entry(entry)?;
                } else {
                    canonicalize_redacted_content(entry)?;
                }
            }
        }
        Value::Array(entries) => {
            for entry in entries {
                canonicalize_redacted_content(entry)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn canonicalize_redacted_entry(entry: &mut Value) -> Result<(), BedrockStreamError> {
    let Some(text) = entry.as_str() else {
        return Err(malformed_wire("redactedContent is not a base64 string"));
    };
    let canonical = super::convert::canonical_base64(text)
        .map_err(|_| malformed_wire("redactedContent is not valid base64"))?;
    *entry = Value::from(canonical);
    Ok(())
}

fn exception_code(event_type: &str) -> String {
    let mut chars = event_type.chars();
    let Some(first) = chars.next() else {
        return event_type.to_owned();
    };
    first.to_ascii_uppercase().to_string() + chars.as_str()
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
    bearer: &'a secrecy::SecretString,
}

/// Fold one SDK-shaped provider event with pi's `handleContentBlock*` rules.
struct FoldState {
    model: Model,
    started: bool,
    open: IndexMap<usize, OpenBlock>,
    stop: Option<StopState>,
}

enum StopState {
    Done(DoneReason),
    Error(String),
}

struct OpenBlock {
    content_index: usize,
    kind: OpenKind,
    redacted_chunks: Vec<Vec<u8>>,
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
}

impl FoldState {
    fn new(model: &Model) -> Self {
        Self {
            model: model.clone(),
            started: false,
            open: IndexMap::new(),
            stop: None,
        }
    }

    fn require_started(&self, event: &str) -> Result<(), BedrockStreamError> {
        if self.started {
            return Ok(());
        }
        Err(malformed_wire(format!("{event} before messageStart")))
    }

    async fn fold_item(
        &mut self,
        item: FrameItem,
        context: &StreamFoldContext<'_>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        match item {
            FrameItem::Event(event) => {
                on_provider_stream_event(context.base, &event, context.model).await;
                self.fold_event(&event, sender).await
            }
            FrameItem::Exception(exception) => Err(stream_exception_error(
                exception,
                context.response_request_id,
                context.bearer,
            )),
        }
    }

    async fn fold_event(
        &mut self,
        item: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        if let Some(event) = item.get("messageStart") {
            return self.message_start(event, sender).await;
        }
        if let Some(event) = item.get("contentBlockStart") {
            return self.content_block_start(event, sender).await;
        }
        if let Some(event) = item.get("contentBlockDelta") {
            return self.content_block_delta(event, sender).await;
        }
        if let Some(event) = item.get("contentBlockStop") {
            return self.content_block_stop(event, sender).await;
        }
        if let Some(event) = item.get("messageStop") {
            return self.message_stop(event, sender).await;
        }
        if let Some(event) = item.get("metadata") {
            return self.metadata(event, sender).await;
        }
        Ok(())
    }

    async fn message_start(
        &mut self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        let role = event
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| malformed_wire("messageStart.role is not a string"))?;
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
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("contentBlockStart")?;
        let index = content_index(event)?;
        let tool = event
            .get("start")
            .and_then(|start| start.get("toolUse"))
            .and_then(Value::as_object);
        let Some(tool) = tool else {
            return Ok(());
        };
        let id = tool
            .get("toolUseId")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let name = tool
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let call = ToolCall {
            id,
            name,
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
                redacted_chunks: Vec::new(),
            },
        );
        Ok(())
    }

    async fn content_block_delta(
        &mut self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("contentBlockDelta")?;
        let provider_index = content_index(event)?;
        let Some(delta) = event.get("delta").and_then(Value::as_object) else {
            return Ok(());
        };
        if let Some(text) = delta.get("text").and_then(Value::as_str) {
            if let Entry::Vacant(entry) = self.open.entry(provider_index) {
                let content_index = sender
                    .text_start()
                    .await
                    .map_err(|_| BedrockStreamError::plain(closed()))?;
                entry.insert(OpenBlock {
                    content_index,
                    kind: OpenKind::Text {
                        text: String::new(),
                    },
                    redacted_chunks: Vec::new(),
                });
            }
            let Some(open) = self.open.get_mut(&provider_index) else {
                return Ok(());
            };
            let OpenKind::Text { text: block } = &mut open.kind else {
                return Ok(());
            };
            block.push_str(text);
            let index = open.content_index;
            sender
                .text_delta(index, text)
                .await
                .map_err(|_| BedrockStreamError::plain(closed()))?;
            return Ok(());
        }
        if let Some(tool_use) = delta.get("toolUse").and_then(Value::as_object) {
            let input = tool_use
                .get("input")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let Some(open) = self.open.get(&provider_index) else {
                return Ok(());
            };
            if !matches!(open.kind, OpenKind::Tool) {
                return Ok(());
            }
            sender
                .toolcall_delta(open.content_index, input)
                .await
                .map_err(|_| BedrockStreamError::plain(closed()))?;
            return Ok(());
        }
        let Some(reasoning) = delta.get("reasoningContent").and_then(Value::as_object) else {
            return Ok(());
        };
        if let Entry::Vacant(entry) = self.open.entry(provider_index) {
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
                }),
                redacted_chunks: Vec::new(),
            });
        }
        let Some(open) = self.open.get_mut(&provider_index) else {
            return Ok(());
        };
        let OpenKind::Thinking(block) = &mut open.kind else {
            return Ok(());
        };
        let index = open.content_index;
        if let Some(text) = reasoning.get("text").and_then(Value::as_str)
            && !text.is_empty()
        {
            block.thinking.push_str(text);
            sender
                .thinking_delta(index, text)
                .await
                .map_err(|_| BedrockStreamError::plain(closed()))?;
        }
        if let Some(signature) = reasoning.get("signature").and_then(Value::as_str)
            && !signature.is_empty()
            && !block.redacted
        {
            block.signature.push_str(signature);
        }
        if let Some(redacted) = reasoning.get("redactedContent").and_then(Value::as_str)
            && !redacted.is_empty()
        {
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(redacted)
                .map_err(|_| malformed_wire("canonical redactedContent does not decode"))?;
            apply_redacted_chunk(open, bytes, sender).await?;
        }
        Ok(())
    }

    async fn content_block_stop(
        &mut self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("contentBlockStop")?;
        let provider_index = content_index(event)?;
        let Some(mut open) = self.open.shift_remove(&provider_index) else {
            return Ok(());
        };
        flush_one_redacted(&mut open, sender).await?;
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
            OpenKind::Thinking(state) => {
                sender
                    .thinking_end(
                        index,
                        ThinkingContent {
                            thinking: state.thinking,
                            thinking_signature: Some(state.signature),
                            redacted: state.redacted.then_some(true),
                        },
                    )
                    .await
            }
            OpenKind::Tool => sender.toolcall_end(index).await,
        }
        .map_err(|_| BedrockStreamError::plain(closed()))
    }

    async fn message_stop(
        &mut self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("messageStop")?;
        let reason = event
            .get("stopReason")
            .and_then(Value::as_str)
            .ok_or_else(|| malformed_wire("messageStop.stopReason is not a string"))?;
        send(sender, Metadata::RawStopReason(reason.to_owned()))
            .await
            .map_err(BedrockStreamError::plain)?;
        self.stop = Some(match reason {
            "end_turn" | "stop_sequence" => StopState::Done(DoneReason::Stop),
            "max_tokens" | "model_context_window_exceeded" => StopState::Done(DoneReason::Length),
            "tool_use" => StopState::Done(DoneReason::ToolUse),
            other => StopState::Error(format!("Provider stopped with: {other}")),
        });
        Ok(())
    }

    async fn metadata(
        &self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("metadata")?;
        let Some(raw) = event.get("usage") else {
            return Ok(());
        };
        let usage_value = raw
            .as_object()
            .ok_or_else(|| malformed_wire("metadata.usage is not an object"))?;
        let number = |key: &str| -> Result<u64, BedrockStreamError> {
            match usage_value.get(key) {
                None | Some(Value::Null) => Ok(0),
                Some(value) => value.as_u64().ok_or_else(|| {
                    malformed_wire(format!("metadata.usage.{key} is not an integer"))
                }),
            }
        };
        let input = number("inputTokens")?;
        let output = number("outputTokens")?;
        let cache_read = number("cacheReadInputTokens")?;
        let cache_write = number("cacheWriteInputTokens")?;
        let cache_write1h = match usage_value.get("cacheDetails") {
            None | Some(Value::Null) => None,
            Some(Value::Array(details)) => Some(cache_write_1h(details)?),
            _ => {
                return Err(malformed_wire(
                    "metadata.usage.cacheDetails is not an array",
                ));
            }
        };
        let reported_total = number("totalTokens")?;
        let mut usage = Usage {
            input,
            output,
            cache_read,
            cache_write,
            total_tokens: if reported_total == 0 {
                input
                    .checked_add(output)
                    .ok_or_else(|| malformed_wire("metadata.usage total token count overflows"))?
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
        for open in self.open.values_mut() {
            flush_one_redacted(open, sender).await?;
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

fn cache_write_1h(details: &[Value]) -> Result<u64, BedrockStreamError> {
    if details.is_empty() {
        return Err(malformed_wire("metadata.usage.cacheDetails is empty"));
    }
    let mut sum = 0u64;
    for detail in details {
        let object = detail
            .as_object()
            .ok_or_else(|| malformed_wire("cacheDetails entry is not an object"))?;
        if object.get("ttl").and_then(Value::as_str) != Some("1h") {
            continue;
        }
        let tokens = object
            .get("inputTokens")
            .and_then(Value::as_u64)
            .unwrap_or_default();
        sum = sum
            .checked_add(tokens)
            .ok_or_else(|| malformed_wire("cacheDetails token count overflows"))?;
    }
    Ok(sum)
}

async fn apply_redacted_chunk(
    open: &mut OpenBlock,
    bytes: Vec<u8>,
    sender: &mut AssistantStreamSender,
) -> Result<(), BedrockStreamError> {
    if bytes.is_empty() {
        return Ok(());
    }
    let OpenKind::Thinking(block) = &mut open.kind else {
        return Ok(());
    };
    if !block.redacted {
        block.redacted = true;
        block.signature.clear();
        block.thinking.push_str(REDACTED_THINKING_PLACEHOLDER);
        sender
            .thinking_delta(open.content_index, REDACTED_THINKING_PLACEHOLDER)
            .await
            .map_err(|_| BedrockStreamError::plain(closed()))?;
    }
    open.redacted_chunks.push(bytes);
    Ok(())
}

async fn flush_one_redacted(
    open: &mut OpenBlock,
    sender: &mut AssistantStreamSender,
) -> Result<(), BedrockStreamError> {
    if open.redacted_chunks.is_empty() {
        return Ok(());
    }
    let OpenKind::Thinking(state) = &mut open.kind else {
        return Ok(());
    };
    let length = open
        .redacted_chunks
        .iter()
        .try_fold(0_usize, |sum, chunk| sum.checked_add(chunk.len()))
        .ok_or_else(|| malformed_wire("redactedContent total length overflows"))?;
    let mut bytes = Vec::with_capacity(length);
    for chunk in open.redacted_chunks.drain(..) {
        bytes.extend_from_slice(&chunk);
    }
    let signature = base64::engine::general_purpose::STANDARD.encode(bytes);
    state.signature.clone_from(&signature);
    let block = ThinkingContent {
        thinking: state.thinking.clone(),
        thinking_signature: Some(signature),
        redacted: Some(true),
    };
    sender
        .patch(open.content_index, AssistantContentBlock::Thinking(block))
        .await
        .map_err(|_| BedrockStreamError::plain(closed()))
}

fn content_index(event: &Value) -> Result<usize, BedrockStreamError> {
    event
        .get("contentBlockIndex")
        .and_then(Value::as_u64)
        .and_then(|index| usize::try_from(index).ok())
        .ok_or_else(|| malformed_wire("contentBlockIndex is not a nonnegative integer"))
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
    bearer: &secrecy::SecretString,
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
            Value::from(redact_secret_values(code, [bearer.expose_secret()])),
        );
    }
    if let Some(request_id) = request_id.and_then(normalize_diagnostic_value) {
        details.insert(
            "requestId".into(),
            Value::from(redact_secret_values(request_id, [bearer.expose_secret()])),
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
    bearer: &secrecy::SecretString,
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
    let diagnostic = failure_diagnostic(None, code.as_deref(), response_request_id, bearer);
    BedrockStreamError {
        message: redact_secret_values(message, [bearer.expose_secret()]),
        diagnostic,
    }
}

fn http_error(
    status: u16,
    body: &str,
    response_request_id: Option<&str>,
    bearer: &secrecy::SecretString,
) -> BedrockStreamError {
    let parsed = crate::json::from_str::<Value>(body)
        .ok()
        .and_then(|value| value.as_object().cloned());
    let parsed_json = parsed.is_some();
    let (core, code) = parsed.map_or_else(
        || {
            (
                "expected JSON response body\n  Deserialization error: to see the raw response, inspect the hidden field {error}.$response on this object."
                    .to_owned(),
                None,
            )
        },
        |object| {
            let message = object
                .get("message")
                .or_else(|| object.get("Message"))
                .and_then(Value::as_str)
                .unwrap_or("UnknownError")
                .to_owned();
            let code = object
                .get("__type")
                .and_then(Value::as_str)
                .map(|kind| {
                    kind.rsplit('#')
                        .next()
                        .unwrap_or(kind)
                        .split(':')
                        .next()
                        .unwrap_or(kind)
                        .to_owned()
                })
                .or_else(|| Some("Unknown".to_owned()));
            (message, code)
        },
    );
    let prefix = code.as_deref().map(exception_prefix);
    let raw_body = if parsed_json {
        None
    } else {
        Some(redact_secret_values(
            body.to_owned(),
            [bearer.expose_secret()],
        ))
    };
    let message = format_bedrock_error(&core, prefix, Some(status), raw_body.as_deref());
    let diagnostic = failure_diagnostic(Some(status), code.as_deref(), response_request_id, bearer);
    BedrockStreamError {
        message: redact_secret_values(message, [bearer.expose_secret()]),
        diagnostic,
    }
}
