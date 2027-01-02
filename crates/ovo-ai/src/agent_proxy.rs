// Ported from earendil-works/pi packages/agent/src/proxy.ts (MIT).
//! Proxy-backed stream function for embedding applications.
//!
//! The proxy server owns provider credentials. This module sends one bearer-authenticated
//! POST to `<proxyUrl>/api/stream` and rebuilds pi's assistant-message events from the
//! bandwidth-reduced proxy events it receives.

use std::sync::Arc;
use std::time::Duration;

use secrecy::{ExposeSecret as _, SecretString};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::auth::is_credential_header;
use crate::auth::redact::CredentialRedactor;
use crate::http::client::{HttpClient, RequestPolicy, SendError};
use crate::http::headers::response_status_text;
use crate::http::sse::LineDecoder;
use crate::http::url::redact_url_for_diagnostics;
use crate::json::streaming::{JsonChange, ToolCallArgumentsStream};
use crate::options::{CacheRetention, SimpleStreamOptions};
use crate::simple_options::ThinkingBudgets;
use crate::stream::accumulator::wall_ms;
use crate::stream::{
    AssistantStream, AssistantStreamSender, DoneReason, ErrorReason, Metadata, SpawnError,
    StreamClosed,
};
use crate::text::js_trim;
use crate::transcript::TranscriptContext;
use crate::types::content::{TextContent, ThinkingContent, ToolCall};
use crate::types::message::AssistantMessage;
use crate::types::model::{Model, ThinkingLevel};
use crate::types::usage::Usage;

const STREAM_CAPACITY: usize = 64;
const MAX_PROXY_STREAM_BYTES: usize = 32 * 1024 * 1024;
const MAX_TOOL_TAIL_CAP: usize = 1024 * 1024;
const ABORTED: &str = "Request aborted by user";
const PREMATURE_EOF: &str = "Connection closed by proxy server before the response completed";
const MALFORMED_EVENT: &str = "Malformed proxy event";

/// Options of one proxied stream request.
#[derive(Clone)]
pub struct ProxyStreamOptions {
    /// Proxy server base URL. HTTPS is required except for loopback HTTP;
    /// credentials, a query and a fragment are rejected.
    pub proxy_url: Url,
    /// Bearer token for the proxy server.
    pub auth_token: SecretString,
    /// Serializable simple stream options forwarded to the proxy server.
    pub options: SimpleStreamOptions,
}

impl std::fmt::Debug for ProxyStreamOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ProxyStreamOptions")
            .field(
                "proxy_url",
                &redact_url_for_diagnostics(self.proxy_url.as_str()),
            )
            .field("auth_token", &"<redacted>")
            .field("options", &self.options)
            .finish()
    }
}

/// Start one assistant response stream through a pi proxy server.
///
/// The returned stream owns the HTTP exchange. Dropping it aborts the producer task and its
/// in-flight I/O. Protocol, transport and proxy errors are terminal stream events.
///
/// # Errors
/// [`SpawnError`] when no Tokio runtime is running on the current thread.
pub fn stream_proxy(
    http: Arc<HttpClient>,
    model: Model,
    context: TranscriptContext,
    options: ProxyStreamOptions,
) -> Result<AssistantStream, SpawnError> {
    let initial = AssistantMessage::empty(&model, wall_ms());
    AssistantStream::spawn(initial, STREAM_CAPACITY, move |sender| async move {
        run(http, model, context, options, sender).await;
    })
}

async fn run(
    http: Arc<HttpClient>,
    model: Model,
    context: TranscriptContext,
    options: ProxyStreamOptions,
    mut sender: AssistantStreamSender,
) {
    let signal = options.options.base.signal.clone().unwrap_or_default();
    let authorization = format!("Bearer {}", options.auth_token.expose_secret());
    let mut redactor =
        CredentialRedactor::from_headers([("authorization", authorization.as_str())]);
    sender.bind_credentials(redactor.clone());
    // Stamp timestamp after AssistantStream::spawn creates the accumulator so
    // created_wall never ticks ahead of message.timestamp across a 1 ms boundary.
    if sender
        .metadata(Metadata::Timestamp(wall_ms()))
        .await
        .is_err()
    {
        return;
    }
    let tail_limit = options
        .auth_token
        .expose_secret()
        .len()
        .saturating_mul(6)
        .saturating_add(64)
        .clamp(64 * 1024, MAX_TOOL_TAIL_CAP);
    let args = ExchangeArgs {
        http: &http,
        model: &model,
        context: &context,
        options: &options,
        authorization: &authorization,
        tail_limit,
        signal: &signal,
    };
    let outcome = tokio::select! {
        biased;
        () = signal.cancelled() => Err(ProxyFailure::Aborted),
        result = exchange(&args, &mut redactor, &mut sender) => result,
    };
    let result = match outcome {
        Ok(ProxyTerminal::Done(reason)) => sender.done(reason).await,
        Ok(ProxyTerminal::Error(reason, message)) => sender.error(reason, message).await,
        Err(ProxyFailure::Closed) => return,
        Err(ProxyFailure::Aborted) => {
            sender
                .error(ErrorReason::Aborted, String::from(ABORTED))
                .await
        }
        Err(ProxyFailure::Error(message)) => sender.error(ErrorReason::Error, message).await,
    };
    // A failed final send means the stream was dropped.
    result.ok();
}

impl From<StreamClosed> for ProxyFailure {
    fn from(_: StreamClosed) -> Self {
        Self::Closed
    }
}

enum ProxyFailure {
    Closed,
    Aborted,
    Error(String),
}

impl ProxyFailure {
    fn transport(error: &SendError) -> Self {
        if matches!(error, SendError::Aborted) {
            return Self::Aborted;
        }
        Self::Error(error.to_string())
    }
}

struct PreparedRequest {
    url: String,
    body: bytes::Bytes,
}

fn prepare(
    model: &Model,
    context: &TranscriptContext,
    options: &ProxyStreamOptions,
) -> Result<PreparedRequest, ProxyFailure> {
    validate_proxy_url(&options.proxy_url)?;
    if headers_have_credentials(model.headers.as_ref())
        || headers_have_credentials(options.options.base.headers.as_ref())
    {
        return Err(protocol_error(
            "proxy request headers must not contain credentials",
        ));
    }
    let request = ProxyRequest {
        model,
        context: ProxyContext {
            messages: context.messages(),
        },
        options: ProxyRequestOptions::from_simple(&options.options),
    };
    let body =
        crate::json::to_vec(&request).map_err(|error| ProxyFailure::Error(error.to_string()))?;
    Ok(PreparedRequest {
        url: format!(
            "{}/api/stream",
            options.proxy_url.as_str().trim_end_matches('/')
        ),
        body: body.into(),
    })
}

fn validate_proxy_url(url: &Url) -> Result<(), ProxyFailure> {
    if !url.username().is_empty() || url.password().is_some() {
        return Err(protocol_error("proxy URL must not contain credentials"));
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(protocol_error(
            "proxy URL must not contain a query or fragment",
        ));
    }
    if url.scheme() == "https" || (url.scheme() == "http" && is_loopback(url)) {
        return Ok(());
    }
    Err(protocol_error(
        "proxy URL must use HTTPS except for loopback HTTP",
    ))
}

fn is_loopback(url: &Url) -> bool {
    match url.host() {
        Some(url::Host::Ipv4(address)) => address.is_loopback(),
        Some(url::Host::Ipv6(address)) => address.is_loopback(),
        Some(url::Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        None => false,
    }
}

fn reject_loopback_forwarding(
    http: &HttpClient,
    endpoint: &str,
    proxy_url: &Url,
) -> Result<(), ProxyFailure> {
    if proxy_url.scheme() != "http" {
        return Ok(());
    }
    let proxied = http
        .configured_proxy_for(endpoint)
        .map_err(|error| ProxyFailure::Error(error.to_string()))?
        .is_some();
    if proxied {
        return Err(protocol_error(
            "loopback proxy URL must not be reached through a forward proxy",
        ));
    }
    Ok(())
}

fn headers_have_credentials(headers: Option<&Map<String, Value>>) -> bool {
    headers.is_some_and(|map| {
        map.iter()
            .any(|(name, value)| is_credential_header(name) && !value.is_null())
    })
}

#[derive(serde::Serialize)]
struct ProxyRequest<'a> {
    model: &'a Model,
    context: ProxyContext<'a>,
    options: ProxyRequestOptions<'a>,
}

#[derive(serde::Serialize)]
struct ProxyContext<'a> {
    messages: &'a [crate::types::message::Message],
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct ProxyRequestOptions<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sampling_params: Option<&'a Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<ThinkingLevel>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_retention: Option<CacheRetention>,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    disable_continuation: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    headers: Option<&'a Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metadata: Option<&'a Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    transport: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_budgets: Option<&'a ThinkingBudgets>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_retry_delay_ms: Option<f64>,
}

impl<'a> ProxyRequestOptions<'a> {
    fn from_simple(options: &'a SimpleStreamOptions) -> Self {
        Self {
            temperature: options.base.temperature,
            sampling_params: options.base.sampling_params.as_ref(),
            max_tokens: options.base.max_tokens,
            reasoning: options.reasoning,
            cache_retention: options.base.cache_retention,
            session_id: options.base.session_id.as_deref(),
            disable_continuation: options.base.disable_continuation,
            headers: options.base.headers.as_ref(),
            metadata: options.base.metadata.as_ref(),
            transport: options
                .base
                .transport
                .map(crate::options::Transport::as_str),
            thinking_budgets: options.thinking_budgets.as_ref(),
            max_retry_delay_ms: options.base.max_retry_delay_ms,
        }
    }
}

struct ExchangeArgs<'a> {
    http: &'a HttpClient,
    model: &'a Model,
    context: &'a TranscriptContext,
    options: &'a ProxyStreamOptions,
    authorization: &'a str,
    tail_limit: usize,
    signal: &'a CancellationToken,
}

async fn exchange(
    args: &ExchangeArgs<'_>,
    redactor: &mut CredentialRedactor,
    sender: &mut AssistantStreamSender,
) -> Result<ProxyTerminal, ProxyFailure> {
    let prepared = prepare(args.model, args.context, args.options)?;
    reject_loopback_forwarding(args.http, &prepared.url, &args.options.proxy_url)?;
    let headers = [
        ("authorization", args.authorization.as_bytes()),
        ("content-type", b"application/json".as_slice()),
    ];
    let policy = RequestPolicy::default();
    let timeout = args
        .options
        .options
        .base
        .timeout_ms
        .map_or(policy.timeout, Duration::from_millis);
    let response = args
        .http
        .send_single(
            &prepared.url,
            &prepared.body,
            &headers,
            redactor,
            Some(timeout),
            args.signal,
        )
        .await
        .map_err(|error| ProxyFailure::transport(&error))?;
    sender.bind_credentials(redactor.clone());
    if !response.status().is_success() {
        return Err(error_response(args.http, response, args.signal).await);
    }
    read_events(response, sender, args.tail_limit).await
}

async fn error_response(
    http: &HttpClient,
    mut response: reqwest::Response,
    signal: &CancellationToken,
) -> ProxyFailure {
    let status = response.status().as_u16();
    let reason = response_status_text(&response);
    let body = match http.read_complete_error_body(&mut response, signal).await {
        Ok(Some(body)) => body,
        Ok(None) | Err(_) if !signal.is_cancelled() => {
            return ProxyFailure::Error(format!("Proxy error: {status} {reason}"));
        }
        Err(_) | Ok(None) => return ProxyFailure::Aborted,
    };
    let message =
        proxy_error_message(&body).unwrap_or_else(|| format!("Proxy error: {status} {reason}"));
    ProxyFailure::Error(message)
}

fn proxy_error_message(body: &str) -> Option<String> {
    let value = crate::json::from_str::<Value>(body).ok()?;
    let error = value
        .as_object()?
        .get("error")?
        .as_str()
        .filter(|error| !error.is_empty())?;
    Some(format!("Proxy error: {error}"))
}

async fn read_events(
    mut response: reqwest::Response,
    sender: &mut AssistantStreamSender,
    tail_limit: usize,
) -> Result<ProxyTerminal, ProxyFailure> {
    let mut decoder = LineDecoder::default();
    let mut protocol = ProxyProtocol {
        sender,
        tail_limit,
        started: false,
        blocks: Vec::new(),
    };
    let mut remaining = MAX_PROXY_STREAM_BYTES;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| protocol_error(error.to_string()))?
    {
        // Check each line before touching later bytes in the same HTTP chunk.
        for segment in chunk.split_inclusive(|byte| matches!(*byte, b'\n' | b'\r')) {
            remaining = remaining.checked_sub(segment.len()).ok_or_else(|| {
                protocol_error(format!(
                    "proxy response exceeded the {MAX_PROXY_STREAM_BYTES} byte limit"
                ))
            })?;
            let lines = decoder
                .decode(segment)
                .map_err(|error| protocol_error(error.to_string()))?;
            if let Some(terminal) = protocol.process_lines(lines).await? {
                return Ok(terminal);
            }
        }
    }
    let lines = decoder
        .flush()
        .map_err(|error| protocol_error(error.to_string()))?;
    if let Some(terminal) = protocol.process_lines(lines).await? {
        return Ok(terminal);
    }
    protocol.flush_open_text().await?;
    Err(protocol_error(PREMATURE_EOF))
}

enum ProxyTerminal {
    Done(DoneReason),
    Error(ErrorReason, String),
}

enum ProxyEvent {
    Start,
    TextStart {
        content_index: usize,
    },
    TextDelta {
        content_index: usize,
        delta: String,
    },
    TextEnd {
        content_index: usize,
        content_signature: Option<String>,
    },
    ThinkingStart {
        content_index: usize,
    },
    ThinkingDelta {
        content_index: usize,
        delta: String,
    },
    ThinkingEnd {
        content_index: usize,
        content_signature: Option<String>,
    },
    ToolcallStart {
        content_index: usize,
        id: String,
        tool_name: String,
    },
    ToolcallDelta {
        content_index: usize,
        delta: String,
    },
    ToolcallEnd {
        content_index: usize,
        tool_call: ToolCall,
    },
    Done {
        reason: DoneReason,
        usage: Usage,
        provider_thinking_level: Option<String>,
    },
    Error {
        reason: ErrorReason,
        error_message: Option<String>,
        usage: Usage,
        provider_thinking_level: Option<String>,
    },
    Unknown,
}

fn parse_proxy_event(data: &str) -> Result<ProxyEvent, ProxyFailure> {
    let Value::Object(mut map) =
        crate::json::from_str::<Value>(data).map_err(|_| protocol_error(MALFORMED_EVENT))?
    else {
        return Err(protocol_error(MALFORMED_EVENT));
    };
    let Some(Value::String(kind)) = map.shift_remove("type") else {
        return Err(protocol_error(MALFORMED_EVENT));
    };
    match kind.as_str() {
        "start" => Ok(ProxyEvent::Start),
        "text_start" => Ok(ProxyEvent::TextStart {
            content_index: req_usize(&map, "contentIndex")?,
        }),
        "text_delta" => Ok(ProxyEvent::TextDelta {
            content_index: req_usize(&map, "contentIndex")?,
            delta: take_req_str(&mut map, "delta")?,
        }),
        "text_end" => Ok(ProxyEvent::TextEnd {
            content_index: req_usize(&map, "contentIndex")?,
            content_signature: take_opt_str(&mut map, "contentSignature")?,
        }),
        "thinking_start" => Ok(ProxyEvent::ThinkingStart {
            content_index: req_usize(&map, "contentIndex")?,
        }),
        "thinking_delta" => Ok(ProxyEvent::ThinkingDelta {
            content_index: req_usize(&map, "contentIndex")?,
            delta: take_req_str(&mut map, "delta")?,
        }),
        "thinking_end" => Ok(ProxyEvent::ThinkingEnd {
            content_index: req_usize(&map, "contentIndex")?,
            content_signature: take_opt_str(&mut map, "contentSignature")?,
        }),
        "toolcall_start" => Ok(ProxyEvent::ToolcallStart {
            content_index: req_usize(&map, "contentIndex")?,
            id: take_req_str(&mut map, "id")?,
            tool_name: take_req_str(&mut map, "toolName")?,
        }),
        "toolcall_delta" => Ok(ProxyEvent::ToolcallDelta {
            content_index: req_usize(&map, "contentIndex")?,
            delta: take_req_str(&mut map, "delta")?,
        }),
        "toolcall_end" => Ok(ProxyEvent::ToolcallEnd {
            content_index: req_usize(&map, "contentIndex")?,
            tool_call: take_tool_call(&mut map)?,
        }),
        "done" => Ok(ProxyEvent::Done {
            reason: parse_done_reason(map.get("reason"))?,
            usage: take_usage(&mut map)?,
            provider_thinking_level: take_opt_str(&mut map, "providerThinkingLevel")?,
        }),
        "error" => Ok(ProxyEvent::Error {
            reason: parse_error_reason(map.get("reason"))?,
            error_message: take_opt_str(&mut map, "errorMessage")?,
            usage: take_usage(&mut map)?,
            provider_thinking_level: take_opt_str(&mut map, "providerThinkingLevel")?,
        }),
        _ => Ok(ProxyEvent::Unknown),
    }
}

fn req_usize(map: &Map<String, Value>, key: &str) -> Result<usize, ProxyFailure> {
    let raw = map
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| protocol_error(MALFORMED_EVENT))?;
    usize::try_from(raw).map_err(|_| protocol_error(MALFORMED_EVENT))
}

fn take_req_str(map: &mut Map<String, Value>, key: &str) -> Result<String, ProxyFailure> {
    match map.shift_remove(key) {
        Some(Value::String(text)) => Ok(text),
        _ => Err(protocol_error(MALFORMED_EVENT)),
    }
}

fn take_opt_str(map: &mut Map<String, Value>, key: &str) -> Result<Option<String>, ProxyFailure> {
    match map.shift_remove(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text)),
        Some(_) => Err(protocol_error(MALFORMED_EVENT)),
    }
}

fn parse_done_reason(value: Option<&Value>) -> Result<DoneReason, ProxyFailure> {
    match value.and_then(Value::as_str) {
        Some("stop") => Ok(DoneReason::Stop),
        Some("length") => Ok(DoneReason::Length),
        Some("toolUse") => Ok(DoneReason::ToolUse),
        _ => Err(protocol_error(MALFORMED_EVENT)),
    }
}

fn parse_error_reason(value: Option<&Value>) -> Result<ErrorReason, ProxyFailure> {
    match value.and_then(Value::as_str) {
        Some("aborted") => Ok(ErrorReason::Aborted),
        Some("error") => Ok(ErrorReason::Error),
        _ => Err(protocol_error(MALFORMED_EVENT)),
    }
}

fn take_usage(map: &mut Map<String, Value>) -> Result<Usage, ProxyFailure> {
    let value = map
        .shift_remove("usage")
        .ok_or_else(|| protocol_error(MALFORMED_EVENT))?;
    let valid_shape = value
        .as_object()
        .and_then(|usage| usage.get("cost"))
        .is_some_and(Value::is_object);
    if !valid_shape {
        return Err(protocol_error(MALFORMED_EVENT));
    }
    serde_json::from_value(value).map_err(|_| protocol_error(MALFORMED_EVENT))
}

fn take_tool_call(map: &mut Map<String, Value>) -> Result<ToolCall, ProxyFailure> {
    let Some(Value::Object(mut call)) = map.shift_remove("toolCall") else {
        return Err(protocol_error(MALFORMED_EVENT));
    };
    if call.shift_remove("type").and_then(|v| match v {
        Value::String(tag) => Some(tag),
        _ => None,
    }) != Some(String::from("toolCall"))
    {
        return Err(protocol_error(MALFORMED_EVENT));
    }
    let id = take_req_str(&mut call, "id")?;
    let name = take_req_str(&mut call, "name")?;
    let Some(Value::Object(arguments)) = call.shift_remove("arguments") else {
        return Err(protocol_error(MALFORMED_EVENT));
    };
    Ok(ToolCall {
        id,
        name,
        arguments,
        thought_signature: take_opt_str(&mut call, "thoughtSignature")?,
        namespace: take_opt_str(&mut call, "namespace")?,
        arguments_error: take_opt_str(&mut call, "argumentsError")?,
    })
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

fn tool_call_safe(call: &ToolCall, redactor: &CredentialRedactor) -> bool {
    redactor.safe_to_replay(&call.id)
        && redactor.safe_to_replay(&call.name)
        && call
            .thought_signature
            .as_deref()
            .is_none_or(|value| redactor.safe_to_replay(value))
        && call
            .namespace
            .as_deref()
            .is_none_or(|value| redactor.safe_to_replay(value))
        && call
            .arguments_error
            .as_deref()
            .is_none_or(|value| redactor.safe_to_replay(value))
        && redactor.safe_json(&Value::Object(call.arguments.clone()))
}

fn structured_credential_error() -> ProxyFailure {
    protocol_error("proxy response contains a credential in structured tool data")
}

struct ProxyProtocol<'a> {
    sender: &'a mut AssistantStreamSender,
    tail_limit: usize,
    started: bool,
    blocks: Vec<Option<OpenBlock>>,
}

#[derive(Default)]
struct BlockText {
    content: String,
    pending_deltas: Vec<String>,
}

impl BlockText {
    fn feed(&mut self, delta: &str, redactor: &CredentialRedactor) -> Vec<String> {
        let mut joined = String::new();
        for piece in &self.pending_deltas {
            joined.push_str(piece);
        }
        joined.push_str(delta);
        let mut display = joined.clone();
        redactor.redact_field(&mut display);
        if display != joined {
            self.pending_deltas.clear();
            let boundary = redactor.delta_boundary(&display);
            if boundary == display.len() {
                self.content.push_str(&display);
                return vec![display];
            }
            self.pending_deltas.push(display);
            return Vec::new();
        }
        self.pending_deltas.push(delta.to_owned());
        let boundary = redactor.delta_boundary(&joined);
        let mut ready = Vec::new();
        let mut offset = 0;
        let drain_count = self
            .pending_deltas
            .iter()
            .take_while(|piece| {
                let end = offset + piece.len();
                if end <= boundary {
                    offset = end;
                    true
                } else {
                    false
                }
            })
            .count();
        for piece in self.pending_deltas.drain(..drain_count) {
            self.content.push_str(&piece);
            ready.push(piece);
        }
        ready
    }

    fn drain_all(&mut self) -> Vec<String> {
        let drained = std::mem::take(&mut self.pending_deltas);
        for piece in &drained {
            self.content.push_str(piece);
        }
        drained
    }
}

struct OpenToolCall {
    tail: String,
    input: ToolCallArgumentsStream,
    partial: Value,
}

impl OpenToolCall {
    fn new() -> Self {
        Self {
            tail: String::new(),
            input: ToolCallArgumentsStream::new(),
            partial: Value::Object(Map::new()),
        }
    }

    fn check_delta(
        &mut self,
        delta: &str,
        redactor: &CredentialRedactor,
        tail_limit: usize,
    ) -> Result<(), ProxyFailure> {
        self.tail.push_str(delta);
        if !redactor.safe_to_replay(&self.tail) {
            return Err(structured_credential_error());
        }
        let start = self
            .tail
            .floor_char_boundary(self.tail.len().saturating_sub(tail_limit));
        self.tail.drain(..start);
        for change in self.input.append(delta) {
            if let JsonChange::Set { value, .. } = &change
                && !redactor.safe_json(value)
            {
                return Err(structured_credential_error());
            }
            change.apply(&mut self.partial);
        }
        Ok(())
    }
}

enum OpenBlock {
    Text(BlockText),
    Thinking(BlockText),
    ToolCall(Box<OpenToolCall>),
}

impl ProxyProtocol<'_> {
    fn start(&mut self) -> Result<(), ProxyFailure> {
        if self.started {
            return Err(protocol_error("Received duplicate start event"));
        }
        self.started = true;
        Ok(())
    }

    fn done(&self) -> Result<(), ProxyFailure> {
        if !self.started {
            return Err(protocol_error("Received done before start"));
        }
        if let Some(index) = self
            .blocks
            .iter()
            .position(|slot| matches!(slot, Some(OpenBlock::ToolCall(_))))
        {
            return Err(protocol_error(format!(
                "Received done before toolcall_end for contentIndex {index}"
            )));
        }
        Ok(())
    }

    fn block_start(&mut self, index: usize, block: OpenBlock) -> Result<(), ProxyFailure> {
        if !self.started {
            return Err(protocol_error("Received content block before start"));
        }
        if index != self.blocks.len() {
            return Err(protocol_error(format!(
                "Received contentIndex {index} before index {}",
                self.blocks.len()
            )));
        }
        self.blocks.push(Some(block));
        Ok(())
    }

    async fn process_lines(
        &mut self,
        lines: Vec<String>,
    ) -> Result<Option<ProxyTerminal>, ProxyFailure> {
        for line in lines {
            let Some(data) = line
                .strip_prefix("data: ")
                .map(js_trim)
                .filter(|data| !data.is_empty())
            else {
                continue;
            };
            let event = parse_proxy_event(data)?;
            if let Some(terminal) = self.process(event).await? {
                return Ok(Some(terminal));
            }
        }
        Ok(None)
    }

    async fn process(&mut self, event: ProxyEvent) -> Result<Option<ProxyTerminal>, ProxyFailure> {
        match event {
            ProxyEvent::Unknown => {}
            ProxyEvent::Start => {
                self.start()?;
                self.sender.start().await?;
            }
            ProxyEvent::TextStart { content_index } => {
                self.block_start(content_index, OpenBlock::Text(BlockText::default()))?;
                self.sender.text_start().await?;
            }
            ProxyEvent::ThinkingStart { content_index } => {
                self.block_start(content_index, OpenBlock::Thinking(BlockText::default()))?;
                self.sender.thinking_start().await?;
            }
            ProxyEvent::TextDelta {
                content_index,
                delta,
            } => self.text_delta(content_index, &delta).await?,
            ProxyEvent::ThinkingDelta {
                content_index,
                delta,
            } => self.thinking_delta(content_index, &delta).await?,
            ProxyEvent::TextEnd {
                content_index,
                content_signature,
            } => self.text_end(content_index, content_signature).await?,
            ProxyEvent::ThinkingEnd {
                content_index,
                content_signature,
            } => self.thinking_end(content_index, content_signature).await?,
            ProxyEvent::ToolcallStart {
                content_index,
                id,
                tool_name,
            } => {
                let redactor = self.sender.redactor();
                if !redactor.safe_to_replay(&id) || !redactor.safe_to_replay(&tool_name) {
                    return Err(structured_credential_error());
                }
                self.block_start(
                    content_index,
                    OpenBlock::ToolCall(Box::new(OpenToolCall::new())),
                )?;
                self.sender
                    .toolcall_start(empty_tool_call(id, tool_name))
                    .await?;
            }
            ProxyEvent::ToolcallDelta {
                content_index,
                delta,
            } => self.toolcall_delta(content_index, &delta).await?,
            ProxyEvent::ToolcallEnd {
                content_index,
                tool_call,
            } => self.toolcall_end(content_index, tool_call).await?,
            ProxyEvent::Done {
                reason,
                usage,
                provider_thinking_level,
            } => {
                self.done()?;
                self.finish_content(usage, provider_thinking_level).await?;
                return Ok(Some(ProxyTerminal::Done(reason)));
            }
            ProxyEvent::Error {
                reason,
                error_message,
                usage,
                provider_thinking_level,
            } => {
                self.finish_content(usage, provider_thinking_level).await?;
                return Ok(Some(ProxyTerminal::Error(
                    reason,
                    error_message.unwrap_or_default(),
                )));
            }
        }
        Ok(None)
    }

    async fn flush_open_text(&mut self) -> Result<(), StreamClosed> {
        for (index, block) in self.blocks.iter_mut().enumerate() {
            flush_block_text(self.sender, index, block.as_mut()).await?;
        }
        Ok(())
    }

    async fn finish_content(
        &mut self,
        usage: Usage,
        level: Option<String>,
    ) -> Result<(), StreamClosed> {
        self.flush_open_text().await?;
        self.sender.metadata(Metadata::Usage(usage)).await?;
        if let Some(level) = level {
            self.sender
                .metadata(Metadata::ProviderThinkingLevel(level))
                .await?;
        }
        Ok(())
    }

    async fn text_delta(&mut self, index: usize, delta: &str) -> Result<(), ProxyFailure> {
        let Some(Some(OpenBlock::Text(text))) = self.blocks.get_mut(index) else {
            return Err(protocol_error("Received text_delta for non-text content"));
        };
        let ready = text.feed(delta, self.sender.redactor());
        for piece in ready {
            self.sender.text_delta(index, &piece).await?;
        }
        Ok(())
    }

    async fn thinking_delta(&mut self, index: usize, delta: &str) -> Result<(), ProxyFailure> {
        let Some(Some(OpenBlock::Thinking(text))) = self.blocks.get_mut(index) else {
            return Err(protocol_error(
                "Received thinking_delta for non-thinking content",
            ));
        };
        let ready = text.feed(delta, self.sender.redactor());
        for piece in ready {
            self.sender.thinking_delta(index, &piece).await?;
        }
        Ok(())
    }

    async fn text_end(
        &mut self,
        index: usize,
        signature: Option<String>,
    ) -> Result<(), ProxyFailure> {
        let Some(OpenBlock::Text(mut text)) = self.blocks.get_mut(index).and_then(Option::take)
        else {
            return Err(protocol_error("Received text_end for non-text content"));
        };
        for piece in text.drain_all() {
            self.sender.text_delta(index, &piece).await?;
        }
        let redacted_signature = signature.map(|mut sig| {
            self.sender.redactor().redact_field(&mut sig);
            sig
        });
        self.sender
            .text_end(
                index,
                TextContent {
                    text: text.content,
                    text_signature: redacted_signature,
                },
            )
            .await?;
        Ok(())
    }

    async fn thinking_end(
        &mut self,
        index: usize,
        signature: Option<String>,
    ) -> Result<(), ProxyFailure> {
        let Some(OpenBlock::Thinking(mut text)) = self.blocks.get_mut(index).and_then(Option::take)
        else {
            return Err(protocol_error(
                "Received thinking_end for non-thinking content",
            ));
        };
        for piece in text.drain_all() {
            self.sender.thinking_delta(index, &piece).await?;
        }
        let redacted_signature = signature.map(|mut sig| {
            self.sender.redactor().redact_field(&mut sig);
            sig
        });
        self.sender
            .thinking_end(
                index,
                ThinkingContent {
                    thinking: text.content,
                    thinking_signature: redacted_signature,
                    redacted: None,
                },
            )
            .await?;
        Ok(())
    }

    async fn toolcall_delta(&mut self, index: usize, delta: &str) -> Result<(), ProxyFailure> {
        let Some(Some(OpenBlock::ToolCall(open))) = self.blocks.get_mut(index) else {
            return Err(protocol_error(
                "Received toolcall_delta for non-toolCall content",
            ));
        };
        open.check_delta(delta, self.sender.redactor(), self.tail_limit)?;
        self.sender.toolcall_delta(index, delta).await?;
        Ok(())
    }

    async fn toolcall_end(&mut self, index: usize, call: ToolCall) -> Result<(), ProxyFailure> {
        let Some(OpenBlock::ToolCall(_)) = self.blocks.get_mut(index).and_then(Option::take) else {
            return Err(protocol_error(
                "Received toolcall_end for non-toolCall content",
            ));
        };
        if !tool_call_safe(&call, self.sender.redactor()) {
            return Err(structured_credential_error());
        }
        self.sender.toolcall_end_direct(index, call).await?;
        Ok(())
    }
}

fn protocol_error(message: impl Into<String>) -> ProxyFailure {
    ProxyFailure::Error(message.into())
}

async fn flush_block_text(
    sender: &mut AssistantStreamSender,
    index: usize,
    block: Option<&mut OpenBlock>,
) -> Result<(), StreamClosed> {
    match block {
        Some(OpenBlock::Text(text)) => {
            for piece in text.drain_all() {
                sender.text_delta(index, &piece).await?;
            }
        }
        Some(OpenBlock::Thinking(text)) => {
            for piece in text.drain_all() {
                sender.thinking_delta(index, &piece).await?;
            }
        }
        _ => {}
    }
    Ok(())
}
