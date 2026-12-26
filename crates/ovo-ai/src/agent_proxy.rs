//! Proxy-backed stream function for embedding applications.
//!
//! The proxy server owns provider credentials. This module sends one bearer-authenticated
//! POST to `<proxyUrl>/api/stream` and rebuilds pi's assistant-message events from the
//! bandwidth-reduced proxy events it receives.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::auth::credential_header;
use crate::auth::redact::{canonical_secret_values, redact_with_canonical_secrets};
use crate::http::client::{HttpClient, MAX_ERROR_BODY_BYTES, RequestPolicy, response_status_text};
use crate::http::sse::LineDecoder;
use crate::http::url::redact_url_for_diagnostics;
use crate::options::{CacheRetention, SimpleStreamOptions, Transport};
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
const ABORTED: &str = "Request aborted by user";
const PREMATURE_EOF: &str = "Connection closed by proxy server before the response completed";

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
    sender: AssistantStreamSender,
) {
    let signal = options.options.base.signal.clone().unwrap_or_default();
    let redactor = ProxyRedactor::new(&options.auth_token);
    let mut shared_sender = Some(sender);
    let outcome = exchange(
        &http,
        &model,
        &context,
        &options,
        &signal,
        &mut shared_sender,
        &redactor,
    )
    .await;
    if let Err(failure) = outcome
        && let Some(owned) = shared_sender.take()
    {
        finish_with_failure(owned, failure, &signal, &redactor).await;
    }
}

async fn finish_with_failure(
    sender: AssistantStreamSender,
    failure: ProxyFailure,
    signal: &CancellationToken,
    redactor: &ProxyRedactor,
) {
    let ProxyFailure::Error(message) = failure else {
        return;
    };
    let reason = if signal.is_cancelled() {
        ErrorReason::Aborted
    } else {
        ErrorReason::Error
    };
    sender.error(reason, redactor.redact(message)).await.ok();
}

type SharedSender = Option<AssistantStreamSender>;

fn shared_sender(sender: &mut SharedSender) -> Result<&mut AssistantStreamSender, ProxyFailure> {
    sender.as_mut().ok_or(ProxyFailure::Closed)
}

async fn emit<T: Send>(
    future: impl Future<Output = Result<T, StreamClosed>> + Send,
) -> Result<T, ProxyFailure> {
    future.await.map_err(|_| ProxyFailure::Closed)
}

enum ProxyFailure {
    Closed,
    Error(String),
}

impl ProxyFailure {
    fn transport(error: &crate::http::client::SendError) -> Self {
        if matches!(error, crate::http::client::SendError::Aborted) {
            return Self::Error(String::from(ABORTED));
        }
        Self::Error(error.to_string())
    }
}

struct ProxyRedactor {
    secrets: Vec<String>,
}

impl ProxyRedactor {
    fn new(token: &SecretString) -> Self {
        Self {
            secrets: canonical_secret_values([ExposeSecret::expose_secret(token)]),
        }
    }

    fn redact(&self, text: impl Into<String>) -> String {
        redact_with_canonical_secrets(text.into(), &self.secrets)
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
        return Err(ProxyFailure::Error(String::from(
            "proxy request headers must not contain credentials",
        )));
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
        return Err(ProxyFailure::Error(String::from(
            "proxy URL must not contain credentials",
        )));
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(ProxyFailure::Error(String::from(
            "proxy URL must not contain a query or fragment",
        )));
    }
    if url.scheme() == "https" || (url.scheme() == "http" && is_loopback(url)) {
        return Ok(());
    }
    Err(ProxyFailure::Error(String::from(
        "proxy URL must use HTTPS except for loopback HTTP",
    )))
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
    if proxy_url.scheme() != "http" || !is_loopback(proxy_url) {
        return Ok(());
    }
    let proxied = http
        .configured_proxy_for(endpoint)
        .map_err(|error| ProxyFailure::Error(error.to_string()))?
        .is_some();
    if proxied {
        return Err(ProxyFailure::Error(String::from(
            "loopback proxy URL must not be reached through a forward proxy",
        )));
    }
    Ok(())
}

fn headers_have_credentials(headers: Option<&Map<String, Value>>) -> bool {
    let Some(headers) = headers else {
        return false;
    };
    headers
        .iter()
        .any(|(name, value)| credential_header(name) && !value.is_null())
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
    transport: Option<Transport>,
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
            transport: options.base.transport,
            thinking_budgets: options.thinking_budgets.as_ref(),
            max_retry_delay_ms: options.base.max_retry_delay_ms,
        }
    }
}

async fn exchange(
    http: &HttpClient,
    model: &Model,
    context: &TranscriptContext,
    options: &ProxyStreamOptions,
    signal: &CancellationToken,
    sender: &mut SharedSender,
    redactor: &ProxyRedactor,
) -> Result<(), ProxyFailure> {
    let prepared = prepare(model, context, options)?;
    reject_loopback_forwarding(http, &prepared.url, &options.proxy_url)?;
    let authorization = format!(
        "Bearer {}",
        ExposeSecret::expose_secret(&options.auth_token)
    );
    let headers = [
        ("authorization", authorization.as_bytes()),
        ("content-type", b"application/json".as_slice()),
    ];
    let policy = RequestPolicy::default();
    let timeout = options
        .options
        .base
        .timeout_ms
        .map_or(policy.timeout, Duration::from_millis);
    let response = http
        .send_single(&prepared.url, &prepared.body, &headers, timeout, signal)
        .await
        .map_err(|error| ProxyFailure::transport(&error))?;
    if !response.status().is_success() {
        return Err(error_response(response, signal).await);
    }
    read_events(response, signal, sender, redactor).await
}

async fn error_response(response: reqwest::Response, signal: &CancellationToken) -> ProxyFailure {
    let status = response.status().as_u16();
    let reason = response_status_text(&response);
    let mut response = response;
    let Ok(body) =
        crate::http::client::read_capped_body(&mut response, MAX_ERROR_BODY_BYTES, signal).await
    else {
        return ProxyFailure::Error(String::from(ABORTED));
    };
    let message =
        proxy_error_message(&body).unwrap_or_else(|| format!("Proxy error: {status} {reason}"));
    ProxyFailure::Error(message)
}

fn proxy_error_message(body: &str) -> Option<String> {
    let value = crate::json::from_str::<Value>(body).ok()?;
    let error = value
        .get("error")?
        .as_str()
        .filter(|error| !error.is_empty())?;
    Some(format!("Proxy error: {error}"))
}

async fn read_events(
    mut response: reqwest::Response,
    signal: &CancellationToken,
    sender: &mut SharedSender,
    redactor: &ProxyRedactor,
) -> Result<(), ProxyFailure> {
    let mut decoder = LineDecoder::default();
    let mut protocol = ProxyProtocol::default();
    loop {
        let next = tokio::select! {
            biased;
            () = signal.cancelled() => return Err(ProxyFailure::Error(String::from(ABORTED))),
            next = response.chunk() => next,
        };
        match next {
            Ok(Some(chunk)) => {
                if decode_chunk(&chunk, &mut decoder, &mut protocol, sender, redactor).await? {
                    return Ok(());
                }
            }
            Ok(None) => break,
            Err(error) => return Err(ProxyFailure::Error(error.to_string())),
        }
    }
    if signal.is_cancelled() {
        return Err(ProxyFailure::Error(String::from(ABORTED)));
    }
    let lines = decoder
        .flush()
        .map_err(|error| ProxyFailure::Error(error.to_string()))?;
    if process_lines(lines, &mut protocol, sender, redactor).await? {
        return Ok(());
    }
    Err(ProxyFailure::Error(String::from(PREMATURE_EOF)))
}

async fn decode_chunk(
    chunk: &[u8],
    decoder: &mut LineDecoder,
    protocol: &mut ProxyProtocol,
    sender: &mut SharedSender,
    redactor: &ProxyRedactor,
) -> Result<bool, ProxyFailure> {
    for segment in chunk.split_inclusive(|byte| matches!(*byte, b'\n' | b'\r')) {
        let lines = decoder
            .decode(segment)
            .map_err(|error| ProxyFailure::Error(error.to_string()))?;
        if process_lines(lines, protocol, sender, redactor).await? {
            return Ok(true);
        }
    }
    Ok(false)
}

async fn process_lines(
    lines: Vec<String>,
    protocol: &mut ProxyProtocol,
    sender: &mut SharedSender,
    redactor: &ProxyRedactor,
) -> Result<bool, ProxyFailure> {
    for line in lines {
        let Some(event) = decode_line(&line)? else {
            continue;
        };
        let action = translate_event(event, protocol)?;
        if send_action(action, sender, redactor).await? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn decode_line(line: &str) -> Result<Option<ProxyAssistantMessageEvent>, ProxyFailure> {
    let Some(data) = line.strip_prefix("data: ") else {
        return Ok(None);
    };
    let data = js_trim(data);
    if data.is_empty() {
        return Ok(None);
    }
    decode_event(data).map_err(ProxyFailure::Error)
}

fn decode_event(data: &str) -> Result<Option<ProxyAssistantMessageEvent>, String> {
    let value = crate::json::from_str::<Value>(data).map_err(|error| error.to_string())?;
    let Some(tag) = value.get("type").and_then(Value::as_str) else {
        return Ok(None);
    };
    if !matches!(
        tag,
        "start"
            | "text_start"
            | "text_delta"
            | "text_end"
            | "thinking_start"
            | "thinking_delta"
            | "thinking_end"
            | "toolcall_start"
            | "toolcall_delta"
            | "toolcall_end"
            | "done"
            | "error"
    ) {
        return Ok(None);
    }
    ProxyAssistantMessageEvent::deserialize(value)
        .map(Some)
        .map_err(|error| error.to_string())
}

enum ProxyAction {
    Start,
    TextStart,
    TextDelta {
        content_index: usize,
        delta: String,
    },
    TextEnd {
        content_index: usize,
        block: TextContent,
    },
    ThinkingStart,
    ThinkingDelta {
        content_index: usize,
        delta: String,
    },
    ThinkingEnd {
        content_index: usize,
        block: ThinkingContent,
    },
    ToolcallStart {
        call: ToolCall,
    },
    ToolcallDelta {
        content_index: usize,
        delta: String,
    },
    ToolcallEnd {
        content_index: usize,
        call: ToolCall,
    },
    Terminal(ProxyTerminal),
}

const fn text_block(text: String, signature: Option<String>) -> TextContent {
    TextContent {
        text,
        text_signature: signature,
    }
}

const fn thinking_block(thinking: String, signature: Option<String>) -> ThinkingContent {
    ThinkingContent {
        thinking,
        thinking_signature: signature,
        redacted: None,
    }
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

fn translate_event(
    event: ProxyAssistantMessageEvent,
    protocol: &mut ProxyProtocol,
) -> Result<ProxyAction, ProxyFailure> {
    match event {
        ProxyAssistantMessageEvent::Start => {
            protocol.start()?;
            Ok(ProxyAction::Start)
        }
        ProxyAssistantMessageEvent::TextStart { content_index } => {
            protocol.block_start(
                content_index,
                OpenBlock::Text {
                    text: String::new(),
                },
            )?;
            Ok(ProxyAction::TextStart)
        }
        ProxyAssistantMessageEvent::TextDelta {
            content_index,
            delta,
        } => {
            protocol.text_delta(content_index, &delta)?;
            Ok(ProxyAction::TextDelta {
                content_index,
                delta,
            })
        }
        ProxyAssistantMessageEvent::TextEnd {
            content_index,
            content_signature,
        } => {
            let text = protocol.text_end(content_index)?;
            Ok(ProxyAction::TextEnd {
                content_index,
                block: text_block(text, content_signature),
            })
        }
        ProxyAssistantMessageEvent::ThinkingStart { content_index } => {
            protocol.block_start(
                content_index,
                OpenBlock::Thinking {
                    thinking: String::new(),
                },
            )?;
            Ok(ProxyAction::ThinkingStart)
        }
        ProxyAssistantMessageEvent::ThinkingDelta {
            content_index,
            delta,
        } => {
            protocol.thinking_delta(content_index, &delta)?;
            Ok(ProxyAction::ThinkingDelta {
                content_index,
                delta,
            })
        }
        ProxyAssistantMessageEvent::ThinkingEnd {
            content_index,
            content_signature,
        } => {
            let thinking = protocol.thinking_end(content_index)?;
            Ok(ProxyAction::ThinkingEnd {
                content_index,
                block: thinking_block(thinking, content_signature),
            })
        }
        ProxyAssistantMessageEvent::ToolcallStart {
            content_index,
            id,
            tool_name,
        } => {
            protocol.block_start(content_index, OpenBlock::ToolCall)?;
            Ok(ProxyAction::ToolcallStart {
                call: empty_tool_call(id, tool_name),
            })
        }
        ProxyAssistantMessageEvent::ToolcallDelta {
            content_index,
            delta,
        } => {
            protocol.toolcall_delta(content_index)?;
            Ok(ProxyAction::ToolcallDelta {
                content_index,
                delta,
            })
        }
        ProxyAssistantMessageEvent::ToolcallEnd {
            content_index,
            tool_call,
        } => {
            protocol.toolcall_end(content_index)?;
            Ok(ProxyAction::ToolcallEnd {
                content_index,
                call: tool_call,
            })
        }
        ProxyAssistantMessageEvent::Done {
            reason,
            usage,
            provider_thinking_level,
        } => {
            protocol.done()?;
            Ok(ProxyAction::Terminal(ProxyTerminal::Done {
                reason,
                usage,
                provider_thinking_level,
            }))
        }
        ProxyAssistantMessageEvent::Error {
            reason,
            error_message,
            usage,
            provider_thinking_level,
        } => Ok(ProxyAction::Terminal(ProxyTerminal::Error {
            reason,
            error_message,
            usage,
            provider_thinking_level,
        })),
    }
}

async fn send_action(
    action: ProxyAction,
    sender: &mut SharedSender,
    redactor: &ProxyRedactor,
) -> Result<bool, ProxyFailure> {
    match action {
        ProxyAction::Start => emit(shared_sender(sender)?.start()).await?,
        ProxyAction::TextStart => {
            emit(shared_sender(sender)?.text_start()).await?;
        }
        ProxyAction::TextDelta {
            content_index,
            delta,
        } => {
            emit(shared_sender(sender)?.text_delta(content_index, &delta)).await?;
        }
        ProxyAction::TextEnd {
            content_index,
            block,
        } => {
            emit(shared_sender(sender)?.text_end(content_index, block)).await?;
        }
        ProxyAction::ThinkingStart => {
            emit(shared_sender(sender)?.thinking_start()).await?;
        }
        ProxyAction::ThinkingDelta {
            content_index,
            delta,
        } => {
            emit(shared_sender(sender)?.thinking_delta(content_index, &delta)).await?;
        }
        ProxyAction::ThinkingEnd {
            content_index,
            block,
        } => {
            emit(shared_sender(sender)?.thinking_end(content_index, block)).await?;
        }
        ProxyAction::ToolcallStart { call } => {
            emit(shared_sender(sender)?.toolcall_start(call)).await?;
        }
        ProxyAction::ToolcallDelta {
            content_index,
            delta,
        } => {
            emit(shared_sender(sender)?.toolcall_delta(content_index, &delta)).await?;
        }
        ProxyAction::ToolcallEnd {
            content_index,
            call,
        } => {
            emit(shared_sender(sender)?.toolcall_end_direct(content_index, call)).await?;
        }
        ProxyAction::Terminal(terminal) => {
            let owned = sender.take().ok_or(ProxyFailure::Closed)?;
            finish_server_terminal(owned, terminal, redactor).await?;
            return Ok(true);
        }
    }
    Ok(false)
}

async fn finish_server_terminal(
    mut sender: AssistantStreamSender,
    terminal: ProxyTerminal,
    redactor: &ProxyRedactor,
) -> Result<(), ProxyFailure> {
    match terminal {
        ProxyTerminal::Done {
            reason,
            usage,
            provider_thinking_level,
        } => {
            send_terminal_metadata(&mut sender, usage, provider_thinking_level).await?;
            match reason {
                ProxyDoneReason::Stop => sender.done(DoneReason::Stop).await,
                ProxyDoneReason::Length => sender.done(DoneReason::Length).await,
                ProxyDoneReason::ToolUse => sender.done(DoneReason::ToolUse).await,
            }
            .map_err(|_| ProxyFailure::Closed)
        }
        ProxyTerminal::Error {
            reason,
            error_message,
            usage,
            provider_thinking_level,
        } => {
            send_terminal_metadata(&mut sender, usage, provider_thinking_level).await?;
            let reason = match reason {
                ProxyErrorReason::Aborted => ErrorReason::Aborted,
                ProxyErrorReason::Error => ErrorReason::Error,
            };
            sender
                .error(reason, redactor.redact(error_message.unwrap_or_default()))
                .await
                .map_err(|_| ProxyFailure::Closed)
        }
    }
}

async fn send_terminal_metadata(
    sender: &mut AssistantStreamSender,
    usage: Usage,
    provider_thinking_level: Option<String>,
) -> Result<(), ProxyFailure> {
    sender
        .metadata(Metadata::Usage(usage))
        .await
        .map_err(|_| ProxyFailure::Closed)?;
    if let Some(level) = provider_thinking_level {
        sender
            .metadata(Metadata::ProviderThinkingLevel(level))
            .await
            .map_err(|_| ProxyFailure::Closed)?;
    }
    Ok(())
}

enum ProxyTerminal {
    Done {
        reason: ProxyDoneReason,
        usage: Usage,
        provider_thinking_level: Option<String>,
    },
    Error {
        reason: ProxyErrorReason,
        error_message: Option<String>,
        usage: Usage,
        provider_thinking_level: Option<String>,
    },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum ProxyAssistantMessageEvent {
    #[serde(rename = "start")]
    Start,
    #[serde(rename = "text_start")]
    TextStart {
        #[serde(rename = "contentIndex")]
        content_index: usize,
    },
    #[serde(rename = "text_delta")]
    TextDelta {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        delta: String,
    },
    #[serde(rename = "text_end")]
    TextEnd {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        #[serde(rename = "contentSignature")]
        content_signature: Option<String>,
    },
    #[serde(rename = "thinking_start")]
    ThinkingStart {
        #[serde(rename = "contentIndex")]
        content_index: usize,
    },
    #[serde(rename = "thinking_delta")]
    ThinkingDelta {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        delta: String,
    },
    #[serde(rename = "thinking_end")]
    ThinkingEnd {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        #[serde(rename = "contentSignature")]
        content_signature: Option<String>,
    },
    #[serde(rename = "toolcall_start")]
    ToolcallStart {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        id: String,
        #[serde(rename = "toolName")]
        tool_name: String,
    },
    #[serde(rename = "toolcall_delta")]
    ToolcallDelta {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        delta: String,
    },
    #[serde(rename = "toolcall_end")]
    ToolcallEnd {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        #[serde(rename = "toolCall")]
        tool_call: ToolCall,
    },
    #[serde(rename = "done")]
    Done {
        reason: ProxyDoneReason,
        usage: Usage,
        #[serde(rename = "providerThinkingLevel")]
        provider_thinking_level: Option<String>,
    },
    #[serde(rename = "error")]
    Error {
        reason: ProxyErrorReason,
        #[serde(rename = "errorMessage")]
        error_message: Option<String>,
        usage: Usage,
        #[serde(rename = "providerThinkingLevel")]
        provider_thinking_level: Option<String>,
    },
}

#[derive(Clone, Copy, Debug, Deserialize)]
enum ProxyDoneReason {
    #[serde(rename = "stop")]
    Stop,
    #[serde(rename = "length")]
    Length,
    #[serde(rename = "toolUse")]
    ToolUse,
}

#[derive(Clone, Copy, Debug, Deserialize)]
enum ProxyErrorReason {
    #[serde(rename = "aborted")]
    Aborted,
    #[serde(rename = "error")]
    Error,
}

#[derive(Default)]
struct ProxyProtocol {
    started: bool,
    next_index: usize,
    blocks: Vec<Option<OpenBlock>>,
}

enum OpenBlock {
    Text { text: String },
    Thinking { thinking: String },
    ToolCall,
}

impl ProxyProtocol {
    fn start(&mut self) -> Result<(), ProxyFailure> {
        if self.started {
            return Err(protocol_error("Received duplicate start event"));
        }
        self.started = true;
        Ok(())
    }

    fn done(&self) -> Result<(), ProxyFailure> {
        if self.started {
            return Ok(());
        }
        Err(protocol_error("Received done before start"))
    }

    fn block_start(&mut self, index: usize, block: OpenBlock) -> Result<(), ProxyFailure> {
        if !self.started {
            return Err(protocol_error("Received content block before start"));
        }
        if index != self.next_index {
            return Err(protocol_error(format!(
                "Received contentIndex {index} before index {}",
                self.next_index
            )));
        }
        self.blocks.push(Some(block));
        self.next_index += 1;
        Ok(())
    }

    fn open_block(
        &mut self,
        index: usize,
        expected: &'static str,
    ) -> Result<&mut OpenBlock, ProxyFailure> {
        let Some(Some(block)) = self.blocks.get_mut(index) else {
            return Err(protocol_error(format!(
                "Received {expected} for closed content"
            )));
        };
        Ok(block)
    }

    fn text_delta(&mut self, index: usize, delta: &str) -> Result<(), ProxyFailure> {
        match self.open_block(index, "text_delta")? {
            OpenBlock::Text { text } => {
                text.push_str(delta);
                Ok(())
            }
            _ => Err(protocol_error("Received text_delta for non-text content")),
        }
    }

    fn text_end(&mut self, index: usize) -> Result<String, ProxyFailure> {
        let Some(slot) = self.blocks.get_mut(index) else {
            return Err(protocol_error("Received text_end for non-text content"));
        };
        match slot.take() {
            Some(OpenBlock::Text { text }) => Ok(text),
            Some(block) => {
                *slot = Some(block);
                Err(protocol_error("Received text_end for non-text content"))
            }
            None => Err(protocol_error("Received text_end for non-text content")),
        }
    }

    fn thinking_delta(&mut self, index: usize, delta: &str) -> Result<(), ProxyFailure> {
        match self.open_block(index, "thinking_delta")? {
            OpenBlock::Thinking { thinking } => {
                thinking.push_str(delta);
                Ok(())
            }
            _ => Err(protocol_error(
                "Received thinking_delta for non-thinking content",
            )),
        }
    }

    fn thinking_end(&mut self, index: usize) -> Result<String, ProxyFailure> {
        let Some(slot) = self.blocks.get_mut(index) else {
            return Err(protocol_error(
                "Received thinking_end for non-thinking content",
            ));
        };
        match slot.take() {
            Some(OpenBlock::Thinking { thinking }) => Ok(thinking),
            Some(block) => {
                *slot = Some(block);
                Err(protocol_error(
                    "Received thinking_end for non-thinking content",
                ))
            }
            None => Err(protocol_error(
                "Received thinking_end for non-thinking content",
            )),
        }
    }

    fn toolcall_delta(&mut self, index: usize) -> Result<(), ProxyFailure> {
        match self.open_block(index, "toolcall_delta")? {
            OpenBlock::ToolCall => Ok(()),
            _ => Err(protocol_error(
                "Received toolcall_delta for non-toolCall content",
            )),
        }
    }

    fn toolcall_end(&mut self, index: usize) -> Result<(), ProxyFailure> {
        let Some(slot) = self.blocks.get_mut(index) else {
            return Err(protocol_error(
                "Received toolcall_end for non-toolCall content",
            ));
        };
        match slot.take() {
            Some(OpenBlock::ToolCall) => Ok(()),
            Some(block) => {
                *slot = Some(block);
                Err(protocol_error(
                    "Received toolcall_end for non-toolCall content",
                ))
            }
            None => Err(protocol_error(
                "Received toolcall_end for non-toolCall content",
            )),
        }
    }
}

fn protocol_error(message: impl Into<String>) -> ProxyFailure {
    ProxyFailure::Error(message.into())
}
