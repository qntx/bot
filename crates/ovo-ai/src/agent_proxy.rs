//! Proxy-backed stream function for embedding applications.
//!
//! The proxy server owns provider credentials. This module sends one bearer-authenticated
//! POST to `<proxyUrl>/api/stream` and rebuilds pi's assistant-message events from the
//! bandwidth-reduced proxy events it receives.

use std::sync::Arc;
use std::time::Duration;

use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::auth::credential_header;
use crate::auth::redact::{
    canonical_secret_spellings, canonical_secret_values, redact_with_spellings,
};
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
use crate::types::content::{AssistantContentBlock, TextContent, ThinkingContent, ToolCall};
use crate::types::message::AssistantMessage;
use crate::types::model::{Model, ThinkingLevel};
use crate::types::usage::Usage;

const STREAM_CAPACITY: usize = 64;
const MAX_PROXY_STREAM_BYTES: usize = 32 * 1024 * 1024;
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
    mut sender: AssistantStreamSender,
) {
    let signal = options.options.base.signal.clone().unwrap_or_default();
    let redactor = ProxyRedactor::new(&options.auth_token);
    let outcome = tokio::select! {
        biased;
        () = signal.cancelled() => Err(ProxyFailure::Aborted),
        result = exchange(&http, &model, &context, &options, &signal, &mut sender, &redactor) => result,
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
        Err(ProxyFailure::Error(message)) => {
            sender
                .error(ErrorReason::Error, redactor.redact(message))
                .await
        }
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
    fn transport(error: &crate::http::client::SendError) -> Self {
        if matches!(error, crate::http::client::SendError::Aborted) {
            return Self::Aborted;
        }
        Self::Error(error.to_string())
    }
}

struct ProxyRedactor {
    forms: Vec<String>,
}

impl ProxyRedactor {
    fn new(token: &SecretString) -> Self {
        let secrets = canonical_secret_values([token.expose_secret()]);
        Self {
            forms: canonical_secret_spellings(&secrets),
        }
    }

    fn redact(&self, text: String) -> String {
        redact_with_spellings(text, &self.forms)
    }

    fn contaminated(&self, text: &str) -> bool {
        self.redact(text.to_owned()) != text
    }

    // A later delta may complete a credential. Keep only the possible prefix.
    fn text_delta(&self, pending: &mut String, delta: &str) -> String {
        pending.push_str(delta);
        let mut safe = self.redact(std::mem::take(pending));
        let max = self.forms.first().map_or(0, String::len);
        for len in (1..=safe.len().min(max.saturating_sub(1))).rev() {
            let offset = safe.len() - len;
            if let Some(suffix) = safe.get(offset..)
                && self.forms.iter().any(|form| form.starts_with(suffix))
            {
                *pending = safe.split_off(offset);
                break;
            }
        }
        safe
    }

    // The consumer parses tool arguments as JSON. A byte of the token can
    // occupy six bytes (\uXXXX) and escapes can straddle argument deltas.
    fn check_arguments(&self, tail: &mut String, delta: &str) -> Result<(), ProxyFailure> {
        tail.push_str(delta);
        if self.contaminated(tail) {
            return Err(structured_credential_error());
        }
        let window = 6 * self.forms.first().map_or(0, String::len);
        let start = tail.floor_char_boundary(tail.len().saturating_sub(window));
        tail.drain(..start);
        Ok(())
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
    if proxy_url.scheme() != "http" {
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
    sender: &mut AssistantStreamSender,
    redactor: &ProxyRedactor,
) -> Result<ProxyTerminal, ProxyFailure> {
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
    read_events(response, sender, redactor).await
}

async fn error_response(response: reqwest::Response, signal: &CancellationToken) -> ProxyFailure {
    let status = response.status().as_u16();
    let reason = response_status_text(&response);
    let mut response = response;
    let Ok(body) =
        crate::http::client::read_capped_body(&mut response, MAX_ERROR_BODY_BYTES, signal).await
    else {
        return ProxyFailure::Aborted;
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
    sender: &mut AssistantStreamSender,
    redactor: &ProxyRedactor,
) -> Result<ProxyTerminal, ProxyFailure> {
    let mut decoder = LineDecoder::default();
    let mut protocol = ProxyProtocol {
        sender,
        redactor,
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
    protocol
        .process_lines(lines)
        .await?
        .ok_or_else(|| protocol_error(PREMATURE_EOF))
}

enum ProxyTerminal {
    Done(DoneReason),
    Error(ErrorReason, String),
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

fn value_contaminated(value: &Value, redactor: &ProxyRedactor) -> bool {
    match value {
        Value::String(text) => redactor.contaminated(text),
        Value::Array(items) => items.iter().any(|item| value_contaminated(item, redactor)),
        Value::Object(entries) => entries
            .iter()
            .any(|(key, entry)| redactor.contaminated(key) || value_contaminated(entry, redactor)),
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

fn tool_call_contaminated(call: &ToolCall, redactor: &ProxyRedactor) -> bool {
    redactor.contaminated(&call.id)
        || redactor.contaminated(&call.name)
        || call
            .thought_signature
            .as_deref()
            .is_some_and(|value| redactor.contaminated(value))
        || call
            .namespace
            .as_deref()
            .is_some_and(|value| redactor.contaminated(value))
        || call
            .arguments_error
            .as_deref()
            .is_some_and(|value| redactor.contaminated(value))
        || call
            .arguments
            .iter()
            .any(|(key, value)| redactor.contaminated(key) || value_contaminated(value, redactor))
}

fn structured_credential_error() -> ProxyFailure {
    protocol_error("proxy response contains a credential in structured tool data")
}

#[derive(Debug, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "snake_case",
    rename_all_fields = "camelCase"
)]
enum ProxyAssistantMessageEvent {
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
        tool_call: AssistantContentBlock,
    },
    Done {
        reason: ProxyDoneReason,
        usage: Usage,
        provider_thinking_level: Option<String>,
    },
    Error {
        reason: ErrorReason,
        error_message: Option<String>,
        usage: Usage,
        provider_thinking_level: Option<String>,
    },
    #[serde(other)]
    Unknown,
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

struct ProxyProtocol<'a> {
    sender: &'a mut AssistantStreamSender,
    redactor: &'a ProxyRedactor,
    started: bool,
    blocks: Vec<Option<OpenBlock>>,
}

#[derive(Default)]
struct BlockText {
    content: String,
    pending: String,
}

enum OpenBlock {
    Text(BlockText),
    Thinking(BlockText),
    ToolCall(String),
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
            let event = crate::json::from_str::<ProxyAssistantMessageEvent>(data)
                .map_err(|_| protocol_error("Malformed proxy event"))?;
            if let Some(terminal) = self.process(event).await? {
                return Ok(Some(terminal));
            }
        }
        Ok(None)
    }

    async fn process(
        &mut self,
        event: ProxyAssistantMessageEvent,
    ) -> Result<Option<ProxyTerminal>, ProxyFailure> {
        use ProxyAssistantMessageEvent as Event;
        match event {
            Event::Unknown => {}
            Event::Start => {
                self.start()?;
                self.sender.start().await?;
            }
            Event::TextStart { content_index } => {
                self.block_start(content_index, OpenBlock::Text(BlockText::default()))?;
                self.sender.text_start().await?;
            }
            Event::ThinkingStart { content_index } => {
                self.block_start(content_index, OpenBlock::Thinking(BlockText::default()))?;
                self.sender.thinking_start().await?;
            }
            Event::TextDelta {
                content_index,
                delta,
            } => self.text_delta(content_index, &delta).await?,
            Event::ThinkingDelta {
                content_index,
                delta,
            } => self.thinking_delta(content_index, &delta).await?,
            Event::TextEnd {
                content_index,
                content_signature,
            } => {
                self.text_end(content_index, content_signature).await?;
            }
            Event::ThinkingEnd {
                content_index,
                content_signature,
            } => {
                self.thinking_end(content_index, content_signature).await?;
            }
            Event::ToolcallStart {
                content_index,
                id,
                tool_name,
            } => {
                if self.redactor.contaminated(&id) || self.redactor.contaminated(&tool_name) {
                    return Err(structured_credential_error());
                }
                self.block_start(content_index, OpenBlock::ToolCall(String::new()))?;
                self.sender
                    .toolcall_start(empty_tool_call(id, tool_name))
                    .await?;
            }
            Event::ToolcallDelta {
                content_index,
                delta,
            } => {
                let Some(Some(OpenBlock::ToolCall(tail))) = self.blocks.get_mut(content_index)
                else {
                    return Err(protocol_error(
                        "Received toolcall_delta for non-toolCall content",
                    ));
                };
                self.redactor.check_arguments(tail, &delta)?;
                self.sender.toolcall_delta(content_index, &delta).await?;
            }
            Event::ToolcallEnd {
                content_index,
                tool_call,
            } => {
                self.toolcall_end(content_index, tool_call).await?;
            }
            Event::Done {
                reason,
                usage,
                provider_thinking_level,
            } => {
                self.done()?;
                self.finish_content(usage, provider_thinking_level).await?;
                return Ok(Some(ProxyTerminal::Done(match reason {
                    ProxyDoneReason::Stop => DoneReason::Stop,
                    ProxyDoneReason::Length => DoneReason::Length,
                    ProxyDoneReason::ToolUse => DoneReason::ToolUse,
                })));
            }
            Event::Error {
                reason,
                error_message,
                usage,
                provider_thinking_level,
            } => {
                self.finish_content(usage, provider_thinking_level).await?;
                return Ok(Some(ProxyTerminal::Error(
                    reason,
                    self.redactor.redact(error_message.unwrap_or_default()),
                )));
            }
        }
        Ok(None)
    }

    async fn finish_content(
        &mut self,
        usage: Usage,
        level: Option<String>,
    ) -> Result<(), StreamClosed> {
        // A terminal can arrive without a block end. A held prefix can no
        // longer grow into a credential once there are no more deltas.
        for (index, block) in self.blocks.iter().enumerate() {
            match block {
                Some(OpenBlock::Text(text)) if !text.pending.is_empty() => {
                    self.sender.text_delta(index, &text.pending).await?;
                }
                Some(OpenBlock::Thinking(text)) if !text.pending.is_empty() => {
                    self.sender.thinking_delta(index, &text.pending).await?;
                }
                _ => {}
            }
        }

        self.sender.metadata(Metadata::Usage(usage)).await?;
        if let Some(level) = level {
            self.sender
                .metadata(Metadata::ProviderThinkingLevel(self.redactor.redact(level)))
                .await?;
        }
        Ok(())
    }

    async fn text_delta(&mut self, index: usize, delta: &str) -> Result<(), ProxyFailure> {
        let Some(Some(OpenBlock::Text(text))) = self.blocks.get_mut(index) else {
            return Err(protocol_error("Received text_delta for non-text content"));
        };
        let safe = self.redactor.text_delta(&mut text.pending, delta);
        text.content.push_str(&safe);
        self.sender.text_delta(index, &safe).await?;
        Ok(())
    }

    async fn thinking_delta(&mut self, index: usize, delta: &str) -> Result<(), ProxyFailure> {
        let Some(Some(OpenBlock::Thinking(text))) = self.blocks.get_mut(index) else {
            return Err(protocol_error(
                "Received thinking_delta for non-thinking content",
            ));
        };
        let safe = self.redactor.text_delta(&mut text.pending, delta);
        text.content.push_str(&safe);
        self.sender.thinking_delta(index, &safe).await?;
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
        if !text.pending.is_empty() {
            self.sender.text_delta(index, &text.pending).await?;
            text.content.push_str(&text.pending);
        }
        self.sender
            .text_end(
                index,
                TextContent {
                    text: text.content,
                    text_signature: signature.map(|s| self.redactor.redact(s)),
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
        if !text.pending.is_empty() {
            self.sender.thinking_delta(index, &text.pending).await?;
            text.content.push_str(&text.pending);
        }
        self.sender
            .thinking_end(
                index,
                ThinkingContent {
                    thinking: text.content,
                    thinking_signature: signature.map(|s| self.redactor.redact(s)),
                    redacted: None,
                },
            )
            .await?;
        Ok(())
    }

    async fn toolcall_end(
        &mut self,
        index: usize,
        block: AssistantContentBlock,
    ) -> Result<(), ProxyFailure> {
        let Some(OpenBlock::ToolCall(_)) = self.blocks.get_mut(index).and_then(Option::take) else {
            return Err(protocol_error(
                "Received toolcall_end for non-toolCall content",
            ));
        };
        let AssistantContentBlock::ToolCall(call) = block else {
            return Err(protocol_error("Expected a toolCall in toolcall_end"));
        };
        if tool_call_contaminated(&call, self.redactor) {
            return Err(structured_credential_error());
        }
        self.sender.toolcall_end_direct(index, call).await?;
        Ok(())
    }
}

fn protocol_error(message: impl Into<String>) -> ProxyFailure {
    ProxyFailure::Error(message.into())
}
