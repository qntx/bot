// Ported from earendil-works/pi packages/ai/src/api/openai-codex-responses.ts (MIT).
//! Codex Responses transport orchestration: the WebSocket upgrade attempt
//! with its diagnostic and fallback decision, compressed SSE with retries,
//! and the shared event mapping and Responses fold.

use std::sync::LazyLock;
use std::time::Duration;

use futures::StreamExt;
use secrecy::ExposeSecret;
use serde_json::Map;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use super::sessions::{Acquire, Lease};
use super::websocket::{self, Connection, Continuation, SESSION_CLOSED, WsError};
use super::{
    ABORTED, OpenAiCodexResponsesApi, OpenAiCodexResponsesOptions, cancellable, node_timeout,
};
use crate::api::openai_responses::shared::ResponsesState;
use crate::api::stream_support::{
    MAX_RESPONSE_BYTES, STREAM_CAPACITY, bounded_sse, byte_string_headers, closed, finish,
    header_pairs, initial_message, on_provider_stream_event, publish_effort, response_status_text,
    send,
};
use crate::auth::redact::CredentialRedactor;
use crate::http::client::{HttpClient, SendError, now_ms};
use crate::http::error_body::with_cause_detail;
use crate::http::headers::fetch_metadata;
use crate::http::retry::{DEFAULT_MAX_RETRY_DELAY_MS, codex_retry_after_delay_ms};
use crate::options::{SimpleStreamOptions, StreamOptions, Transport};
use crate::provider::ChatApi;
use crate::retry::{compile_patterns, matches};
use crate::stream::accumulator::wall_ms;
use crate::stream::{AssistantStream, AssistantStreamSender, DoneReason, Metadata};
use crate::text::js_trim;
use crate::transcript::TranscriptContext;
use crate::types::diagnostic::{AssistantMessageDiagnostic, DiagnosticErrorInfo};
use crate::types::model::Model;

type StaticRegex = LazyLock<Option<regex::Regex>>;

static TERMINAL_RATE_LIMIT: StaticRegex = LazyLock::new(|| {
    compile_patterns(&[
        "GoUsageLimitError",
        "FreeUsageLimitError",
        "Monthly usage limit reached",
        "available balance",
        "insufficient_quota",
        "out of budget",
        "quota exceeded",
        "billing",
    ])
});
static RETRYABLE_TEXT: StaticRegex = LazyLock::new(|| {
    compile_patterns(&[
        "rate.?limit",
        "overloaded",
        "service.?unavailable",
        "upstream.?connect",
        "connection.?refused",
    ])
});
static USAGE_LIMIT: StaticRegex = LazyLock::new(|| {
    compile_patterns(&[
        "usage_limit_reached",
        "usage_not_included",
        "rate_limit_exceeded",
    ])
});

impl ChatApi for OpenAiCodexResponsesApi {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.stream_with(
            model,
            context,
            OpenAiCodexResponsesOptions {
                base: options,
                ..OpenAiCodexResponsesOptions::default()
            },
        )
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        let options = OpenAiCodexResponsesOptions::from_simple(model, &context, &options);
        self.stream_with(model, context, options)
    }
}

impl OpenAiCodexResponsesApi {
    /// Stream one turn over the negotiated transport.
    ///
    /// Unless SSE is forced, try a session WebSocket first. Transport failures
    /// select SSE for future turns in the session and fall back immediately
    /// only before start. A pre-start connection limit and a missing previous
    /// response (before any output block starts) each retry once on a fresh
    /// socket with full context. Only an ID from the successful attempt can
    /// continue the next turn. Missing sessions and busy connections use
    /// disposable sockets. `CacheRetention::None` bypasses both connection
    /// reuse and fallback memory.
    /// API and protocol errors otherwise end the turn. SSE retries default to
    /// zero and reuse the prepared body. A positive `timeout_ms` bounds SSE
    /// response headers and WebSocket message idleness, not callbacks.
    ///
    /// Unlike pi, the first terminal record must fit in 16 MiB of inbound
    /// data: cumulative WebSocket message payloads across attempts, or SSE
    /// body bytes including framing and heartbeats. Overflow preserves accepted partials
    /// without flushing a cut record. The raw event hook runs before folding;
    /// echoes of final request headers are masked in diagnostics and cause
    /// the entire affected text or thinking replay signature to be omitted.
    /// A contaminated backfill clears the signature without changing visible text.
    /// Unsafe tool item IDs and namespaces are omitted; an unsafe call ID or
    /// tool name fails the stream instead of publishing a rewritten identity.
    /// A terminal without a response fails even after a complete tool call.
    #[must_use]
    pub fn stream_with(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: OpenAiCodexResponsesOptions,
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
                finish(sender, outcome, signal.is_cancelled()).await;
            },
        )
        .unwrap_or_else(|error| AssistantStream::failed(initial, error.to_string()))
    }

    async fn run(
        &self,
        model: &Model,
        context: &TranscriptContext,
        options: &OpenAiCodexResponsesOptions,
        signal: &CancellationToken,
        sender: &mut AssistantStreamSender,
    ) -> Result<DoneReason, String> {
        let mut request = match self.prepare(model, context, options).await {
            Ok(request) => request,
            Err(error) => {
                bind_unprepared_credentials(model, &options.base, sender);
                let level = super::configuration_update_effort(model, options.reasoning_effort);
                publish_effort(sender, level.map(str::to_owned)).await?;
                return Err(error);
            }
        };
        let mut effort = request.provider_thinking_level.take();
        if signal.is_cancelled() {
            let ws_headers = request.websocket.as_ref().map(|ws| &ws.headers);
            return abort_before_transport(&request, ws_headers, effort, sender).await;
        }
        let acquired = match request.websocket.take() {
            None => None,
            Some(ws) => match self
                .sessions
                .acquire(&options.base, &ws.account, &request.url, signal)
                .await
            {
                Acquire::Aborted => {
                    return abort_before_transport(&request, Some(&ws.headers), effort, sender)
                        .await;
                }
                Acquire::StickySse => None,
                Acquire::Leased(lease) => Some((ws, lease)),
            },
        };
        if let Some((ws, mut lease)) = acquired {
            let mut turn = WsTurn {
                remaining: MAX_RESPONSE_BYTES,
                model,
                options,
                request: &request,
                ws_headers: &ws.headers,
                body: ws.body,
                signal,
            };
            if let Some(reason) = self
                .run_websocket(&mut turn, sender, &mut lease, effort.take())
                .await?
            {
                return Ok(reason);
            }
        }
        request
            .headers
            .insert("content-encoding".into(), Value::from("zstd"));
        let headers = bind_headers(&request.headers, sender);
        publish_effort(sender, effort).await?;
        if signal.is_cancelled() {
            return Err(String::from(ABORTED));
        }
        let compressed =
            tokio::task::spawn_blocking(move || zstd::bulk::compress(&request.body, 3))
                .await
                .map_err(|_| String::from("Codex request compression task failed"))?
                .map_err(|error| format!("Failed to compress Codex request: {error}"))?;
        let input = AttemptInput {
            url: &request.url,
            headers: &headers,
            body: bytes::Bytes::from(compressed),
            timeout: header_timeout(options.base.timeout_ms),
            base: &options.base,
            signal,
            model,
        };
        let response = send_sse(&self.http, &input, sender).await?;
        if matches!(response.status().as_u16(), 204 | 205) {
            return Err(String::from("No response body"));
        }
        if !sender.started() {
            sender.start().await.map_err(|_| closed())?;
        }
        let mut state = ResponsesState::codex(
            model,
            &request.grammar_tool_input_properties,
            options.service_tier,
        );
        process_events(&mut state, response, signal, sender, &options.base, model).await?;
        if signal.is_cancelled() {
            return Err(String::from(ABORTED));
        }
        state.finish_turn()
    }

    /// The WebSocket phase of the turn.
    ///
    /// `started` belongs to one attempt; the sender owns the single public
    /// start across attempts. `Ok(None)` selects SSE.
    async fn run_websocket(
        &self,
        turn: &mut WsTurn<'_>,
        sender: &mut AssistantStreamSender,
        lease: &mut Lease<'_>,
        mut effort: Option<String>,
    ) -> Result<Option<DoneReason>, String> {
        let mut retried_connection_limit = false;
        let mut retried_missing = false;
        let owner = std::sync::Arc::clone(&lease.owner);
        let signal = turn.signal;
        // Bind reused handshake and current request credentials before any
        // metadata is published, and retain them across retries and fallback.
        if let Some(connection) = lease.connection.as_ref() {
            sender.redactor_mut().merge(connection.handshake.clone());
        }
        let headers = bind_headers(turn.ws_headers, sender);
        if let Err(error) = publish_effort(sender, effort.take()).await {
            lease.return_untouched().await;
            return Err(error);
        }
        loop {
            let mut started = false;
            let outcome = tokio::select! {
                biased;
                () = signal.cancelled() => {
                    lease.return_untouched().await;
                    return Err(String::from(ABORTED));
                }
                () = owner.cancelled() => return Err(String::from(SESSION_CLOSED)),
                outcome = self.websocket_turn(turn, sender, &mut started, lease, &headers) => outcome,
            };
            if signal.is_cancelled() {
                lease.return_untouched().await;
                return Err(String::from(ABORTED));
            }
            if owner.is_cancelled() {
                return Err(String::from(SESSION_CLOSED));
            }
            let error = match outcome {
                Ok(reason) => return Ok(Some(reason)),
                Err(error) => error,
            };
            let phase = if sender.has_blocks() {
                AttemptPhase::HasBlocks
            } else if started {
                AttemptPhase::StartedWithoutBlocks
            } else {
                AttemptPhase::BeforeStart
            };
            match ws_recovery(&error, phase, retried_connection_limit, retried_missing) {
                WsRecovery::RetryLimit => retried_connection_limit = true,
                WsRecovery::RetryMissing => retried_missing = true,
                WsRecovery::Rethrow => return Err(error.message()),
                WsRecovery::Diagnostic => {
                    let emitted = phase != AttemptPhase::BeforeStart;
                    lease.failed(error.message(), emitted, sender.redactor());
                    after_transport_diagnostic(sender, &error, emitted, turn).await?;
                    return Ok(None);
                }
            }
            // Even before the first output block, response.created can have
            // published an ID that belongs only to the discarded connection.
            sender.clear_response_id().await.map_err(|_| closed())?;
        }
    }

    /// Take the socket out of the lease before any I/O. Only a completed fold
    /// can put it back; errors, cancellation and producer drop all discard it.
    async fn websocket_turn(
        &self,
        turn: &mut WsTurn<'_>,
        sender: &mut AssistantStreamSender,
        started: &mut bool,
        lease: &mut Lease<'_>,
        headers: &[(&str, Vec<u8>)],
    ) -> Result<DoneReason, WsError> {
        let reused = lease.connection.is_some();
        let mut connection = if let Some(connection) = lease.connection.take() {
            connection
        } else {
            let mut handshake = CredentialRedactor::unconfigured();
            extend_redactor(&mut handshake, turn.ws_headers, headers);
            let socket = websocket::connect(
                &self.http,
                &turn.request.url,
                headers,
                &mut handshake,
                turn.signal,
                turn.options.base.websocket_connect_timeout_ms,
            )
            .await;
            sender.redactor_mut().merge(handshake.clone());
            let socket = socket?;
            Connection {
                socket,
                opened: tokio::time::Instant::now(),
                url: turn.request.url.clone(),
                handshake,
                continuation: None,
            }
        };
        let cached = matches!(
            turn.options.base.transport,
            Some(Transport::Auto | Transport::WebsocketCached)
        );
        let delta = if cached && let Some(previous) = connection.continuation.take() {
            previous.delta(&turn.body)?
        } else {
            None
        };
        let body = delta.as_ref().unwrap_or(&turn.body);
        let frame = websocket::response_create_frame(body).map_err(WsError::Protocol)?;
        lease.request(body, reused, cached, sender.redactor());
        websocket::send_frame(&mut connection.socket, &frame).await?;
        let reason =
            Self::websocket_fold(turn, &mut connection.socket, sender, started, &lease.owner)
                .await?;
        if cached && lease.pooled() {
            let mut reply = sender
                .snapshot()
                .await
                .map_err(|_| WsError::ConsumerClosed)?;
            reply.stop_reason = reason.into();
            connection.continuation = Continuation::new(
                turn.model,
                &turn.request.grammar_tool_input_properties,
                turn.body.take(),
                reply,
            )?;
        }
        check_cancelled(turn.signal, &lease.owner)?;
        lease.release(connection).await;
        Ok(reason)
    }

    async fn websocket_fold(
        turn: &mut WsTurn<'_>,
        socket: &mut websocket::Socket,
        sender: &mut AssistantStreamSender,
        started: &mut bool,
        owner: &CancellationToken,
    ) -> Result<DoneReason, WsError> {
        let model = turn.model;
        let options = turn.options;
        let signal = turn.signal;
        let mut state = ResponsesState::codex(
            model,
            &turn.request.grammar_tool_input_properties,
            options.service_tier,
        );
        let idle_timeout_ms = options.base.timeout_ms.unwrap_or_default();
        loop {
            // Coalesced messages can all be ready in the same outer select poll.
            check_cancelled(signal, owner)?;
            let text =
                websocket::next_message(socket, idle_timeout_ms, &mut turn.remaining).await?;
            let event: Value = crate::json::from_str(&text).map_err(|error| {
                WsError::Protocol(format!("Invalid Codex WebSocket JSON: {error}"))
            })?;
            if event.is_null() {
                return Err(WsError::Protocol(String::from(
                    "Invalid Codex WebSocket JSON: Cannot read properties of null (reading 'type')",
                )));
            }
            on_provider_stream_event(&options.base, &event, model).await;
            check_cancelled(signal, owner)?;
            match map_event(&event) {
                EventMapping::Ignore => {}
                EventMapping::Error { message, code } => {
                    return Err(WsError::Api { code, message });
                }
                EventMapping::InvalidTerminal(message) => {
                    ensure_started(sender, started).await?;
                    return Err(WsError::TypeError(message));
                }
                EventMapping::Pass(event) => {
                    ensure_started(sender, started).await?;
                    state
                        .apply(event, sender)
                        .await
                        .map_err(WsError::from_fold_error)?;
                }
                EventMapping::Terminal { event, end_turn } => {
                    send_end_turn(sender, end_turn).await?;
                    ensure_started(sender, started).await?;
                    state
                        .apply(&event, sender)
                        .await
                        .map_err(WsError::from_fold_error)?;
                    break;
                }
            }
        }
        state.finish_checks().map_err(WsError::Transport)?;
        check_cancelled(signal, owner)?;
        state.finish_turn().map_err(WsError::Transport)
    }
}

async fn abort_before_transport(
    request: &super::CodexRequest,
    ws_headers: Option<&Map<String, Value>>,
    effort: Option<String>,
    sender: &mut AssistantStreamSender,
) -> Result<DoneReason, String> {
    if let Some(ws_headers) = ws_headers {
        bind_headers(ws_headers, sender);
    }
    bind_headers(&request.headers, sender);
    publish_effort(sender, effort).await?;
    Err(String::from(ABORTED))
}

fn check_cancelled(signal: &CancellationToken, owner: &CancellationToken) -> Result<(), WsError> {
    if signal.is_cancelled() {
        Err(WsError::Aborted)
    } else if owner.is_cancelled() {
        Err(WsError::SessionClosed)
    } else {
        Ok(())
    }
}

fn extend_redactor(
    redactor: &mut CredentialRedactor,
    source: &Map<String, Value>,
    headers: &[(&str, Vec<u8>)],
) {
    redactor.extend_confidential_headers(header_pairs(source));
    if headers.iter().any(|(_, bytes)| !bytes.is_ascii()) {
        redactor.extend_confidential_headers(
            headers
                .iter()
                .map(|(name, bytes)| (*name, String::from_utf8_lossy(bytes))),
        );
    }
}

fn bind_unprepared_credentials(
    model: &Model,
    base: &StreamOptions,
    sender: &mut AssistantStreamSender,
) {
    let redactor = sender.redactor_mut();
    if let Some(token) = base
        .api_key
        .as_ref()
        .map(ExposeSecret::expose_secret)
        .filter(|s| !s.is_empty())
    {
        let bearer = format!("Bearer {token}");
        redactor.extend_confidential_headers([("authorization", bearer.as_str())]);
    }
    for source in [model.headers.as_ref(), base.headers.as_ref()]
        .into_iter()
        .flatten()
    {
        let headers = byte_string_headers(source);
        extend_redactor(redactor, source, &headers);
    }
}

/// A server can interpret Fetch `ByteString` headers as Latin-1 or decode them as UTF-8.
fn bind_headers<'a>(
    source: &'a Map<String, Value>,
    sender: &mut AssistantStreamSender,
) -> Vec<(&'a str, Vec<u8>)> {
    let headers = byte_string_headers(source);
    extend_redactor(sender.redactor_mut(), source, &headers);
    headers
}

/// The shared inputs of one WebSocket turn.
struct WsTurn<'a> {
    remaining: usize,
    model: &'a Model,
    options: &'a OpenAiCodexResponsesOptions,
    request: &'a super::CodexRequest,
    ws_headers: &'a Map<String, Value>,
    body: Value,
    signal: &'a CancellationToken,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttemptPhase {
    /// Before the first mapped event on this attempt.
    BeforeStart,
    /// Started on this attempt without opening any assistant output block.
    StartedWithoutBlocks,
    /// At least one assistant output block has been opened on the stream.
    HasBlocks,
}

/// pi's websocket `catch` order.
///
/// Abort rethrows, the connection limit retries once pre-start, non-transport
/// errors rethrow, transport failures append the diagnostic and either
/// rethrow post-start or fall back to SSE.
#[derive(Debug, PartialEq, Eq)]
enum WsRecovery {
    /// Retry a pre-start connection limit on a fresh socket.
    RetryLimit,
    /// Retry a missing history with the full request before any output block starts.
    RetryMissing,
    /// The error is final without a diagnostic.
    Rethrow,
    /// Append the diagnostic, then rethrow post-start or run SSE pre-start.
    Diagnostic,
}

fn ws_recovery(
    error: &WsError,
    phase: AttemptPhase,
    retried_connection_limit: bool,
    retried_missing: bool,
) -> WsRecovery {
    if !retried_missing
        && phase != AttemptPhase::HasBlocks
        && matches!(error, WsError::Api { code: Some(code), .. } if code == "previous_response_not_found")
    {
        return WsRecovery::RetryMissing;
    }
    if phase == AttemptPhase::BeforeStart
        && error.is_connection_limit()
        && !retried_connection_limit
    {
        return WsRecovery::RetryLimit;
    }
    // upstream's rethrow needs `isCodexNonTransportError(error) &&
    // !connectionLimitBeforeStart`: a pre-start connection limit escapes the
    // non-transport class even after the single retry is spent, so it still
    // records the diagnostic and falls back to SSE.
    if error.is_non_transport()
        && (phase != AttemptPhase::BeforeStart || !error.is_connection_limit())
    {
        return WsRecovery::Rethrow;
    }
    WsRecovery::Diagnostic
}

/// Append the transport diagnostic, then decide: post-start failures rethrow
/// with their own message; pre-start failures fall through to the SSE path.
async fn after_transport_diagnostic(
    sender: &mut AssistantStreamSender,
    error: &WsError,
    started: bool,
    turn: &WsTurn<'_>,
) -> Result<(), String> {
    send(
        sender,
        Metadata::Diagnostic(transport_diagnostic(
            error,
            started,
            turn.options.base.transport.unwrap_or_default(),
            turn.request.body.len(),
        )),
    )
    .await?;
    if started {
        return Err(error.message());
    }
    Ok(())
}

/// upstream assigns `output.endTurn` before the terminal event is yielded.
async fn send_end_turn(
    sender: &mut AssistantStreamSender,
    end_turn: Option<bool>,
) -> Result<(), WsError> {
    if let Some(end_turn) = end_turn {
        send(sender, Metadata::EndTurn(end_turn))
            .await
            .map_err(|_| WsError::ConsumerClosed)?;
    }
    Ok(())
}

/// Emit the stream start for the first mapped event, exactly once.
async fn ensure_started(
    sender: &mut AssistantStreamSender,
    started: &mut bool,
) -> Result<(), WsError> {
    if !sender.started() {
        sender.start().await.map_err(|_| WsError::ConsumerClosed)?;
    }
    *started = true;
    Ok(())
}

/// `createAssistantMessageDiagnostic("provider_transport_failure", …)` in
/// pi's key order. `eventsEmitted` is upstream's boolean, not a count.
fn transport_diagnostic(
    error: &WsError,
    started: bool,
    transport: Transport,
    request_bytes: usize,
) -> AssistantMessageDiagnostic {
    let (name, message, code) = error.diagnostic_error();
    let mut details = Map::new();
    details.insert(
        String::from("configuredTransport"),
        Value::from(transport.as_str()),
    );
    if !started {
        details.insert(String::from("fallbackTransport"), Value::from("sse"));
    }
    details.insert(String::from("eventsEmitted"), Value::from(started));
    details.insert(
        String::from("phase"),
        Value::from(if started {
            "after_message_stream_start"
        } else {
            "before_message_stream_start"
        }),
    );
    details.insert(
        String::from("requestBytes"),
        Value::from(request_bytes as f64),
    );
    AssistantMessageDiagnostic {
        kind: String::from("provider_transport_failure"),
        timestamp: wall_ms(),
        error: Some(DiagnosticErrorInfo {
            name: name.map(str::to_owned),
            message,
            stack: None,
            code,
        }),
        details: Some(details),
    }
}

/// The result of one HTTP attempt before the outer `catch` retry decision.
enum Attempt {
    /// A successful streaming response.
    Success(reqwest::Response),
    /// A retryable denial, with an optional server-requested delay.
    Retry(Option<f64>),
}

struct AttemptInput<'a> {
    url: &'a str,
    headers: &'a [(&'a str, Vec<u8>)],
    body: bytes::Bytes,
    timeout: Option<Duration>,
    base: &'a StreamOptions,
    signal: &'a CancellationToken,
    model: &'a Model,
}

async fn send_sse(
    http: &HttpClient,
    input: &AttemptInput<'_>,
    sender: &mut AssistantStreamSender,
) -> Result<reqwest::Response, String> {
    let max_retries = input.base.max_retries.unwrap_or(0);
    let mut attempt = 0;
    loop {
        if input.signal.is_cancelled() {
            return Err(String::from(ABORTED));
        }
        let can_retry = attempt < max_retries;
        let delay = match send_attempt(http, input, sender, can_retry).await {
            Ok(Attempt::Success(response)) => return Ok(response),
            Ok(Attempt::Retry(Some(delay))) => {
                if let Some(message) = validate_retry_delay(delay, input.base.max_retry_delay_ms) {
                    return Err(message);
                }
                delay
            }
            Ok(Attempt::Retry(None)) => backoff_ms(attempt),
            // pi's catch can retry even a non-retryable status after selecting its message.
            Err(message) if can_retry && message != ABORTED && !message.contains("usage limit") => {
                backoff_ms(attempt)
            }
            Err(message) => return Err(message),
        };
        if !sleep(delay, input.signal).await {
            return Err(String::from(ABORTED));
        }
        attempt += 1;
    }
}

async fn send_attempt(
    http: &HttpClient,
    input: &AttemptInput<'_>,
    sender: &mut AssistantStreamSender,
    can_retry: bool,
) -> Result<Attempt, String> {
    let transport = |error| transport_message(error, input.base.timeout_ms);
    let mut response = http
        .send_single(
            input.url,
            &input.body,
            input.headers,
            sender.redactor_mut(),
            input.timeout,
            input.signal,
        )
        .await
        .map_err(transport)?;
    let status = response.status();
    let metadata = fetch_metadata(&response);
    if let Some(hook) = &input.base.on_response {
        cancellable(hook(&metadata, input.model), input.signal).await?;
    }
    if status.is_success() {
        return Ok(Attempt::Success(response));
    }
    let body = http
        .read_error_body(&mut response, input.signal)
        .await
        .map_err(transport)?;
    let body = fetch_text(&body);
    if can_retry && is_retryable_error(status.as_u16(), body) {
        let header = |name: &str| metadata.headers.get(name).and_then(Value::as_str);
        return Ok(Attempt::Retry(codex_retry_after_delay_ms(
            header("retry-after-ms"),
            header("retry-after"),
            now_ms(),
        )));
    }
    // pi wraps the text in a new Response and reads it again for the denial.
    Err(parse_error_response(&response, fetch_text(body), sender))
}

/// Pinned Node strips one BOM in Fetch and one in its UTF-8 decoder.
fn fetch_text(body: &str) -> &str {
    body.strip_prefix("\u{feff}\u{feff}")
        .or_else(|| body.strip_prefix('\u{feff}'))
        .unwrap_or(body)
}

fn header_timeout(timeout_ms: Option<u64>) -> Option<Duration> {
    timeout_ms
        .filter(|timeout| *timeout > 0)
        .map(Duration::from_millis)
}

fn transport_message(error: SendError, timeout_ms: Option<u64>) -> String {
    match error {
        SendError::Timeout { source: None } => format!(
            "Codex SSE response headers timed out after {}ms",
            timeout_ms.unwrap_or_default()
        ),
        SendError::InvalidProxy { .. } => String::from("Invalid proxy URL"),
        SendError::Aborted => String::from(ABORTED),
        other => with_cause_detail(&other),
    }
}

fn backoff_ms(attempt: u32) -> f64 {
    // `u32` exponents beyond i32::MAX would wrap with `cast_signed`; every
    // exponent past 1023 is already infinite in JS, so cap the conversion.
    1000.0 * 2f64.powi(attempt.min(1024).cast_signed())
}

async fn sleep(delay_ms: f64, signal: &CancellationToken) -> bool {
    if signal.is_cancelled() {
        return false;
    }
    tokio::select! {
        biased;
        () = signal.cancelled() => false,
        () = tokio::time::sleep(node_timeout(delay_ms)) => true,
    }
}

fn validate_retry_delay(delay_ms: f64, max_retry_delay_ms: Option<f64>) -> Option<String> {
    let maximum = max_retry_delay_ms.unwrap_or(DEFAULT_MAX_RETRY_DELAY_MS);
    if maximum > 0.0 && delay_ms > maximum {
        let requested = crate::text::js_number_to_string((delay_ms / 1000.0).ceil());
        let maximum = crate::text::js_number_to_string((maximum / 1000.0).ceil());
        return Some(format!(
            "Server requested {requested}s retry delay (max: {maximum}s)"
        ));
    }
    None
}

fn is_retryable_error(status: u16, error_text: &str) -> bool {
    match status {
        429 => !matches(&TERMINAL_RATE_LIMIT, error_text),
        500 | 502 | 503 | 504 => true,
        _ => matches(&RETRYABLE_TEXT, error_text),
    }
}

/// pi's `parseErrorResponse`: a friendly usage-limit message wins over the
/// provider's own message; raw non-JSON text remains the error.
fn parse_error_response(
    response: &reqwest::Response,
    error_text: &str,
    sender: &mut AssistantStreamSender,
) -> String {
    if error_text.is_empty() {
        let reason = response_status_text(response);
        return if reason.is_empty() {
            String::from("Request failed")
        } else {
            reason
        };
    }
    crate::json::from_str::<Value>(error_text)
        .ok()
        .as_ref()
        .and_then(|parsed| parsed.get("error"))
        .filter(|error| crate::json::is_truthy(error))
        .and_then(|error| provider_message(error, response.status().as_u16(), sender))
        .unwrap_or_else(|| error_text.to_owned())
}

fn provider_message(
    error: &Value,
    status: u16,
    sender: &mut AssistantStreamSender,
) -> Option<String> {
    let truthy = |name: &str| {
        error
            .get(name)
            .filter(|value| crate::json::is_truthy(value))
    };
    let usage_limited = match truthy("code").or_else(|| truthy("type")) {
        Some(value) => matches(&USAGE_LIMIT, &crate::json::try_js_string(value).ok()?),
        None => false,
    };
    if !usage_limited && status != 429 {
        return crate::json::try_js_string(truthy("message")?).ok();
    }
    let when = match truthy("resets_at") {
        Some(value) => reset_suffix(reset_seconds(value)?, now_ms()),
        None => String::new(),
    };
    let prefix = "You have hit your ChatGPT usage limit";
    let Some(plan) = truthy("plan_type") else {
        return Some(format!("{prefix}.{when}"));
    };
    // toLowerCase throws on non-strings. Friendly usage limits are final
    // even in pi's catch branch, so only now can we commit classification.
    let mut plan = plan.as_str()?.to_owned();
    let render = |text: &str| format!("{prefix} ({} plan).{when}", text.to_lowercase());
    sender.classify_terminal(&render(&plan));
    sender.redactor().redact_field(&mut plan);
    Some(render(&plan))
}

fn reset_seconds(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        Value::Bool(_) => Some(1.0),
        _ => Some(crate::text::js_number_from_str(
            &crate::json::try_js_string(value).ok()?,
        )),
    }
}

#[expect(
    clippy::suboptimal_flops,
    reason = "upstream multiplies reset seconds before subtracting Date.now; fusing changes rounding"
)]
fn reset_suffix(reset: f64, now_ms: f64) -> String {
    let rounded = ((reset * 1000.0 - now_ms) / 60_000.0).round();
    let minutes = if rounded.is_nan() {
        rounded
    } else {
        rounded.max(0.0)
    };
    format!(
        " Try again in ~{} min.",
        crate::text::js_number_to_string(minutes)
    )
}

enum EventMapping<'a> {
    Ignore,
    /// `CodexApiError`: the rendered message and the event code when present.
    Error {
        message: String,
        code: Option<String>,
    },
    InvalidTerminal(String),
    Pass(&'a Value),
    Terminal {
        event: Value,
        end_turn: Option<bool>,
    },
}

async fn process_events(
    state: &mut ResponsesState<'_>,
    response: reqwest::Response,
    signal: &CancellationToken,
    sender: &mut AssistantStreamSender,
    base: &StreamOptions,
    model: &Model,
) -> Result<(), String> {
    let mut events = bounded_sse(response, "Codex");
    loop {
        let next = tokio::select! {
            biased;
            () = signal.cancelled() => return Err(String::from(ABORTED)),
            next = events.next() => next,
        };
        let Some(next) = next else { break };
        let sse = next?;
        let data = match js_trim(&sse.data) {
            "" | "[DONE]" => continue,
            data => data,
        };
        let event: Value = crate::json::from_str(data)
            .map_err(|error| format!("Invalid Codex SSE JSON: {error}"))?;
        cancellable(on_provider_stream_event(base, &event, model), signal).await?;
        match map_event(&event) {
            EventMapping::Ignore => {}
            EventMapping::Error { message, .. } | EventMapping::InvalidTerminal(message) => {
                return Err(message);
            }
            EventMapping::Pass(event) => state.apply(event, sender).await?,
            EventMapping::Terminal { event, end_turn } => {
                if let Some(end_turn) = end_turn {
                    send(sender, Metadata::EndTurn(end_turn)).await?;
                }
                state.apply(&event, sender).await?;
                break;
            }
        }
    }
    state.finish_checks()
}

/// `mapCodexEvents`: hook ordering lives in the caller; this maps one raw
/// event before the shared Responses fold sees it.
fn map_event(event: &Value) -> EventMapping<'_> {
    let Some(kind) = event
        .get("type")
        .and_then(Value::as_str)
        .filter(|kind| !kind.is_empty())
    else {
        return EventMapping::Ignore;
    };
    if kind == "error" {
        let (code, message) = event_error_parts(event);
        let detail = message
            .filter(|message| !message.is_empty())
            .or_else(|| code.clone().filter(|code| !code.is_empty()))
            .unwrap_or_else(|| crate::json::to_string(event).unwrap_or_default());
        return EventMapping::Error {
            message: format!("Codex error: {detail}"),
            code,
        };
    }
    if kind == "response.failed" {
        let message = event
            .get("response")
            .and_then(|response| response.get("error"))
            .and_then(|error| error.get("message"))
            .and_then(Value::as_str)
            .filter(|message| !message.is_empty())
            .unwrap_or("Codex response failed");
        let code = event
            .get("response")
            .and_then(|response| response.get("error"))
            .and_then(|error| error.get("code"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        return EventMapping::Error {
            message: String::from(message),
            code,
        };
    }
    if !matches!(
        kind,
        "response.done" | "response.completed" | "response.incomplete"
    ) {
        return EventMapping::Pass(event);
    }
    // pi starts the stream before reading the terminal response's output.
    let missing = |value: &str| {
        EventMapping::InvalidTerminal(format!(
            "Cannot read properties of {value} (reading 'output')"
        ))
    };
    let end_turn = match event.get("response") {
        None => return missing("undefined"),
        Some(Value::Null) => return missing("null"),
        Some(raw) => raw.get("end_turn").and_then(Value::as_bool),
    };
    let mut mapped = event.clone();
    if let Some(object) = mapped.as_object_mut() {
        object.insert("type".into(), Value::from("response.completed"));
        if let Some(response) = object.get_mut("response").and_then(Value::as_object_mut) {
            let valid = response
                .get("status")
                .and_then(Value::as_str)
                .is_some_and(|status| {
                    matches!(
                        status,
                        "completed"
                            | "incomplete"
                            | "failed"
                            | "cancelled"
                            | "queued"
                            | "in_progress"
                    )
                });
            if !valid {
                response.shift_remove("status");
            }
        }
    }
    EventMapping::Terminal {
        event: mapped,
        end_turn,
    }
}

fn event_error_parts(event: &Value) -> (Option<String>, Option<String>) {
    let nested = event.get("error").and_then(Value::as_object);
    let pick = |field: &str| {
        event
            .get(field)
            .and_then(Value::as_str)
            .or_else(|| {
                nested
                    .and_then(|error| error.get(field))
                    .and_then(Value::as_str)
            })
            .map(str::to_owned)
    };
    (pick("code"), pick("message"))
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{backoff_ms, is_retryable_error as retryable, node_timeout, validate_retry_delay};
    use crate::http::retry::codex_retry_after_delay_ms;

    #[test]
    fn zero_retry_delay_cap_disables_the_cap() {
        assert_eq!(validate_retry_delay(120_000.0, Some(0.0)), None);
        assert!(validate_retry_delay(61_000.0, None).is_some());
        assert!(validate_retry_delay(2_000.0, Some(1.0)).is_some());
    }

    #[test]
    fn retry_after_uses_number_conversion_and_clamps_negative_delays() {
        assert_eq!(codex_retry_after_delay_ms(None, Some("NaN"), 0.0), None);
        assert_eq!(
            codex_retry_after_delay_ms(None, Some("Infinity"), 0.0),
            None
        );
        assert_eq!(
            codex_retry_after_delay_ms(None, Some("1.5"), 0.0),
            Some(1500.0)
        );
        assert_eq!(
            codex_retry_after_delay_ms(None, Some("0x3d"), 0.0),
            Some(61_000.0)
        );
        assert_eq!(codex_retry_after_delay_ms(None, Some("-1"), 0.0), Some(0.0));
        assert_eq!(
            codex_retry_after_delay_ms(None, Some("1e308"), 0.0),
            Some(f64::INFINITY)
        );
        assert_eq!(codex_retry_after_delay_ms(None, Some(""), 0.0), None);
    }

    #[test]
    fn retry_after_dates_are_bounded_and_iso_is_not_numeric() {
        assert_eq!(
            codex_retry_after_delay_ms(
                None,
                Some("Sun, 06 Nov 9223372036854775807 08:49:37 GMT"),
                0.0
            ),
            None
        );
        assert_eq!(
            codex_retry_after_delay_ms(None, Some("2099-01-01T00:00:00Z"), 0.0),
            Some(4_070_908_800_000.0)
        );
    }

    #[test]
    fn empty_retry_after_ms_is_a_numeric_zero_that_wins() {
        assert_eq!(
            codex_retry_after_delay_ms(Some(""), Some("61"), 0.0),
            Some(0.0)
        );
        assert_eq!(
            codex_retry_after_delay_ms(Some("not-a-number"), Some("0"), 0.0),
            Some(0.0)
        );
    }

    #[test]
    fn node_timeout_clamps_overflow_like_the_pinned_runtime() {
        assert_eq!(node_timeout(f64::INFINITY), Duration::from_millis(1));
        assert_eq!(node_timeout(2_147_483_648.0), Duration::from_millis(1));
        assert_eq!(node_timeout(0.0), Duration::from_millis(1));
        assert_eq!(node_timeout(0.5), Duration::from_millis(1));
        assert_eq!(node_timeout(-1.0), Duration::from_millis(1));
        assert_eq!(node_timeout(1.5), Duration::from_micros(1500));
        assert_eq!(node_timeout(250.0), Duration::from_millis(250));
    }

    #[test]
    fn backoff_exponents_do_not_wrap() {
        assert_eq!(backoff_ms(0), 1000.0);
        assert_eq!(backoff_ms(2), 4000.0);
        assert!(backoff_ms(1024).is_infinite());
        assert!(backoff_ms(u32::MAX).is_infinite());
    }

    #[test]
    fn usage_limit_numeric_string_reset_keeps_pi_suffix() {
        let error = serde_json::json!({
            "code": "usage_limit_reached",
            "resets_at": "1"
        });
        let mut sender = super::AssistantStreamSender::new(tokio::sync::mpsc::channel(1).0);
        let message = super::provider_message(&error, 429, &mut sender).unwrap();
        assert!(
            message.ends_with("Try again in ~0 min."),
            "numeric string reset lost its suffix: {message}"
        );
        assert_eq!(super::reset_suffix(90.0, 0.0), " Try again in ~2 min.");
        assert_eq!(super::reset_suffix(1.0, 2_000.0), " Try again in ~0 min.");
    }

    #[test]
    fn retry_classification_matches_pi() {
        assert!(!retryable(429, "quota exceeded"));
        assert!(retryable(429, "try again"));
        assert!(retryable(500, ""));
        assert!(retryable(502, ""));
        assert!(retryable(503, ""));
        assert!(retryable(504, ""));
        assert!(!retryable(501, ""));
        assert!(retryable(400, "Service Unavailable"));
        assert!(!retryable(400, "bad input"));
    }

    #[test]
    fn ws_recovery_blocks_retries_after_output_starts() {
        use super::{AttemptPhase, WsError, WsRecovery, ws_recovery};

        let missing = || WsError::Api {
            code: Some(String::from("previous_response_not_found")),
            message: String::from("missing"),
        };
        let limit = || WsError::Api {
            code: Some(String::from("websocket_connection_limit_reached")),
            message: String::from("limit"),
        };
        let api = || WsError::Api {
            code: Some(String::from("server_error")),
            message: String::from("boom"),
        };
        let protocol = || WsError::Protocol(String::from("bad json"));
        let transport = || WsError::Transport(String::from("lost"));

        assert_eq!(
            ws_recovery(&missing(), AttemptPhase::BeforeStart, false, false),
            WsRecovery::RetryMissing
        );
        assert_eq!(
            ws_recovery(&missing(), AttemptPhase::StartedWithoutBlocks, false, false),
            WsRecovery::RetryMissing
        );
        assert_eq!(
            ws_recovery(&missing(), AttemptPhase::HasBlocks, false, false),
            WsRecovery::Rethrow
        );
        assert_eq!(
            ws_recovery(&missing(), AttemptPhase::BeforeStart, false, true),
            WsRecovery::Rethrow
        );

        assert_eq!(
            ws_recovery(&limit(), AttemptPhase::BeforeStart, false, false),
            WsRecovery::RetryLimit
        );
        assert_eq!(
            ws_recovery(&limit(), AttemptPhase::BeforeStart, true, false),
            WsRecovery::Diagnostic
        );
        assert_eq!(
            ws_recovery(&limit(), AttemptPhase::StartedWithoutBlocks, false, false),
            WsRecovery::Rethrow
        );
        assert_eq!(
            ws_recovery(&limit(), AttemptPhase::HasBlocks, false, false),
            WsRecovery::Rethrow
        );

        for phase in [
            AttemptPhase::BeforeStart,
            AttemptPhase::StartedWithoutBlocks,
            AttemptPhase::HasBlocks,
        ] {
            assert_eq!(
                ws_recovery(&api(), phase, false, false),
                WsRecovery::Rethrow
            );
            assert_eq!(
                ws_recovery(&protocol(), phase, false, false),
                WsRecovery::Rethrow
            );
            assert_eq!(
                ws_recovery(&transport(), phase, false, false),
                WsRecovery::Diagnostic
            );
        }
    }
}
