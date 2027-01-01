// Ported from earendil-works/pi packages/ai/src/api/openai-codex-responses.ts (MIT).
//! Codex Responses WebSocket transport.
//!
//! The shared HTTP/1.1 pool owns the upgrade. Only use tungstenite's handshake
//! helpers: its framing layer logs payloads and close reasons before redaction.
//! `tokio-websockets` takes over the upgraded connection without logging frames.

use std::collections::BTreeMap;
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;

use futures::{FutureExt, SinkExt, StreamExt};
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio_tungstenite::tungstenite::handshake::client::generate_key;
use tokio_tungstenite::tungstenite::handshake::derive_accept_key;
use tokio_util::sync::CancellationToken;
use tokio_websockets::{
    ClientBuilder, CloseCode, Error as FrameError, Limits, Message, WebSocketStream,
};

mod inbound;

use inbound::Inbound;

use super::{
    ABORTED, OPENAI_TOOL_CALL_PROVIDERS, OpenAiResponsesCompat, conversion, node_timeout,
    prepare_responses_prompt,
};
use crate::api::stream_support::response_too_large;
use crate::auth::redact::CredentialRedactor;
use crate::http::client::{HttpClient, SendError};
use crate::http::error_body::with_cause_detail;
use crate::http::sse::MAX_SSE_EVENT_BYTES;
use crate::transcript::normalize_context;
use crate::types::context::Context;
use crate::types::diagnostic::DiagnosticCode;
use crate::types::message::{AssistantMessage, Message as TranscriptMessage};
use crate::types::model::Model;

/// pi's default `websocketConnectTimeoutMs`.
pub(crate) const DEFAULT_WEBSOCKET_CONNECT_TIMEOUT_MS: u64 = 15_000;
/// `OPENAI_BETA_RESPONSES_WEBSOCKETS`.
pub(crate) const OPENAI_BETA_RESPONSES_WEBSOCKETS: &str = "responses_websockets=2026-02-06";
/// Close code the browser reports for a connection lost without a close frame.
const ABNORMAL_CLOSE: u16 = 1006;
/// One budget for the entire idle interval, including the handoff probe.
const MAX_IDLE_CONTROL_FRAMES: usize = 32;

pub(crate) type Socket = WebSocketStream<Inbound<reqwest::Upgraded>>;

pub(super) struct Connection {
    pub socket: Socket,
    pub opened: tokio::time::Instant,
    pub url: String,
    // A reused server can echo the original handshake, even after token rotation.
    pub handshake: CredentialRedactor,
    pub continuation: Option<Continuation>,
}

/// Pending permits only an empty socket or a keepalive split across reads.
/// Handoff uses the same probe to drain frames that raced the idle task.
pub(super) fn poll_idle<T: AsyncRead + AsyncWrite + Unpin>(
    socket: &mut WebSocketStream<Inbound<T>>,
    controls: &mut usize,
    cx: &mut TaskContext<'_>,
) -> Poll<()> {
    loop {
        match socket.poll_next_unpin(cx) {
            Poll::Pending if socket.get_ref().idle_safe() => break,
            Poll::Ready(Some(Ok(message))) if message.is_ping() || message.is_pong() => {
                *controls += 1;
                if *controls > MAX_IDLE_CONTROL_FRAMES {
                    return Poll::Ready(());
                }
            }
            _ => return Poll::Ready(()),
        }
    }
    // A blocked automatic Pong retains its write waker and stays queued
    // ahead of any subsequent request. Only a failed flush poisons it.
    match socket.poll_flush_unpin(cx) {
        Poll::Ready(Err(_)) => Poll::Ready(()),
        Poll::Ready(Ok(())) | Poll::Pending => Poll::Pending,
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        close(&mut self.socket, "done");
    }
}

pub(super) struct Continuation {
    full: Value,
    id: String,
    items: Vec<Value>,
}

impl Continuation {
    pub(super) fn new(
        model: &Model,
        grammar: &BTreeMap<String, String>,
        full: Value,
        mut reply: AssistantMessage,
    ) -> Result<Option<Self>, WsError> {
        let Some(id) = reply
            .response_id
            .take()
            .filter(|id| !id.is_empty() && !id.contains("<redacted>"))
        else {
            return Ok(None);
        };
        let context = normalize_context(&Context {
            messages: vec![TranscriptMessage::Assistant(Box::new(reply))],
            ..Context::default()
        });
        let compat = OpenAiResponsesCompat::with_strict_default(model, true);
        let mut items = prepare_responses_prompt(
            model,
            &context,
            &OPENAI_TOOL_CALL_PROVIDERS,
            &conversion(&compat, grammar, None),
        )
        .map_err(WsError::Protocol)?
        .input;
        items.retain(|item| {
            !matches!(
                item.get("type").and_then(Value::as_str),
                Some("function_call_output" | "custom_tool_call_output")
            )
        });
        Ok(Some(Self { full, id, items }))
    }

    /// Compare serialized objects rather than Value equality: the order of
    /// non-index keys matters, while JS-equivalent numbers compare equal.
    pub(super) fn delta(self, body: &Value) -> Result<Option<Value>, WsError> {
        let (Value::Object(mut old), Value::Object(next)) = (self.full, body) else {
            return Ok(None);
        };
        if !same_json(&settings(&old), &settings(next))? {
            return Ok(None);
        }
        let mut baseline = match old.shift_remove("input") {
            Some(Value::Array(items)) => items,
            None | Some(Value::Null) => Vec::new(),
            _ => return Ok(None),
        };
        let input = match next.get("input") {
            Some(Value::Array(items)) => items.as_slice(),
            None | Some(Value::Null) => &[],
            _ => return Ok(None),
        };
        baseline.extend(self.items);
        let Some((prefix, remaining)) = input.split_at_checked(baseline.len()) else {
            return Ok(None);
        };
        if !same_json(prefix, &baseline)? {
            return Ok(None);
        }
        let mut next: serde_json::Map<_, _> = next
            .iter()
            .map(|(key, value)| {
                let value = if key == "input" {
                    Value::Null
                } else {
                    value.clone()
                };
                (key.clone(), value)
            })
            .collect();
        next.insert("previous_response_id".into(), Value::String(self.id));
        next.insert("input".into(), Value::Array(remaining.to_vec()));
        Ok(Some(Value::Object(next)))
    }
}

fn settings(body: &serde_json::Map<String, Value>) -> serde_json::Map<String, Value> {
    body.iter()
        .filter(|(key, _)| {
            !matches!(
                key.as_str(),
                "input" | "previous_response_id" | "max_output_tokens"
            )
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn same_json<T: serde::Serialize + ?Sized>(left: &T, right: &T) -> Result<bool, WsError> {
    let encode =
        |value: &T| crate::json::to_vec(value).map_err(|e| WsError::Protocol(e.to_string()));
    Ok(encode(left)? == encode(right)?)
}

/// pi's `WebSocketCloseError` payload.
pub(super) struct Closed {
    /// The close status code.
    pub code: u16,
    /// The close reason, empty when absent.
    pub reason: String,
}

/// The failure of one WebSocket turn, classified for pi's catch order:
/// transport failures can fall back before the first mapped event; API and
/// protocol errors never switch transport.
pub(super) enum WsError {
    /// `WebSocketCloseError` — the connection closed or was lost.
    TransportClose(Box<Closed>),
    /// Any other transport failure: connect, timeout, send or a fold
    /// error that upstream throws as a plain `Error`.
    Transport(String),
    /// `CodexApiError` — a provider `error` or `response.failed` event.
    Api {
        /// The event error code, when present.
        code: Option<String>,
        /// The rendered error text.
        message: String,
    },
    /// A terminal event whose response cannot be read by the fold.
    TypeError(String),
    /// Invalid framing or JSON; no retry on another transport.
    Protocol(String),
    /// The stream consumer dropped the channel; never a transport failure.
    ConsumerClosed,
    /// The session was closed before this owner committed its turn.
    SessionClosed,
    /// The cancellation token fired.
    Aborted,
}

impl WsError {
    /// The model-facing error text.
    pub(crate) fn message(&self) -> String {
        match self {
            Self::TransportClose(closed) => close_message(closed),
            Self::Transport(message)
            | Self::TypeError(message)
            | Self::Protocol(message)
            | Self::Api { message, .. } => message.clone(),
            Self::ConsumerClosed => crate::api::stream_support::closed(),
            Self::SessionClosed => String::from("WebSocket session closed"),
            Self::Aborted => String::from(ABORTED),
        }
    }

    /// Fold errors are upstream's plain `Error`s except the channel-closed
    /// sentinel, which keeps its non-transport class.
    pub(crate) fn from_fold_error(error: String) -> Self {
        if error == crate::api::stream_support::closed() {
            Self::ConsumerClosed
        } else {
            Self::Transport(error)
        }
    }

    /// `extractDiagnosticError`'s `name`/`message`/`code` triple.
    pub(crate) fn diagnostic_error(
        &self,
    ) -> (Option<&'static str>, String, Option<DiagnosticCode>) {
        match self {
            Self::TransportClose(closed) => (
                Some("WebSocketCloseError"),
                close_message(closed),
                Some(DiagnosticCode::Number(f64::from(closed.code))),
            ),
            Self::Transport(message) => (Some("Error"), message.clone(), None),
            Self::TypeError(message) => (Some("TypeError"), message.clone(), None),
            Self::Api { code, message } => (
                Some("CodexApiError"),
                message.clone(),
                code.clone().map(DiagnosticCode::Text),
            ),
            Self::Protocol(message) => (Some("CodexProtocolError"), message.clone(), None),
            Self::ConsumerClosed | Self::SessionClosed | Self::Aborted => {
                (Some("Error"), self.message(), None)
            }
        }
    }

    /// pi's `isCodexNonTransportError`.
    ///
    /// API and protocol errors never switch transport. Abort is checked
    /// separately upstream of the classification, and a closed consumer can
    /// never be recovered by another transport.
    pub(crate) const fn is_non_transport(&self) -> bool {
        matches!(
            self,
            Self::Api { .. } | Self::Protocol(_) | Self::ConsumerClosed | Self::SessionClosed
        )
    }

    /// `websocket_connection_limit_reached`, retryable once on a fresh
    /// connection before the first mapped event.
    pub(crate) fn is_connection_limit(&self) -> bool {
        matches!(
            self,
            Self::Api { code: Some(code), .. } if code == "websocket_connection_limit_reached"
        )
    }
}

/// pi's `WebSocket closed{ code}{ reason}` rendering: a bare 1009 gains the
/// `message too big` reason; the whole text is trimmed.
fn close_message(closed: &Closed) -> String {
    let mut message = format!("WebSocket closed {}", closed.code);
    if !closed.reason.is_empty() {
        message.push(' ');
        message.push_str(&closed.reason);
    } else if closed.code == 1009 {
        message.push_str(" message too big");
    }
    message.truncate(crate::text::js_trim_end(&message).len());
    message
}

/// The upgrade request headers beyond the base Codex headers. Server-sent
/// duplicates collapse to the last write through `HeaderMap::insert`, so
/// these mechanics always win over caller headers.
fn upgrade_headers(key: &str) -> [(&'static str, String); 4] {
    [
        ("connection", String::from("upgrade")),
        ("upgrade", String::from("websocket")),
        ("sec-websocket-version", String::from("13")),
        ("sec-websocket-key", key.to_owned()),
    ]
}

/// Zero disables a WebSocket timer. Any delay that does not fit in u32 is
/// already outside Node's signed timer range.
fn websocket_timeout(ms: u64) -> Option<Duration> {
    (ms != 0).then(|| node_timeout(f64::from(u32::try_from(ms).unwrap_or(u32::MAX))))
}

/// Connect one WebSocket through the shared HTTP pool.
///
/// GET upgrade without redirects, validated 101, client framing over the
/// pooled TLS/proxy connection. An explicit zero disables the connect timer.
///
/// # Errors
/// [`WsError::Transport`] for handshake, timeout and validation failures and
/// [`WsError::Aborted`] on cancellation.
pub(crate) async fn connect(
    http: &HttpClient,
    url: &str,
    headers: &[(&str, Vec<u8>)],
    redactor: &mut CredentialRedactor,
    signal: &CancellationToken,
    connect_timeout_ms: Option<u64>,
) -> Result<Socket, WsError> {
    let key = generate_key();
    let handshake = handshake(http, url, headers, redactor, signal, &key);
    let timeout_ms = connect_timeout_ms.unwrap_or(DEFAULT_WEBSOCKET_CONNECT_TIMEOUT_MS);
    let Some(limit) = websocket_timeout(timeout_ms) else {
        return handshake.await;
    };
    tokio::time::timeout(limit, handshake).await.map_err(|_| {
        WsError::Transport(format!("WebSocket connect timeout after {timeout_ms}ms"))
    })?
}

async fn handshake(
    http: &HttpClient,
    url: &str,
    headers: &[(&str, Vec<u8>)],
    redactor: &mut CredentialRedactor,
    signal: &CancellationToken,
    key: &str,
) -> Result<Socket, WsError> {
    let mechanics = upgrade_headers(key);
    let all: Vec<_> = headers
        .iter()
        .map(|(name, value)| (*name, value.as_slice()))
        .chain(
            mechanics
                .iter()
                .map(|(name, value)| (*name, value.as_bytes())),
        )
        .collect();
    // RFC 6455 uses exactly this HTTP endpoint for ws and HTTPS for wss.
    let response = http
        .upgrade_get(url, &all, redactor, signal)
        .await
        .map_err(map_send_error)?;
    validate_upgrade(&response, key)?;
    let upgraded = response
        .upgrade()
        .await
        .map_err(|error| WsError::Transport(format!("HTTP request failed: {error}")))?;
    // The decoder applies this to frame headers and reassembled messages.
    Ok(ClientBuilder::new()
        .limits(Limits::default().max_payload_len(Some(MAX_SSE_EVENT_BYTES)))
        .take_over(Inbound::new(upgraded)))
}

fn map_send_error(error: SendError) -> WsError {
    match error {
        SendError::Aborted => WsError::Aborted,
        other => WsError::Transport(with_cause_detail(&other)),
    }
}

/// The RFC 6455 server handshake acceptance. A rejection body is never read:
/// pi's runtime exposes only the status, and the body could echo credentials.
fn validate_upgrade(response: &reqwest::Response, key: &str) -> Result<(), WsError> {
    let status = response.status().as_u16();
    if status != 101 {
        return Err(WsError::Transport(format!(
            "Unexpected server response: {status}"
        )));
    }
    let headers = response.headers();
    let upgrade = headers
        .get(reqwest::header::UPGRADE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    if !upgrade.trim().eq_ignore_ascii_case("websocket") {
        return Err(WsError::Transport(String::from(
            "WebSocket upgrade missing a websocket Upgrade header",
        )));
    }
    let connection = headers
        .get_all(reqwest::header::CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .collect::<Vec<_>>()
        .join(",");
    if !connection
        .split(',')
        .any(|token| token.trim().eq_ignore_ascii_case("upgrade"))
    {
        return Err(WsError::Transport(String::from(
            "WebSocket upgrade missing an upgrade Connection token",
        )));
    }
    let accept = headers
        .get("sec-websocket-accept")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    if accept != derive_accept_key(key.as_bytes()) {
        return Err(WsError::Transport(String::from(
            "WebSocket upgrade Sec-WebSocket-Accept mismatch",
        )));
    }
    Ok(())
}

/// Queue the request like pi's synchronous `socket.send`. The first idle
/// deadline includes flushing it if the server stops reading.
pub(super) async fn send_frame(socket: &mut Socket, frame: &[u8]) -> Result<(), WsError> {
    socket
        .feed(Message::text(frame.to_vec()))
        .await
        .map_err(|error| WsError::Transport(error.to_string()))
}

/// Only a nonempty data message wakes pi's parser. Pings, pongs and empty
/// messages must not extend the idle deadline.
pub(super) async fn next_message(
    socket: &mut Socket,
    idle_timeout_ms: u64,
    remaining: &mut usize,
) -> Result<String, WsError> {
    let read = read_message(socket, remaining);
    let Some(limit) = websocket_timeout(idle_timeout_ms) else {
        return read.await;
    };
    tokio::time::timeout(limit, read).await.unwrap_or_else(|_| {
        close(socket, "idle_timeout");
        Err(WsError::Transport(format!(
            "WebSocket idle timeout after {idle_timeout_ms}ms"
        )))
    })
}

async fn read_message(socket: &mut Socket, remaining: &mut usize) -> Result<String, WsError> {
    loop {
        // Apply backpressure to auto-pongs as well as the initial request.
        socket
            .flush()
            .await
            .map_err(|error| WsError::Transport(error.to_string()))?;
        let message = match socket.next().await {
            Some(Ok(message)) => message,
            None | Some(Err(FrameError::Io(_))) => {
                return Err(WsError::TransportClose(Box::new(Closed {
                    code: ABNORMAL_CLOSE,
                    reason: String::new(),
                })));
            }
            Some(Err(error)) => return Err(WsError::Protocol(error.to_string())),
        };
        if let Some((code, reason)) = message.as_close() {
            // The decoder queues the close acknowledgement with the status only.
            drop(socket.flush().now_or_never());
            return Err(WsError::TransportClose(Box::new(Closed {
                code: code.into(),
                reason: reason.to_owned(),
            })));
        }
        if message.is_ping() || message.is_pong() {
            continue;
        }
        // Charge original bytes before BOM removal, decoding, hooks or folding.
        let bytes: &[u8] = message.as_payload();
        *remaining = remaining
            .checked_sub(bytes.len())
            .ok_or_else(|| WsError::Protocol(response_too_large("Codex")))?;
        let bytes = if message.is_binary() {
            bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes)
        } else {
            bytes
        };
        if !bytes.is_empty() {
            return Ok(String::from_utf8_lossy(bytes).into_owned());
        }
    }
}

/// Best-effort close: a peer that stopped reading must not block cancellation
/// or delivery of the terminal event. Dropping the socket releases the IO.
pub(super) fn close(socket: &mut Socket, reason: &str) {
    let frame = Message::close(Some(CloseCode::NORMAL_CLOSURE), reason);
    drop(socket.send(frame).now_or_never());
}

/// pi's frame text: `JSON.stringify({ type: "response.create", ...body })`.
///
/// Object spread keeps the `type` key first and lets a body key of the same
/// name replace its value; arrays spread by index, strings by UTF-16 code
/// unit, and every other value contributes no properties.
pub(crate) fn response_create_frame(body: &Value) -> Result<Vec<u8>, String> {
    const KIND: &str = "response.create";
    let mut frame = serde_json::Map::new();
    frame.insert(String::from("type"), Value::from(KIND));
    match body {
        Value::Object(map) => {
            for (key, value) in map {
                frame.insert(key.clone(), value.clone());
            }
        }
        Value::Array(items) => {
            for (index, value) in items.iter().enumerate() {
                frame.insert(index.to_string(), value.clone());
            }
        }
        Value::String(text) => {
            return crate::json::with_string_spread("type", KIND, text)
                .map_err(|error| error.to_string());
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
    crate::json::to_vec(&Value::Object(frame)).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use futures::executor::block_on;
    use futures::{FutureExt, StreamExt};
    use serde_json::json;
    use tokio::io::AsyncWriteExt;
    use tokio_tungstenite::tungstenite::{Message, protocol::Role};
    use tokio_websockets::ClientBuilder;

    use super::{
        Closed, Inbound, TaskContext, WsError, close_message, poll_idle, response_create_frame,
    };

    #[test]
    fn idle_keepalives_survive_every_tcp_split() {
        for (opcode, len) in [(0x89, 1u8), (0x89, 125), (0x8a, 125), (0x89, 0), (0x8a, 0)] {
            let data = vec![42; usize::from(len)];
            let mut frame = vec![opcode, len];
            frame.extend_from_slice(&data);
            for split in (1..frame.len()).rev() {
                let (client, server) = tokio::io::duplex(512);
                let mut socket = ClientBuilder::new().take_over(Inbound::new(client));
                let mut peer = block_on(tokio_tungstenite::WebSocketStream::from_raw_socket(
                    server,
                    Role::Server,
                    None,
                ));
                let mut controls = 0;
                let cx = &mut TaskContext::from_waker(std::task::Waker::noop());
                let (head, tail) = frame.split_at(split);
                block_on(peer.get_mut().write_all(head)).unwrap();
                assert!(
                    poll_idle(&mut socket, &mut controls, cx).is_pending(),
                    "evicted at byte {split}"
                );
                block_on(peer.get_mut().write_all(tail)).unwrap();
                assert!(
                    poll_idle(&mut socket, &mut controls, cx).is_pending(),
                    "not reusable after control"
                );
                assert_eq!(controls, 1);
                let reply = peer.next().now_or_never();
                assert!(match reply {
                    Some(Some(Ok(Message::Pong(payload)))) => opcode == 0x89 && payload == data,
                    None => opcode == 0x8a,
                    _ => false,
                });
            }
        }
    }

    #[tokio::test]
    async fn idle_pong_resumes_after_a_partial_write() {
        // Enough space for the Ping but not the masked Pong.
        let (client, server) = tokio::io::duplex(4);
        let mut socket = ClientBuilder::new().take_over(Inbound::new(client));
        let mut peer =
            tokio_tungstenite::WebSocketStream::from_raw_socket(server, Role::Server, None).await;
        peer.get_mut().write_all(&[0x89, 1, 42]).await.unwrap();
        let mut controls = 0;
        let cx = &mut TaskContext::from_waker(std::task::Waker::noop());
        assert!(poll_idle(&mut socket, &mut controls, cx).is_pending());
        assert!(peer.next().now_or_never().is_none());
        assert!(poll_idle(&mut socket, &mut controls, cx).is_pending());
        assert!(
            matches!(peer.next().now_or_never(), Some(Some(Ok(Message::Pong(data)))) if data.as_ref() == [42])
        );
        assert_eq!(controls, 1);
    }

    #[test]
    fn idle_stream_rejects_eof() {
        let (client, server) = tokio::io::duplex(1);
        let mut socket = ClientBuilder::new().take_over(Inbound::new(client));
        let cx = &mut TaskContext::from_waker(std::task::Waker::noop());
        assert!(poll_idle(&mut socket, &mut 0, cx).is_pending());
        drop(server);
        assert!(poll_idle(&mut socket, &mut 0, cx).is_ready());
    }

    fn frame_text(body: &serde_json::Value) -> String {
        let frame = response_create_frame(body).unwrap();
        String::from_utf8(frame).unwrap()
    }

    #[test]
    fn frame_spreads_like_javascript() {
        // `type` stays first and a body key of the same name replaces its
        // value in place.
        assert_eq!(
            frame_text(&json!({"model": "m", "type": "x"})),
            "{\"type\":\"x\",\"model\":\"m\"}"
        );
        assert_eq!(
            frame_text(&json!({"model": "m"})),
            "{\"type\":\"response.create\",\"model\":\"m\"}"
        );
        // Arrays spread by index and JavaScript orders integer-like keys
        // first; scalars contribute nothing.
        assert_eq!(
            frame_text(&json!(["a", 1])),
            "{\"0\":\"a\",\"1\":1,\"type\":\"response.create\"}"
        );
        assert_eq!(frame_text(&json!(null)), "{\"type\":\"response.create\"}");
    }

    #[test]
    fn close_message_matches_upstream() {
        let bare = Closed {
            code: 1009,
            reason: String::new(),
        };
        assert_eq!(
            close_message(&bare),
            "WebSocket closed 1009 message too big"
        );
        let reasoned = Closed {
            code: 1011,
            reason: String::from("upstream broken"),
        };
        assert_eq!(
            close_message(&reasoned),
            "WebSocket closed 1011 upstream broken"
        );
        let plain = Closed {
            code: 1006,
            reason: String::new(),
        };
        assert_eq!(close_message(&plain), "WebSocket closed 1006");
    }

    #[test]
    fn error_classification_matches_the_catch_order() {
        let limit = WsError::Api {
            code: Some(String::from("websocket_connection_limit_reached")),
            message: String::from("x"),
        };
        assert!(limit.is_connection_limit());
        assert!(limit.is_non_transport());
        let protocol = WsError::Protocol(String::from("Invalid Codex WebSocket JSON: x"));
        assert!(protocol.is_non_transport());
        assert!(!protocol.is_connection_limit());
        let transport = WsError::TransportClose(Box::new(Closed {
            code: 1006,
            reason: String::new(),
        }));
        assert!(!transport.is_non_transport());
        assert!(!transport.is_connection_limit());
        assert_eq!(transport.message(), "WebSocket closed 1006");
        assert_eq!(WsError::Aborted.message(), "Request was aborted");
    }
}
