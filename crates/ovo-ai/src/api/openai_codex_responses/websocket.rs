//! Codex Responses WebSocket transport.
//!
//! The HTTP/1.1 upgrade handshake runs over the shared client pool, RFC 6455
//! framing through `tokio-tungstenite`, with connect and idle timeouts and
//! the typed failure taxonomy the transport fallback decision needs.

use std::time::Duration;

use futures::{SinkExt, StreamExt};
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::error::ProtocolError;
use tokio_tungstenite::tungstenite::handshake::client::generate_key;
use tokio_tungstenite::tungstenite::handshake::derive_accept_key;
use tokio_tungstenite::tungstenite::protocol::{Role, WebSocketConfig};
use tokio_tungstenite::tungstenite::{Error as FrameError, Message, Utf8Bytes};
use tokio_util::sync::CancellationToken;

use super::ABORTED;
use crate::auth::redact::CredentialRedactor;
use crate::http::client::{HttpClient, SendError};
use crate::http::error_body::with_cause_detail;
use crate::http::sse::MAX_SSE_EVENT_BYTES;

/// pi's default `websocketConnectTimeoutMs`.
pub(crate) const DEFAULT_WEBSOCKET_CONNECT_TIMEOUT_MS: u64 = 15_000;
/// `OPENAI_BETA_RESPONSES_WEBSOCKETS`.
pub(crate) const OPENAI_BETA_RESPONSES_WEBSOCKETS: &str = "responses_websockets=2026-02-06";
/// Close code the browser reports for a connection lost without a close frame.
const ABNORMAL_CLOSE: u16 = 1006;

/// The shared incoming budget: one frame or one reassembled message may not
/// exceed the SSE event cap. Upstream does not limit message size.
fn websocket_config() -> WebSocketConfig {
    let mut config = WebSocketConfig::default();
    config.max_message_size = Some(MAX_SSE_EVENT_BYTES);
    config.max_frame_size = Some(MAX_SSE_EVENT_BYTES);
    config
}

pub(crate) type Socket = WebSocketStream<reqwest::Upgraded>;

/// pi's `WebSocketCloseError` payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Closed {
    /// The close status code.
    pub code: u16,
    /// The close reason, empty when absent.
    pub reason: String,
}

/// The failure of one WebSocket turn, classified for pi's catch order:
/// transport failures can fall back before the first mapped event; API and
/// protocol errors never switch transport.
#[derive(Debug)]
pub(crate) enum WsError {
    /// `WebSocketCloseError` — the connection closed or was lost.
    TransportClose(Box<Closed>),
    /// Any other transport failure: connect, timeout, framing or a fold
    /// error that upstream throws as a plain `Error`.
    Transport(String),
    /// `CodexApiError` — a provider `error` or `response.failed` event.
    Api {
        /// The event error code, when present.
        code: Option<String>,
        /// The rendered error text.
        message: String,
    },
    /// `CodexProtocolError` — a message that is not valid JSON.
    Protocol(String),
    /// The stream consumer dropped the channel; never a transport failure.
    ConsumerClosed,
    /// The cancellation token fired.
    Aborted,
}

impl WsError {
    /// The model-facing error text.
    pub(crate) fn message(&self) -> String {
        match self {
            Self::TransportClose(closed) => close_message(closed),
            Self::Transport(message) | Self::Protocol(message) | Self::Api { message, .. } => {
                message.clone()
            }
            Self::ConsumerClosed => crate::api::stream_support::closed(),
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
            Self::Api { code, message } => (
                Some("CodexApiError"),
                message.clone(),
                code.clone().map(DiagnosticCode::Text),
            ),
            Self::Protocol(message) => (Some("CodexProtocolError"), message.clone(), None),
            Self::ConsumerClosed | Self::Aborted => (Some("Error"), self.message(), None),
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
            Self::Api { .. } | Self::Protocol(_) | Self::ConsumerClosed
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
    message
}

/// pi's diagnostic error codes are `string | number`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum DiagnosticCode {
    /// A numeric close code.
    Number(f64),
    /// A provider event code.
    Text(String),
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

/// Connect one WebSocket through the shared HTTP pool.
///
/// GET upgrade without redirects, validated 101, client framing over the
/// pooled TLS/proxy connection. `connect_timeout` of zero or `None` disables
/// the connect timer; cancellation closes the in-flight handshake.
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
    let socket = if timeout_ms == 0 {
        handshake.await?
    } else {
        let bounded = tokio::time::timeout(Duration::from_millis(timeout_ms), handshake);
        match bounded.await {
            Ok(socket) => socket?,
            Err(_elapsed) => {
                return Err(WsError::Transport(format!(
                    "WebSocket connect timeout after {timeout_ms}ms"
                )));
            }
        }
    };
    Ok(socket)
}

async fn handshake(
    http: &HttpClient,
    url: &str,
    headers: &[(&str, Vec<u8>)],
    redactor: &mut CredentialRedactor,
    signal: &CancellationToken,
    key: &str,
) -> Result<Socket, WsError> {
    let mechanics: Vec<(&str, Vec<u8>)> = upgrade_headers(key)
        .iter()
        .map(|(name, value)| (*name, value.clone().into_bytes()))
        .collect();
    let all: Vec<(&str, &Vec<u8>)> = headers
        .iter()
        .map(|(name, value)| (*name, value))
        .chain(mechanics.iter().map(|(name, value)| (*name, value)))
        .collect();
    // reqwest speaks only HTTP schemes: the RFC 6455 handshake is the same
    // exchange over the same TLS or cleartext connection.
    let http_url = match url.split_once("://") {
        Some(("wss", rest)) => format!("https://{rest}"),
        Some(("ws", rest)) => format!("http://{rest}"),
        _ => url.to_owned(),
    };
    let response = http
        .upgrade_get(&http_url, &all, redactor, signal)
        .await
        .map_err(map_send_error)?;
    validate_upgrade(&response, key)?;
    let upgraded = response
        .upgrade()
        .await
        .map_err(|error| WsError::Transport(format!("HTTP request failed: {error}")))?;
    Ok(WebSocketStream::from_raw_socket(upgraded, Role::Client, Some(websocket_config())).await)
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

/// Send the one `response.create` frame. pi does not pause on write failure;
/// the send error surfaces on the next read. `Message::send` queues and
/// flushes the frame without closing the socket.
pub(crate) async fn send_frame(socket: &mut Socket, frame: &[u8]) -> Result<(), WsError> {
    let text = Utf8Bytes::try_from(frame.to_vec())
        .map_err(|_| WsError::Transport(String::from("response.create frame is not UTF-8")))?;
    socket
        .send(Message::Text(text))
        .await
        .map_err(|error| WsError::Transport(error.to_string()))
}

/// One received data message.
///
/// pi's `parseWebSocket` only observes `message` events: text and binary
/// JSON. Pings and pongs are transparent (the peer's automatic replies never
/// reach the application) and do not reset the idle timer, which spans the
/// whole wait for the next message.
pub(crate) enum Received {
    /// Decoded message text; empty strings are ignored like pi's falsy check.
    Text(String),
    /// The connection closed or was lost before the next message.
    Closed(Box<Closed>),
}

/// Read the next data message, racing cancellation and the idle timeout.
/// `idle_timeout_ms` of zero or `None` disables the timer. The socket close
/// on timeout and cancellation is upstream's behavior.
pub(crate) async fn next_message(
    socket: &mut Socket,
    signal: &CancellationToken,
    idle_timeout: Option<Duration>,
    idle_timeout_ms: u64,
) -> Result<Received, WsError> {
    let idle = async {
        match idle_timeout {
            Some(limit) => tokio::time::sleep(limit).await,
            None => std::future::pending().await,
        }
    };
    tokio::pin!(idle);
    loop {
        let next = tokio::select! {
            biased;
            () = signal.cancelled() => return Err(WsError::Aborted),
            () = &mut idle => {
                close_with_reason(socket, "idle_timeout").await;
                return Err(WsError::Transport(format!(
                    "WebSocket idle timeout after {idle_timeout_ms}ms"
                )));
            }
            next = socket.next() => next,
        };
        match next {
            None
            | Some(Err(
                FrameError::Protocol(ProtocolError::ResetWithoutClosingHandshake)
                | FrameError::Io(_),
            )) => {
                // pi's `ws` reports a transport death without a close frame
                // as a close event with the abnormal code 1006, whether the
                // stream ended cleanly at TCP level, was reset, or hit an IO
                // error; pi cannot tell them apart either.
                return Ok(Received::Closed(Box::new(Closed {
                    code: ABNORMAL_CLOSE,
                    reason: String::new(),
                })));
            }
            Some(Ok(Message::Text(text))) => return Ok(Received::Text(text.to_string())),
            Some(Ok(Message::Binary(bytes))) => {
                return Ok(Received::Text(String::from_utf8_lossy(&bytes).into_owned()));
            }
            Some(Ok(Message::Close(frame))) => {
                let closed = frame.map_or_else(
                    || Closed {
                        code: 1005,
                        reason: String::new(),
                    },
                    |frame| Closed {
                        code: frame.code.into(),
                        reason: frame.reason.to_string(),
                    },
                );
                return Ok(Received::Closed(Box::new(closed)));
            }
            Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Frame(_))) => {}
            Some(Err(error)) => {
                // Tungstenite already queued its protocol close frame; the
                // observable failure is the read error itself.
                return Err(WsError::Transport(error.to_string()));
            }
        }
    }
}

/// Close the socket like upstream's `closeWebSocketSilently`: one close
/// frame with code 1000 and the `done` reason, without waiting for the
/// peer's reply.
pub(crate) async fn close(socket: &mut Socket) {
    close_with_reason(socket, "done").await;
}

/// pi's idle timeout closes the socket with the `idle_timeout` reason.
/// Connect-phase failures never reach an open socket, so no other reason
/// exists after the handshake.
pub(crate) async fn close_with_reason(socket: &mut Socket, reason: &str) {
    let frame = tokio_tungstenite::tungstenite::protocol::CloseFrame {
        code: 1000.into(),
        reason: reason.into(),
    };
    // pi's closeWebSocketSilently ignores the outcome: the turn is over and
    // the socket is dropped either way.
    drop(socket.send(Message::Close(Some(frame))).await);
}

/// pi's frame text: `JSON.stringify({ type: "response.create", ...body })`.
///
/// Object spread keeps the `type` key first and lets a body key of the same
/// name replace its value; arrays spread by index, strings by UTF-16 code
/// unit, and every other value contributes no properties.
pub(crate) fn response_create_frame(body: &serde_json::Value) -> Result<Vec<u8>, String> {
    use serde_json::Value;
    let mut frame = serde_json::Map::new();
    frame.insert(String::from("type"), Value::from("response.create"));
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
            for (index, unit) in text.encode_utf16().enumerate() {
                frame.insert(
                    index.to_string(),
                    Value::from(
                        char::from_u32(u32::from(unit))
                            .unwrap_or('\u{fffd}')
                            .to_string(),
                    ),
                );
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
    crate::json::to_vec(&Value::Object(frame)).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{Closed, WsError, close_message, response_create_frame};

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
