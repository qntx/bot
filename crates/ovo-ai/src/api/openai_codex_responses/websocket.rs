// Ported from earendil-works/pi packages/ai/src/api/openai-codex-responses.ts (MIT).
//! Codex Responses WebSocket transport.
//!
//! The shared HTTP/1.1 pool owns the upgrade. Only use tungstenite's handshake
//! helpers: its framing layer logs payloads and close reasons before redaction.
//! `tokio-websockets` takes over the upgraded connection without logging frames.

use std::collections::BTreeMap;
use std::io;
use std::pin::Pin;
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;

use futures::{FutureExt, SinkExt, Stream};
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::sync::oneshot;
use tokio::time::Instant;
use tokio_tungstenite::tungstenite::handshake::client::generate_key;
use tokio_tungstenite::tungstenite::handshake::derive_accept_key;
use tokio_util::sync::CancellationToken;
use tokio_websockets::{
    ClientBuilder, CloseCode, Error as FrameError, Limits, Message, WebSocketStream,
};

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
/// Cap idle control frames drained per idle period or reuse check so a ping
/// flood cannot spin or buffer unbounded auto-pongs before the next turn.
const MAX_IDLE_CONTROL_FRAMES: usize = 32;
/// Bound graceful close flushing so a stalled peer cannot leak an idle task.
const CLOSE_FLUSH_TIMEOUT: Duration = Duration::from_millis(250);
/// Canonical error text when `close_websocket_sessions` cancels an active turn.
pub(super) const SESSION_CLOSED: &str = "WebSocket session closed";

#[derive(Clone, Copy)]
enum WireState {
    FirstByte,
    SecondByte { opcode: u8, control: bool },
    ExtLen16 { buf: [u8; 2], pos: u8 },
    ExtLen64 { buf: [u8; 8], pos: u8 },
    Payload { remaining: u64 },
}

/// Observes raw incoming RFC 6455 frame headers before `tokio-websockets`
/// buffers partial or fragmented frames, so idle checks catch 1-byte headers,
/// `FIN=0` fragments, and wire protocol violations without evicting split
/// control frames.
pub(crate) struct FrameWatcher<T> {
    inner: T,
    state: WireState,
    in_fragmented: bool,
    wire_data_started: u64,
    wire_close_seen: bool,
    protocol_error: bool,
}

impl<T> FrameWatcher<T> {
    const fn new(inner: T) -> Self {
        Self {
            inner,
            state: WireState::FirstByte,
            in_fragmented: false,
            wire_data_started: 0,
            wire_close_seen: false,
            protocol_error: false,
        }
    }

    fn observe(&mut self, mut bytes: &[u8]) {
        while let Some(&first) = bytes.first() {
            if self.protocol_error {
                return;
            }
            match self.state {
                WireState::FirstByte => {
                    bytes = bytes.get(1..).unwrap_or_default();
                    self.observe_first_byte(first);
                }
                WireState::SecondByte { opcode, control } => {
                    bytes = bytes.get(1..).unwrap_or_default();
                    self.observe_second_byte(first, opcode, control);
                }
                WireState::ExtLen16 { buf, pos } => self.observe_ext_len16(&mut bytes, buf, pos),
                WireState::ExtLen64 { buf, pos } => self.observe_ext_len64(&mut bytes, buf, pos),
                WireState::Payload { remaining } => self.observe_payload(&mut bytes, remaining),
            }
        }
    }

    fn observe_ext_len16(&mut self, bytes: &mut &[u8], mut buf: [u8; 2], mut pos: u8) {
        consume_ext_len(bytes, &mut buf, &mut pos);
        if pos < 2 {
            self.state = WireState::ExtLen16 { buf, pos };
            return;
        }
        let len = u16::from_be_bytes(buf);
        if len <= 125 {
            self.protocol_error = true;
            return;
        }
        self.state = WireState::Payload {
            remaining: u64::from(len),
        };
    }

    fn observe_ext_len64(&mut self, bytes: &mut &[u8], mut buf: [u8; 8], mut pos: u8) {
        consume_ext_len(bytes, &mut buf, &mut pos);
        if pos < 8 {
            self.state = WireState::ExtLen64 { buf, pos };
            return;
        }
        let len = u64::from_be_bytes(buf);
        if u16::try_from(len).is_ok() || (len >> 63) != 0 {
            self.protocol_error = true;
            return;
        }
        self.state = WireState::Payload { remaining: len };
    }

    fn observe_payload(&mut self, bytes: &mut &[u8], remaining: u64) {
        let avail = bytes.len() as u64;
        let skip = remaining.min(avail);
        let skip_usize = usize::try_from(skip).unwrap_or(bytes.len());
        *bytes = bytes.get(skip_usize..).unwrap_or_default();
        self.state = if remaining == skip {
            WireState::FirstByte
        } else {
            WireState::Payload {
                remaining: remaining - skip,
            }
        };
    }

    const fn observe_first_byte(&mut self, byte: u8) {
        let fin = (byte & 0x80) != 0;
        let rsv = byte & 0x70;
        let opcode = byte & 0x0f;
        if rsv != 0 {
            self.protocol_error = true;
            return;
        }
        let control = match opcode {
            0x0 => {
                if !self.in_fragmented {
                    self.protocol_error = true;
                    return;
                }
                if fin {
                    self.in_fragmented = false;
                }
                false
            }
            0x1 | 0x2 => {
                if self.in_fragmented {
                    self.protocol_error = true;
                    return;
                }
                self.wire_data_started = self.wire_data_started.saturating_add(1);
                if !fin {
                    self.in_fragmented = true;
                }
                false
            }
            0x8 => {
                if !fin {
                    self.protocol_error = true;
                    return;
                }
                self.wire_close_seen = true;
                true
            }
            0x9 | 0xA => {
                if !fin {
                    self.protocol_error = true;
                    return;
                }
                true
            }
            _ => {
                self.protocol_error = true;
                return;
            }
        };
        self.state = WireState::SecondByte { opcode, control };
    }

    fn observe_second_byte(&mut self, byte: u8, opcode: u8, control: bool) {
        if (byte & 0x80) != 0 {
            self.protocol_error = true;
            return;
        }
        let len7 = byte & 0x7f;
        if control {
            if len7 > 125 || (opcode == 0x8 && len7 == 1) {
                self.protocol_error = true;
                return;
            }
            self.state = if len7 == 0 {
                WireState::FirstByte
            } else {
                WireState::Payload {
                    remaining: u64::from(len7),
                }
            };
            return;
        }
        self.state = match len7 {
            0 => WireState::FirstByte,
            1..=125 => WireState::Payload {
                remaining: u64::from(len7),
            },
            126 => WireState::ExtLen16 {
                buf: [0; 2],
                pos: 0,
            },
            127 => WireState::ExtLen64 {
                buf: [0; 8],
                pos: 0,
            },
            _ => {
                self.protocol_error = true;
                return;
            }
        };
    }
}

fn consume_ext_len<const N: usize>(bytes: &mut &[u8], buf: &mut [u8; N], pos: &mut u8) {
    let filled = usize::from(*pos);
    let need = N.saturating_sub(filled);
    let take = need.min(bytes.len());
    if let (Some(dst), Some(src)) = (buf.get_mut(filled..filled + take), bytes.get(..take)) {
        dst.copy_from_slice(src);
        *pos = pos.saturating_add(u8::try_from(take).unwrap_or(0));
        *bytes = bytes.get(take..).unwrap_or_default();
    }
}

impl<T: AsyncRead + Unpin> AsyncRead for FrameWatcher<T> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let before = buf.filled().len();
        let poll = Pin::new(&mut self.inner).poll_read(cx, buf);
        if matches!(poll, Poll::Ready(Ok(())))
            && let Some(chunk) = buf.filled().get(before..)
        {
            self.observe(chunk);
        }
        poll
    }
}

impl<T: AsyncWrite + Unpin> AsyncWrite for FrameWatcher<T> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write_vectored(cx, bufs)
    }
}

pub(crate) struct Socket<T = reqwest::Upgraded> {
    inner: WebSocketStream<FrameWatcher<T>>,
    delivered_data_messages: u64,
    closed: bool,
}

enum IdleEvent {
    Ping,
    Pong,
    PeerClose,
    Evict,
}

enum DrainOutcome {
    Reusable,
    PeerClose,
    Evict,
}

impl<T: AsyncRead + AsyncWrite + Unpin + Send> Socket<T> {
    pub(crate) fn new(io: T, limits: Limits) -> Self {
        Self {
            inner: ClientBuilder::new()
                .limits(limits)
                .take_over(FrameWatcher::new(io)),
            delivered_data_messages: 0,
            closed: false,
        }
    }

    fn poll_next_raw(
        &mut self,
        cx: &mut TaskContext<'_>,
    ) -> Poll<Option<Result<Message, FrameError>>> {
        let poll = Pin::new(&mut self.inner).poll_next(cx);
        if let Poll::Ready(Some(Ok(ref message))) = poll
            && (message.is_text() || message.is_binary())
        {
            self.delivered_data_messages = self.delivered_data_messages.saturating_add(1);
        }
        poll
    }

    async fn next_raw(&mut self) -> Option<Result<Message, FrameError>> {
        std::future::poll_fn(|cx| self.poll_next_raw(cx)).await
    }

    async fn flush(&mut self) -> Result<(), FrameError> {
        self.inner.flush().await
    }

    fn flush_now(&mut self) {
        drop(self.inner.flush().now_or_never());
    }

    pub(super) fn has_unsolicited_data_or_error(&self) -> bool {
        let watcher = self.inner.get_ref();
        watcher.protocol_error || watcher.wire_data_started > self.delivered_data_messages
    }

    fn is_reusable_now(&self) -> bool {
        !self.closed
            && !self.has_unsolicited_data_or_error()
            && !self.inner.get_ref().wire_close_seen
    }

    async fn next_idle_event(&mut self) -> IdleEvent {
        std::future::poll_fn(|cx| self.poll_idle_event(cx)).await
    }

    fn poll_idle_event(&mut self, cx: &mut TaskContext<'_>) -> Poll<IdleEvent> {
        if self.has_unsolicited_data_or_error() {
            return Poll::Ready(IdleEvent::Evict);
        }
        let poll = self.poll_next_raw(cx);
        if self.has_unsolicited_data_or_error() {
            return Poll::Ready(IdleEvent::Evict);
        }
        match poll {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Some(Ok(message))) => Poll::Ready(classify_idle_message(&message)),
            Poll::Ready(None | Some(Err(_))) => Poll::Ready(IdleEvent::Evict),
        }
    }

    fn drain_idle_on_take(&mut self, control_frames: &mut usize) -> DrainOutcome {
        loop {
            if let Some(outcome) = self.step_drain_idle(control_frames) {
                return outcome;
            }
        }
    }

    fn step_drain_idle(&mut self, control_frames: &mut usize) -> Option<DrainOutcome> {
        if self.closed || self.has_unsolicited_data_or_error() {
            return Some(DrainOutcome::Evict);
        }
        let Some(next) = self.next_raw().now_or_never() else {
            return Some(if self.is_reusable_now() {
                DrainOutcome::Reusable
            } else {
                DrainOutcome::Evict
            });
        };
        let Some(Ok(message)) = next else {
            return Some(DrainOutcome::Evict);
        };
        if message.is_close() {
            return Some(DrainOutcome::PeerClose);
        }
        if !message.is_ping() && !message.is_pong() {
            return Some(DrainOutcome::Evict);
        }
        if self.has_unsolicited_data_or_error() {
            return Some(DrainOutcome::Evict);
        }
        *control_frames = control_frames.saturating_add(1);
        if *control_frames > MAX_IDLE_CONTROL_FRAMES {
            return Some(DrainOutcome::Evict);
        }
        if message.is_ping() {
            self.flush_now();
        }
        None
    }

    pub(super) fn close_now(&mut self, reason: &str) {
        if self.closed {
            return;
        }
        self.closed = true;
        let frame = Message::close(Some(CloseCode::NORMAL_CLOSURE), reason);
        drop(self.inner.send(frame).now_or_never());
    }

    pub(super) async fn close_async(&mut self, reason: &str) {
        if self.closed {
            return;
        }
        self.closed = true;
        let frame = Message::close(Some(CloseCode::NORMAL_CLOSURE), reason);
        drop(tokio::time::timeout(CLOSE_FLUSH_TIMEOUT, self.inner.send(frame)).await);
    }

    pub(super) async fn flush_peer_close_ack(&mut self) {
        self.closed = true;
        drop(tokio::time::timeout(CLOSE_FLUSH_TIMEOUT, self.inner.flush()).await);
    }
}

fn classify_idle_message(message: &Message) -> IdleEvent {
    if message.is_ping() {
        IdleEvent::Ping
    } else if message.is_pong() {
        IdleEvent::Pong
    } else if message.is_close() {
        IdleEvent::PeerClose
    } else {
        IdleEvent::Evict
    }
}

pub(super) struct Connection<T: AsyncRead + AsyncWrite + Unpin + Send = reqwest::Upgraded> {
    pub socket: Socket<T>,
    pub opened: Instant,
    pub url: String,
    // A reused server can echo the original handshake, even after token rotation.
    pub handshake: CredentialRedactor,
    pub continuation: Option<Continuation>,
}

impl<T: AsyncRead + AsyncWrite + Unpin + Send> Drop for Connection<T> {
    fn drop(&mut self) {
        self.socket.close_now("done");
    }
}

pub(super) enum IdleCommand<T: AsyncRead + AsyncWrite + Unpin + Send> {
    Take(oneshot::Sender<Option<Connection<T>>>),
    Close(&'static str),
}

pub(super) async fn drive_idle<T: AsyncRead + AsyncWrite + Unpin + Send>(
    mut connection: Connection<T>,
    deadline: Instant,
    mut cmd_rx: oneshot::Receiver<IdleCommand<T>>,
    on_evict: impl FnOnce() -> bool,
) {
    let mut control_frames = 0usize;
    let mut needs_flush = false;
    let sleep = tokio::time::sleep_until(deadline);
    tokio::pin!(sleep);
    loop {
        tokio::select! {
            biased;
            cmd = &mut cmd_rx => {
                handle_idle_command(cmd, connection, &mut control_frames).await;
                return;
            }
            () = &mut sleep => {
                handle_idle_timeout(connection, cmd_rx, on_evict).await;
                return;
            }
            action = poll_idle_io(&mut connection.socket, needs_flush) => {
                match action {
                    IdleAction::Flushed => needs_flush = false,
                    IdleAction::NeedFlush => {
                        control_frames = control_frames.saturating_add(1);
                        if control_frames > MAX_IDLE_CONTROL_FRAMES {
                            evict_idle(connection, on_evict, false).await;
                            return;
                        }
                        needs_flush = true;
                    }
                    IdleAction::ControlOnly => {
                        control_frames = control_frames.saturating_add(1);
                        if control_frames > MAX_IDLE_CONTROL_FRAMES {
                            evict_idle(connection, on_evict, false).await;
                            return;
                        }
                    }
                    IdleAction::PeerClose => {
                        evict_idle(connection, on_evict, true).await;
                        return;
                    }
                    IdleAction::Evict => {
                        evict_idle(connection, on_evict, false).await;
                        return;
                    }
                    IdleAction::IoError => {
                        on_evict();
                        return;
                    }
                }
            }
        }
    }
}

enum IdleAction {
    Flushed,
    NeedFlush,
    ControlOnly,
    PeerClose,
    Evict,
    IoError,
}

async fn poll_idle_io<T: AsyncRead + AsyncWrite + Unpin + Send>(
    socket: &mut Socket<T>,
    needs_flush: bool,
) -> IdleAction {
    if needs_flush {
        return match socket.flush().await {
            Ok(()) => IdleAction::Flushed,
            Err(_) => IdleAction::IoError,
        };
    }
    match socket.next_idle_event().await {
        IdleEvent::Ping => IdleAction::NeedFlush,
        IdleEvent::Pong => IdleAction::ControlOnly,
        IdleEvent::PeerClose => IdleAction::PeerClose,
        IdleEvent::Evict => IdleAction::Evict,
    }
}

async fn evict_idle<T: AsyncRead + AsyncWrite + Unpin + Send>(
    mut connection: Connection<T>,
    on_evict: impl FnOnce() -> bool,
    peer_close: bool,
) {
    on_evict();
    if peer_close {
        connection.socket.flush_peer_close_ack().await;
    } else {
        connection.socket.close_async("done").await;
    }
}

async fn handle_idle_timeout<T: AsyncRead + AsyncWrite + Unpin + Send>(
    mut connection: Connection<T>,
    cmd_rx: oneshot::Receiver<IdleCommand<T>>,
    on_evict: impl FnOnce() -> bool,
) {
    if on_evict() {
        connection.socket.close_async("idle_timeout").await;
        return;
    }
    match cmd_rx.await {
        Ok(IdleCommand::Close(reason)) => connection.socket.close_async(reason).await,
        Ok(IdleCommand::Take(reply)) => {
            connection.socket.close_async("idle_timeout").await;
            drop(reply.send(None));
        }
        Err(_) => connection.socket.close_async("idle_timeout").await,
    }
}

async fn handle_idle_command<T: AsyncRead + AsyncWrite + Unpin + Send>(
    cmd: Result<IdleCommand<T>, oneshot::error::RecvError>,
    mut connection: Connection<T>,
    control_frames: &mut usize,
) {
    match cmd {
        Ok(IdleCommand::Close(reason)) => connection.socket.close_async(reason).await,
        Ok(IdleCommand::Take(reply)) => {
            match connection.socket.drain_idle_on_take(control_frames) {
                DrainOutcome::Reusable => {
                    if let Err(Some(mut returned)) = reply.send(Some(connection)) {
                        returned.socket.close_async("done").await;
                    }
                }
                DrainOutcome::PeerClose => {
                    connection.socket.flush_peer_close_ack().await;
                    drop(reply.send(None));
                }
                DrainOutcome::Evict => {
                    connection.socket.close_async("done").await;
                    drop(reply.send(None));
                }
            }
        }
        Err(_) => connection.socket.close_async("done").await,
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
    /// The cancellation token fired.
    Aborted,
    /// `close_websocket_sessions` cancelled the owning turn.
    SessionClosed,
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
            Self::Aborted => String::from(ABORTED),
            Self::SessionClosed => String::from(SESSION_CLOSED),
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
            Self::ConsumerClosed | Self::Aborted | Self::SessionClosed => {
                (Some("Error"), self.message(), None)
            }
        }
    }

    /// pi's `isCodexNonTransportError`.
    ///
    /// API and protocol errors never switch transport. Abort is checked
    /// separately upstream of the classification, and a closed consumer or
    /// cancelled session can never be recovered by another transport.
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
    Ok(Socket::new(
        upgraded,
        Limits::default().max_payload_len(Some(MAX_SSE_EVENT_BYTES)),
    ))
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
        .inner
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
        socket.close_now("idle_timeout");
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
        let message = match socket.next_raw().await {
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
            socket.closed = true;
            socket.flush_now();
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
    use std::io;
    use std::pin::Pin;
    use std::sync::{Arc, Mutex};
    use std::task::{Context, Poll, Waker};

    use serde_json::json;
    use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
    use tokio::sync::oneshot;
    use tokio::time::Instant;
    use tokio_websockets::Limits;

    use super::{
        Closed, Connection, DrainOutcome, FrameWatcher, IdleCommand, Socket, WsError,
        close_message, drive_idle, response_create_frame,
    };
    use crate::auth::redact::CredentialRedactor;

    fn frame(fin: bool, opcode: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(payload.len() + 10);
        out.push((u8::from(fin) << 7) | (opcode & 0x0f));
        if payload.len() <= 125 {
            out.push(u8::try_from(payload.len()).unwrap());
        } else if let Ok(len16) = u16::try_from(payload.len()) {
            out.push(126);
            out.extend_from_slice(&len16.to_be_bytes());
        } else {
            out.push(127);
            out.extend_from_slice(&(payload.len() as u64).to_be_bytes());
        }
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn frame_watcher_handles_split_control_frames_and_rejects_unsolicited_data() {
        let mut watcher = FrameWatcher::new(tokio::io::empty());
        // Split a Ping([1, 2, 3]) across every single byte.
        for byte in frame(true, 0x9, &[1, 2, 3]) {
            watcher.observe(&[byte]);
            assert!(!watcher.protocol_error);
            assert_eq!(watcher.wire_data_started, 0);
            assert!(!watcher.wire_close_seen);
        }
        // A 1-byte unfragmented text header immediately marks unsolicited data.
        watcher.observe(&[0x81]);
        assert!(!watcher.protocol_error);
        assert_eq!(watcher.wire_data_started, 1);

        let mut frag = FrameWatcher::new(tokio::io::empty());
        frag.observe(&frame(false, 0x1, b"abc"));
        assert!(!frag.protocol_error);
        assert_eq!(frag.wire_data_started, 1);
        frag.observe(&frame(true, 0x9, &[9]));
        assert!(!frag.protocol_error);
        assert_eq!(frag.wire_data_started, 1);

        let mut bad_close = FrameWatcher::new(tokio::io::empty());
        bad_close.observe(&[0x88, 0x01]);
        assert!(bad_close.protocol_error);
    }

    #[derive(Default)]
    struct SplitState {
        inbound: Vec<u8>,
        read_chunk: usize,
        write_chunk: usize,
        outbound: Vec<u8>,
        read_waker: Option<Waker>,
        write_pending_once: bool,
        closed: bool,
    }

    #[derive(Clone)]
    struct SplitBackpressureIo(Arc<Mutex<SplitState>>);

    impl AsyncRead for SplitBackpressureIo {
        fn poll_read(
            self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &mut ReadBuf<'_>,
        ) -> Poll<io::Result<()>> {
            let mut state = self.0.lock().unwrap();
            if state.inbound.is_empty() && state.closed {
                drop(state);
                return Poll::Ready(Ok(()));
            }
            if state.inbound.is_empty() {
                state.read_waker = Some(cx.waker().clone());
                drop(state);
                return Poll::Pending;
            }
            let take = state
                .read_chunk
                .max(1)
                .min(state.inbound.len())
                .min(buf.remaining());
            if let Some(chunk) = state.inbound.get(..take) {
                buf.put_slice(chunk);
            }
            state.inbound.drain(..take);
            drop(state);
            Poll::Ready(Ok(()))
        }
    }

    impl AsyncWrite for SplitBackpressureIo {
        fn poll_write(
            self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<io::Result<usize>> {
            let mut state = self.0.lock().unwrap();
            if state.write_pending_once {
                state.write_pending_once = false;
                drop(state);
                cx.waker().wake_by_ref();
                return Poll::Pending;
            }
            let take = state.write_chunk.max(1).min(buf.len());
            if let Some(chunk) = buf.get(..take) {
                state.outbound.extend_from_slice(chunk);
            }
            drop(state);
            Poll::Ready(Ok(take))
        }

        fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }

        fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            self.0.lock().unwrap().closed = true;
            Poll::Ready(Ok(()))
        }
    }

    fn decode_unmasked_client_frames(mut bytes: &[u8]) -> Vec<(u8, Vec<u8>)> {
        let mut out = Vec::new();
        while let (Some(&b0), Some(&b1)) = (bytes.first(), bytes.get(1)) {
            let opcode = b0 & 0x0f;
            let len = usize::from(b1 & 0x7f);
            let Some(mask) = bytes.get(2..6) else {
                break;
            };
            let Some(raw) = bytes.get(6..6 + len) else {
                break;
            };
            let payload: Vec<u8> = raw
                .iter()
                .enumerate()
                .map(|(i, b)| b ^ mask.get(i % 4).copied().unwrap_or(0))
                .collect();
            out.push((opcode, payload));
            bytes = bytes.get(6 + len..).unwrap_or_default();
        }
        out
    }

    async fn assert_split_keepalive(split: usize) {
        let state = Arc::new(Mutex::new(SplitState {
            inbound: (0..4u8)
                .flat_map(|i| frame(true, 0x9, &[i, i + 10]))
                .collect(),
            read_chunk: split,
            write_chunk: split,
            write_pending_once: true,
            ..SplitState::default()
        }));
        let io = SplitBackpressureIo(Arc::clone(&state));
        let conn = Connection {
            socket: Socket::new(io, Limits::default()),
            opened: Instant::now(),
            url: String::from("http://example.invalid"),
            handshake: CredentialRedactor::unconfigured(),
            continuation: None,
        };
        let (cmd_tx, cmd_rx) = oneshot::channel();
        let task = tokio::spawn(drive_idle(
            conn,
            Instant::now() + std::time::Duration::from_secs(30),
            cmd_rx,
            || true,
        ));
        for _ in 0..200 {
            tokio::task::yield_now().await;
            let done = {
                let st = state.lock().unwrap();
                let count = decode_unmasked_client_frames(&st.outbound).len();
                drop(st);
                count == 4
            };
            if done {
                break;
            }
        }
        let pongs = decode_unmasked_client_frames(&state.lock().unwrap().outbound);
        assert_eq!(pongs.len(), 4, "split={split}: all 4 pongs must flush");
        for (i, (op, payload)) in pongs.iter().enumerate() {
            assert_eq!(*op, 0xA, "split={split}");
            let i = u8::try_from(i).unwrap();
            assert_eq!(payload, &vec![i, i + 10], "split={split}");
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        assert!(cmd_tx.send(IdleCommand::Take(reply_tx)).is_ok());
        let taken = reply_rx.await.unwrap();
        assert!(
            taken.is_some(),
            "split={split}: live idle socket must remain reusable"
        );
        task.await.unwrap();
    }

    #[tokio::test]
    async fn idle_keepalive_handles_all_tcp_splits_and_write_backpressure() {
        for split in [1usize, 2, 3, 5] {
            assert_split_keepalive(split).await;
        }
    }

    #[tokio::test]
    async fn idle_socket_evicts_after_control_limit() {
        let state = Arc::new(Mutex::new(SplitState {
            inbound: (0..33u8).flat_map(|i| frame(true, 0x9, &[i])).collect(),
            read_chunk: 64,
            write_chunk: 64,
            ..SplitState::default()
        }));
        let mut socket = Socket::new(SplitBackpressureIo(state), Limits::default());
        let mut count = 0;
        assert!(matches!(
            socket.drain_idle_on_take(&mut count),
            DrainOutcome::Evict
        ));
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
