//! A loopback HTTP/1.1 server that speaks the WebSocket upgrade and SSE
//! POSTs directly over TCP, driven by the vector case scripts. It records
//! upgrade headers, client frames and POSTs, and replays scripted frames,
//! closes and truncations.

use std::fmt::Write as _;
use std::sync::{Arc, Mutex, PoisonError};

use futures::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_tungstenite::tungstenite::handshake::derive_accept_key;
use tokio_tungstenite::tungstenite::protocol::Role;
use tokio_tungstenite::tungstenite::{Message, Utf8Bytes};

const HEAD_CAP: usize = 32 * 1024;
const BODY_CAP: usize = 32 * 1024 * 1024;

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One scripted wire frame from the vector `frames` arrays.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub(crate) enum FrameScript {
    /// A text message.
    Text {
        /// The exact message text.
        data: String,
    },
    /// A binary message.
    Binary {
        /// The frame payload bytes.
        data: Vec<u8>,
    },
    /// A ping; client pongs are automatic.
    Ping {
        /// The ping payload.
        #[serde(default)]
        data: Option<Vec<u8>>,
    },
    /// A close frame.
    Close {
        /// The close code; absent means a frame without a status.
        #[serde(default)]
        code: Option<u16>,
        /// The close reason.
        #[serde(default)]
        reason: Option<String>,
    },
    /// TCP EOF without a close frame.
    Eof,
}

/// One scripted connection behavior; consecutive slots serve consecutive
/// upgrade attempts and the last one repeats, like pi's scripted socket.
#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub(crate) struct ConnectionScript {
    /// Milliseconds before the 101 response is written.
    pub open_delay_ms: Option<u64>,
    /// Milliseconds between scripted frames; absent sends back to back.
    pub frame_delay_ms: Option<u64>,
    /// Accept TCP and never answer the upgrade.
    pub never_open: bool,
    /// Close TCP without answering the upgrade (pi's pre-open transport error).
    pub fail_message: Option<String>,
    /// Refuse the upgrade with a non-101 status.
    pub refuse_status: Option<u16>,
    /// Wire frames after the upgrade and the request frame.
    pub frames: Vec<FrameScript>,
    /// Rust-only: send this value instead of the derived accept key.
    #[serde(default)]
    pub accept_override: Option<String>,
    /// Rust-only: omit the `Upgrade` response header.
    #[serde(default)]
    pub omit_upgrade: bool,
    /// Rust-only: omit the `Connection` response header.
    #[serde(default)]
    pub omit_connection: bool,
}

/// One scripted POST response.
#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub(crate) struct ResponseScript {
    /// HTTP status; absent means 200 SSE.
    pub status: Option<u16>,
    /// Error response body.
    pub body: Option<String>,
    /// SSE response body.
    pub sse: Option<String>,
    /// Extra response headers.
    pub headers: Option<serde_json::Map<String, Value>>,
}

/// One recorded HTTP request line plus its headers.
#[derive(Clone, Debug)]
pub(crate) struct RecordedRequest {
    /// The method.
    pub method: String,
    /// The request target path.
    pub path: String,
    /// Headers as lowercase name/value pairs in arrival order.
    pub headers: Vec<(String, String)>,
}

/// What the server observed, for vector comparison.
#[derive(Default)]
pub(crate) struct Recording {
    /// Upgrade requests in connection order.
    pub upgrades: Vec<RecordedRequest>,
    /// Client frames per connection: `{type, data?, code?, reason?}`.
    pub client_frames: Vec<Vec<Value>>,
    /// POSTs in arrival order.
    pub posts: Vec<RecordedPost>,
}

/// A recorded POST with its exact body bytes.
#[derive(Clone, Debug)]
pub(crate) struct RecordedPost {
    /// The request line and headers.
    pub request: RecordedRequest,
    /// The exact body bytes.
    pub body: Vec<u8>,
}

struct Shared {
    recording: Mutex<Recording>,
    changed: tokio::sync::Notify,
    ws_scripts: Vec<ConnectionScript>,
    post_scripts: Vec<ResponseScript>,
}

/// The running loopback server. Dropping it aborts every connection task.
pub(crate) struct Loopback {
    /// `http://127.0.0.1:PORT` origin.
    pub uri: String,
    shared: Arc<Shared>,
    tasks: tokio::task::JoinSet<()>,
}

impl Loopback {
    /// Bind and serve until dropped.
    pub(crate) async fn start(
        ws_scripts: Vec<ConnectionScript>,
        post_scripts: Vec<ResponseScript>,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap_or_else(|e| panic!("bind: {e}"));
        let uri = format!(
            "http://{}",
            listener
                .local_addr()
                .unwrap_or_else(|e| panic!("addr: {e}"))
        );
        let shared = Arc::new(Shared {
            recording: Mutex::new(Recording::default()),
            changed: tokio::sync::Notify::new(),
            ws_scripts,
            post_scripts,
        });
        let mut tasks = tokio::task::JoinSet::new();
        {
            let shared = Arc::clone(&shared);
            tasks.spawn(async move {
                while let Ok((socket, _)) = listener.accept().await {
                    let shared = Arc::clone(&shared);
                    tokio::spawn(async move {
                        serve_connection(socket, shared).await;
                    });
                }
            });
        }
        Self { uri, shared, tasks }
    }

    /// The current recording snapshot.
    pub(crate) fn recording(&self) -> Recording {
        let locked = lock(&self.shared.recording);
        Recording {
            upgrades: locked.upgrades.clone(),
            client_frames: locked.client_frames.clone(),
            posts: locked.posts.clone(),
        }
    }

    /// Wait until `predicate` holds on the recording, polling notifications.
    pub(crate) async fn wait_for(
        &self,
        predicate: impl Fn(&Recording) -> bool,
        timeout: std::time::Duration,
    ) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if predicate(&self.recording()) {
                return true;
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return predicate(&self.recording());
            }
            tokio::select! {
                () = self.shared.changed.notified() => {}
                () = tokio::time::sleep(remaining.min(std::time::Duration::from_millis(25))) => {}
            }
        }
    }

    /// Wait until the recording stops changing for `quiet`, bounded by `timeout`.
    pub(crate) async fn wait_for_stable(
        &self,
        quiet: std::time::Duration,
        timeout: std::time::Duration,
    ) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let before = self.snapshot();
            tokio::select! {
                () = self.shared.changed.notified() => {}
                () = tokio::time::sleep(quiet) => {
                    if self.snapshot() == before {
                        return true;
                    }
                }
            }
            if tokio::time::Instant::now() >= deadline {
                return false;
            }
        }
    }

    fn snapshot(&self) -> (usize, usize, usize) {
        let locked = lock(&self.shared.recording);
        (
            locked.upgrades.len(),
            locked.posts.len(),
            locked.client_frames.iter().map(Vec::len).sum(),
        )
    }
}

impl Drop for Loopback {
    fn drop(&mut self) {
        self.tasks.abort_all();
    }
}

fn note(shared: &Shared, update: impl FnOnce(&mut Recording)) {
    update(&mut lock(&shared.recording));
    shared.changed.notify_waiters();
}

async fn read_head(socket: &mut TcpStream) -> Option<(String, Vec<(String, String)>, Vec<u8>)> {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    let split = loop {
        if buffer.len() > HEAD_CAP {
            return None;
        }
        if let Some(at) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
            break at;
        }
        let read = socket.read(&mut chunk).await.ok()?;
        if read == 0 {
            return None;
        }
        buffer.extend_from_slice(&chunk[..read]);
    };
    let head = String::from_utf8_lossy(&buffer[..split]).into_owned();
    let rest = buffer.split_off(split + 4);
    let mut lines = head.split("\r\n");
    let request_line = lines.next()?.to_owned();
    let mut headers = Vec::new();
    for line in lines {
        let (name, value) = line.split_once(':')?;
        headers.push((name.trim().to_ascii_lowercase(), value.trim().to_owned()));
    }
    Some((request_line, headers, rest))
}

fn header_value<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.as_str())
}

async fn serve_connection(mut socket: TcpStream, shared: Arc<Shared>) {
    let Some((request_line, headers, rest)) = read_head(&mut socket).await else {
        return;
    };
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_owned();
    let path = parts.next().unwrap_or_default().to_owned();
    if header_value(&headers, "upgrade").is_some_and(|v| v.eq_ignore_ascii_case("websocket")) {
        serve_upgrade(socket, shared, method, path, headers).await;
    } else {
        serve_post(socket, shared, method, path, headers, rest).await;
    }
}

async fn serve_post(
    mut socket: TcpStream,
    shared: Arc<Shared>,
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    rest: Vec<u8>,
) {
    let length: usize = header_value(&headers, "content-length")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or_default()
        .min(BODY_CAP);
    let mut body = rest;
    while body.len() < length {
        let mut chunk = [0u8; 8192];
        let Ok(read) = socket.read(&mut chunk).await else {
            return;
        };
        if read == 0 {
            return;
        }
        body.extend_from_slice(&chunk[..read]);
    }
    body.truncate(length);
    let index = lock(&shared.recording).posts.len();
    let script = shared
        .post_scripts
        .get(index.min(shared.post_scripts.len().saturating_sub(1)))
        .cloned()
        .unwrap_or_default();
    note(&shared, |recording| {
        recording.posts.push(RecordedPost {
            request: RecordedRequest {
                method,
                path,
                headers: headers.clone(),
            },
            body,
        });
    });
    let (status, payload, content_type) = if let Some(status) = script.status {
        (status, script.body.unwrap_or_default(), "application/json")
    } else {
        (200, script.sse.unwrap_or_default(), "text/event-stream")
    };
    let mut head = format!(
        "HTTP/1.1 {status} X\r\ncontent-type: {content_type}\r\ntransfer-encoding: chunked\r\n"
    );
    if let Some(extra) = &script.headers {
        for (name, value) in extra {
            if let Some(value) = value.as_str() {
                write!(head, "{name}: {value}\r\n").unwrap_or_else(|e| panic!("write: {e}"));
            }
        }
    }
    head.push_str("\r\n");
    if socket.write_all(head.as_bytes()).await.is_err() {
        return;
    }
    // Write in small pieces: SSE folding must not depend on segmentation.
    for piece in payload.as_bytes().chunks(17) {
        if socket
            .write_all(format!("{:x}\r\n", piece.len()).as_bytes())
            .await
            .is_err()
            || socket.write_all(piece).await.is_err()
            || socket.write_all(b"\r\n").await.is_err()
        {
            return;
        }
    }
    drop(socket.write_all(b"0\r\n\r\n").await);
}

async fn serve_upgrade(
    mut socket: TcpStream,
    shared: Arc<Shared>,
    method: String,
    path: String,
    headers: Vec<(String, String)>,
) {
    let index = lock(&shared.recording).upgrades.len();
    note(&shared, |recording| {
        recording.upgrades.push(RecordedRequest {
            method,
            path,
            headers: headers.clone(),
        });
        recording.client_frames.push(Vec::new());
    });
    let script = shared
        .ws_scripts
        .get(index.min(shared.ws_scripts.len().saturating_sub(1)))
        .cloned()
        .unwrap_or_default();
    if script.fail_message.is_some() {
        // pi's pre-open transport failure: the connection dies mid-handshake.
        return;
    }
    if let Some(status) = script.refuse_status {
        let response = format!("HTTP/1.1 {status} X\r\ncontent-length: 0\r\n\r\n");
        drop(socket.write_all(response.as_bytes()).await);
        return;
    }
    if script.never_open {
        // Hold the socket open without answering until the client gives up.
        let mut sink = Vec::new();
        drop(socket.read_to_end(&mut sink).await);
        return;
    }
    if let Some(delay) = script.open_delay_ms {
        tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
    }
    let key = header_value(&headers, "sec-websocket-key")
        .unwrap_or_default()
        .to_owned();
    let accept = script
        .accept_override
        .clone()
        .unwrap_or_else(|| derive_accept_key(key.as_bytes()));
    let mut response = String::from("HTTP/1.1 101 Switching Protocols\r\n");
    if !script.omit_upgrade {
        response.push_str("upgrade: websocket\r\n");
    }
    if !script.omit_connection {
        response.push_str("connection: upgrade\r\n");
    }
    write!(response, "sec-websocket-accept: {accept}\r\n\r\n")
        .unwrap_or_else(|e| panic!("write: {e}"));
    if socket.write_all(response.as_bytes()).await.is_err() {
        return;
    }
    pump_frames(socket, shared, index, &script).await;
}

/// Speak the scripted frames after the 101 reply: read the client's request
/// frame first, send the script, then close out or drop like the script says.
async fn pump_frames(
    socket: TcpStream,
    shared: Arc<Shared>,
    index: usize,
    script: &ConnectionScript,
) {
    let stream = tokio_tungstenite::WebSocketStream::from_raw_socket(
        socket,
        Role::Server,
        Some(server_config()),
    )
    .await;
    let (mut writer, mut reader) = stream.split();
    let recording_shared = Arc::clone(&shared);
    let reader_task = tokio::spawn(async move {
        while let Some(frame) = reader.next().await {
            let recorded = match frame {
                Ok(Message::Text(text)) => json!({"type":"text","data":text.to_string()}),
                Ok(Message::Binary(bytes)) => json!({"type":"binary","data":bytes.to_vec()}),
                Ok(Message::Ping(bytes)) => json!({"type":"ping","data":bytes.to_vec()}),
                Ok(Message::Pong(bytes)) => json!({"type":"pong","data":bytes.to_vec()}),
                Ok(Message::Close(close)) => close.map_or(
                    json!({"type":"close"}),
                    |close| json!({"type":"close","code":u16::from(close.code),"reason":close.reason.to_string()}),
                ),
                Ok(Message::Frame(_)) | Err(_) => continue,
            };
            note(&recording_shared, |recording| {
                if let Some(frames) = recording.client_frames.get_mut(index) {
                    frames.push(recorded);
                }
            });
        }
    });
    // Scripted frames model server responses: the client's request frame is
    // always read first, so a truncation or close never swallows it into a
    // reset. Bounded in case the send itself failed.
    let first_frame = poll_recording(&shared, std::time::Duration::from_secs(2), |recording| {
        recording
            .client_frames
            .get(index)
            .is_some_and(|frames| !frames.is_empty())
    })
    .await;
    debug_assert!(first_frame, "client never sent its request frame");
    let gap = std::time::Duration::from_millis(script.frame_delay_ms.unwrap_or(1));
    for frame in &script.frames {
        if matches!(frame, FrameScript::Eof) {
            break;
        }
        tokio::time::sleep(gap).await;
        let message = match frame {
            FrameScript::Text { data } => Message::Text(Utf8Bytes::from(data.clone())),
            FrameScript::Binary { data } => Message::Binary(data.clone().into()),
            FrameScript::Ping { data } => Message::Ping(data.clone().unwrap_or_default().into()),
            FrameScript::Close { code, reason } => Message::Close(code.map(|code| {
                tokio_tungstenite::tungstenite::protocol::CloseFrame {
                    code: code.into(),
                    reason: reason.clone().unwrap_or_default().into(),
                }
            })),
            FrameScript::Eof => unreachable!("EOF frames never reach the send loop"),
        };
        if writer.send(message).await.is_err() {
            break;
        }
    }
    drop(writer);
    if script
        .frames
        .iter()
        .any(|frame| matches!(frame, FrameScript::Eof))
    {
        // EOF drops the socket without a close frame. A client close already
        // in flight (the success path closes its turn) is still wire data,
        // so the socket survives until that frame arrives or the grace
        // expires; aborting the reader then releases the last handle and
        // the kernel sends FIN.
        poll_recording(
            &shared,
            std::time::Duration::from_millis(500),
            |recording| {
                recording
                    .client_frames
                    .get(index)
                    .is_some_and(|frames| frames.iter().any(|frame| frame["type"] == "close"))
            },
        )
        .await;
        reader_task.abort();
        drop(reader_task.await);
        return;
    }
    drop(reader_task.await);
}

/// Poll the recording until `predicate` holds or the deadline passes.
async fn poll_recording(
    shared: &Shared,
    timeout: std::time::Duration,
    predicate: impl Fn(&Recording) -> bool,
) -> bool {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if predicate(&lock(&shared.recording)) {
            return true;
        }
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::select! {
            () = shared.changed.notified() => {}
            () = tokio::time::sleep(std::time::Duration::from_millis(5)) => {}
        }
    }
}

fn server_config() -> tokio_tungstenite::tungstenite::protocol::WebSocketConfig {
    let mut config = tokio_tungstenite::tungstenite::protocol::WebSocketConfig::default();
    config.max_message_size = None;
    config.max_frame_size = None;
    config
}
