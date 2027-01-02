// Ported from earendil-works/pi packages/ai/src/api/openai-codex-responses.ts (MIT).
//! Adapter-local reservations, connection lifetimes and session diagnostics.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use serde_json::Value;
use tokio::sync::oneshot;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use super::OpenAiCodexResponsesApi;
use super::websocket::{self, Connection, IdleCommand};
use crate::auth::redact::CredentialRedactor;
use crate::options::{CacheRetention, StreamOptions};

const IDLE: Duration = Duration::from_mins(5);
const MAX_AGE: Duration = Duration::from_mins(45);

/// A snapshot across all accounts using one original session ID.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct OpenAiCodexWebSocketDebugStats {
    /// WebSocket send attempts, including retries.
    pub requests: u64,
    /// Attempts on newly opened connections, including disposable ones.
    pub connections_created: u64,
    /// Attempts on previously used connections.
    pub connections_reused: u64,
    /// Attempts that requested continuation, even on a cache miss.
    pub cached_context_requests: u64,
    /// Payloads with explicit `store: true` (never set by the adapter).
    pub store_true_requests: u64,
    /// Attempts without a previous response ID.
    pub full_context_requests: u64,
    /// Attempts with a previous response ID.
    pub delta_requests: u64,
    /// Input items sent on the last attempt.
    pub last_input_items: usize,
    /// Remaining input items if the last attempt continued a response.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_delta_input_items: Option<usize>,
    /// Previous response ID sent on the last attempt, with header echoes masked.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_previous_response_id: Option<String>,
    /// Transport failures, including failures after start.
    pub websocket_failures: u64,
    /// SSE selections due to a current or previous transport failure.
    pub sse_fallbacks: u64,
    /// Set when subsequent turns will skip the WebSocket until reset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub websocket_fallback_active: Option<bool>,
    /// Last transport error with confidential header values masked.
    #[serde(rename = "lastWebSocketError", skip_serializing_if = "Option::is_none")]
    pub last_websocket_error: Option<String>,
}

#[derive(Clone, Hash, Eq, PartialEq)]
struct Key {
    session: String,
    account: String,
}

struct Idle {
    opened: Instant,
    deadline: Instant,
    url: String,
    cmd: Option<oneshot::Sender<IdleCommand<reqwest::Upgraded>>>,
}

impl Idle {
    fn close(mut self, reason: &'static str) {
        if let Some(cmd) = self.cmd.take() {
            drop(cmd.send(IdleCommand::Close(reason)));
        }
    }
}

struct Entry {
    owner: Arc<CancellationToken>,
    // None reserves the slot for the entire turn, including dialing and retries.
    idle: Option<Box<Idle>>,
}

#[derive(Default)]
struct Pool {
    entries: HashMap<Key, Entry>,
    stats: HashMap<String, OpenAiCodexWebSocketDebugStats>,
}

#[derive(Clone, Default)]
pub(super) struct Sessions(Arc<Mutex<Pool>>);

impl std::fmt::Debug for Sessions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sessions").finish_non_exhaustive()
    }
}

impl OpenAiCodexResponsesApi {
    /// Return this adapter's statistics for an original (unclamped) session ID.
    #[must_use]
    pub fn websocket_debug_stats(
        &self,
        session_id: &str,
    ) -> Option<OpenAiCodexWebSocketDebugStats> {
        self.sessions.lock().stats.get(session_id).cloned()
    }

    /// Forget statistics and sticky SSE selection without closing sockets.
    /// `None` or an empty ID resets every session on this adapter and its clones.
    pub fn reset_websocket_debug_stats(&self, session_id: Option<&str>) {
        let mut pool = self.sessions.lock();
        if let Some(id) = session_id.filter(|id| !id.is_empty()) {
            pool.stats.remove(id);
        } else {
            pool.stats.clear();
        }
    }

    /// Close idle sockets and cancel outstanding reservations for all accounts
    /// in a session. `None` or an empty ID closes all sessions. Statistics and
    /// sticky SSE selection survive until reset.
    pub fn close_websocket_sessions(&self, session_id: Option<&str>) {
        let id = session_id.filter(|id| !id.is_empty());
        let removed: Vec<_> = self
            .sessions
            .lock()
            .entries
            .extract_if(|key, _| id.is_none_or(|id| id == key.session))
            .filter_map(|(_, entry)| {
                entry.owner.cancel();
                entry.idle
            })
            .collect();
        for idle in removed {
            idle.close("debug_close");
        }
    }
}

/// Outcome of attempting to acquire a session WebSocket slot.
pub(super) enum Acquire<'a> {
    Leased(Box<Lease<'a>>),
    StickySse,
    Aborted,
}

impl Sessions {
    fn lock(&self) -> MutexGuard<'_, Pool> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn remove_owned(&self, key: &Key, owner: &Arc<CancellationToken>) -> bool {
        let mut pool = self.lock();
        let owns = pool
            .entries
            .get(key)
            .is_some_and(|entry| Arc::ptr_eq(&entry.owner, owner));
        if owns {
            pool.entries.remove(key);
        }
        drop(pool);
        owns
    }

    /// A contending turn has a session for diagnostics but no right to publish
    /// or evict a connection.
    pub(super) async fn acquire<'a>(
        &'a self,
        base: &'a StreamOptions,
        account: &str,
        url: &str,
        signal: &CancellationToken,
    ) -> Acquire<'a> {
        if signal.is_cancelled() {
            return Acquire::Aborted;
        }
        let mut lease = Lease {
            sessions: self,
            session: base
                .session_id
                .as_deref()
                .filter(|id| !id.is_empty() && base.cache_retention != Some(CacheRetention::None)),
            key: None,
            owner: Arc::new(CancellationToken::new()),
            connection: None,
            reused_deadline: None,
        };
        let Some(session) = lease.session else {
            return Acquire::Leased(Box::new(lease));
        };
        let (key, old) = {
            let mut pool = self.lock();
            if signal.is_cancelled() {
                return Acquire::Aborted;
            }
            if let Some(stats) = pool.stats.get_mut(session)
                && stats.websocket_fallback_active == Some(true)
            {
                stats.sse_fallbacks += 1;
                return Acquire::StickySse;
            }
            let key = Key {
                session: session.to_owned(),
                account: account.to_owned(),
            };
            if let Some(entry) = pool.entries.get(&key)
                && entry.idle.is_none()
            {
                return Acquire::Leased(Box::new(lease));
            }
            let reservation = Entry {
                owner: Arc::clone(&lease.owner),
                idle: None,
            };
            let old = pool.entries.insert(key.clone(), reservation);
            drop(pool);
            (key, old)
        };
        // Install the lease key before awaiting so dropping acquire cleans up
        // the reservation.
        lease.key = Some(key);
        if let Some(idle) = old.and_then(|entry| entry.idle) {
            let deadline = idle.deadline;
            lease.connection = take_reusable(idle, url).await;
            lease.reused_deadline = lease.connection.as_ref().map(|_| deadline);
        }
        if signal.is_cancelled() {
            lease.return_untouched().await;
            return Acquire::Aborted;
        }
        Acquire::Leased(Box::new(lease))
    }
}

async fn take_reusable(mut idle: Box<Idle>, url: &str) -> Option<Connection> {
    if idle.opened.elapsed() >= MAX_AGE {
        idle.close("connection_age_limit");
        return None;
    }
    if Instant::now() >= idle.deadline {
        idle.close("idle_timeout");
        return None;
    }
    if idle.url != url {
        idle.close("done");
        return None;
    }
    let cmd = idle.cmd.take()?;
    let (reply_tx, reply_rx) = oneshot::channel();
    cmd.send(IdleCommand::Take(reply_tx)).ok()?;
    reply_rx.await.ok().flatten()
}

/// A fresh owner identity per acquisition also fences an already-woken idle timer.
pub(super) struct Lease<'a> {
    sessions: &'a Sessions,
    session: Option<&'a str>,
    key: Option<Key>,
    pub owner: Arc<CancellationToken>,
    pub connection: Option<Connection>,
    reused_deadline: Option<Instant>,
}

impl Lease<'_> {
    pub(super) const fn pooled(&self) -> bool {
        self.key.is_some()
    }

    pub(super) async fn release(&mut self, connection: Connection) {
        self.reused_deadline = None;
        self.release_until(connection, Instant::now() + IDLE).await;
    }

    pub(super) async fn return_untouched(&mut self) {
        let deadline = self.reused_deadline.take();
        let Some(mut connection) = self.connection.take() else {
            return;
        };
        if self.owner.is_cancelled() {
            connection.socket.close_async("debug_close").await;
            return;
        }
        let deadline = deadline.unwrap_or_else(|| Instant::now() + IDLE);
        self.release_until(connection, deadline).await;
    }

    async fn release_until(&mut self, mut connection: Connection, deadline: Instant) {
        let Some(key) = self.key.take() else {
            connection.socket.close_async("done").await;
            return;
        };
        if Instant::now() >= deadline {
            self.sessions.remove_owned(&key, &self.owner);
            connection.socket.close_async("idle_timeout").await;
            return;
        }
        if connection.socket.has_unsolicited_data_or_error() {
            self.sessions.remove_owned(&key, &self.owner);
            connection.socket.close_async("done").await;
            return;
        }
        let (cmd_tx, cmd_rx) = oneshot::channel();
        let idle = Box::new(Idle {
            opened: connection.opened,
            deadline,
            url: connection.url.clone(),
            cmd: Some(cmd_tx),
        });
        let installed = {
            let mut pool = self.sessions.lock();
            if let Some(entry) = pool.entries.get_mut(&key)
                && !self.owner.is_cancelled()
                && Arc::ptr_eq(&entry.owner, &self.owner)
            {
                entry.idle = Some(idle);
                true
            } else {
                false
            }
        };
        if !installed {
            connection.socket.close_async("done").await;
            return;
        }
        let weak = Arc::downgrade(&self.sessions.0);
        let evict_key = key;
        let evict_owner = Arc::clone(&self.owner);
        tokio::spawn(websocket::drive_idle(
            connection,
            deadline,
            cmd_rx,
            move || {
                weak.upgrade()
                    .is_some_and(|pool| Sessions(pool).remove_owned(&evict_key, &evict_owner))
            },
        ));
    }

    fn update(&self, record: impl FnOnce(&mut OpenAiCodexWebSocketDebugStats)) {
        if let Some(session) = self.session {
            let mut pool = self.sessions.lock();
            if !self.owner.is_cancelled() {
                record(pool.stats.entry(session.to_owned()).or_default());
            }
        }
    }

    pub(super) fn request(
        &self,
        body: &Value,
        reused: bool,
        cached: bool,
        redactor: &CredentialRedactor,
    ) {
        let mut previous = body
            .get("previous_response_id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .map(str::to_owned);
        if let Some(id) = &mut previous {
            redactor.redact_field(id);
        }
        self.update(|stats| {
            stats.requests += 1;
            stats.connections_reused += u64::from(reused);
            stats.connections_created += u64::from(!reused);
            stats.cached_context_requests += u64::from(cached);
            stats.store_true_requests += u64::from(body.get("store") == Some(&Value::Bool(true)));
            stats.last_input_items = body
                .get("input")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            stats.delta_requests += u64::from(previous.is_some());
            stats.full_context_requests += u64::from(previous.is_none());
            stats.last_delta_input_items = previous.as_ref().map(|_| stats.last_input_items);
            stats.last_previous_response_id = previous;
        });
    }

    pub(super) fn failed(&self, mut message: String, started: bool, redactor: &CredentialRedactor) {
        redactor.redact_field(&mut message);
        self.update(|stats| {
            stats.websocket_failures += 1;
            stats.last_websocket_error = Some(message);
            stats.websocket_fallback_active = Some(true);
            stats.sse_fallbacks += u64::from(!started);
        });
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        if let Some(key) = &self.key {
            self.sessions.remove_owned(key, &self.owner);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::oneshot;
    use tokio::time::Instant;
    use tokio_util::sync::CancellationToken;
    use tokio_websockets::Limits;

    use super::{Acquire, Entry, Idle, Key, Sessions};
    use crate::api::openai_codex_responses::websocket::{Connection, IdleCommand, Socket};
    use crate::auth::redact::CredentialRedactor;
    use crate::options::StreamOptions;

    async fn upgraded_socket() -> (reqwest::Upgraded, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 512];
            assert!(stream.read(&mut buf).await.unwrap() > 0);
            stream
                .write_all(
                    b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n",
                )
                .await
                .unwrap();
            let mut drain = [0u8; 64];
            drop(stream.read(&mut drain).await);
        });
        let response = reqwest::Client::new()
            .get(format!("http://{addr}/"))
            .header(reqwest::header::UPGRADE, "websocket")
            .header(reqwest::header::CONNECTION, "upgrade")
            .send()
            .await
            .unwrap();
        (response.upgrade().await.unwrap(), server)
    }

    #[tokio::test]
    async fn acquire_cancelled_during_take_reusable_restores_connection_and_deadline() {
        let (upgraded, server) = upgraded_socket().await;
        let url = "https://example.invalid/codex";
        let sessions = Sessions::default();
        let key = Key {
            session: String::from("sess"),
            account: String::from("acct"),
        };
        let original_deadline = Instant::now() + Duration::from_secs(120);
        let (cmd_tx, cmd_rx) = oneshot::channel();
        sessions.lock().entries.insert(
            key.clone(),
            Entry {
                owner: Arc::new(CancellationToken::new()),
                idle: Some(Box::new(Idle {
                    opened: Instant::now(),
                    deadline: original_deadline,
                    url: String::from(url),
                    cmd: Some(cmd_tx),
                })),
            },
        );
        let base = StreamOptions {
            session_id: Some(String::from("sess")),
            ..StreamOptions::default()
        };
        let signal = CancellationToken::new();
        let mut acquire = std::pin::pin!(sessions.acquire(&base, "acct", url, &signal));
        let reply_tx = tokio::select! {
            _ = &mut acquire => None,
            cmd = cmd_rx => match cmd.unwrap() {
                IdleCommand::Take(reply_tx) => Some(reply_tx),
                IdleCommand::Close(_) => None,
            },
        }
        .expect("acquire must wait for IdleCommand::Take");
        signal.cancel();
        let conn = Connection {
            socket: Socket::new(upgraded, Limits::default()),
            opened: Instant::now(),
            url: String::from(url),
            handshake: CredentialRedactor::unconfigured(),
            continuation: None,
        };
        assert!(reply_tx.send(Some(conn)).is_ok(), "reply channel open");
        assert!(
            matches!(acquire.await, Acquire::Aborted),
            "acquire must abort after cancellation"
        );

        let restored_deadline = sessions
            .lock()
            .entries
            .get(&key)
            .and_then(|entry| entry.idle.as_ref())
            .map(|idle| idle.deadline);
        assert_eq!(restored_deadline, Some(original_deadline));

        let fresh = CancellationToken::new();
        let leased = match sessions.acquire(&base, "acct", url, &fresh).await {
            Acquire::Leased(lease) => Some(lease),
            Acquire::StickySse | Acquire::Aborted => None,
        };
        let mut lease = leased.expect("restored socket acquirable");
        let mut restored_conn = lease.connection.take().expect("restored connection");
        restored_conn.socket.close_async("done").await;
        server.await.unwrap();
    }
}
