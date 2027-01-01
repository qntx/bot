// Ported from earendil-works/pi packages/ai/src/api/openai-codex-responses.ts (MIT).
//! Adapter-local reservations, connection lifetimes and session diagnostics.

use std::collections::HashMap;
use std::future::poll_fn;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use serde_json::Value;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tokio_util::task::AbortOnDropHandle;

use super::OpenAiCodexResponsesApi;
use super::websocket::{self, Connection, WsError};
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

struct Parked {
    connection: Connection,
    controls: usize,
}

impl Parked {
    fn poll(&mut self, cx: &mut Context<'_>) -> Poll<()> {
        websocket::poll_idle(&mut self.connection.socket, &mut self.controls, cx)
    }
}

struct Idle {
    // Only a nonblocking socket poll or an exclusive take holds this lock.
    slot: Arc<Mutex<Option<Parked>>>,
    deadline: Instant,
    task: AbortOnDropHandle<()>,
}

impl Idle {
    fn new(
        connection: Connection,
        sessions: &Sessions,
        key: Key,
        owner: Arc<CancellationToken>,
    ) -> Self {
        let weak = Arc::downgrade(&sessions.0);
        let deadline = Instant::now() + IDLE;
        let slot = Arc::new(Mutex::new(Some(Parked {
            connection,
            controls: 0,
        })));
        let reader = Arc::clone(&slot);
        let task = AbortOnDropHandle::new(tokio::spawn(async move {
            tokio::select! {
                () = tokio::time::sleep_until(deadline) => {},
                () = poll_fn(|cx| Self::service(&reader, cx)) => {},
            }
            if let Some(pool) = weak.upgrade()
                && let Some(idle) = Sessions(pool).remove_owned(&key, &owner)
            {
                idle.close("idle_timeout");
            }
        }));
        Self {
            slot,
            deadline,
            task,
        }
    }

    fn service(reader: &Mutex<Option<Parked>>, cx: &mut Context<'_>) -> Poll<()> {
        let mut slot = reader.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(parked) = slot.as_mut() {
            std::task::ready!(parked.poll(cx));
        }
        // Invalidate before unlocking, even if acquisition already replaced
        // the pool entry and is waiting to take this socket.
        let discarded = slot.take();
        drop(slot);
        drop(discarded);
        Poll::Ready(())
    }

    fn take(&self) -> Option<Parked> {
        self.slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }

    fn close(&self, reason: &str) {
        if let Some(mut parked) = self.take() {
            websocket::close(&mut parked.connection.socket, reason);
        }
    }

    fn acquire(&self, url: &str) -> Option<Connection> {
        let stopped = self.task.is_finished();
        let mut parked = self.take()?;
        let connection = &mut parked.connection;
        if connection.opened.elapsed() >= MAX_AGE {
            websocket::close(&mut connection.socket, "connection_age_limit");
        } else if Instant::now() >= self.deadline || stopped {
            websocket::close(&mut connection.socket, "idle_timeout");
        } else if connection.url == url
            && parked
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        {
            return Some(parked.connection);
        }
        None
    }
}

struct Entry {
    owner: Arc<CancellationToken>,
    // None reserves the slot for the entire turn, including dialing and retries.
    idle: Option<Idle>,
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
    /// sticky SSE selection survive until reset. If close wins before the
    /// owning turn releases its connection, that turn ends with a session
    /// closed error. Disposable connections are not session owners.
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

impl Sessions {
    fn lock(&self) -> MutexGuard<'_, Pool> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn remove_owned(&self, key: &Key, owner: &Arc<CancellationToken>) -> Option<Idle> {
        let mut pool = self.lock();
        if Arc::ptr_eq(&pool.entries.get(key)?.owner, owner) {
            return pool.entries.remove(key)?.idle;
        }
        None
    }

    /// `None` selects sticky SSE. A contending turn has a session for
    /// diagnostics but no right to publish or evict a connection.
    pub(super) fn acquire<'a>(
        &'a self,
        base: &'a StreamOptions,
        account: &str,
        url: &str,
    ) -> Option<Lease<'a>> {
        let mut lease = Lease {
            sessions: self,
            session: base
                .session_id
                .as_deref()
                .filter(|id| !id.is_empty() && base.cache_retention != Some(CacheRetention::None)),
            key: None,
            owner: Arc::new(CancellationToken::new()),
            connection: None,
        };
        let Some(session) = lease.session else {
            return Some(lease);
        };
        let mut pool = self.lock();
        if let Some(stats) = pool.stats.get_mut(session)
            && stats.websocket_fallback_active == Some(true)
        {
            stats.sse_fallbacks += 1;
            return None;
        }
        let key = Key {
            session: session.to_owned(),
            account: account.to_owned(),
        };
        if let Some(entry) = pool.entries.get(&key)
            && entry.idle.is_none()
        {
            return Some(lease);
        }
        let reservation = Entry {
            owner: Arc::clone(&lease.owner),
            idle: None,
        };
        let old = pool.entries.insert(key.clone(), reservation);
        drop(pool);
        lease.key = Some(key);
        if let Some(idle) = old.and_then(|entry| entry.idle) {
            lease.connection = idle.acquire(url);
        }
        Some(lease)
    }
}

/// A fresh owner identity per acquisition also fences an already-woken idle timer.
pub(super) struct Lease<'a> {
    sessions: &'a Sessions,
    session: Option<&'a str>,
    key: Option<Key>,
    pub owner: Arc<CancellationToken>,
    pub connection: Option<Connection>,
}

impl Lease<'_> {
    pub(super) const fn pooled(&self) -> bool {
        self.key.is_some()
    }

    /// Commit the completed turn only if close has not revoked this reservation.
    pub(super) fn release(&mut self, connection: Connection) -> Result<(), WsError> {
        let Some(key) = self.key.take() else {
            return Ok(());
        };
        let mut pool = self.sessions.lock();
        let entry = pool
            .entries
            .get_mut(&key)
            .filter(|entry| Arc::ptr_eq(&entry.owner, &self.owner))
            .ok_or(WsError::SessionClosed)?;
        entry.idle = Some(Idle::new(
            connection,
            self.sessions,
            key,
            Arc::clone(&self.owner),
        ));
        drop(pool);
        Ok(())
    }

    fn update(
        &self,
        record: impl FnOnce(&mut OpenAiCodexWebSocketDebugStats),
    ) -> Result<(), WsError> {
        if let Some(session) = self.session {
            let mut pool = self.sessions.lock();
            if self.owner.is_cancelled() {
                return Err(WsError::SessionClosed);
            }
            record(pool.stats.entry(session.to_owned()).or_default());
        }
        Ok(())
    }

    pub(super) fn request(
        &self,
        body: &Value,
        reused: bool,
        cached: bool,
        redactor: &CredentialRedactor,
    ) -> Result<(), WsError> {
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
        })
    }

    pub(super) fn failed(
        &self,
        mut message: String,
        started: bool,
        redactor: &CredentialRedactor,
    ) -> Result<(), WsError> {
        redactor.redact_field(&mut message);
        self.update(|stats| {
            stats.websocket_failures += 1;
            stats.last_websocket_error = Some(message);
            stats.websocket_fallback_active = Some(true);
            stats.sse_fallbacks += u64::from(!started);
        })
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        if let Some(key) = &self.key {
            self.sessions.remove_owned(key, &self.owner);
        }
    }
}
