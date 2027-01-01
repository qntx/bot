// Ported from earendil-works/pi packages/ai/src/api/openai-codex-responses.ts (MIT).
//! Adapter-local reservations, connection lifetimes and session diagnostics.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use serde_json::Value;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tokio_util::task::AbortOnDropHandle;

use super::OpenAiCodexResponsesApi;
use super::websocket::{self, Connection};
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
    connection: Connection,
    deadline: Instant,
    timer: AbortOnDropHandle<()>,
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
        for mut idle in removed {
            websocket::close(&mut idle.connection.socket, "debug_close");
        }
    }
}

impl Sessions {
    fn lock(&self) -> MutexGuard<'_, Pool> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn remove_owned(&self, key: &Key, owner: &Arc<CancellationToken>) -> Option<Box<Idle>> {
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
        if let Some(mut idle) = old.and_then(|entry| entry.idle) {
            if idle.connection.opened.elapsed() >= MAX_AGE {
                websocket::close(&mut idle.connection.socket, "connection_age_limit");
            } else if Instant::now() >= idle.deadline || idle.timer.is_finished() {
                websocket::close(&mut idle.connection.socket, "idle_timeout");
            } else if idle.connection.reusable(url) {
                lease.connection = Some(idle.connection);
            }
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

    pub(super) fn release(&mut self, connection: Connection) {
        let Some(key) = self.key.take() else { return };
        let timer_key = key.clone();
        let weak = Arc::downgrade(&self.sessions.0);
        let owner = Arc::clone(&self.owner);
        let deadline = Instant::now() + IDLE;
        let timer = AbortOnDropHandle::new(tokio::spawn(async move {
            tokio::time::sleep_until(deadline).await;
            if let Some(pool) = weak.upgrade()
                && let Some(mut idle) = Sessions(pool).remove_owned(&timer_key, &owner)
            {
                websocket::close(&mut idle.connection.socket, "idle_timeout");
            }
        }));
        let idle = Box::new(Idle {
            connection,
            deadline,
            timer,
        });
        if let Some(entry) = self.sessions.lock().entries.get_mut(&key)
            && Arc::ptr_eq(&entry.owner, &self.owner)
        {
            entry.idle = Some(idle);
        }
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
