// Ported from earendil-works/pi packages/coding-agent/src/core/agent-session.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/cache-stats.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/usage-totals.ts (MIT).
//! `getSessionStats` and `getContextUsage` (agent-session.ts L4424-L4521)
//! plus the `usage-totals.ts` accumulation rules.

use std::collections::BTreeMap;
use std::sync::Arc;

use ovo_agent::AgentMessage;
use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::usage::Usage;
use ovo_session::{Entry, EntryError, EntryKind, SessionManager};
use serde_json::Value;

use super::AgentSession;
use crate::writer::WriteError;

/// Token totals of one `SessionStats`; serializes like upstream's
/// `tokens` object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct TokenTotals {
    /// Input (non-cached) tokens.
    pub input: u64,
    /// Output tokens.
    pub output: u64,
    /// Cache-read tokens.
    pub cache_read: u64,
    /// Cache-write tokens.
    pub cache_write: u64,
    /// Sum of the four component counts.
    pub total: u64,
}

/// `getContextUsage` result; `tokens`/`percent` serialize as null when
/// unknown (right after compaction).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct ContextUsage {
    /// Current context tokens, null when unknown.
    pub tokens: Option<u64>,
    /// The model's context window.
    pub context_window: u64,
    /// `tokens / contextWindow * 100`, null when unknown.
    pub percent: Option<f64>,
}

/// `getSessionStats` result; serializes like upstream's `SessionStats`.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct SessionStats {
    /// Session file path when persisted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_file: Option<String>,
    /// Session id.
    pub session_id: String,
    /// User message count over every entry in file order.
    pub user_messages: u64,
    /// Assistant message count.
    pub assistant_messages: u64,
    /// Tool-call content block count over all assistant messages.
    pub tool_calls: u64,
    /// Tool-result message count.
    pub tool_results: u64,
    /// All `message` entries.
    pub total_messages: u64,
    /// Token totals.
    pub tokens: TokenTotals,
    /// Total cost in USD.
    pub cost: f64,
    /// Current context usage, absent without a model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_usage: Option<ContextUsage>,
}

/// A counted cache miss on one assistant message.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct CacheMiss {
    /// Prompt tokens repeated from the previous request but not read from cache.
    pub missed_tokens: u64,
    /// Extra dollars paid versus a full cache hit.
    pub missed_cost: f64,
    /// Milliseconds since the request that last refreshed the cache.
    pub idle_ms: u64,
    /// Whether the served model changed since that request.
    pub model_changed: bool,
}

/// Cache waste over the current session branch, keyed by entry id.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct CacheWaste {
    /// Total repeated prompt tokens that were not read from cache.
    pub missed_tokens: u64,
    /// Total extra cost in USD.
    pub missed_cost: f64,
    /// Counted misses by session entry id.
    pub misses: BTreeMap<String, CacheMiss>,
}

/// Why cache-waste scanning failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CacheWasteError {
    /// Access through the serialized session writer failed.
    #[error("{0}")]
    Write(#[from] WriteError),
    /// A cache-relevant entry is malformed.
    #[error("cache accounting entry is malformed: {0}")]
    MalformedEntry(#[from] EntryError),
    /// Token accounting cannot be represented in the public `u64` totals.
    #[error("cache accounting token count overflowed")]
    TokenOverflow,
}

const NOISE_FLOOR_TOKENS: u128 = 1_024;

struct PreviousRequest {
    prompt_tokens: u128,
    model_key: String,
    timestamp: i64,
    reported_cache: bool,
}

fn prompt_tokens(usage: &Usage) -> u128 {
    u128::from(usage.input) + u128::from(usage.cache_read) + u128::from(usage.cache_write)
}

fn served_model_key(message: &AssistantMessage) -> String {
    format!(
        "{}/{}",
        message.provider.as_str(),
        message.response_model.as_deref().unwrap_or(&message.model)
    )
}

const fn has_cache_activity(usage: &Usage) -> bool {
    usage.cache_read > 0 || usage.cache_write > 0
}

fn as_previous_request(
    message: &AssistantMessage,
    reported_cache: bool,
) -> Option<PreviousRequest> {
    let tokens = prompt_tokens(&message.usage);
    if tokens == 0 {
        return None;
    }
    Some(PreviousRequest {
        prompt_tokens: tokens,
        model_key: served_model_key(message),
        timestamp: message.timestamp,
        reported_cache: reported_cache || has_cache_activity(&message.usage),
    })
}

const fn idle_ms(now: i64, then: i64) -> u64 {
    if now <= then { 0 } else { now.abs_diff(then) }
}

fn js_nonnegative(value: f64) -> f64 {
    if value.is_nan() || value > 0.0 {
        value
    } else {
        0.0
    }
}

fn detect_miss(
    previous: Option<&PreviousRequest>,
    message: &AssistantMessage,
    models: &ovo_ai::models::Models,
) -> Result<Option<CacheMiss>, CacheWasteError> {
    let usage = &message.usage;
    let tokens = prompt_tokens(usage);
    let Some(previous) = previous else {
        return Ok(None);
    };
    if tokens == 0 || (!has_cache_activity(usage) && !previous.reported_cache) {
        return Ok(None);
    }

    let repeatable = previous.prompt_tokens.min(tokens);
    let cache_read = u128::from(usage.cache_read);
    if repeatable <= cache_read {
        return Ok(None);
    }
    let missed_tokens_wide = repeatable - cache_read;
    if missed_tokens_wide <= NOISE_FLOOR_TOKENS {
        return Ok(None);
    }
    let missed_tokens =
        u64::try_from(missed_tokens_wide).map_err(|_| CacheWasteError::TokenOverflow)?;

    let paid_tokens = u128::from(usage.input) + u128::from(usage.cache_write);
    let paid_per_token = (usage.cost.input + usage.cost.cache_write) / paid_tokens as f64;
    let read_per_token = if usage.cache_read > 0 {
        usage.cost.cache_read / usage.cache_read as f64
    } else {
        models
            .get_model(message.provider.as_str(), &message.model)
            .map_or(0.0, |model| model.cost.cache_read)
            / 1_000_000.0
    };
    let premium = js_nonnegative(paid_per_token - read_per_token);
    Ok(Some(CacheMiss {
        missed_tokens,
        missed_cost: missed_tokens as f64 * premium,
        idle_ms: idle_ms(message.timestamp, previous.timestamp),
        model_changed: served_model_key(message) != previous.model_key,
    }))
}

fn compute_cache_waste(
    manager: &SessionManager,
    models: &ovo_ai::models::Models,
) -> Result<CacheWaste, CacheWasteError> {
    let mut previous: Option<PreviousRequest> = None;
    let mut waste = CacheWaste::default();
    for entry in manager.session().branch_path(None) {
        let kind = match entry.entry_type() {
            Some("compaction" | "branch_summary") => {
                previous = None;
                continue;
            }
            Some("usage" | "message") => entry.kind()?,
            _ => continue,
        };
        match kind {
            EntryKind::Usage {
                kind: "cache_warm",
                provider,
                model,
                usage,
                ..
            } => {
                let timestamp = entry
                    .timestamp_ms()
                    .ok_or_else(|| EntryError::MalformedField {
                        entry_type: "usage".to_owned(),
                        field: "timestamp",
                        source: None,
                    })?;
                let tokens = prompt_tokens(&usage);
                if tokens > 0 {
                    previous = Some(PreviousRequest {
                        prompt_tokens: tokens,
                        model_key: format!("{provider}/{model}"),
                        timestamp,
                        reported_cache: true,
                    });
                }
            }
            EntryKind::Message(AgentMessage::Assistant(message)) => {
                if let Some(miss) = detect_miss(previous.as_ref(), &message, models)? {
                    waste.missed_tokens = waste
                        .missed_tokens
                        .checked_add(miss.missed_tokens)
                        .ok_or(CacheWasteError::TokenOverflow)?;
                    waste.missed_cost += miss.missed_cost;
                    let id = entry.id().ok_or(EntryError::MissingId)?;
                    waste.misses.insert(id.to_owned(), miss);
                }
                let reported_cache = previous.as_ref().is_some_and(|prev| prev.reported_cache);
                if let Some(request) = as_previous_request(&message, reported_cache) {
                    previous = Some(request);
                }
            }
            _ => {}
        }
    }
    Ok(waste)
}

fn usage_of(value: Option<&Value>) -> Option<Usage> {
    value.and_then(crate::compaction::estimate::parse_usage_value)
}

fn count_tool_calls(content: &[Value]) -> u64 {
    content
        .iter()
        .filter(|block| block.get("type").and_then(Value::as_str) == Some("toolCall"))
        .count() as u64
}

#[derive(Default)]
struct Accumulator {
    user_messages: u64,
    assistant_messages: u64,
    tool_calls: u64,
    tool_results: u64,
    totals: TokenTotals,
    cost: f64,
}

impl Accumulator {
    fn add_usage(&mut self, usage: &Usage) {
        self.totals.input = self.totals.input.saturating_add(usage.input);
        self.totals.output = self.totals.output.saturating_add(usage.output);
        self.totals.cache_read = self.totals.cache_read.saturating_add(usage.cache_read);
        self.totals.cache_write = self.totals.cache_write.saturating_add(usage.cache_write);
        self.cost += usage.cost.total;
    }

    fn add_message(&mut self, message: &Value) {
        match message.get("role").and_then(Value::as_str) {
            Some("user") => self.user_messages += 1,
            Some("toolResult") => {
                self.tool_results += 1;
                if let Some(usage) = message_usage(message) {
                    self.add_usage(&usage);
                }
            }
            Some("assistant") => {
                self.assistant_messages += 1;
                if let Some(content) = message.get("content").and_then(Value::as_array) {
                    self.tool_calls += count_tool_calls(content);
                }
                if let Some(usage) = message_usage(message) {
                    self.add_usage(&usage);
                }
            }
            _ => {}
        }
    }
}

fn entry_usage(entry: &Entry) -> Option<Usage> {
    usage_of(entry.as_map().get("usage"))
}

fn message_usage(message: &Value) -> Option<Usage> {
    usage_of(message.get("usage"))
}

/// `getContextUsage` for the entries of one session. `context_window` is
/// the limits model's window; `None` without a model.
fn context_usage(manager: &SessionManager, context_window: Option<u64>) -> Option<ContextUsage> {
    let window = context_window.filter(|window| *window > 0)?;

    // After compaction, the last assistant usage reflects pre-compaction
    // context size. Only usage from an assistant that responded after the
    // latest compaction is trusted; without one the count is unknown until
    // the next response.
    let projection = manager.session().build_session_projection();
    let branch = manager.session().branch_path(None);
    if let Some(compaction) = ovo_session::latest_compaction(&branch) {
        let projected_assistants: std::collections::HashSet<&str> = projection
            .entries
            .iter()
            .filter(|entry| {
                entry.messages.iter().any(|message| {
                    crate::compaction::estimate::usage_from_raw(message.as_map()).is_some()
                })
            })
            .filter_map(|entry| entry.source.id())
            .collect();
        let compaction_index = branch
            .iter()
            .position(|entry| entry.id() == compaction.id())
            .unwrap_or(0);
        let has_post_compaction_usage =
            branch
                .iter()
                .skip(compaction_index.saturating_add(1))
                .any(|entry| {
                    entry
                        .id()
                        .is_some_and(|id| projected_assistants.contains(id))
                });
        if !has_post_compaction_usage {
            return Some(ContextUsage {
                tokens: None,
                context_window: window,
                percent: None,
            });
        }
    }

    let estimate =
        crate::compaction::estimate::estimate_projected_context_tokens(&projection, &branch);
    #[expect(
        clippy::cast_precision_loss,
        reason = "upstream computes percent in f64 over the same integer values"
    )]
    let percent = (estimate.tokens as f64 / window as f64) * 100.0;
    Some(ContextUsage {
        tokens: Some(estimate.tokens),
        context_window: window,
        percent: Some(percent),
    })
}

fn compute_stats(manager: &SessionManager, context_window: Option<u64>) -> SessionStats {
    let mut acc = Accumulator::default();
    let mut total_messages = 0_u64;

    for entry in manager.session().entries() {
        match entry.entry_type() {
            Some("usage" | "branch_summary" | "compaction") => {
                if let Some(usage) = entry_usage(entry) {
                    acc.add_usage(&usage);
                }
            }
            Some("message") => {
                total_messages += 1;
                let Some(message) = entry.as_map().get("message") else {
                    continue;
                };
                acc.add_message(message);
            }
            _ => {}
        }
    }

    SessionStats {
        session_file: manager
            .session_file()
            .map(|file| file.to_string_lossy().into_owned()),
        session_id: manager.session().session_id().to_owned(),
        user_messages: acc.user_messages,
        assistant_messages: acc.assistant_messages,
        tool_calls: acc.tool_calls,
        tool_results: acc.tool_results,
        total_messages,
        tokens: TokenTotals {
            total: acc
                .totals
                .input
                .saturating_add(acc.totals.output)
                .saturating_add(acc.totals.cache_read)
                .saturating_add(acc.totals.cache_write),
            ..acc.totals
        },
        cost: acc.cost,
        context_usage: context_usage(manager, context_window),
    }
}

impl AgentSession {
    /// Cache waste over the current branch: repeated prompt tokens that were
    /// re-billed instead of read from cache.
    ///
    /// # Errors
    /// Returns [`CacheWasteError::Write`] if serialized session access fails,
    /// [`CacheWasteError::MalformedEntry`] when a cache-relevant entry cannot
    /// be decoded, and [`CacheWasteError::TokenOverflow`] when token accounting
    /// exceeds the public `u64` representation.
    pub async fn cache_waste(&self) -> Result<CacheWaste, CacheWasteError> {
        let models = Arc::clone(self.models());
        self.read_session(move |session| compute_cache_waste(session, &models))
            .await?
    }

    /// `getSessionStats`: message counts and usage totals over every entry
    /// in file order, plus the current context usage.
    ///
    /// # Errors
    /// Returns [`WriteError::Closed`] if the session writer has stopped.
    pub async fn session_stats(&self) -> Result<SessionStats, WriteError> {
        let window = self.model().map(|model| model.context_window);
        self.read_session(move |session| compute_stats(session, window))
            .await
    }

    /// The model registry this session resolves providers against; the
    /// CLI's `--list-models` reads it after runtime creation (main.ts
    /// L955-L968).
    #[must_use]
    pub const fn models(&self) -> &Arc<ovo_ai::models::Models> {
        &self.models
    }
}

#[cfg(test)]
mod tests {
    use ovo_session::{OpenOptions, SessionStore, SystemSources};
    use serde_json::json;

    use super::*;
    use crate::compaction::estimate::estimate_projected_context_tokens;

    #[test]
    fn context_usage_matches_estimate_on_float_integers() {
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join("float-usage.jsonl");
        let rows = [
            json!({
                "type": "session",
                "version": 3,
                "id": "s1",
                "cwd": temp.path(),
                "timestamp": "2026-01-01T00:00:00.000Z"
            }),
            json!({
                "type": "message",
                "id": "u1",
                "parentId": null,
                "timestamp": "2026-01-01T00:00:01.000Z",
                "message": {"role": "user", "content": "hi", "timestamp": 1}
            }),
            json!({
                "type": "message",
                "id": "a1",
                "parentId": "u1",
                "timestamp": "2026-01-01T00:00:02.000Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}],
                    "api": "anthropic-messages",
                    "provider": "anthropic",
                    "model": "claude-sonnet-4-5",
                    "usage": {
                        "input": 50,
                        "output": 10,
                        "cacheRead": 0,
                        "cacheWrite": 0,
                        "totalTokens": 60,
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}
                    },
                    "stopReason": "stop",
                    "timestamp": 2
                }
            }),
            json!({
                "type": "compaction",
                "id": "c1",
                "parentId": "a1",
                "timestamp": "2026-01-01T00:00:03.000Z",
                "summary": "summary",
                "firstKeptEntryId": "a1",
                "tokensBefore": 60
            }),
            json!({
                "type": "message",
                "id": "a2",
                "parentId": "c1",
                "timestamp": "2026-01-01T00:00:04.000Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "after"}],
                    "api": "anthropic-messages",
                    "provider": "anthropic",
                    "model": "claude-sonnet-4-5",
                    "usage": {
                        "input": 100.0,
                        "output": 20.0,
                        "cacheRead": 5.0,
                        "cacheWrite": 0.0,
                        "totalTokens": 125.0,
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}
                    },
                    "stopReason": "stop",
                    "timestamp": 4
                }
            }),
        ];
        let jsonl = rows
            .iter()
            .map(|row| {
                #[expect(
                    clippy::disallowed_methods,
                    reason = "test fixture preserves float-encoded JSON numbers like 100.0"
                )]
                serde_json::to_string(row).expect("row json")
            })
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(&path, format!("{jsonl}\n")).expect("write session");
        let store = SessionStore::new(temp.path().join("agent"), Arc::new(SystemSources));
        let manager = store.open(&path, OpenOptions::default()).expect("open");

        let projection = manager.session().build_session_projection();
        let branch = manager.session().branch_path(None);
        let estimate = estimate_projected_context_tokens(&projection, &branch);
        assert_eq!(estimate.tokens, 125);

        let usage = context_usage(&manager, Some(1_000)).expect("context usage");
        assert_eq!(usage.tokens, Some(estimate.tokens));
        assert_eq!(usage.percent, Some(12.5));

        let stats = compute_stats(&manager, Some(1_000));
        assert_eq!(stats.tokens.input, 150);
        assert_eq!(stats.tokens.output, 30);
        assert_eq!(stats.tokens.cache_read, 5);
        assert_eq!(stats.tokens.total, 185);
    }
}
