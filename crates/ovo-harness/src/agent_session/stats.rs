//! `getSessionStats` and `getContextUsage` (agent-session.ts L4400-L4495)
//! plus the `usage-totals.ts` accumulation rules.

use std::sync::Arc;

use ovo_ai::estimate::calculate_context_tokens;
use ovo_ai::types::usage::Usage;
use ovo_session::{Entry, SessionManager};
use serde_json::Value;

use super::AgentSession;

/// Token totals of one `SessionStats`; serializes like upstream's
/// `tokens` object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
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

fn usage_of(value: Option<&Value>) -> Option<Usage> {
    value.and_then(|usage| serde_json::from_value::<Usage>(usage.clone()).ok())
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
        self.totals.input += usage.input;
        self.totals.output += usage.output;
        self.totals.cache_read += usage.cache_read;
        self.totals.cache_write += usage.cache_write;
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
                    let map = message.as_map();
                    let stop = map.get("stopReason").and_then(Value::as_str);
                    map.get("role").and_then(Value::as_str) == Some("assistant")
                        && !matches!(stop, Some("aborted" | "error"))
                        && usage_of(map.get("usage"))
                            .is_some_and(|usage| calculate_context_tokens(&usage) > 0)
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
            total: acc.totals.input
                + acc.totals.output
                + acc.totals.cache_read
                + acc.totals.cache_write,
            ..acc.totals
        },
        cost: acc.cost,
        context_usage: context_usage(manager, context_window),
    }
}

impl AgentSession {
    /// `getSessionStats`: message counts and usage totals over every entry
    /// in file order, plus the current context usage.
    pub async fn session_stats(&self) -> SessionStats {
        let window = self.model().map(|model| model.context_window);
        self.shared
            .writer
            .read(move |session| compute_stats(session, window))
            .await
            .unwrap_or_else(|| SessionStats {
                session_file: self
                    .session_file()
                    .map(|f| f.to_string_lossy().into_owned()),
                session_id: self.session_id(),
                user_messages: 0,
                assistant_messages: 0,
                tool_calls: 0,
                tool_results: 0,
                total_messages: 0,
                tokens: TokenTotals::default(),
                cost: 0.0,
                context_usage: None,
            })
    }

    /// The model registry this session resolves providers against; the
    /// CLI's `--list-models` reads it after runtime creation (main.ts
    /// L955-L968).
    #[must_use]
    pub const fn models(&self) -> &Arc<ovo_ai::models::Models> {
        &self.models
    }
}
