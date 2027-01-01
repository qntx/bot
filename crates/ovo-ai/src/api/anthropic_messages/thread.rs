// Ported from earendil-works/pi packages/ai/src/api/anthropic-messages.ts (MIT).
//! Bounded per-session state and request shaping for Anthropic message threads.

use std::collections::{BTreeMap, HashMap};

use serde_json::{Map, Value, json};

use super::convert::{convert_messages, normalize_tool_call_id};
use crate::hash::short_hash;
use crate::transform::transform_messages;
use crate::types::message::{AssistantMessage, Message};
use crate::types::model::Model;

/// Maximum number of session thread entries retained in memory.
const MAX_THREAD_STATE_ENTRIES: usize = 10_000;

/// Thread rejections that a fresh `create` thread can recover from.
const NEW_THREAD_ERRORS: [&str; 4] = [
    "thread_not_found",
    "thread_already_continued",
    "thread_continue_in_flight",
    "thread_fingerprint_mismatch",
];

/// Saved continuation state for one session.
#[derive(Clone, Debug)]
pub(super) enum ThreadEntry {
    /// Last reply ID and prefix fingerprint that the next request may continue.
    Active {
        prefix_count: usize,
        prefix_hash: String,
        reply_id: String,
    },
    /// The endpoint rejected threads for this session.
    Off,
}

/// Prepared thread request body and session identifier.
#[derive(Clone, Debug)]
pub(super) struct ThreadRequest {
    pub(super) session_id: String,
    pub(super) body: Vec<u8>,
}

/// Classification of a thread-related Anthropic HTTP error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ThreadFallback {
    /// Resend the full request with `thread: {"type":"create"}`.
    StartNewThread(&'static str),
    /// Resend the full request without `thread` and disable threads for the session.
    DisableThreads(String),
}

/// LRU-bounded per-session message-thread state.
pub(super) struct ThreadStore {
    entries: HashMap<String, (u64, ThreadEntry)>,
    order: BTreeMap<u64, String>,
    next_gen: u64,
    max_entries: usize,
}

impl std::fmt::Debug for ThreadStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThreadStore")
            .field("len", &self.entries.len())
            .finish_non_exhaustive()
    }
}

impl ThreadStore {
    pub(super) fn new() -> Self {
        Self::with_capacity(MAX_THREAD_STATE_ENTRIES)
    }

    fn with_capacity(max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: BTreeMap::new(),
            next_gen: 0,
            max_entries,
        }
    }

    pub(super) fn set(&mut self, session_id: String, entry: ThreadEntry) {
        if let Some((old_gen, _)) = self.entries.remove(&session_id) {
            self.order.remove(&old_gen);
        }
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1);
        self.order.insert(generation, session_id.clone());
        self.entries.insert(session_id, (generation, entry));
        while self.entries.len() > self.max_entries {
            let Some((_, oldest_session)) = self.order.pop_first() else {
                break;
            };
            self.entries.remove(&oldest_session);
        }
    }

    /// Remove and return an entry so a reply can be continued at most once,
    /// even when concurrent requests race on the same session.
    fn take(&mut self, session_id: &str) -> Option<ThreadEntry> {
        let (generation, entry) = self.entries.remove(session_id)?;
        self.order.remove(&generation);
        Some(entry)
    }

    /// Build a `continue` request when the saved prefix and fixed settings
    /// match, a `create` request otherwise, or `None` when threads are `Off`.
    pub(super) fn prepare(
        &mut self,
        model: &Model,
        session_id: &str,
        params: &Map<String, Value>,
        beta: Option<&str>,
    ) -> Result<Option<ThreadRequest>, String> {
        let matches = match self.entries.get(session_id) {
            Some((_, ThreadEntry::Off)) => return Ok(None),
            Some((
                _,
                ThreadEntry::Active {
                    prefix_count,
                    prefix_hash,
                    ..
                },
            )) => {
                let messages = params
                    .get("messages")
                    .and_then(Value::as_array)
                    .map_or_default(Vec::as_slice);
                messages.len() > *prefix_count
                    && messages.get(..*prefix_count).is_some_and(|prefix| {
                        hash_thread_prefix(model, params, beta, prefix)
                            .is_ok_and(|hash| hash == *prefix_hash)
                    })
            }
            None => false,
        };
        if !matches {
            return create_thread_request(session_id, params).map(Some);
        }
        let Some(ThreadEntry::Active {
            prefix_count,
            reply_id,
            ..
        }) = self.take(session_id)
        else {
            return create_thread_request(session_id, params).map(Some);
        };
        let suffix = params
            .get("messages")
            .and_then(Value::as_array)
            .and_then(|messages| messages.get(prefix_count..))
            .map_or_default(<[Value]>::to_vec);
        let mut body = Map::new();
        let mut wrote_messages = false;
        for (key, value) in params {
            if matches!(key.as_str(), "system" | "tools") {
                continue;
            }
            if key == "messages" {
                body.insert(key.clone(), Value::Array(suffix.clone()));
                wrote_messages = true;
                continue;
            }
            body.insert(key.clone(), value.clone());
        }
        if !wrote_messages {
            body.insert("messages".into(), Value::Array(suffix));
        }
        body.insert(
            "thread".into(),
            json!({ "type": "continue", "previous_message_id": reply_id }),
        );
        Ok(Some(ThreadRequest {
            session_id: session_id.to_owned(),
            body: crate::json::to_vec(&Value::Object(body)).map_err(|e| e.to_string())?,
        }))
    }
}

/// Build `{ ...params, thread: { type: "create" } }` serialized through `ovo_ai::json`.
pub(super) fn create_thread_request(
    session_id: &str,
    params: &Map<String, Value>,
) -> Result<ThreadRequest, String> {
    let mut body = params.clone();
    body.insert("thread".into(), json!({ "type": "create" }));
    Ok(ThreadRequest {
        session_id: session_id.to_owned(),
        body: crate::json::to_vec(&Value::Object(body)).map_err(|e| e.to_string())?,
    })
}

/// Classify whether an HTTP error body is a recoverable thread rejection.
pub(super) fn classify_thread_error(
    status: Option<u16>,
    parsed_body: Option<&Value>,
    raw_sdk_message: &str,
) -> Option<ThreadFallback> {
    let error_code = parsed_body
        .and_then(|value| value.pointer("/error/details/error_code"))
        .and_then(Value::as_str);
    if let Some(code) = error_code {
        if let Some(&matched) = NEW_THREAD_ERRORS.iter().find(|known| **known == code) {
            return Some(ThreadFallback::StartNewThread(matched));
        }
        if code == "thread_unsupported_request" {
            return Some(ThreadFallback::DisableThreads(code.to_owned()));
        }
        return None;
    }
    if status == Some(400) && raw_sdk_message.contains("thread") {
        return Some(ThreadFallback::DisableThreads(String::from("400")));
    }
    None
}

/// Hash fixed request settings and normalized conversation prefix.
pub(super) fn hash_thread_prefix(
    model: &Model,
    params: &Map<String, Value>,
    beta: Option<&str>,
    messages: &[Value],
) -> Result<String, String> {
    let field = |name: &str| params.get(name).cloned().unwrap_or(Value::Null);
    let settings = Value::Array(vec![
        Value::from(model.provider.as_str()),
        Value::from(model.base_url.as_str()),
        field("model"),
        field("system"),
        field("tools"),
        field("thinking"),
        field("output_config"),
        field("tool_choice"),
        Value::from(beta),
        field("fallbacks"),
    ]);
    let mut normalized = messages.to_vec();
    for message in &mut normalized {
        normalize_message(message);
    }
    let settings_json = crate::json::to_string(&settings).map_err(|e| e.to_string())?;
    let conv_json = crate::json::to_string(&normalized).map_err(|e| e.to_string())?;
    Ok(short_hash(&format!("{settings_json}{conv_json}")))
}

// A moving cache marker can turn a plain user message into a text block.
// Normalize only the protocol envelope: tool inputs and other nested JSON
// are application data, even when they use the same field names.
fn normalize_message(message: &mut Value) {
    let Some(message) = message.as_object_mut() else {
        return;
    };
    message.shift_remove("cache_control");
    normalize_content(message);
    if let Some(Value::Array(blocks)) = message.get_mut("content") {
        for block in blocks.iter_mut().filter_map(Value::as_object_mut) {
            if block.get("type").and_then(Value::as_str) == Some("tool_result") {
                normalize_content(block);
            }
        }
    }
}

fn normalize_content(envelope: &mut Map<String, Value>) {
    match envelope.get_mut("content") {
        Some(content @ Value::String(_)) => {
            *content = json!([{ "type": "text", "text": content.take() }]);
        }
        Some(Value::Array(blocks)) => {
            for block in blocks.iter_mut().filter_map(Value::as_object_mut) {
                block.shift_remove("cache_control");
            }
        }
        _ => {}
    }
}

/// Inputs shared when recording a completed assistant reply into `ThreadStore`.
pub(super) struct ThreadReplyContext<'a> {
    pub(super) model: &'a Model,
    pub(super) session_id: &'a str,
    pub(super) params: &'a Map<String, Value>,
    pub(super) beta: Option<&'a str>,
    pub(super) claude_code_tool_names: bool,
    pub(super) allow_empty_signature: bool,
}

/// Convert the completed reply the same way the next request will and record
/// the resulting prefix hash for continuation.
pub(super) fn record_thread_reply(
    store: &std::sync::Mutex<ThreadStore>,
    ctx: &ThreadReplyContext<'_>,
    reply_id: &str,
    reply: AssistantMessage,
) -> Result<(), String> {
    let Some(existing_messages) = ctx.params.get("messages").and_then(Value::as_array) else {
        return Ok(());
    };
    if reply_id.is_empty() {
        return Ok(());
    }
    let transformed = transform_messages(
        &[Message::Assistant(Box::new(reply))],
        ctx.model,
        Some(&|id, _model, _assistant| normalize_tool_call_id(id)),
    );
    let converted = convert_messages(
        &transformed,
        ctx.claude_code_tool_names,
        None,
        ctx.allow_empty_signature,
        None,
        None,
    )?;
    let mut prefix = existing_messages.clone();
    prefix.extend(
        converted
            .messages
            .into_iter()
            .filter(|message| message.get("role").and_then(Value::as_str) == Some("assistant")),
    );
    let prefix_hash = hash_thread_prefix(ctx.model, ctx.params, ctx.beta, &prefix)?;
    let entry = ThreadEntry::Active {
        prefix_count: prefix.len(),
        prefix_hash,
        reply_id: reply_id.to_owned(),
    };
    store
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .set(ctx.session_id.to_owned(), entry);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_model() -> Result<Model, String> {
        serde_json::from_value(json!({
            "id": "claude-test",
            "name": "Test",
            "api": "anthropic-messages",
            "provider": "anthropic",
            "baseUrl": "https://api.anthropic.com",
            "reasoning": true,
            "input": ["text"],
            "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
            "contextWindow": 200_000,
            "maxTokens": 8192
        }))
        .map_err(|e| e.to_string())
    }

    fn active(reply_id: &str) -> ThreadEntry {
        ThreadEntry::Active {
            prefix_count: 1,
            prefix_hash: "h".into(),
            reply_id: reply_id.into(),
        }
    }

    #[test]
    fn thread_store_lru_evicts_oldest_and_hides_debug_ids() -> Result<(), String> {
        let mut store = ThreadStore::with_capacity(MAX_THREAD_STATE_ENTRIES);
        for i in 0..MAX_THREAD_STATE_ENTRIES {
            store.set(format!("sess-{i}"), active(&format!("msg-{i}")));
        }
        // Touch sess-0 so sess-1 becomes oldest.
        store.set("sess-0".into(), active("msg-0-new"));
        store.set("sess-extra".into(), ThreadEntry::Off);

        if store.entries.len() != MAX_THREAD_STATE_ENTRIES {
            return Err(format!(
                "expected cap {MAX_THREAD_STATE_ENTRIES}, got {}",
                store.entries.len()
            ));
        }
        if !store.entries.contains_key("sess-0") {
            return Err("refreshed sess-0 must remain cached".into());
        }
        if store.entries.contains_key("sess-1") {
            return Err("oldest sess-1 must be evicted".into());
        }
        if !matches!(store.entries.get("sess-extra"), Some((_, ThreadEntry::Off))) {
            return Err("Off entry must be stored".into());
        }
        let debug = format!("{store:?}");
        if debug.contains("sess-0") || debug.contains("msg-0-new") {
            return Err(format!("Debug leaked thread identifiers: {debug}"));
        }
        Ok(())
    }

    #[test]
    fn prefix_hash_ignores_cache_control_and_string_block_shape() -> Result<(), String> {
        let model = test_model()?;
        let params = Map::from_iter([
            ("model".into(), Value::from("claude-test")),
            ("system".into(), json!([{ "type": "text", "text": "sys" }])),
        ]);
        let beta = Some("message-threads-2026-08-12");
        let block_msg = vec![json!({
            "role": "user",
            "content": [{ "type": "text", "text": "hi", "cache_control": { "type": "ephemeral" } }]
        })];
        let str_msg = vec![json!({ "role": "user", "content": "hi" })];
        let h1 = hash_thread_prefix(&model, &params, beta, &block_msg)?;
        let h2 = hash_thread_prefix(&model, &params, beta, &str_msg)?;
        if h1 != h2 {
            return Err(format!("expected equal hashes, got {h1} != {h2}"));
        }
        let mut changed_params = params;
        changed_params.insert("fallbacks".into(), json!([{ "model": "claude-fb" }]));
        let h3 = hash_thread_prefix(&model, &changed_params, beta, &str_msg)?;
        if h3 == h1 {
            return Err("fallbacks change must alter prefix hash".into());
        }
        Ok(())
    }
}
