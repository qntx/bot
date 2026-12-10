//! Shared replay helpers for harness vectors.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::model::{ModelThinkingLevel, ThinkingLevel};
use ovo_harness::SessionEvent;
use ovo_testkit::faux::{
    FauxModelDefinition, FauxOptions, FauxProvider, FauxResponseStep, FauxTokenSize, faux_provider,
};
use ovo_testkit::support::js_value_eq;
use serde_json::{Map, Value, json};

/// `scenarioRoot` in generate-harness.ts: the scenario root is exactly 128
/// characters long on every machine (a padding directory inside the mkdtemp
/// dir), because faux prompt-token usage counts the cwd characters inside
/// the system prompt.
pub(super) fn padded_root(temp: &Path) -> PathBuf {
    let dir_len = temp.to_string_lossy().len();
    let padding = 128usize
        .checked_sub(dir_len + 1)
        .filter(|p| *p >= 1)
        .expect("scenario root base is too long for 128 characters");
    let root = temp.join("r".repeat(padding));
    std::fs::create_dir(&root).expect("padding dir");
    root
}

pub(super) struct TokioSpawn;

impl ovo_agent::Spawn for TokioSpawn {
    fn spawn(&self, task: futures::future::BoxFuture<'static, ()>) {
        tokio::spawn(task);
    }
}

pub(super) struct VectorSources {
    now: Mutex<i64>,
    counter: Mutex<u64>,
    ids: Mutex<std::collections::VecDeque<String>>,
}

impl VectorSources {
    pub(super) fn new(now: i64, ids: std::collections::VecDeque<String>) -> Self {
        Self {
            now: Mutex::new(now),
            counter: Mutex::new(0),
            ids: Mutex::new(ids),
        }
    }

    pub(super) fn set_now(&self, now: i64) {
        *self.now.lock().expect("now") = now;
    }
}

impl ovo_session::Sources for VectorSources {
    fn now_ms(&self) -> i64 {
        *self.now.lock().expect("now")
    }

    fn random_uuid(&self) -> String {
        let n = {
            let mut counter = self.counter.lock().expect("counter");
            *counter += 1;
            *counter
        };
        format!("{n:08x}-0000-4000-8000-{n:012x}")
    }

    fn uuid_v7(&self) -> String {
        self.ids
            .lock()
            .expect("session ids")
            .pop_front()
            .expect("vector session id")
    }
}

pub(super) fn strings(value: &Value, key: &str) -> Vec<String> {
    value
        .get(key)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect()
}

pub(super) fn thinking(text: Option<&str>) -> Option<ThinkingLevel> {
    match text? {
        "minimal" => Some(ThinkingLevel::Minimal),
        "low" => Some(ThinkingLevel::Low),
        "medium" => Some(ThinkingLevel::Medium),
        "high" => Some(ThinkingLevel::High),
        "xhigh" => Some(ThinkingLevel::Xhigh),
        "max" => Some(ThinkingLevel::Max),
        _ => None,
    }
}

pub(super) fn thinking_wire(level: ModelThinkingLevel) -> String {
    serde_json::to_value(level)
        .expect("thinking level")
        .as_str()
        .expect("thinking level string")
        .to_owned()
}

pub(super) fn normalize_root(value: &Value, root: &str) -> Value {
    match value {
        Value::String(text) => Value::String(text.replace(root, "$ROOT")),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| normalize_root(item, root))
                .collect(),
        ),
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, item)| (key.replace(root, "$ROOT"), normalize_root(item, root)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// durationMs presence is itself wall-clock dependent (lazy.ts L71 stamps
/// the message before event-stream.ts L98 creates the stream clock whose
/// L127 gate decides whether durationMs is written): when the expected side
/// carries a numeric durationMs and the actual side omits it, insert the
/// value the mask will zero anyway.
pub(super) fn align_duration_presence(actual: &mut Value, expected: &Value) {
    match (actual, expected) {
        (Value::Object(actual_map), Value::Object(expected_map)) => {
            if expected_map.get("durationMs").is_some_and(Value::is_number)
                && !actual_map.contains_key("durationMs")
            {
                actual_map.insert(String::from("durationMs"), Value::from(0));
            }
            for (key, actual_child) in actual_map.iter_mut() {
                if let Some(expected_child) = expected_map.get(key) {
                    align_duration_presence(actual_child, expected_child);
                }
            }
        }
        (Value::Array(actual_items), Value::Array(expected_items)) => {
            for (actual_child, expected_child) in actual_items.iter_mut().zip(expected_items.iter())
            {
                align_duration_presence(actual_child, expected_child);
            }
        }
        _ => {}
    }
}

pub(super) fn mask_wall_clock(value: &Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.iter().map(mask_wall_clock).collect()),
        Value::Object(object) => {
            let role = object.get("role").and_then(Value::as_str);
            let stop = object.get("stopReason").and_then(Value::as_str);
            let mask_timestamp = role == Some("toolResult")
                || (role == Some("assistant") && matches!(stop, Some("aborted" | "error")))
                || (role == Some("system") && !object.contains_key("sections"));
            let mut out = Map::new();
            for (key, item) in object {
                let masked = if key == "durationMs" && item.is_number() {
                    Value::from(0)
                } else if key == "wall_time_seconds" && item.is_number() {
                    // Same wall-clock parity class: ovo-tools measures with a
                    // tokio Instant (bash.rs started_at.elapsed), which paused
                    // test time does not advance.
                    Value::from(0)
                } else if key == "timestamp" && item.is_number() && mask_timestamp {
                    Value::from(0)
                } else {
                    mask_wall_clock(item)
                };
                out.insert(key.clone(), masked);
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

pub(super) fn has_masked_field(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().any(has_masked_field),
        Value::Object(object) => {
            let role = object.get("role").and_then(Value::as_str);
            let stop = object.get("stopReason").and_then(Value::as_str);
            let object_timestamp = object.get("timestamp").is_some_and(Value::is_number)
                && (role == Some("toolResult")
                    || (role == Some("assistant") && matches!(stop, Some("aborted" | "error")))
                    || (role == Some("system") && !object.contains_key("sections")));
            object_timestamp
                || object.iter().any(|(key, item)| {
                    (key == "durationMs" && item.is_number())
                        || (key == "wall_time_seconds" && item.is_number())
                        || has_masked_field(item)
                })
        }
        _ => false,
    }
}

pub(super) fn json_diff_path(left: &Value, right: &Value, path: &str) -> Option<String> {
    if js_value_eq(left, right) {
        return None;
    }
    match (left, right) {
        (Value::Object(a), Value::Object(b)) => {
            let keys = a
                .keys()
                .chain(b.keys())
                .collect::<std::collections::BTreeSet<_>>();
            for key in keys {
                if let Some(found) = json_diff_path(
                    a.get(key).unwrap_or(&Value::Null),
                    b.get(key).unwrap_or(&Value::Null),
                    &format!("{path}.{key}"),
                ) {
                    return Some(found);
                }
            }
            Some(path.to_owned())
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return Some(format!("{path}.len"));
            }
            for (index, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                if let Some(found) = json_diff_path(x, y, &format!("{path}[{index}]")) {
                    return Some(found);
                }
            }
            Some(path.to_owned())
        }
        _ => Some(path.to_owned()),
    }
}

pub(super) fn get_path<'a>(mut value: &'a Value, path: &str) -> Option<&'a Value> {
    for part in path.split('.').skip(1) {
        let (name, index) = part.split_once('[').map_or((part, None), |(name, rest)| {
            (name, rest.trim_end_matches(']').parse::<usize>().ok())
        });
        if !name.is_empty() {
            value = value.get(name)?;
        }
        if let Some(index) = index {
            value = value.get(index)?;
        }
    }
    Some(value)
}

pub(super) fn assert_json_equal(case: &str, actual: &Value, expected: &Value) {
    if js_value_eq(actual, expected) {
        return;
    }
    let path = json_diff_path(actual, expected, "$").unwrap_or_else(|| "$".to_owned());
    let report = json!({
        "case": case,
        "path": path,
        "actual": get_path(actual, &path).cloned().unwrap_or(Value::Null),
        "expected": get_path(expected, &path).cloned().unwrap_or(Value::Null),
        "actualFull": actual,
        "expectedFull": expected,
    });
    std::fs::write(
        "/tmp/ovo-harness-vector-mismatch.json",
        ovo_ai::json::to_string_pretty(&report).expect("report"),
    )
    .expect("write report");
    panic!("{case}: mismatch at {path}; report /tmp/ovo-harness-vector-mismatch.json");
}

pub(super) fn record_event(event: &SessionEvent) -> Option<Value> {
    if matches!(event, SessionEvent::ToolExecutionUpdate { .. }) {
        return None;
    }
    let mut value = serde_json::to_value(event).expect("event json");
    if matches!(event, SessionEvent::MessageUpdate { .. })
        && let Some(object) = value.as_object_mut()
    {
        object.shift_remove("message");
        if let Some(update) = object
            .get_mut("assistantMessageEvent")
            .and_then(Value::as_object_mut)
        {
            update.shift_remove("partial");
        }
    }
    Some(value)
}

pub(super) fn faux_for(input: &Value) -> FauxProvider {
    let models = input
        .get("models")
        .and_then(Value::as_array)
        .expect("models")
        .iter()
        .map(|model| FauxModelDefinition {
            id: model
                .get("id")
                .and_then(Value::as_str)
                .expect("model id")
                .to_owned(),
            name: model.get("name").and_then(Value::as_str).map(str::to_owned),
            reasoning: model
                .get("reasoning")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            context_window: model
                .get("contextWindow")
                .and_then(Value::as_u64)
                .unwrap_or(128_000),
            max_tokens: model
                .get("maxTokens")
                .and_then(Value::as_u64)
                .unwrap_or(16_384),
            input: model.get("input").and_then(Value::as_array).map(|input| {
                input
                    .iter()
                    .filter_map(|entry| match entry.as_str() {
                        Some("text") => Some(ovo_ai::types::model::ModelInputModality::Text),
                        Some("image") => Some(ovo_ai::types::model::ModelInputModality::Image),
                        _ => None,
                    })
                    .collect()
            }),
        })
        .collect();
    faux_provider(FauxOptions {
        api: Some("faux-harness".to_owned()),
        provider: Some("faux".to_owned()),
        models,
        tokens_per_second: input.get("tokensPerSecond").and_then(Value::as_f64),
        token_size: Some(FauxTokenSize {
            min: Some(4),
            max: Some(4),
        }),
        auth: Some(input.get("auth").and_then(Value::as_bool).unwrap_or(true)),
        frozen_now_ms: input.get("t0").and_then(Value::as_i64),
        ..FauxOptions::default()
    })
    .expect("faux")
}

pub(super) fn request_recorder(
    responses: &[Value],
    requests: &Arc<Mutex<Vec<Value>>>,
) -> Vec<FauxResponseStep> {
    responses
        .iter()
        .map(|scripted| {
            let message: AssistantMessage =
                serde_json::from_value(scripted.clone()).expect("scripted assistant");
            let requests = Arc::clone(requests);
            FauxResponseStep::Factory(Box::new(move |context, options, _state, _model| {
                let mut object = Map::new();
                if let Some(reasoning) = options.reasoning {
                    object.insert(
                        "reasoning".to_owned(),
                        serde_json::to_value(reasoning).expect("reasoning"),
                    );
                }
                if let Some(session_id) = &options.base.session_id {
                    object.insert("sessionId".to_owned(), json!(session_id));
                }
                requests.lock().expect("requests").push(json!({
                    "context": {"messages": context.messages()},
                    "options": Value::Object(object),
                }));
                let message = message.clone();
                Box::pin(async move { Ok(message) })
            }))
        })
        .collect()
}

pub(super) fn session_lines(path: &Path) -> Vec<(String, Value)> {
    std::fs::read_to_string(path)
        .expect("session file")
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            (
                line.to_owned(),
                ovo_ai::json::from_str::<Value>(line).expect("session line json"),
            )
        })
        .collect()
}

pub(super) fn sorted_session_files(dir: &Path) -> Vec<String> {
    let mut files = std::fs::read_dir(dir)
        .expect("sessions dir")
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.len() > 6 && name[name.len() - 6..].eq_ignore_ascii_case(".jsonl"))
        .collect::<Vec<_>>();
    files.sort();
    files
}
