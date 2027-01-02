//! Shared replay helpers for harness vectors.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};

use futures::future::BoxFuture;
use futures::{FutureExt as _, StreamExt as _};
use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::model::{ModelThinkingLevel, ThinkingLevel};
use ovo_harness::{
    AgentSession, NavigateTreeOptions, PromptOptions, PromptOutcome, PromptRun, SessionEvent,
};
use ovo_testkit::faux::{
    FauxModelDefinition, FauxOptions, FauxProvider, FauxResponseStep, FauxTokenSize, faux_provider,
};
use ovo_testkit::support::js_value_eq;
use serde_json::{Map, Value, json};
use tokio::sync::oneshot;

/// `scenarioRoot` in generate-harness.ts: the scenario root is exactly 128
/// characters long on every machine (a padding directory inside the mkdtemp
/// dir), because faux prompt-token usage counts the cwd characters inside
/// the system prompt. The count is upstream's `String.prototype.length` —
/// UTF-16 code units, not bytes — so non-ASCII tempdir paths pad short when
/// measured in bytes.
pub(super) fn padded_root(temp: &Path) -> PathBuf {
    let dir_len = ovo_ai::text::js_len(&temp.to_string_lossy());
    let padding = 128usize
        .checked_sub(dir_len + 1)
        .filter(|p| *p >= 1)
        .expect("scenario root base is too long for 128 UTF-16 units");
    let root = temp.join("r".repeat(padding));
    std::fs::create_dir(&root).expect("padding dir");
    root
}

/// Concurrent subscription drain: upstream's listener records every event
/// synchronously, but ovo's routes apply a 256-event backpressure to a
/// subscriber nobody polls. Every monolithic await of the replay (a prompt
/// step, a shell resolution, a chained compaction) pumps the subscription
/// through this helper instead, so producers never stall and events land in
/// emission order.
pub(super) async fn concurrently<T>(
    subscription: &mut ovo_harness::SessionEvents,
    events: &mut Vec<SessionEvent>,
    work: impl Future<Output = T>,
) -> T {
    tokio::pin!(work);
    loop {
        tokio::select! {
            event = subscription.next() => {
                match event {
                    Some(event) => events.push(event),
                    None => return (&mut work).await,
                }
            }
            output = &mut work => return output,
        }
    }
}

/// Drive one prompt that must start; the replay scenarios never queue or
/// consume one.
pub(super) async fn prompt_started(
    session: &AgentSession,
    text: String,
    images: Vec<ovo_ai::types::content::ImageContent>,
) -> Result<PromptRun, ovo_harness::PromptError> {
    let mut options = PromptOptions::default();
    options.images = images;
    let outcome = session.prompt(text, options).await?;
    match outcome {
        PromptOutcome::Started(run) => Ok(run),
        PromptOutcome::Queued { .. } => panic!("vector scenarios never queue a prompt"),
        PromptOutcome::Handled => panic!("vector scenarios never handle a prompt"),
    }
}

/// `prompt_started` unwrapped; scenarios that expect startup errors call
/// `prompt` themselves.
pub(super) async fn prompt_run(
    session: &AgentSession,
    text: String,
    images: Vec<ovo_ai::types::content::ImageContent>,
) -> PromptRun {
    prompt_started(session, text, images).await.expect("prompt")
}

pub(super) async fn step(session: &AgentSession) {
    assert!(
        matches!(
            session.read_session(|_| ()).await,
            Ok(()) | Err(ovo_harness::WriteError::Closed)
        ),
        "writer fence failed"
    );
    tokio::time::advance(std::time::Duration::from_millis(1)).await;
}

pub(super) async fn bounded<T>(session: &AgentSession, future: impl Future<Output = T>) -> T {
    tokio::pin!(future);
    for _ in 0..4096 {
        if let Some(value) = future.as_mut().now_or_never() {
            return value;
        }
        step(session).await;
    }
    panic!("exceeded 4096 steps");
}

#[derive(Default)]
pub(super) struct Workers {
    tasks: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    hold: Mutex<Option<Hold>>,
}

struct Hold {
    index: usize,
    entered: oneshot::Sender<()>,
    release: oneshot::Receiver<()>,
}

pub(super) struct HeldTask {
    pub(super) entered: oneshot::Receiver<()>,
    pub(super) release: oneshot::Sender<()>,
}

impl HeldTask {
    pub(super) fn release(self) {
        self.release.send(()).expect("release held task");
    }
}

impl ovo_agent::Spawn for Workers {
    fn spawn(&self, task: BoxFuture<'static, ()>) {
        let mut tasks = self.tasks.lock().expect("tasks");
        let hold = self
            .hold
            .lock()
            .expect("hold")
            .take_if(|hold| hold.index == tasks.len());
        let handle = if let Some(hold) = hold {
            // `entered` is a notification, not a handshake: a replay that
            // never checkpoints on the parked worker drops its receiver.
            let _dropped = hold.entered.send(());
            tokio::spawn(async move {
                hold.release.await.expect("release held task");
                task.await;
            })
        } else {
            tokio::spawn(task)
        };
        tasks.push(handle);
    }
}

impl Workers {
    pub(super) fn hold_after(&self, skip: usize) -> HeldTask {
        let index = self.tasks.lock().expect("tasks").len() + skip;
        let (entered, wait) = oneshot::channel();
        let (release, resume) = oneshot::channel();
        *self.hold.lock().expect("hold") = Some(Hold {
            index,
            entered,
            release: resume,
        });
        HeldTask {
            entered: wait,
            release,
        }
    }

    pub(super) async fn join_driver(&self) {
        let driver = self.tasks.lock().expect("tasks").remove(0);
        driver.await.expect("agent driver");
    }

    pub(super) async fn join(&self) {
        let handles = std::mem::take(&mut *self.tasks.lock().expect("tasks"));
        for task in handles {
            task.await.expect("worker");
        }
        assert!(
            self.tasks.lock().expect("tasks").is_empty(),
            "outstanding workers"
        );
    }
}

pub(super) struct TokioSpawn;

impl ovo_agent::Spawn for TokioSpawn {
    fn spawn(&self, task: BoxFuture<'static, ()>) {
        tokio::spawn(task);
    }
}

pub(super) fn provider() -> FauxProvider {
    faux_provider(FauxOptions::default()).expect("faux provider")
}

pub(super) fn text_message(text: &str) -> FauxResponseStep {
    FauxResponseStep::Message(Box::new(ovo_testkit::faux::faux_assistant_message_with(
        vec![ovo_testkit::faux::faux_text(text)],
        &ovo_testkit::faux::FauxMessageOptions::default(),
    )))
}

pub(super) fn system_sources() -> Arc<dyn ovo_session::Sources> {
    Arc::new(ovo_session::SystemSources)
}

/// Drive one prompt to exhaustion and assert its post-run outcome: a
/// post-run error (for example an invalid compaction setting surfacing at
/// the compaction decision) is a failure of the scenario, not a detail a
/// drain-only loop may drop.
pub(super) async fn prompt_to_end(session: &Arc<AgentSession>, text: &str) {
    let mut run = prompt_run(session, text.to_owned(), Vec::new()).await;
    while run.next().await.is_some() {}
    run.outcome().await.expect("prompt post-run outcome");
}

pub(super) struct VectorSources {
    now: Mutex<i64>,
    counter: Mutex<u64>,
    ids: Mutex<VecDeque<String>>,
}

impl VectorSources {
    pub(super) fn new(now: i64, ids: VecDeque<String>) -> Self {
        Self {
            now: Mutex::new(now),
            counter: Mutex::new(0),
            ids: Mutex::new(ids),
        }
    }

    pub(super) fn set_now(&self, now: i64) {
        *self.now.lock().expect("now") = now;
    }

    pub(super) fn ids_exhausted(&self) -> bool {
        self.ids.lock().expect("session ids").is_empty()
    }

    /// Advance the entry-id counter without producing ids: verbatim
    /// vector input files (seed/files) embed the ids upstream's counter
    /// produced when writing them, so the replay consumes the same count.
    pub(super) fn skip_uuids(&self, count: usize) {
        let mut counter = self.counter.lock().expect("counter");
        *counter += count as u64;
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
            .expect("recorded fresh routing id")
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

static PI_BASH_LOG_NAME: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r"pi-bash-[0-9a-f]{16}\.log").expect("pi bash log pattern"));

/// The upstream `.pi` project directory read as ovo's `.ovo`: every `.pi`
/// path component (bounded by a slash or a string edge on both sides)
/// becomes `.ovo`; any other occurrence passes through. ovo never emits
/// `.pi` itself, so applying the same substitution to both sides of a
/// comparison changes equality only where the directory name is the
/// documented divergence.
pub(super) fn pi_to_ovo(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    let mut search = 0usize;
    while let Some(found) = text[search..].find(".pi") {
        let index = search + found;
        let before_ok = index == 0 || bytes[index - 1] == b'/';
        let after_index = index + 3;
        let after_ok = after_index == text.len() || bytes[after_index] == b'/';
        if before_ok && after_ok {
            out.push_str(&text[cursor..index]);
            out.push_str(".ovo");
            cursor = after_index;
        }
        search = after_index;
    }
    out.push_str(&text[cursor..]);
    out
}

pub(super) fn normalize_root_text(text: &str, root: &str) -> String {
    let rooted = text.replace(root, "$ROOT");
    let replaced = PI_BASH_LOG_NAME.replace_all(&rooted, "pi-bash-$$HEX.log");
    pi_to_ovo(&replaced)
}

pub(super) fn normalize_root(value: &Value, root: &str) -> Value {
    match value {
        Value::String(text) => Value::String(normalize_root_text(text, root)),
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

fn is_duration_owner(object: &Map<String, Value>) -> bool {
    matches!(
        object.get("role").and_then(Value::as_str),
        Some("assistant" | "toolResult")
    ) || object.get("type").and_then(Value::as_str) == Some("tool_execution_end")
}

fn tool_args_key(object: &Map<String, Value>) -> Option<&'static str> {
    match object.get("type").and_then(Value::as_str) {
        Some("toolCall") => Some("arguments"),
        Some("tool_execution_start" | "tool_execution_update") => Some("args"),
        _ => None,
    }
}

/// durationMs presence is itself wall-clock dependent (lazy.ts L71 stamps
/// the message before event-stream.ts L98 creates the stream clock whose
/// L127 gate decides whether durationMs is written): when the expected side
/// carries a numeric durationMs on a real timing owner and the actual side
/// omits it, insert the value the mask will zero anyway. Never touch tool
/// call `arguments`/`args` or non-timing objects.
pub(super) fn align_duration_presence(actual: &mut Value, expected: &Value) {
    align_duration_presence_inner(actual, expected, false);
}

fn align_duration_presence_inner(actual: &mut Value, expected: &Value, in_tool_args: bool) {
    if in_tool_args {
        return;
    }
    match (actual, expected) {
        (Value::Object(actual_map), Value::Object(expected_map)) => {
            if is_duration_owner(expected_map) && is_duration_owner(actual_map) {
                if expected_map.get("durationMs").is_some_and(Value::is_number)
                    && !actual_map.contains_key("durationMs")
                {
                    actual_map.insert(String::from("durationMs"), Value::from(0));
                }
                // The reverse direction is the same wall-clock presence: when
                // the actual side carries a numeric durationMs the vector does
                // not have, drop it (the mask would zero it anyway).
                if actual_map.get("durationMs").is_some_and(Value::is_number)
                    && !expected_map.contains_key("durationMs")
                {
                    actual_map.shift_remove("durationMs");
                }
            }
            let args_key = tool_args_key(actual_map);
            let expected_args_key = tool_args_key(expected_map);
            for (key, actual_child) in actual_map.iter_mut() {
                if let Some(expected_child) = expected_map.get(key) {
                    align_duration_presence_inner(
                        actual_child,
                        expected_child,
                        args_key == Some(key.as_str()) || expected_args_key == Some(key.as_str()),
                    );
                }
            }
        }
        (Value::Array(actual_items), Value::Array(expected_items)) => {
            for (actual_child, expected_child) in actual_items.iter_mut().zip(expected_items.iter())
            {
                align_duration_presence_inner(actual_child, expected_child, false);
            }
        }
        _ => {}
    }
}

pub(super) fn mask_wall_clock(value: &Value) -> Value {
    mask_wall_clock_inner(value, None, false)
}

fn mask_wall_clock_inner(value: &Value, parent_key: Option<&str>, in_tool_args: bool) -> Value {
    if in_tool_args {
        return value.clone();
    }
    match value {
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| mask_wall_clock_inner(item, parent_key, false))
                .collect(),
        ),
        Value::Object(object) => {
            let role = object.get("role").and_then(Value::as_str);
            let stop = object.get("stopReason").and_then(Value::as_str);
            let mask_timestamp = role == Some("toolResult")
                || (role == Some("assistant") && matches!(stop, Some("aborted" | "error")))
                || (role == Some("system") && !object.contains_key("sections"));
            let duration_owner = is_duration_owner(object);
            let wall_time_owner = parent_key == Some("structuredContent");
            let args_key = tool_args_key(object);
            let mut out = Map::new();
            for (key, item) in object {
                let child_in_args = args_key == Some(key.as_str());
                let masked = if duration_owner && key == "durationMs" && item.is_number() {
                    Value::from(0)
                } else if wall_time_owner && key == "wall_time_seconds" && item.is_number() {
                    // Same wall-clock parity class: ovo-tools measures with a
                    // tokio Instant (bash.rs started_at.elapsed), which paused
                    // test time does not advance.
                    Value::from(0)
                } else if key == "timestamp" && item.is_number() && mask_timestamp {
                    Value::from(0)
                } else {
                    mask_wall_clock_inner(item, Some(key.as_str()), child_in_args)
                };
                out.insert(key.clone(), masked);
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

pub(super) fn has_masked_field(value: &Value) -> bool {
    has_masked_field_inner(value, None, false)
}

fn has_masked_field_inner(value: &Value, parent_key: Option<&str>, in_tool_args: bool) -> bool {
    if in_tool_args {
        return false;
    }
    match value {
        Value::Array(items) => items
            .iter()
            .any(|item| has_masked_field_inner(item, parent_key, false)),
        Value::Object(object) => {
            let role = object.get("role").and_then(Value::as_str);
            let stop = object.get("stopReason").and_then(Value::as_str);
            let object_timestamp = object.get("timestamp").is_some_and(Value::is_number)
                && (role == Some("toolResult")
                    || (role == Some("assistant") && matches!(stop, Some("aborted" | "error")))
                    || (role == Some("system") && !object.contains_key("sections")));
            let duration_owner = is_duration_owner(object);
            let wall_time_owner = parent_key == Some("structuredContent");
            let args_key = tool_args_key(object);
            object_timestamp
                || object.iter().any(|(key, item)| {
                    (duration_owner && key == "durationMs" && item.is_number())
                        || (wall_time_owner && key == "wall_time_seconds" && item.is_number())
                        || has_masked_field_inner(
                            item,
                            Some(key.as_str()),
                            args_key == Some(key.as_str()),
                        )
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
                let child = format!("{path}.{key}");
                let found = match (a.get(key), b.get(key)) {
                    (Some(x), Some(y)) => json_diff_path(x, y, &child),
                    // One side lacks the key: the first differing path is the
                    // key itself, even when the present side is null — absent
                    // and null are different values.
                    _ => Some(child),
                };
                if found.is_some() {
                    return found;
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
    let mut rest = path.strip_prefix('$')?;
    while !rest.is_empty() {
        if let Some(after_dot) = rest.strip_prefix('.') {
            let end = after_dot.find(['.', '[']).unwrap_or(after_dot.len());
            value = value.get(&after_dot[..end])?;
            rest = &after_dot[end..];
        } else {
            let after_bracket = rest.strip_prefix('[')?;
            let close = after_bracket.find(']')?;
            let index = after_bracket[..close].parse::<usize>().ok()?;
            value = value.get(index)?;
            rest = &after_bracket[close + 1..];
        }
    }
    Some(value)
}

fn inline_diff(value: Option<&Value>) -> String {
    let Some(value) = value else {
        return "<absent>".to_owned();
    };
    let text = ovo_ai::json::to_string(value).unwrap_or_else(|_| value.to_string());
    if text.len() > 2_000 {
        let end = text.floor_char_boundary(2_000);
        format!("{}…", &text[..end])
    } else {
        text
    }
}

pub(super) fn assert_json_equal(case: &str, actual: &Value, expected: &Value) {
    if js_value_eq(actual, expected) {
        return;
    }
    let path = json_diff_path(actual, expected, "$").unwrap_or_else(|| "$".to_owned());
    panic!(
        "{case}: mismatch at {path}\n  actual:   {}\n  expected: {}",
        inline_diff(get_path(actual, &path)),
        inline_diff(get_path(expected, &path)),
    );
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
            rank: model.get("rank").and_then(Value::as_f64),
            label: model
                .get("label")
                .and_then(Value::as_str)
                .map(str::to_owned),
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
    record_retry_options: bool,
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
                if record_retry_options {
                    if let Some(max_retries) = options.base.max_retries {
                        object.insert("maxRetries".to_owned(), json!(max_retries));
                    }
                    if let Some(max_retry_delay_ms) = options.base.max_retry_delay_ms {
                        object.insert("maxRetryDelayMs".to_owned(), json!(max_retry_delay_ms));
                    }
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

pub(super) fn encoded_root(root: &str) -> String {
    root.trim_start_matches(['/', '\\'])
        .replace(['/', '\\', ':'], "-")
}

pub(super) fn replace_encoded(value: &Value, encoded: &str) -> Value {
    match value {
        Value::String(text) => Value::String(text.replace(encoded, "$ENCODED_ROOT")),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| replace_encoded(item, encoded))
                .collect(),
        ),
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, item)| {
                    (
                        key.replace(encoded, "$ENCODED_ROOT"),
                        replace_encoded(item, encoded),
                    )
                })
                .collect(),
        ),
        other => other.clone(),
    }
}

pub(super) fn normalize_runtime_root(value: &Value, root: &str) -> Value {
    let normalized = normalize_root(value, root);
    let encoded = encoded_root(root);
    replace_encoded(&normalized, &encoded)
}

pub(super) fn navigate_options(value: Option<&Value>) -> NavigateTreeOptions {
    let mut options = NavigateTreeOptions::default();
    if let Some(value) = value {
        options.summarize = value
            .get("summarize")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        options.custom_instructions = value
            .get("customInstructions")
            .and_then(Value::as_str)
            .map(str::to_owned);
        options.replace_instructions = value
            .get("replaceInstructions")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        options.label = value
            .get("label")
            .and_then(Value::as_str)
            .map(str::to_owned);
    }
    options
}

pub(super) fn thinking_level(text: &str) -> ModelThinkingLevel {
    match text {
        "minimal" => ThinkingLevel::Minimal.into(),
        "low" => ThinkingLevel::Low.into(),
        "medium" => ThinkingLevel::Medium.into(),
        "high" => ThinkingLevel::High.into(),
        "xhigh" => ThinkingLevel::Xhigh.into(),
        "max" => ThinkingLevel::Max.into(),
        _ => ModelThinkingLevel::Off,
    }
}

pub(super) fn result_object(result: Value) -> Map<String, Value> {
    let mut object = Map::new();
    object.insert("result".to_owned(), result);
    object
}

pub(super) fn error_object(error: impl std::fmt::Display) -> Map<String, Value> {
    let mut object = Map::new();
    object.insert("error".to_owned(), json!(error.to_string()));
    object
}

pub(super) fn perform(
    runtime: Arc<AgentSession>,
    step: Value,
    refs: Arc<HashMap<String, String>>,
) -> BoxFuture<'static, Map<String, Value>> {
    Box::pin(async move {
        match step.get("op").and_then(Value::as_str).unwrap_or("") {
            "prompt" => {
                let text = step
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                match runtime.prompt(text, PromptOptions::default()).await {
                    Ok(PromptOutcome::Started(mut run)) => {
                        let abort_delay = step.get("abortRetryAfterMs").and_then(Value::as_u64);
                        let mut abort_retry_spawned = false;
                        while let Some(event) = run.next().await {
                            if !abort_retry_spawned
                                && let Some(delay) = abort_delay
                                && matches!(event, SessionEvent::AutoRetryStart { .. })
                            {
                                abort_retry_spawned = true;
                                let runtime = Arc::clone(&runtime);
                                tokio::spawn(async move {
                                    tokio::time::sleep(std::time::Duration::from_millis(delay))
                                        .await;
                                    runtime.abort_retry();
                                });
                            }
                        }
                        // Upstream's `prompt` promise rejects when the post-run
                        // compaction check throws; the run outcome carries that
                        // rejection — draining events alone returns a silent null.
                        match run.outcome().await {
                            Ok(()) => result_object(Value::Null),
                            Err(error) => error_object(error),
                        }
                    }
                    Ok(_) => panic!("vector prompts without streamingBehavior never queue"),
                    Err(error) => error_object(error),
                }
            }
            "navigateTree" => {
                let target = step
                    .get("target")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let target_id = refs
                    .get(target)
                    .cloned()
                    .unwrap_or_else(|| target.to_owned());
                let options = navigate_options(step.get("options"));
                let mut run = runtime.navigate_tree(&target_id, options).await;
                while run.next().await.is_some() {}
                let mut object = Map::new();
                match run.outcome().await {
                    Ok(result) => {
                        object.insert("targetId".to_owned(), json!(target_id));
                        object.insert(
                            "result".to_owned(),
                            serde_json::to_value(result).expect("navigation result"),
                        );
                    }
                    Err(error) => {
                        object.insert("error".to_owned(), json!(error.to_string()));
                    }
                }
                object
            }
            "setSessionName" => {
                let name = step.get("name").and_then(Value::as_str).unwrap_or_default();
                match runtime.set_session_name(name).await {
                    Ok(()) => result_object(Value::Null),
                    Err(error) => error_object(error),
                }
            }
            "setThinkingLevel" => {
                let level = step
                    .get("level")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                runtime
                    .set_thinking_level(thinking_level(level))
                    .await
                    .expect("save thinking level");
                result_object(Value::Null)
            }
            "getUserMessagesForForking" => result_object(
                serde_json::to_value(
                    runtime
                        .user_messages_for_forking()
                        .await
                        .expect("session read"),
                )
                .expect("fork messages"),
            ),
            "compact" => {
                let mut run = runtime.compact(None).await;
                while run.next().await.is_some() {}
                match run.outcome().await {
                    Ok(result) => {
                        result_object(serde_json::to_value(result).expect("compaction result"))
                    }
                    Err(error) => error_object(error),
                }
            }
            "abortBranchSummary" => {
                runtime.abort_branch_summary();
                result_object(Value::Null)
            }
            other => panic!("unknown tree vector op {other}"),
        }
    })
}

pub(super) async fn record_during(
    runtime: Arc<AgentSession>,
    step: Value,
    refs: Arc<HashMap<String, String>>,
) -> Value {
    let mut object = perform(Arc::clone(&runtime), step, refs).await;
    object.insert("isCompacting".to_owned(), json!(runtime.is_compacting()));
    object.insert("isStreaming".to_owned(), json!(runtime.is_streaming()));
    Value::Object(object)
}

pub(super) fn request_recorder_during(
    responses: &[Value],
    requests: &Arc<Mutex<Vec<Value>>>,
    runtime: &Arc<AgentSession>,
    refs: &Arc<HashMap<String, String>>,
    during: Option<Value>,
    during_record: Arc<Mutex<Option<Value>>>,
) -> Vec<FauxResponseStep> {
    responses
        .iter()
        .enumerate()
        .map(|(index, scripted)| {
            let message: AssistantMessage =
                serde_json::from_value(scripted.clone()).expect("scripted assistant");
            let requests = Arc::clone(requests);
            let runtime = Arc::clone(runtime);
            let refs = Arc::clone(refs);
            let during = if index == 0 { during.clone() } else { None };
            let during_record = Arc::clone(&during_record);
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
                let runtime = Arc::clone(&runtime);
                let refs = Arc::clone(&refs);
                let during = during.clone();
                let during_record = Arc::clone(&during_record);
                Box::pin(async move {
                    if let Some(step) = during {
                        let recorded = record_during(runtime, step, refs).await;
                        *during_record.lock().expect("during") = Some(recorded);
                    }
                    Ok(message)
                })
            }))
        })
        .collect()
}

pub(super) fn summarization_ids(expected: &Value) -> VecDeque<String> {
    let mut ids = expected
        .get("sessionIds")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect::<VecDeque<_>>();
    let mut previous: Option<&str> = None;
    for request in expected
        .get("steps")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|step| {
            step.get("requests")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
        })
    {
        let is_summarization = request
            .get("context")
            .and_then(|context| context.get("messages"))
            .and_then(Value::as_array)
            .and_then(|messages| messages.first())
            .and_then(|message| message.get("content"))
            .and_then(Value::as_str)
            .is_some_and(|content| {
                content.starts_with("You are a context summarization assistant.")
            });
        let id = request
            .get("options")
            .and_then(|options| options.get("sessionId"))
            .and_then(Value::as_str);
        if is_summarization {
            if let Some(id) = id
                && previous != Some(id)
            {
                ids.push_back(id.to_owned());
            }
            previous = id;
        }
    }
    ids
}

pub(super) async fn entry_count(runtime: &AgentSession) -> usize {
    runtime
        .read_session(|session| session.session().entries().count())
        .await
        .expect("read session")
}

pub(super) async fn entries_from(runtime: &AgentSession, from: usize) -> Vec<Value> {
    runtime
        .read_session(move |session| {
            session
                .session()
                .entries()
                .skip(from)
                .map(|entry| Value::Object(entry.as_map().clone()))
                .collect::<Vec<_>>()
        })
        .await
        .expect("read entries")
}

pub(super) async fn leaf_id(runtime: &AgentSession) -> Value {
    let leaf = runtime
        .read_session(|session| session.session().leaf_id().map(str::to_owned))
        .await
        .expect("read leaf");
    leaf.map_or(Value::Null, Value::String)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    /// An absent key and a null key are different values: the first
    /// differing path of `{"a": null}` against `{}` is `$.a`, not `$`.
    /// `assert_json_equal` reports the case, that path and both sides inline
    /// — and writes no diagnostic file.
    #[test]
    fn missing_null_path() {
        let with_null = json!({"a": null});
        let empty = json!({});
        assert_eq!(
            super::json_diff_path(&with_null, &empty, "$").as_deref(),
            Some("$.a"),
            "null on the actual side"
        );
        assert_eq!(
            super::json_diff_path(&empty, &with_null, "$").as_deref(),
            Some("$.a"),
            "null on the expected side"
        );
        assert_eq!(super::json_diff_path(&with_null, &with_null, "$"), None);

        let mismatch_file = std::path::Path::new("/tmp/ovo-harness-vector-mismatch.json");
        drop(std::fs::remove_file(mismatch_file));
        let panic = std::panic::catch_unwind(|| {
            super::assert_json_equal("case-x", &with_null, &empty);
        })
        .expect_err("a mismatch panics");
        let message = panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|text| (*text).to_owned()))
            .expect("panic message");
        assert!(message.contains("case-x"), "case name inline: {message}");
        assert!(message.contains("$.a"), "first path inline: {message}");
        assert!(
            message.contains("<absent>"),
            "absent side inline: {message}"
        );
        assert!(message.contains("null"), "null side inline: {message}");
        assert!(
            !mismatch_file.exists(),
            "no /tmp/ovo-harness-vector-mismatch.json report"
        );
    }

    /// `padded_root` reproduces upstream's exactly-128-**UTF-16-unit**
    /// scenario root (`String.prototype.length` in generate-harness.ts): the
    /// faux token usage counts prompt characters by UTF-16 units, so a root
    /// padded by bytes is too short once the tempdir path holds non-ASCII.
    #[test]
    fn padded_root_uses_js_units() {
        for marker in ["ascii", "\u{6771}\u{4eac}", "\u{1f408}"] {
            let temp_root = std::fs::canonicalize(std::env::temp_dir()).expect("canonical tempdir");
            let temp = tempfile::Builder::new()
                .prefix(&format!("ovo-pad-{marker}-"))
                .tempdir_in(temp_root)
                .expect("tempdir");
            let root = super::padded_root(temp.path());
            assert_eq!(
                ovo_ai::text::js_len(&root.to_string_lossy()),
                128,
                "{marker}: the scenario root is exactly 128 UTF-16 code units"
            );
        }
    }

    /// Wall-clock masking zeroes `durationMs` only on timing owners
    /// (`assistant`/`toolResult` messages and `tool_execution_end` events) and
    /// `wall_time_seconds` only inside `structuredContent` — never inside tool
    /// call `arguments` / `args` or arbitrary non-timing payloads.
    #[test]
    fn timing_mask_preserves_arguments() {
        let value = json!({
            "role": "assistant",
            "stopReason": "toolUse",
            "durationMs": 42,
            "timestamp": 1_767_323_045_678_i64,
            "content": [
                {
                    "type": "toolCall",
                    "id": "call-1",
                    "name": "custom_tool",
                    "arguments": {
                        "durationMs": 1234,
                        "wall_time_seconds": 9.5,
                        "structuredContent": {"wall_time_seconds": 7.2},
                        "nested": {"role": "assistant", "durationMs": 55, "stopReason": "error", "timestamp": 999}
                    }
                }
            ],
            "events": [
                {
                    "type": "tool_execution_start",
                    "toolCallId": "call-1",
                    "toolName": "custom_tool",
                    "args": {"durationMs": 321, "wall_time_seconds": 3.4}
                },
                {
                    "type": "tool_execution_end",
                    "toolCallId": "call-1",
                    "toolName": "bash",
                    "durationMs": 88,
                    "result": {
                        "structuredContent": {"output": "ok", "exit_code": 0, "truncated": false, "wall_time_seconds": 1.2}
                    }
                }
            ],
            "unrelated": {"durationMs": 77, "wall_time_seconds": 2.5}
        });

        let masked = super::mask_wall_clock(&value);
        // Real timing owners are zeroed.
        assert_eq!(masked["durationMs"], json!(0));
        assert_eq!(masked["events"][1]["durationMs"], json!(0));
        assert_eq!(
            masked["events"][1]["result"]["structuredContent"]["wall_time_seconds"],
            json!(0)
        );
        // Tool arguments, tool_execution_start args, and unrelated objects keep their numbers.
        assert_eq!(
            masked["content"][0]["arguments"], value["content"][0]["arguments"],
            "toolCall arguments must never be altered by wall-clock masking"
        );
        assert_eq!(
            masked["events"][0]["args"], value["events"][0]["args"],
            "tool_execution_start args must never be altered by wall-clock masking"
        );
        assert_eq!(
            masked["unrelated"], value["unrelated"],
            "non-owner objects must keep numeric durationMs and wall_time_seconds"
        );
        // `has_masked_field` agrees with `mask_wall_clock`: arguments alone do not count as masked.
        let args_only = json!({
            "type": "toolCall",
            "id": "c1",
            "name": "t",
            "arguments": {"durationMs": 1234, "wall_time_seconds": 9.5}
        });
        assert!(
            !super::has_masked_field(&args_only),
            "tool arguments alone must not count as masked fields"
        );

        // `align_duration_presence` must not synthesize or drop `durationMs` inside arguments.
        let mut actual_args = json!({
            "type": "toolCall",
            "id": "c1",
            "name": "t",
            "arguments": {}
        });
        super::align_duration_presence(&mut actual_args, &args_only);
        assert!(
            actual_args["arguments"].get("durationMs").is_none(),
            "align_duration_presence must not inject durationMs into tool arguments"
        );

        let tool_update = json!({
            "type": "tool_execution_update",
            "toolCallId": "call-1",
            "toolName": "custom_tool",
            "args": {
                "durationMs": 654,
                "wall_time_seconds": 4.5,
                "structuredContent": {"wall_time_seconds": 7.2},
                "nested": {"role": "assistant", "durationMs": 55, "stopReason": "error", "timestamp": 999}
            },
            "partialResult": {
                "content": [],
                "structuredContent": {"wall_time_seconds": 1.8}
            }
        });
        let masked_update = super::mask_wall_clock(&tool_update);
        assert_eq!(
            masked_update["args"], tool_update["args"],
            "tool_execution_update args must never be altered by wall-clock masking"
        );
        assert_eq!(
            masked_update["partialResult"]["structuredContent"]["wall_time_seconds"],
            json!(0),
            "partialResult structuredContent wall_time_seconds is still zeroed"
        );

        let update_args_only = json!({
            "type": "tool_execution_update",
            "toolCallId": "call-1",
            "toolName": "custom_tool",
            "args": {
                "structuredContent": {"wall_time_seconds": 7.2},
                "nested": {"role": "assistant", "durationMs": 55, "stopReason": "error", "timestamp": 999}
            },
            "partialResult": {"content": []}
        });
        assert!(
            !super::has_masked_field(&update_args_only),
            "tool_execution_update args alone must not count as masked fields"
        );
        let mut actual_update = json!({
            "type": "tool_execution_update",
            "toolCallId": "call-1",
            "toolName": "custom_tool",
            "args": {
                "structuredContent": {"wall_time_seconds": 7.2},
                "nested": {"role": "assistant", "stopReason": "error", "timestamp": 999}
            },
            "partialResult": {"content": []}
        });
        super::align_duration_presence(&mut actual_update, &update_args_only);
        assert!(
            actual_update["args"]["nested"].get("durationMs").is_none(),
            "align_duration_presence must not inject durationMs into tool_execution_update args"
        );
    }
}
