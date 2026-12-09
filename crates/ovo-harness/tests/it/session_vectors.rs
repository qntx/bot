//! Replay of upstream harness session vectors.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use ovo_ai::models::{CreateModelsOptions, create_models};
use ovo_ai::types::content::ImageContent;
use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::model::{ModelThinkingLevel, ThinkingLevel};
use ovo_config::SettingsManager;
use ovo_harness::tools::{ToolsOption, parse_tools_option};
use ovo_harness::{RuntimeOptions, SessionEvent, SessionRuntime};
use ovo_session::{CreateOptions, OpenOptions, SessionStore};
use ovo_testkit::faux::{
    FauxModelDefinition, FauxOptions, FauxProvider, FauxResponseStep, FauxTokenSize, faux_provider,
};
use ovo_testkit::support::{js_value_eq, vector_cases};

/// `scenarioRoot` in generate-harness.ts: the scenario root is exactly 128
/// characters long on every machine (a padding directory inside the mkdtemp
/// dir), because faux prompt-token usage counts the cwd characters inside
/// the system prompt.
fn padded_root(temp: &Path) -> PathBuf {
    let dir_len = temp.to_string_lossy().len();
    let padding = 128usize
        .checked_sub(dir_len + 1)
        .filter(|p| *p >= 1)
        .expect("scenario root base is too long for 128 characters");
    let root = temp.join("r".repeat(padding));
    std::fs::create_dir(&root).expect("padding dir");
    root
}
use ovo_tools::LocalExecutor;
use serde_json::{Map, Value, json};

struct TokioSpawn;

impl ovo_agent::Spawn for TokioSpawn {
    fn spawn(&self, task: futures::future::BoxFuture<'static, ()>) {
        tokio::spawn(task);
    }
}

struct VectorSources {
    now: Mutex<i64>,
    counter: Mutex<u64>,
    ids: Mutex<std::collections::VecDeque<String>>,
}

impl VectorSources {
    fn set_now(&self, now: i64) {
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

fn strings(value: &Value, key: &str) -> Vec<String> {
    value
        .get(key)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect()
}

fn thinking(text: Option<&str>) -> Option<ThinkingLevel> {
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

fn thinking_wire(level: ModelThinkingLevel) -> String {
    serde_json::to_value(level)
        .expect("thinking level")
        .as_str()
        .expect("thinking level string")
        .to_owned()
}

fn normalize_root(value: &Value, root: &str) -> Value {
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
fn align_duration_presence(actual: &mut Value, expected: &Value) {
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

fn mask_wall_clock(value: &Value) -> Value {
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

fn has_masked_field(value: &Value) -> bool {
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

fn json_diff_path(left: &Value, right: &Value, path: &str) -> Option<String> {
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

fn get_path<'a>(mut value: &'a Value, path: &str) -> Option<&'a Value> {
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

fn record_event(event: &SessionEvent) -> Option<Value> {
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

fn print_outcome(runtime: &SessionRuntime) -> Value {
    let messages = runtime
        .messages()
        .iter()
        .map(|message| serde_json::to_value(message).expect("message json"))
        .collect::<Vec<_>>();
    let Some(last) = messages.last() else {
        return json!({"stdout":"","stderr":"","exitCode":0});
    };
    if last.get("role").and_then(Value::as_str) != Some("assistant") {
        return json!({"stdout":"","stderr":"","exitCode":0});
    }
    let stop = last.get("stopReason").and_then(Value::as_str).unwrap_or("");
    if matches!(stop, "error" | "aborted") {
        let fallback = format!("Request {stop}");
        let error = last
            .get("errorMessage")
            .and_then(Value::as_str)
            .unwrap_or(&fallback);
        return json!({"stdout":"","stderr":format!("{error}\n"),"exitCode":1});
    }
    let mut stdout = String::new();
    for content in last
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if content.get("type").and_then(Value::as_str) == Some("text") {
            stdout.push_str(content.get("text").and_then(Value::as_str).unwrap_or(""));
            stdout.push('\n');
        }
    }
    if stop == "length" {
        return json!({
            "stdout": stdout,
            "stderr": "Response was truncated: the model reached its output token limit.\n",
            "exitCode": 1,
        });
    }
    json!({"stdout":stdout,"stderr":"","exitCode":0})
}

fn faux_for(input: &Value) -> FauxProvider {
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

fn request_recorder(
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

fn session_lines(path: &Path) -> Vec<(String, Value)> {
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

fn sorted_session_files(dir: &Path) -> Vec<String> {
    let mut files = std::fs::read_dir(dir)
        .expect("sessions dir")
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.len() > 6 && name[name.len() - 6..].eq_ignore_ascii_case(".jsonl"))
        .collect::<Vec<_>>();
    files.sort();
    files
}

fn work_files(dir: &Path) -> Value {
    let mut files = Map::new();
    let mut names = std::fs::read_dir(dir)
        .expect("work dir")
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    names.sort();
    for name in names {
        let path = dir.join(&name);
        if path.is_file() {
            files.insert(
                name,
                json!(std::fs::read_to_string(path).expect("work file")),
            );
        }
    }
    Value::Object(files)
}

async fn collect_compaction_run(
    mut run: ovo_harness::CompactionRun,
    runtime: Arc<SessionRuntime>,
    abort_delay: Option<u64>,
) -> (Vec<Value>, Value) {
    let mut events = Vec::new();
    let mut abort_spawned = false;
    while let Some(event) = run.next().await {
        if !abort_spawned
            && let Some(delay) = abort_delay
            && matches!(event, SessionEvent::CompactionStart { .. })
        {
            abort_spawned = true;
            let runtime = Arc::clone(&runtime);
            tokio::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
                runtime.abort().await;
            });
        }
        if let Some(recorded) = record_event(&event) {
            events.push(recorded);
        }
    }
    let compact = match run.outcome().await {
        Ok(result) => json!({
            "result": serde_json::to_value(result).expect("compaction result"),
            "error": Value::Null,
        }),
        Err(error) => json!({"error": error.to_string()}),
    };
    (events, compact)
}

async fn run_case(case: &Value) -> usize {
    let name = case.get("name").and_then(Value::as_str).expect("case name");
    let input = case.get("input").expect("input");
    let expected = case.get("expected").expect("expected").clone();

    // Upstream's scenarioRoot: realpathSync(os.tmpdir()) plus
    // mkdtemp("ovo-harness-") and a padding directory, exactly 128 characters.
    let temp_root = std::fs::canonicalize(std::env::temp_dir()).expect("canonical tempdir");
    let temp = tempfile::Builder::new()
        .prefix("ovo-harness-")
        .tempdir_in(temp_root)
        .expect("tempdir");
    let root = padded_root(temp.path());
    let root_text = root.to_string_lossy().into_owned();
    let work = root.join("work");
    let agent = root.join("agent");
    let sessions = root.join("sessions");
    for dir in [&work, &agent, &sessions] {
        std::fs::create_dir_all(dir).expect("case dir");
    }
    for (file, content) in input
        .get("files")
        .and_then(Value::as_object)
        .expect("files")
    {
        std::fs::write(work.join(file), content.as_str().expect("file text")).expect("write input");
    }
    if let Some(seed) = input.get("seed") {
        let file = seed.get("file").and_then(Value::as_str).expect("seed file");
        let mut bytes = String::new();
        for line in seed
            .get("lines")
            .and_then(Value::as_array)
            .expect("seed lines")
        {
            bytes.push_str(
                &ovo_ai::json::to_string(line)
                    .expect("seed line json")
                    .replace("$ROOT", &root_text),
            );
            bytes.push('\n');
        }
        std::fs::write(sessions.join(file), bytes).expect("write seed session");
    }

    let faux = faux_for(input);
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    let models = Arc::new(models);
    let now = input.get("t0").and_then(Value::as_i64).expect("t0");
    let first_session_id = expected
        .get("phases")
        .and_then(Value::as_array)
        .and_then(|phases| phases.first())
        .and_then(|phase| phase.get("sessionLines"))
        .and_then(Value::as_array)
        .and_then(|lines| lines.first())
        .and_then(|line| line.get("id"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| {
            // `no-api-key` writes no session lines; the id is still visible in
            // the would-be session file name `<iso>_<uuid>.jsonl`.
            expected
                .get("phases")
                .and_then(Value::as_array)
                .and_then(|phases| phases.first())
                .and_then(|phase| phase.get("sessionFile"))
                .and_then(Value::as_str)
                .and_then(|name| name.rsplit('_').next())
                .and_then(|stem| stem.strip_suffix(".jsonl"))
                .map(str::to_owned)
        });
    let mut ids = std::collections::VecDeque::new();
    let opens_seeded_session = input
        .get("phases")
        .and_then(Value::as_array)
        .and_then(|phases| phases.first())
        .is_some_and(|phase| phase.get("open").and_then(Value::as_bool) == Some(true));
    if !opens_seeded_session {
        ids.push_back(first_session_id.expect("vector session id"));
    }
    let mut previous_summary_id: Option<&str> = None;
    for request in expected
        .get("phases")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|phase| {
            phase
                .get("prompts")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
        })
        .flat_map(|prompt| {
            prompt
                .get("requests")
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
        if is_summarization
            && let Some(id) = id
            && previous_summary_id != Some(id)
        {
            ids.push_back(id.to_owned());
        }
        if is_summarization {
            previous_summary_id = id;
        }
    }
    let sources = Arc::new(VectorSources {
        now: Mutex::new(now),
        counter: Mutex::new(0),
        ids: Mutex::new(ids),
    });

    let mut actual_phases = Vec::new();
    let mut previous_file: Option<PathBuf> = input
        .get("seed")
        .and_then(|seed| seed.get("file"))
        .and_then(Value::as_str)
        .map(|file| sessions.join(file));
    let mut byte_checked = 0usize;
    for (phase_index, phase_input) in input
        .get("phases")
        .and_then(Value::as_array)
        .expect("input phases")
        .iter()
        .enumerate()
    {
        let store = SessionStore::new(&agent, sources.clone());
        let create = phase_input.get("create").expect("create");
        let session = if phase_input.get("open").and_then(Value::as_bool) == Some(true) {
            store
                .open(previous_file.as_ref().expect("previous session file"), {
                    let mut options = OpenOptions::default();
                    options.session_dir = Some(sessions.clone());
                    options
                })
                .expect("open session")
        } else {
            store
                .create(&work.to_string_lossy(), {
                    let mut options = CreateOptions::default();
                    options.session_dir = Some(sessions.clone());
                    options
                })
                .expect("create session")
        };
        let mut settings_document = Map::new();
        if let Some(compaction) = input
            .get("settings")
            .and_then(|settings| settings.get("compaction"))
        {
            settings_document.insert("compaction".to_owned(), compaction.clone());
        }
        let mut options = RuntimeOptions::new(
            work.clone(),
            Arc::clone(&models),
            SettingsManager::in_memory(settings_document),
            Arc::new(LocalExecutor::new()),
            Arc::new(TokioSpawn),
            sources.clone(),
            PathBuf::from(
                input
                    .get("packageDir")
                    .and_then(Value::as_str)
                    .expect("packageDir"),
            ),
        );
        if let Some(model_id) = create.get("model").and_then(Value::as_str) {
            options.model = Some(
                faux.models()
                    .iter()
                    .find(|model| model.id == model_id)
                    .expect("create model")
                    .clone(),
            );
        }
        options.thinking_level = thinking(create.get("thinkingLevel").and_then(Value::as_str))
            .map(ModelThinkingLevel::from);
        options.tools = if create.get("noTools").and_then(Value::as_str) == Some("all") {
            ToolsOption::None
        } else if create.get("tools").is_some() {
            parse_tools_option(Some(strings(create, "tools")), false).expect("tools")
        } else {
            ToolsOption::Default
        };
        let runtime = Arc::new(
            SessionRuntime::new(options, session)
                .await
                .expect("runtime"),
        );
        let created = json!({
            "model": runtime.model().map(|model| format!("{}/{}", model.provider, model.id)),
            "thinkingLevel": thinking_wire(runtime.thinking_level()),
            "activeTools": runtime.active_tool_names(),
            "systemPrompt": runtime.system_prompt(),
            "modelFallbackMessage": runtime.model_fallback_message(),
        });
        let mut actual_prompts = Vec::new();
        for prompt_input in create_prompts(phase_input) {
            sources.set_now(now + prompt_input.get("at").and_then(Value::as_i64).unwrap_or(0));
            let requests = Arc::new(Mutex::new(Vec::new()));
            faux.set_responses(request_recorder(
                prompt_input
                    .get("responses")
                    .and_then(Value::as_array)
                    .expect("responses"),
                &requests,
            ));
            let mut error = None;
            let mut events = Vec::new();
            let mut compact = None;
            if let Some(compact_input) = prompt_input.get("compact") {
                let run = runtime
                    .compact(
                        compact_input
                            .get("customInstructions")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                    )
                    .await;
                let abort_delay = prompt_input
                    .get("abort")
                    .filter(|abort| {
                        abort.get("on").and_then(Value::as_str) == Some("compaction_start")
                    })
                    .and_then(|abort| abort.get("delayMs").and_then(Value::as_u64));
                let (compact_events, outcome) =
                    collect_compaction_run(run, Arc::clone(&runtime), abort_delay).await;
                events.extend(compact_events);
                compact = Some(outcome);
            } else {
                let images = prompt_input
                    .get("images")
                    .and_then(Value::as_array)
                    .map_or_else(Vec::new, |images| {
                        images
                            .iter()
                            .map(|image| {
                                serde_json::from_value::<ImageContent>(image.clone())
                                    .expect("image")
                            })
                            .collect()
                    });
                let prompt_result = runtime
                    .prompt(
                        prompt_input
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned(),
                        images,
                    )
                    .await;
                if let Ok(mut run) = prompt_result {
                    let mut abort_spawned = false;
                    let mut compaction_task = None;
                    while let Some(event) = run.next().await {
                        if !abort_spawned && let Some(abort) = prompt_input.get("abort") {
                            let on = abort.get("on").and_then(Value::as_str);
                            let text_delta = matches!(
                                &event,
                                SessionEvent::MessageUpdate { assistant_message_event, .. }
                                    if serde_json::to_value(assistant_message_event)
                                        .expect("assistant event")
                                        .get("type")
                                        .and_then(Value::as_str)
                                        == Some("text_delta")
                            );
                            if on == Some("text_delta") && text_delta {
                                abort_spawned = true;
                                if abort.get("action").and_then(Value::as_str) == Some("compact") {
                                    let runtime = Arc::clone(&runtime);
                                    compaction_task = Some(tokio::spawn(async move {
                                        let run = runtime.compact(None).await;
                                        collect_compaction_run(run, Arc::clone(&runtime), None)
                                            .await
                                    }));
                                } else {
                                    let runtime = Arc::clone(&runtime);
                                    tokio::spawn(async move {
                                        runtime.abort().await;
                                    });
                                }
                            } else if on == Some("tool_execution_start")
                                && matches!(event, SessionEvent::ToolExecutionStart { .. })
                            {
                                abort_spawned = true;
                                let runtime = Arc::clone(&runtime);
                                let delay =
                                    abort.get("delayMs").and_then(Value::as_u64).unwrap_or(0);
                                tokio::spawn(async move {
                                    tokio::time::sleep(std::time::Duration::from_millis(delay))
                                        .await;
                                    runtime.abort().await;
                                });
                            } else if on == Some("compaction_start")
                                && matches!(event, SessionEvent::CompactionStart { .. })
                            {
                                abort_spawned = true;
                                let runtime = Arc::clone(&runtime);
                                let delay =
                                    abort.get("delayMs").and_then(Value::as_u64).unwrap_or(0);
                                tokio::spawn(async move {
                                    tokio::time::sleep(std::time::Duration::from_millis(delay))
                                        .await;
                                    runtime.abort().await;
                                });
                            }
                        }
                        if let Some(recorded) = record_event(&event) {
                            events.push(recorded);
                        }
                    }
                    if let Some(task) = compaction_task {
                        let (compact_events, outcome) = task.await.expect("compaction task");
                        events.extend(compact_events);
                        compact = Some(outcome);
                    }
                } else if let Err(prompt_error) = prompt_result {
                    error = Some(prompt_error.to_string());
                }
            }
            let print = error.as_ref().map_or_else(
                || print_outcome(&runtime),
                |error| json!({"stdout":"","stderr":format!("{error}\n"),"exitCode":1}),
            );
            let mut actual = Map::new();
            if let Some(compact) = compact {
                actual.insert("compact".to_owned(), compact);
            }
            actual.insert(
                "requests".to_owned(),
                json!(requests.lock().expect("requests").clone()),
            );
            actual.insert("events".to_owned(), json!(events));
            actual.insert("error".to_owned(), error.map_or(Value::Null, Value::String));
            actual.insert("print".to_owned(), print);
            actual.insert("systemPrompt".to_owned(), json!(runtime.system_prompt()));
            actual.insert("activeTools".to_owned(), json!(runtime.active_tool_names()));
            actual.insert("pendingResponses".to_owned(), json!(faux.pending_count()));
            actual_prompts.push(Value::Object(actual));
            sources.set_now(now);
        }
        runtime.close().await;
        let file = runtime.session_file().expect("session file");
        previous_file = Some(file.clone());
        let file_name = file
            .file_name()
            .expect("session file name")
            .to_string_lossy()
            .into_owned();
        let raw_lines = if file.exists() {
            session_lines(&file)
        } else {
            Vec::new()
        };
        let expected_lines = expected
            .get("phases")
            .and_then(Value::as_array)
            .and_then(|phases| phases.get(phase_index))
            .and_then(|phase| phase.get("sessionLines"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for ((raw, _actual_line), expected_line) in raw_lines.iter().zip(expected_lines.iter()) {
            // Key order is construction-dependent upstream: agent-loop.ts L368 and
            // withToolChanges L377-L384 put timestamp before toolsAdded/toolsRemoved,
            // while ai/utils/transcript.ts L17-L22 and L89-L95 put toolsAdded first.
            // A serde struct cannot reproduce both orders; session files are specified
            // by value, so tool-carrying system messages are parity class `key-order`.
            let key_order_system = expected_line.get("message").is_some_and(|message| {
                message.get("role").and_then(Value::as_str) == Some("system")
                    && (message.get("toolsAdded").is_some()
                        || message.get("toolsRemoved").is_some())
            });
            if !has_masked_field(expected_line) && !key_order_system {
                let expected_text =
                    ovo_ai::json::to_string(&normalize_root(expected_line, &root_text))
                        .expect("expected line json");
                assert_eq!(
                    raw.replace(&root_text, "$ROOT"),
                    expected_text,
                    "{name}: session line bytes"
                );
                byte_checked += 1;
            }
        }
        actual_phases.push(json!({
            "created": created,
            "prompts": actual_prompts,
            "sessionFiles": sorted_session_files(&sessions),
            "sessionFile": file_name,
            "sessionLines": if file.exists() {
                json!(raw_lines.into_iter().map(|(_, line)| line).collect::<Vec<_>>())
            } else {
                Value::Null
            },
        }));
    }

    let mut actual = normalize_root(
        &json!({"phases": actual_phases, "workFiles": work_files(&work)}),
        &root_text,
    );
    let expected = normalize_root(&expected, &root_text);
    align_duration_presence(&mut actual, &expected);
    let actual = mask_wall_clock(&actual);
    let expected = mask_wall_clock(&expected);
    assert_json_equal(name, &actual, &expected);
    println!("{name}: pass byte_lines={byte_checked}");
    byte_checked
}

fn create_prompts(phase_input: &Value) -> Vec<Value> {
    phase_input
        .get("prompts")
        .and_then(Value::as_array)
        .expect("prompts")
        .clone()
}

fn has_abort(case: &Value) -> bool {
    case.get("input")
        .and_then(|input| input.get("phases"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|phase| {
            phase
                .get("prompts")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
        })
        .any(|prompt| prompt.get("abort").is_some())
}

/// parity: HARNESS-SESSION
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn harness_session_vectors_without_realtime_aborts() {
    for case in vector_cases("vectors/harness/session.json") {
        if !has_abort(&case) {
            run_case(&case).await;
        }
    }
}

/// parity: HARNESS-SESSION
#[tokio::test(flavor = "current_thread")]
async fn harness_session_vectors_realtime_aborts() {
    for case in vector_cases("vectors/harness/session.json") {
        if has_abort(&case) {
            run_case(&case).await;
        }
    }
}

/// parity: HARNESS-COMPACTION-SESSION
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn harness_compaction_session_vectors_without_realtime_aborts() {
    for case in vector_cases("vectors/harness/compaction-session.json") {
        if !has_abort(&case) {
            run_case(&case).await;
        }
    }
}

/// parity: HARNESS-COMPACTION-SESSION
#[tokio::test(flavor = "current_thread")]
async fn harness_compaction_session_vectors_realtime_aborts() {
    for case in vector_cases("vectors/harness/compaction-session.json") {
        if has_abort(&case) {
            run_case(&case).await;
        }
    }
}
