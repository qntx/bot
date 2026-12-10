//! Replay of upstream harness session vectors.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use ovo_ai::models::{CreateModelsOptions, create_models};
use ovo_ai::types::content::ImageContent;
use ovo_ai::types::model::ModelThinkingLevel;
use ovo_config::SettingsManager;
use ovo_harness::tools::{ToolsOption, parse_tools_option};
use ovo_harness::{AgentSession, AgentSessionOptions, SessionEvent};
use ovo_session::{CreateOptions, OpenOptions, SessionStore};
use ovo_testkit::support::vector_cases;
use ovo_tools::LocalExecutor;
use serde_json::{Map, Value, json};

use super::support::{
    TokioSpawn, VectorSources, align_duration_presence, assert_json_equal, faux_for,
    has_masked_field, mask_wall_clock, normalize_root, padded_root, record_event, request_recorder,
    session_lines, sorted_session_files, strings, thinking, thinking_wire,
};

fn print_outcome(runtime: &AgentSession) -> Value {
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
    runtime: Arc<AgentSession>,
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
    let sources = Arc::new(VectorSources::new(now, ids));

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
        let mut options = AgentSessionOptions::new(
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
        let runtime = Arc::new(AgentSession::new(options, session).await.expect("runtime"));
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
/// parity: RUNTIME-RECOVERY
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn harness_session_vectors_without_realtime_aborts() {
    for case in vector_cases("vectors/harness/session.json") {
        if !has_abort(&case) {
            run_case(&case).await;
        }
    }
}

/// parity: HARNESS-SESSION
/// parity: RUNTIME-RECOVERY
#[tokio::test(flavor = "current_thread")]
async fn harness_session_vectors_realtime_aborts() {
    for case in vector_cases("vectors/harness/session.json") {
        if has_abort(&case) {
            run_case(&case).await;
        }
    }
}

/// parity: HARNESS-COMPACTION-SESSION
/// parity: RUNTIME-RECOVERY
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn harness_compaction_session_vectors_without_realtime_aborts() {
    for case in vector_cases("vectors/harness/compaction-session.json") {
        if !has_abort(&case) {
            run_case(&case).await;
        }
    }
}

/// parity: HARNESS-COMPACTION-SESSION
/// parity: RUNTIME-RECOVERY
#[tokio::test(flavor = "current_thread")]
async fn harness_compaction_session_vectors_realtime_aborts() {
    for case in vector_cases("vectors/harness/compaction-session.json") {
        if has_abort(&case) {
            run_case(&case).await;
        }
    }
}
