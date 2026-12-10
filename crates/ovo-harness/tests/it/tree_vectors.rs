//! Replay of upstream runtime tree-navigation vectors.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use futures::future::BoxFuture;
use ovo_ai::models::{CreateModelsOptions, create_models};
use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::model::ModelThinkingLevel;
use ovo_config::SettingsManager;
use ovo_harness::{AgentSession, AgentSessionOptions, NavigateTreeOptions};
use ovo_session::{CreateOptions, OpenOptions, SessionStore};
use ovo_testkit::faux::FauxResponseStep;
use ovo_testkit::support::vector_cases;
use ovo_tools::LocalExecutor;
use serde_json::{Map, Value, json};

use super::support::{
    TokioSpawn, VectorSources, align_duration_presence, assert_json_equal, faux_for,
    mask_wall_clock, normalize_root, padded_root, record_event, session_lines, thinking_wire,
};

fn encoded_root(root: &str) -> String {
    root.trim_start_matches(['/', '\\'])
        .replace(['/', '\\', ':'], "-")
}

fn replace_encoded(value: &Value, encoded: &str) -> Value {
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

fn normalize_runtime_root(value: &Value, root: &str) -> Value {
    let normalized = normalize_root(value, root);
    let encoded = encoded_root(root);
    replace_encoded(&normalized, &encoded)
}

fn navigate_options(value: Option<&Value>) -> NavigateTreeOptions {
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

fn thinking_level(text: &str) -> ModelThinkingLevel {
    match text {
        "minimal" => ovo_ai::types::model::ThinkingLevel::Minimal.into(),
        "low" => ovo_ai::types::model::ThinkingLevel::Low.into(),
        "medium" => ovo_ai::types::model::ThinkingLevel::Medium.into(),
        "high" => ovo_ai::types::model::ThinkingLevel::High.into(),
        "xhigh" => ovo_ai::types::model::ThinkingLevel::Xhigh.into(),
        "max" => ovo_ai::types::model::ThinkingLevel::Max.into(),
        _ => ModelThinkingLevel::Off,
    }
}

fn result_object(result: Value) -> Map<String, Value> {
    let mut object = Map::new();
    object.insert("result".to_owned(), result);
    object
}

fn error_object(error: impl std::fmt::Display) -> Map<String, Value> {
    let mut object = Map::new();
    object.insert("error".to_owned(), json!(error.to_string()));
    object
}

fn perform(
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
                match runtime.prompt(text, Vec::new()).await {
                    Ok(mut run) => {
                        let abort_delay = step.get("abortRetryAfterMs").and_then(Value::as_u64);
                        let mut abort_retry_spawned = false;
                        while let Some(event) = run.next().await {
                            if !abort_retry_spawned
                                && let Some(delay) = abort_delay
                                && matches!(event, ovo_harness::SessionEvent::AutoRetryStart { .. })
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
                        result_object(Value::Null)
                    }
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
                runtime.set_thinking_level(thinking_level(level)).await;
                result_object(Value::Null)
            }
            "getUserMessagesForForking" => result_object(
                serde_json::to_value(runtime.user_messages_for_forking().await)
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

async fn record_during(
    runtime: Arc<AgentSession>,
    step: Value,
    refs: Arc<HashMap<String, String>>,
) -> Value {
    let mut object = perform(Arc::clone(&runtime), step, refs).await;
    object.insert("isCompacting".to_owned(), json!(runtime.is_compacting()));
    object.insert("isStreaming".to_owned(), json!(runtime.is_streaming()));
    Value::Object(object)
}

fn request_recorder(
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

fn summarization_ids(expected: &Value) -> VecDeque<String> {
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

async fn entry_count(runtime: &AgentSession) -> usize {
    runtime
        .read_session(|session| session.session().entry_count())
        .await
        .expect("read session")
}

async fn entries_from(runtime: &AgentSession, from: usize) -> Vec<Value> {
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

async fn leaf_id(runtime: &AgentSession) -> Value {
    let leaf = runtime
        .read_session(|session| session.session().leaf_id().map(str::to_owned))
        .await
        .expect("read leaf");
    leaf.map_or(Value::Null, Value::String)
}

async fn run_case(case: &Value) {
    let name = case.get("name").and_then(Value::as_str).expect("case name");
    let input = case.get("input").expect("input");
    let expected = case.get("expected").expect("expected").clone();
    let temp_root = std::fs::canonicalize(std::env::temp_dir()).expect("canonical tempdir");
    let temp = tempfile::Builder::new()
        .prefix("ovo-runtime-")
        .tempdir_in(temp_root)
        .expect("tempdir");
    let root = padded_root(temp.path());
    let root_text = root.to_string_lossy().into_owned();
    let work = root.join("work");
    let agent = root.join("agent");
    let sessions = root.join("sessions");
    for dir in [
        &work,
        &agent,
        &sessions,
        &root.join("home"),
        &root.join("tmp"),
    ] {
        std::fs::create_dir_all(dir).expect("case dir");
    }

    let now = input.get("t0").and_then(Value::as_i64).expect("t0");
    let ids = summarization_ids(&expected);
    let sources = Arc::new(VectorSources::new(now, ids));
    let store = SessionStore::new(&agent, sources.clone());
    let create_options = {
        let mut options = CreateOptions::default();
        options.session_dir = Some(sessions.clone());
        options
    };
    let session = if let Some(seed) = input.get("seed") {
        let writer = store
            .create(&work.to_string_lossy(), create_options)
            .expect("seed writer");
        let file = writer.session_file().expect("seed file").to_path_buf();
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
        std::fs::write(&file, bytes).expect("write seed session");
        drop(writer);
        store
            .open(&file, {
                let mut options = OpenOptions::default();
                options.session_dir = Some(sessions.clone());
                options
            })
            .expect("open seed session")
    } else {
        store
            .create(&work.to_string_lossy(), create_options)
            .expect("create session")
    };

    let faux = faux_for(input);
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    let settings = input
        .get("settings")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let options = AgentSessionOptions::new(
        work.clone(),
        models,
        SettingsManager::in_memory(settings),
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources.clone(),
        std::path::PathBuf::from(
            input
                .get("packageDir")
                .and_then(Value::as_str)
                .expect("packageDir"),
        ),
    );
    let runtime = Arc::new(AgentSession::new(options, session).await.expect("runtime"));
    let mut subscriber = runtime.subscribe();
    let refs = Arc::new(
        input
            .get("refs")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
            .filter_map(|(key, value)| value.as_str().map(|id| (key.clone(), id.to_owned())))
            .collect::<HashMap<_, _>>(),
    );

    let mut actual_steps = Vec::new();
    for step in input.get("steps").and_then(Value::as_array).expect("steps") {
        sources.set_now(now + step.get("at").and_then(Value::as_i64).unwrap_or(0));
        while subscriber.try_recv().is_ok() {}
        let requests = Arc::new(Mutex::new(Vec::new()));
        let during_record = Arc::new(Mutex::new(None));
        faux.set_responses(request_recorder(
            step.get("responses")
                .and_then(Value::as_array)
                .expect("responses"),
            &requests,
            &runtime,
            &refs,
            step.get("during").cloned(),
            Arc::clone(&during_record),
        ));
        let entries_before = entry_count(runtime.as_ref()).await;
        let recorded = perform(Arc::clone(&runtime), step.clone(), Arc::clone(&refs)).await;
        tokio::task::yield_now().await;
        let mut events = Vec::new();
        while let Ok(event) = subscriber.try_recv() {
            if let Some(recorded_event) = record_event(&event) {
                events.push(recorded_event);
            }
        }
        let mut actual = recorded;
        let during = during_record.lock().expect("during").clone();
        if let Some(during) = during {
            actual.insert("during".to_owned(), during);
        }
        actual.insert(
            "requests".to_owned(),
            json!(requests.lock().expect("requests").clone()),
        );
        actual.insert("events".to_owned(), json!(events));
        actual.insert(
            "newEntries".to_owned(),
            json!(entries_from(runtime.as_ref(), entries_before).await),
        );
        actual.insert("leafId".to_owned(), leaf_id(runtime.as_ref()).await);
        actual.insert(
            "sessionName".to_owned(),
            runtime
                .session_name()
                .await
                .map_or(Value::Null, Value::String),
        );
        actual.insert(
            "thinkingLevel".to_owned(),
            json!(thinking_wire(runtime.thinking_level())),
        );
        actual.insert("isCompacting".to_owned(), json!(runtime.is_compacting()));
        actual.insert(
            "messages".to_owned(),
            serde_json::to_value(runtime.messages()).expect("messages"),
        );
        actual.insert("pendingResponses".to_owned(), json!(faux.pending_count()));
        actual_steps.push(Value::Object(actual));
        sources.set_now(now);
    }

    let session_id = runtime
        .read_session(|session| session.session().session_id().to_owned())
        .await
        .expect("session id");
    let file = runtime.session_file().expect("session file");
    runtime.close().await;
    let actual = normalize_runtime_root(
        &json!({
            "sessionIds": [session_id],
            "steps": actual_steps,
            "sessionFile": file.file_name().expect("session file name").to_string_lossy(),
            "sessionLines": if file.exists() {
                json!(session_lines(&file).into_iter().map(|(_, line)| line).collect::<Vec<_>>())
            } else {
                Value::Null
            },
        }),
        &root_text,
    );
    let expected = normalize_runtime_root(&expected, &root_text);
    let mut actual = actual;
    let expected = expected;
    align_duration_presence(&mut actual, &expected);
    let actual = mask_wall_clock(&actual);
    let expected = mask_wall_clock(&expected);
    assert_json_equal(name, &actual, &expected);
    println!("{name}: pass");
}

/// parity: RUNTIME-TREE-NAV
/// parity: COMPACT-BRANCH-SUMMARY
/// parity: SESSION-CONTEXT-EDIT
/// parity: RUNTIME-RECOVERY
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn runtime_tree_vectors() {
    for case in vector_cases("vectors/harness/tree.json") {
        run_case(&case).await;
    }
}
