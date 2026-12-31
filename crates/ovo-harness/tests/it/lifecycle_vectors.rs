//! Replay of upstream runtime lifecycle vectors (new session, switch,
//! fork/clone, import, session stats).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt};
use ovo_ai::models::{CreateModelsOptions, create_models};
use ovo_config::SettingsManager;
use ovo_harness::{
    AgentSession, AgentSessionOptions, AgentSessionRuntime, CreatedSession, FactoryError,
    ForkPosition, SessionFactory, SessionRequest,
};
use ovo_session::{CreateOptions, OpenOptions, SessionManager, SessionStore};
use ovo_testkit::support::vector_cases;
use ovo_tools::LocalExecutor;
use serde_json::{Map, Value, json};

use super::support::{
    TokioSpawn, VectorSources, align_duration_presence, assert_json_equal, concurrently,
    entries_from, entry_count, faux_for, leaf_id, mask_wall_clock, normalize_runtime_root,
    padded_root, perform, record_event, request_recorder_during, session_lines, thinking_wire,
};

/// The generator's `createRuntime` factory: in-memory settings, the faux
/// models, no resources; every replacement builds the same session shape.
struct VectorFactory {
    models: Arc<ovo_ai::models::Models>,
    settings: Map<String, Value>,
    sources: Arc<VectorSources>,
    package_dir: PathBuf,
}

impl SessionFactory for VectorFactory {
    fn create(
        &self,
        request: SessionRequest,
    ) -> BoxFuture<'_, Result<CreatedSession, FactoryError>> {
        Box::pin(async move {
            let options = AgentSessionOptions::new(
                request.cwd.clone(),
                Arc::clone(&self.models),
                SettingsManager::in_memory(self.settings.clone()),
                Arc::new(LocalExecutor::new()),
                Arc::new(TokioSpawn),
                self.sources.clone(),
                self.package_dir.clone(),
            );
            match AgentSession::new(options, request.manager).await {
                Ok(session) => Ok(CreatedSession::new(session, Vec::new())),
                Err(error) => {
                    let boxed: FactoryError = Box::new(error);
                    Err(boxed)
                }
            }
        })
    }
}

/// A file reference, or a `$ROOT`-based path.
fn file_path(value: &str, refs: &HashMap<String, String>, root: &str) -> String {
    refs.get(value)
        .cloned()
        .unwrap_or_else(|| value.to_owned())
        .replace("$ROOT", root)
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

fn cancelled_result() -> Map<String, Value> {
    result_object(json!({"cancelled": false}))
}

/// One lifecycle step on the runtime; the tree ops delegate to the shared
/// session-level performer.
async fn perform_lifecycle(
    runtime: &mut AgentSessionRuntime,
    step: &Value,
    session: &Arc<AgentSession>,
    refs: &HashMap<String, String>,
    root: &str,
) -> Map<String, Value> {
    match step.get("op").and_then(Value::as_str).unwrap_or("") {
        "newSession" => {
            let parent = step
                .get("parentSession")
                .and_then(Value::as_str)
                .map(|value| file_path(value, refs, root));
            match runtime.new_session(parent.as_deref()).await {
                Ok(ovo_harness::TransitionOutcome::Applied(())) => cancelled_result(),
                Ok(ovo_harness::TransitionOutcome::Cancelled) => {
                    let mut object = Map::new();
                    object.insert("result".to_owned(), json!({ "cancelled": true }));
                    object
                }
                Err(error) => error_object(error),
            }
        }
        "switchSession" => {
            let path = step
                .get("session")
                .and_then(Value::as_str)
                .map_or_default(|value| file_path(value, refs, root));
            let cwd_override = step
                .get("cwdOverride")
                .and_then(Value::as_str)
                .map(|value| file_path(value, refs, root));
            match runtime
                .switch_session(Path::new(&path), cwd_override.as_deref().map(Path::new))
                .await
            {
                Ok(ovo_harness::TransitionOutcome::Applied(())) => cancelled_result(),
                Ok(ovo_harness::TransitionOutcome::Cancelled) => {
                    let mut object = Map::new();
                    object.insert("result".to_owned(), json!({ "cancelled": true }));
                    object
                }
                Err(error) => error_object(error),
            }
        }
        "fork" => {
            let target = step
                .get("target")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let target_id = if target == "$leaf" {
                session
                    .read_session(|manager| manager.session().leaf_id().map(str::to_owned))
                    .await
                    .expect("read leaf")
                    .unwrap_or_default()
            } else {
                refs.get(target)
                    .cloned()
                    .unwrap_or_else(|| target.to_owned())
            };
            let position = match step.get("position").and_then(Value::as_str) {
                Some("at") => ForkPosition::At,
                _ => ForkPosition::Before,
            };
            match runtime.fork(&target_id, position).await {
                Ok(ovo_harness::TransitionOutcome::Applied(selected_text)) => {
                    let mut object = Map::new();
                    object.insert("targetId".to_owned(), json!(target_id));
                    let mut result = Map::new();
                    result.insert("cancelled".to_owned(), json!(false));
                    if let Some(text) = selected_text {
                        result.insert("selectedText".to_owned(), json!(text));
                    }
                    object.insert("result".to_owned(), Value::Object(result));
                    object
                }
                Ok(ovo_harness::TransitionOutcome::Cancelled) => {
                    let mut object = Map::new();
                    object.insert("targetId".to_owned(), json!(target_id));
                    object.insert("result".to_owned(), json!({ "cancelled": true }));
                    object
                }
                Err(error) => error_object(error),
            }
        }
        "importFromJsonl" => {
            let source = step
                .get("source")
                .and_then(Value::as_str)
                .map_or_default(|value| file_path(value, refs, root));
            let cwd_override = step
                .get("cwdOverride")
                .and_then(Value::as_str)
                .map(|value| file_path(value, refs, root));
            match runtime
                .import_from_jsonl(Path::new(&source), cwd_override.as_deref().map(Path::new))
                .await
            {
                Ok(ovo_harness::TransitionOutcome::Applied(())) => cancelled_result(),
                Ok(ovo_harness::TransitionOutcome::Cancelled) => {
                    let mut object = Map::new();
                    object.insert("result".to_owned(), json!({ "cancelled": true }));
                    object
                }
                Err(error) => error_object(error),
            }
        }
        "getSessionStats" => result_object(
            serde_json::to_value(session.session_stats().await.expect("session read"))
                .expect("stats json"),
        ),
        _ => perform(Arc::clone(session), step.clone(), Arc::new(refs.clone())).await,
    }
}

/// Directories the scenario declares (`dirs` in the input) exist before the
/// runtime starts — nothing more: header cwds of missing-directory scenarios
/// must stay missing, and expected error strings are assertions, never input.
pub(super) fn prepare_scenario_dirs(input: &Value, root_text: &str) {
    for dir in input
        .get("dirs")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
    {
        std::fs::create_dir_all(dir.replace("$ROOT", root_text)).expect("scenario dir");
    }
}

/// Write the vector's `lines` (already `$ROOT`-normalized) to `path`,
/// expanding `$ROOT`, joined with `\n` plus a trailing newline.
fn write_lines(path: &Path, lines: &[Value], root: &str) {
    let mut bytes = String::new();
    for line in lines {
        bytes.push_str(
            &ovo_ai::json::to_string(line)
                .expect("line json")
                .replace("$ROOT", root),
        );
        bytes.push('\n');
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("line parent");
    }
    std::fs::write(path, bytes).expect("write lines");
}

/// Every `.jsonl` file under `root`, sorted by path. An unreadable
/// directory fails the case: swallowing the error would silently compare a
/// partial inventory against the full expected one.
pub(super) fn session_files_under(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir)
            .unwrap_or_else(|error| panic!("read_dir {}: {error}", dir.display()));
        for entry in entries {
            let path = entry
                .unwrap_or_else(|error| panic!("dir entry in {}: {error}", dir.display()))
                .path();
            if path.is_dir() {
                stack.push(path);
            } else if path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().ends_with(".jsonl"))
            {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

fn messages_json(messages: &[ovo_session::ContextMessage]) -> Value {
    Value::Array(
        messages
            .iter()
            .map(|message| Value::Object(message.as_map().clone()))
            .collect(),
    )
}

/// Project `lines` as a session file: write them to `scratch`, open with
/// the store, and serialize `build_session_context` plus the leaf exactly
/// as the generator records them.
fn project_lines(store: &SessionStore, scratch: &Path, lines: &[Value], root: &str) -> Value {
    write_lines(scratch, lines, root);
    let manager = store
        .open(scratch, OpenOptions::default())
        .expect("open projection");
    let context = manager.session().build_session_context();
    let leaf = manager.session().leaf_id().map(str::to_owned);
    json!({
        "context": {
            "messages": messages_json(&context.messages),
            "thinkingLevel": context.thinking_level,
            "model": context.model.as_ref().map_or(Value::Null, |model| {
                json!({ "provider": model.provider, "modelId": model.model_id })
            }),
        },
        "leafId": leaf.map_or(Value::Null, Value::String),
    })
}

/// Execute one lifecycle step while pumping `session`'s subscription
/// concurrently so streams exceeding the 256-event channel bound never stall.
async fn execute_lifecycle_step(
    runtime: &mut AgentSessionRuntime,
    step: &Value,
    session: &Arc<AgentSession>,
    subscriber: &mut ovo_harness::SessionEvents,
    refs: &HashMap<String, String>,
    root_text: &str,
) -> (Map<String, Value>, Vec<Value>) {
    let mut pumped = Vec::new();
    let recorded = concurrently(
        subscriber,
        &mut pumped,
        perform_lifecycle(runtime, step, session, refs, root_text),
    )
    .await;
    tokio::task::yield_now().await;
    let mut events = Vec::new();
    for event in pumped {
        if let Some(recorded_event) = record_event(&event) {
            events.push(recorded_event);
        }
    }
    while let Some(Some(event)) = subscriber.next().now_or_never() {
        if let Some(recorded_event) = record_event(&event) {
            events.push(recorded_event);
        }
    }
    (recorded, events)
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
    let ids = expected
        .get("sessionIds")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect::<std::collections::VecDeque<_>>();
    let sources = Arc::new(VectorSources::new(now, ids));
    let store = SessionStore::new(&agent, sources.clone());

    prepare_scenario_dirs(input, &root_text);

    // Files written before the runtime starts (`files` in the generator).
    for file in input
        .get("files")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let path = file
            .get("path")
            .and_then(Value::as_str)
            .expect("file path")
            .replace("$ROOT", &root_text);
        let lines = file
            .get("lines")
            .and_then(Value::as_array)
            .expect("file lines");
        write_lines(Path::new(&path), lines, &root_text);
    }

    // Entry ids come from one process-wide counter upstream: the verbatim
    // input files embed the ids that counter produced, so the replay
    // consumes the same number before the runtime writes its first entry.
    let mut embedded_entries = 0usize;
    for file in input
        .get("files")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .chain(input.get("seed"))
    {
        embedded_entries += file
            .get("lines")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|line| {
                line.get("type").and_then(Value::as_str) != Some("session")
                    && line.get("id").and_then(Value::as_str).is_some()
            })
            .count();
    }
    sources.skip_uuids(embedded_entries);

    let manager = if input.get("inMemory").and_then(Value::as_bool) == Some(true) {
        let session = ovo_session::Session::new(
            &work.to_string_lossy(),
            ovo_session::NewSessionOptions::default(),
            sources.clone(),
        )
        .expect("in-memory session");
        SessionManager::in_memory(session)
    } else if let Some(seed) = input.get("seed") {
        let relative = seed.get("file").and_then(Value::as_str).expect("seed file");
        let file = sessions.join(relative);
        let lines = seed
            .get("lines")
            .and_then(Value::as_array)
            .expect("seed lines");
        write_lines(&file, lines, &root_text);
        store
            .open(&file, {
                let mut options = OpenOptions::default();
                options.session_dir = Some(sessions.clone());
                options
            })
            .expect("open seed session")
    } else {
        store
            .create(&work.to_string_lossy(), {
                let mut options = CreateOptions::default();
                options.session_dir = Some(sessions.clone());
                options
            })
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
    let factory = Arc::new(VectorFactory {
        models,
        settings,
        sources: Arc::clone(&sources),
        package_dir: PathBuf::from(
            input
                .get("packageDir")
                .and_then(Value::as_str)
                .expect("packageDir"),
        ),
    });
    let mut runtime =
        AgentSessionRuntime::start(store, factory, SessionRequest::new(work.clone(), manager))
            .await
            .expect("runtime start");

    let refs: HashMap<String, String> = input
        .get("refs")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(key, value)| value.as_str().map(|id| (key.clone(), id.to_owned())))
        .collect();
    let refs_shared = Arc::new(refs.clone());

    let mut actual_steps = Vec::new();
    for step in input.get("steps").and_then(Value::as_array).expect("steps") {
        sources.set_now(now + step.get("at").and_then(Value::as_i64).unwrap_or(0));
        let session = Arc::clone(runtime.session());
        let mut subscriber = session.subscribe();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let during_record = Arc::new(Mutex::new(None));
        faux.set_responses(request_recorder_during(
            step.get("responses")
                .and_then(Value::as_array)
                .expect("responses"),
            &requests,
            &session,
            &refs_shared,
            step.get("during").cloned(),
            Arc::clone(&during_record),
        ));
        let entries_before = entry_count(&session).await;
        let (recorded, events) = execute_lifecycle_step(
            &mut runtime,
            step,
            &session,
            &mut subscriber,
            &refs,
            &root_text,
        )
        .await;
        let current = Arc::clone(runtime.session());
        // A replaced session's entries are all new to the step.
        let from = if Arc::ptr_eq(&current, &session) {
            entries_before
        } else {
            0
        };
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
            json!(entries_from(&current, from).await),
        );
        actual.insert("leafId".to_owned(), leaf_id(&current).await);
        actual.insert(
            "sessionName".to_owned(),
            current
                .session_name()
                .await
                .expect("session read")
                .map_or(Value::Null, Value::String),
        );
        actual.insert(
            "thinkingLevel".to_owned(),
            json!(thinking_wire(current.thinking_level())),
        );
        actual.insert("isCompacting".to_owned(), json!(current.is_compacting()));
        actual.insert(
            "messages".to_owned(),
            serde_json::to_value(current.messages()).expect("messages"),
        );
        actual.insert("pendingResponses".to_owned(), json!(faux.pending_count()));
        actual.insert(
            "sessionFile".to_owned(),
            current
                .session_file()
                .map_or(Value::Null, |file| json!(file.to_string_lossy())),
        );
        actual.insert("sessionId".to_owned(), json!(current.session_id()));
        actual.insert(
            "cwd".to_owned(),
            json!(runtime.cwd().to_string_lossy().into_owned()),
        );
        actual.insert(
            "stats".to_owned(),
            serde_json::to_value(current.session_stats().await.expect("session read"))
                .expect("stats json"),
        );
        actual_steps.push(Value::Object(actual));
        sources.set_now(now);
    }

    let final_file = runtime.session().session_file();
    runtime.dispose().await;
    // A lifecycle step may leave the runtime on a session that has not been written yet.
    let lines = final_file
        .as_ref()
        .filter(|file| file.exists())
        .map(|file| {
            session_lines(file)
                .into_iter()
                .map(|(_, line)| line)
                .collect::<Vec<_>>()
        });

    let files_actual: Vec<Value> = session_files_under(&root)
        .iter()
        .map(|path| {
            json!({
                "path": path.to_string_lossy(),
                "lines": session_lines(path).into_iter().map(|(_, line)| line).collect::<Vec<_>>(),
            })
        })
        .collect();
    // The interop check: ovo projects what pi wrote. Write pi's lines to a
    // scratch path outside the root and open them with the store.
    let projection_store = SessionStore::new(&agent, sources.clone());
    let scratch = temp.path().join("scratch.jsonl");
    let mut projections_actual = Vec::new();
    for file in expected
        .get("sessionFiles")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let lines = file
            .get("lines")
            .and_then(Value::as_array)
            .expect("session file lines");
        projections_actual.push(project_lines(
            &projection_store,
            &scratch,
            lines,
            &root_text,
        ));
    }
    if scratch.exists() {
        std::fs::remove_file(&scratch).expect("remove scratch");
    }

    let session_file_relative = final_file.as_ref().and_then(|file| {
        file.strip_prefix(&sessions)
            .ok()
            .map(|relative| relative.to_string_lossy().into_owned())
    });
    let actual = normalize_runtime_root(
        &json!({
            "steps": actual_steps,
            "sessionFile": session_file_relative.map_or(Value::Null, Value::String),
            "sessionLines": lines.map_or(Value::Null, |lines| json!(lines)),
            "sessionFiles": files_actual,
            "projections": projections_actual,
            "idsExhausted": sources.ids_exhausted(),
        }),
        &root_text,
    );
    let files_expected: Vec<Value> = expected
        .get("sessionFiles")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|file| {
            json!({
                "path": file.get("path").cloned().unwrap_or(Value::Null),
                "lines": file.get("lines").cloned().unwrap_or(Value::Null),
            })
        })
        .collect();
    let projections_expected: Vec<Value> = expected
        .get("sessionFiles")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|file| {
            json!({
                "context": file.get("context").cloned().unwrap_or(Value::Null),
                "leafId": file.get("leafId").cloned().unwrap_or(Value::Null),
            })
        })
        .collect();
    let mut expected_trimmed = expected.as_object().expect("expected object").clone();
    expected_trimmed.shift_remove("sessionIds");
    expected_trimmed.shift_remove("sessionFiles");
    expected_trimmed.insert("sessionFiles".to_owned(), json!(files_expected));
    expected_trimmed.insert("projections".to_owned(), json!(projections_expected));
    expected_trimmed.insert("idsExhausted".to_owned(), json!(true));
    let mut actual = actual;
    let expected = normalize_runtime_root(&Value::Object(expected_trimmed), &root_text);
    align_duration_presence(&mut actual, &expected);
    let actual = mask_wall_clock(&actual);
    let expected = mask_wall_clock(&expected);
    assert_json_equal(name, &actual, &expected);
    println!("{name}: pass");
}

/// parity: RUNTIME-LIFECYCLE
/// parity: SESSION-FORK-CLONE
/// parity: RUNTIME-STATS
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn runtime_lifecycle_vectors() {
    for case in vector_cases("vectors/harness/lifecycle.json") {
        run_case(&case).await;
    }
}

/// A prompt step emitting >256 subscription events completes without stalling
/// because `execute_lifecycle_step` drains the subscriber concurrently with
/// `perform_lifecycle`.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn long_prompt_subscription() {
    let temp = tempfile::tempdir().expect("tempdir");
    let root = temp.path();
    let root_text = root.to_string_lossy().into_owned();
    let work = root.join("work");
    let agent = root.join("agent");
    let sessions = root.join("sessions");
    for dir in [&work, &agent, &sessions] {
        std::fs::create_dir_all(dir).expect("dir");
    }
    let faux = ovo_testkit::faux::faux_provider(ovo_testkit::faux::FauxOptions {
        token_size: Some(ovo_testkit::faux::FauxTokenSize {
            min: Some(1),
            max: Some(1),
        }),
        ..ovo_testkit::faux::FauxOptions::default()
    })
    .expect("faux");
    // 300 1-token (4-char) chunks -> 300 TextDelta events (> 256-event channel capacity).
    faux.set_responses(vec![super::text_message(&"abcd".repeat(300))]);
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    let sources = Arc::new(VectorSources::new(
        1_767_323_045_678,
        std::collections::VecDeque::from([String::from("019b7ca9-8f2e-7000-8000-000000000001")]),
    ));
    let store = SessionStore::new(&agent, sources.clone());
    let manager = store
        .create(&work.to_string_lossy(), {
            let mut options = CreateOptions::default();
            options.session_dir = Some(sessions);
            options
        })
        .expect("session");
    let factory = Arc::new(VectorFactory {
        models,
        settings: Map::new(),
        sources,
        package_dir: root.to_path_buf(),
    });
    let mut runtime =
        AgentSessionRuntime::start(store, factory, SessionRequest::new(work, manager))
            .await
            .expect("runtime");
    let session = Arc::clone(runtime.session());
    let mut subscriber = session.subscribe();
    let step = json!({"op": "prompt", "text": "stream long"});
    let refs = HashMap::new();
    let (recorded, events) = Box::pin(super::support::bounded(
        &session,
        execute_lifecycle_step(
            &mut runtime,
            &step,
            &session,
            &mut subscriber,
            &refs,
            &root_text,
        ),
    ))
    .await;
    assert_eq!(recorded.get("result"), Some(&Value::Null));
    let deltas = events
        .iter()
        .filter(|event| {
            event
                .pointer("/assistantMessageEvent/type")
                .and_then(Value::as_str)
                == Some("text_delta")
        })
        .count();
    assert_eq!(
        deltas, 300,
        "all 300 text_delta events beyond the 256-event bound are drained"
    );
    runtime.dispose().await;
}

/// Scenario directories come solely from explicit `input.dirs` declarations,
/// never by parsing expected English error strings or inferring header cwds
/// from `input.files`.
#[test]
fn cwd_comes_from_input() {
    let temp = tempfile::tempdir().expect("tempdir");
    let root = temp.path();
    let root_text = root.to_string_lossy().into_owned();
    let input = json!({
        "dirs": ["$ROOT/declared"],
        "files": [
            {
                "path": "$ROOT/sessions/other.jsonl",
                "lines": [
                    {"type": "session", "version": 3, "id": "s1", "timestamp": "2026-01-02T03:04:05.678Z", "cwd": "$ROOT/undeclared-header-cwd"}
                ]
            }
        ]
    });
    prepare_scenario_dirs(&input, &root_text);
    assert!(
        root.join("declared").is_dir(),
        "declared input.dirs directory is created"
    );
    assert!(
        !root.join("undeclared-header-cwd").exists(),
        "header cwds in input.files must not be synthesized without an input.dirs declaration"
    );

    // The frozen cross-cwd vector itself declares `$ROOT/elsewhere` in `input.dirs`.
    let cross_cwd = vector_cases("vectors/harness/lifecycle.json")
        .into_iter()
        .find(|case| case["name"] == "switch-session/cross-cwd")
        .expect("switch-session/cross-cwd vector");
    let dirs: Vec<&str> = cross_cwd["input"]["dirs"]
        .as_array()
        .expect("cross-cwd input.dirs")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        dirs.contains(&"$ROOT/elsewhere"),
        "cross-cwd declares $ROOT/elsewhere in input.dirs: {dirs:?}"
    );
}
