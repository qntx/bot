//! Replay of upstream runtime tree-navigation vectors.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use futures::{FutureExt, StreamExt};
use ovo_ai::models::{CreateModelsOptions, create_models};
use ovo_config::SettingsManager;
use ovo_harness::{AgentSession, AgentSessionOptions};
use ovo_session::{CreateOptions, OpenOptions, SessionStore};
use ovo_testkit::support::vector_cases;
use ovo_tools::LocalExecutor;
use serde_json::{Value, json};

use super::support::{
    TokioSpawn, VectorSources, align_duration_presence, assert_json_equal, concurrently,
    entries_from, entry_count, faux_for, leaf_id, mask_wall_clock, normalize_runtime_root,
    padded_root, perform, record_event, request_recorder_during, session_lines, summarization_ids,
    thinking_wire,
};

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
        while matches!(subscriber.next().now_or_never(), Some(Some(_))) {}
        let requests = Arc::new(Mutex::new(Vec::new()));
        let during_record = Arc::new(Mutex::new(None));
        faux.set_responses(request_recorder_during(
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
        // The step's events arrive while `perform` awaits the run; pump the
        // subscription concurrently so a long stream never stalls the
        // producer against the 256-event backpressure.
        let mut pumped = Vec::new();
        let recorded = concurrently(
            &mut subscriber,
            &mut pumped,
            perform(Arc::clone(&runtime), step.clone(), Arc::clone(&refs)),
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
                .expect("session read")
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
    assert!(
        sources.ids_exhausted(),
        "{name}: over-derived summarization routing ids — the derivation minted ids upstream never consumed"
    );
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
