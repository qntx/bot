//! RUNTIME-BASH action-vector replay.

use futures::{FutureExt, StreamExt};
use ovo_testkit::support::vector_cases;
use serde_json::Value;

/// User-shell cases need real time because their abort and chunk boundaries
/// intentionally involve real child-process scheduling.
///
/// parity: RUNTIME-BASH
#[tokio::test(flavor = "current_thread")]
async fn harness_bash_vectors() {
    for case in vector_cases("vectors/harness/session.json") {
        if case
            .get("name")
            .and_then(Value::as_str)
            .is_some_and(|name| name.starts_with("bash-"))
        {
            super::session_vectors::run_case(&case).await;
        }
    }
}

fn delayed_text(
    text: &str,
    release: std::sync::Arc<tokio::sync::Notify>,
) -> ovo_testkit::faux::FauxResponseStep {
    let message = ovo_testkit::faux::faux_assistant_message_with(
        vec![ovo_testkit::faux::faux_text(text)],
        &ovo_testkit::faux::FauxMessageOptions::default(),
    );
    ovo_testkit::faux::FauxResponseStep::Factory(Box::new(
        move |_context: &ovo_ai::transcript::TranscriptContext,
              _options: &ovo_ai::options::SimpleStreamOptions,
              _state: &ovo_testkit::faux::FauxState,
              _model: &ovo_ai::types::model::Model| {
            let message = message.clone();
            let release = std::sync::Arc::clone(&release);
            Box::pin(async move {
                release.notified().await;
                Ok(message)
            })
        },
    ))
}

/// The state accessors mirror upstream's boolean getters. A shell record
/// completing mid-run stays pending until settlement; aborting a long-running
/// command clears the running state when its promise resolves.
#[tokio::test(flavor = "current_thread")]
async fn bash_state_accessors_track_pending_and_running() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = crate::provider();
    let release = std::sync::Arc::new(tokio::sync::Notify::new());
    faux.set_responses(vec![delayed_text("done", std::sync::Arc::clone(&release))]);
    let runtime = std::sync::Arc::new(crate::runtime(temp.path(), &faux).await);
    let mut run = super::support::prompt_run(&runtime, "hi".to_owned(), Vec::new()).await;

    let result = runtime
        .execute_bash(
            "echo pending-state".to_owned(),
            ovo_harness::BashExecutionOptions::default(),
        )
        .await
        .expect("bash");
    assert_eq!(result.output, "pending-state\n");
    assert!(runtime.has_pending_bash_messages());
    release.notify_one();
    while run.next().await.is_some() {}
    run.outcome().await.expect("prompt outcome");
    assert!(!runtime.has_pending_bash_messages());

    assert!(!runtime.is_bash_running());
    let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
    let started_tx = std::sync::Mutex::new(Some(started_tx));
    let bash_runtime = std::sync::Arc::clone(&runtime);
    let running = tokio::spawn(async move {
        bash_runtime
            .execute_bash_with_callback(
                "echo started; sleep 5".to_owned(),
                ovo_harness::BashExecutionOptions::default(),
                move |_chunk| {
                    let tx = started_tx.lock().expect("started signal").take();
                    if let Some(tx) = tx {
                        let _dropped = tx.send(());
                    }
                },
            )
            .await
    });
    tokio::time::timeout(std::time::Duration::from_secs(5), started_rx)
        .await
        .expect("first shell chunk arrives before timeout")
        .expect("shell emitted first chunk");
    assert!(runtime.is_bash_running());
    runtime.abort_bash();
    let result = running
        .await
        .expect("bash task")
        .expect("bash cancellation");
    assert!(result.cancelled);
    assert!(!runtime.is_bash_running());
}

#[tokio::test(flavor = "current_thread")]
async fn execute_bash_callback_and_public_record_match_upstream_surface() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = crate::provider();
    let runtime = crate::runtime(temp.path(), &faux).await;
    let mut subscription = runtime.subscribe();
    let callback_chunks = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let callback_output = std::sync::Arc::clone(&callback_chunks);

    let result = runtime
        .execute_bash_with_callback(
            "printf 'a\\x1b[31mred\\x1b[0m\\n'".to_owned(),
            ovo_harness::BashExecutionOptions::default(),
            move |chunk| {
                callback_output
                    .lock()
                    .expect("callback chunks")
                    .push(chunk.to_owned());
            },
        )
        .await
        .expect("bash");
    assert_eq!(result.output, "ared\n");
    assert_eq!(
        callback_chunks.lock().expect("callback chunks").join(""),
        result.output
    );

    let mut event_output = String::new();
    while let Some(Some(event)) = subscription.next().now_or_never() {
        if let ovo_harness::SessionEvent::BashExecutionUpdate { delta, .. } = event {
            event_output.push_str(&delta);
        }
    }
    assert_eq!(event_output, result.output);

    runtime
        .record_bash_result("external-record", &result, Some(false))
        .await;
    let records = runtime
        .read_session(|manager| {
            manager
                .session()
                .entries()
                .filter_map(|entry| {
                    let message = entry.as_map().get("message")?;
                    (message.get("role").and_then(Value::as_str) == Some("bashExecution")).then(
                        || {
                            (
                                message
                                    .get("command")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .to_owned(),
                                message.get("excludeFromContext").cloned(),
                            )
                        },
                    )
                })
                .collect::<Vec<_>>()
        })
        .await
        .expect("read session");
    assert!(records.iter().any(|(command, exclude)| {
        command == "external-record" && exclude.as_ref() == Some(&serde_json::json!(false))
    }));
}

struct ChunkedExecutor(usize);

impl ovo_tools::Executor for ChunkedExecutor {
    fn open_stdio(
        &self,
        _: ovo_tools::ExecRequest,
    ) -> futures::future::BoxFuture<'static, Result<ovo_tools::StdioRun, ovo_tools::ExecError>>
    {
        panic!("unexpected stdio launch")
    }

    fn exec(&self, _request: ovo_tools::ExecRequest) -> ovo_tools::ExecRun {
        let count = self.0;
        let items = (0..count)
            .map(|index| ovo_tools::ExecEvent::Output(format!("c{index}\n").into()))
            .chain(std::iter::once(ovo_tools::ExecEvent::Exit(Ok(
                ovo_tools::ExecExit::new(Some(0)),
            ))));
        Box::pin(futures::stream::iter(items))
    }
}

/// An idle shell action producing >256 output chunks must never deadlock the
/// replay against the 256-event subscription channel: `run_idle_actions`
/// drains the subscription concurrently while `run_after_idle` executes.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn idle_shell_pressure() {
    use std::sync::Arc;

    const CHUNKS: usize = 300;
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = crate::provider();
    let sources = crate::sources();
    let store = ovo_session::SessionStore::new(temp.path().join("agent"), Arc::clone(&sources));
    let session = store
        .create(
            &temp.path().to_string_lossy(),
            ovo_session::CreateOptions::default(),
        )
        .expect("session");
    let options = ovo_harness::AgentSessionOptions::new(
        temp.path().to_path_buf(),
        crate::models_with(&faux),
        ovo_config::SettingsManager::in_memory(serde_json::Map::new()),
        Arc::new(ChunkedExecutor(CHUNKS)),
        Arc::new(crate::TokioSpawn),
        sources,
        temp.path().to_path_buf(),
    );
    let runtime = Arc::new(
        ovo_harness::AgentSession::new(options, session)
            .await
            .expect("runtime"),
    );
    let mut subscription = runtime.subscribe();
    let driver = super::session_vectors::ActionDriver::new(
        Arc::clone(&runtime),
        Vec::new(),
        temp.path().to_path_buf(),
    );
    let after_idle = vec![serde_json::json!({
        "op": {"type": "executeBash", "command": "emit-300"}
    })];
    let prompt_input = serde_json::json!({});
    let mut events = Vec::new();
    super::support::bounded(
        &runtime,
        super::session_vectors::run_idle_actions(
            &runtime,
            &prompt_input,
            &mut subscription,
            &driver,
            &after_idle,
            &mut events,
        ),
    )
    .await;

    let chunk_events = events
        .iter()
        .filter(|event| event.get("type").and_then(Value::as_str) == Some("bash_execution_update"))
        .count();
    assert_eq!(
        chunk_events, CHUNKS,
        "every chunk beyond the 256-event channel bound is drained concurrently"
    );
    let results = driver.results();
    assert_eq!(results.len(), 1);
    assert_eq!(
        results[0].pointer("/result/exitCode"),
        Some(&serde_json::json!(0))
    );
    runtime.close().await;
}

/// Spill verification enumerates the scenario temp directory rather than
/// trusting result bookkeeping: an unreferenced `pi-bash-*.log` file is
/// reported, multiple spill files never silently collapse onto one key, and
/// `lifecycle_vectors::session_files_under` fails on `read_dir` errors.
#[test]
fn spill_inventory() {
    let temp = tempfile::tempdir().expect("tempdir");
    assert_eq!(
        super::session_vectors::spill_files_json(temp.path()),
        None,
        "empty tmp dir reports no spill files"
    );

    std::fs::write(temp.path().join("unrelated.txt"), "ignore").expect("unrelated");
    std::fs::write(
        temp.path().join("pi-bash-0123456789abcdef.log"),
        "orphan spill",
    )
    .expect("orphan spill");
    assert_eq!(
        super::session_vectors::spill_files_json(temp.path()),
        Some(serde_json::json!({"pi-bash-$HEX.log": "orphan spill"})),
        "unreferenced spill file in tmp is discovered by directory enumeration"
    );

    std::fs::write(
        temp.path().join("pi-bash-fedcba9876543210.log"),
        "second spill",
    )
    .expect("second spill");
    let two = super::session_vectors::spill_files_json(temp.path())
        .expect("two spill files")
        .as_object()
        .expect("object")
        .len();
    assert_eq!(
        two, 2,
        "a second spill file keeps its own entry instead of overwriting the first"
    );

    let missing = temp.path().join("does-not-exist");
    assert!(
        std::panic::catch_unwind(|| super::lifecycle_vectors::session_files_under(&missing))
            .is_err(),
        "session_files_under must fail on read_dir errors instead of returning a partial list"
    );
}
