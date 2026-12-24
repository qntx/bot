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
    assert!(!runtime.has_pending_bash_messages());

    assert!(!runtime.is_bash_running());
    let bash_runtime = std::sync::Arc::clone(&runtime);
    let running = tokio::spawn(async move {
        bash_runtime
            .execute_bash(
                "sleep 5".to_owned(),
                ovo_harness::BashExecutionOptions::default(),
            )
            .await
    });
    for _ in 0..100 {
        if runtime.is_bash_running() {
            break;
        }
        tokio::task::yield_now().await;
    }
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
