//! RUNTIME-QUEUE action-vector replay.

use ovo_testkit::support::vector_cases;

/// parity: RUNTIME-QUEUE
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn harness_queue_vectors() {
    for case in vector_cases("vectors/harness/session.json") {
        if case
            .get("name")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|name| name.starts_with("queue-"))
        {
            super::session_vectors::run_case(&case).await;
        }
    }
}

/// The skill-expansion failure of a queued text rides the return value of
/// `steer`/`follow_up` (review C2): upstream reports it through
/// `extensionRunner.emitError` and queues the original text either way
/// (agent-session.ts L2401-L2408).
#[tokio::test(flavor = "current_thread")]
async fn steer_carries_skill_expansion_error() {
    use std::sync::Arc;

    use ovo_config::SettingsManager;
    use ovo_harness::{AgentSession, AgentSessionOptions};
    use ovo_session::{CreateOptions, SessionStore};
    use ovo_tools::LocalExecutor;

    use crate::{TokioSpawn, models_with, provider, sources, text_message};

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![text_message("done")]);
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), Arc::clone(&sources));
    let session = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    let mut options = AgentSessionOptions::new(
        temp.path().to_path_buf(),
        models_with(&faux),
        SettingsManager::in_memory(serde_json::Map::new()),
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources,
        temp.path().to_path_buf(),
    );
    // The skill file does not exist, so re-reading it fails the expansion.
    let missing = temp.path().join("missing-SKILL.md");
    let mut resources = ovo_harness::resources::Resources::default();
    resources
        .skills
        .push(ovo_harness::resources::skills::Skill::new(
            String::from("demo"),
            String::from("Demo."),
            missing.clone(),
            temp.path().to_path_buf(),
            false,
            ovo_harness::resources::source_info::SourceInfo::local(
                &missing,
                ovo_harness::resources::source_info::SourceScope::Temporary,
                None,
            ),
        ));
    options.resource_loader = ovo_harness::resources::ResourceLoader::fixed(resources);
    let runtime = AgentSession::new(options, session).await.expect("runtime");

    // Idle, the queued text still lands in the mirror unchanged, and the
    // error carries the failing file.
    let ovo_harness::QueueOutcome::Queued {
        expansion_error: Some(error),
    } = runtime
        .steer(
            String::from("/skill:demo args"),
            Vec::new(),
            ovo_harness::InputSource::Interactive,
        )
        .await
        .expect("steer ok")
    else {
        panic!("expected queued expansion error");
    };
    assert_eq!(error.skill_file, missing);
    assert_eq!(
        runtime.steering_messages(),
        vec![String::from("/skill:demo args")]
    );
    let ovo_harness::QueueOutcome::Queued {
        expansion_error: Some(error),
    } = runtime
        .follow_up(
            String::from("/skill:demo"),
            Vec::new(),
            ovo_harness::InputSource::Interactive,
        )
        .await
        .expect("follow_up ok")
    else {
        panic!("expected queued expansion error");
    };
    assert_eq!(error.skill_file, missing);
    assert_eq!(
        runtime.follow_up_messages(),
        vec![String::from("/skill:demo")]
    );

    // An unknown skill passes through without an error, like upstream.
    let none = runtime
        .steer(
            String::from("/skill:unknown"),
            Vec::new(),
            ovo_harness::InputSource::Interactive,
        )
        .await
        .expect("steer ok");
    assert!(matches!(
        none,
        ovo_harness::QueueOutcome::Queued {
            expansion_error: None
        }
    ));
    runtime.clear_queue().await;
    runtime.close().await;
}
