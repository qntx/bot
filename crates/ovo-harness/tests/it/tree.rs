// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/12576-tree-summary-selected-user-message.test.ts (MIT).
//! Tree-navigation internals beyond the vector scenarios: summary attachment, nested
//! summaries, and error paths.

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use ovo_ai::types::content::TextOrBlocksWithImages;
use ovo_harness::{AgentSession, NavigateTreeError, NavigateTreeOptions, TreeNavigation};
use ovo_session::{CreateOptions, NewEntry, SessionManager, SessionStore};
use ovo_testkit::faux::{
    FauxMessageOptions, FauxProvider, FauxResponseStep, faux_assistant_message_with, faux_text,
};
use serde_json::{Value, json};

use super::{
    RecordedContexts, assistant_message, provider, recording_step, runtime_for, sources,
    user_message,
};

fn summarize_options() -> NavigateTreeOptions {
    let mut options = NavigateTreeOptions::default();
    options.summarize = true;
    options
}

fn recording_summary(requests: &RecordedContexts) -> FauxResponseStep {
    recording_step(
        faux_assistant_message_with(
            vec![faux_text("## Goal\nBranch summary.")],
            &FauxMessageOptions::default(),
        ),
        requests,
    )
}

async fn runtime_with_seed(
    cwd: &std::path::Path,
    faux: &FauxProvider,
    seed: impl FnOnce(&mut SessionManager),
) -> AgentSession {
    let sources = sources();
    let store = SessionStore::new(cwd.join("agent"), Arc::clone(&sources));
    let mut session = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    seed(&mut session);
    runtime_for(cwd, faux, session, sources).await
}

fn seed_user(session: &mut SessionManager, text: &str, timestamp: i64) -> String {
    session
        .append(NewEntry::Message(user_message(text, timestamp)))
        .expect("user")
}

fn seed_assistant(session: &mut SessionManager, text: &str, timestamp: i64) -> String {
    session
        .append(NewEntry::Message(assistant_message(text, timestamp)))
        .expect("assistant")
}

fn seed_chain(session: &mut SessionManager, selected_user: &str) -> (String, String, String) {
    let u1 = seed_user(session, "first user", 1_700_000_000_000);
    let a1 = seed_assistant(session, "first answer", 1_700_000_000_001);
    let u2 = seed_user(session, selected_user, 1_700_000_000_002);
    seed_assistant(session, "second answer", 1_700_000_000_003);
    (u1, a1, u2)
}

async fn navigate(runtime: &AgentSession, target: &str) -> TreeNavigation {
    let mut run = runtime.navigate_tree(target, summarize_options()).await;
    while run.next().await.is_some() {}
    run.outcome().await.expect("navigation")
}

fn summary_parent(result: &TreeNavigation) -> Value {
    result
        .summary_entry
        .as_ref()
        .expect("summary entry")
        .get("parentId")
        .cloned()
        .expect("summary parent")
}

fn requests_text(requests: &RecordedContexts) -> String {
    ovo_ai::json::to_string(&requests.lock().expect("requests").clone()).expect("requests json")
}

#[tokio::test(start_paused = true)]
async fn duplicate_id_receipt() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![super::text_message("summary")]);
    let session = super::duplicate_history(temp.path(), &faux).await;
    let target = session.user_messages_for_forking().await.expect("users")[0]
        .entry_id
        .clone();
    let start = super::support::entry_count(&session).await;
    let result = navigate(&session, &target).await;
    let receipt = Value::Object(result.summary_entry.expect("summary"));
    assert_eq!(receipt["type"], "branch_summary");
    assert_eq!(
        super::support::entries_from(&session, start).await,
        [receipt]
    );
    session.close().await;
}

/// parity: RUNTIME-TREE-NAV
/// Upstream #12576: "includes the selected user message, which leaves the context".
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn selected_user_message_is_included_in_branch_summary() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let requests: RecordedContexts = Arc::new(Mutex::new(Vec::new()));
    let runtime = runtime_with_seed(temp.path(), &faux, |session| {
        seed_chain(session, "request text");
    })
    .await;
    let (u2, a1) = runtime
        .read_session(|session| {
            let entries = session.session().entries().collect::<Vec<_>>();
            (
                entries[2].id().expect("u2").to_owned(),
                entries[1].id().expect("a1").to_owned(),
            )
        })
        .await
        .expect("entries");
    faux.set_responses(vec![recording_summary(&requests)]);

    let result = navigate(&runtime, &u2).await;

    assert_eq!(result.editor_text.as_deref(), Some("request text"));
    assert_eq!(summary_parent(&result), json!(a1));
    assert!(requests_text(&requests).contains("request text"));
    runtime.close().await;
}

/// Upstream #12576: "includes the selected first user message when navigating to the root".
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn selected_first_user_message_is_included_when_navigating_to_root() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let requests: RecordedContexts = Arc::new(Mutex::new(Vec::new()));
    let runtime = runtime_with_seed(temp.path(), &faux, |session| {
        seed_chain(session, "request text");
    })
    .await;
    let u1 = runtime
        .read_session(|session| {
            session
                .session()
                .entries()
                .next()
                .and_then(|entry| entry.id())
                .expect("u1")
                .to_owned()
        })
        .await
        .expect("entries");
    faux.set_responses(vec![recording_summary(&requests)]);

    let result = navigate(&runtime, &u1).await;

    assert_eq!(result.editor_text.as_deref(), Some("first user"));
    assert_eq!(summary_parent(&result), Value::Null);
    assert!(requests_text(&requests).contains("first user"));
    runtime.close().await;
}

/// Upstream #12576: "includes a selected custom message".
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn selected_custom_message_is_included_in_branch_summary() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let requests: RecordedContexts = Arc::new(Mutex::new(Vec::new()));
    let runtime = runtime_with_seed(temp.path(), &faux, |session| {
        seed_user(session, "before", 1_700_000_000_000);
        seed_assistant(session, "answer", 1_700_000_000_001);
        session
            .append(NewEntry::CustomMessage {
                custom_type: "note".to_owned(),
                content: TextOrBlocksWithImages::Text("custom text".to_owned()),
                display: true,
                details: None,
            })
            .expect("custom message");
        seed_assistant(session, "after custom", 1_700_000_000_002);
    })
    .await;
    let custom = runtime
        .read_session(|session| {
            session
                .session()
                .entries()
                .find(|entry| entry.entry_type() == Some("custom_message"))
                .and_then(|entry| entry.id())
                .expect("custom")
                .to_owned()
        })
        .await
        .expect("entries");
    faux.set_responses(vec![recording_summary(&requests)]);

    let result = navigate(&runtime, &custom).await;

    assert_eq!(result.editor_text.as_deref(), Some("custom text"));
    assert!(requests_text(&requests).contains("custom text"));
    runtime.close().await;
}

/// Upstream #12576: "moves a user message at the leaf back to the editor and summarizes it".
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn leaf_user_message_moves_to_editor_and_is_summarized() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let requests: RecordedContexts = Arc::new(Mutex::new(Vec::new()));
    let runtime = runtime_with_seed(temp.path(), &faux, |session| {
        seed_user(session, "first user", 1_700_000_000_000);
        seed_assistant(session, "first answer", 1_700_000_000_001);
        seed_user(session, "leaf request", 1_700_000_000_002);
    })
    .await;
    let (u2, a1) = runtime
        .read_session(|session| {
            let entries = session.session().entries().collect::<Vec<_>>();
            (
                entries[2].id().expect("u2").to_owned(),
                entries[1].id().expect("a1").to_owned(),
            )
        })
        .await
        .expect("entries");
    faux.set_responses(vec![recording_summary(&requests)]);

    let result = navigate(&runtime, &u2).await;

    assert_eq!(result.editor_text.as_deref(), Some("leaf request"));
    assert_eq!(summary_parent(&result), json!(a1));
    assert_eq!(requests.lock().expect("requests").len(), 1);
    assert!(requests_text(&requests).contains("leaf request"));
    runtime.close().await;
}

/// Upstream tree-navigation e2e: "should attach summary to correct parent when navigating to nested user message".
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn nested_user_summary_attaches_to_the_same_parent_as_the_user() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let requests: RecordedContexts = Arc::new(Mutex::new(Vec::new()));
    let runtime = runtime_with_seed(temp.path(), &faux, |session| {
        seed_chain(session, "nested request");
    })
    .await;
    let (u2, a1) = runtime
        .read_session(|session| {
            let entries = session.session().entries().collect::<Vec<_>>();
            (
                entries[2].id().expect("u2").to_owned(),
                entries[1].id().expect("a1").to_owned(),
            )
        })
        .await
        .expect("entries");
    faux.set_responses(vec![recording_summary(&requests)]);

    let result = navigate(&runtime, &u2).await;
    let summary_id = result
        .summary_entry
        .as_ref()
        .and_then(|entry| entry.get("id"))
        .and_then(Value::as_str)
        .expect("summary id")
        .to_owned();
    let children = runtime
        .read_session({
            let a1 = a1.clone();
            move |session| {
                session
                    .session()
                    .entries()
                    .filter(|entry| entry.parent_id() == Some(a1.as_str()))
                    .filter_map(|entry| entry.id().map(str::to_owned))
                    .collect::<Vec<_>>()
            }
        })
        .await
        .expect("children");

    assert_eq!(summary_parent(&result), json!(a1));
    assert!(children.contains(&u2));
    assert!(children.contains(&summary_id));
    runtime.close().await;
}

/// Upstream tree-navigation test: summarizing without a model is `NoModel`.
#[tokio::test(flavor = "current_thread")]
async fn navigate_summarize_without_model_returns_no_model() {
    let temp = tempfile::tempdir().expect("tempdir");
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), Arc::clone(&sources));
    let mut session = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    seed_user(&mut session, "hello", 1_700_000_000_000);
    let models = ovo_ai::models::create_models(ovo_ai::models::CreateModelsOptions::default());
    let options = ovo_harness::AgentSessionOptions::new(
        temp.path().to_path_buf(),
        models,
        ovo_config::SettingsManager::in_memory(serde_json::Map::new()),
        Arc::new(ovo_tools::LocalExecutor::new()),
        Arc::new(super::TokioSpawn),
        sources,
        temp.path().to_path_buf(),
    );
    let runtime = AgentSession::new(options, session).await.expect("runtime");
    assert!(runtime.model().is_none());
    let target = runtime
        .read_session(|session| {
            session
                .session()
                .entries()
                .find_map(|entry| entry.id().map(str::to_owned))
                .expect("entry")
        })
        .await
        .expect("target");

    let mut run = runtime.navigate_tree(&target, summarize_options()).await;
    while run.next().await.is_some() {}
    let error = run.outcome().await.expect_err("no model");

    assert!(matches!(error, NavigateTreeError::NoModel));
    runtime.close().await;
}

/// The tree/lifecycle vector performer reports the post-run outcome of a
/// `prompt` step: upstream's `prompt` promise rejects when the compaction
/// check after the run throws, so an invalid compaction setting surfaces as
/// the step's `error`, never as a silent `{"result": null}`.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn prompt_step_reports_post_run_error() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![super::support::text_message("answer")]);
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), Arc::clone(&sources));
    let session = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    let options = ovo_harness::AgentSessionOptions::new(
        temp.path().to_path_buf(),
        super::models_with(&faux),
        ovo_config::SettingsManager::in_memory(
            serde_json::json!({"compaction": {"reserveTokens": -1}})
                .as_object()
                .expect("settings object")
                .clone(),
        ),
        Arc::new(ovo_tools::LocalExecutor::new()),
        Arc::new(super::support::TokioSpawn),
        sources,
        temp.path().to_path_buf(),
    );
    let runtime = Arc::new(AgentSession::new(options, session).await.expect("runtime"));

    let recorded = super::support::perform(
        Arc::clone(&runtime),
        json!({"op": "prompt", "text": "hi"}),
        Arc::new(std::collections::HashMap::new()),
    )
    .await;

    assert_eq!(
        recorded.get("error").and_then(Value::as_str),
        Some("Invalid compaction.reserveTokens setting: -1. Expected a non-negative safe integer."),
        "the post-run compaction-settings failure is the step error: {recorded:?}"
    );
    assert!(
        recorded.get("result").is_none(),
        "a rejected prompt outcome reports no result: {recorded:?}"
    );
    runtime.close().await;
}

/// Upstream tree-navigation test: a missing target is `EntryNotFound`.
#[tokio::test(flavor = "current_thread")]
async fn navigate_missing_target_returns_entry_not_found() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let runtime = runtime_with_seed(temp.path(), &faux, |session| {
        seed_user(&mut *session, "hello", 1_700_000_000_000);
    })
    .await;

    let mut run = runtime
        .navigate_tree("missing", NavigateTreeOptions::default())
        .await;
    while run.next().await.is_some() {}
    let error = run.outcome().await.expect_err("missing target");

    assert!(matches!(error, NavigateTreeError::EntryNotFound(id) if id == "missing"));
    runtime.close().await;
}
