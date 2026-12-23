//! Handwritten `reload` behavior beyond the vector scenarios: live-settings
//! reads after a reload (blocked images, disabled retry, disabled
//! compaction), the replaced registry driving navigation-restored tools, and
//! the activity-lock exclusion between starts and `reload`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use ovo_ai::types::content::{ImageContent, UserContentBlock};
use ovo_ai::types::message::Message;
use ovo_config::SettingsManager;
use ovo_harness::{
    AgentSession, AgentSessionOptions, NavigateTreeOptions, PromptOutcome, SessionEvent,
};
use ovo_session::{CreateOptions, SessionManager, SessionStore};
use ovo_testkit::faux::{
    FauxMessageOptions, FauxProvider, FauxResponseStep, faux_assistant_message_with, faux_text,
};
use ovo_tools::LocalExecutor;

use super::support::TokioSpawn;
use super::{
    RecordedContexts, collect, models_with, provider, recording_step, seed_history, sources,
};

const PNG_1X1_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

fn png_image() -> ImageContent {
    ImageContent {
        data: PNG_1X1_BASE64.to_owned(),
        mime_type: "image/png".to_owned(),
    }
}

fn text_answer(text: &str) -> ovo_ai::types::message::AssistantMessage {
    faux_assistant_message_with(vec![faux_text(text)], &FauxMessageOptions::default())
}

/// Build a runtime whose settings manager reads `<cwd>/agent/settings.json`
/// and `<cwd>/.ovo/settings.json` off the disk, so `reload` re-reads written
/// documents exactly like upstream's `settingsManager.reload()`.
async fn file_backed_runtime(
    cwd: &std::path::Path,
    faux: &FauxProvider,
    project_settings: Option<&str>,
    seed: impl FnOnce(&mut SessionManager),
) -> AgentSession {
    let agent = cwd.join("agent");
    std::fs::create_dir_all(&agent).expect("agent dir");
    if let Some(json) = project_settings {
        let project = cwd.join(".ovo");
        std::fs::create_dir_all(&project).expect("project settings dir");
        std::fs::write(project.join("settings.json"), json).expect("write project settings");
    }
    let settings = SettingsManager::load(&ovo_config::AgentDir::new(agent.clone()), cwd, true);
    let sources = sources();
    let store = SessionStore::new(agent, Arc::clone(&sources));
    let mut session = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    seed(&mut session);
    let options = AgentSessionOptions::new(
        cwd.to_path_buf(),
        models_with(faux),
        settings,
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources,
        cwd.to_path_buf(),
    );
    AgentSession::new(options, session).await.expect("runtime")
}

fn write_project_settings(cwd: &std::path::Path, json: &str) {
    let project = cwd.join(".ovo");
    std::fs::create_dir_all(&project).expect("project settings dir");
    std::fs::write(project.join("settings.json"), json).expect("write project settings");
}

fn image_blocks(messages: &[Message]) -> usize {
    messages
        .iter()
        .map(|message| match message {
            Message::User(user) => match &user.content {
                ovo_ai::types::content::TextOrBlocksWithImages::Blocks(blocks) => blocks
                    .iter()
                    .filter(|block| matches!(block, UserContentBlock::Image(_)))
                    .count(),
                _ => 0,
            },
            Message::ToolResult(result) => result
                .content
                .iter()
                .filter(|block| matches!(block, UserContentBlock::Image(_)))
                .count(),
            _ => 0,
        })
        .sum()
}

/// Findings 3+4: `images.blockImages` is read at request time. After the
/// setting turns on and the session reloads, the next request carries the
/// placeholder instead of image blocks; before the reload the same prompt
/// carried the image.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn reload_block_images_then_next_request_has_no_images() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let records: RecordedContexts = Arc::new(Mutex::new(Vec::new()));
    faux.set_responses(vec![
        recording_step(text_answer("first"), &records),
        recording_step(text_answer("second"), &records),
    ]);
    let runtime = file_backed_runtime(temp.path(), &faux, None, |_| {}).await;

    let mut first =
        super::support::prompt_run(&runtime, "look".to_owned(), vec![png_image()]).await;
    drop(collect(&mut first).await);
    {
        let requests = records.lock().expect("records");
        let count = requests.len();
        let images = image_blocks(requests.last().expect("first request"));
        drop(requests);
        assert_eq!(count, 1, "one request before the reload");
        assert!(images > 0, "the first request must carry the image");
    }

    write_project_settings(temp.path(), r#"{"images": {"blockImages": true}}"#);
    runtime.reload().expect("reload");

    let mut second =
        super::support::prompt_run(&runtime, "look again".to_owned(), vec![png_image()]).await;
    drop(collect(&mut second).await);
    {
        let requests = records.lock().expect("records");
        let count = requests.len();
        let images = image_blocks(requests.last().expect("second request"));
        let flattened = serde_json::to_value(requests.last().expect("second request"))
            .expect("request json")
            .to_string();
        drop(requests);
        assert_eq!(count, 2, "one request after the reload");
        assert_eq!(images, 0, "blocked images must not reach the request");
        assert!(
            flattened.contains("Image reading is disabled."),
            "blocked images become the placeholder: {flattened}"
        );
    }
    runtime.close().await;
}

/// Findings 3+4: the retry switch is read when the error surfaces, not when
/// the session was constructed. A retryable error retries before the reload
/// and does not retry once `retry.enabled` is off.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn reload_disabled_retry_does_not_retry() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let retryable = || {
        faux_assistant_message_with(
            vec![faux_text("temporary")],
            &FauxMessageOptions {
                stop_reason: Some(ovo_ai::types::content::StopReason::Error),
                error_message: Some("provider overloaded".to_owned()),
                ..FauxMessageOptions::default()
            },
        )
    };
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(retryable())),
        FauxResponseStep::Message(Box::new(text_answer("recovered"))),
        FauxResponseStep::Message(Box::new(retryable())),
        FauxResponseStep::Message(Box::new(text_answer("never consumed"))),
    ]);
    let runtime = file_backed_runtime(temp.path(), &faux, None, |_| {}).await;

    let mut first = super::support::prompt_run(&runtime, "retry".to_owned(), Vec::new()).await;
    let first_events = collect(&mut first).await;
    assert!(
        first_events
            .iter()
            .any(|event| matches!(event, SessionEvent::AutoRetryStart { .. })),
        "control: retry enabled by default retries the first error: {first_events:?}"
    );

    write_project_settings(temp.path(), r#"{"retry": {"enabled": false}}"#);
    runtime.reload().expect("reload");

    let mut second = super::support::prompt_run(&runtime, "no retry".to_owned(), Vec::new()).await;
    let second_events = collect(&mut second).await;
    assert!(
        !second_events
            .iter()
            .any(|event| matches!(event, SessionEvent::AutoRetryStart { .. })),
        "disabled retry must not retry after the reload: {second_events:?}"
    );
    assert!(second_events.iter().any(|event| matches!(
        event,
        SessionEvent::MessageEnd { message: ovo_agent::AgentMessage::Assistant(assistant) }
            if assistant.stop_reason == ovo_ai::types::content::StopReason::Error
    )));
    runtime.close().await;
}

/// Findings 3+4: the compaction settings are read when the post-run check
/// fires. The seed history crosses the threshold of the same configuration
/// the threshold vectors use; with `compaction.enabled` turned off through
/// the reload no compaction starts.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn reload_disabled_compaction_does_not_compact() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(text_answer(
        "plain answer",
    )))]);
    let runtime = file_backed_runtime(
        temp.path(),
        &faux,
        Some(r#"{"compaction": {"reserveTokens": 127000, "keepRecentTokens": 1}}"#),
        seed_history,
    )
    .await;

    write_project_settings(
        temp.path(),
        r#"{"compaction": {"enabled": false, "reserveTokens": 127000, "keepRecentTokens": 1}}"#,
    );
    runtime.reload().expect("reload");

    let mut run = super::support::prompt_run(&runtime, "new question".to_owned(), Vec::new()).await;
    let events = collect(&mut run).await;
    assert!(
        !events.iter().any(|event| matches!(
            event,
            SessionEvent::CompactionStart { .. } | SessionEvent::CompactionEnd { .. }
        )),
        "disabled compaction must not compact after the reload: {events:?}"
    );
    assert!(
        events
            .iter()
            .any(|event| matches!(event, SessionEvent::AgentSettled { aborted: false })),
        "the run still settles: {events:?}"
    );
    runtime.close().await;
}

fn result_text(result: &ovo_agent::AgentToolResult) -> String {
    result
        .content
        .iter()
        .filter_map(|block| match block {
            UserContentBlock::Text(text) => Some(text.text.clone()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Finding 6: navigation re-applies the branch loadout off the registry the
/// reload installed, so a bash tool restored by navigation executes with the
/// reloaded `shellCommandPrefix`, not the construction-time one.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn reload_then_navigation_bash_uses_new_shell_command_prefix() {
    use ovo_testkit::faux::faux_tool_call;

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(text_answer(
        "first answer",
    )))]);
    let runtime = file_backed_runtime(
        temp.path(),
        &faux,
        Some(r#"{"shellCommandPrefix": "echo oldprefix"}"#),
        |_| {},
    )
    .await;

    let mut first =
        super::support::prompt_run(&runtime, "first question".to_owned(), Vec::new()).await;
    drop(collect(&mut first).await);
    let target = runtime
        .read_session(|session| {
            session
                .session()
                .entries()
                .find(|entry| {
                    entry.entry_type() == Some("message")
                        && entry
                            .as_map()
                            .get("message")
                            .and_then(|message| message.get("role"))
                            .and_then(serde_json::Value::as_str)
                            == Some("user")
                })
                .and_then(|entry| entry.id().map(str::to_owned))
                .expect("user entry")
        })
        .await
        .expect("entries");

    write_project_settings(temp.path(), r#"{"shellCommandPrefix": "echo newprefix"}"#);
    runtime.reload().expect("reload");

    let mut navigation = runtime
        .navigate_tree(&target, NavigateTreeOptions::default())
        .await;
    while navigation.next().await.is_some() {}
    navigation.outcome().await.expect("navigation");

    let mut bash_args = serde_json::Map::<String, serde_json::Value>::new();
    bash_args.insert(
        "command".to_owned(),
        serde_json::Value::String("echo body".to_owned()),
    );
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_tool_call("bash", bash_args, Some("bash-1"))],
            &FauxMessageOptions {
                stop_reason: Some(ovo_ai::types::content::StopReason::ToolUse),
                ..FauxMessageOptions::default()
            },
        ))),
        FauxResponseStep::Message(Box::new(text_answer("done"))),
    ]);
    let mut second = super::support::prompt_run(&runtime, "run bash".to_owned(), Vec::new()).await;
    let events = collect(&mut second).await;
    let output = events
        .iter()
        .find_map(|event| match event {
            SessionEvent::ToolExecutionEnd {
                tool_name, result, ..
            } if tool_name == "bash" => Some(result_text(result)),
            _ => None,
        })
        .expect("bash tool execution");
    assert!(
        output.contains("newprefix"),
        "the navigation-restored bash tool uses the reloaded prefix: {output:?}"
    );
    assert!(
        !output.contains("oldprefix"),
        "the construction-time prefix is gone: {output:?}"
    );
    runtime.close().await;
}
