//! Handwritten `reload` behavior beyond the vector scenarios: live-settings
//! reads after a reload (blocked images, disabled retry, disabled
//! compaction), the replaced registry driving navigation-restored tools, and
//! the activity-lock exclusion between starts and `reload`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use ovo_agent::QueueMode;
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::types::content::{ImageContent, UserContentBlock};
use ovo_ai::types::message::Message;
use ovo_config::SettingsManager;
use ovo_harness::{
    AgentSession, AgentSessionOptions, NavigateTreeOptions, PromptOutcome, SessionEvent,
};
use ovo_session::{CreateOptions, SessionManager, SessionStore};
use ovo_testkit::faux::{
    FauxMessageOptions, FauxOptions, FauxProvider, FauxResponseStep, FauxTokenSize,
    faux_assistant_message_with, faux_provider, faux_text,
};
use ovo_tools::LocalExecutor;

use super::support::{TokioSpawn, bounded};
use super::{
    RecordedContexts, collect, models_with, provider, recording_step, seed_history, sources,
    text_message,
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
) -> Arc<AgentSession> {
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
    Arc::new(AgentSession::new(options, session).await.expect("runtime"))
}

fn write_project_settings(cwd: &std::path::Path, json: &str) {
    let project = cwd.join(".ovo");
    std::fs::create_dir_all(&project).expect("project settings dir");
    std::fs::write(project.join("settings.json"), json).expect("write project settings");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn reload_live_then_idle() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = faux_provider(FauxOptions {
        token_size: Some(FauxTokenSize {
            min: Some(1),
            max: Some(1),
        }),
        ..FauxOptions::default()
    })
    .expect("provider");
    faux.set_responses(vec![text_message(&"text".repeat(257))]);
    let session = file_backed_runtime(temp.path(), &faux, None, |_| {}).await;
    write_project_settings(
        temp.path(),
        r#"{"steeringMode":"all","followUpMode":"all"}"#,
    );

    let exercise = async {
        let slow = session.subscribe();
        let mut run = super::support::prompt_run(&session, "long".to_owned(), vec![]).await;
        while !matches!(
            run.next().await.expect("first delta"),
            SessionEvent::MessageUpdate {
                assistant_message_event: AssistantMessageEvent::TextDelta { .. },
                ..
            }
        ) {}
        assert!(matches!(
            session
                .steer(
                    "first".to_owned(),
                    vec![],
                    ovo_harness::InputSource::Interactive
                )
                .await,
            Ok(ovo_harness::QueueOutcome::Queued {
                expansion_error: None
            })
        ));
        assert!(matches!(
            session
                .follow_up(
                    "second".to_owned(),
                    vec![],
                    ovo_harness::InputSource::Interactive
                )
                .await,
            Ok(ovo_harness::QueueOutcome::Queued {
                expansion_error: None
            })
        ));
        let tools = session.active_tool_names();
        let prompt = session.system_prompt();
        let modes = || (session.steering_mode(), session.follow_up_mode());
        let initial = modes();
        assert_eq!(initial, (QueueMode::OneAtATime, QueueMode::OneAtATime));
        for _ in 0..2 {
            let error = session.reload().await.expect_err("still streaming");
            assert!(matches!(error, ovo_harness::ReloadError::Streaming));
            assert_eq!(
                error.to_string(),
                "Wait for the current response to finish before reloading."
            );
            assert_eq!(modes(), initial);
            assert_eq!(session.steering_messages(), ["first"]);
            assert_eq!(session.follow_up_messages(), ["second"]);
            assert_eq!(session.active_tool_names(), tools);
            assert_eq!(session.system_prompt(), prompt);
        }
        let cleared = session.clear_queue().await;
        assert_eq!(cleared.steering, ["first"]);
        assert_eq!(cleared.follow_up, ["second"]);
        drop(slow);
        let mut settlements = Vec::new();
        while let Some(event) = run.next().await {
            if let SessionEvent::AgentSettled { aborted } = event {
                settlements.push(aborted);
            }
        }
        assert_eq!(settlements, [false]);
        run.outcome().await.expect("completed");
        for _ in 0..2 {
            session.reload().await.expect("idle");
            assert_eq!(modes(), (QueueMode::All, QueueMode::All));
        }
        session.close().await;
    };
    bounded(&session, Box::pin(exercise)).await;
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
    first.outcome().await.expect("first run outcome");
    {
        let requests = records.lock().expect("records");
        let count = requests.len();
        let images = image_blocks(requests.last().expect("first request"));
        drop(requests);
        assert_eq!(count, 1, "one request before the reload");
        assert!(images > 0, "the first request must carry the image");
    }

    write_project_settings(temp.path(), r#"{"images": {"blockImages": true}}"#);
    runtime.reload().await.expect("reload");

    let mut second =
        super::support::prompt_run(&runtime, "look again".to_owned(), vec![png_image()]).await;
    drop(collect(&mut second).await);
    second.outcome().await.expect("second run outcome");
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
    first.outcome().await.expect("first run outcome");

    write_project_settings(temp.path(), r#"{"retry": {"enabled": false}}"#);
    runtime.reload().await.expect("reload");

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
    second.outcome().await.expect("second run outcome");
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
    runtime.reload().await.expect("reload");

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
    run.outcome().await.expect("run outcome");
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
    first.outcome().await.expect("first run outcome");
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
    runtime.reload().await.expect("reload");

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
    second.outcome().await.expect("second run outcome");
    runtime.close().await;
}

/// A provider wrapper whose auth `check` probe is gated by the test: while
/// armed, the probe signals its entry and waits for the release, which is
/// exactly the suspension point finding 8 exercises. Everything else —
/// catalog, streaming, dispatch — delegates to the faux provider.
struct GatedAuthProvider {
    inner: Arc<dyn ovo_ai::provider::Provider>,
    auth: ovo_ai::provider::ProviderAuth,
}

impl ovo_ai::provider::Provider for GatedAuthProvider {
    fn id(&self) -> &str {
        self.inner.id()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn base_url(&self) -> Option<&str> {
        self.inner.base_url()
    }

    fn auth(&self) -> &ovo_ai::provider::ProviderAuth {
        &self.auth
    }

    fn get_models(&self) -> Arc<[ovo_ai::types::model::Model]> {
        self.inner.get_models()
    }

    fn get_all_models(&self) -> Arc<[ovo_ai::types::model::AnyModel]> {
        self.inner.get_all_models()
    }

    fn stream(
        &self,
        model: &ovo_ai::types::model::Model,
        context: ovo_ai::transcript::TranscriptContext,
        options: ovo_ai::options::StreamOptions,
    ) -> ovo_ai::stream::AssistantStream {
        self.inner.stream(model, context, options)
    }

    fn stream_simple(
        &self,
        model: &ovo_ai::types::model::Model,
        context: ovo_ai::transcript::TranscriptContext,
        options: ovo_ai::options::SimpleStreamOptions,
    ) -> ovo_ai::stream::AssistantStream {
        self.inner.stream_simple(model, context, options)
    }
}

struct AuthGate {
    armed: Arc<AtomicBool>,
    entered: Arc<tokio::sync::Notify>,
    entered_flag: Arc<AtomicBool>,
    release: Arc<tokio::sync::Notify>,
}

fn gated_models(faux: &FauxProvider) -> (Arc<ovo_ai::models::Models>, AuthGate) {
    let armed = Arc::new(AtomicBool::new(false));
    let entered = Arc::new(tokio::sync::Notify::new());
    let entered_flag = Arc::new(AtomicBool::new(false));
    let release = Arc::new(tokio::sync::Notify::new());
    let check: ovo_ai::auth::resolve::ApiKeyCheck = {
        let armed = Arc::clone(&armed);
        let entered = Arc::clone(&entered);
        let entered_flag = Arc::clone(&entered_flag);
        let release = Arc::clone(&release);
        Arc::new(move |_input| {
            let armed = Arc::clone(&armed);
            let entered = Arc::clone(&entered);
            let entered_flag = Arc::clone(&entered_flag);
            let release = Arc::clone(&release);
            Box::pin(async move {
                if !armed.load(Ordering::SeqCst) {
                    return Ok(Some("faux".to_owned()));
                }
                entered_flag.store(true, Ordering::SeqCst);
                entered.notify_one();
                release.notified().await;
                Ok(Some("faux".to_owned()))
            })
        })
    };
    let resolve: ovo_ai::auth::resolve::ApiKeyResolve = Arc::new(|_input| {
        Box::pin(async move {
            Ok(Some(ovo_ai::auth::types::AuthResult {
                auth: ovo_ai::auth::types::ModelAuth::default(),
                env: None,
                source: Some(String::from("faux")),
            }))
        })
    });
    let auth = ovo_ai::provider::ProviderAuth {
        api_key: Some(ovo_ai::auth::resolve::ApiKeyAuth::custom("Faux", resolve).with_check(check)),
        oauth: None,
    };
    let wrapper = GatedAuthProvider {
        inner: Arc::clone(&faux.provider),
        auth,
    };
    let models = models_with(faux);
    models.set_provider(Arc::new(wrapper));
    (
        models,
        AuthGate {
            armed,
            entered,
            entered_flag,
            release,
        },
    )
}

async fn gated_runtime(
    cwd: &std::path::Path,
    models: Arc<ovo_ai::models::Models>,
    settings: SettingsManager,
) -> AgentSession {
    let sources = sources();
    let store = SessionStore::new(cwd.join("agent"), Arc::clone(&sources));
    let session = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    let options = AgentSessionOptions::new(
        cwd.to_path_buf(),
        models,
        settings,
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources,
        cwd.to_path_buf(),
    );
    AgentSession::new(options, session).await.expect("runtime")
}

/// A prompt pins its generation through the authentication probe, so a
/// reload attempted in that window fails with the
/// streaming error instead of rebuilding under the start.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn reload_during_authentication_probe_is_rejected() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(text_answer(
        "answer",
    )))]);
    let (models, gate) = gated_models(&faux);
    let runtime = Arc::new(
        gated_runtime(
            temp.path(),
            models,
            SettingsManager::in_memory(serde_json::Map::new()),
        )
        .await,
    );
    gate.armed.store(true, Ordering::SeqCst);

    let prompting = Arc::clone(&runtime);
    let start = tokio::spawn(async move {
        prompting
            .prompt("probe".to_owned(), ovo_harness::PromptOptions::default())
            .await
    });
    gate.entered.notified().await;

    assert!(
        matches!(
            runtime.reload().await,
            Err(ovo_harness::ReloadError::Streaming)
        ),
        "reload during the authentication probe returns the streaming error"
    );

    gate.release.notify_one();
    let outcome = start.await.expect("prompt task").expect("prompt starts");
    let PromptOutcome::Started(mut run) = outcome else {
        panic!("the probe prompt starts, never queues: {outcome:?}");
    };
    let events = collect(&mut run).await;
    assert!(
        events
            .iter()
            .any(|event| matches!(event, SessionEvent::AgentSettled { aborted: false })),
        "the prompt completes after the failed reload: {events:?}"
    );
    run.outcome().await.expect("prompt outcome");
    runtime.close().await;
}

/// A prompt arriving during publication waits for the rebuild and only then runs its
/// authentication probe. The reload is parked inside the settings-file read
/// through a FIFO whose writer the test controls, so the overlap needs no
/// sleep and no wall-clock assertion.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn prompt_start_waits_for_reload_to_finish() {
    use std::io::Write as _;

    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path();
    let agent = cwd.join("agent");
    std::fs::create_dir_all(&agent).expect("agent dir");
    let fifo = agent.join("settings.json");
    let status = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("mkfifo");
    assert!(status.success(), "mkfifo creates the settings file");

    // The initial load pairs with a writer that closes immediately, so the
    // construction reads an empty document.
    let initial_fifo = fifo.clone();
    std::thread::spawn(move || {
        std::fs::write(&initial_fifo, "{}").expect("initial settings write");
    });
    let settings = SettingsManager::load(&ovo_config::AgentDir::new(agent), cwd, true);

    let faux = provider();
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(text_answer(
        "answer",
    )))]);
    let (models, gate) = gated_models(&faux);
    let runtime = Arc::new(gated_runtime(cwd, models, settings).await);

    // The settings read blocks until the writer below closes, keeping the
    // new generation unpublished for the entire window.
    let reloading = Arc::clone(&runtime);
    let (reload_done_tx, reload_done_rx) = tokio::sync::oneshot::channel();
    let handle = tokio::runtime::Handle::current();
    std::thread::spawn(move || {
        let result = handle.block_on(reloading.reload());
        reload_done_tx.send(result).expect("reload result channel");
    });

    // Opening the write side of the FIFO pairs exactly when the reload opens
    // the read side, which happens after publication was reserved.
    let (paired_tx, paired_rx) = tokio::sync::oneshot::channel::<()>();
    let (write_cmd_tx, write_cmd_rx) = std::sync::mpsc::channel::<()>();
    let reload_fifo = fifo.clone();
    std::thread::spawn(move || {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .open(&reload_fifo)
            .expect("open fifo for write");
        paired_tx.send(()).expect("paired signal");
        write_cmd_rx.recv().expect("write command");
        file.write_all(b"{}").expect("write reloaded settings");
    });
    paired_rx.await.expect("reload reached the settings read");

    gate.armed.store(true, Ordering::SeqCst);
    let start = runtime.prompt(
        "concurrent".to_owned(),
        ovo_harness::PromptOptions::default(),
    );
    tokio::pin!(start);
    assert!(
        futures::poll!(&mut start).is_pending(),
        "prompt start must wait for publication"
    );
    assert!(
        !gate.entered_flag.load(Ordering::SeqCst),
        "the start must not reach its probe during publication"
    );

    write_cmd_tx.send(()).expect("release the reload read");
    let reload_result = reload_done_rx.await.expect("reload result channel");
    assert!(
        reload_result.is_ok(),
        "the reload completes once the writer closes: {reload_result:?}"
    );

    let (outcome, ()) = tokio::join!(start, async {
        tokio::time::timeout(std::time::Duration::from_secs(30), gate.entered.notified())
            .await
            .expect("the probe runs after the reload");
        gate.release.notify_one();
    });
    let outcome = outcome.expect("prompt starts");
    let PromptOutcome::Started(mut run) = outcome else {
        panic!("the waiting prompt starts, never queues: {outcome:?}");
    };
    let events = collect(&mut run).await;
    assert!(
        events
            .iter()
            .any(|event| matches!(event, SessionEvent::AgentSettled { aborted: false })),
        "the prompt completes after waiting out the reload: {events:?}"
    );
    run.outcome().await.expect("prompt outcome");
    runtime.close().await;
}

/// Creation-time `maxRetryDelayMs` sticks to ordinary agent turns, while
/// summary requests built from `base_stream_options` read the reloaded cap.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn summary_reads_reloaded_retry_cap() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let captured: Arc<Mutex<Vec<Option<f64>>>> = Arc::new(Mutex::new(Vec::new()));
    let capture_step = |text: &'static str| {
        let captured = Arc::clone(&captured);
        FauxResponseStep::Factory(Box::new(move |_context, options, _state, _model| {
            captured
                .lock()
                .expect("captured")
                .push(options.base.max_retry_delay_ms);
            let message = text_answer(text);
            Box::pin(async move { Ok(message) })
        }))
    };
    faux.set_responses(vec![
        capture_step("ordinary answer"),
        capture_step("history summary"),
        capture_step("turn prefix summary"),
    ]);
    let runtime = file_backed_runtime(
        temp.path(),
        &faux,
        Some(r#"{"compaction": {"keepRecentTokens": 1}, "retry": {"provider": {"maxRetryDelayMs": 12345}}}"#),
        seed_history,
    )
    .await;

    write_project_settings(
        temp.path(),
        r#"{"compaction": {"keepRecentTokens": 1}, "retry": {"provider": {"maxRetryDelayMs": 54321}}}"#,
    );
    runtime.reload().await.expect("reload");

    let mut prompt = super::support::prompt_run(&runtime, "hi".to_owned(), Vec::new()).await;
    drop(collect(&mut prompt).await);
    prompt.outcome().await.expect("prompt outcome");
    assert_eq!(
        *captured.lock().expect("captured"),
        vec![Some(12_345.0)],
        "ordinary agent turn keeps creation-time maxRetryDelayMs"
    );
    captured.lock().expect("captured").clear();

    let compaction = runtime.compact(None).await;
    compaction.outcome().await.expect("compaction outcome");
    let summary_caps = captured.lock().expect("captured").clone();
    assert!(
        !summary_caps.is_empty(),
        "compaction issued at least one summary request"
    );
    assert!(
        summary_caps.iter().all(|cap| *cap == Some(54_321.0)),
        "every summary request reads reloaded maxRetryDelayMs: {summary_caps:?}"
    );
    runtime.close().await;
}
