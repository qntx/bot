// Ported from earendil-works/pi packages/coding-agent/test/agent-session-runtime-diagnostics.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/agent-session-stats.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/agent-session-runtime.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/8724-in-memory-fork-active-tool.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/9124-runtime-dispose-tool-settlement.test.ts (MIT).
//! `AgentSessionRuntime` behaviour the vectors cannot carry: active-tool
//! settlement (#8724/#9124), custom session directory inheritance, cwd
//! overrides and diagnostics reporting.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use futures::StreamExt as _;
use futures::future::BoxFuture;
use ovo_ai::auth::store::{CredentialStore, InMemoryCredentialStore, RuntimeCredentials};
use ovo_ai::models::{CreateModelsOptions, create_models};
use ovo_ai::types::content::StopReason;
use ovo_config::SettingsManager;
use ovo_harness::diagnostics::Diagnostic;
use ovo_harness::{
    AgentSession, AgentSessionOptions, AgentSessionRuntime, CreatedSession, FactoryError,
    ForkPosition, RuntimeError, SessionFactory, SessionRequest,
};
use ovo_session::{
    CreateOptions, NewSessionOptions, OpenOptions, SessionManager, SessionStore, SystemSources,
};
use ovo_testkit::faux::{
    FauxMessageOptions, FauxProvider, FauxResponseStep, faux_assistant_message_with, faux_tool_call,
};
use ovo_tools::LocalExecutor;
use serde_json::{Map, Value, json};

use super::support::{
    TokioSpawn, prompt_to_end, provider, system_sources as sources, text_message,
};

fn sleep_tool_call(seconds: u64) -> FauxResponseStep {
    let mut args = Map::<String, Value>::new();
    args.insert("command".to_owned(), json!(format!("sleep {seconds}")));
    FauxResponseStep::Message(Box::new(faux_assistant_message_with(
        vec![faux_tool_call("bash", args, Some("bash-1"))],
        &FauxMessageOptions {
            stop_reason: Some(StopReason::ToolUse),
            ..FauxMessageOptions::default()
        },
    )))
}

struct TestFactory {
    models: Arc<ovo_ai::models::Models>,
    credentials: Arc<RuntimeCredentials>,
    package_dir: PathBuf,
    diagnostics: Arc<Mutex<Vec<Diagnostic>>>,
}

impl TestFactory {
    fn plain(faux: &FauxProvider, package_dir: &Path) -> Arc<Self> {
        let credentials = Arc::new(RuntimeCredentials::new(Box::new(
            InMemoryCredentialStore::new(),
        )));
        let mut options = CreateModelsOptions::default();
        options.credentials = Some(credentials.clone());
        let models = create_models(options);
        models.set_provider(Arc::clone(&faux.provider));
        Arc::new(Self {
            models,
            credentials,
            package_dir: package_dir.to_path_buf(),
            diagnostics: Arc::new(Mutex::new(Vec::new())),
        })
    }
}

impl SessionFactory for TestFactory {
    fn create(
        &self,
        request: SessionRequest,
    ) -> BoxFuture<'_, Result<CreatedSession, FactoryError>> {
        Box::pin(async move {
            let options = AgentSessionOptions::new(
                request.cwd.clone(),
                Arc::clone(&self.models),
                SettingsManager::in_memory(Map::new()),
                Arc::new(LocalExecutor::new()),
                Arc::new(TokioSpawn),
                Arc::new(SystemSources),
                self.package_dir.clone(),
            );
            let diagnostics = self.diagnostics.lock().expect("diagnostics").clone();
            match AgentSession::new(options, request.manager).await {
                Ok(session) => Ok(CreatedSession::new(session, diagnostics)
                    .with_credentials(Arc::clone(&self.credentials))),
                Err(error) => {
                    let boxed: FactoryError = Box::new(error);
                    Err(boxed)
                }
            }
        })
    }
}

async fn start_runtime(
    store: SessionStore,
    factory: Arc<TestFactory>,
    manager: SessionManager,
    cwd: &Path,
) -> AgentSessionRuntime {
    AgentSessionRuntime::start(
        store,
        factory,
        SessionRequest::new(cwd.to_path_buf(), manager),
    )
    .await
    .expect("runtime start")
}

/// parity: AI-AUTH-OAUTH
#[tokio::test]
async fn oauth_dispose_drains_after_the_writer_closes() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path();
    let factory = TestFactory::plain(&provider(), cwd);
    let store = SessionStore::new(cwd.join("agent"), sources());
    let manager = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    let runtime = start_runtime(store, Arc::clone(&factory), manager, cwd).await;
    let (release, gate) = tokio::sync::oneshot::channel();
    let mut mutation = factory.credentials.modify(
        "faux",
        Box::new(move |_| {
            Box::pin(async move {
                gate.await.expect("release");
                Ok(None)
            })
        }),
    );
    assert!(futures::poll!(&mut mutation).is_pending());
    // Remove the writer as a source of pending work: only the credential
    // mutation can keep disposal from completing now.
    runtime.session().close().await;
    let dispose = runtime.dispose();
    tokio::pin!(dispose);
    assert!(
        futures::poll!(&mut dispose).is_pending(),
        "exit abandoned a pending credential mutation"
    );
    release.send(()).expect("release mutation");
    mutation.await.expect("modified");
    dispose.await;
}

fn message_roles(manager: &SessionManager) -> Vec<String> {
    manager
        .session()
        .entries()
        .filter(|entry| entry.entry_type() == Some("message"))
        .filter_map(|entry| {
            entry
                .as_map()
                .get("message")
                .and_then(|message| message.get("role"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .collect()
}

fn open_file_entries(path: &Path) -> Vec<String> {
    let store = SessionStore::new(path.parent().expect("parent"), sources());
    let manager = store.open(path, OpenOptions::default()).expect("open file");
    message_roles(&manager)
}

/// The persisted tail of a settled aborted tool turn: role, stopReason and
/// toolCallId of the last two message lines.
fn aborted_turn_tail(path: &Path) -> Vec<Value> {
    let lines: Vec<Value> = std::fs::read_to_string(path)
        .expect("session file")
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str(line).expect("line json"))
        .collect();
    let messages = lines
        .iter()
        .filter(|line| line.get("type").and_then(Value::as_str) == Some("message"))
        .collect::<Vec<_>>();
    messages[messages.len().saturating_sub(2)..]
        .iter()
        .map(|line| {
            let message = line.get("message").cloned().unwrap_or(Value::Null);
            json!({
                "role": message.get("role").cloned().unwrap_or(Value::Null),
                "stopReason": message.get("stopReason").cloned().unwrap_or(Value::Null),
                "toolCallId": message.get("toolCallId").cloned().unwrap_or(Value::Null),
            })
        })
        .collect()
}

/// The aborted tool turn persists the tool result against its call id and
/// the assistant with `stopReason` `aborted`.
fn assert_persisted_aborted_turn(path: &Path) {
    assert_eq!(
        aborted_turn_tail(path),
        vec![
            json!({"role": "toolResult", "stopReason": Value::Null, "toolCallId": "bash-1"}),
            json!({"role": "assistant", "stopReason": "aborted", "toolCallId": Value::Null}),
        ],
        "persisted tail of {}",
        path.display()
    );
}

/// parity: RUNTIME-LIFECYCLE
/// parity: SESSION-FORK-CLONE
/// Upstream `agent-session-runtime.test.ts` "keeps a custom session
/// directory across resume, new session and fork", extended with a switch
/// to a file outside the custom directory: 23b38e60 L231 carries the
/// outgoing manager's custom session directory into every replacement.
#[tokio::test(flavor = "current_thread")]
async fn custom_session_directory_survives_replacements() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path().join("work");
    let custom = cwd.join("custom-sessions");
    std::fs::create_dir_all(&custom).expect("custom dir");
    let faux = provider();
    faux.set_responses(vec![text_message("one")]);
    let store = SessionStore::new(cwd.join("agent"), sources());
    let create = {
        let mut options = CreateOptions::default();
        options.session_dir = Some(custom.clone());
        options
    };
    let manager = store
        .create(&cwd.to_string_lossy(), create)
        .expect("session");
    let factory = TestFactory::plain(&faux, &cwd);
    let mut runtime = start_runtime(store, factory, manager, &cwd).await;

    prompt_to_end(runtime.session(), "hello").await;
    let first_file = runtime.session().session_file().expect("first file");
    assert_eq!(
        first_file.parent().expect("parent"),
        custom.as_path(),
        "first file in the custom dir"
    );

    runtime.new_session(None).await.expect("new session");
    let second_file = runtime.session().session_file().expect("second file");
    runtime
        .switch_session(&first_file, None)
        .await
        .expect("switch back");
    let custom_expected = custom.clone();
    runtime
        .session()
        .read_session(move |manager| {
            assert_eq!(
                manager.custom_session_dir().map(Path::to_path_buf),
                Some(custom_expected),
                "custom dir kept across resume"
            );
        })
        .await
        .expect("read manager");

    runtime.new_session(None).await.expect("new session again");
    assert_eq!(
        runtime
            .session()
            .session_file()
            .and_then(|file| file.parent().map(Path::to_path_buf)),
        Some(custom.clone()),
        "new session file lands in the custom dir"
    );

    runtime
        .switch_session(&first_file, None)
        .await
        .expect("switch for fork");
    let leaf = runtime
        .session()
        .read_session(|manager| manager.session().leaf_id().map(str::to_owned))
        .await
        .expect("leaf")
        .expect("leaf id");
    runtime.fork(&leaf, ForkPosition::At).await.expect("fork");
    assert_eq!(
        runtime
            .session()
            .session_file()
            .and_then(|file| file.parent().map(Path::to_path_buf)),
        Some(custom.clone()),
        "fork file lands in the custom dir"
    );

    // A switch to a file outside the custom dir still keeps it: the next
    // new session is created inside the custom directory.
    let outside_dir = temp.path().join("outside");
    std::fs::create_dir_all(&outside_dir).expect("outside dir");
    let outside_store = SessionStore::new(cwd.join("agent"), sources());
    let outside = outside_store
        .create(&cwd.to_string_lossy(), {
            let mut options = CreateOptions::default();
            options.session_dir = Some(outside_dir.clone());
            options
        })
        .expect("outside session");
    let outside_file = {
        let mut outside = outside;
        outside
            .append(ovo_session::NewEntry::Message(
                ovo_agent::AgentMessage::User(ovo_ai::types::message::UserMessage {
                    content: ovo_ai::types::content::TextOrBlocksWithImages::Text(
                        "outside".to_owned(),
                    ),
                    timestamp: 0,
                }),
            ))
            .expect("append outside");
        outside.session_file().expect("outside file").to_path_buf()
    };
    assert_eq!(
        outside_file.parent().expect("parent"),
        outside_dir.as_path()
    );
    drop(second_file);
    runtime
        .switch_session(&outside_file, None)
        .await
        .expect("switch outside");
    runtime.new_session(None).await.expect("new after outside");
    assert_eq!(
        runtime
            .session()
            .session_file()
            .and_then(|file| file.parent().map(Path::to_path_buf)),
        Some(custom.clone()),
        "new session after an outside switch still lands in the custom dir"
    );
    runtime.dispose().await;
}

/// Upstream `agent-session-runtime.test.ts` "clones a session continued in
/// another cwd into that cwd" (23b38e60 L339: the fork re-opens the current
/// file with the runtime's cwd).
#[tokio::test(flavor = "current_thread")]
async fn clone_follows_session_into_other_cwd() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path().join("work");
    let custom = cwd.join("custom-sessions");
    std::fs::create_dir_all(&custom).expect("custom dir");
    let removed = cwd.join("removed");
    std::fs::create_dir_all(&removed).expect("removed dir");
    let faux = provider();
    let store = SessionStore::new(cwd.join("agent"), sources());
    let original = store
        .create(&removed.to_string_lossy(), {
            let mut options = CreateOptions::default();
            options.session_dir = Some(custom.clone());
            options
        })
        .expect("original session");
    let original_file = {
        let mut original = original;
        original
            .append(ovo_session::NewEntry::Message(
                ovo_agent::AgentMessage::User(ovo_ai::types::message::UserMessage {
                    content: ovo_ai::types::content::TextOrBlocksWithImages::Text(
                        "hello".to_owned(),
                    ),
                    timestamp: 0,
                }),
            ))
            .expect("append original");
        original
            .session_file()
            .expect("original file")
            .to_path_buf()
    };
    std::fs::remove_dir_all(&removed).expect("remove cwd");

    let manager = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    let factory = TestFactory::plain(&faux, &cwd);
    let mut runtime = start_runtime(store, factory, manager, &cwd).await;
    runtime
        .switch_session(&original_file, Some(&cwd))
        .await
        .expect("switch with override");
    let leaf = runtime
        .session()
        .read_session(|manager| manager.session().leaf_id().map(str::to_owned))
        .await
        .expect("leaf")
        .expect("leaf id");
    runtime.fork(&leaf, ForkPosition::At).await.expect("clone");
    let canonical = std::fs::canonicalize(&cwd).expect("canonical cwd");
    assert_eq!(
        std::fs::canonicalize(runtime.cwd()).expect("runtime cwd"),
        canonical
    );
    runtime
        .session()
        .read_session(move |manager| {
            assert_eq!(
                std::fs::canonicalize(manager.session().cwd()).expect("header cwd"),
                canonical,
                "the clone's header cwd follows the runtime cwd"
            );
        })
        .await
        .expect("read header");
    runtime.dispose().await;
}

/// Upstream `agent-session-runtime.test.ts` "settles the active response
/// before session replacement": the outgoing file ends with the aborted
/// toolResult and assistant, never a dangling tool call.
#[tokio::test(flavor = "current_thread")]
async fn replacement_settles_active_response() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path().join("work");
    std::fs::create_dir_all(&cwd).expect("cwd");
    let faux = provider();
    faux.set_responses(vec![text_message("one")]);
    let store = SessionStore::new(cwd.join("agent"), sources());
    let manager = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    let factory = TestFactory::plain(&faux, &cwd);
    let mut runtime = start_runtime(store, factory, manager, &cwd).await;

    prompt_to_end(runtime.session(), "hello").await;
    let first_file = runtime.session().session_file().expect("first file");
    runtime.new_session(None).await.expect("new session");

    faux.set_responses(vec![sleep_tool_call(30)]);
    let outgoing = Arc::clone(runtime.session());
    let mut run =
        super::support::prompt_run(&outgoing, "start blocking tool".to_owned(), Vec::new()).await;
    let mut switched = false;
    while let Some(event) = run.next().await {
        if matches!(event, ovo_harness::SessionEvent::ToolExecutionStart { .. }) && !switched {
            switched = true;
            runtime
                .switch_session(&first_file, None)
                .await
                .expect("switch during tool");
        }
        if matches!(event, ovo_harness::SessionEvent::AgentSettled { .. }) {
            break;
        }
    }
    assert!(switched, "the tool started before the switch");
    assert_eq!(
        runtime.session().session_file().expect("current file"),
        first_file
    );
    let outgoing_file = outgoing.session_file().expect("outgoing file");
    assert_eq!(
        open_file_entries(&outgoing_file),
        vec!["system", "user", "assistant", "toolResult", "assistant"],
        "the outgoing session settled before replacement"
    );
    assert_persisted_aborted_turn(&outgoing_file);
    runtime.dispose().await;
}

#[tokio::test(flavor = "current_thread")]
async fn switch_current_file_includes_aborted_tail() {
    for (import, alias, outside) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (true, true, false),
        (true, false, true),
        (true, true, true),
    ] {
        let temp = tempfile::tempdir().expect("tempdir");
        let cwd = temp.path();
        let custom = cwd.join("sessions");
        let next = cwd.join("next");
        std::fs::create_dir(&next).expect("next cwd");
        let faux = provider();
        faux.set_responses(vec![sleep_tool_call(30)]);
        let store = SessionStore::new(cwd.join("agent"), sources());
        let mut options = CreateOptions::default();
        options.session_dir = Some(custom.clone());
        let manager = store
            .create(&cwd.to_string_lossy(), options)
            .expect("session");
        let factory = TestFactory::plain(&faux, cwd);
        let mut runtime = start_runtime(store.clone(), factory, manager, cwd).await;
        if outside {
            runtime
                .switch_session(&cwd.join("run.jsonl"), None)
                .await
                .expect("outside file with retained custom directory");
        }
        let outgoing = Arc::clone(runtime.session());
        let file = outgoing.session_file().expect("file");
        let mut run =
            super::support::prompt_run(&outgoing, "run tool".to_owned(), Vec::new()).await;
        while !matches!(
            run.next().await.expect("tool started"),
            ovo_harness::SessionEvent::ToolExecutionStart { .. }
        ) {}

        let path = if alias {
            let link = if outside {
                cwd.join("alias.jsonl")
            } else {
                custom.join("../sessions/alias.jsonl")
            };
            std::fs::hard_link(&file, &link).expect("second name for current file");
            link
        } else {
            file.clone()
        };
        let installed = custom.join(path.file_name().expect("name"));
        if outside {
            assert!(!installed.exists());
        }
        for target in [cwd.join("missing"), next.clone()] {
            let result = if import {
                let override_cwd = (!outside || target != next).then_some(target.as_path());
                runtime.import_from_jsonl(&path, override_cwd).await
            } else {
                runtime.switch_session(&path, Some(&target)).await
            };
            if target == next {
                result.expect("replace during tool");
            } else {
                assert!(matches!(result, Err(RuntimeError::MissingSessionCwd(_))));
                assert!(outgoing.is_streaming(), "failed preflight must not abort");
            }
        }
        assert_eq!(runtime.cwd(), if outside { cwd } else { &next });
        assert_eq!(runtime.session().session_file().as_ref(), Some(&installed));
        let tail = runtime
            .session()
            .read_session(move |manager| {
                assert_eq!(manager.custom_session_dir(), Some(custom.as_path()));
                assert_eq!(
                    message_roles(manager),
                    ["system", "user", "assistant", "toolResult", "assistant"]
                );
                let session = manager.session();
                let leaf = session.leaf_id().expect("settled leaf");
                let assistant = session.entry(leaf).expect("assistant");
                assert_eq!(assistant.as_map()["message"]["stopReason"], "aborted");
                let tool = session
                    .entry(assistant.parent_id().expect("parent"))
                    .expect("result");
                assert_eq!(tool.as_map()["message"]["isError"], true);
                leaf.to_owned()
            })
            .await
            .expect("installed manager");

        faux.set_responses(vec![text_message("done")]);
        prompt_to_end(runtime.session(), "continue").await;
        runtime.dispose().await;
        let saved = store
            .open(&installed, OpenOptions::default())
            .expect("saved");
        if outside {
            let source = store.open(&file, OpenOptions::default()).expect("source");
            assert_eq!(source.session().leaf_id(), Some(tail.as_str()));
        }
        let mut entries = saved.session().entries();
        entries
            .find(|entry| entry.id() == Some(&tail))
            .expect("persisted abort");
        let next_entry = entries.next().expect("append after abort");
        assert_eq!(next_entry.parent_id(), Some(tail.as_str()));
        assert!(
            saved
                .session()
                .branch_path(None)
                .iter()
                .any(|entry| entry.id() == Some(&tail)),
            "continued branch includes the aborted turn"
        );
    }
}

/// Upstream #9124 (`9124-runtime-dispose-tool-settlement.test.ts`
/// "persists the aborted tool turn before disconnecting the session"):
/// disposal itself settles persistence; awaiting the prompt is unnecessary.
#[tokio::test(flavor = "current_thread")]
async fn dispose_during_running_tool_persists_aborted_turn() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path().join("work");
    std::fs::create_dir_all(&cwd).expect("cwd");
    let faux = provider();
    faux.set_responses(vec![sleep_tool_call(30)]);
    let store = SessionStore::new(cwd.join("agent"), sources());
    let manager = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    let factory = TestFactory::plain(&faux, &cwd);
    let runtime = start_runtime(store, factory, manager, &cwd).await;

    let session = Arc::clone(runtime.session());
    let file = session.session_file().expect("file");
    let prompt = {
        let session = Arc::clone(&session);
        tokio::spawn(async move {
            let mut run =
                super::support::prompt_run(&session, "run tool".to_owned(), Vec::new()).await;
            while let Some(event) = run.next().await {
                if matches!(event, ovo_harness::SessionEvent::ToolExecutionStart { .. }) {
                    return true;
                }
            }
            false
        })
    };
    assert!(prompt.await.expect("prompt task"), "tool started");
    runtime.dispose().await;
    assert_eq!(
        open_file_entries(&file),
        vec!["system", "user", "assistant", "toolResult", "assistant"],
        "disposal settles the aborted tool turn"
    );
    assert_persisted_aborted_turn(&file);
}

/// Upstream #8724 (`8724-in-memory-fork-active-tool.test.ts` "does not
/// append the aborted turn to the replacement session"): the aborted turn
/// persists to the outgoing in-memory session, then the branch drops it.
#[tokio::test(flavor = "current_thread")]
async fn in_memory_fork_during_tool_excludes_aborted_turn() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path().join("work");
    std::fs::create_dir_all(&cwd).expect("cwd");
    let faux = provider();
    faux.set_responses(vec![text_message("first response")]);
    let store = SessionStore::new(cwd.join("agent"), sources());
    let session = ovo_session::Session::new(
        &cwd.to_string_lossy(),
        NewSessionOptions::default(),
        sources(),
    )
    .expect("in-memory session");
    let manager = SessionManager::in_memory(session);
    let factory = TestFactory::plain(&faux, &cwd);
    let mut runtime = start_runtime(store, factory, manager, &cwd).await;

    prompt_to_end(runtime.session(), "first prompt").await;
    let first_user = runtime
        .session()
        .user_messages_for_forking()
        .await
        .expect("session read")
        .first()
        .expect("first user message")
        .entry_id
        .clone();

    faux.set_responses(vec![
        sleep_tool_call(30),
        text_message("unused after abort"),
    ]);
    let outgoing = Arc::clone(runtime.session());
    let mut run =
        super::support::prompt_run(&outgoing, "start blocking tool".to_owned(), Vec::new()).await;
    let mut forked = None;
    while let Some(event) = run.next().await {
        if matches!(event, ovo_harness::SessionEvent::ToolExecutionStart { .. }) && forked.is_none()
        {
            forked = Some(
                runtime
                    .fork(&first_user, ForkPosition::Before)
                    .await
                    .expect("fork during tool")
                    .into_applied()
                    .expect("applied"),
            );
        }
        if matches!(event, ovo_harness::SessionEvent::AgentSettled { .. }) {
            break;
        }
    }
    assert_eq!(
        forked.expect("forked").as_deref(),
        Some("first prompt"),
        "fork selected text"
    );
    // Upstream expects exactly ["system"] in messages and entries: the
    // aborted turn is not in the replacement.
    let roles: Vec<String> = runtime
        .session()
        .messages()
        .iter()
        .filter_map(|message| {
            serde_json::to_value(message)
                .ok()
                .and_then(|json| json.get("role").and_then(Value::as_str).map(str::to_owned))
        })
        .collect();
    assert_eq!(roles, vec!["system"], "replacement messages");
    runtime
        .session()
        .read_session(|manager| {
            assert_eq!(
                message_roles(manager),
                vec!["system".to_owned()],
                "the aborted turn is not in the replacement"
            );
        })
        .await
        .expect("read replacement");
    runtime.dispose().await;
}

#[cfg(all(unix, not(target_vendor = "apple")))]
#[tokio::test]
async fn native_import_names_survive_collisions() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt as _;

    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path();
    let store = SessionStore::new(cwd.join("agent"), sources());
    let manager = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    let dir = manager.session_dir().expect("dir").to_owned();
    let raw = OsStr::from_bytes(b"run-\xff.jsonl");
    let input = cwd.join(raw);
    let bytes = manager.session().to_jsonl().expect("header");
    std::fs::write(&input, &bytes).expect("input");
    let faux = provider();
    let mut runtime = start_runtime(store, TestFactory::plain(&faux, cwd), manager, cwd).await;
    for name in [raw, OsStr::from_bytes(b"run-\xff-1.jsonl")] {
        runtime
            .import_from_jsonl(&input, None)
            .await
            .expect("import");
        assert_eq!(runtime.session().session_file(), Some(dir.join(name)));
        runtime
            .session()
            .set_session_name("native")
            .await
            .expect("append");
        assert!(
            std::fs::read_to_string(dir.join(name))
                .expect("saved")
                .contains("native")
        );
    }
    assert_eq!(std::fs::read_to_string(input).expect("unchanged"), bytes);
    runtime.dispose().await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn copy_error_does_not_consume_import_name() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path();
    let store = SessionStore::new(cwd.join("agent"), sources());
    let manager = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    let header = manager.session().to_jsonl().expect("valid header");
    let source = cwd.join("incoming.jsonl");
    // Limit writes only in a child, after creating an input larger than
    // the limit. Ignore SIGXFSZ so the copy gets a real short write and EFBIG.
    let Some(large) = std::env::var_os("OVO_OVERSIZED_IMPORT") else {
        // Seed the saved selection so opening the large file needs no startup writes.
        let mut manager = manager;
        manager
            .append(ovo_session::NewEntry::ThinkingLevelChange {
                thinking_level: "off".to_owned(),
            })
            .expect("thinking");
        manager
            .append(ovo_session::NewEntry::Message(super::user_message(
                "seed", 1,
            )))
            .expect("seed");
        let saved = manager.session().to_jsonl().expect("history");
        std::fs::write(&source, saved + &"\n".repeat(32_768)).expect("large input");
        // Pipe both streams: an inherited log file may already exceed the limit.
        let output = std::process::Command::new("sh")
            .args(["-ec", "trap '' XFSZ; ulimit -f 8; exec \"$@\"", "sh"])
            .arg(std::env::current_exe().expect("test executable"))
            .arg("--exact")
            .arg("runtime::copy_error_does_not_consume_import_name")
            .env("OVO_OVERSIZED_IMPORT", &source)
            .output()
            .expect("run limited child");
        assert!(output.status.success(), "{output:?}");
        return;
    };
    let dir = manager
        .session_dir()
        .expect("session directory")
        .to_path_buf();
    let destination = dir.join("incoming.jsonl");
    let faux = provider();
    let mut runtime = start_runtime(store, TestFactory::plain(&faux, cwd), manager, cwd).await;
    let outgoing = runtime.session().session_id();
    let error = runtime
        .import_from_jsonl(Path::new(&large), None)
        .await
        .expect_err("copy limit");
    assert!(
        matches!(error, RuntimeError::Io(error) if error.kind() == std::io::ErrorKind::FileTooLarge)
    );
    assert!(!destination.exists(), "no partial import");
    assert_eq!(
        std::fs::read_dir(&dir).expect("session dir").count(),
        0,
        "no leftover staging file"
    );
    assert_eq!(runtime.session().session_id(), outgoing);
    runtime
        .session()
        .read_session(|_| ())
        .await
        .expect("writer still usable");
    runtime
        .switch_session(Path::new(&large), Some(cwd))
        .await
        .expect("open external file");
    let error = runtime
        .import_from_jsonl(Path::new(&large), Some(cwd))
        .await
        .expect_err("live copy limit");
    assert!(
        matches!(error, RuntimeError::Io(error) if error.kind() == std::io::ErrorKind::FileTooLarge)
    );
    assert_eq!(std::fs::read_dir(&dir).expect("session dir").count(), 0);
    assert!(
        matches!(
            runtime.session().compact(None).await.outcome().await,
            Err(ovo_harness::CompactError::NothingToCompact)
        ),
        "failed live import must release admission"
    );
    std::fs::write(&source, &header).expect("short input");
    let missing = cwd.join("gone");
    assert!(
        matches!(runtime.import_from_jsonl(&source, Some(&missing)).await,
        Err(RuntimeError::MissingSessionCwd(error)) if error.session_file == destination)
    );
    assert!(!destination.exists(), "validate before publication");
    runtime
        .import_from_jsonl(&source, None)
        .await
        .expect("retry");
    assert_eq!(runtime.session().session_file(), Some(destination.clone()));
    assert!(
        std::fs::read_to_string(destination)
            .expect("published")
            .starts_with(&header)
    );
    assert_eq!(std::fs::read_to_string(source).expect("source"), header);
    runtime.dispose().await;
}

#[tokio::test(flavor = "current_thread")]
async fn import_does_not_replace_a_racing_publisher() {
    // Opening an empty session with a cwd requests a new header ID. Publish
    // the competitor after name selection, during that validation step.
    struct PublishOnOpen(PathBuf);
    impl ovo_session::Sources for PublishOnOpen {
        fn now_ms(&self) -> i64 {
            SystemSources.now_ms()
        }
        fn random_uuid(&self) -> String {
            SystemSources.random_uuid()
        }
        fn uuid_v7(&self) -> String {
            use std::io::Write as _;
            std::fs::File::create_new(&self.0)
                .expect("unclaimed during validation")
                .write_all(b"winner")
                .expect("competing file");
            SystemSources.uuid_v7()
        }
    }

    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path();
    let source = cwd.join("incoming.jsonl");
    std::fs::write(&source, []).expect("empty input");
    let store = SessionStore::new(cwd.join("agent"), sources());
    let manager = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    let destination = manager
        .session_dir()
        .expect("session dir")
        .join("incoming.jsonl");
    let store = SessionStore::new(
        store.agent_dir(),
        Arc::new(PublishOnOpen(destination.clone())),
    );
    let faux = provider();
    let mut runtime = start_runtime(store, TestFactory::plain(&faux, cwd), manager, cwd).await;
    let error = runtime
        .import_from_jsonl(&source, Some(cwd))
        .await
        .expect_err("lost publication race");
    assert!(
        matches!(error, RuntimeError::Io(error) if error.kind() == std::io::ErrorKind::AlreadyExists)
    );
    assert_eq!(std::fs::metadata(&source).expect("source").len(), 0);
    let header = runtime
        .session()
        .read_session(|manager| manager.session().to_jsonl().expect("header"))
        .await
        .expect("writer still usable");
    std::fs::write(&source, header).expect("valid input");
    runtime
        .import_from_jsonl(&source, None)
        .await
        .expect("retry with existing winner");
    assert_eq!(
        runtime.session().session_file(),
        Some(destination.with_file_name("incoming-1.jsonl"))
    );
    assert_eq!(std::fs::read(&destination).expect("winner"), b"winner");
    runtime.dispose().await;
}

/// Upstream `importFromJsonl` on an in-memory session: `getSessionDir()`
/// is `""`, `mkdirSync('')` throws `ENOENT: no such file or directory,
/// mkdir ''` (Node v26.13.0, verified).
#[tokio::test(flavor = "current_thread")]
async fn import_into_in_memory_session_fails_like_upstream() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path().join("work");
    std::fs::create_dir_all(&cwd).expect("cwd");
    let source = temp.path().join("source.jsonl");
    std::fs::write(&source, "{}\n").expect("source file");
    let faux = provider();
    let store = SessionStore::new(cwd.join("agent"), sources());
    let session = ovo_session::Session::new(
        &cwd.to_string_lossy(),
        NewSessionOptions::default(),
        sources(),
    )
    .expect("in-memory session");
    let manager = SessionManager::in_memory(session);
    let factory = TestFactory::plain(&faux, &cwd);
    let mut runtime = start_runtime(store, factory, manager, &cwd).await;

    let error = runtime
        .import_from_jsonl(&source, None)
        .await
        .expect_err("in-memory import");
    assert_eq!(
        error.to_string(),
        "ENOENT: no such file or directory, mkdir ''",
        "upstream mkdir error text"
    );
    assert!(
        runtime.session().session_file().is_none(),
        "session unchanged"
    );
    runtime.dispose().await;
}

/// Upstream `SessionManager.open` fallback (agent-session-runtime
/// switchSession): a path that does not exist opens a new session at that
/// path; without a cwd override its cwd is the runtime's.
#[tokio::test(flavor = "current_thread")]
async fn switch_to_missing_path_opens_new_session_there() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path().join("work");
    std::fs::create_dir_all(&cwd).expect("cwd");
    let faux = provider();
    let store = SessionStore::new(cwd.join("agent"), sources());
    let manager = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    let factory = TestFactory::plain(&faux, &cwd);
    let mut runtime = start_runtime(store, factory, manager, &cwd).await;

    let missing = cwd.join("fresh.jsonl");
    runtime
        .switch_session(&missing, None)
        .await
        .expect("switch to missing path");
    assert_eq!(runtime.session().session_file().expect("new file"), missing);
    let expected_cwd = cwd.to_string_lossy().into_owned();
    runtime
        .session()
        .read_session(move |manager| {
            assert_eq!(
                manager.session().cwd(),
                expected_cwd.as_str(),
                "the new session inherits the runtime cwd"
            );
        })
        .await
        .expect("read header");
    runtime.dispose().await;
}

/// Upstream `start` with a persisted session whose stored cwd is gone
/// raises `MissingSessionCwdError` before the factory runs.
#[tokio::test(flavor = "current_thread")]
async fn start_with_missing_session_cwd_errors() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path().join("work");
    std::fs::create_dir_all(&cwd).expect("cwd");
    let gone = temp.path().join("gone");
    std::fs::create_dir_all(&gone).expect("gone dir");
    let faux = provider();
    let store = SessionStore::new(cwd.join("agent"), sources());
    let manager = store
        .create(&gone.to_string_lossy(), CreateOptions::default())
        .expect("session");
    let file = {
        let mut manager = manager;
        manager
            .append(ovo_session::NewEntry::Message(
                ovo_agent::AgentMessage::User(ovo_ai::types::message::UserMessage {
                    content: ovo_ai::types::content::TextOrBlocksWithImages::Text("hi".to_owned()),
                    timestamp: 0,
                }),
            ))
            .expect("append");
        manager.session_file().expect("file").to_path_buf()
    };
    std::fs::remove_dir_all(&gone).expect("remove gone");
    let manager = store.open(&file, OpenOptions::default()).expect("open");
    let factory = TestFactory::plain(&faux, &cwd);
    let error =
        AgentSessionRuntime::start(store, factory, SessionRequest::new(cwd.clone(), manager))
            .await
            .expect_err("missing cwd");
    let message = error.to_string();
    assert!(
        message.starts_with("Stored session working directory does not exist: "),
        "{message}"
    );
    assert!(message.contains("gone"), "{message}");
}

/// Port of `agent-session-runtime-diagnostics.test.ts` "returns each
/// diagnostic once, at startup and after replacements".
#[tokio::test(flavor = "current_thread")]
async fn unreported_diagnostics_are_returned_once() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path().join("work");
    std::fs::create_dir_all(&cwd).expect("cwd");
    let faux = provider();
    let settings_warning = Diagnostic::warning("settings warning");
    let extension_error = Diagnostic::error("extension failed");
    let store = SessionStore::new(cwd.join("agent"), sources());
    let session = ovo_session::Session::new(
        &cwd.to_string_lossy(),
        NewSessionOptions::default(),
        sources(),
    )
    .expect("in-memory session");
    let manager = SessionManager::in_memory(session);
    let factory = TestFactory::plain(&faux, &cwd);
    factory
        .diagnostics
        .lock()
        .expect("diagnostics")
        .clone_from(&vec![settings_warning.clone()]);
    let mut runtime = start_runtime(store, Arc::clone(&factory), manager, &cwd).await;

    assert_eq!(
        runtime.take_unreported_diagnostics(),
        vec![settings_warning.clone()]
    );
    assert_eq!(
        runtime.take_unreported_diagnostics(),
        Vec::new(),
        "diagnostics drained"
    );

    factory
        .diagnostics
        .lock()
        .expect("diagnostics")
        .clone_from(&vec![settings_warning.clone(), extension_error.clone()]);
    runtime.new_session(None).await.expect("new session");
    assert_eq!(
        runtime.take_unreported_diagnostics(),
        vec![extension_error.clone()],
        "only the unreported diagnostic comes back"
    );
    assert_eq!(
        runtime.take_unreported_diagnostics(),
        Vec::new(),
        "diagnostics drained"
    );

    runtime.new_session(None).await.expect("new session again");
    assert_eq!(
        runtime.take_unreported_diagnostics(),
        Vec::new(),
        "diagnostics drained"
    );
    runtime.dispose().await;
}

struct RebindProbe {
    seen: Arc<Mutex<Vec<usize>>>,
}

impl ovo_harness::RebindSession for RebindProbe {
    fn rebind<'a>(&'a mut self, runtime: &'a mut AgentSessionRuntime) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            self.seen
                .lock()
                .expect("seen")
                .push(Arc::as_ptr(runtime.session()) as usize);
        })
    }
}

#[tokio::test(flavor = "current_thread")]
async fn rebind_runs_once_after_a_successful_apply() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path().join("work");
    std::fs::create_dir_all(&cwd).expect("cwd");
    let faux = provider();
    let store = SessionStore::new(cwd.join("agent"), sources());
    let session = ovo_session::Session::new(
        &cwd.to_string_lossy(),
        NewSessionOptions::default(),
        sources(),
    )
    .expect("in-memory session");
    let manager = SessionManager::in_memory(session);
    let factory = TestFactory::plain(&faux, &cwd);
    let mut runtime = start_runtime(store, Arc::clone(&factory), manager, &cwd).await;
    let first = Arc::as_ptr(runtime.session()) as usize;
    let seen = Arc::new(Mutex::new(Vec::new()));
    runtime.set_rebind_session(RebindProbe {
        seen: Arc::clone(&seen),
    });

    runtime.new_session(None).await.expect("new session");

    let current = Arc::as_ptr(runtime.session()) as usize;
    assert_ne!(current, first);
    assert_eq!(seen.lock().expect("seen").as_slice(), [current]);
    runtime.dispose().await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancelled_rebind_keeps_next_registration() {
    struct FirstRebind {
        probe: RebindProbe,
        successor: Option<RebindProbe>,
        entered: Option<tokio::sync::oneshot::Sender<()>>,
    }

    impl ovo_harness::RebindSession for FirstRebind {
        fn rebind<'a>(&'a mut self, runtime: &'a mut AgentSessionRuntime) -> BoxFuture<'a, ()> {
            Box::pin(async move {
                self.probe.rebind(runtime).await;
                if let Some(next) = self.successor.take() {
                    runtime.set_rebind_session(next);
                }
                if let Some(entered) = self.entered.take() {
                    entered.send(()).expect("waiting for rebind");
                    std::future::pending::<()>().await;
                }
            })
        }
    }

    for (cancel, replace) in [(true, false), (true, true), (false, true)] {
        let temp = tempfile::tempdir().expect("tempdir");
        let cwd = temp.path();
        let faux = provider();
        let store = SessionStore::new(cwd.join("agent"), sources());
        let manager = store
            .create(&cwd.to_string_lossy(), CreateOptions::default())
            .expect("session");
        let mut runtime = start_runtime(store, TestFactory::plain(&faux, cwd), manager, cwd).await;
        let initial = Arc::clone(runtime.session());
        let original = Arc::new(Mutex::new(Vec::new()));
        let successor = Arc::new(Mutex::new(Vec::new()));
        let (entered, pending) = tokio::sync::oneshot::channel();
        runtime.set_rebind_session(FirstRebind {
            probe: RebindProbe {
                seen: Arc::clone(&original),
            },
            successor: replace.then(|| RebindProbe {
                seen: Arc::clone(&successor),
            }),
            entered: cancel.then_some(entered),
        });
        if cancel {
            tokio::select! {
                result = runtime.new_session(None) => panic!("rebind should be pending: {result:?}"),
                result = pending => result.expect("entered rebind"),
            }
        } else {
            runtime.new_session(None).await.expect("completed rebind");
        }
        assert!(!Arc::ptr_eq(&initial, runtime.session()));
        let applied = Arc::as_ptr(runtime.session()) as usize;
        assert_eq!(original.lock().expect("seen").as_slice(), [applied]);

        runtime.new_session(None).await.expect("next replacement");
        let later = Arc::as_ptr(runtime.session()) as usize;
        assert_ne!(later, applied);
        if replace {
            assert_eq!(original.lock().expect("seen").as_slice(), [applied]);
            assert_eq!(successor.lock().expect("seen").as_slice(), [later]);
        } else {
            assert_eq!(original.lock().expect("seen").as_slice(), [applied, later]);
        }
        runtime.dispose().await;
    }
}

/// parity: RUNTIME-STATS
/// `getSessionStats` without a model has no `contextUsage` (upstream
/// `agent-session-stats.test.ts`).
#[tokio::test(flavor = "current_thread")]
async fn stats_without_model_has_no_context_usage() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path().join("work");
    std::fs::create_dir_all(&cwd).expect("cwd");
    let faux = provider();
    let store = SessionStore::new(cwd.join("agent"), sources());
    let session = ovo_session::Session::new(
        &cwd.to_string_lossy(),
        NewSessionOptions::default(),
        sources(),
    )
    .expect("in-memory session");
    let manager = SessionManager::in_memory(session);
    let factory = TestFactory::plain(&faux, &cwd);
    // No provider registered on a fresh registry: the session has no model.
    factory.models.clear_providers();
    let runtime = start_runtime(store, factory, manager, &cwd).await;
    assert!(runtime.session().model().is_none());
    let stats = runtime
        .session()
        .session_stats()
        .await
        .expect("session read");
    assert!(
        stats.context_usage.is_none(),
        "no context usage without a model"
    );
    let json = serde_json::to_value(&stats).expect("stats json");
    assert!(
        !json
            .as_object()
            .expect("object")
            .contains_key("contextUsage"),
        "contextUsage key is absent without a model"
    );
    runtime.dispose().await;
}

#[tokio::test(start_paused = true)]
async fn execute_bash_runs_during_live_import() {
    use futures::FutureExt as _;
    use ovo_harness::{BashExecutionOptions, PromptError, PromptOptions, WriteError};
    use ovo_tools::{ExecError, ExecEvent, ExecExit, ExecRequest, ExecRun, Executor};

    struct EchoOk;

    impl Executor for EchoOk {
        fn open_stdio(
            &self,
            _: ExecRequest,
        ) -> BoxFuture<'static, Result<ovo_tools::StdioRun, ExecError>> {
            panic!("unexpected stdio launch")
        }

        fn exec(&self, request: ExecRequest) -> ExecRun {
            if request.signal.is_cancelled() {
                return Box::pin(futures::stream::once(async {
                    ExecEvent::Exit(Err(ExecError::Aborted))
                }));
            }
            Box::pin(futures::stream::iter([
                ExecEvent::Output("ok".into()),
                ExecEvent::Exit(Ok(ExecExit::new(Some(0)))),
            ]))
        }
    }

    struct LiveImportFactory {
        models: Arc<ovo_ai::models::Models>,
        package_dir: PathBuf,
        workers: Arc<dyn ovo_agent::Spawn>,
    }

    impl SessionFactory for LiveImportFactory {
        fn create(
            &self,
            request: SessionRequest,
        ) -> BoxFuture<'_, Result<CreatedSession, FactoryError>> {
            Box::pin(async move {
                let options = AgentSessionOptions::new(
                    request.cwd.clone(),
                    Arc::clone(&self.models),
                    SettingsManager::in_memory(Map::new()),
                    Arc::new(EchoOk),
                    Arc::clone(&self.workers),
                    Arc::new(SystemSources),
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

    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path().join("work");
    let target_cwd = temp.path().join("target");
    std::fs::create_dir_all(&cwd).expect("cwd");
    std::fs::create_dir_all(&target_cwd).expect("target cwd");
    let external = temp.path().join("external.jsonl");
    let seed_store = SessionStore::new(temp.path().join("seed"), sources());
    let seed = seed_store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("seed");
    std::fs::write(
        &external,
        seed.session().to_jsonl().expect("external jsonl"),
    )
    .expect("write external");

    let faux = provider();
    faux.set_responses(vec![text_message("done")]);
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    let workers = Arc::new(super::support::Workers::default());
    let store = SessionStore::new(cwd.join("agent"), sources());
    let manager = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("manager");
    let factory_workers = Arc::clone(&workers);
    let factory = Arc::new(LiveImportFactory {
        models,
        package_dir: cwd.clone(),
        workers: factory_workers,
    });
    let mut runtime =
        AgentSessionRuntime::start(store, factory, SessionRequest::new(cwd.clone(), manager))
            .await
            .expect("runtime start");
    runtime
        .switch_session(&external, Some(&cwd))
        .await
        .expect("switch to external");

    let session = Arc::clone(runtime.session());
    let post_run = workers.hold_after(1);
    let run = super::support::prompt_run(&session, "start".into(), Vec::new()).await;
    workers.join_driver().await;

    let mut import = Box::pin(runtime.import_from_jsonl(&external, Some(&target_cwd)));
    for _ in 0..4096 {
        assert!(
            import.as_mut().now_or_never().is_none(),
            "import finished before abort settled"
        );
        if matches!(
            session
                .prompt("blocked".into(), PromptOptions::default())
                .await,
            Err(PromptError::Persist(WriteError::Closed))
        ) {
            break;
        }
        super::support::step(&session).await;
    }
    assert!(
        matches!(
            session
                .prompt("blocked".into(), PromptOptions::default())
                .await,
            Err(PromptError::Persist(WriteError::Closed))
        ),
        "live import must enter Admission::Importing"
    );
    std::fs::remove_dir(&target_cwd).expect("remove target cwd");

    let bash = session
        .execute_bash("printf ok".into(), BashExecutionOptions::default())
        .await
        .expect("bash during import");
    assert!(!bash.cancelled, "live import must not cancel execute_bash");
    assert_eq!(bash.output, "ok");

    post_run.release();
    assert!(matches!(
        import.await,
        Err(RuntimeError::MissingSessionCwd(_))
    ));
    run.outcome().await.expect("settled");
    workers.join().await;
    assert!(matches!(session.take_history_failures(), (None, 0)));
    let recorded = session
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
                                message
                                    .get("output")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .to_owned(),
                                message.get("cancelled").and_then(Value::as_bool),
                            )
                        },
                    )
                })
                .collect::<Vec<_>>()
        })
        .await
        .expect("read session");
    assert_eq!(
        recorded,
        vec![("printf ok".to_owned(), "ok".to_owned(), Some(false))]
    );
    runtime.dispose().await;
}
