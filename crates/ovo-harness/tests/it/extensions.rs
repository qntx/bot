//! Extension lifecycle, gates, transforms, and context tests.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ovo_ai::provider::BoxFuture;
use ovo_ext::{
    BeforeForkDecision, CompactDecision, CompactOverride, Extension, ExtensionError, ExtensionKind,
    ForkGatePosition, Handler, ObserveItem, ObservedEvent, Registrar, ResourcesDiscoverReason,
    ResourcesDiscovery, Runner, RunnerBinding, SessionShutdownReason, SessionStartReason,
    SwitchReason, TransitionGate, TreeDecision,
};
use ovo_harness::{
    AgentSessionOptions, AgentSessionRuntime, ForkPosition, NavigateTreeOptions, SessionFactory,
    SessionRequest, TransitionOutcome,
};
use ovo_session::{CreateOptions, SessionStore, SystemSources};
use ovo_testkit::faux::FauxProvider;
use ovo_tools::LocalExecutor;
use tokio::time;

type RegisterFn = Arc<dyn Fn(&mut Registrar) -> Result<(), ExtensionError> + Send + Sync>;

struct LogFactory {
    id: &'static str,
    kind: ExtensionKind,
    build: RegisterFn,
}

impl Extension for LogFactory {
    fn id(&self) -> &str {
        self.id
    }

    fn kind(&self) -> ExtensionKind {
        self.kind
    }

    fn register<'a>(&'a self, r: &'a mut Registrar) -> BoxFuture<'a, Result<(), ExtensionError>> {
        let build = Arc::clone(&self.build);
        Box::pin(async move { build(r) })
    }
}

pub(super) fn ext(
    id: &'static str,
    build: impl Fn(&mut Registrar) -> Result<(), ExtensionError> + Send + Sync + 'static,
) -> Arc<dyn Extension> {
    Arc::new(LogFactory {
        id,
        kind: ExtensionKind::Linked,
        build: Arc::new(build),
    })
}

struct ExtSessionFactory {
    cwd: PathBuf,
    models: Arc<ovo_ai::models::Models>,
    model: Option<ovo_ai::types::model::Model>,
    spawner: Arc<dyn ovo_agent::Spawn>,
    runner: RunnerBinding,
    settings: serde_json::Map<String, serde_json::Value>,
}

impl SessionFactory for ExtSessionFactory {
    fn create(
        &self,
        request: SessionRequest,
    ) -> BoxFuture<'_, Result<ovo_harness::CreatedSession, ovo_harness::FactoryError>> {
        Box::pin(async move {
            let mut options = AgentSessionOptions::new(
                request.cwd,
                Arc::clone(&self.models),
                ovo_config::SettingsManager::in_memory(self.settings.clone()),
                Arc::new(LocalExecutor::new()),
                Arc::clone(&self.spawner),
                Arc::new(SystemSources),
                self.cwd.clone(),
            );
            options.home = options.cwd.join("home");
            options.model.clone_from(&self.model);
            options.extensions = self.runner.clone();
            let session = ovo_harness::AgentSession::new(options, request.manager).await?;
            Ok(ovo_harness::CreatedSession::new(session, Vec::new()))
        })
    }
}

async fn start_runtime(
    temp: &tempfile::TempDir,
    faux: &FauxProvider,
    runner: RunnerBinding,
) -> AgentSessionRuntime {
    start_runtime_with_settings(temp, faux, runner, serde_json::Map::new()).await
}

async fn start_runtime_with_settings(
    temp: &tempfile::TempDir,
    faux: &FauxProvider,
    runner: RunnerBinding,
    settings: serde_json::Map<String, serde_json::Value>,
) -> AgentSessionRuntime {
    start_persisted(ExtSessionFactory {
        cwd: temp.path().into(),
        models: super::models_with(faux),
        model: None,
        spawner: Arc::new(super::TokioSpawn),
        runner,
        settings,
    })
    .await
}

async fn start_persisted(factory: ExtSessionFactory) -> AgentSessionRuntime {
    let cwd = factory.cwd.clone();
    let store = SessionStore::new(cwd.join("agent"), super::sources());
    let manager = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    AgentSessionRuntime::start(store, Arc::new(factory), SessionRequest::new(cwd, manager))
        .await
        .expect("runtime start")
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_serial_shutdown() {
    serial_shutdown(false).await;
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_serial_reload() {
    serial_shutdown(true).await;
}

async fn serial_shutdown(reload: bool) {
    for listen in [false, true] {
        let temp = tempfile::tempdir().expect("temp");
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<BoxFuture<'static, ()>>();
        let driver = tokio::spawn(async move {
            while let Some(task) = rx.recv().await {
                task.await;
            }
        });
        let calls = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&calls);
        let runner = if listen {
            Runner::load(vec![ext("serial", move |r| {
                let log = Arc::clone(&log);
                r.on(Handler::SessionShutdown(Arc::new(move |event| {
                    log.lock().expect("shutdowns").push(event.reason);
                    Box::pin(std::future::ready(Ok(())))
                })));
                Ok(())
            })])
            .await
        } else {
            Runner::empty()
        };
        let runtime = start_persisted(ExtSessionFactory {
            cwd: temp.path().into(),
            models: super::models_with(&super::provider()),
            model: None,
            spawner: Arc::new(move |task| tx.send(task).expect("driver")),
            runner: runner.into(),
            settings: serde_json::Map::new(),
        })
        .await;
        let retained = Arc::clone(runtime.session());
        let limit = Duration::from_secs(3);
        if reload {
            time::timeout(limit, retained.reload())
                .await
                .expect("reload blocked its driver")
                .expect("reload");
        }
        time::timeout(limit, runtime.dispose())
            .await
            .expect("dispose blocked its driver");
        assert!(
            matches!(
                retained.session_name().await,
                Err(ovo_harness::WriteError::Closed)
            ),
            "writer still open"
        );
        let expected = match (listen, reload) {
            (false, _) => vec![],
            (true, false) => vec![SessionShutdownReason::Quit],
            (true, true) => vec![SessionShutdownReason::Reload, SessionShutdownReason::Quit],
        };
        assert_eq!(
            *calls.lock().expect("shutdowns"),
            expected,
            "shutdown order"
        );
        drop(retained);
        time::timeout(limit, driver)
            .await
            .expect("driver still live")
            .expect("driver joined");
    }
}

/// parity: EXT-EVENTS
#[test]
fn extension_plain_executor() {
    for tokio_start in [false, true] {
        replace_outside_tokio(tokio_start);
    }
}

fn replace_outside_tokio(tokio_start: bool) {
    use futures::executor::block_on;
    let temp = tempfile::tempdir().expect("temp");
    let cwd = temp.path();
    let store = SessionStore::new(cwd.join("agent"), super::sources());
    let session = ovo_session::Session::new(
        &cwd.to_string_lossy(),
        ovo_session::NewSessionOptions::default(),
        super::sources(),
    )
    .expect("in-memory session");
    let request = SessionRequest::new(cwd.into(), ovo_session::SessionManager::in_memory(session));
    let faux = super::provider();
    let factory = ExtSessionFactory {
        cwd: cwd.into(),
        models: super::models_with(&faux),
        model: Some(faux.get_model().clone()),
        spawner: Arc::new(|task: BoxFuture<'static, ()>| {
            std::thread::spawn(|| block_on(task));
        }),
        runner: Runner::empty().into(),
        settings: serde_json::Map::new(),
    };
    let start = AgentSessionRuntime::start(store, Arc::new(factory), request);
    let mut runtime = if tokio_start {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime")
            .block_on(start)
    } else {
        block_on(start)
    }
    .expect("startup");
    let old = Arc::clone(runtime.session());
    let previous = old.extensions();
    block_on(old.reload()).expect("plain reload");
    assert!(
        !Arc::ptr_eq(&previous, &old.extensions()),
        "reload kept old runner"
    );
    block_on(old.set_session_name("reloaded")).expect("admission after reload");
    assert_eq!(
        block_on(old.session_name()).expect("name").as_deref(),
        Some("reloaded"),
        "reload closed session"
    );
    block_on(runtime.new_session(None)).expect("plain replacement");
    assert_ne!(
        old.session_id(),
        runtime.session().session_id(),
        "replacement kept the old identity"
    );
    assert!(
        matches!(
            block_on(old.session_name()),
            Err(ovo_harness::WriteError::Closed)
        ),
        "replacement kept the old writer open"
    );
    block_on(runtime.dispose());
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_reload_then_replace() {
    let starts = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&starts);
    let runner = Runner::load(vec![ext("handled", move |r| {
        let log = Arc::clone(&log);
        r.on(Handler::SessionStart(Box::new(move |event, _| {
            log.lock().expect("log").push(event.reason);
            Box::pin(async { Ok(()) })
        })));
        r.on(Handler::Input(Box::new(|_| {
            Box::pin(async { Ok(ovo_ext::InputAction::Handled) })
        })));
        Ok(())
    })])
    .await;
    let temp = tempfile::tempdir().expect("temp");
    let faux = super::provider();
    faux.set_responses(vec![super::text_message("unexpected")]);
    let mut rt = start_runtime(&temp, &faux, runner.into()).await;
    rt.session().reload().await.expect("reload");
    let fresh = rt.session().extensions();
    rt.new_session(None).await.expect("replace");
    assert_eq!(
        *starts.lock().expect("log"),
        [
            SessionStartReason::Startup,
            SessionStartReason::Reload,
            SessionStartReason::New
        ]
    );
    assert!(Arc::ptr_eq(&fresh, &rt.session().extensions()));
    assert!(matches!(
        rt.session()
            .prompt("handled".into(), ovo_harness::PromptOptions::default())
            .await,
        Ok(ovo_harness::PromptOutcome::Handled)
    ));
    assert_eq!(faux.state.lock().expect("state").call_count, 0);
    rt.dispose().await;
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_lifecycle() {
    let log = Arc::new(Mutex::new(Vec::<String>::new()));
    let log_start = Arc::clone(&log);
    let log_disc = Arc::clone(&log);
    let log_stop = Arc::clone(&log);
    let runner = RunnerBinding::from(
        Runner::load(vec![ext("lifecycle", move |r| {
            let s = Arc::clone(&log_start);
            r.on(Handler::SessionStart(Box::new(move |ev, _| {
                s.lock()
                    .expect("log")
                    .push(format!("start:{:?}", ev.reason));
                Box::pin(async { Ok(()) })
            })));
            let d = Arc::clone(&log_disc);
            r.on(Handler::ResourcesDiscover(Box::new(move |ev| {
                d.lock()
                    .expect("log")
                    .push(format!("discover:{:?}", ev.reason));
                Box::pin(async { Ok(ResourcesDiscovery::default()) })
            })));
            let q = Arc::clone(&log_stop);
            r.on(Handler::SessionShutdown(Arc::new(move |ev| {
                q.lock()
                    .expect("log")
                    .push(format!("shutdown:{:?}", ev.reason));
                Box::pin(async { Ok(()) })
            })));
            Ok(())
        })])
        .await,
    );

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = super::provider();
    let mut runtime = start_runtime(&temp, &faux, runner).await;
    let runner = runtime.session().extensions();

    assert_eq!(
        *log.lock().expect("log"),
        vec!["start:Startup", "discover:Startup"]
    );

    // Observer capacity 0 clamps to 1; progress events coalesce; only the
    // lagging observer detaches with Lagged then EOF.
    let mut lagging = runner.observe(0);
    let mut healthy = runner.observe(16);

    runner.publish_observed(&ObservedEvent::MessageUpdate);
    runner.publish_observed(&ObservedEvent::MessageUpdate);
    // Coalesced progress kept lagging at capacity 1; next distinct event lags it.
    runner.publish_observed(&ObservedEvent::TurnStart);
    runner.publish_observed(&ObservedEvent::TurnEnd);

    assert_eq!(lagging.next().await, Some(ObserveItem::Lagged));
    assert_eq!(lagging.next().await, None);

    let mut seen_healthy = Vec::new();
    for _ in 0..3 {
        seen_healthy.push(healthy.next().await);
    }
    assert_eq!(
        seen_healthy,
        vec![
            Some(ObserveItem::Event(ObservedEvent::MessageUpdate)),
            Some(ObserveItem::Event(ObservedEvent::TurnStart)),
            Some(ObserveItem::Event(ObservedEvent::TurnEnd)),
        ]
    );

    log.lock().expect("log").clear();
    let outcome = runtime.new_session(None).await.expect("new session");
    assert_eq!(outcome, TransitionOutcome::Applied(()));
    assert_eq!(
        *log.lock().expect("log"),
        vec!["shutdown:New", "start:New", "discover:Startup"]
    );

    let target = temp.path().join("switch.jsonl");
    std::fs::write(&target, "").expect("empty target");
    log.lock().expect("log").clear();
    let switched = runtime
        .switch_session(&target, Some(temp.path()))
        .await
        .expect("switch");
    assert_eq!(switched, TransitionOutcome::Applied(()));
    assert_eq!(
        *log.lock().expect("log"),
        vec!["shutdown:Resume", "start:Resume", "discover:Startup"]
    );

    log.lock().expect("log").clear();
    runtime.session().reload().await.expect("reload");
    assert_eq!(
        *log.lock().expect("log"),
        vec!["shutdown:Reload", "start:Reload", "discover:Reload"]
    );

    log.lock().expect("log").clear();
    runtime.dispose().await;
    assert_eq!(*log.lock().expect("log"), vec!["shutdown:Quit"]);
    let _ = (
        SessionStartReason::Startup,
        SessionShutdownReason::Quit,
        ResourcesDiscoverReason::Startup,
    );
}

#[tokio::test]
async fn extension_gates() {
    let veto_switch = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let veto_fork = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let shutdowns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let starts = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let vs = Arc::clone(&veto_switch);
    let vf = Arc::clone(&veto_fork);
    let sd = Arc::clone(&shutdowns);
    let st = Arc::clone(&starts);
    let runner = RunnerBinding::from(
        Runner::load(vec![ext("gates", move |r| {
            let s = Arc::clone(&st);
            r.on(Handler::SessionStart(Box::new(move |_, _| {
                s.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Box::pin(async { Ok(()) })
            })));
            let q = Arc::clone(&sd);
            r.on(Handler::SessionShutdown(Arc::new(move |_| {
                q.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Box::pin(async { Ok(()) })
            })));
            let vs = Arc::clone(&vs);
            r.on(Handler::SessionBeforeSwitch(Box::new(move |ev| {
                let block = vs.load(std::sync::atomic::Ordering::SeqCst);
                let _ = ev.reason == SwitchReason::New || ev.reason == SwitchReason::Resume;
                Box::pin(async move {
                    Ok(if block {
                        TransitionGate::Cancel
                    } else {
                        TransitionGate::Allow
                    })
                })
            })));
            let vf = Arc::clone(&vf);
            r.on(Handler::SessionBeforeFork(Box::new(move |ev| {
                let block = vf.load(std::sync::atomic::Ordering::SeqCst);
                let _ =
                    ev.position == ForkGatePosition::At || ev.position == ForkGatePosition::Before;
                Box::pin(async move {
                    Ok(if block {
                        BeforeForkDecision::Cancel
                    } else {
                        BeforeForkDecision::Allow {
                            skip_conversation_restore: false,
                        }
                    })
                })
            })));
            r.on(Handler::SessionBeforeCompact(Box::new(move |ev| {
                let first_kept = ev.first_kept_entry_id.clone();
                let tokens_before = ev.tokens_before;
                Box::pin(async move {
                    Ok(CompactDecision::Replace(CompactOverride {
                        summary: "ext-summary".into(),
                        first_kept_entry_id: first_kept,
                        tokens_before,
                        details: None,
                    }))
                })
            })));
            r.on(Handler::SessionBeforeTree(Box::new(move |_| {
                Box::pin(async { Ok(TreeDecision::Cancel) })
            })));
            Ok(())
        })])
        .await,
    );

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = super::provider();
    faux.set_responses(vec![super::text_message("hello")]);
    let mut runtime = start_runtime(&temp, &faux, runner).await;
    let initial_id = runtime.session().session_id();

    let mut run = super::support::prompt_run(runtime.session(), "hi".into(), Vec::new()).await;
    super::collect(&mut run).await;
    let entry_id = super::support::entries_from(runtime.session(), 0)
        .await
        .iter()
        .find(|e| {
            e.get("message")
                .and_then(|m| m.get("role"))
                .and_then(|r| r.as_str())
                == Some("user")
        })
        .and_then(|e| e.get("id").and_then(|v| v.as_str()))
        .expect("user entry")
        .to_owned();

    // Vetoed switch, new_session, fork(Before), and clone_session emit zero shutdowns.
    let target = temp.path().join("other.jsonl");
    assert_eq!(
        runtime.new_session(None).await.expect("vetoed new"),
        TransitionOutcome::Cancelled
    );
    assert_eq!(
        runtime
            .switch_session(&target, Some(temp.path()))
            .await
            .expect("vetoed switch"),
        TransitionOutcome::Cancelled
    );
    assert_eq!(
        runtime
            .fork(&entry_id, ForkPosition::Before)
            .await
            .expect("vetoed fork"),
        TransitionOutcome::Cancelled
    );
    assert_eq!(
        runtime.clone_session().await.expect("vetoed clone"),
        TransitionOutcome::Cancelled
    );
    assert!(!target.exists());
    assert_eq!(runtime.session().session_id(), initial_id);
    assert_eq!(shutdowns.load(std::sync::atomic::Ordering::SeqCst), 0);

    // Vetoed navigate_tree leaves leaf unchanged.
    let nav = runtime
        .session()
        .navigate_tree(&entry_id, NavigateTreeOptions::default())
        .await
        .outcome()
        .await
        .expect("vetoed tree");
    assert!(nav.cancelled);

    // Accepted fork emits exactly one shutdown and one start.
    veto_fork.store(false, std::sync::atomic::Ordering::SeqCst);
    let forked = runtime
        .fork(&entry_id, ForkPosition::At)
        .await
        .expect("accepted fork");
    assert!(matches!(forked, TransitionOutcome::Applied(_)));
    assert_eq!(shutdowns.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(starts.load(std::sync::atomic::Ordering::SeqCst), 2);
    assert_ne!(runtime.session().session_id(), initial_id);

    runtime.dispose().await;
}

#[tokio::test(start_paused = true)]
async fn extension_gate_timeout_fails_closed() {
    let shutdowns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let sd = Arc::clone(&shutdowns);
    let runner = RunnerBinding::from(
        Runner::load(vec![ext("slow-gate", move |r| {
            let q = Arc::clone(&sd);
            r.on(Handler::SessionShutdown(Arc::new(move |_| {
                q.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Box::pin(async { Ok(()) })
            })));
            r.on(Handler::SessionBeforeSwitch(Box::new(|_| {
                Box::pin(async {
                    time::sleep(Duration::from_secs(60)).await;
                    Ok(TransitionGate::Allow)
                })
            })));
            Ok(())
        })])
        .await,
    );

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = super::provider();
    let mut runtime = start_runtime(&temp, &faux, runner).await;
    let err = runtime.new_session(None).await.expect_err("timed out");
    assert!(
        matches!(
            &err,
            ovo_harness::RuntimeError::Extension(ExtensionError::At { source, .. })
                if **source == ExtensionError::Timeout
        ),
        "unexpected error: {err:?}"
    );
    assert_eq!(shutdowns.load(std::sync::atomic::Ordering::SeqCst), 0);
    runtime.dispose().await;
}

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_transforms() {
    use ovo_ai::types::content::{TextContent, TextOrBlocksWithImages, UserContentBlock};
    use ovo_ai::types::message::UserMessage;
    use ovo_ext::{BashDecision, BeforeAgentStartResult, InputAction, PromptEdits};
    use ovo_harness::{PromptOutcome, SessionEvent};

    // 1. Handled input sends zero provider requests.
    let handled_runner = RunnerBinding::from(
        Runner::load(vec![ext("handle", |r| {
            r.on(Handler::Input(Box::new(|_| {
                Box::pin(async { Ok(InputAction::Handled) })
            })));
            Ok(())
        })])
        .await,
    );
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = super::provider();
    let rt = start_runtime(&temp, &faux, handled_runner).await;
    let out = rt
        .session()
        .prompt("skip me".into(), ovo_harness::PromptOptions::default())
        .await
        .expect("handled");
    assert!(matches!(out, PromptOutcome::Handled));
    assert_eq!(faux.state.lock().expect("state").call_count, 0);
    rt.dispose().await;

    // 2. Chained input transforms + PromptEdits.sections + same-role message_end edit.
    let seen_prompts = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen_assistant = Arc::new(Mutex::new(Vec::<String>::new()));
    let sp = Arc::clone(&seen_prompts);
    let sa = Arc::clone(&seen_assistant);
    let chain_runner = RunnerBinding::from(
        Runner::load(vec![
            ext("t1", |r| {
                r.on(Handler::Input(Box::new(|ev| {
                    Box::pin(async move {
                        Ok(InputAction::Transform {
                            text: format!("{}[1]", ev.text),
                            images: ev.images,
                        })
                    })
                })));
                r.on(Handler::BeforeAgentStart(Box::new(|_| {
                    Box::pin(async {
                        Ok(BeforeAgentStartResult {
                            edits: PromptEdits {
                                sections: vec![("custom_note".into(), "<note>hi</note>".into())],
                                ..PromptEdits::default()
                            },
                            messages: Vec::new(),
                            system_prompt: None,
                        })
                    })
                })));
                Ok(())
            }),
            ext("t2", move |r| {
                r.on(Handler::Input(Box::new(|ev| {
                    Box::pin(async move {
                        Ok(InputAction::Transform {
                            text: format!("{}[2]", ev.text),
                            images: ev.images,
                        })
                    })
                })));
                r.on(Handler::MessageEnd(Box::new(|msg| {
                    let mut next = msg.clone();
                    if let ovo_agent::AgentMessage::Assistant(ref mut a) = next {
                        a.content = vec![ovo_ai::types::content::AssistantContentBlock::Text(
                            TextContent {
                                text: "edited-reply".into(),
                                text_signature: None,
                            },
                        )];
                    }
                    Box::pin(async move { Ok(Some(next)) })
                })));
                let sp = Arc::clone(&sp);
                let sa = Arc::clone(&sa);
                r.on(Handler::Context(Box::new(move |msgs| {
                    let joined = msgs
                        .iter()
                        .map(ovo_agent::AgentMessage::role)
                        .collect::<Vec<_>>()
                        .join(",");
                    sp.lock().expect("seen").push(joined);
                    let mut assistant_texts = sa.lock().expect("seen assistant");
                    for msg in msgs {
                        if let ovo_agent::AgentMessage::Assistant(a) = msg {
                            assistant_texts.push(ovo_ai::text::content_text_blocks(&a.content, ""));
                        }
                    }
                    drop(assistant_texts);
                    Box::pin(async { Ok(None) })
                })));
                Ok(())
            }),
        ])
        .await,
    );
    let temp2 = tempfile::tempdir().expect("tempdir");
    let faux2 = super::provider();
    faux2.set_responses(vec![
        super::text_message("orig-1"),
        super::text_message("orig-2"),
    ]);
    let rt2 = start_runtime(&temp2, &faux2, chain_runner).await;
    let file = rt2.session().session_file().expect("file");
    let mut run = super::support::prompt_run(rt2.session(), "go".into(), Vec::new()).await;
    let events = super::collect(&mut run).await;
    assert!(
        rt2.session().system_prompt().contains("<note>hi</note>"),
        "missing section edit: {}",
        rt2.session().system_prompt()
    );
    let ended_assistant = events.iter().find_map(|e| match e {
        SessionEvent::MessageEnd {
            message: ovo_agent::AgentMessage::Assistant(a),
        } => Some(ovo_ai::text::content_text_blocks(&a.content, "")),
        _ => None,
    });
    assert_eq!(ended_assistant.as_deref(), Some("edited-reply"));
    let user_seen = events.iter().find_map(|e| match e {
        SessionEvent::MessageEnd {
            message: ovo_agent::AgentMessage::User(u),
        } => match &u.content {
            TextOrBlocksWithImages::Blocks(blocks) => blocks.iter().find_map(|b| match b {
                UserContentBlock::Text(t) => Some(t.text.clone()),
                _ => None,
            }),
            _ => None,
        },
        _ => None,
    });
    assert_eq!(user_seen.as_deref(), Some("go[1][2]"));

    // Next turn sees the edited assistant reply, never orig-1.
    let mut run_next = super::support::prompt_run(rt2.session(), "next".into(), Vec::new()).await;
    let _ = super::collect(&mut run_next).await;
    run_next.outcome().await.expect("second turn");
    let saw_assistant = seen_assistant.lock().expect("seen assistant").clone();
    assert!(
        saw_assistant.iter().any(|t| t == "edited-reply"),
        "next request missing edited reply: {saw_assistant:?}"
    );
    assert!(
        saw_assistant.iter().all(|t| t != "orig-1" && t != "orig-2"),
        "next request leaked unedited reply: {saw_assistant:?}"
    );
    rt2.dispose().await;

    // Reopen via SessionStore and inspect JSONL: persisted assistant text matches edited-reply.
    let reopened = SessionStore::new(temp2.path().join("agent"), Arc::new(SystemSources))
        .open(&file, ovo_session::OpenOptions::default())
        .expect("reopen session");
    let reopened_assistant: Vec<String> = reopened
        .session()
        .build_session_context()
        .messages
        .into_iter()
        .filter_map(|m| match m.to_agent_message().ok()? {
            ovo_agent::AgentMessage::Assistant(a) => {
                Some(ovo_ai::text::content_text_blocks(&a.content, ""))
            }
            _ => None,
        })
        .collect();
    assert_eq!(reopened_assistant, vec!["edited-reply", "edited-reply"]);
    let saved = std::fs::read_to_string(&file).expect("saved jsonl");
    assert!(
        saved.contains("edited-reply"),
        "missing edit in jsonl: {saved}"
    );
    assert!(
        !saved.contains("orig-1"),
        "stale original persisted: {saved}"
    );
    assert!(!seen_prompts.lock().expect("seen").is_empty());

    // 3. Role-changing message_end and transform_context are rejected.
    let bad_role = RunnerBinding::from(
        Runner::load(vec![ext("bad-role", |r| {
            r.on(Handler::MessageEnd(Box::new(|msg| {
                let flipped = if matches!(msg, ovo_agent::AgentMessage::Assistant(_)) {
                    Some(ovo_agent::AgentMessage::User(UserMessage {
                        content: TextOrBlocksWithImages::Text("flipped".into()),
                        timestamp: 0,
                    }))
                } else {
                    None
                };
                Box::pin(async move { Ok(flipped) })
            })));
            r.on(Handler::UserBash(Box::new(|_| {
                Box::pin(async { Ok(BashDecision::Continue) })
            })));
            Ok(())
        })])
        .await,
    );
    let temp3 = tempfile::tempdir().expect("tempdir");
    let faux3 = super::provider();
    faux3.set_responses(vec![super::text_message("will-flip")]);
    let rt3 = start_runtime(&temp3, &faux3, bad_role).await;
    let mut run3 = super::support::prompt_run(rt3.session(), "hi".into(), Vec::new()).await;
    let events3 = super::collect(&mut run3).await;
    let role_err3 = events3.iter().find_map(|e| match e {
        SessionEvent::MessageEnd {
            message: ovo_agent::AgentMessage::Assistant(a),
        } if a.stop_reason == ovo_ai::types::content::StopReason::Error => a.error_message.clone(),
        _ => None,
    });
    assert!(
        role_err3.as_deref().is_some_and(|m| m.contains("role")),
        "role flip must fail closed with error message, got: {role_err3:?}"
    );
    assert!(
        events3.iter().all(|e| match e {
            SessionEvent::MessageEnd {
                message: ovo_agent::AgentMessage::User(u),
            } => !format!("{u:?}").contains("flipped"),
            _ => true,
        }),
        "flipped user message must not be emitted"
    );
    rt3.dispose().await;

    let temp4 = tempfile::tempdir().expect("tempdir");
    let faux4 = super::provider();
    faux4.set_responses(vec![super::text_message("unreachable")]);
    let flip_model = super::models_with(&faux4)
        .get_model("faux", "faux-1")
        .expect("faux model");
    let bad_ctx_role = RunnerBinding::from(
        Runner::load(vec![ext("bad-ctx-role", move |r| {
            let m = flip_model.clone();
            r.on(Handler::Context(Box::new(move |msgs| {
                let flipped: Vec<ovo_agent::AgentMessage> = msgs
                    .iter()
                    .map(|_| {
                        ovo_agent::AgentMessage::Assistant(Box::new(
                            ovo_ai::types::message::AssistantMessage::empty(&m, 0),
                        ))
                    })
                    .collect();
                Box::pin(async move { Ok(Some(flipped)) })
            })));
            Ok(())
        })])
        .await,
    );
    let rt4 = start_runtime(&temp4, &faux4, bad_ctx_role).await;
    let mut run4 = super::support::prompt_run(rt4.session(), "hi".into(), Vec::new()).await;
    let events4 = super::collect(&mut run4).await;
    let role_err4 = events4.iter().find_map(|e| match e {
        SessionEvent::MessageEnd {
            message: ovo_agent::AgentMessage::Assistant(a),
        } if a.stop_reason == ovo_ai::types::content::StopReason::Error => a.error_message.clone(),
        _ => None,
    });
    assert!(
        role_err4.as_deref().is_some_and(|m| m.contains("role")),
        "context role flip must fail closed with error message, got: {role_err4:?}"
    );
    assert_eq!(faux4.state.lock().expect("state").call_count, 0);
    rt4.dispose().await;
}

async fn prompt_events(runtime: &AgentSessionRuntime) -> Vec<ovo_harness::SessionEvent> {
    let mut run = super::support::prompt_run(runtime.session(), "start".into(), Vec::new()).await;
    let events = super::collect(&mut run).await;
    run.outcome().await.expect("settle");
    events
}

fn capture_request(
    messages: Arc<Mutex<Vec<ovo_ai::types::message::Message>>>,
) -> ovo_testkit::faux::FauxResponseStep {
    use ovo_testkit::faux::{FauxResponseStep, faux_assistant_message, faux_text};
    FauxResponseStep::Factory(Box::new(move |context, _, _, _| {
        *messages.lock().expect("request") = context.messages().to_vec();
        Box::pin(async { Ok(faux_assistant_message(vec![faux_text("done")])) })
    }))
}

/// parity: EXT-COMPOSE
#[tokio::test(start_paused = true)]
async fn extension_local_failure() {
    use ovo_harness::SessionEvent;
    for role in [None, Some("assistant"), Some("user")] {
        let usage = Arc::new(Mutex::new(None));
        let original = Arc::clone(&usage);
        let runner = Runner::load(vec![ext("local", move |r| {
            let original = Arc::clone(&original);
            let first = std::sync::atomic::AtomicBool::new(true);
            r.on(Handler::MessageEnd(Box::new(move |message| {
                if let ovo_agent::AgentMessage::Assistant(a) = message {
                    *original.lock().expect("usage") = Some(a.usage);
                }
                let reject = Some(message.role()) == role
                    && first.swap(false, std::sync::atomic::Ordering::SeqCst);
                Box::pin(async move {
                    if reject {
                        Err(ExtensionError::Timeout)
                    } else {
                        Ok(None)
                    }
                })
            })));
            Ok(())
        })])
        .await;
        let temp = tempfile::tempdir().expect("temp");
        let faux = super::provider();
        faux.set_responses(vec![
            super::text_message("first"),
            super::text_message("second"),
        ]);
        let rt = start_runtime(&temp, &faux, runner.into()).await;
        let events = prompt_events(&rt).await;
        assert_eq!(
            faux.state.lock().expect("state").call_count,
            usize::from(role != Some("user")),
            "{role:?} sent another request"
        );
        assert!(
            !events.iter().any(|e| matches!(
                e,
                SessionEvent::AutoRetryStart { .. }
                    | SessionEvent::CompactionStart { .. }
                    | SessionEvent::AgentEnd {
                        will_retry: true,
                        ..
                    }
            )),
            "local error started recovery"
        );
        let assistant = events
            .iter()
            .find_map(|event| match event {
                SessionEvent::MessageEnd {
                    message: ovo_agent::AgentMessage::Assistant(a),
                } => Some(a),
                _ => None,
            })
            .expect("assistant end");
        if role.is_some() {
            assert!(
                assistant.error_classification.is_some()
                    && !ovo_ai::retry::is_retryable_assistant_error(assistant)
                    && !ovo_ai::overflow::is_context_overflow(assistant, None),
                "local failure lacked a terminal classification"
            );
        }
        let expected_text = if role.is_none() { "first" } else { "" };
        assert_eq!(
            ovo_ai::text::content_text_blocks(&assistant.content, ""),
            expected_text
        );
        if role == Some("user") {
            rt.dispose().await;
            continue;
        }
        let expected = usage.lock().expect("usage").expect("provider response");
        assert_eq!(expected.output, 2);
        assert_eq!(assistant.usage, expected, "message_end usage");
        let stats = rt.session().session_stats().await.expect("stats");
        assert_eq!(stats.tokens.output, expected.output);
        assert_eq!(stats.tokens.total, expected.total_tokens);
        assert_eq!(stats.cost.to_bits(), expected.cost.total.to_bits());
        let file = rt.session().session_file().expect("file");
        rt.dispose().await;
        let reopened = SessionStore::new(temp.path().join("agent"), super::sources())
            .open(&file, ovo_session::OpenOptions::default())
            .expect("reopen");
        let context = reopened.session().build_session_context();
        let stored = context
            .messages
            .last()
            .expect("stored assistant")
            .to_agent_message()
            .expect("message");
        let ovo_agent::AgentMessage::Assistant(stored) = stored else {
            panic!("missing stored assistant")
        };
        assert_eq!(stored.usage, expected, "persisted usage");
        assert_eq!(
            ovo_ai::text::content_text_blocks(&stored.content, ""),
            expected_text
        );
    }
}

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_queue_suffix() {
    use ovo_ai::types::content::TextOrBlocksWithImages;
    use ovo_harness::InputSource;
    for follow in [false, true] {
        let runner = Runner::load(vec![ext("reject-first", |r| {
            r.on(Handler::MessageEnd(Box::new(|message| {
                let reject = matches!(message,
                    ovo_agent::AgentMessage::User(user)
                    if matches!(&user.content, TextOrBlocksWithImages::Blocks(blocks)
                        if ovo_ai::text::content_text_blocks(blocks, "") == "A")
                );
                Box::pin(async move {
                    if reject {
                        Err(ExtensionError::Veto)
                    } else {
                        Ok(None)
                    }
                })
            })));
            Ok(())
        })])
        .await;
        let temp = tempfile::tempdir().expect("temp");
        let faux = super::provider();
        faux.set_responses(vec![
            super::text_message("first"),
            super::text_message("second"),
        ]);
        let rt = start_runtime(&temp, &faux, runner.into()).await;
        let s = rt.session();
        s.set_steering_mode(ovo_agent::QueueMode::All).expect("all");
        s.set_follow_up_mode(ovo_agent::QueueMode::All)
            .expect("all");
        for item in ["A", "B", "C"] {
            if follow {
                s.follow_up(item.into(), vec![], InputSource::Interactive)
                    .await
                    .expect("follow");
            } else {
                s.steer(item.into(), vec![], InputSource::Interactive)
                    .await
                    .expect("steer");
            }
        }
        super::support::prompt_to_end(s, "start").await;
        assert_eq!(s.pending_message_count(), 2, "unstarted suffix in mirror");
        let cleared = s.clear_queue().await;
        assert_eq!(
            if follow {
                cleared.follow_up
            } else {
                cleared.steering
            },
            ["B", "C"],
            "driver lost suffix"
        );
        assert_eq!(s.pending_message_count(), 0, "mirror still pending");
        rt.dispose().await;
    }
}

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_parallel_results() {
    use ovo_agent::AgentMessage;
    use ovo_harness::SessionEvent;
    let runner = Runner::load(vec![ext("reject-result", |r| {
        r.on(Handler::MessageEnd(Box::new(|message| {
            let reject =
                matches!(message, AgentMessage::ToolResult(result) if result.tool_call_id == "1-0");
            Box::pin(async move {
                if reject {
                    Err(ExtensionError::Failed)
                } else {
                    Ok(None)
                }
            })
        })));
        Ok(())
    })])
    .await;
    let temp = tempfile::tempdir().expect("temp");
    let faux = super::provider();
    faux.set_responses(vec![ovo_testkit::faux::FauxResponseStep::Message(
        Box::new(super::session_model::tools(1, 2)),
    )]);
    let rt = start_runtime(&temp, &faux, runner.into()).await;
    let file = rt.session().session_file().expect("file");
    let events = prompt_events(&rt).await;
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, SessionEvent::ToolExecutionEnd { .. }))
            .count(),
        2,
        "completed operations"
    );
    let ends: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            SessionEvent::MessageEnd {
                message: AgentMessage::ToolResult(r),
            } => Some(r.tool_call_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(ends, ["1-0", "1-1"], "completed results in source order");
    assert_eq!(
        faux.state.lock().expect("state").call_count,
        1,
        "continued after failure"
    );
    rt.dispose().await;
    let reopened = SessionStore::new(temp.path().join("agent"), Arc::new(SystemSources))
        .open(&file, ovo_session::OpenOptions::default())
        .expect("reopen");
    let context = reopened.session().build_session_context();
    let ids: Vec<_> = context
        .messages
        .iter()
        .filter_map(|m| m.as_map().get("toolCallId")?.as_str())
        .collect();
    assert_eq!(ids, ends, "lost persisted results");
}

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_normalized_delivery() {
    use ovo_ai::types::content::{ImageContent, TextOrBlocksWithImages, UserContentBlock};
    let runner = Runner::load(vec![ext("edit-text", |r| {
        r.on(Handler::MessageEnd(Box::new(|message| {
            let mut edited = message.clone();
            if let ovo_agent::AgentMessage::User(u) = &mut edited
                && let TextOrBlocksWithImages::Blocks(blocks) = &mut u.content
                && let Some(UserContentBlock::Text(t)) = blocks.first_mut()
            {
                t.text = t.text.replace("queued-image", "edited");
            }
            Box::pin(async move { Ok(Some(edited)) })
        })));
        Ok(())
    })])
    .await;
    let temp = tempfile::tempdir().expect("temp");
    let faux = super::provider();
    let request = Arc::new(Mutex::new(Vec::new()));
    faux.set_responses(vec![capture_request(Arc::clone(&request))]);
    let rt = start_runtime(&temp, &faux, runner.into()).await;
    let file = rt.session().session_file().expect("file");
    rt.session()
        .steer(
            "queued-image".into(),
            vec![ImageContent {
                mime_type: "image/png".into(),
                data: "AQ==".into(),
            }],
            ovo_harness::InputSource::Interactive,
        )
        .await
        .expect("steer");
    let events = prompt_events(&rt).await;
    rt.dispose().await;
    let history = std::fs::read_to_string(file).expect("history");
    for view in [
        format!("{events:?}"),
        history,
        format!("{:?}", request.lock().expect("request")),
    ] {
        assert!(
            view.contains("edited") && view.contains("Image omitted") && !view.contains("AQ=="),
            "finalized delivery must retain the omission and not the image"
        );
    }
}

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_context_roles() {
    use ovo_agent::AgentMessage;
    use ovo_ai::types::content::TextOrBlocksWithImages;
    use ovo_ai::types::message::UserMessage;
    let user = AgentMessage::User(UserMessage {
        content: TextOrBlocksWithImages::Text("input".into()),
        timestamp: 0,
    });
    let system = AgentMessage::System(ovo_ai::types::message::SystemMessage {
        content: ovo_ai::types::content::TextOrBlocks::Text("injected".into()),
        sections: None,
        tools_added: None,
        tools_removed: None,
        timestamp: 0,
    });
    let assistant = AgentMessage::Assistant(Box::new(super::session_model::tools(1, 1)));
    for replacement in [
        vec![system.clone(), user.clone()],
        vec![assistant.clone(), assistant.clone()],
        vec![assistant.clone()],
    ] {
        let seen = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = Arc::clone(&seen);
        let runner = Runner::load(vec![ext("context", move |r| {
            let next = replacement.clone();
            r.on(Handler::Context(Box::new(move |_| {
                Box::pin(std::future::ready(Ok(Some(next.clone()))))
            })));
            let flag = Arc::clone(&flag);
            r.on(Handler::Context(Box::new(move |_| {
                flag.store(true, std::sync::atomic::Ordering::SeqCst);
                Box::pin(async { Ok(None) })
            })));
            Ok(())
        })])
        .await;
        for input in [vec![user.clone()], vec![system.clone(), user.clone()]] {
            assert!(
                runner.transform_context(&input).await.is_err(),
                "accepted a forged role"
            );
            assert!(
                !seen.load(std::sync::atomic::Ordering::SeqCst),
                "exposed forged roles to the next handler"
            );
        }
    }
}

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_prompt_fold() {
    use ovo_ext::BeforeAgentStartResult;
    for full in [true, false] {
        let runner = Runner::load(vec![ext("compose", move |r| {
            r.on(Handler::BeforeAgentStart(Box::new(move |_| {
                Box::pin(async move {
                    let mut result = BeforeAgentStartResult::default();
                    if full {
                        result.system_prompt = Some("FIRST".into());
                    } else {
                        result.edits.sections.push(("note".into(), "FIRST".into()));
                    }
                    Ok(result)
                })
            })));
            r.on(Handler::BeforeAgentStart(Box::new(|event| {
                let prompt = format!("{} SECOND", event.system_prompt);
                Box::pin(async move {
                    Ok(BeforeAgentStartResult {
                        system_prompt: Some(prompt),
                        ..Default::default()
                    })
                })
            })));
            Ok(())
        })])
        .await;
        let temp = tempfile::tempdir().expect("temp");
        let faux = super::provider();
        let request = Arc::new(Mutex::new(Vec::new()));
        faux.set_responses(vec![capture_request(Arc::clone(&request))]);
        let rt = start_runtime(&temp, &faux, runner.into()).await;
        super::support::prompt_to_end(rt.session(), "start").await;
        let prompt =
            ovo_ai::transcript::get_current_system_prompt(&request.lock().expect("request"));
        assert!(
            prompt
                .find("FIRST")
                .zip(prompt.find("SECOND"))
                .is_some_and(|(a, b)| a < b),
            "outgoing prompt lost earlier edit (full={full})"
        );
        rt.dispose().await;
    }
}

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_invalid_draft() {
    use ovo_ext::{BeforeAgentStartResult, CustomMessageDraft};
    let runner = Runner::load(vec![ext("draft", |r| {
        r.on(Handler::BeforeAgentStart(Box::new(|_| {
            Box::pin(async {
                let details = (0..140).fold(serde_json::Value::Null, |v, _| {
                    serde_json::Value::Array(vec![v])
                });
                let draft = CustomMessageDraft {
                    custom_type: "note".into(),
                    content: "included".into(),
                    display: true,
                    details: Some(details),
                };
                Ok(BeforeAgentStartResult {
                    messages: vec![draft],
                    ..Default::default()
                })
            })
        })));
        Ok(())
    })])
    .await;
    let temp = tempfile::tempdir().expect("temp");
    let faux = super::provider();
    faux.set_responses(vec![super::text_message("unexpected")]);
    let rt = start_runtime(&temp, &faux, runner.into()).await;
    let (tx, rx) = tokio::sync::oneshot::channel();
    let mut opts = ovo_harness::PromptOptions::default();
    opts.on_started = Some(Box::pin(async move {
        tx.send(()).expect("receiver");
        Ok(())
    }));
    let result = rt.session().prompt("start".into(), opts).await;
    assert!(
        matches!(result, Err(ovo_harness::PromptError::Extension(_))),
        "invalid draft not rejected"
    );
    assert!(rx.await.is_err(), "acknowledged malformed contribution");
    assert_eq!(
        faux.state.lock().expect("state").call_count,
        0,
        "dispatched invalid prompt"
    );
    assert!(
        rt.session().messages().is_empty(),
        "invalid prompt entered history"
    );
    rt.dispose().await;
}

async fn summary_runtime(
    temp: &tempfile::TempDir,
    faux: &FauxProvider,
    runner: Runner,
    auto: bool,
) -> AgentSessionRuntime {
    let reserve = if auto { 128_000 } else { 127_000 };
    let settings = serde_json::json!({"compaction":{"reserveTokens":reserve,"keepRecentTokens":1}});
    faux.set_responses(vec![super::text_message("one"), super::text_message("two")]);
    let rt = start_runtime_with_settings(
        temp,
        faux,
        runner.into(),
        settings.as_object().expect("settings").clone(),
    )
    .await;
    super::support::prompt_to_end(rt.session(), "first").await;
    rt
}

async fn first_assistant(rt: &AgentSessionRuntime) -> String {
    rt.session()
        .read_session(|m| {
            m.session()
                .entries()
                .find(|entry| {
                    entry
                        .as_map()
                        .get("message")
                        .and_then(|v| v.get("role"))
                        .and_then(serde_json::Value::as_str)
                        == Some("assistant")
                })
                .and_then(ovo_session::Entry::id)
                .expect("assistant")
                .to_owned()
        })
        .await
        .expect("history")
}

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_compaction_cut() {
    for auto in [false, true] {
        let runner = Runner::load(vec![ext("bad-cut", |r| {
            r.on(Handler::SessionBeforeCompact(Box::new(|ev| {
                let tokens_before = ev.tokens_before;
                Box::pin(async move {
                    Ok(CompactDecision::Replace(CompactOverride {
                        summary: "invalid".into(),
                        first_kept_entry_id: "absent".into(),
                        tokens_before,
                        details: None,
                    }))
                })
            })));
            Ok(())
        })])
        .await;
        let temp = tempfile::tempdir().expect("temp");
        let faux = super::provider();
        let rt = summary_runtime(&temp, &faux, runner, auto).await;
        let events = prompt_events(&rt).await;
        let s = rt.session();
        let file = s.session_file().expect("file");
        if auto {
            assert!(
                events.iter().any(|e| matches!(
                    e,
                    ovo_harness::SessionEvent::CompactionEnd {
                        aborted: false,
                        result: None,
                        error_message: Some(_),
                        ..
                    }
                )),
                "bad auto cut did not fail"
            );
        } else {
            let before = s.messages();
            assert!(
                matches!(
                    s.compact(None).await.outcome().await,
                    Err(ovo_harness::CompactError::InvalidCut)
                ),
                "invalid cut committed"
            );
            assert_eq!(s.messages(), before, "cut changed context");
        }
        assert_eq!(
            faux.state.lock().expect("state").call_count,
            2,
            "generated summary"
        );
        rt.dispose().await;
        let reopened = SessionStore::new(temp.path().join("agent"), Arc::new(SystemSources))
            .open(&file, ovo_session::OpenOptions::default())
            .expect("reopen");
        assert!(
            !reopened
                .session()
                .entries()
                .any(|e| e.entry_type() == Some("compaction")),
            "bad checkpoint persisted"
        );
        assert_eq!(
            reopened
                .session()
                .build_session_context()
                .messages
                .iter()
                .filter(|m| m.role() == Some("assistant"))
                .count(),
            2,
            "cut hid a turn"
        );
    }
}

#[derive(Clone, Copy, Debug)]
enum GateFailure {
    Cancel,
    Failed,
    Timeout,
}

impl GateFailure {
    async fn decision<T>(self, cancel: T) -> Result<T, ExtensionError> {
        match self {
            Self::Cancel => Ok(cancel),
            Self::Failed => Err(ExtensionError::Failed),
            Self::Timeout => std::future::pending().await,
        }
    }
}

/// parity: EXT-COMPOSE
#[tokio::test(start_paused = true)]
async fn extension_summary_errors() {
    for mode in [
        GateFailure::Cancel,
        GateFailure::Failed,
        GateFailure::Timeout,
    ] {
        for auto in [false, true] {
            let runner = Runner::load(vec![ext("gate", move |r| {
                r.on(Handler::SessionBeforeTree(Box::new(move |_| {
                    Box::pin(mode.decision(TreeDecision::Cancel))
                })));
                r.on(Handler::SessionBeforeCompact(Box::new(move |_| {
                    Box::pin(mode.decision(CompactDecision::Cancel))
                })));
                Ok(())
            })])
            .await;
            let temp = tempfile::tempdir().expect("temp");
            let faux = super::provider();
            let rt = summary_runtime(&temp, &faux, runner, auto).await;
            let events = prompt_events(&rt).await;
            let s = rt.session();
            let veto = matches!(mode, GateFailure::Cancel);
            if auto {
                assert!(
                    events.iter().any(|e| matches!(e,
                        ovo_harness::SessionEvent::CompactionEnd {
                            aborted, result: None, error_message, ..
                        } if *aborted == veto && error_message.is_none() == veto
                    )),
                    "wrong auto diagnostic: {mode:?}"
                );
            } else {
                let before = s.messages();
                let target = first_assistant(&rt).await;
                let tree = s
                    .navigate_tree(&target, NavigateTreeOptions::default())
                    .await
                    .outcome()
                    .await;
                assert_eq!(tree.is_err(), !veto, "tree failed as veto: {mode:?}");
                match tree {
                    Ok(nav) => assert!(nav.cancelled, "veto ignored"),
                    Err(error) => assert!(matches!(
                        error,
                        ovo_harness::NavigateTreeError::Extension(_)
                    )),
                }
                let compact = s
                    .compact(None)
                    .await
                    .outcome()
                    .await
                    .expect_err("gate rejected");
                assert_eq!(
                    matches!(compact, ovo_harness::CompactError::Cancelled),
                    veto,
                    "compaction failed as veto: {mode:?}"
                );
                if !veto {
                    assert!(matches!(compact, ovo_harness::CompactError::Extension(_)));
                }
                assert_eq!(s.messages(), before, "gate mutated history");
            }
            assert_eq!(
                faux.state.lock().expect("state").call_count,
                2,
                "generated summary despite gate"
            );
            rt.dispose().await;
        }
    }
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_tree_leaf() {
    for label in [None, Some("branch")] {
        let runner = Runner::load(vec![ext("tree", move |r| {
            r.on(Handler::SessionBeforeTree(Box::new(move |_| {
                Box::pin(async move {
                    Ok(TreeDecision::Replace {
                        summary: ovo_ext::TreeSummaryOverride {
                            summary: "branch".into(),
                            details: None,
                        },
                        label: label.map(str::to_owned),
                    })
                })
            })));
            Ok(())
        })])
        .await;
        let temp = tempfile::tempdir().expect("temp");
        let faux = super::provider();
        let rt = summary_runtime(&temp, &faux, runner, false).await;
        super::support::prompt_to_end(rt.session(), "second").await;
        let target = first_assistant(&rt).await;
        let s = rt.session();
        let mut observer = s.extensions().observe(8);
        let mut options = NavigateTreeOptions::default();
        options.summarize = true;
        let result = s
            .navigate_tree(&target, options)
            .await
            .outcome()
            .await
            .expect("navigate");
        let leaf = s
            .read_session(|m| m.session().leaf_id().map(str::to_owned))
            .await
            .expect("leaf");
        let summary = result.summary_entry.expect("summary");
        assert_eq!(
            leaf.as_deref() == summary.get("id").and_then(serde_json::Value::as_str),
            label.is_none(),
            "unexpected writer leaf"
        );
        let published = time::timeout(Duration::from_secs(2), observer.next())
            .await
            .expect("observed");
        assert!(
            matches!(published, Some(ObserveItem::Event(ObservedEvent::SessionTree {
                new_leaf_id, from_extension: true, ..
            })) if new_leaf_id == leaf),
            "published anchor instead of committed leaf"
        );
        rt.dispose().await;
    }
}

#[derive(Default)]
struct Pause {
    entered: tokio::sync::Notify,
    release: tokio::sync::Notify,
}

impl Pause {
    async fn wait(&self) {
        self.entered.notify_one();
        self.release.notified().await;
    }
}

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_input_retirement() {
    use ovo_ext::{InputAction, InputSource};
    use ovo_harness::{PromptError, PromptOptions, PromptOutcome, WriteError};

    enum Input {
        Prompt,
        Steer,
        FollowUp,
    }
    for behavior in [Input::Prompt, Input::Steer, Input::FollowUp] {
        let pause = Arc::new(Pause::default());
        let gate = Arc::clone(&pause);
        let calls = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&calls);
        let runner = Runner::load(vec![ext("input", move |r| {
            let current = Arc::new(Mutex::new(String::new()));
            let id = Arc::clone(&current);
            r.on(Handler::SessionStart(Box::new(move |event, _| {
                *id.lock().expect("id") = event.header.id().to_owned();
                Box::pin(async { Ok(()) })
            })));
            let gate = Arc::clone(&gate);
            r.on(Handler::Input(Box::new(move |_| {
                let gate = Arc::clone(&gate);
                Box::pin(async move {
                    gate.wait().await;
                    Ok(InputAction::Continue)
                })
            })));
            let log = Arc::clone(&log);
            r.on(Handler::Input(Box::new(move |_| {
                log.lock()
                    .expect("log")
                    .push(current.lock().expect("id").clone());
                Box::pin(async { Ok(InputAction::Handled) })
            })));
            Ok(())
        })])
        .await;
        let temp = tempfile::tempdir().expect("temp");
        let faux = super::provider();
        let mut rt = start_runtime(&temp, &faux, runner.into()).await;
        let old = Arc::clone(rt.session());
        let input = async {
            match behavior {
                Input::Prompt => old
                    .prompt("old".into(), PromptOptions::default())
                    .await
                    .map(drop),
                Input::Steer => old
                    .steer("old".into(), vec![], InputSource::Rpc)
                    .await
                    .map(drop),
                Input::FollowUp => old
                    .follow_up("old".into(), vec![], InputSource::Rpc)
                    .await
                    .map(drop),
            }
        };
        tokio::pin!(input);
        tokio::select! {
            () = pause.entered.notified() => {},
            result = &mut input => panic!("premature input {result:?}"),
        }
        rt.new_session(None).await.expect("replace");
        pause.release.notify_one();
        let result = input.await;
        assert!(
            calls.lock().expect("log").is_empty(),
            "retired input reached the next listener: {result:?}"
        );
        assert!(matches!(
            result,
            Err(PromptError::Persist(WriteError::Closed))
        ));
        assert_eq!(old.pending_message_count(), 0);
        assert_eq!(rt.session().pending_message_count(), 0);
        pause.release.notify_one();
        assert!(matches!(
            rt.session()
                .prompt("new".into(), PromptOptions::default())
                .await,
            Ok(PromptOutcome::Handled)
        ));
        assert_eq!(*calls.lock().expect("log"), [rt.session().session_id()]);
        assert_eq!(faux.state.lock().expect("state").call_count, 0);
        rt.dispose().await;
    }
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_start_cancel() {
    use tokio_util::sync::CancellationToken;
    for discovery in [false, true] {
        let pause = Arc::new(Pause::default());
        let gate = Arc::clone(&pause);
        let stopped = CancellationToken::new();
        let done = stopped.clone();
        let quits = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&quits);
        let runner = Runner::load(vec![ext("startup", move |r| {
            let token = CancellationToken::new();
            let worker = token.clone();
            let done = done.clone();
            r.on(Handler::SessionStart(Box::new(move |_, _| {
                let worker = worker.clone();
                let done = done.clone();
                Box::pin(async move {
                    tokio::spawn(async move {
                        worker.cancelled().await;
                        done.cancel();
                    });
                    Ok(())
                })
            })));
            let gate = Arc::clone(&gate);
            if discovery {
                r.on(Handler::ResourcesDiscover(Box::new(move |_| {
                    let gate = Arc::clone(&gate);
                    Box::pin(async move {
                        gate.wait().await;
                        Ok(ResourcesDiscovery::default())
                    })
                })));
            } else {
                r.on(Handler::SessionStart(Box::new(move |_, _| {
                    let gate = Arc::clone(&gate);
                    Box::pin(async move {
                        gate.wait().await;
                        Ok(())
                    })
                })));
            }
            let log = Arc::clone(&log);
            r.on(Handler::SessionShutdown(Arc::new(move |event| {
                log.lock().expect("shutdown").push(event.reason);
                token.cancel();
                Box::pin(async { Ok(()) })
            })));
            Ok(())
        })])
        .await;
        let temp = tempfile::tempdir().expect("temp");
        let faux = super::provider();
        tokio::select! {
            () = pause.entered.notified() => {},
            _ = start_runtime(&temp, &faux, runner.into()) => panic!("premature handoff"),
        }
        pause.release.notify_one();
        time::timeout(Duration::from_secs(3), stopped.cancelled())
            .await
            .expect("startup leaked its worker");
        assert_eq!(
            *quits.lock().expect("shutdown"),
            [SessionShutdownReason::Quit]
        );
    }
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_fixed_discovery() {
    let temp = tempfile::tempdir().expect("temp");
    for (dir, name) in [
        ("prompts", "hello"),
        ("home/prompts", "personal"),
        (".ovo/prompts", "implicit"),
    ] {
        let root = temp.path().join(dir);
        std::fs::create_dir_all(&root).expect("prompts");
        std::fs::write(root.join(format!("{name}.md")), name).expect("template");
    }
    let runner = Runner::load(vec![ext("fixed", |r| {
        r.on(Handler::ResourcesDiscover(Box::new(|_| {
            Box::pin(async {
                Ok(ResourcesDiscovery {
                    prompt_paths: vec!["prompts".into(), "~/prompts".into()],
                    ..ResourcesDiscovery::default()
                })
            })
        })));
        Ok(())
    })])
    .await;
    let rt = start_runtime(&temp, &super::provider(), runner.into()).await;
    for reload in [false, true] {
        if reload {
            rt.session().reload().await.expect("reload");
        }
        let resources = rt.session().resources();
        assert_eq!(
            resources
                .templates
                .iter()
                .map(|t| t.content.as_str())
                .collect::<Vec<_>>(),
            ["hello", "personal"]
        );
    }
    rt.dispose().await;
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_reload_rename() {
    use futures::FutureExt as _;

    let pause = Arc::new(Pause::default());
    let gate = Arc::clone(&pause);
    let runner = Runner::load(vec![ext("rename", move |r| {
        let gate = Arc::clone(&gate);
        r.on(Handler::SessionShutdown(Arc::new(move |event| {
            let gate = Arc::clone(&gate);
            let reload = event.reason == SessionShutdownReason::Reload;
            Box::pin(async move {
                if reload {
                    gate.wait().await;
                }
                Ok(())
            })
        })));
        Ok(())
    })])
    .await;
    let temp = tempfile::tempdir().expect("temp");
    let rt = start_runtime(&temp, &super::provider(), runner.into()).await;
    let session = rt.session();
    let mut observer = session.extensions().observe(4);
    let release = super::session_model::hold_writer(session).await;
    assert!(
        session
            .set_session_name("committed")
            .now_or_never()
            .is_none()
    );
    assert!(
        matches!(
            session.reload().now_or_never(),
            Some(Err(ovo_harness::ReloadError::Streaming))
        ),
        "dropping the receipt released the generation before publication"
    );
    release.send(()).expect("release writer");
    assert_eq!(
        session.session_name().await.expect("read").as_deref(),
        Some("committed")
    );
    let mut reload = Box::pin(session.reload());
    tokio::select! {
        () = pause.entered.notified() => {},
        result = &mut reload => panic!("premature reload: {result:?}"),
    }
    for event in [
        ObservedEvent::SessionInfoChanged {
            name: Some("committed".into()),
        },
        ObservedEvent::SessionShutdown(SessionShutdownReason::Reload),
    ] {
        assert_eq!(
            observer.next().now_or_never(),
            Some(Some(ObserveItem::Event(event)))
        );
    }
    pause.release.notify_one();
    reload.await.expect("reload");
    assert_eq!(observer.next().now_or_never(), Some(None));
    rt.dispose().await;
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_shutdown_admission() {
    use futures::FutureExt as _;

    let pause = Arc::new(Pause::default());
    let gate = Arc::clone(&pause);
    let runner = Runner::load(vec![ext("shutdown", move |r| {
        let gate = Arc::clone(&gate);
        r.on(Handler::SessionShutdown(Arc::new(move |ev| {
            let gate = Arc::clone(&gate);
            let new = ev.reason == SessionShutdownReason::New;
            Box::pin(async move {
                if new {
                    gate.wait().await;
                }
                Ok(())
            })
        })));
        Ok(())
    })])
    .await;
    let temp = tempfile::tempdir().expect("temp");
    let faux = super::provider();
    faux.set_responses(vec![super::text_message("late")]);
    let mut rt = start_runtime(&temp, &faux, runner.into()).await;
    prompt_events(&rt).await;
    let calls_before_shutdown = faux.state.lock().expect("state").call_count;
    assert_eq!(calls_before_shutdown, 1);
    let old = Arc::clone(rt.session());
    let file = old.session_file().expect("persisted");
    let mut observer = old.extensions().observe(8);
    old.set_session_name("early")
        .await
        .expect("admitted rename");
    // Commit a second rename, but leave its receipt unpolled until after close.
    let release = super::session_model::hold_writer(&old).await;
    let mut pending = Box::pin(old.set_session_name("committed"));
    assert!(pending.as_mut().now_or_never().is_none());
    release.send(()).expect("release writer");
    assert_eq!(
        old.session_name().await.expect("read").as_deref(),
        Some("committed")
    );
    for name in ["early", "committed"] {
        assert_eq!(
            observer.next().now_or_never(),
            Some(Some(ObserveItem::Event(
                ObservedEvent::SessionInfoChanged {
                    name: Some(name.into()),
                }
            )))
        );
    }
    let history = std::fs::read(&file).expect("history");
    let probe = async {
        pause.entered.notified().await;
        let shell = old
            .execute_bash(
                "echo unexpected".into(),
                ovo_harness::BashExecutionOptions::default(),
            )
            .await;
        let prompt = old
            .prompt("late".into(), ovo_harness::PromptOptions::default())
            .await;
        let rename = old.set_session_name("late").await;
        pause.release.notify_one();
        assert!(
            matches!(rename, Err(ovo_harness::WriteError::Closed)),
            "late rename: {rename:?}"
        );
        assert!(prompt.is_err(), "prompt admitted during shutdown");
        assert!(
            matches!(
                shell,
                Err(ovo_tools::UserBashError::Exec(
                    ovo_tools::ExecError::Aborted
                ))
            ),
            "shell admitted during shutdown"
        );
    };
    let (result, ()) = time::timeout(Duration::from_secs(5), async {
        tokio::join!(rt.new_session(None), probe)
    })
    .await
    .expect("transition");
    assert_eq!(
        result.expect("replacement"),
        TransitionOutcome::Applied(()),
        "accepted transition"
    );
    pending.await.expect("committed before retirement");
    assert_eq!(std::fs::read(file).expect("reopen"), history);
    for event in [
        ObservedEvent::SessionShutdown(SessionShutdownReason::New),
        ObservedEvent::SessionStart(SessionStartReason::New),
        ObservedEvent::ResourcesDiscover(ResourcesDiscoverReason::Startup),
    ] {
        assert_eq!(
            observer.next().now_or_never(),
            Some(Some(ObserveItem::Event(event)))
        );
    }
    assert!(observer.next().now_or_never().is_none(), "late name event");
    assert_eq!(
        faux.state.lock().expect("state").call_count,
        calls_before_shutdown,
        "late provider call"
    );
    rt.dispose().await;
}

struct PendingRetire(Arc<Pause>);

impl ovo_harness::RebindSession for PendingRetire {
    fn retire(&mut self) -> BoxFuture<'static, ()> {
        let gate = Arc::clone(&self.0);
        Box::pin(async move { gate.wait().await })
    }

    fn rebind<'a>(&'a mut self, _: &'a mut AgentSessionRuntime) -> BoxFuture<'a, ()> {
        panic!("disposed replacement rebound")
    }
}

async fn pause_retirement(rt: &mut AgentSessionRuntime) {
    let retire = Arc::new(Pause::default());
    rt.set_rebind_session(PendingRetire(Arc::clone(&retire)));
    tokio::select! {
        () = retire.entered.notified() => {},
        result = rt.new_session(None) => panic!("premature transition: {result:?}"),
    }
}

async fn assert_retired(old: &ovo_harness::AgentSession, mut observer: ovo_ext::Observer) {
    use futures::FutureExt as _;
    assert!(
        matches!(
            old.set_session_name("late").await,
            Err(ovo_harness::WriteError::Closed)
        ),
        "retired session admitted rename"
    );
    assert_eq!(
        observer.next().now_or_never(),
        Some(Some(ObserveItem::Event(ObservedEvent::SessionShutdown(
            SessionShutdownReason::Quit
        )))),
        "retirement skipped Quit"
    );
    assert!(
        observer.next().now_or_never().is_none(),
        "duplicate shutdown"
    );
    assert!(
        matches!(
            old.session_name().await,
            Err(ovo_harness::WriteError::Closed)
        ),
        "retirement left the writer open"
    );
}

/// parity: EXT-EVENTS
#[test]
fn extension_dispose_lost_retirement() {
    let temp = tempfile::tempdir().expect("temp");
    let mut builder = tokio::runtime::Builder::new_current_thread();
    builder.enable_all();
    let startup = builder.build().expect("startup runtime");
    let (mut rt, _) = startup.block_on(tracked_runtime(&temp, Runner::empty()));
    let old = Arc::clone(rt.session());
    let observer = old.extensions().observe(2);
    startup.block_on(pause_retirement(&mut rt));
    drop(startup);
    builder.build().expect("disposal runtime").block_on(async {
        time::timeout(Duration::from_secs(3), rt.dispose())
            .await
            .expect("dispose stalled");
        assert_retired(&old, observer).await;
    });
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_dispose_retire() {
    for dispose in [true, false] {
        let temp = tempfile::tempdir().expect("temp");
        let (mut rt, workers) = tracked_runtime(&temp, Runner::empty()).await;
        let old = Arc::clone(rt.session());
        let observer = old.extensions().observe(8);
        pause_retirement(&mut rt).await;
        if dispose {
            time::timeout(Duration::from_secs(3), rt.dispose())
                .await
                .expect("dispose blocked on retire");
        } else {
            drop(rt);
        }
        time::timeout(Duration::from_secs(3), workers.join())
            .await
            .expect("retirement stalled");
        assert_retired(&old, observer).await;
    }
}

async fn tracked_runtime(
    temp: &tempfile::TempDir,
    runner: Runner,
) -> (AgentSessionRuntime, Arc<super::support::Workers>) {
    let workers = Arc::new(super::support::Workers::default());
    let rt = start_persisted(ExtSessionFactory {
        cwd: temp.path().into(),
        models: super::models_with(&super::provider()),
        model: None,
        spawner: workers.clone(),
        runner: runner.into(),
        settings: serde_json::Map::new(),
    })
    .await;
    (rt, workers)
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_dispose_admission() {
    use futures::FutureExt as _;
    let temp = tempfile::tempdir().expect("temp");
    let (rt, workers) = tracked_runtime(&temp, Runner::empty()).await;
    let session = Arc::clone(rt.session());
    let cleanup = workers.hold_after(0);
    assert!(rt.dispose().now_or_never().is_none());
    let result = session
        .steer("late".into(), vec![], ovo_ext::InputSource::Rpc)
        .await;
    cleanup.release();
    workers.join().await;
    assert!(
        matches!(
            result,
            Err(ovo_harness::PromptError::Persist(
                ovo_harness::WriteError::Closed
            ))
        ),
        "admitted after disposal: {result:?}"
    );
    assert!(matches!(
        session.session_name().await,
        Err(ovo_harness::WriteError::Closed)
    ));
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_dispose_cancel() {
    use futures::FutureExt as _;
    use tokio_util::sync::CancellationToken;

    for dispose in [true, false] {
        let pause = Arc::new(Pause::default());
        let gate = Arc::clone(&pause);
        let stopped = CancellationToken::new();
        let done = stopped.clone();
        let runner = Runner::load(vec![ext("dispose", move |r| {
            let token = CancellationToken::new();
            let worker = token.clone();
            let done = done.clone();
            r.on(Handler::SessionStart(Box::new(move |event, _| {
                if event.reason == SessionStartReason::New {
                    let worker = worker.clone();
                    let done = done.clone();
                    tokio::spawn(async move {
                        worker.cancelled().await;
                        done.cancel();
                    });
                }
                Box::pin(std::future::ready(Ok(())))
            })));
            let gate = Arc::clone(&gate);
            r.on(Handler::ResourcesDiscover(Box::new(move |_| {
                let gate = Arc::clone(&gate);
                Box::pin(async move {
                    gate.wait().await;
                    Ok(ResourcesDiscovery::default())
                })
            })));
            r.on(Handler::SessionShutdown(Arc::new(move |event| {
                if event.reason == SessionShutdownReason::Quit {
                    token.cancel();
                }
                Box::pin(std::future::ready(Ok(())))
            })));
            Ok(())
        })])
        .await;
        pause.release.notify_one();
        let temp = tempfile::tempdir().expect("temp");
        let (mut rt, workers) = tracked_runtime(&temp, runner).await;
        pause.entered.notified().await;
        let retire = Arc::new(Pause::default());
        rt.set_rebind_session(PendingRetire(Arc::clone(&retire)));
        retire.release.notify_one();
        tokio::select! {
            () = pause.entered.notified() => {},
            result = rt.new_session(None) => panic!("premature transition: {result:?}"),
        }
        let next = Arc::clone(rt.session());
        let mut observer = next.extensions().observe(4);
        let mut queued = Box::pin(next.steer("late".into(), vec![], ovo_ext::InputSource::Rpc));
        assert!(futures::poll!(&mut queued).is_pending());
        let cleanup = workers.hold_after(0);
        if dispose {
            assert!(rt.dispose().now_or_never().is_none());
        } else {
            drop(rt);
        }
        pause.release.notify_one();
        let result = time::timeout(Duration::from_secs(3), queued)
            .await
            .expect("publication stalled");
        cleanup.release();
        assert!(
            matches!(
                result,
                Err(ovo_harness::PromptError::Persist(
                    ovo_harness::WriteError::Closed
                ))
            ),
            "disposed input: {result:?}"
        );
        time::timeout(Duration::from_secs(3), stopped.cancelled())
            .await
            .expect("replacement worker leaked");
        time::timeout(Duration::from_secs(3), workers.join())
            .await
            .expect("cleanup stalled");
        assert!(matches!(
            next.session_name().await,
            Err(ovo_harness::WriteError::Closed)
        ));
        assert_eq!(
            observer.next().now_or_never(),
            Some(Some(ObserveItem::Event(ObservedEvent::SessionShutdown(
                SessionShutdownReason::Quit
            ))))
        );
        assert!(observer.next().now_or_never().is_none());
    }
}

struct PendingRebind(Arc<tokio::sync::Notify>);
impl ovo_harness::RebindSession for PendingRebind {
    fn rebind<'a>(&'a mut self, _: &'a mut AgentSessionRuntime) -> BoxFuture<'a, ()> {
        self.0.notify_one();
        Box::pin(std::future::pending())
    }
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_dispose_rebind() {
    use futures::FutureExt as _;
    let pause = Arc::new(Pause::default());
    let gate = Arc::clone(&pause);
    let runner = Runner::load(vec![ext("pause", move |r| {
        let gate = Arc::clone(&gate);
        r.on(Handler::ResourcesDiscover(Box::new(move |_| {
            let gate = Arc::clone(&gate);
            Box::pin(async move {
                gate.wait().await;
                Ok(ResourcesDiscovery::default())
            })
        })));
        Ok(())
    })])
    .await;
    pause.release.notify_one();
    let temp = tempfile::tempdir().expect("temp");
    let mut rt = start_runtime(&temp, &super::provider(), runner.into()).await;
    pause.entered.notified().await;
    let rebind = Arc::new(tokio::sync::Notify::new());
    rt.set_rebind_session(PendingRebind(Arc::clone(&rebind)));
    tokio::select! {
        () = pause.entered.notified() => {},
        result = rt.new_session(None) => panic!("premature transition: {result:?}"),
    }
    let replacement = Arc::clone(rt.session());
    let mut observer = replacement.extensions().observe(2);
    pause.release.notify_one();
    time::timeout(Duration::from_secs(3), rt.dispose())
        .await
        .expect("dispose blocked on rebind");
    assert!(rebind.notified().now_or_never().is_none());
    assert_eq!(
        observer.next().now_or_never(),
        Some(Some(ObserveItem::Event(ObservedEvent::SessionShutdown(
            SessionShutdownReason::Quit
        ))))
    );
    assert!(matches!(
        replacement.session_name().await,
        Err(ovo_harness::WriteError::Closed)
    ));
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_rebind_ready() {
    use futures::FutureExt as _;
    let temp = tempfile::tempdir().expect("temp");
    let faux = super::provider();
    let mut rt = start_runtime(&temp, &faux, Runner::empty().into()).await;
    let runner = rt.session().extensions();
    let signal = Arc::new(tokio::sync::Notify::new());
    rt.set_rebind_session(PendingRebind(Arc::clone(&signal)));
    let mut observer = runner.observe(8);
    tokio::select! { ()=signal.notified()=>{},result=rt.new_session(None)=>panic!("premature transition {result:?}") }
    for event in [
        ObservedEvent::SessionShutdown(SessionShutdownReason::New),
        ObservedEvent::SessionStart(SessionStartReason::New),
        ObservedEvent::ResourcesDiscover(ResourcesDiscoverReason::Startup),
    ] {
        assert_eq!(
            observer.next().now_or_never(),
            Some(Some(ObserveItem::Event(event))),
            "replacement exposed before initialization"
        );
    }
    time::timeout(Duration::from_secs(3), rt.dispose())
        .await
        .expect("dispose retried rebind");
    assert!(signal.notified().now_or_never().is_none());
    assert_eq!(
        observer.next().now_or_never(),
        Some(Some(ObserveItem::Event(ObservedEvent::SessionShutdown(
            SessionShutdownReason::Quit
        ))))
    );
}

struct FakeOps;

impl ovo_ext::BashOperations for FakeOps {
    fn exec(
        &self,
        _dispatch: ovo_ext::ShellDispatch,
    ) -> BoxFuture<'_, Result<ovo_ext::ShellOutput, ExtensionError>> {
        Box::pin(async {
            Ok(ovo_ext::ShellOutput {
                output: "custom-ops-output".into(),
                exit_code: Some(0),
                cancelled: false,
                truncated: false,
            })
        })
    }
}

#[tokio::test]
async fn extension_gate_composition() {
    use ovo_ext::{BashDecision, ShellOutput};
    use ovo_harness::BashExecutionOptions;

    let temp = tempfile::tempdir().expect("tempdir");
    let sentinel = temp.path().join("should-not-exist");
    let reject_runner = RunnerBinding::from(
        Runner::load(vec![ext("reject-bash", |r| {
            r.on(Handler::UserBash(Box::new(|_| {
                Box::pin(async { Err(ExtensionError::Veto) })
            })));
            Ok(())
        })])
        .await,
    );
    let faux = super::provider();
    let rt = start_runtime(&temp, &faux, reject_runner).await;
    let res = rt
        .session()
        .execute_bash(
            format!("touch {}", sentinel.display()),
            BashExecutionOptions::default(),
        )
        .await;
    assert!(res.is_err(), "rejected user_bash must fail");
    assert!(!sentinel.exists(), "rejected user_bash spawned a process");
    rt.dispose().await;

    // Custom BashOperations overrides local spawning.
    let ops_runner = RunnerBinding::from(
        Runner::load(vec![ext("ops-bash", |r| {
            r.on(Handler::UserBash(Box::new(|_| {
                Box::pin(async { Ok(BashDecision::Operations(Arc::new(FakeOps))) })
            })));
            Ok(())
        })])
        .await,
    );
    let rt2 = start_runtime(&temp, &faux, ops_runner).await;
    let res2 = rt2
        .session()
        .execute_bash(
            format!("touch {}", sentinel.display()),
            BashExecutionOptions::default(),
        )
        .await
        .expect("custom ops");
    assert_eq!(res2.output, "custom-ops-output");
    assert!(!sentinel.exists(), "custom ops must not spawn local bash");
    rt2.dispose().await;

    // Direct ShellOutput result skips spawning.
    let result_runner = RunnerBinding::from(
        Runner::load(vec![ext("res-bash", |r| {
            r.on(Handler::UserBash(Box::new(|_| {
                Box::pin(async {
                    Ok(BashDecision::Result(ShellOutput {
                        output: "direct-result".into(),
                        exit_code: Some(0),
                        cancelled: false,
                        truncated: false,
                    }))
                })
            })));
            Ok(())
        })])
        .await,
    );
    let rt3 = start_runtime(&temp, &faux, result_runner).await;
    let res3 = rt3
        .session()
        .execute_bash("ignored".into(), BashExecutionOptions::default())
        .await
        .expect("direct result");
    assert_eq!(res3.output, "direct-result");
    rt3.dispose().await;

    // Replacement compaction summary suppresses provider LLM generation.
    let compact_runner = RunnerBinding::from(
        Runner::load(vec![ext("replace-summary", |r| {
            r.on(Handler::SessionBeforeCompact(Box::new(|ev| {
                let first_kept = ev.first_kept_entry_id.clone();
                let tokens_before = ev.tokens_before;
                Box::pin(async move {
                    Ok(CompactDecision::Replace(CompactOverride {
                        summary: "ext-replacement-summary".into(),
                        first_kept_entry_id: first_kept,
                        tokens_before,
                        details: None,
                    }))
                })
            })));
            Ok(())
        })])
        .await,
    );
    let temp_c = tempfile::tempdir().expect("tempdir");
    let faux_c = super::provider();
    faux_c.set_responses(vec![
        super::text_message("turn-1"),
        super::text_message("turn-2"),
    ]);
    let compact_settings =
        serde_json::json!({"compaction": {"reserveTokens": 127_000, "keepRecentTokens": 1}})
            .as_object()
            .cloned()
            .expect("settings object");
    let rt_c =
        start_runtime_with_settings(&temp_c, &faux_c, compact_runner, compact_settings).await;
    let mut r1 = super::support::prompt_run(rt_c.session(), "first".into(), Vec::new()).await;
    let _ = super::collect(&mut r1).await;
    r1.outcome().await.expect("turn 1");
    let mut r2 = super::support::prompt_run(rt_c.session(), "second".into(), Vec::new()).await;
    let _ = super::collect(&mut r2).await;
    r2.outcome().await.expect("turn 2");
    let before_compact_calls = faux_c.state.lock().expect("state").call_count;
    let compacted = rt_c
        .session()
        .compact(None)
        .await
        .outcome()
        .await
        .expect("replacement compaction");
    assert_eq!(compacted.summary, "ext-replacement-summary");
    assert_eq!(
        faux_c.state.lock().expect("state").call_count,
        before_compact_calls,
        "replacement summary must suppress LLM generation"
    );
    rt_c.dispose().await;
}

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_bash_cancellation_before_worker_poll() {
    check_bash_cancellation(Runner::empty().into(), None).await;
}

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_bash_cancellation_during_user_bash() {
    let entered = Arc::new(tokio::sync::Notify::new());
    let signal = Arc::clone(&entered);
    let runner = Runner::load(vec![ext("pending-bash", move |r| {
        let signal = Arc::clone(&signal);
        r.on(Handler::UserBash(Box::new(move |_| {
            signal.notify_one();
            Box::pin(std::future::pending())
        })));
        Ok(())
    })])
    .await;
    check_bash_cancellation(runner.into(), Some(&entered)).await;
}

async fn check_bash_cancellation(runner: RunnerBinding, entered: Option<&tokio::sync::Notify>) {
    use futures::FutureExt as _;

    for close in [false, true] {
        let temp = tempfile::tempdir().expect("tempdir");
        let faux = super::provider();
        faux.set_responses(vec![super::text_message("done")]);
        let rt = start_runtime(&temp, &faux, runner.clone()).await;
        let session = rt.session();
        super::support::prompt_to_end(session, "start").await;
        let file = session.session_file().expect("session file");
        let mut shell = Box::pin(session.execute_bash(
            "echo unexpected".into(),
            ovo_harness::BashExecutionOptions::default(),
        ));
        assert!(
            shell.as_mut().now_or_never().is_none(),
            "first poll must queue the worker without running it"
        );
        assert!(session.is_bash_running(), "shell was not admitted");
        if let Some(entered) = entered {
            time::timeout(Duration::from_secs(5), entered.notified())
                .await
                .expect("user_bash entry");
        }
        let result = time::timeout(Duration::from_secs(5), async {
            if close {
                session.close().await;
            } else {
                session.abort_bash();
            }
            shell.await
        })
        .await
        .expect("cancellation must not wait for the handler deadline")
        .expect("an admitted command returns a cancellation result");
        assert!(
            result.cancelled && !result.truncated,
            "expected cancellation without truncation"
        );
        assert!(
            result.output.is_empty() && result.exit_code.is_none(),
            "no command should have run"
        );
        assert!(
            !session.is_bash_running(),
            "cancelled shell still registered"
        );
        rt.dispose().await;

        let reopened = SessionStore::new(temp.path().join("agent"), Arc::new(SystemSources))
            .open(&file, ovo_session::OpenOptions::default())
            .expect("reopen session");
        let context = reopened.session().build_session_context();
        let mut records = context
            .messages
            .iter()
            .filter(|m| m.role() == Some("bashExecution"));
        let record = records.next().expect("persisted shell result").as_map();
        assert_eq!(
            record.get("command"),
            Some(&serde_json::json!("echo unexpected")),
            "history must preserve the admitted command"
        );
        assert_eq!(
            record.get("cancelled"),
            Some(&serde_json::json!(true)),
            "history lost cancellation"
        );
        assert!(records.next().is_none(), "duplicate shell record");
    }
}

struct PendingOps {
    seen_cmd: Arc<Mutex<Option<String>>>,
    entered: Arc<tokio::sync::Notify>,
}

impl ovo_ext::BashOperations for PendingOps {
    fn exec(
        &self,
        dispatch: ovo_ext::ShellDispatch,
    ) -> BoxFuture<'_, Result<ovo_ext::ShellOutput, ExtensionError>> {
        *self.seen_cmd.lock().expect("cmd") = Some(dispatch.command);
        self.entered.notify_one();
        Box::pin(async { std::future::pending().await })
    }
}

#[tokio::test]
async fn extension_audit_regressions() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use ovo_ext::{
        BashDecision, BeforeAgentStartResult, PromptEdits, SessionBeforeSwitchEvent,
        SessionShutdownEvent,
    };
    use ovo_harness::{BashExecutionOptions, PromptOptions, SessionEvent};

    // Finding 1: reload clears stale discovered paths and fixed loader never duplicates.
    let temp1 = tempfile::tempdir().expect("tempdir");
    let skill_dir = temp1.path().join("ext-skill");
    std::fs::create_dir_all(&skill_dir).expect("skill dir");
    std::fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: ephemeral-skill\ndescription: Temp\n---\nBody.\n",
    )
    .expect("skill file");
    let emit_skill = Arc::new(AtomicBool::new(true));
    let es = Arc::clone(&emit_skill);
    let sd_path = skill_dir.to_string_lossy().into_owned();
    let r1 = RunnerBinding::from(
        Runner::load(vec![ext("ephemeral", move |r| {
            let es = Arc::clone(&es);
            let sd_path = sd_path.clone();
            r.on(Handler::ResourcesDiscover(Box::new(move |_| {
                let send = es.load(Ordering::SeqCst);
                let sd_path = sd_path.clone();
                Box::pin(async move {
                    Ok(ResourcesDiscovery {
                        skill_paths: if send { vec![sd_path] } else { Vec::new() },
                        prompt_paths: Vec::new(),
                    })
                })
            })));
            Ok(())
        })])
        .await,
    );
    let faux1 = super::provider();
    let rt1 = start_runtime(&temp1, &faux1, r1).await;
    assert!(rt1.session().system_prompt().contains("ephemeral-skill"));
    emit_skill.store(false, Ordering::SeqCst);
    rt1.session().reload().await.expect("reload");
    assert!(
        rt1.session()
            .resources()
            .skills
            .iter()
            .all(|s| s.name != "ephemeral-skill"),
        "stale skill survived reload"
    );
    assert!(!rt1.session().system_prompt().contains("ephemeral-skill"));
    rt1.dispose().await;

    // Finding 2: AgentSettled is observed; new_session carries target_session_file.
    let shutdown_targets = Arc::new(Mutex::new(Vec::<Option<PathBuf>>::new()));
    let st = Arc::clone(&shutdown_targets);
    let switch_targets = Arc::new(Mutex::new(Vec::<Option<PathBuf>>::new()));
    let swt = Arc::clone(&switch_targets);
    let r2 = RunnerBinding::from(
        Runner::load(vec![ext("obs-target", move |r| {
            let st = Arc::clone(&st);
            r.on(Handler::SessionShutdown(Arc::new(
                move |ev: &SessionShutdownEvent| {
                    st.lock()
                        .expect("targets")
                        .push(ev.target_session_file.clone());
                    Box::pin(async { Ok(()) })
                },
            )));
            let swt = Arc::clone(&swt);
            r.on(Handler::SessionBeforeSwitch(Box::new(
                move |ev: &SessionBeforeSwitchEvent| {
                    swt.lock()
                        .expect("switch targets")
                        .push(ev.target_session_file.clone());
                    Box::pin(async { Ok(TransitionGate::Allow) })
                },
            )));
            Ok(())
        })])
        .await,
    );
    let mut obs = r2.current().observe(64);
    let temp2 = tempfile::tempdir().expect("tempdir");
    let faux2 = super::provider();
    faux2.set_responses(vec![super::text_message("ok")]);
    let mut rt2 = start_runtime(&temp2, &faux2, r2).await;
    let mut run2 = super::support::prompt_run(rt2.session(), "hi".into(), Vec::new()).await;
    let _ = super::collect(&mut run2).await;
    run2.outcome().await.expect("run2");
    let mut saw_settled = false;
    while let Ok(Some(item)) = time::timeout(Duration::from_millis(20), obs.next()).await {
        if matches!(item, ObserveItem::Event(ObservedEvent::AgentSettled { .. })) {
            saw_settled = true;
        }
    }
    assert!(saw_settled, "ObservedEvent::AgentSettled was never emitted");
    assert_eq!(
        rt2.new_session(None).await.expect("new"),
        TransitionOutcome::Applied(())
    );
    let new_file = rt2.session().session_file().expect("new session file");
    assert_eq!(
        shutdown_targets.lock().expect("targets").as_slice(),
        &[Some(new_file)]
    );
    rt2.dispose().await;

    // Finding 6: before_agent_start edits do not accumulate across runs; veto runs before on_started.
    let turn_idx = Arc::new(AtomicUsize::new(0));
    let ti = Arc::clone(&turn_idx);
    let r6 = RunnerBinding::from(
        Runner::load(vec![ext("per-run-prompt", move |r| {
            let ti = Arc::clone(&ti);
            r.on(Handler::BeforeAgentStart(Box::new(move |_| {
                let n = ti.fetch_add(1, Ordering::SeqCst);
                let res = match n {
                    0 | 1 | 3 => Ok(BeforeAgentStartResult {
                        edits: PromptEdits {
                            append_system_prompt: Some("ONCE_RULE".into()),
                            ..PromptEdits::default()
                        },
                        messages: Vec::new(),
                        system_prompt: None,
                    }),
                    2 => Ok(BeforeAgentStartResult {
                        edits: PromptEdits::default(),
                        messages: Vec::new(),
                        system_prompt: Some("FULL_OVERRIDE".into()),
                    }),
                    _ => Err(ExtensionError::Veto),
                };
                Box::pin(async move { res })
            })));
            Ok(())
        })])
        .await,
    );
    let temp6 = tempfile::tempdir().expect("tempdir");
    let faux6 = super::provider();
    let request = Arc::new(Mutex::new(Vec::new()));
    faux6.set_responses(vec![
        super::text_message("a1"),
        capture_request(Arc::clone(&request)),
        capture_request(Arc::clone(&request)),
        capture_request(Arc::clone(&request)),
    ]);
    let rt6 = start_runtime(&temp6, &faux6, r6).await;
    let mut p1 = super::support::prompt_run(rt6.session(), "1".into(), Vec::new()).await;
    let _ = super::collect(&mut p1).await;
    assert_eq!(
        rt6.session().system_prompt().matches("ONCE_RULE").count(),
        1
    );
    let mut p2 = super::support::prompt_run(rt6.session(), "2".into(), Vec::new()).await;
    let _ = super::collect(&mut p2).await;
    assert_eq!(
        rt6.session().system_prompt().matches("ONCE_RULE").count(),
        1,
        "append_system_prompt leaked across runs: {}",
        rt6.session().system_prompt()
    );
    let wire_prompt =
        || ovo_ai::transcript::get_current_system_prompt(&request.lock().expect("request"));
    let normal = rt6.session().system_prompt();
    assert_eq!(wire_prompt(), normal);
    let mut p3 = super::support::prompt_run(rt6.session(), "3".into(), Vec::new()).await;
    let _ = super::collect(&mut p3).await;
    assert_eq!(rt6.session().system_prompt(), "FULL_OVERRIDE");
    assert_eq!(wire_prompt(), "FULL_OVERRIDE");
    prompt_events(&rt6).await;
    assert_eq!(rt6.session().system_prompt(), normal);
    assert_eq!(wire_prompt(), normal);
    let on_started_called = Arc::new(AtomicBool::new(false));
    let osc = Arc::clone(&on_started_called);
    let mut opts4 = PromptOptions::default();
    opts4.on_started = Some(Box::pin(async move {
        osc.store(true, Ordering::SeqCst);
        Ok(())
    }));
    let err4 = rt6.session().prompt("4".into(), opts4).await;
    assert!(err4.is_err(), "vetoed before_agent_start must error");
    assert!(
        !on_started_called.load(Ordering::SeqCst),
        "on_started fired before before_agent_start veto"
    );
    rt6.dispose().await;

    // Finding 8: BashDecision::Operations receives shellCommandPrefix and respects abort_bash().
    let seen_cmd = Arc::new(Mutex::new(None::<String>));
    let entered = Arc::new(tokio::sync::Notify::new());
    let sc = Arc::clone(&seen_cmd);
    let ent = Arc::clone(&entered);
    let r8 = RunnerBinding::from(
        Runner::load(vec![ext("pending-ops", move |r| {
            let sc = Arc::clone(&sc);
            let ent = Arc::clone(&ent);
            r.on(Handler::UserBash(Box::new(move |_| {
                let ops = Arc::new(PendingOps {
                    seen_cmd: Arc::clone(&sc),
                    entered: Arc::clone(&ent),
                });
                Box::pin(async move { Ok(BashDecision::Operations(ops)) })
            })));
            Ok(())
        })])
        .await,
    );
    let temp8 = tempfile::tempdir().expect("tempdir");
    let faux8 = super::provider();
    let prefix_settings = serde_json::json!({"shellCommandPrefix": "set -euo pipefail"})
        .as_object()
        .cloned()
        .expect("settings");
    let rt8 = start_runtime_with_settings(&temp8, &faux8, r8, prefix_settings).await;
    let sess8 = rt8.session();
    let bash_task = tokio::spawn({
        let sess = Arc::clone(sess8);
        async move {
            sess.execute_bash("sleep 999".into(), BashExecutionOptions::default())
                .await
        }
    });
    time::timeout(Duration::from_secs(2), entered.notified())
        .await
        .expect("ops entered");
    assert_eq!(
        seen_cmd.lock().expect("cmd").as_deref(),
        Some("set -euo pipefail\nsleep 999")
    );
    sess8.abort_bash();
    let bash_res = time::timeout(Duration::from_secs(2), bash_task)
        .await
        .expect("abort_bash must cancel ops.exec promptly")
        .expect("join")
        .expect("cancelled result");
    assert!(bash_res.cancelled);
    rt8.dispose().await;

    // Finding 4: partial_seen bad-role failure emits balanced MessageStart/MessageEnd pairs.
    let mut depth = 0isize;
    let bad_r = RunnerBinding::from(
        Runner::load(vec![ext("bad-role-balance", |r| {
            r.on(Handler::MessageEnd(Box::new(|msg| {
                let flipped = if matches!(msg, ovo_agent::AgentMessage::Assistant(_)) {
                    Some(ovo_agent::AgentMessage::User(
                        ovo_ai::types::message::UserMessage {
                            content: ovo_ai::types::content::TextOrBlocksWithImages::Text(
                                "flip".into(),
                            ),
                            timestamp: 0,
                        },
                    ))
                } else {
                    None
                };
                Box::pin(async move { Ok(flipped) })
            })));
            Ok(())
        })])
        .await,
    );
    let temp4 = tempfile::tempdir().expect("tempdir");
    let faux4 = super::provider();
    faux4.set_responses(vec![super::text_message("partial-then-flip")]);
    let rt4 = start_runtime(&temp4, &faux4, bad_r).await;
    let mut run4 = super::support::prompt_run(rt4.session(), "hi".into(), Vec::new()).await;
    let evs4 = super::collect(&mut run4).await;
    for ev in &evs4 {
        match ev {
            SessionEvent::MessageStart { .. } => {
                depth += 1;
                assert!(depth <= 1, "nested MessageStart in {evs4:?}");
            }
            SessionEvent::MessageEnd { .. } => {
                depth -= 1;
                assert!(depth >= 0, "unmatched MessageEnd in {evs4:?}");
            }
            _ => {}
        }
    }
    assert_eq!(depth, 0, "unbalanced MessageStart/MessageEnd");
    rt4.dispose().await;

    // Finding 9: steer and follow_up run Handler::Input and forward InputSource.
    let saw_source = Arc::new(Mutex::new(Vec::<ovo_ext::InputSource>::new()));
    let ss = Arc::clone(&saw_source);
    let r9 = RunnerBinding::from(
        Runner::load(vec![ext("queue-input", move |r| {
            let ss = Arc::clone(&ss);
            r.on(Handler::Input(Box::new(move |ev| {
                ss.lock().expect("source").push(ev.source);
                let out = match ev.text.as_str() {
                    "drop" => Ok(ovo_ext::InputAction::Handled),
                    "veto" => Err(ExtensionError::Veto),
                    _ => Ok(ovo_ext::InputAction::Transform {
                        text: format!("rewritten:{}", ev.text),
                        images: ev.images,
                    }),
                };
                Box::pin(async move { out })
            })));
            Ok(())
        })])
        .await,
    );
    let temp9 = tempfile::tempdir().expect("tempdir");
    let faux9 = super::provider();
    let rt9 = start_runtime(&temp9, &faux9, r9).await;
    assert!(matches!(
        rt9.session()
            .steer("raw".into(), vec![], ovo_harness::InputSource::Rpc)
            .await,
        Ok(ovo_harness::QueueOutcome::Queued {
            expansion_error: None
        })
    ));
    assert_eq!(rt9.session().steering_messages(), vec!["rewritten:raw"]);
    assert!(matches!(
        rt9.session()
            .follow_up("drop".into(), vec![], ovo_harness::InputSource::Rpc)
            .await,
        Ok(ovo_harness::QueueOutcome::Handled)
    ));
    assert_eq!(rt9.session().follow_up_messages(), Vec::<String>::new());
    assert!(
        rt9.session()
            .steer("veto".into(), vec![], ovo_harness::InputSource::Rpc)
            .await
            .is_err()
    );
    assert_eq!(
        *saw_source.lock().expect("source"),
        vec![
            ovo_harness::InputSource::Rpc,
            ovo_harness::InputSource::Rpc,
            ovo_harness::InputSource::Rpc,
        ]
    );
    rt9.dispose().await;

    // Finding 2 (import_from_jsonl): before_switch receives the planned destination file.
    let import_target = Arc::new(Mutex::new(Vec::<Option<PathBuf>>::new()));
    let it = Arc::clone(&import_target);
    let r_imp = RunnerBinding::from(
        Runner::load(vec![ext("import-gate", move |r| {
            let it = Arc::clone(&it);
            r.on(Handler::SessionBeforeSwitch(Box::new(move |ev| {
                it.lock()
                    .expect("import target")
                    .push(ev.target_session_file.clone());
                Box::pin(async { Ok(TransitionGate::Cancel) })
            })));
            Ok(())
        })])
        .await,
    );
    let temp_imp = tempfile::tempdir().expect("tempdir");
    let faux_imp = super::provider();
    let mut rt_imp = start_runtime(&temp_imp, &faux_imp, r_imp).await;
    let ext_file = temp_imp.path().join("external.jsonl");
    let header = serde_json::json!({
        "type": "session",
        "version": 3,
        "id": "imp-1",
        "timestamp": "2027-01-01T00:00:00.000Z",
        "cwd": temp_imp.path().to_string_lossy()
    });
    std::fs::write(&ext_file, format!("{header}\n")).expect("external jsonl");
    let outcome_imp = rt_imp
        .import_from_jsonl(&ext_file, None)
        .await
        .expect("import vetoed");
    assert_eq!(outcome_imp, TransitionOutcome::Cancelled);
    let seen_target = import_target
        .lock()
        .expect("import target")
        .first()
        .cloned()
        .flatten()
        .expect("planned destination");
    assert_ne!(
        seen_target, ext_file,
        "before_switch received raw source instead of planned destination"
    );
    rt_imp.dispose().await;

    // Finding 4 (non-assistant MessageEnd): rewriting a User message updates events and history.
    let r_user = RunnerBinding::from(
        Runner::load(vec![ext("rewrite-user", |r| {
            r.on(Handler::MessageEnd(Box::new(|msg| {
                let edited = if let ovo_agent::AgentMessage::User(mut u) = msg.clone() {
                    u.content =
                        ovo_ai::types::content::TextOrBlocksWithImages::Text("user-edited".into());
                    Some(ovo_agent::AgentMessage::User(u))
                } else {
                    None
                };
                Box::pin(async move { Ok(edited) })
            })));
            Ok(())
        })])
        .await,
    );
    let temp_u = tempfile::tempdir().expect("tempdir");
    let faux_u = super::provider();
    faux_u.set_responses(vec![super::text_message("reply")]);
    let rt_u = start_runtime(&temp_u, &faux_u, r_user).await;
    let file_u = rt_u.session().session_file().expect("file");
    let mut run_u =
        super::support::prompt_run(rt_u.session(), "orig-user".into(), Vec::new()).await;
    let evs_u = super::collect(&mut run_u).await;
    assert!(evs_u.iter().any(|ev| matches!(
        ev,
        SessionEvent::MessageEnd {
            message: ovo_agent::AgentMessage::User(u),
        } if matches!(&u.content, ovo_ai::types::content::TextOrBlocksWithImages::Text(t) if t == "user-edited")
    )));
    rt_u.dispose().await;
    let saved_u = std::fs::read_to_string(&file_u).expect("saved jsonl");
    assert!(saved_u.contains("user-edited"), "{saved_u}");
    assert!(!saved_u.contains("orig-user"), "{saved_u}");
}

struct StubSandboxExecutor {
    accept_policy: bool,
    chunks: Vec<(bool, &'static [u8])>,
    saw_sandbox_policy: Arc<std::sync::atomic::AtomicBool>,
    calls: Arc<std::sync::atomic::AtomicUsize>,
    exit_code: i32,
}

impl ovo_tools::Executor for StubSandboxExecutor {
    fn accepts_sandbox_policy(&self) -> bool {
        self.accept_policy
    }

    fn exec(&self, request: ovo_tools::ExecRequest) -> ovo_tools::ExecRun {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if request.policy.sandbox.is_some() {
            self.saw_sandbox_policy
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
        let chunks = self.chunks.clone();
        let code = self.exit_code;
        let signal = request.signal;
        Box::pin(futures::stream::unfold(
            (chunks.into_iter(), false),
            move |(mut iter, done)| {
                let signal = signal.clone();
                async move {
                    if done {
                        return None;
                    }
                    if signal.is_cancelled() {
                        return Some((
                            ovo_tools::ExecEvent::Exit(Err(ovo_tools::ExecError::Aborted)),
                            (iter, true),
                        ));
                    }
                    if let Some((is_stderr, slice)) = iter.next() {
                        let event = if is_stderr {
                            ovo_tools::ExecEvent::Stderr(slice.into())
                        } else {
                            ovo_tools::ExecEvent::Output(slice.into())
                        };
                        return Some((event, (iter, false)));
                    }
                    Some((
                        ovo_tools::ExecEvent::Exit(Ok(ovo_tools::ExecExit::new(Some(code)))),
                        (iter, true),
                    ))
                }
            },
        ))
    }

    fn open_stdio(
        &self,
        _request: ovo_tools::ExecRequest,
    ) -> BoxFuture<'static, Result<ovo_tools::StdioRun, ovo_tools::ExecError>> {
        Box::pin(async { Err(ovo_tools::ExecError::SandboxUnavailable) })
    }
}

struct CtxFactory {
    cwd: PathBuf,
    models: Arc<ovo_ai::models::Models>,
    runner: RunnerBinding,
}

impl SessionFactory for CtxFactory {
    fn create(
        &self,
        request: SessionRequest,
    ) -> BoxFuture<'_, Result<ovo_harness::CreatedSession, ovo_harness::FactoryError>> {
        Box::pin(async move {
            let mut settings = serde_json::Map::new();
            settings.insert(
                "shellCommandPrefix".into(),
                serde_json::json!("echo cmd-canary-475"),
            );
            let mut options = AgentSessionOptions::new(
                request.cwd,
                Arc::clone(&self.models),
                ovo_config::SettingsManager::in_memory(settings),
                Arc::new(LocalExecutor::new()),
                Arc::new(super::TokioSpawn),
                Arc::new(SystemSources),
                self.cwd.clone(),
            );
            options.home = options.cwd.join("home");
            options.extensions = self.runner.clone();
            options.mode = ovo_ext::Mode::Json;
            options.project_trusted = true;
            let session = ovo_harness::AgentSession::new(options, request.manager).await?;
            Ok(ovo_harness::CreatedSession::new(session, Vec::new()))
        })
    }
}

struct UnavailableExecutor(Arc<std::sync::atomic::AtomicUsize>);

impl ovo_tools::Executor for UnavailableExecutor {
    fn exec(&self, _request: ovo_tools::ExecRequest) -> ovo_tools::ExecRun {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(futures::stream::once(async {
            ovo_tools::ExecEvent::Exit(Err(ovo_tools::ExecError::SandboxUnavailable))
        }))
    }

    fn open_stdio(
        &self,
        _request: ovo_tools::ExecRequest,
    ) -> BoxFuture<'static, Result<ovo_tools::StdioRun, ovo_tools::ExecError>> {
        Box::pin(async { Err(ovo_tools::ExecError::SandboxUnavailable) })
    }
}

/// parity: EXT-CONTEXT
#[tokio::test]
async fn extension_context() {
    use ovo_ext::{
        Command, CommandContext, CommandForkPosition, ContextSnapshot, ExecRequest,
        ExtensionContext, Flag, FlagKind, FlagValue, InputAction, Mode, NavigateOptions,
    };
    use ovo_harness::{PromptOptions, PromptOutcome};

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = super::provider();
    faux.set_responses(vec![super::text_message("should-not-run")]);

    let captured_args = Arc::new(Mutex::new(Vec::<String>::new()));
    let captured_input = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let captured_snap = Arc::new(Mutex::new(None::<ContextSnapshot>));
    let captured_old_ctx = Arc::new(Mutex::new(None::<ExtensionContext>));
    let captured_old_cmd = Arc::new(Mutex::new(None::<CommandContext>));
    let second_switch_err = Arc::new(Mutex::new(None::<ExtensionError>));
    let switch_target = temp.path().join("second.jsonl");
    let header = serde_json::json!({
        "type": "session",
        "version": 3,
        "id": "second-session",
        "timestamp": "2027-01-01T00:00:00.000Z",
        "cwd": temp.path().to_string_lossy()
    });
    let seed_user = serde_json::json!({
        "type": "message",
        "id": "u1",
        "parentId": null,
        "timestamp": "2027-01-01T00:00:01.000Z",
        "message": { "role": "user", "content": "fork-me", "timestamp": 1 }
    });
    std::fs::write(&switch_target, format!("{header}\n{seed_user}\n")).expect("second session");

    let credentials = Arc::new(ovo_ai::auth::store::RuntimeCredentials::new(Box::new(
        ovo_ai::auth::store::InMemoryCredentialStore::default(),
    )));
    credentials
        .set_runtime_api_key("faux", "sk-canary-secret-475")
        .await;
    let mut create_opts = ovo_ai::models::CreateModelsOptions::default();
    create_opts.credentials = Some(Arc::<ovo_ai::auth::store::RuntimeCredentials>::clone(
        &credentials,
    ));
    let models = ovo_ai::models::create_models(create_opts);
    models.set_provider(Arc::clone(&faux.provider));
    let load = ovo_config::ModelsConfig::parse(
        r#"{"providers":{"faux":{"baseUrl":"https://configured.test","headers":{"X-Canary-Header":"hdr-canary-475"}}}}"#,
        std::path::Path::new("models.json"),
    );
    let cmd_runner: Arc<dyn ovo_ai::auth::config_value::CommandRunner> =
        Arc::new(super::catalog::NoCommands);
    let diagnostics = ovo_harness::providers::compose_providers(
        &models,
        &load,
        &cmd_runner,
        &Arc::new(ovo_ai::auth::config_value::CommandCache::default()),
        &std::collections::BTreeMap::new(),
    );
    assert!(diagnostics.is_empty(), "{diagnostics:?}");

    let args_ref = Arc::clone(&captured_args);
    let input_ref = Arc::clone(&captured_input);
    let snap_ref = Arc::clone(&captured_snap);
    let old_ctx_ref = Arc::clone(&captured_old_ctx);
    let old_cmd_ref = Arc::clone(&captured_old_cmd);
    let second_err_ref = Arc::clone(&second_switch_err);
    let runner = RunnerBinding::from(
        Runner::load(vec![ext("ctx-ext", move |r| {
            r.register_flag(Flag {
                name: "ctx-flag".into(),
                description: Some("context flag".into()),
                kind: FlagKind::Boolean(Some(true)),
            })?;
            let input_ref = Arc::clone(&input_ref);
            r.on(Handler::Input(Box::new(move |_| {
                input_ref.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Box::pin(async { Ok(InputAction::Continue) })
            })));
            let args_ref = Arc::clone(&args_ref);
            let snap_ref = Arc::clone(&snap_ref);
            let old_ctx_ref = Arc::clone(&old_ctx_ref);
            let old_cmd_ref = Arc::clone(&old_cmd_ref);
            r.register_command(Command {
                name: "hello".into(),
                description: Some("inspect context".into()),
                handler: Arc::new(move |args, ctx| {
                    let args_ref = Arc::clone(&args_ref);
                    let snap_ref = Arc::clone(&snap_ref);
                    let old_ctx_ref = Arc::clone(&old_ctx_ref);
                    let old_cmd_ref = Arc::clone(&old_cmd_ref);
                    Box::pin(async move {
                        args_ref.lock().expect("args").push(args);
                        let snap = ctx.snapshot().await?;
                        assert_eq!(ctx.flag("ctx-flag").await?, Some(FlagValue::Bool(true)));
                        *snap_ref.lock().expect("snap") = Some(snap);
                        *old_ctx_ref.lock().expect("old ctx") = Some((*ctx).clone());
                        *old_cmd_ref.lock().expect("old cmd") = Some(ctx);
                        Ok(())
                    })
                }),
            })?;
            let second_err_ref = Arc::clone(&second_err_ref);
            r.register_command(Command {
                name: "switch-twice".into(),
                description: Some("switch then retry stale".into()),
                handler: Arc::new(move |path, ctx| {
                    let second_err_ref = Arc::clone(&second_err_ref);
                    Box::pin(async move {
                        let first = ctx.switch_session(PathBuf::from(&path)).await?;
                        assert!(!first.cancelled);
                        let second = ctx.switch_session(PathBuf::from(&path)).await;
                        *second_err_ref.lock().expect("err") = second.err();
                        Ok(())
                    })
                }),
            })?;
            r.register_command(Command {
                name: "lifecycle".into(),
                description: Some("exercise command helpers".into()),
                handler: Arc::new(move |op, ctx| {
                    Box::pin(async move {
                        match op.as_str() {
                            "drop-ctx" => {
                                drop(ctx);
                                tokio::task::yield_now().await;
                            }
                            "idle" => ctx.wait_for_idle().await?,
                            "new" => {
                                let res = ctx.new_session(None).await?;
                                assert!(!res.cancelled);
                            }
                            "reload" => ctx.reload().await?,
                            "navigate" => {
                                let res = ctx
                                    .navigate_tree("u1".into(), NavigateOptions::default())
                                    .await?;
                                assert!(!res.cancelled);
                            }
                            "fork-real" => {
                                let stale_ctx = (*ctx).clone();
                                let res =
                                    ctx.fork("u1".into(), CommandForkPosition::Before).await?;
                                assert!(!res.cancelled);
                                assert_eq!(res.editor_text.as_deref(), Some("fork-me"));
                                assert_eq!(
                                    stale_ctx.snapshot().await,
                                    Err(ExtensionError::StaleContext)
                                );
                            }
                            "fork" => {
                                let res = ctx.fork("missing".into(), CommandForkPosition::At).await;
                                assert!(res.is_err());
                            }
                            _ => {}
                        }
                        Ok(())
                    })
                }),
            })?;
            Ok(())
        })])
        .await,
    );

    let store = SessionStore::new(temp.path().join("agent"), super::sources());
    let manager = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    let mut rt = AgentSessionRuntime::start(
        store,
        Arc::new(CtxFactory {
            cwd: temp.path().to_path_buf(),
            models: Arc::clone(&models),
            runner: runner.clone(),
        }),
        SessionRequest::new(temp.path().to_path_buf(), manager),
    )
    .await
    .expect("runtime");

    let outcome = rt
        .prompt("/hello world".into(), PromptOptions::default())
        .await
        .expect("command handled");
    assert!(matches!(outcome, PromptOutcome::Handled));
    assert_eq!(*captured_args.lock().expect("args"), vec!["world"]);
    assert_eq!(captured_input.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert_eq!(faux.state.lock().expect("faux").call_count, 0);

    let snap = captured_snap
        .lock()
        .expect("snap")
        .clone()
        .expect("snapshot");
    assert_eq!(snap.mode, Mode::Json);
    assert!(snap.is_project_trusted);
    assert!(snap.is_idle);
    let snap_debug = format!("{snap:?}");
    assert!(!snap_debug.contains("sk-canary-secret-475"));
    assert!(!snap_debug.contains("hdr-canary-475"));
    assert!(!snap_debug.contains("cmd-canary-475"));
    assert!(!snap_debug.contains("Authorization"));

    let old_ctx = captured_old_ctx
        .lock()
        .expect("old ctx")
        .take()
        .expect("captured ctx");
    let old_cmd = captured_old_cmd
        .lock()
        .expect("old cmd")
        .take()
        .expect("captured cmd");

    let switched = rt
        .prompt(
            format!("/switch-twice {}", switch_target.display()),
            PromptOptions::default(),
        )
        .await
        .expect("switch-twice");
    assert!(matches!(switched, PromptOutcome::Handled));
    assert_eq!(rt.session().session_id(), "second-session");
    assert!(matches!(
        second_switch_err.lock().expect("err").as_ref(),
        Some(ExtensionError::StaleContext)
    ));

    let new_session_id = rt.session().session_id();
    assert_eq!(old_ctx.snapshot().await, Err(ExtensionError::StaleContext));
    assert_eq!(
        old_ctx.append_entry("stale".into(), None).await,
        Err(ExtensionError::StaleContext)
    );
    assert_eq!(
        old_ctx.set_session_name("stale-name".into()).await,
        Err(ExtensionError::StaleContext)
    );
    assert_eq!(
        old_ctx.set_label("missing".into(), None).await,
        Err(ExtensionError::StaleContext)
    );
    assert_eq!(
        old_ctx.set_model("faux".into(), "faux-1".into()).await,
        Err(ExtensionError::StaleContext)
    );
    assert_eq!(
        old_ctx
            .set_thinking_level(ovo_ai::types::model::ModelThinkingLevel::Low)
            .await,
        Err(ExtensionError::StaleContext)
    );
    assert_eq!(old_ctx.abort().await, Err(ExtensionError::StaleContext));
    assert_eq!(
        old_ctx.compact(None).await,
        Err(ExtensionError::StaleContext)
    );
    assert_eq!(
        old_ctx.exec(ExecRequest::new("true")).await,
        Err(ExtensionError::StaleContext)
    );
    assert_eq!(
        old_ctx.flag("ctx-flag").await,
        Err(ExtensionError::StaleContext)
    );
    assert_eq!(
        old_cmd.wait_for_idle().await,
        Err(ExtensionError::StaleContext)
    );
    assert_eq!(
        old_cmd.new_session(None).await,
        Err(ExtensionError::StaleContext)
    );
    assert_eq!(
        old_cmd.switch_session(switch_target.clone()).await,
        Err(ExtensionError::StaleContext)
    );
    assert_eq!(
        old_cmd.fork("first".into(), CommandForkPosition::At).await,
        Err(ExtensionError::StaleContext)
    );
    assert_eq!(
        old_cmd
            .navigate_tree("first".into(), NavigateOptions::default())
            .await,
        Err(ExtensionError::StaleContext)
    );
    assert_eq!(old_cmd.reload().await, Err(ExtensionError::StaleContext));
    assert_eq!(rt.session().session_id(), new_session_id);
    assert_eq!(rt.session().session_name().await.expect("name"), None);

    assert!(matches!(
        time::timeout(
            Duration::from_secs(5),
            rt.prompt("/lifecycle drop-ctx".into(), PromptOptions::default()),
        )
        .await
        .expect("drop-ctx must not busy-spin")
        .expect("drop-ctx"),
        PromptOutcome::Handled
    ));
    assert!(matches!(
        rt.prompt("/lifecycle idle".into(), PromptOptions::default())
            .await
            .expect("idle"),
        PromptOutcome::Handled
    ));
    assert!(matches!(
        rt.prompt("/lifecycle reload".into(), PromptOptions::default())
            .await
            .expect("reload"),
        PromptOutcome::Handled
    ));
    assert!(matches!(
        rt.prompt("/lifecycle navigate".into(), PromptOptions::default())
            .await
            .expect("navigate"),
        PromptOutcome::Handled
    ));
    assert!(matches!(
        rt.prompt("/lifecycle fork".into(), PromptOptions::default())
            .await
            .expect("fork"),
        PromptOutcome::Handled
    ));
    assert!(matches!(
        rt.prompt("/lifecycle fork-real".into(), PromptOptions::default())
            .await
            .expect("fork-real"),
        PromptOutcome::Handled
    ));
    let forked_id = rt.session().session_id();
    assert_ne!(forked_id, new_session_id);
    assert!(matches!(
        rt.prompt("/lifecycle new".into(), PromptOptions::default())
            .await
            .expect("new"),
        PromptOutcome::Handled
    ));
    assert_ne!(rt.session().session_id(), forked_id);

    rt.dispose().await;
}

/// parity: EXT-CONTEXT
#[tokio::test]
async fn extension_actions() {
    use ovo_ext::ExecRequest;

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = super::provider();
    let sent_contexts = Arc::new(Mutex::new(Vec::<String>::new()));
    let sent_ref = Arc::clone(&sent_contexts);
    faux.set_responses(vec![ovo_testkit::faux::FauxResponseStep::Factory(
        Box::new(move |ctx, _, _, _| {
            sent_ref
                .lock()
                .expect("sent")
                .push(format!("{:?}", ctx.messages()));
            Box::pin(async {
                Ok(ovo_testkit::faux::faux_assistant_message(vec![
                    ovo_testkit::faux::faux_text("ack"),
                ]))
            })
        }),
    )]);
    let models = super::models_with(&faux);
    let saw_policy = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let exec = Arc::new(StubSandboxExecutor {
        accept_policy: false,
        chunks: vec![(false, b"1234567890")],
        saw_sandbox_policy: Arc::clone(&saw_policy),
        calls: Arc::clone(&calls),
        exit_code: 0,
    });

    let mut options = AgentSessionOptions::new(
        temp.path().to_path_buf(),
        Arc::clone(&models),
        ovo_config::SettingsManager::in_memory(serde_json::Map::new()),
        exec,
        Arc::new(super::TokioSpawn),
        Arc::new(SystemSources),
        temp.path().to_path_buf(),
    );
    options.home = temp.path().join("home");
    let store = SessionStore::new(temp.path().join("agent"), super::sources());
    let manager = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    let session = ovo_harness::AgentSession::new(options, manager)
        .await
        .expect("session")
        .into_arc();
    let ctx = session.extension_context();

    // append_entry creates no model message (in-memory, on disk, or in provider request).
    assert!(ctx.append_entry(String::new(), None).await.is_err());
    ctx.append_entry("my-note".into(), Some(serde_json::json!({"k": 1})))
        .await
        .expect("append entry");
    assert_eq!(session.message_count(), 0);
    let file = session.session_file().expect("session file");
    let mut run = super::support::prompt_run(&session, "hi".into(), Vec::new()).await;
    let _ = super::collect(&mut run).await;
    let sent = sent_contexts.lock().expect("sent").clone();
    assert_eq!(sent.len(), 1);
    assert!(
        !sent[0].contains("my-note"),
        "custom entry leaked into model context"
    );

    ctx.set_session_name("renamed".into())
        .await
        .expect("set name");
    let snap = ctx.snapshot().await.expect("snap");
    assert_eq!(snap.session_name.as_deref(), Some("renamed"));
    let leaf = snap.leaf_id.expect("leaf");
    ctx.set_label(leaf, Some("bookmark".into()))
        .await
        .expect("label");
    assert!(
        ctx.set_label("no-such-entry".into(), Some("x".into()))
            .await
            .is_err()
    );

    // set_model returns Ok(false) on unconfigured or unauthenticated model, and Ok(true) on configured model.
    models.set_provider(super::catalog::selection_provider(
        "unauthed",
        vec![Ok(None)],
    ));
    let current_before = session.model();
    assert!(
        !ctx.set_model("faux".into(), "unconfigured".into())
            .await
            .expect("false")
    );
    assert!(
        !ctx.set_model("unauthed".into(), "m1".into())
            .await
            .expect("unauthed false")
    );
    assert_eq!(session.model(), current_before);
    assert!(
        ctx.set_model("faux".into(), "faux-1".into())
            .await
            .expect("true")
    );
    ctx.set_thinking_level(ovo_ai::types::model::ModelThinkingLevel::Low)
        .await
        .expect("thinking");
    ctx.abort().await.expect("abort");

    let saved = std::fs::read_to_string(&file).expect("saved");
    assert!(saved.contains(r#""type":"custom""#));
    assert!(saved.contains(r#""customType":"my-note""#));
    assert!(saved.contains(r#""label":"bookmark""#));
    session.close().await;

    // Sandboxed exec: exact max_buffer, max_buffer + 1, UTF-8 boundary, and SandboxUnavailable.
    let exec_models = super::models_with(&faux);
    for (chunks, max_buffer, want_out, want_truncated) in [
        (
            vec![(false, b"12345678".as_slice())],
            8usize,
            "12345678",
            false,
        ),
        (
            vec![(false, b"123456789".as_slice())],
            8usize,
            "12345678",
            true,
        ),
        (vec![(false, "€€€".as_bytes())], 4usize, "€", true),
    ] {
        let saw = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let exec_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let stub = Arc::new(StubSandboxExecutor {
            accept_policy: true,
            chunks,
            saw_sandbox_policy: Arc::clone(&saw),
            calls: Arc::clone(&exec_calls),
            exit_code: 0,
        });
        let mut opts = AgentSessionOptions::new(
            temp.path().to_path_buf(),
            Arc::clone(&exec_models),
            ovo_config::SettingsManager::in_memory(serde_json::Map::new()),
            stub,
            Arc::new(super::TokioSpawn),
            Arc::new(SystemSources),
            temp.path().to_path_buf(),
        );
        opts.home = temp.path().join("home");
        let store = SessionStore::new(temp.path().join("agent"), super::sources());
        let mgr = store
            .create(&temp.path().to_string_lossy(), CreateOptions::default())
            .expect("mgr");
        let sess = ovo_harness::AgentSession::new(opts, mgr)
            .await
            .expect("sess")
            .into_arc();
        let mut req = ExecRequest::new("echo");
        req.max_buffer = Some(max_buffer);
        let res = sess.extension_context().exec(req).await.expect("exec");
        assert_eq!(res.stdout, want_out);
        assert_eq!(res.truncated, want_truncated);
        assert!(!res.stdout.contains('\u{fffd}'));
        assert!(res.stdout.len() + res.stderr.len() <= max_buffer);
        sess.close().await;
    }

    // Fail-closed sandbox denial produces SandboxDenied with zero processes spawned.
    let denied_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut opts = AgentSessionOptions::new(
        temp.path().to_path_buf(),
        exec_models,
        ovo_config::SettingsManager::in_memory(serde_json::Map::new()),
        Arc::new(UnavailableExecutor(Arc::clone(&denied_calls))),
        Arc::new(super::TokioSpawn),
        Arc::new(SystemSources),
        temp.path().to_path_buf(),
    );
    opts.home = temp.path().join("home");
    let store = SessionStore::new(temp.path().join("agent"), super::sources());
    let mgr = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("mgr");
    let sess = ovo_harness::AgentSession::new(opts, mgr)
        .await
        .expect("sess")
        .into_arc();
    let err = sess
        .extension_context()
        .exec(ExecRequest::new("echo"))
        .await
        .expect_err("sandbox denied");
    assert_eq!(err, ExtensionError::SandboxDenied);
    assert_eq!(denied_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    sess.close().await;
}

/// parity: EXT-TOOL-HOOKS
#[tokio::test(flavor = "current_thread")]
async fn extension_tools() {
    use futures::StreamExt as _;
    use ovo_agent::{AgentToolResult, ToolCallRequest, ToolRun, ToolRunEvent};
    use ovo_ai::types::content::{TextContent, UserContentBlock};
    use ovo_ai::types::tool::Tool;
    use ovo_ext::{
        ExtensionTool, ExtensionToolContext, LoadoutUpdate, ToolCallDecision, ToolDefinition,
        ToolExposure, ToolResultEdit,
    };
    use ovo_harness::{PromptOutcome, SessionEvent};
    use ovo_testkit::faux::{
        FauxOptions, FauxResponseStep, faux_assistant_message, faux_provider, faux_text,
        faux_tool_call,
    };
    use serde_json::{Map, Value, json};

    struct CountingTool {
        decl: Tool,
        calls: Arc<Mutex<Vec<Value>>>,
        structured: Option<Value>,
    }

    impl ExtensionTool for CountingTool {
        fn tool(&self) -> &Tool {
            &self.decl
        }

        fn label(&self) -> &str {
            &self.decl.name
        }

        fn execute(&self, call: ToolCallRequest, _ctx: ExtensionToolContext) -> ToolRun {
            self.calls.lock().expect("calls").push(call.params);
            let mut result = AgentToolResult::text(format!("ran {}", self.decl.name));
            result.structured_content.clone_from(&self.structured);
            Box::pin(futures::stream::once(async move {
                ToolRunEvent::Finished(Ok(result))
            }))
        }
    }

    fn object_tool(name: &str, description: &str) -> Tool {
        let mut parameters = Map::new();
        parameters.insert("type".to_owned(), json!("object"));
        parameters.insert("properties".to_owned(), json!({}));
        Tool {
            name: name.to_owned(),
            description: description.to_owned(),
            parameters,
            constrained_sampling: None,
        }
    }

    let read_calls = Arc::new(Mutex::new(Vec::new()));
    let custom_calls = Arc::new(Mutex::new(Vec::new()));
    let hidden_calls = Arc::new(Mutex::new(Vec::new()));
    let disabled_calls = Arc::new(Mutex::new(Vec::new()));
    let dynamic_calls = Arc::new(Mutex::new(Vec::new()));
    let tool_result_events = Arc::new(Mutex::new(Vec::<String>::new()));

    let read_override: Arc<dyn ExtensionTool> = Arc::new(CountingTool {
        decl: object_tool("read", "Override read"),
        calls: Arc::clone(&read_calls),
        structured: None,
    });
    let custom_tool: Arc<dyn ExtensionTool> = Arc::new(CountingTool {
        decl: object_tool("custom_calc", "Initial calc"),
        calls: Arc::clone(&custom_calls),
        structured: Some(json!({ "sum": 3 })),
    });
    let hidden_tool: Arc<dyn ExtensionTool> = Arc::new(CountingTool {
        decl: object_tool("secret_tool", "Should stay hidden"),
        calls: Arc::clone(&hidden_calls),
        structured: None,
    });
    let disabled_tool: Arc<dyn ExtensionTool> = Arc::new(CountingTool {
        decl: object_tool("disabled_tool", "From disabled builtin"),
        calls: Arc::clone(&disabled_calls),
        structured: None,
    });

    let block_next = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let fail_hook = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let replace_content_only = Arc::new(std::sync::atomic::AtomicBool::new(true));

    let block_flag = Arc::clone(&block_next);
    let fail_flag = Arc::clone(&fail_hook);
    let replace_flag = Arc::clone(&replace_content_only);
    let seen_results = Arc::clone(&tool_result_events);

    let linked = ext("linked-tools", move |r| {
        let mut calc_def = ToolDefinition::new(Arc::clone(&custom_tool));
        calc_def.prompt_snippet = Some("Calculate custom values".to_owned());
        calc_def.prompt_guidelines = vec!["Prefer custom_calc for sums.".to_owned()];
        calc_def.prepare_loadout = Some(Arc::new(|tools| {
            let mut update = LoadoutUpdate::default();
            if tools.iter().any(|t| t.name == "custom_calc") {
                update
                    .descriptions
                    .insert("custom_calc".to_owned(), "Rewritten calc".to_owned());
                update.hidden_declarations.push("secret_tool".to_owned());
            }
            update
        }));
        r.register_tool_definition(calc_def)?;
        r.register_tool_definition(ToolDefinition::new(Arc::clone(&read_override)))?;
        let mut hidden_def = ToolDefinition::new(Arc::clone(&hidden_tool));
        hidden_def.exposure = ToolExposure::Direct;
        r.register_tool_definition(hidden_def)?;

        let block_flag = Arc::clone(&block_flag);
        let fail_flag = Arc::clone(&fail_flag);
        r.on(Handler::ToolCall(Box::new(move |event| {
            let block = block_flag.load(std::sync::atomic::Ordering::SeqCst);
            let fail = fail_flag.load(std::sync::atomic::Ordering::SeqCst);
            let name = event.tool_name.clone();
            Box::pin(async move {
                if fail {
                    return Err(ExtensionError::Failed);
                }
                if block && name == "custom_calc" {
                    return Ok(ToolCallDecision::Block {
                        reason: Some("blocked by policy".to_owned()),
                        terminate: false,
                    });
                }
                if name == "custom_calc" {
                    return Ok(ToolCallDecision::Mutate(json!({ "mutated": true })));
                }
                Ok(ToolCallDecision::Allow)
            })
        })));

        let replace_flag = Arc::clone(&replace_flag);
        let seen_results = Arc::clone(&seen_results);
        r.on(Handler::ToolResult(Box::new(move |event| {
            seen_results
                .lock()
                .expect("results")
                .push(event.tool_name.clone());
            let content_only = replace_flag.load(std::sync::atomic::Ordering::SeqCst);
            let name = event.tool_name.clone();
            Box::pin(async move {
                if name != "custom_calc" {
                    return Ok(None);
                }
                let edit = ToolResultEdit {
                    content: Some(vec![UserContentBlock::Text(TextContent {
                        text: "rewritten".to_owned(),
                        text_signature: None,
                    })]),
                    structured_content: (!content_only).then(|| json!({ "sum": 99 })),
                    ..ToolResultEdit::default()
                };
                Ok(Some(edit))
            })
        })));
        Ok(())
    });

    let disabled_builtin: Arc<dyn Extension> = Arc::new(LogFactory {
        id: "builtin-disabled",
        kind: ExtensionKind::Builtin,
        build: Arc::new(move |r| {
            r.register_tool_definition(ToolDefinition::new(Arc::clone(&disabled_tool)))
        }),
    });

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = faux_provider(FauxOptions::default()).expect("faux");
    let runner =
        Runner::load_with_disabled(vec![linked, disabled_builtin], &["builtin-disabled"]).await;
    let runtime = start_runtime(&temp, &faux, runner.into()).await;
    let session = Arc::clone(runtime.session());
    let prompt = session.system_prompt();
    assert!(prompt.contains("Calculate custom values"), "{prompt}");
    assert!(prompt.contains("Prefer custom_calc for sums."), "{prompt}");

    let seen_tools = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
    let seen_tools_rec = Arc::clone(&seen_tools);
    let tool_msg = |name: &str, args: Value| {
        let map = match args {
            Value::Object(map) => map,
            _ => Map::new(),
        };
        let mut msg = faux_assistant_message(vec![faux_tool_call(name, map, None)]);
        msg.stop_reason = ovo_ai::types::content::StopReason::ToolUse;
        msg
    };
    faux.set_responses(vec![
        FauxResponseStep::Factory(Box::new(move |ctx, _, _, _| {
            let mut pairs = Vec::new();
            for msg in ctx.messages() {
                if let ovo_ai::types::message::Message::System(sys) = msg {
                    for tool in sys.tools_added.iter().flatten() {
                        pairs.push((tool.name.clone(), tool.description.clone()));
                    }
                }
            }
            *seen_tools_rec.lock().expect("seen") = pairs;
            Box::pin(async {
                let mut orig_args = Map::new();
                orig_args.insert("orig".to_owned(), json!(1));
                let mut msg = faux_assistant_message(vec![
                    faux_tool_call("custom_calc", orig_args, None),
                    faux_tool_call("read", Map::new(), None),
                ]);
                msg.stop_reason = ovo_ai::types::content::StopReason::ToolUse;
                Ok(msg)
            })
        })),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text("done")]))),
    ]);
    let PromptOutcome::Started(mut run) = session
        .prompt("go".into(), ovo_harness::PromptOptions::default())
        .await
        .expect("prompt")
    else {
        panic!("expected started");
    };
    let mut calc_end = None;
    while let Some(event) = run.next().await {
        if let SessionEvent::ToolExecutionEnd {
            tool_name, result, ..
        } = event
            && tool_name == "custom_calc"
        {
            calc_end = Some(result);
        }
    }
    run.outcome().await.expect("outcome");

    let pairs = seen_tools.lock().expect("seen").clone();
    assert!(
        pairs
            .iter()
            .any(|(name, desc)| name == "custom_calc" && desc == "Rewritten calc"),
        "prepareLoadout description rewrite missing: {pairs:?}"
    );
    assert!(
        !pairs.iter().any(|(name, _)| name == "secret_tool"),
        "prepareLoadout failed to hide secret_tool: {pairs:?}"
    );
    assert!(
        !pairs.iter().any(|(name, _)| name == "disabled_tool"),
        "disabled builtin tool leaked: {pairs:?}"
    );
    assert_eq!(
        custom_calls.lock().expect("custom").as_slice(),
        &[json!({ "mutated": true })]
    );
    assert_eq!(read_calls.lock().expect("read").len(), 1);
    assert_eq!(
        calc_end.expect("calc end").structured_content,
        None,
        "content-only replacement must clear stale structuredContent"
    );
    assert!(hidden_calls.lock().expect("hidden").is_empty());
    assert!(disabled_calls.lock().expect("disabled").is_empty());

    // Blocked call: 1 start, 1 error end, 0 executions, 0 tool_result hooks.
    block_next.store(true, std::sync::atomic::Ordering::SeqCst);
    tool_result_events.lock().expect("results").clear();
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(tool_msg("custom_calc", json!({})))),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text(
            "after-block",
        )]))),
    ]);
    let PromptOutcome::Started(mut run) = session
        .prompt("block".into(), ovo_harness::PromptOptions::default())
        .await
        .expect("prompt")
    else {
        panic!("expected started");
    };
    let (mut starts, mut ends, mut err_end) = (0usize, 0usize, false);
    while let Some(event) = run.next().await {
        match event {
            SessionEvent::ToolExecutionStart { tool_name, .. } if tool_name == "custom_calc" => {
                starts += 1;
            }
            SessionEvent::ToolExecutionEnd {
                tool_name,
                is_error,
                ..
            } if tool_name == "custom_calc" => {
                ends += 1;
                err_end = is_error;
            }
            _ => {}
        }
    }
    run.outcome().await.expect("outcome");
    assert_eq!((starts, ends, err_end), (1, 1, true));
    assert_eq!(custom_calls.lock().expect("custom").len(), 1);
    assert!(tool_result_events.lock().expect("results").is_empty());

    // Hook error fails closed with 0 executions and 0 tool_result hooks.
    block_next.store(false, std::sync::atomic::Ordering::SeqCst);
    fail_hook.store(true, std::sync::atomic::Ordering::SeqCst);
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(tool_msg("custom_calc", json!({})))),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text(
            "after-fail",
        )]))),
    ]);
    let PromptOutcome::Started(mut run) = session
        .prompt("fail".into(), ovo_harness::PromptOptions::default())
        .await
        .expect("prompt")
    else {
        panic!("expected started");
    };
    let mut err_end = false;
    while let Some(event) = run.next().await {
        if let SessionEvent::ToolExecutionEnd {
            tool_name,
            is_error,
            ..
        } = event
            && tool_name == "custom_calc"
        {
            err_end = is_error;
        }
    }
    run.outcome().await.expect("outcome");
    assert!(err_end);
    assert_eq!(custom_calls.lock().expect("custom").len(), 1);
    assert!(tool_result_events.lock().expect("results").is_empty());

    // replace_tools adds a dynamic tool and withdraws it cleanly.
    fail_hook.store(false, std::sync::atomic::Ordering::SeqCst);
    let dyn_tool = Arc::new(CountingTool {
        decl: object_tool("dyn_probe", "Dynamic probe"),
        calls: Arc::clone(&dynamic_calls),
        structured: None,
    });
    let ctx = session.extension_context();
    ctx.replace_tools("dyn-owner", vec![ToolDefinition::new(dyn_tool)])
        .await
        .expect("add dyn_probe");
    assert!(
        session
            .active_tool_names()
            .contains(&"dyn_probe".to_owned())
    );
    ctx.replace_tools("dyn-owner", Vec::new())
        .await
        .expect("withdraw dyn_probe");
    assert!(
        !session
            .active_tool_names()
            .contains(&"dyn_probe".to_owned())
    );
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(tool_msg("dyn_probe", json!({})))),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text(
            "after-withdraw",
        )]))),
    ]);
    let PromptOutcome::Started(mut run) = session
        .prompt("withdrawn".into(), ovo_harness::PromptOptions::default())
        .await
        .expect("prompt")
    else {
        panic!("expected started");
    };
    while run.next().await.is_some() {}
    run.outcome().await.expect("outcome");
    assert!(dynamic_calls.lock().expect("dyn").is_empty());

    runtime.dispose().await;
}

/// parity: TOOL-NESTED
#[tokio::test(flavor = "current_thread")]
async fn extension_nested_calls() {
    use futures::StreamExt as _;
    use ovo_agent::{AgentToolResult, ToolCallRequest, ToolExecutionMode, ToolRun, ToolRunEvent};
    use ovo_ai::types::tool::Tool;
    use ovo_ai::types::usage::{Usage, UsageCost};
    use ovo_ext::{ExecuteToolOptions, ExtensionTool, ExtensionToolContext, ToolDefinition};
    use ovo_harness::{PromptOutcome, SessionEvent};
    use ovo_testkit::faux::{
        FauxOptions, FauxResponseStep, faux_assistant_message, faux_provider, faux_text,
        faux_tool_call,
    };
    use serde_json::{Map, Value, json};
    use tokio_util::sync::CancellationToken;

    fn object_tool(name: &str) -> Tool {
        let mut parameters = Map::new();
        parameters.insert("type".to_owned(), json!("object"));
        parameters.insert("properties".to_owned(), json!({}));
        Tool {
            name: name.to_owned(),
            description: name.to_owned(),
            parameters,
            constrained_sampling: None,
        }
    }

    fn one_usage() -> Usage {
        Usage {
            input: 1,
            output: 2,
            cache_read: 0,
            cache_write: 0,
            total_tokens: 3,
            cost: UsageCost {
                input: 0.25,
                output: 0.5,
                cache_read: 0.0,
                cache_write: 0.0,
                total: 0.75,
                total_from_provider: None,
            },
            cache_write1h: None,
            reasoning: None,
            image_output: None,
        }
    }

    struct LeafTool {
        decl: Tool,
        mode: Option<ToolExecutionMode>,
        error_text: Option<String>,
        with_usage: bool,
    }

    impl ExtensionTool for LeafTool {
        fn tool(&self) -> &Tool {
            &self.decl
        }

        fn label(&self) -> &str {
            &self.decl.name
        }

        fn execution_mode(&self) -> Option<ToolExecutionMode> {
            self.mode
        }

        fn execute(&self, call: ToolCallRequest, _ctx: ExtensionToolContext) -> ToolRun {
            let error_text = self.error_text.clone();
            let with_usage = self.with_usage;
            let val = call.params.get("n").cloned().unwrap_or(json!(0));
            Box::pin(futures::stream::once(async move {
                let mut result = error_text.map_or_else(
                    || AgentToolResult::text(format!("leaf:{val}")),
                    |err| {
                        let mut res = AgentToolResult::text(err);
                        res.is_error = Some(true);
                        res
                    },
                );
                if with_usage {
                    result.usage = Some(one_usage());
                }
                ToolRunEvent::Finished(Ok(result))
            }))
        }
    }

    struct ParentTool {
        decl: Tool,
    }

    impl ExtensionTool for ParentTool {
        fn tool(&self) -> &Tool {
            &self.decl
        }

        fn label(&self) -> &str {
            &self.decl.name
        }

        fn execute(&self, call: ToolCallRequest, ctx: ExtensionToolContext) -> ToolRun {
            Box::pin(futures::stream::once(async move {
                let mode = call
                    .params
                    .get("mode")
                    .and_then(Value::as_str)
                    .unwrap_or("basic");
                match mode {
                    "basic" => {
                        let first = ctx
                            .execute_tool("leaf", json!({"n": 1}), ExecuteToolOptions::default())
                            .await
                            .expect("first nested");
                        let second = ctx
                            .execute_tool("leaf", json!({"n": 2}), ExecuteToolOptions::default())
                            .await
                            .expect("second nested");
                        assert_eq!(first.tool_call.id, format!("{}/1", ctx.caller_id()));
                        assert_eq!(second.tool_call.id, format!("{}/2", ctx.caller_id()));
                        assert_ne!(ctx.tools().len(), 0);
                        ToolRunEvent::Finished(Ok(AgentToolResult::text("parent-ok")))
                    }
                    "limits" => {
                        // 257 calls: 256 recorded, 257th omitted, usage still summed across all 257.
                        for i in 0..257 {
                            ctx.execute_tool(
                                "leaf",
                                json!({"n": i}),
                                ExecuteToolOptions::default(),
                            )
                            .await
                            .expect("nested");
                        }
                        ToolRunEvent::Finished(Ok(AgentToolResult::text("limits-ok")))
                    }
                    "arg_bounds" => {
                        // 8,193 B per-call arg exceeds 8,192 B limit.
                        let big_per_call = "a".repeat(8_193 - r#"{"p":""}"#.len());
                        ctx.execute_tool(
                            "leaf",
                            json!({"p": big_per_call}),
                            ExecuteToolOptions::default(),
                        )
                        .await
                        .expect("big per call");
                        // 5 calls of ~7,000 B exceed 32,768 B total budget on the 5th.
                        let chunk = "b".repeat(7_000 - r#"{"p":""}"#.len());
                        for _ in 0..5 {
                            ctx.execute_tool(
                                "leaf",
                                json!({"p": chunk}),
                                ExecuteToolOptions::default(),
                            )
                            .await
                            .expect("budget call");
                        }
                        // 501 UTF-16 units error text truncates cleanly.
                        ctx.execute_tool("err_leaf", json!({}), ExecuteToolOptions::default())
                            .await
                            .expect("err leaf");
                        ToolRunEvent::Finished(Ok(AgentToolResult::text("bounds-ok")))
                    }
                    "seq_cancel" => {
                        // First caller cancelled before acquiring completes as Err(Cancelled);
                        // second caller still acquires and finishes cleanly without stranding.
                        let token = CancellationToken::new();
                        token.cancel();
                        let opts = ExecuteToolOptions {
                            signal: Some(token),
                            ..ExecuteToolOptions::default()
                        };
                        let cancelled = ctx.execute_tool("seq_leaf", json!({"n": 1}), opts).await;
                        assert!(matches!(cancelled, Err(ExtensionError::Cancelled)));
                        let next = ctx
                            .execute_tool(
                                "seq_leaf",
                                json!({"n": 2}),
                                ExecuteToolOptions::default(),
                            )
                            .await
                            .expect("next sequential caller runs");
                        assert!(!next.is_error);
                        ToolRunEvent::Finished(Ok(AgentToolResult::text("seq-ok")))
                    }
                    _ => ToolRunEvent::Finished(Ok(AgentToolResult::text("noop"))),
                }
            }))
        }
    }

    let utf16_err = format!("{}x", "😀".repeat(250)); // 501 UTF-16 code units
    assert_eq!(utf16_err.encode_utf16().count(), 501);

    let linked = ext("nested-ext", move |r| {
        r.register_tool_definition(ToolDefinition::new(Arc::new(LeafTool {
            decl: object_tool("leaf"),
            mode: None,
            error_text: None,
            with_usage: true,
        })))?;
        r.register_tool_definition(ToolDefinition::new(Arc::new(LeafTool {
            decl: object_tool("seq_leaf"),
            mode: Some(ToolExecutionMode::Sequential),
            error_text: None,
            with_usage: false,
        })))?;
        r.register_tool_definition(ToolDefinition::new(Arc::new(LeafTool {
            decl: object_tool("err_leaf"),
            mode: None,
            error_text: Some(utf16_err.clone()),
            with_usage: false,
        })))?;
        r.register_tool_definition(ToolDefinition::new(Arc::new(ParentTool {
            decl: object_tool("parent"),
        })))?;
        Ok(())
    });

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = faux_provider(FauxOptions::default()).expect("faux");
    let runner = Runner::load(vec![linked]).await;
    let runtime = start_runtime(&temp, &faux, runner.into()).await;
    let session = Arc::clone(runtime.session());

    let run_mode = |mode: &str| {
        let faux = &faux;
        let session = Arc::clone(&session);
        let mode = mode.to_owned();
        async move {
            let mut args = Map::new();
            args.insert("mode".to_owned(), json!(mode));
            let mut msg = faux_assistant_message(vec![faux_tool_call("parent", args, None)]);
            msg.stop_reason = ovo_ai::types::content::StopReason::ToolUse;
            faux.set_responses(vec![
                FauxResponseStep::Message(Box::new(msg)),
                FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text(
                    "done",
                )]))),
            ]);
            let PromptOutcome::Started(mut run) = session
                .prompt(mode, ovo_harness::PromptOptions::default())
                .await
                .expect("prompt")
            else {
                panic!("expected started");
            };
            let mut events = Vec::new();
            let mut root_end = None;
            while let Some(event) = run.next().await {
                if let SessionEvent::ToolExecutionEnd {
                    tool_name,
                    result,
                    parent_tool_call_id: None,
                    ..
                } = &event
                    && tool_name == "parent"
                {
                    root_end = Some(result.clone());
                }
                events.push(event);
            }
            run.outcome().await.expect("outcome");
            (events, root_end.expect("parent tool_execution_end"))
        }
    };

    // 1. Basic parent/1, parent/2 with parentToolCallId (root omits it).
    let (events, basic_end) = run_mode("basic").await;
    let root_start = events
        .iter()
        .find_map(|e| match e {
            SessionEvent::ToolExecutionStart {
                tool_name,
                tool_call_id,
                parent_tool_call_id,
                ..
            } if tool_name == "parent" => Some((tool_call_id.clone(), parent_tool_call_id.clone())),
            _ => None,
        })
        .expect("root start");
    assert_eq!(root_start.1, None);
    let nested_ids: Vec<(String, Option<String>)> = events
        .iter()
        .filter_map(|e| match e {
            SessionEvent::ToolExecutionStart {
                tool_name,
                tool_call_id,
                parent_tool_call_id,
                ..
            } if tool_name == "leaf" => Some((tool_call_id.clone(), parent_tool_call_id.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        nested_ids,
        vec![
            (format!("{}/1", root_start.0), Some(root_start.0.clone())),
            (format!("{}/2", root_start.0), Some(root_start.0)),
        ]
    );
    assert_eq!(basic_end.usage.expect("usage").total_tokens, 6);
    assert!((basic_end.usage.expect("usage").cost.total - 1.5).abs() < 1e-9);

    // 2. 257th call omitted while usage still sums across all 257 calls.
    let (_, limits_end) = run_mode("limits").await;
    let nested = limits_end.nested_calls.expect("nested_calls");
    assert!(!nested.complete);
    assert_eq!(nested.calls.len(), 256);
    assert_eq!(limits_end.usage.expect("usage").total_tokens, 257 * 3);
    assert!(
        257.0_f64
            .mul_add(-0.75, limits_end.usage.expect("usage").cost.total)
            .abs()
            < 1e-9
    );

    // 3. 8,193 B per-call, 32,769 B total, and 500 UTF-16 error bounds.
    let (_, bounds_end) = run_mode("arg_bounds").await;
    let nested = bounds_end.nested_calls.expect("nested_calls");
    assert!(!nested.complete);
    assert_eq!(nested.calls[0].arguments, None);
    assert_eq!(nested.calls[0].arguments_bytes, Some(8_193));
    assert!(nested.calls[1].arguments.is_some());
    assert_eq!(nested.calls[5].arguments, None);
    assert_eq!(nested.calls[5].arguments_bytes, Some(7_000));
    let err_text = nested.calls[6].error.as_deref().expect("truncated error");
    assert!(err_text.encode_utf16().count() <= 500);
    assert_eq!(err_text.encode_utf16().count(), 500);

    // 4. Cancelled sequential caller never strands the next queued caller.
    let (_, seq_end) = run_mode("seq_cancel").await;
    let nested = seq_end.nested_calls.expect("nested_calls");
    assert_eq!(nested.calls.len(), 2);

    runtime.dispose().await;
}

struct FailSecondSources {
    armed: std::sync::atomic::AtomicBool,
    calls: std::sync::atomic::AtomicUsize,
    path: Mutex<Option<PathBuf>>,
}

impl ovo_session::Sources for FailSecondSources {
    fn now_ms(&self) -> i64 {
        SystemSources.now_ms()
    }

    fn random_uuid(&self) -> String {
        if self.armed.load(std::sync::atomic::Ordering::SeqCst)
            && self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 1
            && let Some(path) = self.path.lock().expect("path").clone()
        {
            drop(std::fs::rename(&path, path.with_extension("original")));
            drop(std::fs::create_dir(&path));
        }
        SystemSources.random_uuid()
    }

    fn uuid_v7(&self) -> String {
        SystemSources.uuid_v7()
    }
}

/// parity: EXT-BOUNDARY
#[tokio::test]
async fn extension_boundaries() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use futures::StreamExt as _;
    use ovo_ext::{BoundaryDraft, BoundaryResult, CustomMessageDraft};
    use ovo_harness::{PromptOutcome, SessionEvent};
    use ovo_testkit::faux::{
        FauxOptions, FauxResponseStep, faux_assistant_message, faux_provider, faux_text,
    };

    // 1. Preview without disk writes, invalid draft rollback, concurrent leaf change,
    //    aborted run skips agent_before_settle, and valid continuation triggers 1 more run.
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = faux_provider(FauxOptions::default()).expect("faux");

    let mode = Arc::new(Mutex::new("preview_valid"));
    let settle_calls = Arc::new(AtomicUsize::new(0));
    let preview_file_bytes = Arc::new(Mutex::new(None::<Vec<u8>>));
    let target_file = Arc::new(Mutex::new(None::<PathBuf>));
    let continued_once = Arc::new(AtomicBool::new(false));
    let stale_runtime = Arc::new(Mutex::new(None::<Arc<ovo_harness::AgentSession>>));

    let linked = {
        let mode = Arc::clone(&mode);
        let settle_calls = Arc::clone(&settle_calls);
        let preview_file_bytes = Arc::clone(&preview_file_bytes);
        let target_file = Arc::clone(&target_file);
        let continued_once = Arc::clone(&continued_once);
        let stale_runtime = Arc::clone(&stale_runtime);
        ext("boundary", move |r| {
            let mode_turn = Arc::clone(&mode);
            let preview_file_bytes = Arc::clone(&preview_file_bytes);
            let target_file = Arc::clone(&target_file);
            let stale_runtime = Arc::clone(&stale_runtime);
            r.on(Handler::TurnEnd(Box::new(move |_event, state| {
                let mode = *mode_turn.lock().expect("mode");
                let file = target_file.lock().expect("file").clone();
                let preview_file_bytes = Arc::clone(&preview_file_bytes);
                let stale_runtime = Arc::clone(&stale_runtime);
                let already_staged = !state.entries.is_empty();
                Box::pin(async move {
                    if mode == "preview_valid" && !already_staged {
                        if let Some(path) = file {
                            *preview_file_bytes.lock().expect("bytes") = std::fs::read(path).ok();
                        }
                        return Ok(Some(BoundaryResult {
                            entries: Some(vec![BoundaryDraft::Custom {
                                custom_type: "turn_note".to_owned(),
                                data: Some(serde_json::json!({ "ok": true })),
                            }]),
                            continue_run: None,
                        }));
                    }
                    if mode == "invalid_batch" {
                        return Ok(Some(BoundaryResult {
                            entries: Some(vec![
                                BoundaryDraft::Custom {
                                    custom_type: "good_before_bad".to_owned(),
                                    data: None,
                                },
                                BoundaryDraft::ContextEdit {
                                    target_id: "nonexistent-entry".to_owned(),
                                    replacement: None,
                                },
                            ]),
                            continue_run: None,
                        }));
                    }
                    if mode == "stale_leaf" {
                        let session = stale_runtime.lock().expect("session").clone();
                        if let Some(session) = session {
                            session
                                .append_custom_entry("concurrent".to_owned(), None)
                                .await
                                .expect("concurrent append");
                        }
                        return Ok(Some(BoundaryResult {
                            entries: Some(vec![BoundaryDraft::Custom {
                                custom_type: "stale_draft".to_owned(),
                                data: None,
                            }]),
                            continue_run: None,
                        }));
                    }
                    Ok(None)
                })
            })));

            let mode_settle = Arc::clone(&mode);
            let settle_calls = Arc::clone(&settle_calls);
            let continued_once = Arc::clone(&continued_once);
            r.on(Handler::AgentBeforeSettle(Box::new(
                move |_event, _state| {
                    let mode = *mode_settle.lock().expect("mode");
                    let calls = settle_calls.fetch_add(1, Ordering::SeqCst);
                    let continued = Arc::clone(&continued_once);
                    Box::pin(async move {
                        if mode == "continue_once"
                            && calls == 0
                            && !continued.swap(true, Ordering::SeqCst)
                        {
                            return Ok(Some(BoundaryResult {
                                entries: Some(vec![BoundaryDraft::CustomMessage(
                                    CustomMessageDraft {
                                        custom_type: "settle_followup".to_owned(),
                                        content: "keep going".to_owned(),
                                        display: true,
                                        details: None,
                                    },
                                )]),
                                continue_run: Some(true),
                            }));
                        }
                        if mode == "partial_fail" {
                            return Ok(Some(BoundaryResult {
                                entries: Some(vec![
                                    BoundaryDraft::Custom {
                                        custom_type: "entry_one".to_owned(),
                                        data: Some(serde_json::json!({ "n": 1 })),
                                    },
                                    BoundaryDraft::Custom {
                                        custom_type: "entry_two".to_owned(),
                                        data: Some(serde_json::json!({ "n": 2 })),
                                    },
                                ]),
                                continue_run: Some(true),
                            }));
                        }
                        Ok(None)
                    })
                },
            )));
            Ok(())
        })
    };

    let runner = Runner::load(vec![linked]).await;
    let runtime = start_runtime(&temp, &faux, runner.into()).await;
    let session = Arc::clone(runtime.session());
    *stale_runtime.lock().expect("session") = Some(Arc::clone(&session));
    let session_file = session.session_file().expect("session file");
    *target_file.lock().expect("file") = Some(session_file.clone());

    let run_prompt = |text: &str| {
        let session = Arc::clone(&session);
        let text = text.to_owned();
        async move {
            let PromptOutcome::Started(mut run) = session
                .prompt(text, ovo_harness::PromptOptions::default())
                .await
                .expect("prompt")
            else {
                panic!("expected started");
            };
            let mut events = Vec::new();
            while let Some(event) = run.next().await {
                events.push(event);
            }
            let outcome = run.outcome().await;
            (events, outcome)
        }
    };

    // Case A: preview commits after handler returns, file had no turn_note during preview.
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message(vec![faux_text("hi")]),
    ))]);
    let (events, outcome) = run_prompt("hello").await;
    outcome.expect("outcome");
    let during = preview_file_bytes
        .lock()
        .expect("bytes")
        .as_ref()
        .map_or_else(String::new, |b| String::from_utf8_lossy(b).into_owned());
    assert!(
        !during.contains("turn_note"),
        "preview must not write to disk"
    );
    assert!(events.iter().any(|e| matches!(
        e,
        SessionEvent::EntryAppended { entry }
            if entry.get("customType").and_then(serde_json::Value::as_str) == Some("turn_note")
    )));

    // Case B: invalid draft in batch commits zero entries (neither good_before_bad nor invalid).
    *mode.lock().expect("mode") = "invalid_batch";
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message(vec![faux_text("ok")]),
    ))]);
    let (events, outcome) = run_prompt("bad").await;
    outcome.expect("outcome");
    assert!(
        !events.iter().any(|e| matches!(
            e,
            SessionEvent::EntryAppended { entry }
                if entry.get("customType").and_then(serde_json::Value::as_str) == Some("good_before_bad")
        )),
        "invalid batch must commit zero entries"
    );
    let disk = std::fs::read_to_string(&session_file).expect("disk");
    assert!(!disk.contains("good_before_bad"));

    // Case C: concurrent leaf change commits zero entries.
    *mode.lock().expect("mode") = "stale_leaf";
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message(vec![faux_text("ok")]),
    ))]);
    let (events, outcome) = run_prompt("stale").await;
    outcome.expect("outcome");
    assert!(
        !events.iter().any(|e| matches!(
            e,
            SessionEvent::EntryAppended { entry }
                if entry.get("customType").and_then(serde_json::Value::as_str) == Some("stale_draft")
        )),
        "stale leaf change must commit zero entries"
    );

    // Case D: valid continuation triggers exactly 1 more provider run before agent_settled.
    *mode.lock().expect("mode") = "continue_once";
    settle_calls.store(0, Ordering::SeqCst);
    faux.state.lock().expect("state").call_count = 0;
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text("one")]))),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text("two")]))),
    ]);
    let (events, outcome) = run_prompt("cont").await;
    outcome.expect("outcome");
    assert_eq!(faux.state.lock().expect("state").call_count, 2);
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, SessionEvent::AgentSettled { .. }))
            .count(),
        1
    );

    // Case E: aborted run skips agent_before_settle.
    settle_calls.store(0, Ordering::SeqCst);
    *mode.lock().expect("mode") = "abort_test";
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message(vec![faux_text("aborted")]),
    ))]);
    let PromptOutcome::Started(mut abort_run) = session
        .prompt("abort me".to_owned(), ovo_harness::PromptOptions::default())
        .await
        .expect("prompt")
    else {
        panic!("expected started");
    };
    session.abort().await;
    while abort_run.next().await.is_some() {}
    drop(abort_run.outcome().await);
    assert_eq!(settle_calls.load(Ordering::SeqCst), 0);

    *stale_runtime.lock().expect("session") = None;
    runtime.dispose().await;

    // Case F: write failure on entry 2 preserves committed entry 1 with zero extra provider requests.
    let temp2 = tempfile::tempdir().expect("tempdir2");
    let faux2 = faux_provider(FauxOptions::default()).expect("faux2");
    let fail_sources = Arc::new(FailSecondSources {
        armed: AtomicBool::new(false),
        calls: AtomicUsize::new(0),
        path: Mutex::new(None),
    });
    let armed_for_hook = Arc::clone(&fail_sources);
    let partial_ext = ext("partial", move |r| {
        let armed_for_hook = Arc::clone(&armed_for_hook);
        r.on(Handler::AgentBeforeSettle(Box::new(
            move |_event, _state| {
                armed_for_hook.armed.store(true, Ordering::SeqCst);
                Box::pin(async move {
                    Ok(Some(BoundaryResult {
                        entries: Some(vec![
                            BoundaryDraft::Custom {
                                custom_type: "entry_one".to_owned(),
                                data: Some(serde_json::json!({ "n": 1 })),
                            },
                            BoundaryDraft::Custom {
                                custom_type: "entry_two".to_owned(),
                                data: Some(serde_json::json!({ "n": 2 })),
                            },
                        ]),
                        continue_run: Some(true),
                    }))
                })
            },
        )));
        Ok(())
    });
    let runner2 = Runner::load(vec![partial_ext]).await;
    let store2 = SessionStore::new(temp2.path().join("agent"), fail_sources.clone());
    let manager2 = store2
        .create(&temp2.path().to_string_lossy(), CreateOptions::default())
        .expect("session2");
    let mut options2 = AgentSessionOptions::new(
        temp2.path().to_path_buf(),
        super::models_with(&faux2),
        ovo_config::SettingsManager::in_memory(serde_json::Map::new()),
        Arc::new(LocalExecutor::new()),
        Arc::new(super::TokioSpawn),
        fail_sources.clone(),
        temp2.path().to_path_buf(),
    );
    options2.home = temp2.path().join("home");
    options2.extensions = runner2.into();
    let session2 = ovo_harness::AgentSession::new(options2, manager2)
        .await
        .expect("session2");
    let file2 = session2.session_file().expect("file2");
    *fail_sources.path.lock().expect("path") = Some(file2.clone());
    faux2.state.lock().expect("state").call_count = 0;
    faux2.set_responses(vec![
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text("first")]))),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text(
            "unexpected",
        )]))),
    ]);
    let PromptOutcome::Started(mut run2) = session2
        .prompt("go".to_owned(), ovo_harness::PromptOptions::default())
        .await
        .expect("prompt2")
    else {
        panic!("expected started2");
    };
    let mut events2 = Vec::new();
    while let Some(event) = run2.next().await {
        events2.push(event);
    }
    let outcome2 = run2.outcome().await;
    assert!(
        matches!(outcome2, Err(ovo_harness::PromptError::Persist(_))),
        "expected persist error, got {outcome2:?}"
    );
    assert_eq!(faux2.state.lock().expect("state").call_count, 1);
    assert!(events2.iter().any(|e| matches!(
        e,
        SessionEvent::EntryAppended { entry }
            if entry.get("customType").and_then(serde_json::Value::as_str) == Some("entry_one")
    )));
    assert!(!events2.iter().any(|e| matches!(
        e,
        SessionEvent::EntryAppended { entry }
            if entry.get("customType").and_then(serde_json::Value::as_str) == Some("entry_two")
    )));
    let original = std::fs::read_to_string(file2.with_extension("original")).expect("original");
    assert!(original.contains("entry_one"));
    assert!(!original.contains("entry_two"));
    session2.close().await;
}

/// parity: EXT-SEND-MESSAGE
#[tokio::test]
async fn extension_delivery() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use futures::StreamExt as _;
    use ovo_ext::{
        BeforeAgentStartResult, Command, CustomMessageDraft, Delivery, InputAction, SendOptions,
        SendUserOptions, ToolCallDecision,
    };
    use ovo_harness::{PromptOutcome, SessionEvent};
    use ovo_testkit::faux::{
        FauxOptions, FauxResponseStep, faux_assistant_message, faux_provider, faux_text,
        faux_tool_call,
    };

    let cmd_calls = Arc::new(AtomicUsize::new(0));
    let input_seen = Arc::new(Mutex::new(Vec::<String>::new()));
    let sent_during_tool = Arc::new(AtomicBool::new(false));
    let session_slot: Arc<Mutex<Option<Arc<ovo_harness::AgentSession>>>> =
        Arc::new(Mutex::new(None));
    let handled_next = Arc::new(AtomicBool::new(false));

    let linked = {
        let cmd_calls = Arc::clone(&cmd_calls);
        let input_seen = Arc::clone(&input_seen);
        let sent_during_tool = Arc::clone(&sent_during_tool);
        let session_slot = Arc::clone(&session_slot);
        let handled_next = Arc::clone(&handled_next);
        ext("delivery", move |r| {
            let cmd_calls = Arc::clone(&cmd_calls);
            let mut parameters = serde_json::Map::new();
            parameters.insert("type".to_owned(), serde_json::json!("object"));
            parameters.insert("properties".to_owned(), serde_json::json!({}));
            r.register_tool_definition(ovo_ext::ToolDefinition::new(Arc::new(NoopExtTool(
                ovo_ai::types::tool::Tool {
                    name: "noop_tool".to_owned(),
                    description: "no-op tool".to_owned(),
                    parameters,
                    constrained_sampling: None,
                },
            ))))?;
            r.register_command(Command {
                name: "extcmd".to_owned(),
                description: Some("test command".to_owned()),
                handler: Arc::new(move |_args, _ctx| {
                    cmd_calls.fetch_add(1, Ordering::SeqCst);
                    Box::pin(async { Ok(()) })
                }),
            })?;
            let input_seen = Arc::clone(&input_seen);
            let handled_next = Arc::clone(&handled_next);
            r.on(Handler::Input(Box::new(move |event| {
                input_seen.lock().expect("seen").push(event.text);
                let handle = handled_next.swap(false, Ordering::SeqCst);
                Box::pin(async move {
                    if handle {
                        Ok(InputAction::Handled)
                    } else {
                        Ok(InputAction::Continue)
                    }
                })
            })));
            let sent_during_tool = Arc::clone(&sent_during_tool);
            let session_slot = Arc::clone(&session_slot);
            r.on(Handler::ToolCall(Box::new(move |_event| {
                let first = !sent_during_tool.swap(true, Ordering::SeqCst);
                let session = session_slot.lock().expect("slot").clone();
                Box::pin(async move {
                    if first && let Some(session) = session {
                        session
                            .send_message(
                                CustomMessageDraft {
                                    custom_type: "mid_tool_note".to_owned(),
                                    content: "after-tool-result".to_owned(),
                                    display: true,
                                    details: None,
                                },
                                SendOptions {
                                    trigger_turn: false,
                                    deliver_as: None,
                                },
                            )
                            .await
                            .expect("mid-tool send_message");
                        // Reentrant followUp via send_user_message must not deadlock.
                        let queued = session
                            .send_user_message(
                                "reentrant follow".to_owned(),
                                Vec::new(),
                                SendUserOptions {
                                    deliver_as: Some(Delivery::FollowUp),
                                    expand_templates: false,
                                },
                            )
                            .await
                            .expect("reentrant send_user_message");
                        assert!(matches!(queued, PromptOutcome::Queued { .. }));
                    }
                    Ok(ToolCallDecision::Allow)
                })
            })));
            r.on(Handler::BeforeAgentStart(Box::new(|event| {
                let prompt = event.prompt.clone();
                Box::pin(async move {
                    if prompt == "real_run" {
                        Ok(BeforeAgentStartResult {
                            messages: vec![CustomMessageDraft {
                                custom_type: "before_start_msg".to_owned(),
                                content: "after-next-turn".to_owned(),
                                display: true,
                                details: None,
                            }],
                            ..BeforeAgentStartResult::default()
                        })
                    } else {
                        Ok(BeforeAgentStartResult::default())
                    }
                })
            })));
            Ok(())
        })
    };

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = faux_provider(FauxOptions::default()).expect("faux");
    let runner = Runner::load(vec![linked]).await;
    let runtime = start_runtime(&temp, &faux, runner.into()).await;
    let session = Arc::clone(runtime.session());
    *session_slot.lock().expect("slot") = Some(Arc::clone(&session));

    // 1. Streaming send_message(trigger_turn=false) appends AFTER last toolResult without splitting pairs.
    let mut tc_msg = faux_assistant_message(vec![faux_tool_call(
        "noop_tool",
        serde_json::Map::new(),
        None,
    )]);
    tc_msg.stop_reason = ovo_ai::types::content::StopReason::ToolUse;
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(tc_msg)),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text(
            "after-tool",
        )]))),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text(
            "after-follow",
        )]))),
    ]);
    let PromptOutcome::Started(mut run) = session
        .prompt(
            "call tool".to_owned(),
            ovo_harness::PromptOptions::default(),
        )
        .await
        .expect("prompt")
    else {
        panic!("expected started");
    };
    while run.next().await.is_some() {}
    run.outcome().await.expect("outcome");

    let entries = session
        .read_session(|m| {
            m.session()
                .branch_path(None)
                .iter()
                .map(|e| e.as_map().clone())
                .collect::<Vec<_>>()
        })
        .await
        .expect("entries");
    let call_idx = entries
        .iter()
        .position(|e| {
            e.get("type").and_then(serde_json::Value::as_str) == Some("message")
                && e.get("message")
                    .and_then(|m| m.get("role"))
                    .and_then(serde_json::Value::as_str)
                    == Some("assistant")
        })
        .expect("assistant toolCall");
    let result_idx = entries
        .iter()
        .position(|e| {
            e.get("type").and_then(serde_json::Value::as_str) == Some("message")
                && e.get("message")
                    .and_then(|m| m.get("role"))
                    .and_then(serde_json::Value::as_str)
                    == Some("toolResult")
        })
        .expect("toolResult");
    let note_idx = entries
        .iter()
        .position(|e| {
            e.get("type").and_then(serde_json::Value::as_str) == Some("custom_message")
                && e.get("customType").and_then(serde_json::Value::as_str) == Some("mid_tool_note")
        })
        .expect("mid_tool_note");
    assert_eq!(
        result_idx,
        call_idx + 1,
        "toolCall/toolResult pair must stay adjacent"
    );
    assert!(
        note_idx > result_idx,
        "mid_tool_note must follow toolResult"
    );

    // 2. Delivery::NextTurn stays queued on Handled input, then inserts ONCE before before_agent_start.
    session
        .send_message(
            CustomMessageDraft {
                custom_type: "next_turn_msg".to_owned(),
                content: "queued-for-next".to_owned(),
                display: true,
                details: None,
            },
            SendOptions {
                trigger_turn: false,
                deliver_as: Some(Delivery::NextTurn),
            },
        )
        .await
        .expect("next_turn");
    handled_next.store(true, Ordering::SeqCst);
    let outcome = session
        .prompt("skip me".to_owned(), ovo_harness::PromptOptions::default())
        .await
        .expect("handled prompt");
    assert!(matches!(outcome, PromptOutcome::Handled));

    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message(vec![faux_text("ok1")]),
    ))]);
    let PromptOutcome::Started(mut run2) = session
        .prompt("real_run".to_owned(), ovo_harness::PromptOptions::default())
        .await
        .expect("real_run")
    else {
        panic!("expected started");
    };
    let mut events2 = Vec::new();
    while let Some(ev) = run2.next().await {
        events2.push(ev);
    }
    run2.outcome().await.expect("outcome2");
    let custom_order: Vec<String> = events2
        .iter()
        .filter_map(|e| match e {
            SessionEvent::MessageStart { message } => {
                let raw = serde_json::to_value(message).ok()?;
                (raw.get("role").and_then(serde_json::Value::as_str) == Some("custom"))
                    .then(|| {
                        raw.get("customType")
                            .and_then(serde_json::Value::as_str)
                            .map(str::to_owned)
                    })
                    .flatten()
            }
            _ => None,
        })
        .collect();
    assert_eq!(custom_order, vec!["next_turn_msg", "before_start_msg"]);

    // Subsequent prompt must NOT repeat next_turn_msg.
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message(vec![faux_text("ok2")]),
    ))]);
    let PromptOutcome::Started(mut run3) = session
        .prompt("third".to_owned(), ovo_harness::PromptOptions::default())
        .await
        .expect("third")
    else {
        panic!("expected started");
    };
    while run3.next().await.is_some() {}
    run3.outcome().await.expect("outcome3");
    let next_turn_count = session
        .read_session(|m| {
            m.session()
                .branch_path(None)
                .iter()
                .filter(|e| {
                    e.as_map()
                        .get("customType")
                        .and_then(serde_json::Value::as_str)
                        == Some("next_turn_msg")
                })
                .count()
        })
        .await
        .expect("count");
    assert_eq!(next_turn_count, 1);

    // 3. send_user_message defaults expand_templates = false (input hooks run, /extcmd not invoked).
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message(vec![faux_text("literal")]),
    ))]);
    let PromptOutcome::Started(mut run4) = session
        .send_user_message(
            "/extcmd arg".to_owned(),
            Vec::new(),
            SendUserOptions::default(),
        )
        .await
        .expect("send_user_message default")
    else {
        panic!("expected started literal");
    };
    while run4.next().await.is_some() {}
    run4.outcome().await.expect("outcome4");
    assert_eq!(cmd_calls.load(Ordering::SeqCst), 0);
    assert!(
        input_seen
            .lock()
            .expect("seen")
            .iter()
            .any(|t| t == "/extcmd arg")
    );

    // Explicit expand_templates = true invokes /extcmd.
    let expanded = session
        .send_user_message(
            "/extcmd arg".to_owned(),
            Vec::new(),
            SendUserOptions {
                deliver_as: None,
                expand_templates: true,
            },
        )
        .await
        .expect("send_user_message expanded");
    assert!(matches!(expanded, PromptOutcome::Handled));
    assert_eq!(cmd_calls.load(Ordering::SeqCst), 1);

    *session_slot.lock().expect("slot") = None;
    runtime.dispose().await;
}

struct NoopExtTool(ovo_ai::types::tool::Tool);

impl ovo_ext::ExtensionTool for NoopExtTool {
    fn tool(&self) -> &ovo_ai::types::tool::Tool {
        &self.0
    }

    fn label(&self) -> &str {
        &self.0.name
    }

    fn execute(
        &self,
        _call: ovo_agent::ToolCallRequest,
        _ctx: ovo_ext::ExtensionToolContext,
    ) -> ovo_agent::ToolRun {
        Box::pin(futures::stream::once(async {
            ovo_agent::ToolRunEvent::Finished(Ok(ovo_agent::AgentToolResult::text("ok")))
        }))
    }
}

/// parity: EXT-UI
#[tokio::test]
async fn extension_ui_modes() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ovo_ext::{
        ConfirmRequest, EditorRequest, ExtensionUi, InputRequest, Mode, NotifyKind, ObserveItem,
        ObservedEvent, SelectRequest, TrustUi, UiPromptKind, WidgetPlacement,
    };
    use tokio::sync::Notify;

    struct RecordingUi {
        calls: AtomicUsize,
        gate: Arc<Notify>,
    }

    impl TrustUi for RecordingUi {
        fn has_ui(&self) -> bool {
            true
        }

        fn confirm(&self, _req: ConfirmRequest) -> BoxFuture<'_, Option<bool>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let gate = Arc::clone(&self.gate);
            Box::pin(async move {
                gate.notified().await;
                Some(true)
            })
        }

        fn notify(&self, _message: String, _kind: NotifyKind) {
            self.calls.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl ExtensionUi for RecordingUi {
        fn select(&self, _req: SelectRequest) -> BoxFuture<'_, Option<String>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let gate = Arc::clone(&self.gate);
            Box::pin(async move {
                gate.notified().await;
                Some("chosen".to_owned())
            })
        }

        fn input(&self, _req: InputRequest) -> BoxFuture<'_, Option<String>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Some("typed".to_owned()) })
        }

        fn editor(&self, _req: EditorRequest) -> BoxFuture<'_, Option<String>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Some("edited".to_owned()) })
        }

        fn set_status(&self, _key: String, _text: Option<String>) {
            self.calls.fetch_add(1, Ordering::SeqCst);
        }

        fn set_widget(
            &self,
            _key: String,
            _lines: Option<Vec<String>>,
            _placement: Option<WidgetPlacement>,
        ) {
            self.calls.fetch_add(1, Ordering::SeqCst);
        }

        fn set_title(&self, _title: String) {
            self.calls.fetch_add(1, Ordering::SeqCst);
        }

        fn set_editor_text(&self, _text: String) {
            self.calls.fetch_add(1, Ordering::SeqCst);
        }
    }

    let make_session = |mode: Mode, live: Arc<RecordingUi>| async move {
        let temp = tempfile::tempdir().expect("tempdir");
        let faux = super::provider();
        let runner = Runner::empty();
        let store = SessionStore::new(temp.path().join("agent"), super::sources());
        let manager = store
            .create(&temp.path().to_string_lossy(), CreateOptions::default())
            .expect("session");
        let mut options = AgentSessionOptions::new(
            temp.path().to_path_buf(),
            super::models_with(&faux),
            ovo_config::SettingsManager::in_memory(serde_json::Map::new()),
            Arc::new(LocalExecutor::new()),
            Arc::new(super::TokioSpawn),
            super::sources(),
            temp.path().to_path_buf(),
        );
        options.home = temp.path().join("home");
        options.mode = mode;
        options.ui = live;
        options.extensions = runner.into();
        let session = Arc::new(
            ovo_harness::AgentSession::new(options, manager)
                .await
                .expect("session"),
        );
        (temp, session)
    };

    // 1. Print and Json modes force has_ui=false and zero underlying UI calls.
    for mode in [Mode::Print, Mode::Json] {
        let live = Arc::new(RecordingUi {
            calls: AtomicUsize::new(0),
            gate: Arc::new(Notify::new()),
        });
        let (_temp, session) = make_session(mode, Arc::clone(&live)).await;
        let ctx = session.command_context();
        assert!(!ctx.has_ui());
        let ui = ctx.ui();
        assert!(!ui.has_ui());
        assert_eq!(
            ui.confirm(ConfirmRequest {
                title: "t".to_owned(),
                message: "m".to_owned(),
                timeout: None,
            })
            .await,
            None
        );
        assert_eq!(
            ui.select(SelectRequest {
                title: "t".to_owned(),
                options: vec!["a".to_owned()],
                timeout: None,
            })
            .await,
            None
        );
        assert_eq!(
            ui.input(InputRequest {
                title: "t".to_owned(),
                placeholder: None,
                timeout: None,
            })
            .await,
            None
        );
        assert_eq!(
            ui.editor(EditorRequest {
                title: "t".to_owned(),
                prefill: None,
            })
            .await,
            None
        );
        ui.notify("hi".to_owned(), NotifyKind::Info);
        ui.set_status("k".to_owned(), Some("v".to_owned()));
        ui.set_widget("k".to_owned(), Some(vec!["w".to_owned()]), None);
        ui.set_title("title".to_owned());
        ui.set_editor_text("draft".to_owned());
        assert_eq!(live.calls.load(Ordering::SeqCst), 0);
        session.close().await;
    }

    // 2. Overlapping dialogs emit exactly one UiPromptStart and one UiPromptEnd at depth 0,
    //    even when the inner dialog is dropped/cancelled before the outer finishes.
    let outer_gate = Arc::new(Notify::new());
    let live = Arc::new(RecordingUi {
        calls: AtomicUsize::new(0),
        gate: Arc::clone(&outer_gate),
    });
    let (_temp, session) = make_session(Mode::Rpc, Arc::clone(&live)).await;
    let mut observer = session.extensions().observe(16);
    let ctx = session.command_context();
    assert!(ctx.has_ui());
    let ui = ctx.ui();

    let mut outer = ui.confirm(ConfirmRequest {
        title: "outer".to_owned(),
        message: "m".to_owned(),
        timeout: None,
    });
    let waker = futures::task::noop_waker();
    let mut cx = std::task::Context::from_waker(&waker);
    assert!(outer.as_mut().poll(&mut cx).is_pending());
    {
        let mut inner = ui.select(SelectRequest {
            title: "inner".to_owned(),
            options: vec!["a".to_owned()],
            timeout: None,
        });
        assert!(inner.as_mut().poll(&mut cx).is_pending());
        // Cancel inner while outer remains open -> depth stays 1, no UiPromptEnd yet.
    }
    assert_eq!(
        observer.next().await,
        Some(ObserveItem::Event(ObservedEvent::UiPromptStart {
            kind: UiPromptKind::Confirm,
        }))
    );
    outer_gate.notify_waiters();
    assert_eq!(outer.await, Some(true));
    assert_eq!(
        observer.next().await,
        Some(ObserveItem::Event(ObservedEvent::UiPromptEnd {
            kind: UiPromptKind::Confirm,
        }))
    );
    session.close().await;
    drop(ui);
    drop(ctx);
    drop(session);
    assert_eq!(observer.next().await, None);
}

fn empty_object_tool(name: &str, description: &str) -> ovo_ai::types::tool::Tool {
    let mut parameters = serde_json::Map::new();
    parameters.insert("type".to_owned(), serde_json::json!("object"));
    parameters.insert("properties".to_owned(), serde_json::json!({}));
    ovo_ai::types::tool::Tool {
        name: name.to_owned(),
        description: description.to_owned(),
        parameters,
        constrained_sampling: None,
    }
}

struct SimpleTool {
    decl: ovo_ai::types::tool::Tool,
    usage: Option<ovo_ai::types::usage::Usage>,
}

impl ovo_ext::ExtensionTool for SimpleTool {
    fn tool(&self) -> &ovo_ai::types::tool::Tool {
        &self.decl
    }

    fn label(&self) -> &str {
        &self.decl.name
    }

    fn execute(
        &self,
        _call: ovo_agent::ToolCallRequest,
        _ctx: ovo_ext::ExtensionToolContext,
    ) -> ovo_agent::ToolRun {
        let mut result = ovo_agent::AgentToolResult::text(format!("ok:{}", self.decl.name));
        result.usage = self.usage;
        Box::pin(futures::stream::once(async move {
            ovo_agent::ToolRunEvent::Finished(Ok(result))
        }))
    }
}

async fn run_prompt_collect(
    session: &Arc<ovo_harness::AgentSession>,
    text: &str,
) -> (
    Vec<ovo_harness::SessionEvent>,
    Result<(), ovo_harness::PromptError>,
) {
    use futures::StreamExt as _;
    let ovo_harness::PromptOutcome::Started(mut run) = session
        .prompt(text.to_owned(), ovo_harness::PromptOptions::default())
        .await
        .expect("prompt started")
    else {
        panic!("expected PromptOutcome::Started");
    };
    let mut events = Vec::new();
    while let Some(event) = run.next().await {
        events.push(event);
    }
    (events, run.outcome().await)
}

async fn start_custom_runtime(
    cwd: &std::path::Path,
    faux: &FauxProvider,
    runner: RunnerBinding,
    tools: ovo_harness::tools::ToolsOption,
    exclude_tools: Vec<String>,
) -> AgentSessionRuntime {
    struct CustomFactory {
        cwd: PathBuf,
        models: Arc<ovo_ai::models::Models>,
        runner: RunnerBinding,
        tools: ovo_harness::tools::ToolsOption,
        exclude_tools: Vec<String>,
    }
    impl SessionFactory for CustomFactory {
        fn create(
            &self,
            request: SessionRequest,
        ) -> BoxFuture<'_, Result<ovo_harness::CreatedSession, ovo_harness::FactoryError>> {
            Box::pin(async move {
                let mut options = AgentSessionOptions::new(
                    request.cwd,
                    Arc::clone(&self.models),
                    ovo_config::SettingsManager::in_memory(serde_json::Map::new()),
                    Arc::new(LocalExecutor::new()),
                    Arc::new(super::TokioSpawn),
                    super::sources(),
                    self.cwd.clone(),
                );
                options.home = options.cwd.join("home");
                options.extensions = self.runner.clone();
                options.tools = self.tools.clone();
                options.exclude_tools = self.exclude_tools.clone();
                let session = ovo_harness::AgentSession::new(options, request.manager).await?;
                Ok(ovo_harness::CreatedSession::new(session, Vec::new()))
            })
        }
    }
    let store = SessionStore::new(cwd.join("agent"), super::sources());
    let manager = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    AgentSessionRuntime::start(
        store,
        Arc::new(CustomFactory {
            cwd: cwd.to_path_buf(),
            models: super::models_with(faux),
            runner,
            tools,
            exclude_tools,
        }),
        SessionRequest::new(cwd.to_path_buf(), manager),
    )
    .await
    .expect("runtime start")
}

fn register_exposure_fixture(r: &mut Registrar) -> Result<(), ExtensionError> {
    use ovo_ext::{LoadoutUpdate, ToolDefinition, ToolExposure};

    let mut inactive = ToolDefinition::new(Arc::new(SimpleTool {
        decl: empty_object_tool("inactive_tool", "inactive"),
        usage: None,
    }));
    inactive.default_active = false;
    r.register_tool_definition(inactive)?;

    let mut codemode = ToolDefinition::new(Arc::new(SimpleTool {
        decl: empty_object_tool("codemode_tool", "codemode"),
        usage: None,
    }));
    codemode.exposure = ToolExposure::Codemode;
    r.register_tool_definition(codemode)?;

    let mut deferred = ToolDefinition::new(Arc::new(SimpleTool {
        decl: empty_object_tool("deferred_tool", "deferred"),
        usage: None,
    }));
    deferred.exposure = ToolExposure::Deferred;
    r.register_tool_definition(deferred)?;

    let mut hidden = ToolDefinition::new(Arc::new(SimpleTool {
        decl: empty_object_tool("hidden_tool", "hidden"),
        usage: None,
    }));
    hidden.exposure = ToolExposure::Hidden;
    hidden.prompt_snippet = Some("HIDDEN_SNIPPET_MARKER".to_owned());
    hidden.prompt_guidelines = vec!["HIDDEN_GUIDELINE_MARKER".to_owned()];
    r.register_tool_definition(hidden)?;

    let mut hidden_decl = ToolDefinition::new(Arc::new(SimpleTool {
        decl: empty_object_tool("hidden_decl_tool", "hidden decl"),
        usage: None,
    }));
    hidden_decl.prompt_snippet = Some("DECL_HIDDEN_SNIPPET_MARKER".to_owned());
    hidden_decl.prompt_guidelines = vec!["DECL_HIDDEN_GUIDELINE_MARKER".to_owned()];
    r.register_tool_definition(hidden_decl)?;

    let mut hider = ToolDefinition::new(Arc::new(SimpleTool {
        decl: empty_object_tool("hider_tool", "hider"),
        usage: None,
    }));
    hider.prepare_loadout = Some(Arc::new(|_| LoadoutUpdate {
        descriptions: std::collections::BTreeMap::new(),
        hidden_declarations: vec!["hidden_decl_tool".to_owned()],
    }));
    r.register_tool_definition(hider)
}

/// parity: EXT-TOOL-HOOKS
#[tokio::test]
async fn extension_tool_exposure_and_default_active() {
    use ovo_ext::{ToolDefinition, ToolExposure};
    use ovo_testkit::faux::FauxResponseStep;

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = super::provider();
    let runner = Runner::load(vec![ext("exposure", register_exposure_fixture)]).await;
    let runtime = start_custom_runtime(
        temp.path(),
        &faux,
        runner.into(),
        ovo_harness::tools::ToolsOption::Default,
        Vec::new(),
    )
    .await;
    let session = Arc::clone(runtime.session());

    let active = session.active_tool_names();
    for forbidden in [
        "inactive_tool",
        "codemode_tool",
        "deferred_tool",
        "hidden_tool",
    ] {
        assert!(
            !active.iter().any(|n| n == forbidden),
            "{forbidden} should not be active on startup: {active:?}"
        );
    }
    let prompt = session.system_prompt();
    for marker in [
        "HIDDEN_SNIPPET_MARKER",
        "HIDDEN_GUIDELINE_MARKER",
        "DECL_HIDDEN_SNIPPET_MARKER",
        "DECL_HIDDEN_GUIDELINE_MARKER",
    ] {
        assert!(
            !prompt.contains(marker),
            "system prompt leaked {marker}: {prompt}"
        );
    }

    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        ovo_testkit::faux::faux_assistant_message(vec![ovo_testkit::faux::faux_text("ok")]),
    ))]);
    let (_, outcome) = run_prompt_collect(&session, "inspect tools").await;
    outcome.expect("outcome");
    let added: Vec<String> = session
        .messages()
        .iter()
        .filter_map(|m| match m {
            ovo_agent::AgentMessage::System(sys) => sys.tools_added.clone(),
            _ => None,
        })
        .flatten()
        .map(|t| t.name)
        .collect();
    for forbidden in [
        "inactive_tool",
        "codemode_tool",
        "deferred_tool",
        "hidden_tool",
        "hidden_decl_tool",
    ] {
        assert!(
            !added.iter().any(|n| n == forbidden),
            "{forbidden} should not be declared in toolsAdded: {added:?}"
        );
    }

    let mut dyn_cm = ToolDefinition::new(Arc::new(SimpleTool {
        decl: empty_object_tool("dyn_codemode", "dyn cm"),
        usage: None,
    }));
    dyn_cm.exposure = ToolExposure::Codemode;
    session
        .command_context()
        .replace_tools("dyn", vec![dyn_cm])
        .await
        .expect("replace_tools");
    assert!(
        !session
            .active_tool_names()
            .iter()
            .any(|n| n == "dyn_codemode"),
        "replace_tools must not activate codemode tools"
    );
    runtime.dispose().await;
}

/// parity: TOOL-NESTED
#[tokio::test]
async fn extension_nested_callable_filtering() {
    use ovo_ext::{
        ExecuteToolOptions, ExtensionTool, ExtensionToolContext, ToolDefinition, ToolExposure,
    };
    use ovo_testkit::faux::{FauxResponseStep, faux_assistant_message, faux_text, faux_tool_call};

    struct InspectorTool {
        decl: ovo_ai::types::tool::Tool,
        seen_tools: Arc<Mutex<Vec<String>>>,
        call_results: Arc<Mutex<Vec<(String, bool, String)>>>,
    }
    impl ExtensionTool for InspectorTool {
        fn tool(&self) -> &ovo_ai::types::tool::Tool {
            &self.decl
        }
        fn label(&self) -> &str {
            &self.decl.name
        }
        fn execute(
            &self,
            _call: ovo_agent::ToolCallRequest,
            ctx: ExtensionToolContext,
        ) -> ovo_agent::ToolRun {
            let seen_tools = Arc::clone(&self.seen_tools);
            let call_results = Arc::clone(&self.call_results);
            Box::pin(futures::stream::once(async move {
                let names: Vec<String> = ctx.tools().into_iter().map(|t| t.name).collect();
                *seen_tools.lock().expect("seen") = names;
                for target in ["bash", "hidden_tool", "model_only_tool", "excluded_tool"] {
                    let res = ctx
                        .execute_tool(target, serde_json::json!({}), ExecuteToolOptions::default())
                        .await
                        .expect("nested outcome");
                    let text = ovo_ai::text::content_text_blocks(
                        &res.result
                            .content
                            .iter()
                            .filter_map(|b| match b {
                                ovo_ai::types::content::UserContentBlock::Text(t) => Some(
                                    ovo_ai::types::content::AssistantContentBlock::Text(t.clone()),
                                ),
                                _ => None,
                            })
                            .collect::<Vec<_>>(),
                        "",
                    );
                    call_results.lock().expect("results").push((
                        target.to_owned(),
                        res.is_error,
                        text,
                    ));
                }
                ovo_agent::ToolRunEvent::Finished(Ok(ovo_agent::AgentToolResult::text("done")))
            }))
        }
    }

    let seen_tools = Arc::new(Mutex::new(Vec::new()));
    let call_results = Arc::new(Mutex::new(Vec::new()));
    let seen_for_ext = Arc::clone(&seen_tools);
    let results_for_ext = Arc::clone(&call_results);
    let runner = Runner::load(vec![ext("callable", move |r| {
        for (name, exposure) in [
            ("codemode_tool", ToolExposure::Codemode),
            ("deferred_tool", ToolExposure::Deferred),
            ("hidden_tool", ToolExposure::Hidden),
            ("model_only_tool", ToolExposure::ModelOnly),
            ("excluded_tool", ToolExposure::Direct),
        ] {
            let mut def = ToolDefinition::new(Arc::new(SimpleTool {
                decl: empty_object_tool(name, name),
                usage: None,
            }));
            def.exposure = exposure;
            r.register_tool_definition(def)?;
        }
        r.register_tool_definition(ToolDefinition::new(Arc::new(InspectorTool {
            decl: empty_object_tool("inspector", "inspector"),
            seen_tools: Arc::clone(&seen_for_ext),
            call_results: Arc::clone(&results_for_ext),
        })))
    })])
    .await;

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = super::provider();
    let runtime = start_custom_runtime(
        temp.path(),
        &faux,
        runner.into(),
        ovo_harness::tools::ToolsOption::NoBuiltin,
        vec!["excluded_tool".to_owned()],
    )
    .await;
    let session = Arc::clone(runtime.session());
    let mut call_msg = faux_assistant_message(vec![faux_tool_call(
        "inspector",
        serde_json::Map::new(),
        None,
    )]);
    call_msg.stop_reason = ovo_ai::types::content::StopReason::ToolUse;
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(call_msg)),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text("ok")]))),
    ]);
    let (_, outcome) = run_prompt_collect(&session, "go").await;
    outcome.expect("outcome");

    let seen = seen_tools.lock().expect("seen").clone();
    for expected in ["inspector", "codemode_tool", "deferred_tool"] {
        assert!(
            seen.iter().any(|n| n == expected),
            "missing {expected}: {seen:?}"
        );
    }
    for forbidden in [
        "bash",
        "read",
        "hidden_tool",
        "model_only_tool",
        "excluded_tool",
    ] {
        assert!(
            !seen.iter().any(|n| n == forbidden),
            "forbidden tool exposed in ctx.tools(): {forbidden} in {seen:?}"
        );
    }
    for (target, is_error, text) in call_results.lock().expect("results").iter() {
        assert!(*is_error, "{target} should fail as not found");
        assert!(
            text.contains(&format!("Tool {target} not found")),
            "unexpected error for {target}: {text}"
        );
    }
    runtime.dispose().await;
}

/// parity: TOOL-NESTED
#[tokio::test]
async fn extension_nested_abort_propagates() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use futures::StreamExt as _;
    use ovo_ext::{ExecuteToolOptions, ExtensionTool, ExtensionToolContext, ToolDefinition};
    use ovo_harness::{PromptOutcome, SessionEvent};
    use ovo_testkit::faux::{FauxResponseStep, faux_assistant_message, faux_text, faux_tool_call};

    struct SlowLeaf {
        decl: ovo_ai::types::tool::Tool,
        cancelled: Arc<AtomicBool>,
    }
    impl ExtensionTool for SlowLeaf {
        fn tool(&self) -> &ovo_ai::types::tool::Tool {
            &self.decl
        }
        fn label(&self) -> &str {
            &self.decl.name
        }
        fn execute(
            &self,
            call: ovo_agent::ToolCallRequest,
            _ctx: ExtensionToolContext,
        ) -> ovo_agent::ToolRun {
            let cancelled = Arc::clone(&self.cancelled);
            Box::pin(futures::stream::once(async move {
                call.signal.cancelled().await;
                cancelled.store(true, Ordering::SeqCst);
                ovo_agent::ToolRunEvent::Finished(Ok(ovo_agent::AgentToolResult::text("aborted")))
            }))
        }
    }
    struct Caller(ovo_ai::types::tool::Tool);
    impl ExtensionTool for Caller {
        fn tool(&self) -> &ovo_ai::types::tool::Tool {
            &self.0
        }
        fn label(&self) -> &str {
            &self.0.name
        }
        fn execute(
            &self,
            _call: ovo_agent::ToolCallRequest,
            ctx: ExtensionToolContext,
        ) -> ovo_agent::ToolRun {
            Box::pin(futures::stream::once(async move {
                let res = ctx
                    .execute_tool(
                        "slow_leaf",
                        serde_json::json!({}),
                        ExecuteToolOptions::default(),
                    )
                    .await;
                match res {
                    Ok(outcome) => ovo_agent::ToolRunEvent::Finished(Ok(outcome.result)),
                    Err(e) => ovo_agent::ToolRunEvent::Finished(Err(ovo_agent::ToolError::new(
                        e.to_string(),
                    ))),
                }
            }))
        }
    }

    let cancelled = Arc::new(AtomicBool::new(false));
    let cancelled_for_ext = Arc::clone(&cancelled);
    let runner = Runner::load(vec![ext("abort_nested", move |r| {
        r.register_tool_definition(ToolDefinition::new(Arc::new(SlowLeaf {
            decl: empty_object_tool("slow_leaf", "slow"),
            cancelled: Arc::clone(&cancelled_for_ext),
        })))?;
        r.register_tool_definition(ToolDefinition::new(Arc::new(Caller(empty_object_tool(
            "caller", "caller",
        )))))
    })])
    .await;
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = super::provider();
    let runtime = start_custom_runtime(
        temp.path(),
        &faux,
        runner.into(),
        ovo_harness::tools::ToolsOption::NoBuiltin,
        Vec::new(),
    )
    .await;
    let session = Arc::clone(runtime.session());
    let mut call_msg =
        faux_assistant_message(vec![faux_tool_call("caller", serde_json::Map::new(), None)]);
    call_msg.stop_reason = ovo_ai::types::content::StopReason::ToolUse;
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(call_msg)),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text("done")]))),
    ]);
    let PromptOutcome::Started(mut run) = session
        .prompt("go".to_owned(), ovo_harness::PromptOptions::default())
        .await
        .expect("prompt")
    else {
        panic!("expected started");
    };
    let finished = time::timeout(Duration::from_secs(3), async {
        while let Some(event) = run.next().await {
            if matches!(event, SessionEvent::ToolExecutionStart { ref tool_name, .. } if tool_name == "slow_leaf") {
                session.abort().await;
            }
        }
        drop(run.outcome().await);
    })
    .await;
    assert!(
        finished.is_ok(),
        "nested call did not observe session abort"
    );
    assert!(
        cancelled.load(Ordering::SeqCst),
        "slow_leaf signal was not cancelled"
    );
    runtime.dispose().await;
}

/// parity: TOOL-NESTED
#[tokio::test]
async fn extension_nested_error_preserves_calls_and_usage() {
    use ovo_ai::types::usage::{Usage, UsageCost};
    use ovo_ext::{ExecuteToolOptions, ExtensionTool, ExtensionToolContext, ToolDefinition};
    use ovo_harness::SessionEvent;
    use ovo_testkit::faux::{FauxResponseStep, faux_assistant_message, faux_text, faux_tool_call};

    struct FailingParent(ovo_ai::types::tool::Tool);
    impl ExtensionTool for FailingParent {
        fn tool(&self) -> &ovo_ai::types::tool::Tool {
            &self.0
        }
        fn label(&self) -> &str {
            &self.0.name
        }
        fn execute(
            &self,
            _call: ovo_agent::ToolCallRequest,
            ctx: ExtensionToolContext,
        ) -> ovo_agent::ToolRun {
            Box::pin(futures::stream::once(async move {
                drop(
                    ctx.execute_tool(
                        "billed_leaf",
                        serde_json::json!({}),
                        ExecuteToolOptions::default(),
                    )
                    .await,
                );
                ovo_agent::ToolRunEvent::Finished(Err(ovo_agent::ToolError::new("boom")))
            }))
        }
    }

    let leaf_usage = Usage {
        input: 2,
        output: 3,
        cache_read: 0,
        cache_write: 0,
        total_tokens: 5,
        cost: UsageCost {
            input: 0.25,
            output: 0.5,
            cache_read: 0.0,
            cache_write: 0.0,
            total: 0.75,
            total_from_provider: None,
        },
        reasoning: None,
        cache_write1h: None,
        image_output: None,
    };
    let runner = Runner::load(vec![ext("fail_parent", move |r| {
        r.register_tool_definition(ToolDefinition::new(Arc::new(SimpleTool {
            decl: empty_object_tool("billed_leaf", "billed"),
            usage: Some(leaf_usage),
        })))?;
        r.register_tool_definition(ToolDefinition::new(Arc::new(FailingParent(
            empty_object_tool("fail_parent", "fail parent"),
        ))))
    })])
    .await;
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = super::provider();
    let runtime = start_custom_runtime(
        temp.path(),
        &faux,
        runner.into(),
        ovo_harness::tools::ToolsOption::NoBuiltin,
        Vec::new(),
    )
    .await;
    let session = Arc::clone(runtime.session());
    let mut call_msg = faux_assistant_message(vec![faux_tool_call(
        "fail_parent",
        serde_json::Map::new(),
        None,
    )]);
    call_msg.stop_reason = ovo_ai::types::content::StopReason::ToolUse;
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(call_msg)),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text("after")]))),
    ]);
    let (events, outcome) = run_prompt_collect(&session, "run").await;
    outcome.expect("outcome");
    let root_end = events
        .iter()
        .find_map(|e| match e {
            SessionEvent::ToolExecutionEnd {
                tool_name,
                result,
                is_error,
                parent_tool_call_id: None,
                ..
            } if tool_name == "fail_parent" => Some((result.clone(), *is_error)),
            _ => None,
        })
        .expect("root tool end");
    assert!(root_end.1, "failed root must remain is_error=true");
    assert_eq!(root_end.0.nested_calls.expect("nestedCalls").calls.len(), 1);
    assert_eq!(root_end.0.usage.expect("nested usage").total_tokens, 5);
    let stats = session.session_stats().await.expect("stats");
    assert!(
        stats.tokens.total >= 5,
        "stats lost nested usage: {stats:?}"
    );
    let file = session.session_file().expect("file");
    runtime.dispose().await;
    let jsonl = std::fs::read_to_string(file).expect("jsonl");
    assert!(
        jsonl.contains("billed_leaf"),
        "persisted toolResult lost nestedCalls"
    );
}

/// parity: EXT-BOUNDARY
#[tokio::test]
async fn extension_boundary_turn_end_persist_and_pending() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use ovo_ext::{BoundaryDraft, BoundaryResult, CustomMessageDraft, SendOptions};
    use ovo_testkit::faux::{FauxResponseStep, faux_assistant_message, faux_text, faux_tool_call};

    // Part A: pending_messages populated and custom message sent inside TurnEnd flushed for next turn.
    let saw_pending = Arc::new(Mutex::new(Vec::<String>::new()));
    let session_slot: Arc<Mutex<Option<Arc<ovo_harness::AgentSession>>>> =
        Arc::new(Mutex::new(None));
    let sent_in_turn_end = Arc::new(AtomicBool::new(false));
    let saw_pending_ext = Arc::clone(&saw_pending);
    let slot_ext = Arc::clone(&session_slot);
    let sent_ext = Arc::clone(&sent_in_turn_end);
    let runner = Runner::load(vec![ext("turn_pending", move |r| {
        r.register_tool_definition(ovo_ext::ToolDefinition::new(Arc::new(SimpleTool {
            decl: empty_object_tool("ping", "ping"),
            usage: None,
        })))?;
        let saw_pending_ext = Arc::clone(&saw_pending_ext);
        let slot_ext = Arc::clone(&slot_ext);
        let sent_ext = Arc::clone(&sent_ext);
        r.on(Handler::TurnEnd(Box::new(move |_event, state| {
            let pending_roles: Vec<String> = state
                .context
                .pending_messages
                .iter()
                .map(|m| m.role().to_owned())
                .collect();
            saw_pending_ext
                .lock()
                .expect("pending")
                .extend(pending_roles);
            let session = slot_ext.lock().expect("slot").clone();
            let first = !sent_ext.swap(true, Ordering::SeqCst);
            Box::pin(async move {
                if first && let Some(session) = session {
                    session
                        .follow_up(
                            "queued_later".to_owned(),
                            Vec::new(),
                            ovo_ext::InputSource::Interactive,
                        )
                        .await
                        .expect("follow_up");
                    session
                        .send_message(
                            CustomMessageDraft {
                                custom_type: "turn_end_note".to_owned(),
                                content: "from-turn-end".to_owned(),
                                display: true,
                                details: None,
                            },
                            SendOptions {
                                trigger_turn: false,
                                deliver_as: None,
                            },
                        )
                        .await
                        .expect("send_message");
                }
                Ok(None)
            })
        })));
        Ok(())
    })])
    .await;
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = super::provider();
    let runtime = start_custom_runtime(
        temp.path(),
        &faux,
        runner.into(),
        ovo_harness::tools::ToolsOption::NoBuiltin,
        Vec::new(),
    )
    .await;
    let session = Arc::clone(runtime.session());
    *session_slot.lock().expect("slot") = Some(Arc::clone(&session));
    let mut call_msg =
        faux_assistant_message(vec![faux_tool_call("ping", serde_json::Map::new(), None)]);
    call_msg.stop_reason = ovo_ai::types::content::StopReason::ToolUse;
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(call_msg)),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text("turn2")]))),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text("follow")]))),
    ]);
    let (_, outcome) = run_prompt_collect(&session, "start").await;
    outcome.expect("outcome");
    assert!(
        !saw_pending.lock().expect("pending").is_empty(),
        "BoundaryContext::pending_messages must include queued messages"
    );
    let msgs = session.messages();
    let note_pos = msgs.iter().position(|m| {
        serde_json::to_value(m).is_ok_and(|v| {
            v.get("customType").and_then(serde_json::Value::as_str) == Some("turn_end_note")
        })
    });
    let turn2_pos = msgs.iter().position(|m| match m {
        ovo_agent::AgentMessage::Assistant(a) => {
            ovo_ai::text::content_text_blocks(&a.content, "") == "turn2"
        }
        _ => false,
    });
    assert!(
        note_pos.is_some() && turn2_pos.is_some() && note_pos < turn2_pos,
        "custom message sent in TurnEnd must flush before turn 2: note={note_pos:?} turn2={turn2_pos:?}"
    );
    *session_slot.lock().expect("slot") = None;
    runtime.dispose().await;

    // Part B: write failure on entry 2 inside TurnEnd stops before turn 2 (call_count == 1).
    let temp2 = tempfile::tempdir().expect("tempdir2");
    let faux2 = super::provider();
    let sources2 = Arc::new(FailSecondSources {
        armed: AtomicBool::new(false),
        calls: AtomicUsize::new(0),
        path: Mutex::new(None),
    });
    let armed_ext = Arc::clone(&sources2);
    let runner2 = Runner::load(vec![ext("turn_fail", move |r| {
        r.register_tool_definition(ovo_ext::ToolDefinition::new(Arc::new(SimpleTool {
            decl: empty_object_tool("ping", "ping"),
            usage: None,
        })))?;
        let armed_ext = Arc::clone(&armed_ext);
        r.on(Handler::TurnEnd(Box::new(move |_event, _state| {
            armed_ext.armed.store(true, Ordering::SeqCst);
            Box::pin(async move {
                Ok(Some(BoundaryResult {
                    entries: Some(vec![
                        BoundaryDraft::Custom {
                            custom_type: "te_one".to_owned(),
                            data: None,
                        },
                        BoundaryDraft::Custom {
                            custom_type: "te_two".to_owned(),
                            data: None,
                        },
                    ]),
                    continue_run: None,
                }))
            })
        })));
        Ok(())
    })])
    .await;
    let store2 = SessionStore::new(temp2.path().join("agent"), sources2.clone());
    let manager2 = store2
        .create(&temp2.path().to_string_lossy(), CreateOptions::default())
        .expect("session2");
    let mut options2 = AgentSessionOptions::new(
        temp2.path().to_path_buf(),
        super::models_with(&faux2),
        ovo_config::SettingsManager::in_memory(serde_json::Map::new()),
        Arc::new(LocalExecutor::new()),
        Arc::new(super::TokioSpawn),
        sources2.clone(),
        temp2.path().to_path_buf(),
    );
    options2.home = temp2.path().join("home");
    options2.extensions = runner2.into();
    options2.tools = ovo_harness::tools::ToolsOption::NoBuiltin;
    let session2 = Arc::new(
        ovo_harness::AgentSession::new(options2, manager2)
            .await
            .expect("session2"),
    );
    *sources2.path.lock().expect("path") = session2.session_file();
    let mut call_msg2 =
        faux_assistant_message(vec![faux_tool_call("ping", serde_json::Map::new(), None)]);
    call_msg2.stop_reason = ovo_ai::types::content::StopReason::ToolUse;
    faux2.state.lock().expect("state").call_count = 0;
    faux2.set_responses(vec![
        FauxResponseStep::Message(Box::new(call_msg2)),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text("extra")]))),
    ]);
    let (_, _) = run_prompt_collect(&session2, "go").await;
    assert_eq!(
        faux2.state.lock().expect("state").call_count,
        1,
        "TurnEnd persistence failure must stop before a second provider call"
    );
    session2.close().await;
}

/// parity: EXT-SEND-MESSAGE
#[tokio::test]
async fn extension_send_message_trigger_turn_pipeline() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ovo_ext::{BeforeAgentStartResult, CustomMessageDraft, Delivery, SendOptions};
    use ovo_testkit::faux::{FauxResponseStep, faux_assistant_message, faux_text};

    let before_calls = Arc::new(AtomicUsize::new(0));
    let before_ext = Arc::clone(&before_calls);
    let runner = Runner::load(vec![ext("trigger_pipeline", move |r| {
        let before_ext = Arc::clone(&before_ext);
        r.on(Handler::BeforeAgentStart(Box::new(move |_event| {
            before_ext.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                Ok(BeforeAgentStartResult {
                    messages: vec![CustomMessageDraft {
                        custom_type: "before_msg".to_owned(),
                        content: "from-before".to_owned(),
                        display: true,
                        details: None,
                    }],
                    ..BeforeAgentStartResult::default()
                })
            })
        })));
        Ok(())
    })])
    .await;
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = super::provider();
    let runtime = start_custom_runtime(
        temp.path(),
        &faux,
        runner.into(),
        ovo_harness::tools::ToolsOption::Default,
        Vec::new(),
    )
    .await;
    let session = Arc::clone(runtime.session());
    session
        .send_message(
            CustomMessageDraft {
                custom_type: "next_msg".to_owned(),
                content: "from-next".to_owned(),
                display: true,
                details: None,
            },
            SendOptions {
                trigger_turn: false,
                deliver_as: Some(Delivery::NextTurn),
            },
        )
        .await
        .expect("queue next");
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text("reply1")]))),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text("reply2")]))),
    ]);
    session
        .send_message(
            CustomMessageDraft {
                custom_type: "trigger_msg".to_owned(),
                content: "from-trigger".to_owned(),
                display: true,
                details: None,
            },
            SendOptions {
                trigger_turn: true,
                deliver_as: None,
            },
        )
        .await
        .expect("trigger send_message");

    assert!(
        !session.is_streaming(),
        "send_message(trigger_turn=true) must settle before returning"
    );
    assert_eq!(
        before_calls.load(Ordering::SeqCst),
        1,
        "BeforeAgentStart must run once"
    );
    let msgs = session.messages();
    assert!(
        msgs.iter()
            .any(|m| matches!(m, ovo_agent::AgentMessage::System(_))),
        "trigger_turn must include initial system prompt patch"
    );
    let custom_order: Vec<String> = msgs
        .iter()
        .filter_map(|m| {
            let v = serde_json::to_value(m).ok()?;
            (v.get("role").and_then(serde_json::Value::as_str) == Some("custom"))
                .then(|| {
                    v.get("customType")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_owned)
                })
                .flatten()
        })
        .collect();
    assert_eq!(
        custom_order,
        vec!["trigger_msg", "next_msg", "before_msg"],
        "message order must be [trigger, next_turn, before_agent_start]"
    );
    let (_, after) = run_prompt_collect(&session, "after").await;
    after.expect("follow-up prompt after trigger_turn must succeed");
    runtime.dispose().await;
}
