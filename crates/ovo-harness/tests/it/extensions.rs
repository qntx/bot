//! Extension lifecycle, gates, transforms, and context tests.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ovo_ai::provider::BoxFuture;
use ovo_ext::{
    BeforeForkDecision, CompactDecision, CompactOverride, Extension, ExtensionError, ExtensionKind,
    ForkGatePosition, Handler, ObserveItem, ObservedEvent, Registrar, ResourcesDiscoverReason,
    ResourcesDiscovery, Runner, SessionShutdownReason, SessionStartReason, SwitchReason,
    TransitionGate, TreeDecision,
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

fn ext(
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
    runner: Arc<Runner>,
    settings: serde_json::Map<String, serde_json::Value>,
}

impl SessionFactory for ExtSessionFactory {
    fn create(
        &self,
        request: SessionRequest,
    ) -> BoxFuture<'_, Result<ovo_harness::CreatedSession, ovo_harness::FactoryError>> {
        let cwd = self.cwd.clone();
        let models = Arc::clone(&self.models);
        let runner = Arc::clone(&self.runner);
        let settings = self.settings.clone();
        Box::pin(async move {
            let mut options = AgentSessionOptions::new(
                request.cwd,
                models,
                ovo_config::SettingsManager::in_memory(settings),
                Arc::new(LocalExecutor::new()),
                Arc::new(super::TokioSpawn),
                Arc::new(SystemSources),
                cwd,
            );
            options.extensions = runner;
            let session = ovo_harness::AgentSession::new(options, request.manager).await?;
            Ok(ovo_harness::CreatedSession::new(session, Vec::new()))
        })
    }
}

async fn start_runtime(
    temp: &tempfile::TempDir,
    faux: &FauxProvider,
    runner: Arc<Runner>,
) -> AgentSessionRuntime {
    start_runtime_with_settings(temp, faux, runner, serde_json::Map::new()).await
}

async fn start_runtime_with_settings(
    temp: &tempfile::TempDir,
    faux: &FauxProvider,
    runner: Arc<Runner>,
    settings: serde_json::Map<String, serde_json::Value>,
) -> AgentSessionRuntime {
    let cwd = temp.path().to_path_buf();
    let sources: Arc<dyn ovo_session::Sources> = Arc::new(SystemSources);
    let store = SessionStore::new(cwd.join("agent"), Arc::clone(&sources));
    let manager = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    let factory = Arc::new(ExtSessionFactory {
        cwd: cwd.clone(),
        models: super::models_with(faux),
        runner,
        settings,
    });
    AgentSessionRuntime::start(store, factory, SessionRequest::new(cwd, manager))
        .await
        .expect("runtime start")
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_lifecycle() {
    let log = Arc::new(Mutex::new(Vec::<String>::new()));
    let log_start = Arc::clone(&log);
    let log_disc = Arc::clone(&log);
    let log_stop = Arc::clone(&log);
    let runner = Arc::new(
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
            r.on(Handler::SessionShutdown(Box::new(move |ev| {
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
    let mut runtime = start_runtime(&temp, &faux, Arc::clone(&runner)).await;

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
    let runner = Arc::new(
        Runner::load(vec![ext("gates", move |r| {
            let s = Arc::clone(&st);
            r.on(Handler::SessionStart(Box::new(move |_, _| {
                s.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Box::pin(async { Ok(()) })
            })));
            let q = Arc::clone(&sd);
            r.on(Handler::SessionShutdown(Box::new(move |_| {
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
    let mut runtime = start_runtime(&temp, &faux, Arc::clone(&runner)).await;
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
    let runner = Arc::new(
        Runner::load(vec![ext("slow-gate", move |r| {
            let q = Arc::clone(&sd);
            r.on(Handler::SessionShutdown(Box::new(move |_| {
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
    let mut runtime = start_runtime(&temp, &faux, Arc::clone(&runner)).await;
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
    let handled_runner = Arc::new(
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
    let chain_runner = Arc::new(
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
    let rt2 = start_runtime(&temp2, &faux2, Arc::clone(&chain_runner)).await;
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
    let bad_role = Arc::new(
        Runner::load(vec![ext("bad-role", |r| {
            r.on(Handler::MessageEnd(Box::new(|_| {
                Box::pin(async {
                    Ok(Some(ovo_agent::AgentMessage::User(UserMessage {
                        content: TextOrBlocksWithImages::Text("flipped".into()),
                        timestamp: 0,
                    })))
                })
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
    let bad_ctx_role = Arc::new(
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
    let reject_runner = Arc::new(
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
    let ops_runner = Arc::new(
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
    let result_runner = Arc::new(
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
    let compact_runner = Arc::new(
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
