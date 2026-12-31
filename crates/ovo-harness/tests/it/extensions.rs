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

struct LogFactory {
    id: &'static str,
    kind: ExtensionKind,
    build: Arc<dyn Fn(&mut Registrar) -> Result<(), ExtensionError> + Send + Sync>,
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
}

impl SessionFactory for ExtSessionFactory {
    fn create(
        &self,
        request: SessionRequest,
    ) -> BoxFuture<'_, Result<ovo_harness::CreatedSession, ovo_harness::FactoryError>> {
        let cwd = self.cwd.clone();
        let models = Arc::clone(&self.models);
        let runner = Arc::clone(&self.runner);
        Box::pin(async move {
            let mut options = AgentSessionOptions::new(
                request.cwd,
                models,
                ovo_config::SettingsManager::in_memory(serde_json::Map::new()),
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

    runner.publish_observed(ObservedEvent::MessageUpdate);
    runner.publish_observed(ObservedEvent::MessageUpdate);
    // Coalesced progress kept lagging at capacity 1; next distinct event lags it.
    runner.publish_observed(ObservedEvent::TurnStart);
    runner.publish_observed(ObservedEvent::TurnEnd);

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

    let mut run = super::support::prompt_run(&runtime.session(), "hi".into(), Vec::new()).await;
    super::collect(&mut run).await;
    let entry_id = super::support::entries_from(&runtime.session(), 0)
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
