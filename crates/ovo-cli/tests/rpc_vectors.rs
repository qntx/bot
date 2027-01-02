//! Differential RPC transcripts and independently scheduled queries.
#![cfg(unix)]
mod common;
#[cfg(test)]
#[path = "common/rpc_lifecycle.rs"]
mod lifecycle;
#[cfg(test)]
#[path = "common/rpc.rs"]
mod rpc;

#[cfg(test)]
mod tests {
    #![expect(
        clippy::indexing_slicing,
        reason = "wire assertions require these JSON fields"
    )]
    #![expect(clippy::panic, reason = "unexpected server diagnostics fail the test")]
    use std::sync::Arc;
    use std::time::Duration;

    use ovo_rpc::rpc::{CatalogStartup, Startup, run_rpc_mode};
    use ovo_tools::LocalExecutor;
    use serde_json::{Value, json};
    use tokio::sync::mpsc;

    struct Output(mpsc::Sender<Vec<u8>>);

    impl std::io::Write for Output {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0
                .blocking_send(bytes.to_vec())
                .map_err(|_| std::io::ErrorKind::BrokenPipe)?;
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn case(name: &str) -> Value {
        ovo_testkit::support::vector_cases("vectors/harness/rpc.json")
            .into_iter()
            .find(|case| case["name"] == name)
            .expect("RPC case")
    }

    /// parity: RPC-FRAMING
    /// parity: RPC-SHUTDOWN
    /// parity: RPC-RESPONSE
    #[test]
    fn responses_match_pi() {
        super::rpc::replay(&case("responses"));
    }

    /// parity: RPC-DISPOSITION
    #[test]
    fn prompt_dispositions_match_pi() {
        let mut input = case("memory")["input"].take();
        input["steps"] = json!([
            {"send":[r#"{"type":"prompt","id":"bad","message":"hello","images":[{"type":"text","data":"private","mimeType":"image/png"}]}"#], "waitFor":{"kind":"response","id":"bad"}},
            {"send":[], "waitFor":{"kind":"quiet"}}
        ]);
        assert_eq!(
            super::rpc::run_case(&input)["stdout"],
            json!([
                {"type":"response","id":"bad","command":"prompt","success":false,"error":"Invalid command: prompt"}
            ])
        );
        super::rpc::replay(&case("dispositions"));
    }

    async fn record(rx: &mut mpsc::Receiver<Vec<u8>>) -> Value {
        serde_json::from_slice(&rx.recv().await.expect("output")).expect("JSON")
    }

    async fn request(input: &mut tokio::io::DuplexStream, command: Value) {
        use tokio::io::AsyncWriteExt as _;
        input
            .write_all(format!("{command}\n").as_bytes())
            .await
            .expect("request");
    }

    async fn queue_while_streaming(
        input: &mut tokio::io::DuplexStream,
        rx: &mut mpsc::Receiver<Vec<u8>>,
    ) {
        let mut steering = Vec::new();
        let mut follow = Vec::new();
        for (name, behavior, message) in [
            ("prompt", Some("steer"), "a"),
            ("follow_up", None, "b"),
            ("steer", None, "c"),
            ("prompt", Some("followUp"), "d"),
            ("clear_queue", None, ""),
        ] {
            queue_step(
                input,
                rx,
                &mut steering,
                &mut follow,
                name,
                behavior,
                message,
            )
            .await;
        }
    }

    async fn queue_step<'a>(
        input: &mut tokio::io::DuplexStream,
        rx: &mut mpsc::Receiver<Vec<u8>>,
        steering: &mut Vec<&'a str>,
        follow: &mut Vec<&'a str>,
        name: &str,
        behavior: Option<&str>,
        message: &'a str,
    ) {
        let mut line = json!({"id":message, "type":name, "message":message});
        if let Some(mode) = behavior {
            line["streamingBehavior"] = json!(mode);
        }
        request(input, line).await;
        let data = if name == "clear_queue" {
            json!({"steering":std::mem::take(steering),"followUp":std::mem::take(follow)})
        } else {
            if name == "steer" || behavior == Some("steer") {
                steering.push(message);
            } else {
                follow.push(message);
            }
            json!({"disposition":"queued"})
        };
        assert_eq!(
            record(rx).await,
            json!({"type":"queue_update","steering":steering,"followUp":follow})
        );
        assert_eq!(
            record(rx).await,
            json!({"type":"response","success":true,"command":name,"id":message,"data":data})
        );
        request(input, json!({"type":"get_state"})).await;
        let state = record(rx).await;
        assert_eq!(
            state["data"]["pendingMessageCount"],
            steering.len() + follow.len()
        );
        assert_eq!(state["data"]["isStreaming"], true);
    }

    async fn assert_started(
        client: &mut tokio::io::DuplexStream,
        rx: &mut mpsc::Receiver<Vec<u8>>,
        session: &Arc<ovo_harness::AgentSession>,
        entered: &tokio::sync::Notify,
    ) {
        let mut replies = Vec::new();
        let mut starts = 0;
        while replies.len() < 2 || starts == 0 {
            let line = record(rx).await;
            if line["type"] == "response" {
                replies.push(line);
            } else if line["type"] == "agent_start" {
                assert!(
                    replies
                        .iter()
                        .any(|r| r["data"]["disposition"] == "started")
                );
                starts += 1;
            }
        }
        assert_ne!(replies[0]["id"], replies[1]["id"]);
        replies.sort_by_key(|r| r["success"] == true);
        assert_eq!(
            replies[0]["error"],
            "Agent is already processing. Specify streamingBehavior ('steer' or 'followUp') to queue the message."
        );
        assert_eq!(replies[1]["data"]["disposition"], "started");
        entered.notified().await;
        assert!(matches!(
            session.reload().await,
            Err(ovo_harness::ReloadError::Streaming)
        ));
        request(client, json!({"type":"get_state"})).await;
        loop {
            let line = record(rx).await;
            if line["type"] == "response" {
                assert_eq!(line["command"], "get_state");
                break;
            }
            assert_ne!(line["type"], "agent_start");
        }
        assert_eq!(starts, 1);
    }

    async fn reject_during_compaction(
        client: &mut tokio::io::DuplexStream,
        rx: &mut mpsc::Receiver<Vec<u8>>,
        session: &Arc<ovo_harness::AgentSession>,
    ) {
        let (release, read) = super::common::block_writer(Arc::clone(session)).await;
        let run = session.compact(None).await;
        assert_eq!(record(rx).await["type"], "compaction_start");
        request(client, json!({"type":"prompt","id":"blocked","message":"during compact","streamingBehavior":"steer"})).await;
        assert_eq!(
            record(rx).await,
            json!({
                "type":"response", "command":"prompt", "id":"blocked", "success":false,
                "error":"Cannot submit a prompt while compaction is in progress. Wait for compaction to finish and retry."
            })
        );
        assert_eq!(session.pending_message_count(), 0);
        drop(run);
        release.send(()).expect("release");
        read.await.expect("read");
        assert_eq!(record(rx).await["type"], "compaction_end");
    }

    fn probe_once_then_fail(
        count: &std::sync::atomic::AtomicUsize,
    ) -> Result<Option<String>, String> {
        if count.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
            Ok(Some("faux".into()))
        } else {
            Err("marker ovo-probe-secret".into())
        }
    }

    async fn probe(
        probes: Arc<tokio::sync::Barrier>,
        wait: bool,
    ) -> Result<Option<String>, String> {
        if wait {
            probes.wait().await;
        }
        Ok(Some("faux".into()))
    }

    async fn refuse_after_cancel(
        signal: tokio_util::sync::CancellationToken,
    ) -> Result<ovo_ai::types::message::AssistantMessage, String> {
        signal.cancelled().await;
        Err("cancelled".into())
    }

    #[tokio::test]
    async fn concurrent_preflight_admits_one_prompt() {
        use std::sync::atomic::{AtomicBool, Ordering};

        use ovo_testkit::faux::{FauxOptions, FauxResponseStep, faux_provider_with_auth};
        use tokio::sync::{Barrier, Notify};

        let dir = tempfile::tempdir().expect("temp");
        let mut options = ovo_host::HostOptions::new(
            dir.path().to_owned(),
            ovo_config::AgentDir::new(dir.path().join("agent")),
            Arc::new(ovo_session::SystemSources),
        );
        options.session.mode = ovo_host::SessionMode::InMemory;
        options.model.pattern = Some("faux/faux-1".into());
        let mut auth = ovo_testkit::faux::faux_provider(FauxOptions::default())
            .expect("provider")
            .provider
            .auth()
            .clone();
        let gate = Arc::new(Barrier::new(3));
        let armed = Arc::new(AtomicBool::new(false));
        let probes = Arc::clone(&gate);
        let hold = Arc::clone(&armed);
        auth.api_key.as_mut().expect("api").check = Some(Arc::new(move |_| {
            let probes = Arc::clone(&probes);
            let wait = hold.load(Ordering::SeqCst);
            Box::pin(probe(probes, wait))
        }));
        let faux = faux_provider_with_auth(FauxOptions::default(), auth).expect("faux");
        let entered = Arc::new(Notify::new());
        let notify = Arc::clone(&entered);
        let await_cancel = move |stream: &ovo_ai::options::SimpleStreamOptions| {
            let signal = stream.base.signal.clone().expect("signal");
            notify.notify_one();
            refuse_after_cancel(signal)
        };
        faux.set_responses(vec![FauxResponseStep::Factory(Box::new(
            move |_, stream, _, _| Box::pin(await_cancel(stream)),
        ))]);
        let provider = Arc::clone(&faux.provider);
        options.providers.push(Arc::new(move |models| {
            models.set_provider(Arc::clone(&provider));
            Ok(())
        }));
        let executor = Arc::new(LocalExecutor::new());
        let runtime = ovo_host::start(options, Arc::<LocalExecutor>::clone(&executor), |_| {})
            .await
            .expect("host");
        let session = Arc::clone(runtime.session());
        armed.store(true, Ordering::SeqCst);
        let (client, input) = tokio::io::duplex(256);
        let (tx, rx) = mpsc::channel(8);
        let server = Box::pin(run_rpc_mode(
            std::future::ready(Startup::Session(runtime, CatalogStartup::RestoreOnly)),
            executor,
            tokio::runtime::Handle::current(),
            input,
            Box::new(Output(tx)),
            futures::stream::pending(),
            |e| panic!("{e}"),
        ));
        let exercise = Box::pin(exercise(client, rx, session, gate, armed, entered));
        let (code, ()) = tokio::time::timeout(Duration::from_secs(15), async {
            tokio::join!(server, exercise)
        })
        .await
        .expect("preflight or settlement blocked");
        assert_eq!(code, 0);
        assert_eq!(faux.state.lock().expect("state").call_count, 1);
    }

    async fn exercise(
        mut client: tokio::io::DuplexStream,
        mut rx: mpsc::Receiver<Vec<u8>>,
        session: Arc<ovo_harness::AgentSession>,
        gate: Arc<tokio::sync::Barrier>,
        armed: Arc<std::sync::atomic::AtomicBool>,
        entered: Arc<tokio::sync::Notify>,
    ) {
        use std::sync::atomic::Ordering;

        for id in ["one", "two"] {
            request(&mut client, json!({"type":"prompt","message":id,"id":id})).await;
        }
        gate.wait().await;
        armed.store(false, Ordering::SeqCst);
        assert_started(&mut client, &mut rx, &session, &entered).await;
        queue_while_streaming(&mut client, &mut rx).await;
        request(&mut client, json!({"type":"abort"})).await;
        let mut settled = 0;
        loop {
            let line = record(&mut rx).await;
            if line["type"] == "response" {
                assert_eq!(line["command"], "abort");
                assert_eq!(line["success"], true);
                break;
            }
            if line["type"] == "agent_settled" {
                assert_eq!(line["aborted"], true);
                settled += 1;
            }
        }
        assert_eq!(settled, 1);
        assert!(!session.is_streaming());
        reject_during_compaction(&mut client, &mut rx, &session).await;
        drop(client);
        assert!(rx.recv().await.is_none());
    }

    /// parity: EXT-COMPOSE
    #[tokio::test]
    async fn extension_bash_cancellation_in_one_batch() {
        use tokio::io::AsyncWriteExt as _;

        let dir = tempfile::tempdir().expect("temp");
        let (runtime, executor) = in_memory(dir.path()).await;
        let (mut client, input) = tokio::io::duplex(256);
        let (tx, mut rx) = mpsc::channel(2);
        let server = Box::pin(run_rpc_mode(
            std::future::ready(Startup::Session(runtime, CatalogStartup::RestoreOnly)),
            executor,
            tokio::runtime::Handle::current(),
            input,
            Box::new(Output(tx)),
            futures::stream::pending(),
            |e| panic!("{e}"),
        ));
        let exercise = async move {
            let batch = br#"{"id":"1","type":"bash","command":"echo unexpected"}
{"id":"2","type":"abort_bash"}
"#;
            client.write_all(batch).await.expect("send batch");
            let replies = [record(&mut rx).await, record(&mut rx).await];
            assert!(
                replies.contains(&json!({
                    "type":"response", "command":"bash", "id":"1", "success":true,
                    "data":{"output":"", "cancelled":true, "truncated":false}
                })),
                "{replies:?}"
            );
            assert!(replies.contains(&json!({
                "type":"response", "command":"abort_bash", "id":"2", "success":true
            })));
            drop(client);
            assert!(rx.recv().await.is_none());
        };
        let (code, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(server, exercise)
        })
        .await
        .expect("shell cancellation stalled");
        assert_eq!(code, 0);
    }

    #[derive(Clone)]
    struct Gate(Arc<std::sync::atomic::AtomicBool>);

    impl Gate {
        fn fork_decision(&self) -> ovo_ext::BeforeForkDecision {
            if self.0.load(std::sync::atomic::Ordering::SeqCst) {
                ovo_ext::BeforeForkDecision::Cancel
            } else {
                ovo_ext::BeforeForkDecision::Allow {
                    skip_conversation_restore: false,
                }
            }
        }
    }

    impl ovo_ext::Extension for Gate {
        fn id(&self) -> &'static str {
            "gate"
        }

        fn register<'a>(
            &'a self,
            r: &'a mut ovo_ext::Registrar,
        ) -> futures::future::BoxFuture<'a, Result<(), ovo_ext::ExtensionError>> {
            r.on(ovo_ext::Handler::SessionBeforeSwitch(Box::new(|_| {
                Box::pin(std::future::ready(Ok(ovo_ext::TransitionGate::Cancel)))
            })));
            let gate = self.clone();
            r.on(ovo_ext::Handler::SessionBeforeFork(Box::new(move |_| {
                Box::pin(std::future::ready(Ok(gate.fork_decision())))
            })));
            Box::pin(std::future::ready(Ok(())))
        }
    }

    async fn check_vetoes(
        client: &mut tokio::io::DuplexStream,
        rx: &mut mpsc::Receiver<Vec<u8>>,
        observer: &mut ovo_ext::Observer,
        target: &std::path::Path,
    ) {
        use futures::FutureExt as _;

        for command in [
            json!({"type":"clone"}),
            json!({"type":"fork","entryId":"first"}),
            json!({"type":"switch_session","sessionPath":target}),
            json!({"type":"new_session"}),
        ] {
            request(client, command.clone()).await;
            assert_eq!(
                record(rx).await,
                json!({"type":"response","command":command["type"],"success":true,"data":{"cancelled":true}})
            );
            assert!(observer.next().now_or_never().is_none());
            request(client, json!({"type":"get_state"})).await;
            assert_eq!(record(rx).await["data"]["sessionId"], "history");
        }
        assert!(!target.exists());
    }

    async fn assert_fork_lifecycle(observer: &mut ovo_ext::Observer) {
        use futures::FutureExt as _;
        use ovo_ext::{ObserveItem, ObservedEvent, SessionShutdownReason};

        assert_eq!(
            observer.next().await,
            Some(ObserveItem::Event(ObservedEvent::SessionShutdown(
                SessionShutdownReason::Fork
            )))
        );
        assert!(matches!(
            observer.next().await,
            Some(ObserveItem::Event(ObservedEvent::SessionStart(
                ovo_ext::SessionStartReason::Fork
            )))
        ));
        assert!(matches!(
            observer.next().await,
            Some(ObserveItem::Event(ObservedEvent::ResourcesDiscover(_)))
        ));
        assert!(observer.next().now_or_never().is_none());
    }

    /// parity: EXT-EVENTS
    #[tokio::test]
    async fn extension_gate_clone() {
        use std::sync::atomic::{AtomicBool, Ordering};

        use futures::FutureExt as _;

        let dir = tempfile::tempdir().expect("temp");
        let file = dir.path().join("history.jsonl");
        let header = json!({"type":"session","version":3,"id":"history","cwd":dir.path()});
        let entry = json!({"type":"message","id":"first","parentId":null,"message":{"role":"user","content":"root","timestamp":0}});
        let level = json!({"type":"thinking_level_change","id":"second","parentId":"first","thinkingLevel":"off"});
        let history = format!("{header}\n{entry}\n{level}\n");
        std::fs::write(&file, &history).expect("history");
        let mut options = ovo_host::HostOptions::new(
            dir.path().to_owned(),
            ovo_config::AgentDir::new(dir.path().join("agent")),
            Arc::new(ovo_session::SystemSources),
        );
        options.session.mode = ovo_host::SessionMode::Open(file.to_string_lossy().into_owned());
        let veto = Arc::new(AtomicBool::new(true));
        options.extensions.push(Arc::new(Gate(Arc::clone(&veto))));
        let executor_thread = std::thread::current().id();
        let initial = AtomicBool::new(true);
        options.providers.push(Arc::new(move |_| {
            (initial.swap(false, Ordering::SeqCst)
                || std::thread::current().id() != executor_thread)
                .then_some(())
                .ok_or_else(|| "replacement factory blocked the RPC executor".into())
        }));
        let executor = Arc::new(LocalExecutor::new());
        let runtime = ovo_host::start(options, Arc::<LocalExecutor>::clone(&executor), |_| {})
            .await
            .expect("host");
        let mut observer = runtime.session().extensions().observe(8);
        let (mut client, input) = tokio::io::duplex(512);
        let (tx, mut rx) = mpsc::channel(2);
        let server = Box::pin(run_rpc_mode(
            std::future::ready(Startup::Session(runtime, CatalogStartup::RestoreOnly)),
            executor,
            tokio::runtime::Handle::current(),
            input,
            Box::new(Output(tx)),
            futures::stream::pending(),
            |e| panic!("{e}"),
        ));
        let dialogue = async move {
            let target = dir.path().join("unused.jsonl");
            check_vetoes(&mut client, &mut rx, &mut observer, &target).await;
            assert_eq!(std::fs::read_to_string(file).expect("history"), history);
            veto.store(false, Ordering::SeqCst);
            request(&mut client, json!({"type":"clone","id":"ok"})).await;
            assert_eq!(
                record(&mut rx).await,
                json!({"type":"response","command":"clone","id":"ok","success":true,"data":{"cancelled":false}})
            );
            assert_fork_lifecycle(&mut observer).await;
            request(&mut client, json!({"type":"fork","entryId":"first"})).await;
            assert_eq!(
                record(&mut rx).await,
                json!({"type":"response","command":"fork","success":true,"data":{"cancelled":false,"text":"root"}})
            );
            assert_fork_lifecycle(&mut observer).await;
            // After forking before "first", the new session is unsaved.
            request(&mut client, json!({"type":"clone","id":"unsaved"})).await;
            assert_eq!(
                record(&mut rx).await,
                json!({"type":"response","command":"clone","id":"unsaved","success":false,"error":"This session has not been saved yet. Send a message before cloning or forking it."})
            );
            assert!(observer.next().now_or_never().is_none());
            drop(client);
            assert!(rx.recv().await.is_none());
        };
        let (code, ()) = tokio::time::timeout(Duration::from_secs(10), async {
            tokio::join!(server, dialogue)
        })
        .await
        .expect("replacement stalled");
        assert_eq!(code, 0);
    }

    /// parity: EXT-EVENTS
    #[tokio::test]
    async fn extension_gate_clone_no_leaf() {
        use std::sync::atomic::AtomicBool;

        use futures::FutureExt as _;

        let dir = tempfile::tempdir().expect("temp");
        let file = dir.path().join("history.jsonl");
        let header = json!({"type":"session","version":3,"id":"history","cwd":dir.path()});
        let entry = json!({"type":"message","id":"first","parentId":null,"message":{"role":"user","content":"root","timestamp":0}});
        std::fs::write(&file, format!("{header}\n{entry}\n")).expect("history");
        let mut options = ovo_host::HostOptions::new(
            dir.path().to_owned(),
            ovo_config::AgentDir::new(dir.path().join("agent")),
            Arc::new(ovo_session::SystemSources),
        );
        options.session.mode = ovo_host::SessionMode::Open(file.to_string_lossy().into_owned());
        options
            .extensions
            .push(Arc::new(Gate(Arc::new(AtomicBool::new(true)))));
        let executor = Arc::new(LocalExecutor::new());
        let runtime = ovo_host::start(options, Arc::<LocalExecutor>::clone(&executor), |_| {})
            .await
            .expect("host");
        runtime
            .session()
            .navigate_tree("first", ovo_harness::NavigateTreeOptions::default())
            .await
            .outcome()
            .await
            .expect("reset leaf");
        let mut observer = runtime.session().extensions().observe(4);
        let (mut client, input) = tokio::io::duplex(256);
        let (tx, mut rx) = mpsc::channel(2);
        let server = Box::pin(run_rpc_mode(
            std::future::ready(Startup::Session(runtime, CatalogStartup::RestoreOnly)),
            executor,
            tokio::runtime::Handle::current(),
            input,
            Box::new(Output(tx)),
            futures::stream::pending(),
            |e| panic!("{e}"),
        ));
        let dialogue = async move {
            request(&mut client, json!({"type":"clone","id":"no-leaf"})).await;
            assert_eq!(
                record(&mut rx).await,
                json!({"type":"response","command":"clone","id":"no-leaf","success":false,"error":"Cannot clone session: no current entry selected"})
            );
            assert!(observer.next().now_or_never().is_none());
            drop(client);
            assert!(rx.recv().await.is_none());
        };
        let (code, ()) = tokio::time::timeout(Duration::from_secs(10), async {
            tokio::join!(server, dialogue)
        })
        .await
        .expect("no-leaf clone stalled");
        assert_eq!(code, 0);
    }

    /// parity: RPC-COMMANDS
    #[test]
    fn all_rpc_commands_match_pi() {
        let cases = ovo_testkit::support::vector_cases("vectors/harness/rpc.json");
        let covered = cases
            .iter()
            .flat_map(|case| case["expected"]["stdout"].as_array().expect("records"))
            .filter(|record| record["success"] == true)
            .map(|record| record["command"].as_str().expect("command"))
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(covered.len(), 33, "{covered:?}");
        let export = case("export");
        assert_eq!(export["classes"], json!(["rpc-export-unsupported"]));
        assert_eq!(
            export["expected"]["stdout"],
            json!([{
                "type":"response", "command":"export_html", "id":"export_html",
                "success":true, "data":{"path":"$ROOT/work/branch.html"}
            }])
        );
        let actual = super::rpc::run_case(&export["input"]);
        assert_eq!(
            actual["stdout"],
            json!([{
                "type":"response", "command":"export_html", "id":"export_html",
                "success":false, "error":"export_html is not supported by ovo yet"
            }])
        );
        for field in ["exitCode", "stderr", "files"] {
            assert_eq!(actual[field], export["expected"][field]);
        }
        for name in ["memory-replacement", "replacement"] {
            super::rpc::replay(&case(name));
        }
    }

    /// parity: RPC-COMMANDS
    #[test]
    fn queue_and_bash_match_pi() {
        let mut input = case("memory")["input"].take();
        input["steps"] = json!([
            {"send":[r#"{"type":"bash","id":"bad","command":"private\u0000argument"}"#],"waitFor":{"kind":"response","id":"bad"}},
            {"send":[], "waitFor":{"kind":"quiet"}}
        ]);
        assert_eq!(
            super::rpc::run_case(&input),
            json!({
                "stdout":[{"type":"response","id":"bad","command":"bash","success":false,"error":"Shell execution failed"}],
                "stderr":"", "files":{}, "exitCode":0
            })
        );
        super::rpc::replay(&case("queue-and-bash"));
    }

    /// parity: RPC-STATE
    #[test]
    fn state_matches_pi() {
        super::rpc::replay(&case("memory"));
        super::rpc::replay(&case("persistent"));
    }

    /// parity: RPC-COMMANDS
    #[test]
    fn model_and_recovery_commands_match_pi() {
        let mut input = case("memory")["input"].take();
        input["steps"] = json!([
            {"send":[r#"{"type":"set_thinking_level","level":"invalid","id":"bad"}"#], "waitFor":{"kind":"response","id":"bad"}},
            {"send":[], "waitFor":{"kind":"quiet"}}
        ]);
        assert_eq!(
            super::rpc::run_case(&input)["stdout"],
            json!([
                {"type":"response","id":"bad","command":"set_thinking_level","success":false,"error":"Invalid command: set_thinking_level"}
            ])
        );
        for name in [
            "model-control",
            "model-cycling",
            "model-cycling-edge",
            "unscoped-cycling",
            "compaction-control",
            "retry-control",
        ] {
            super::rpc::replay(&case(name));
        }
    }

    #[test]
    fn model_listing_adds_the_pinned_codex_catalog_for_stored_oauth() {
        let mut control = case("model-control");
        let mut input = control["input"].take();
        input["steps"].as_array_mut().expect("steps").truncate(1);
        let baseline = &control["expected"]["stdout"][0]["data"]["models"];
        let catalog = ovo_testkit::support::vector_cases("vectors/ai/catalog.json")
            .into_iter()
            .find(|case| case["provider"] == "openai-codex")
            .expect("pi Codex catalog");
        let marker = format!("oauth-{}", std::process::id());
        for expires in [0, 4_102_444_800_000_u64] {
            input["files"]["agent/auth.json"] = json!(
                json!({"openai-codex": {
                    "type":"oauth", "access":marker, "refresh":marker, "expires":expires
                }})
                .to_string()
            );
            let result = super::rpc::run_case(&input);
            assert!(!result.to_string().contains(&marker));
            let models = result["stdout"][0]["data"]["models"]
                .as_array()
                .expect("models");
            let mut listed = models.iter();
            for id in catalog["chat"].as_array().expect("chat") {
                let model = listed.next().expect("missing Codex model");
                assert_eq!(model["provider"], "openai-codex");
                assert_eq!(&model["id"], id);
            }
            assert_eq!(listed.as_slice(), baseline.as_array().expect("faux models"));
        }
    }

    fn history_file(entries: &[Value]) -> Value {
        use std::fmt::Write as _;
        let mut text = String::new();
        for entry in entries {
            writeln!(text, "{entry}").expect("history");
        }
        json!({"work/history.jsonl":text})
    }

    #[test]
    fn model_switch_preserves_clamped_thinking_across_restart() {
        // Resume a nonreasoning turn with a prior level it could not use.
        let history = case("compaction-control")["expected"]["files"]["work/history.jsonl"].take();
        let mut seed = history
            .as_array()
            .expect("entries")
            .iter()
            .take_while(|entry| entry["type"] != "compaction")
            .cloned()
            .collect::<Vec<_>>();
        for saved in ["off", "low", "high"] {
            for entry in seed
                .iter_mut()
                .filter(|entry| entry["type"] == "thinking_level_change")
            {
                entry["thinkingLevel"] = json!(saved);
            }
            for scoped in [true, false] {
                check_switch_and_restart(&seed, saved, scoped);
            }
        }
    }

    fn check_switch_and_restart(seed: &[Value], saved: &str, scoped: bool) {
        let mut input = case("model-control")["input"].take();
        input["files"] = history_file(seed);
        let argv = json!(["--mode", "rpc", "--session", "./history.jsonl"]);
        input["argv"] = argv.clone();
        let select = if scoped {
            input["argv"]
                .as_array_mut()
                .expect("args")
                .extend([json!("--models"), json!("faux/faux-2:off")]);
            json!({"type":"cycle_model"})
        } else {
            json!({"type":"set_model","provider":"faux","modelId":"faux-2"})
        };
        let state = json!({"send":[r#"{"type":"get_state","id":"state"}"#],"waitFor":{"kind":"response","id":"state"}});
        input["steps"] = json!([
            {"send":[select.to_string()],"waitFor":{"kind":"response"}}, state,
            {"send":[],"waitFor":{"kind":"quiet"}}
        ]);
        let selected = super::rpc::run_case(&input);
        let records = selected["stdout"].as_array().expect("records");
        assert_eq!(records.len(), 2, "no live thinking change");
        assert_eq!(records[0]["success"], true);
        if scoped {
            assert_eq!(records[0]["data"]["thinkingLevel"], "off");
        }
        assert_eq!(records[1]["data"]["thinkingLevel"], "off");
        assert_eq!(records[1]["data"]["model"]["id"], "faux-2");
        let entries = selected["files"]["work/history.jsonl"]
            .as_array()
            .expect("history");
        input["files"] = history_file(entries);
        input["argv"] = argv;
        input["steps"] = json!([
            state,
            {"send":[r#"{"type":"prompt","message":"next"}"#],"waitFor":{"kind":"event","type":"agent_settled"}},
            {"send":[],"waitFor":{"kind":"quiet"}}
        ]);
        let reopened = super::rpc::run_case(&input);
        let restored = &reopened["stdout"][0]["data"];
        assert_eq!(restored["model"]["id"], "faux-2");
        assert_eq!(
            restored["thinkingLevel"], "off",
            "saved={saved}, scoped={scoped}"
        );
        let requests = reopened["files"]["requests.jsonl"]
            .as_array()
            .expect("provider");
        assert_eq!(requests.len(), 1);
        assert!(requests[0]["options"].get("reasoning").is_none());
        assert_eq!(entries.len(), seed.len() + 1 + usize::from(saved != "off"));
    }

    #[test]
    fn public_models_hide_endpoint_credentials() {
        let marker = format!("endpoint-{}", std::process::id());
        let clean = "https://example.invalid:8443/v1";
        for (endpoint, expected) in [
            (clean.to_owned(), clean),
            (
                format!("https://user:{marker}@example.invalid:8443/v1"),
                clean,
            ),
            (format!("https://{marker}@example.invalid:8443/v1"), clean),
            (format!("{clean}?key={marker}"), clean),
            (format!("{clean}#{marker}"), clean),
            (format!("not an endpoint {marker}"), "[redacted URL]"),
        ] {
            let mut input = case("memory")["input"].take();
            input["files"]["agent/models.json"] = json!(
                json!({"providers":{"openai":{
                    "baseUrl":endpoint,"apiKey":"local-placeholder"
                }}})
                .to_string()
            );
            input["steps"] = json!([
                {"send":[r#"{"type":"get_available_models","id":"list"}"#],"waitFor":{"kind":"response","id":"list"}},
                {"send":[r#"{"type":"cycle_model","id":"cycle"}"#],"waitFor":{"kind":"response","id":"cycle"}},
                {"send":[r#"{"type":"set_model","provider":"openai","modelId":"chat-latest","id":"set"}"#],"waitFor":{"kind":"response","id":"set"}},
                {"send":[r#"{"type":"get_state","id":"state"}"#],"waitFor":{"kind":"response","id":"state"}}
            ]);
            let result = super::rpc::run_case(&input);
            assert!(!result.to_string().contains(&marker));
            let replies: Vec<_> = result["stdout"]
                .as_array()
                .expect("stdout")
                .iter()
                .filter(|record| record["type"] == "response")
                .collect();
            assert_eq!(replies.len(), 4);
            assert!(replies.iter().all(|reply| reply["success"] == true));
            let listed = replies[0]["data"]["models"]
                .as_array()
                .expect("models")
                .iter()
                .find(|model| model["provider"] == "openai")
                .expect("openai");
            for model in [
                listed,
                &replies[1]["data"]["model"],
                &replies[2]["data"],
                &replies[3]["data"]["model"],
            ] {
                assert_eq!(model["provider"], "openai");
                assert_eq!(model["baseUrl"], expected);
            }
        }
    }

    #[test]
    fn malformed_input_and_empty_text() {
        let mut input = case("memory")["input"].take();
        let mut steps = Vec::new();
        let mut expected = Vec::new();
        let mut check = |line: &str, response: Value| {
            let count = steps.len() + 1;
            steps.push(json!({"send":[line], "waitFor":{"kind":"lines", "count":count}}));
            expected.push(response);
        };
        for line in [
            "null",
            "[]",
            r#"{"id":"x"}"#,
            r#"{"type":1}"#,
            r#"{"type":"get_state","id":null}"#,
            r#"{"type":"get_state","id":42}"#,
        ] {
            check(
                line,
                json!({
                    "type":"response", "command":"parse", "success":false,
                    "error":"Failed to parse command: Invalid command envelope"
                }),
            );
        }
        for payload in [
            json!({"type":"set_steering_mode","mode":"invalid"}),
            json!({"type":"set_follow_up_mode","mode":null}),
            json!({"type":"bash","command":"private","excludeFromContext":"no"}),
            json!({"type":"bash","command":false}),
            json!({"type":"prompt","message":"private","streamingBehavior":"invalid"}),
            json!({"type":"follow_up","message":"private","images":null}),
            json!({"type":"steer","images":[]}),
            json!({"type":"new_session","parentSession":false}),
            json!({"type":"switch_session","sessionPath":null}),
            json!({"type":"fork"}),
            json!({"type":"set_session_name","name":42}),
            json!({"type":"export_html","outputPath":[]}),
        ] {
            let name = payload["type"].as_str().expect("command");
            check(
                &payload.to_string(),
                json!({
                    "type":"response","command":name,"success":false,"error":format!("Invalid command: {name}")
                }),
            );
        }
        for since in [Value::Null, json!(5)] {
            let line = json!({"type":"get_entries", "id":"", "since":since});
            check(
                &line.to_string(),
                json!({
                    "type":"response", "command":"get_entries", "id":"", "success":false,
                    "error":"Invalid command: get_entries"
                }),
            );
        }
        check(
            r#"{"$serde_json::private::RawValue":"opaque","type":"get_last_assistant_text"}"#,
            json!({
                "type":"response", "command":"get_last_assistant_text", "success":true, "data":{"text":null}
            }),
        );
        steps.push(json!({"send":[], "waitFor":{"kind":"quiet"}}));
        input["steps"] = steps.into();
        assert_eq!(
            super::rpc::run_case(&input),
            json!({"stdout":expected,"exitCode":0,"stderr":"","files":{}})
        );
    }

    pub(super) struct FailedRead;

    impl tokio::io::AsyncRead for FailedRead {
        fn poll_read(
            self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
            _: &mut tokio::io::ReadBuf<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Err(std::io::ErrorKind::BrokenPipe.into()))
        }
    }

    /// parity: EXT-EVENTS
    #[tokio::test]
    async fn failed_factory_replies_once_and_stops_admission() {
        use std::sync::atomic::{AtomicBool, Ordering};

        use tokio::io::AsyncWriteExt as _;

        let dir = tempfile::tempdir().expect("temp");
        let mut options = ovo_host::HostOptions::new(
            dir.path().to_owned(),
            ovo_config::AgentDir::new(dir.path().join("agent")),
            Arc::new(ovo_session::SystemSources),
        );
        options.session.mode = ovo_host::SessionMode::InMemory;
        let initial = AtomicBool::new(true);
        options.providers.push(Arc::new(move |_| {
            initial
                .swap(false, Ordering::SeqCst)
                .then_some(())
                .ok_or_else(|| "factory unavailable".into())
        }));
        let executor = Arc::new(LocalExecutor::new());
        let runtime = ovo_host::start(options, Arc::<LocalExecutor>::clone(&executor), |_| {})
            .await
            .expect("host");
        let runner = runtime.session().extensions();
        let mut observer = runner.observe(2);
        let (mut client, input) = tokio::io::duplex(256);
        client
            .write_all(b"{\"type\":\"new_session\",\"id\":\"fail\"}\n{\"type\":\"get_state\"}\n")
            .await
            .expect("batch");
        let (tx, mut rx) = mpsc::channel(2);
        let server = run_rpc_mode(
            std::future::ready(Startup::Session(runtime, CatalogStartup::RestoreOnly)),
            executor,
            tokio::runtime::Handle::current(),
            input,
            Box::new(Output(tx)),
            futures::stream::pending(),
            |e| panic!("duplicate failure: {e}"),
        );
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(10), server)
                .await
                .expect("server must close before EOF"),
            1
        );
        assert_eq!(
            record(&mut rx).await,
            json!({"type":"response","id":"fail","command":"new_session","success":false,"error":"factory unavailable"})
        );
        assert!(rx.recv().await.is_none());
        assert_eq!(
            futures::FutureExt::now_or_never(observer.next()),
            Some(Some(ovo_ext::ObserveItem::Event(
                ovo_ext::ObservedEvent::SessionShutdown(ovo_ext::SessionShutdownReason::New)
            )))
        );
        assert_eq!(futures::FutureExt::now_or_never(observer.next()), None);
    }

    #[tokio::test]
    async fn read_failure_disposes_the_session() {
        use tokio::io::AsyncReadExt as _;

        let dir = tempfile::tempdir().expect("temp");
        let (runtime, executor) = in_memory(dir.path()).await;
        let session = Arc::clone(runtime.session());
        let (mut client, input) = tokio::io::duplex(128);
        let (tx, mut rx) = mpsc::channel(1);
        let mut errors = Vec::new();
        let server = run_rpc_mode(
            std::future::ready(Startup::Session(runtime, CatalogStartup::RestoreOnly)),
            executor,
            tokio::runtime::Handle::current(),
            input.chain(FailedRead),
            Box::new(Output(tx)),
            futures::stream::pending(),
            |error| errors.push(error.to_owned()),
        );
        let exercise = async move {
            request(&mut client, json!({"type":"steer","message":"unsubmitted"})).await;
            assert_eq!(record(&mut rx).await["type"], "queue_update");
            assert_eq!(record(&mut rx).await["data"]["disposition"], "queued");
            drop(client);
            assert!(rx.recv().await.is_none());
        };
        assert_eq!(tokio::join!(server, exercise).0, 1);
        assert_eq!(errors.len(), 1);
        assert!(errors[0].starts_with("stdin read failed: "));
        assert!(session.read_session(|_| ()).await.is_err());
    }

    #[tokio::test]
    async fn auth_probe_failure_echoes_no_probe_text() {
        use ovo_testkit::faux::{FauxOptions, faux_provider, faux_provider_with_auth};

        let dir = tempfile::tempdir().expect("temp");
        let mut options = ovo_host::HostOptions::new(
            dir.path().to_owned(),
            ovo_config::AgentDir::new(dir.path().join("agent")),
            Arc::new(ovo_session::SystemSources),
        );
        options.session.mode = ovo_host::SessionMode::InMemory;
        options.model.pattern = Some("faux/faux-1".into());
        let mut auth = faux_provider(FauxOptions::default())
            .expect("provider")
            .provider
            .auth()
            .clone();
        let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        auth.api_key.as_mut().expect("api").check = Some(Arc::new(move |_| {
            Box::pin(std::future::ready(probe_once_then_fail(&count)))
        }));
        let faux = faux_provider_with_auth(FauxOptions::default(), auth).expect("faux");
        let provider = Arc::clone(&faux.provider);
        options.providers.push(Arc::new(move |models| {
            models.set_provider(Arc::clone(&provider));
            Ok(())
        }));
        let executor = Arc::new(LocalExecutor::new());
        let runtime = ovo_host::start(options, Arc::<LocalExecutor>::clone(&executor), |_| {})
            .await
            .expect("host");
        let (mut client, input) = tokio::io::duplex(256);
        let (tx, mut rx) = mpsc::channel(8);
        let server = run_rpc_mode(
            std::future::ready(Startup::Session(runtime, CatalogStartup::RestoreOnly)),
            executor,
            tokio::runtime::Handle::current(),
            input,
            Box::new(Output(tx)),
            futures::stream::pending(),
            |e| panic!("{e}"),
        );
        let exercise = async move {
            request(
                &mut client,
                json!({"type":"prompt","id":"p","message":"hi"}),
            )
            .await;
            let reply = record(&mut rx).await;
            assert_eq!(
                reply,
                json!({"type":"response","id":"p","command":"prompt","success":false,"error":"Authentication check failed"})
            );
            assert!(!reply.to_string().contains("ovo-probe-secret"));
            drop(client);
            assert!(rx.recv().await.is_none());
        };
        assert_eq!(tokio::join!(server, exercise).0, 0);
    }

    async fn in_memory(
        cwd: &std::path::Path,
    ) -> (ovo_harness::AgentSessionRuntime, Arc<LocalExecutor>) {
        let mut options = ovo_host::HostOptions::new(
            cwd.to_owned(),
            ovo_config::AgentDir::new(cwd.join("agent")),
            Arc::new(ovo_session::SystemSources),
        );
        options.session.mode = ovo_host::SessionMode::InMemory;
        let executor = Arc::new(LocalExecutor::new());
        let runtime = ovo_host::start(options, Arc::<LocalExecutor>::clone(&executor), |_| {})
            .await
            .expect("host");
        (runtime, executor)
    }

    #[tokio::test]
    async fn deep_tree_keeps_every_level() {
        let dir = tempfile::tempdir().expect("temp");
        let (runtime, executor) = in_memory(dir.path()).await;
        let session = runtime.session();
        for _ in 0..2048 {
            session.set_session_name("node").await.expect("append");
        }
        let (tx, mut rx) = mpsc::channel(1);
        let code = run_rpc_mode(
            std::future::ready(Startup::Session(runtime, CatalogStartup::RestoreOnly)),
            executor,
            tokio::runtime::Handle::current(),
            br#"{"type":"get_tree"}"#.as_slice(),
            Box::new(Output(tx)),
            futures::stream::pending(),
            |_| {},
        )
        .await;
        assert_eq!(code, 0);
        let record = String::from_utf8(rx.recv().await.expect("tree")).expect("UTF-8");
        serde_json::from_str::<serde::de::IgnoredAny>(&record).expect("JSON tree");
        assert_eq!(record.matches(r#""name":"node""#).count(), 2048);
        assert!(record.contains(&"]}".repeat(2048)));
    }

    #[tokio::test]
    async fn independent_commands_can_overtake() {
        let dir = tempfile::tempdir().expect("temp");
        let (runtime, executor) = in_memory(dir.path()).await;
        let session = Arc::clone(runtime.session());
        assert!(matches!(
            session
                .steer(
                    "first".into(),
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
                .follow_up("next".into(), vec![], ovo_harness::InputSource::Interactive)
                .await,
            Ok(ovo_harness::QueueOutcome::Queued {
                expansion_error: None
            })
        ));
        let (release, read) = super::common::block_writer(session).await;
        let (tx, mut rx) = mpsc::channel(2);
        let lines = b"{\"type\":\"get_state\",\"id\":\"a\"}\n{\"type\":\"unknown\",\"id\":\"z\"}\n";
        let server = run_rpc_mode(
            std::future::ready(Startup::Session(runtime, CatalogStartup::RestoreOnly)),
            executor,
            tokio::runtime::Handle::current(),
            lines.as_slice(),
            Box::new(Output(tx)),
            futures::stream::pending(),
            |_| {},
        );
        let client = async {
            let first = tokio::time::timeout(Duration::from_secs(5), rx.recv()).await;
            release.send(()).expect("release");
            read.await.expect("join");
            let record: Value = serde_json::from_slice(
                &first
                    .expect("second command blocked behind get_state")
                    .expect("first"),
            )
            .expect("response");
            assert_eq!(record["id"], "z");
            let state: Value =
                serde_json::from_slice(&rx.recv().await.expect("second")).expect("state");
            assert_eq!(state["id"], "a");
            assert_eq!(state["data"]["pendingMessageCount"], 2);
            assert!(state["data"].get("model").is_none());
        };
        assert_eq!(tokio::join!(server, client).0, 0);
    }

    struct DupCmd {
        id: &'static str,
        tag: &'static str,
        seen: Arc<std::sync::Mutex<Vec<(String, ovo_ext::Mode)>>>,
        inputs: Arc<std::sync::atomic::AtomicUsize>,
        old_ctx: Arc<std::sync::Mutex<Option<ovo_ext::ExtensionContext>>>,
        register_switch: bool,
    }

    async fn run_dup_cmd(
        tag: &'static str,
        args: String,
        ctx: ovo_ext::CommandContext,
        seen: Arc<std::sync::Mutex<Vec<(String, ovo_ext::Mode)>>>,
        old_ctx: Arc<std::sync::Mutex<Option<ovo_ext::ExtensionContext>>>,
    ) -> Result<(), ovo_ext::ExtensionError> {
        let snap = ctx.snapshot().await?;
        seen.lock()
            .expect("seen")
            .push((format!("{tag}:{args}"), snap.mode));
        *old_ctx.lock().expect("old") = Some((*ctx).clone());
        Ok(())
    }

    async fn run_switch_cmd(
        path: String,
        ctx: ovo_ext::CommandContext,
    ) -> Result<(), ovo_ext::ExtensionError> {
        let res = ctx.switch_session(std::path::PathBuf::from(path)).await?;
        if res.cancelled {
            return Err(ovo_ext::ExtensionError::Veto);
        }
        Ok(())
    }

    impl DupCmd {
        fn dup_handler(&self) -> ovo_ext::CommandHandler {
            let seen = Arc::clone(&self.seen);
            let old_ctx = Arc::clone(&self.old_ctx);
            let tag = self.tag;
            Arc::new(move |args, ctx| {
                Box::pin(run_dup_cmd(
                    tag,
                    args,
                    ctx,
                    Arc::clone(&seen),
                    Arc::clone(&old_ctx),
                ))
            })
        }

        fn switch_handler() -> ovo_ext::CommandHandler {
            Arc::new(|path, ctx| Box::pin(run_switch_cmd(path, ctx)))
        }
    }

    impl ovo_ext::Extension for DupCmd {
        fn id(&self) -> &str {
            self.id
        }

        fn register<'a>(
            &'a self,
            r: &'a mut ovo_ext::Registrar,
        ) -> futures::future::BoxFuture<'a, Result<(), ovo_ext::ExtensionError>> {
            let inputs = Arc::clone(&self.inputs);
            r.on(ovo_ext::Handler::Input(Box::new(move |_| {
                inputs.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Box::pin(std::future::ready(Ok(ovo_ext::InputAction::Continue)))
            })));
            let dup = r.register_command(ovo_ext::Command {
                name: "dup".into(),
                description: Some(format!("dup {}", self.tag)),
                handler: self.dup_handler(),
            });
            let switch = if self.register_switch {
                r.register_command(ovo_ext::Command {
                    name: "switch-to".into(),
                    description: Some("switch session".into()),
                    handler: Self::switch_handler(),
                })
            } else {
                Ok(())
            };
            Box::pin(std::future::ready(dup.and(switch)))
        }
    }

    /// parity: EXT-CONTEXT
    #[tokio::test]
    async fn extension_context_commands() {
        let dir = tempfile::tempdir().expect("temp");
        let target = dir.path().join("target.jsonl");
        let header = json!({
            "type": "session",
            "version": 3,
            "id": "rpc-target",
            "timestamp": "2027-01-01T00:00:00.000Z",
            "cwd": dir.path()
        });
        std::fs::write(&target, format!("{header}\n")).expect("target");

        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let inputs = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let old_ctx = Arc::new(std::sync::Mutex::new(None));
        let mut options = ovo_host::HostOptions::new(
            dir.path().to_owned(),
            ovo_config::AgentDir::new(dir.path().join("agent")),
            Arc::new(ovo_session::SystemSources),
        );
        options.mode = ovo_host::Mode::Rpc;
        options.extensions.push(Arc::new(DupCmd {
            id: "ext-1",
            tag: "first",
            seen: Arc::clone(&seen),
            inputs: Arc::clone(&inputs),
            old_ctx: Arc::clone(&old_ctx),
            register_switch: true,
        }));
        options.extensions.push(Arc::new(DupCmd {
            id: "ext-2",
            tag: "second",
            seen: Arc::clone(&seen),
            inputs: Arc::clone(&inputs),
            old_ctx: Arc::clone(&old_ctx),
            register_switch: false,
        }));
        let executor = Arc::new(LocalExecutor::new());
        let runtime = ovo_host::start(options, Arc::<LocalExecutor>::clone(&executor), |_| {})
            .await
            .expect("host");
        let (mut client, input) = tokio::io::duplex(512);
        let (tx, mut rx) = mpsc::channel(4);
        let server = Box::pin(run_rpc_mode(
            std::future::ready(Startup::Session(runtime, CatalogStartup::RestoreOnly)),
            executor,
            tokio::runtime::Handle::current(),
            input,
            Box::new(Output(tx)),
            futures::stream::pending(),
            |e| panic!("{e}"),
        ));
        let seen_check = Arc::clone(&seen);
        let inputs_check = Arc::clone(&inputs);
        let old_ctx_check = Arc::clone(&old_ctx);
        let dialogue = async move {
            request(&mut client, json!({"type":"get_commands","id":"cmds"})).await;
            let cmds_reply = record(&mut rx).await;
            assert_eq!(cmds_reply["id"], "cmds");
            let cmds = cmds_reply["data"]["commands"].as_array().expect("commands");
            let names: Vec<_> = cmds
                .iter()
                .filter(|c| c["source"] == "extension")
                .map(|c| c["name"].as_str().expect("name"))
                .collect();
            assert_eq!(names, vec!["dup:1", "switch-to", "dup:2"]);

            request(
                &mut client,
                json!({"type":"prompt","id":"run-dup","message":"/dup:2 hello world"}),
            )
            .await;
            assert_eq!(
                record(&mut rx).await,
                json!({"type":"response","id":"run-dup","command":"prompt","success":true,"data":{"disposition":"handled"}})
            );
            assert_eq!(
                *seen_check.lock().expect("seen"),
                vec![("second:hello world".into(), ovo_ext::Mode::Rpc)]
            );
            assert_eq!(inputs_check.load(std::sync::atomic::Ordering::SeqCst), 0);

            let captured = old_ctx_check
                .lock()
                .expect("old")
                .take()
                .expect("captured ctx");
            request(
                &mut client,
                json!({"type":"prompt","id":"do-switch","message":format!("/switch-to {}", target.display())}),
            )
            .await;
            assert_eq!(
                record(&mut rx).await,
                json!({"type":"response","id":"do-switch","command":"prompt","success":true,"data":{"disposition":"handled"}})
            );
            request(&mut client, json!({"type":"get_state","id":"state"})).await;
            let state = record(&mut rx).await;
            assert_eq!(state["data"]["sessionId"], "rpc-target");
            assert_eq!(
                captured.set_session_name("nope".into()).await,
                Err(ovo_ext::ExtensionError::StaleContext)
            );
            assert_eq!(
                captured.snapshot().await,
                Err(ovo_ext::ExtensionError::StaleContext)
            );
            drop(client);
            assert!(rx.recv().await.is_none());
        };
        let (code, ()) = tokio::time::timeout(Duration::from_secs(10), async {
            tokio::join!(server, dialogue)
        })
        .await
        .expect("rpc context commands stalled");
        assert_eq!(code, 0);
    }
}
