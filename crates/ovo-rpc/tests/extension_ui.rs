//! End-to-end RPC extension UI protocol tests (/// parity: RPC-EXT-UI).
#![expect(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::missing_assert_message,
    clippy::panic,
    clippy::tests_outside_test_module,
    reason = "integration test binary keeps helpers flat"
)]

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::Stream;
use futures::future::BoxFuture;
use ovo_ext::{
    Command, ConfirmRequest, EditorRequest, Extension, ExtensionError, ExtensionUi, Handler,
    InputRequest, NotifyKind, Registrar, SelectRequest, TrustDecision, TrustUi, WidgetPlacement,
};
use ovo_rpc::rpc::{CatalogStartup, ShutdownSignal, Startup, run_rpc_mode};
use ovo_testkit::faux::{FauxOptions, faux_provider, faux_provider_with_auth};
use ovo_tools::LocalExecutor;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader, DuplexStream};
use tokio::sync::{Notify, Semaphore, mpsc};

type LineReader = tokio::io::Lines<BufReader<DuplexStream>>;

struct Pipe(DuplexStream);

impl std::io::Write for Pipe {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        tokio::runtime::Handle::current().block_on(self.0.write(bytes))
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn assert_uuid_v4(id: &str) {
    let parsed = uuid::Uuid::parse_str(id).expect("valid UUID");
    assert_eq!(parsed.get_version_num(), 4, "expected UUID v4, got {id}");
}

async fn read_json(lines: &mut LineReader) -> Value {
    let line = tokio::time::timeout(Duration::from_secs(5), lines.next_line())
        .await
        .expect("timed out reading RPC record")
        .expect("stream read error")
        .expect("unexpected EOF");
    serde_json::from_str(&line).expect("valid JSONL record")
}

async fn send_json(writer: &mut DuplexStream, value: &Value) {
    let encoded = ovo_ai::json::to_string(value).expect("serialize");
    let line = format!("{encoded}\n");
    writer
        .write_all(line.as_bytes())
        .await
        .expect("write RPC line");
    writer.flush().await.expect("flush RPC line");
}

fn add_trust_marker(dir: &Path) {
    let cfg = ovo_config::project_config_dir(dir);
    std::fs::create_dir_all(&cfg).expect("create project config dir");
    std::fs::write(cfg.join("settings.json"), "{}\n").expect("write trust marker");
}

fn make_host_options(
    dir: &tempfile::TempDir,
    extensions: Vec<Arc<dyn Extension>>,
) -> ovo_host::HostOptions {
    let mut options = ovo_host::HostOptions::new(
        dir.path().to_owned(),
        ovo_config::AgentDir::new(dir.path().join("agent")),
        Arc::new(ovo_session::SystemSources),
    );
    options.session.mode = ovo_host::SessionMode::InMemory;
    options.mode = ovo_ext::Mode::Rpc;
    options.model.pattern = Some("faux/faux-1".into());
    options.extensions = extensions;
    let faux = faux_provider(FauxOptions::default()).expect("faux");
    let provider = Arc::clone(&faux.provider);
    options.providers.push(Arc::new(move |models| {
        models.set_provider(Arc::clone(&provider));
        Ok(())
    }));
    options
}

async fn spawn_server(
    mut options: ovo_host::HostOptions,
    input: DuplexStream,
    output: DuplexStream,
    signals: impl Stream<Item = ShutdownSignal> + Unpin,
) -> u8 {
    let executor = Arc::new(LocalExecutor::new());
    let exec_for_start = Arc::<LocalExecutor>::clone(&executor);
    run_rpc_mode(
        move |ui| async move {
            options.ui = ui;
            let runtime = ovo_host::start(options, exec_for_start, |_| {})
                .await
                .expect("host");
            Startup::Session(runtime, CatalogStartup::RestoreOnly)
        },
        executor,
        tokio::runtime::Handle::current(),
        input,
        Box::new(Pipe(output)),
        signals,
        |error| panic!("unexpected diagnostic: {error}"),
    )
    .await
}

#[derive(Default)]
struct RecordedAnswers {
    entries: Mutex<Vec<String>>,
}

impl RecordedAnswers {
    fn push(&self, item: impl Into<String>) {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(item.into());
    }

    fn snapshot(&self) -> Vec<String> {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

async fn exercise_all_methods(ui: Arc<dyn ExtensionUi>, log: Arc<RecordedAnswers>) {
    assert!(ui.has_ui());
    ui.notify("hello info".to_owned(), NotifyKind::Info);
    ui.notify("hello warn".to_owned(), NotifyKind::Warning);
    ui.notify("hello err".to_owned(), NotifyKind::Error);
    ui.set_status("k1".to_owned(), Some("busy".to_owned()));
    ui.set_status("k2".to_owned(), None);
    ui.set_widget(
        "w1".to_owned(),
        Some(vec!["line1".to_owned()]),
        Some(WidgetPlacement::AboveEditor),
    );
    ui.set_widget("w2".to_owned(), None, Some(WidgetPlacement::BelowEditor));
    ui.set_title("My Title".to_owned());
    ui.set_editor_text("draft".to_owned());

    let selected = ui
        .select(SelectRequest {
            title: "Pick one".to_owned(),
            options: vec!["a".to_owned(), "b".to_owned()],
            timeout: Some(Duration::from_secs(5)),
        })
        .await;
    log.push(format!("select={selected:?}"));

    let confirmed = ui
        .confirm(ConfirmRequest {
            title: "Confirm?".to_owned(),
            message: "Proceed".to_owned(),
            timeout: None,
        })
        .await;
    log.push(format!("confirm={confirmed:?}"));

    let entered = ui
        .input(InputRequest {
            title: "Name".to_owned(),
            placeholder: Some("enter".to_owned()),
            timeout: Some(Duration::from_millis(200)),
        })
        .await;
    log.push(format!("input={entered:?}"));

    let edited = ui
        .editor(EditorRequest {
            title: "Edit".to_owned(),
            prefill: Some("init".to_owned()),
        })
        .await;
    log.push(format!("editor={edited:?}"));

    let cancelled = ui
        .confirm(ConfirmRequest {
            title: "Cancel me".to_owned(),
            message: "Nope".to_owned(),
            timeout: None,
        })
        .await;
    log.push(format!("cancelled={cancelled:?}"));
}

async fn run_all_methods_cmd(
    ui: Arc<dyn ExtensionUi>,
    log: Arc<RecordedAnswers>,
) -> Result<(), ExtensionError> {
    exercise_all_methods(ui, log).await;
    Ok(())
}

struct AllMethodsExt {
    log: Arc<RecordedAnswers>,
}

impl Extension for AllMethodsExt {
    fn id(&self) -> &'static str {
        "all-methods"
    }

    fn register<'a>(&'a self, reg: &'a mut Registrar) -> BoxFuture<'a, Result<(), ExtensionError>> {
        let log = Arc::clone(&self.log);
        Box::pin(async move {
            reg.register_command(Command {
                name: "ui-all".to_owned(),
                description: Some("Exercise all 9 UI methods".to_owned()),
                handler: Arc::new(move |_args, ctx| {
                    Box::pin(run_all_methods_cmd(ctx.ui(), Arc::clone(&log)))
                }),
            })
        })
    }
}

async fn startup_trust_confirm(
    ui: Arc<dyn TrustUi>,
    log: Arc<RecordedAnswers>,
) -> Result<TrustDecision, ExtensionError> {
    let ok = ui
        .confirm(ConfirmRequest {
            title: "Trust".to_owned(),
            message: "Trust project?".to_owned(),
            timeout: None,
        })
        .await;
    log.push(format!("trust={ok:?}"));
    Ok(if ok == Some(true) {
        TrustDecision::Yes { remember: false }
    } else {
        TrustDecision::No { remember: false }
    })
}

struct StartupTrustExt {
    log: Arc<RecordedAnswers>,
}

impl Extension for StartupTrustExt {
    fn id(&self) -> &'static str {
        "startup-trust"
    }

    fn register<'a>(&'a self, reg: &'a mut Registrar) -> BoxFuture<'a, Result<(), ExtensionError>> {
        let log_trust = Arc::clone(&self.log);
        let log_start = Arc::clone(&self.log);
        Box::pin(async move {
            reg.on(Handler::ProjectTrust(Box::new(move |event| {
                Box::pin(startup_trust_confirm(
                    Arc::clone(&event.ui),
                    Arc::clone(&log_trust),
                ))
            })));
            reg.on(Handler::SessionStart(Box::new(move |_, _| {
                log_start.push("start-0".to_owned());
                Box::pin(std::future::ready(Ok(())))
            })));
            Ok(())
        })
    }
}

async fn switch_trust_dialogs(
    ui: Arc<dyn TrustUi>,
    cwd: PathBuf,
    target: PathBuf,
    log: Arc<RecordedAnswers>,
) -> Result<TrustDecision, ExtensionError> {
    if cwd == target {
        let u1 = Arc::clone(&ui);
        let u2 = Arc::clone(&ui);
        let (first, second) = futures::join!(
            u1.confirm(ConfirmRequest {
                title: "D_new_1".to_owned(),
                message: "First new trust dialog".to_owned(),
                timeout: None,
            }),
            u2.confirm(ConfirmRequest {
                title: "D_new_2".to_owned(),
                message: "Second new trust dialog".to_owned(),
                timeout: None,
            }),
        );
        log.push(format!("switch-trust=({first:?},{second:?})"));
    }
    Ok(TrustDecision::Yes { remember: false })
}

struct ReplaceIsolationExt {
    log: Arc<RecordedAnswers>,
    switch_cwd: PathBuf,
    ui_tx: mpsc::UnboundedSender<Arc<dyn ExtensionUi>>,
}

impl Extension for ReplaceIsolationExt {
    fn id(&self) -> &'static str {
        "replace-isolation"
    }

    fn register<'a>(&'a self, reg: &'a mut Registrar) -> BoxFuture<'a, Result<(), ExtensionError>> {
        let log_trust = Arc::clone(&self.log);
        let switch_cwd = self.switch_cwd.clone();
        let ui_tx = self.ui_tx.clone();
        Box::pin(async move {
            reg.on(Handler::ProjectTrust(Box::new(move |event| {
                Box::pin(switch_trust_dialogs(
                    Arc::clone(&event.ui),
                    event.cwd.clone(),
                    switch_cwd.clone(),
                    Arc::clone(&log_trust),
                ))
            })));
            reg.register_command(Command {
                name: "capture-ui".to_owned(),
                description: None,
                handler: Arc::new(move |_args, ctx| {
                    drop(ui_tx.send(ctx.ui()));
                    Box::pin(std::future::ready(Ok(())))
                }),
            })
        })
    }
}

struct DirectUiTestExt {
    ui_tx: mpsc::UnboundedSender<Arc<dyn ExtensionUi>>,
}

impl Extension for DirectUiTestExt {
    fn id(&self) -> &'static str {
        "direct-ui"
    }

    fn register<'a>(&'a self, reg: &'a mut Registrar) -> BoxFuture<'a, Result<(), ExtensionError>> {
        let tx = self.ui_tx.clone();
        Box::pin(async move {
            reg.register_command(Command {
                name: "capture".to_owned(),
                description: None,
                handler: Arc::new(move |_args, ctx| {
                    drop(tx.send(ctx.ui()));
                    Box::pin(std::future::ready(Ok(())))
                }),
            })
        })
    }
}

async fn capture_ui(
    tx: &mut DuplexStream,
    lines: &mut LineReader,
    ui_rx: &mut mpsc::UnboundedReceiver<Arc<dyn ExtensionUi>>,
    command: &str,
) -> Arc<dyn ExtensionUi> {
    send_json(
        tx,
        &json!({ "id": "cap", "type": "prompt", "message": command }),
    )
    .await;
    let reply = read_json(lines).await;
    assert_eq!(reply["id"], "cap");
    assert_eq!(reply["success"], true);
    ui_rx.recv().await.expect("captured ui")
}

async fn handle_ui_method(
    tx: &mut DuplexStream,
    msg: &Value,
    id: &str,
    first_select_id: &mut String,
) {
    let method = msg["method"].as_str().expect("string method");
    match method {
        "select" => {
            assert_eq!(msg["title"], "Pick one");
            assert_eq!(msg["options"], json!(["a", "b"]));
            assert_eq!(msg["timeout"], 5000);
            id.clone_into(first_select_id);
            send_invalid_and_valid_select(tx, id).await;
        }
        "confirm" if msg["title"] == "Confirm?" => {
            assert_eq!(msg["message"], "Proceed");
            assert!(msg.get("timeout").is_none());
            send_json(
                tx,
                &json!({ "type": "extension_ui_response", "id": id, "confirmed": true }),
            )
            .await;
        }
        "confirm" => {
            assert_eq!(msg["title"], "Cancel me");
            send_json(
                    tx,
                    &json!({ "type": "extension_ui_response", "id": *first_select_id, "value": "late" }),
                )
                .await;
            send_json(
                tx,
                &json!({ "type": "extension_ui_response", "id": id, "cancelled": true }),
            )
            .await;
        }
        "input" => {
            assert_eq!(msg["title"], "Name");
            assert_eq!(msg["placeholder"], "enter");
            assert_eq!(msg["timeout"], 200);
        }
        "editor" => {
            assert_eq!(msg["title"], "Edit");
            assert_eq!(msg["prefill"], "init");
            send_json(
                tx,
                &json!({ "type": "extension_ui_response", "id": id, "value": "edited\ntext" }),
            )
            .await;
        }
        "notify" | "setStatus" | "setWidget" | "setTitle" | "set_editor_text" => {}
        other => panic!("unexpected method {other}"),
    }
}

async fn send_invalid_and_valid_select(tx: &mut DuplexStream, id: &str) {
    let payloads = [
        json!({ "type": "extension_ui_response", "id": uuid::Uuid::new_v4().to_string(), "value": "ghost" }),
        json!({ "type": "extension_ui_response", "id": 123, "value": "bad" }),
        json!({ "type": "extension_ui_response", "id": id, "cancelled": false }),
        json!({ "type": "extension_ui_response", "id": id, "value": "a", "confirmed": true }),
        json!({ "type": "extension_ui_response", "id": id, "value": "b" }),
        json!({ "type": "extension_ui_response", "id": id, "value": "dup" }),
    ];
    for payload in payloads {
        send_json(tx, &payload).await;
    }
}

async fn run_all_methods() {
    let dir = tempfile::tempdir().expect("temp");
    let log = Arc::new(RecordedAnswers::default());
    let options = make_host_options(
        &dir,
        vec![Arc::new(AllMethodsExt {
            log: Arc::clone(&log),
        })],
    );
    let (mut tx, input) = tokio::io::duplex(64 * 1024);
    let (reader, output) = tokio::io::duplex(64 * 1024);
    let server = spawn_server(options, input, output, futures::stream::pending());
    let client = async move {
        let mut lines = BufReader::new(reader).lines();
        send_json(
            &mut tx,
            &json!({ "id": "c1", "type": "prompt", "message": "/ui-all" }),
        )
        .await;
        let mut seen_methods = HashSet::new();
        let mut seen_ids = HashSet::new();
        let mut first_select_id = String::new();
        let mut response_count = 0usize;
        loop {
            let msg = read_json(&mut lines).await;
            if msg["type"] == "response" {
                assert_eq!(msg["id"], "c1");
                assert_eq!(msg["success"], true);
                assert_eq!(msg["data"]["disposition"], "handled");
                response_count += 1;
                break;
            }
            assert_eq!(msg["type"], "extension_ui_request", "{msg}");
            let id = msg["id"].as_str().expect("string id").to_owned();
            assert_uuid_v4(&id);
            assert!(seen_ids.insert(id.clone()), "duplicate UI request id: {id}");
            let method = msg["method"].as_str().expect("string method").to_owned();
            seen_methods.insert(method);
            handle_ui_method(&mut tx, &msg, &id, &mut first_select_id).await;
        }
        assert_eq!(response_count, 1, "zero acks for extension_ui_response");
        assert_eq!(seen_methods.len(), 9, "expected all 9 UI methods");
        drop(tx);
        assert!(lines.next_line().await.expect("eof").is_none());
    };
    assert_eq!(tokio::join!(server, client).0, 0);
    assert_eq!(
        log.snapshot(),
        vec![
            r#"select=Some("b")"#,
            "confirm=Some(true)",
            "input=None",
            r#"editor=Some("edited\ntext")"#,
            "cancelled=None",
        ]
    );
}

async fn run_dialog_cap() {
    let dir = tempfile::tempdir().expect("temp");
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
    let options = make_host_options(&dir, vec![Arc::new(DirectUiTestExt { ui_tx })]);
    let (mut tx, input) = tokio::io::duplex(256 * 1024);
    let (reader, output) = tokio::io::duplex(256 * 1024);
    let server = spawn_server(options, input, output, futures::stream::pending());
    let client = async move {
        let mut lines = BufReader::new(reader).lines();
        let ui = capture_ui(&mut tx, &mut lines, &mut ui_rx, "/capture").await;
        let mut handles = Vec::new();
        for idx in 0..256usize {
            let ui = Arc::clone(&ui);
            handles.push(tokio::spawn(async move {
                ui.input(InputRequest {
                    title: format!("slot-{idx}"),
                    placeholder: None,
                    timeout: None,
                })
                .await
            }));
        }
        let mut ids = Vec::with_capacity(256);
        for _ in 0..256 {
            let req = read_json(&mut lines).await;
            let id = req["id"].as_str().expect("id").to_owned();
            assert_uuid_v4(&id);
            ids.push((id, req["title"].as_str().expect("title").to_owned()));
        }
        let overflow = ui
            .input(InputRequest {
                title: "slot-256".to_owned(),
                placeholder: None,
                timeout: None,
            })
            .await;
        assert_eq!(overflow, None);
        for (id, title) in ids.into_iter().rev() {
            send_json(
                &mut tx,
                &json!({ "type": "extension_ui_response", "id": id, "value": title }),
            )
            .await;
        }
        let mut got = Vec::new();
        for handle in handles {
            got.push(handle.await.expect("join").expect("answered"));
        }
        assert_eq!(got.len(), 256);
        assert_eq!(got[0], "slot-0");
        assert_eq!(got[255], "slot-255");
        let next_ui = Arc::clone(&ui);
        let next_task = tokio::spawn(async move {
            next_ui
                .input(InputRequest {
                    title: "after-cap".to_owned(),
                    placeholder: None,
                    timeout: None,
                })
                .await
        });
        let next_req = read_json(&mut lines).await;
        assert_eq!(next_req["title"], "after-cap");
        send_json(
            &mut tx,
            &json!({ "type": "extension_ui_response", "id": next_req["id"], "value": "ok" }),
        )
        .await;
        assert_eq!(next_task.await.expect("join"), Some("ok".to_owned()));
        drop(tx);
        assert!(lines.next_line().await.expect("eof").is_none());
    };
    assert_eq!(tokio::join!(server, client).0, 0);
}

async fn run_startup_duplex() {
    let dir = tempfile::tempdir().expect("temp");
    add_trust_marker(dir.path());
    let log = Arc::new(RecordedAnswers::default());
    let options = make_host_options(
        &dir,
        vec![Arc::new(StartupTrustExt {
            log: Arc::clone(&log),
        })],
    );
    let (mut tx, input) = tokio::io::duplex(64 * 1024);
    let (reader, output) = tokio::io::duplex(64 * 1024);
    let server = spawn_server(options, input, output, futures::stream::pending());
    let client = async move {
        let mut lines = BufReader::new(reader).lines();
        let trust_req = read_json(&mut lines).await;
        assert_eq!(trust_req["type"], "extension_ui_request");
        assert_eq!(trust_req["method"], "confirm");
        assert_eq!(trust_req["title"], "Trust");
        send_json(&mut tx, &json!({ "id": "q1", "type": "get_state" })).await;
        send_json(
            &mut tx,
            &json!({ "type": "extension_ui_response", "id": trust_req["id"], "confirmed": true }),
        )
        .await;
        let state = read_json(&mut lines).await;
        assert_eq!(state["type"], "response");
        assert_eq!(state["id"], "q1");
        assert_eq!(state["success"], true);
        drop(tx);
        assert!(lines.next_line().await.expect("eof").is_none());
    };
    assert_eq!(tokio::join!(server, client).0, 0);
    assert_eq!(log.snapshot(), vec!["trust=Some(true)", "start-0"]);
}

async fn run_startup_signal() {
    let dir = tempfile::tempdir().expect("temp");
    add_trust_marker(dir.path());
    let log = Arc::new(RecordedAnswers::default());
    let options = make_host_options(
        &dir,
        vec![Arc::new(StartupTrustExt {
            log: Arc::clone(&log),
        })],
    );
    let (mut sig_tx, signals) = futures::channel::mpsc::channel(2);
    let (_tx, input) = tokio::io::duplex(4096);
    let (reader, output) = tokio::io::duplex(4096);
    let server = spawn_server(options, input, output, signals);
    let client = async move {
        let mut lines = BufReader::new(reader).lines();
        let trust_req = read_json(&mut lines).await;
        assert_eq!(trust_req["method"], "confirm");
        sig_tx.try_send(ShutdownSignal::Term).expect("send sigterm");
    };
    assert_eq!(tokio::join!(server, client).0, 143);
    assert_eq!(
        log.snapshot().first().map(String::as_str),
        Some("trust=None")
    );
}

fn make_gated_auth_options(
    dir: &tempfile::TempDir,
    ui_tx: mpsc::UnboundedSender<Arc<dyn ExtensionUi>>,
    hold: &Arc<AtomicBool>,
    release: &Arc<Notify>,
    entered: &Arc<Semaphore>,
) -> ovo_host::HostOptions {
    let mut options = make_host_options(dir, vec![Arc::new(DirectUiTestExt { ui_tx })]);
    options.providers.clear();
    let mut auth = faux_provider(FauxOptions::default())
        .expect("faux")
        .provider
        .auth()
        .clone();
    let hold_check = Arc::clone(hold);
    let release_clone = Arc::clone(release);
    let entered_clone = Arc::clone(entered);
    auth.api_key.as_mut().expect("key").check = Some(Arc::new(move |_| {
        let flag = hold_check.load(Ordering::SeqCst);
        let notify_release = Arc::clone(&release_clone);
        let sem_entered = Arc::clone(&entered_clone);
        Box::pin(async move {
            if flag {
                sem_entered.add_permits(1);
                notify_release.notified().await;
            }
            Ok(Some("faux".to_owned()))
        })
    }));
    let gated = faux_provider_with_auth(FauxOptions::default(), auth).expect("gated faux");
    let provider = Arc::clone(&gated.provider);
    options.providers.push(Arc::new(move |models| {
        models.set_provider(Arc::clone(&provider));
        Ok(())
    }));
    options
}

async fn run_command_saturation() {
    let dir = tempfile::tempdir().expect("temp");
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
    let hold = Arc::new(AtomicBool::new(false));
    let auth_release = Arc::new(Notify::new());
    let auth_entered = Arc::new(Semaphore::new(0));
    let options = make_gated_auth_options(&dir, ui_tx, &hold, &auth_release, &auth_entered);
    let (mut tx, input) = tokio::io::duplex(256 * 1024);
    let (reader, output) = tokio::io::duplex(256 * 1024);
    let server = spawn_server(options, input, output, futures::stream::pending());
    let client = async move {
        let mut lines = BufReader::new(reader).lines();
        let ui = capture_ui(&mut tx, &mut lines, &mut ui_rx, "/capture").await;
        let ui_clone = Arc::clone(&ui);
        let waiter = tokio::spawn(async move {
            ui_clone
                .input(InputRequest {
                    title: "gate".to_owned(),
                    placeholder: None,
                    timeout: None,
                })
                .await
        });
        let gate_req = read_json(&mut lines).await;
        assert_eq!(gate_req["title"], "gate");
        hold.store(true, Ordering::SeqCst);
        send_json(
            &mut tx,
            &json!({ "id": "m0", "type": "set_model", "provider": "faux", "modelId": "faux-1" }),
        )
        .await;
        for idx in 1..256 {
            send_json(
                &mut tx,
                &json!({ "id": format!("q{idx}"), "type": "get_available_models" }),
            )
            .await;
        }
        let permit = auth_entered.acquire_many(256).await.expect("256 entered");
        drop(permit);
        send_json(&mut tx, &json!({ "id": "overflow", "type": "get_state" })).await;
        let busy = read_json(&mut lines).await;
        assert_eq!(busy["id"], "overflow");
        assert_eq!(busy["success"], false);
        assert_eq!(busy["error"], "Too many in-flight commands");
        send_json(
            &mut tx,
            &json!({ "type": "extension_ui_response", "id": gate_req["id"], "value": "unblocked" }),
        )
        .await;
        assert_eq!(waiter.await.expect("join"), Some("unblocked".to_owned()));
        hold.store(false, Ordering::SeqCst);
        auth_release.notify_waiters();
        drop(tx);
        while lines.next_line().await.expect("drain").is_some() {}
    };
    assert_eq!(tokio::join!(server, client).0, 0);
}

async fn run_replacement_isolation() {
    let dir = tempfile::tempdir().expect("temp");
    let dir2 = dir.path().join("project-two");
    std::fs::create_dir_all(&dir2).expect("dir2");
    add_trust_marker(&dir2);
    let dir2_canon = dir2.canonicalize().expect("canon dir2");
    let target_session = dir.path().join("target-session.jsonl");
    let header = json!({
        "type": "session",
        "version": 3,
        "id": "target-session-id",
        "timestamp": "2026-01-01T00:00:00.000Z",
        "cwd": dir2_canon,
    });
    std::fs::write(&target_session, format!("{header}\n")).expect("write target session");
    let log = Arc::new(RecordedAnswers::default());
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
    let options = make_host_options(
        &dir,
        vec![Arc::new(ReplaceIsolationExt {
            log: Arc::clone(&log),
            switch_cwd: dir2_canon,
            ui_tx,
        })],
    );
    let (mut tx, input) = tokio::io::duplex(64 * 1024);
    let (reader, output) = tokio::io::duplex(64 * 1024);
    let server = spawn_server(options, input, output, futures::stream::pending());
    let client = async move {
        let mut lines = BufReader::new(reader).lines();
        let ui = capture_ui(&mut tx, &mut lines, &mut ui_rx, "/capture-ui").await;
        let old_waiter = tokio::spawn(async move {
            ui.input(InputRequest {
                title: "D_old".to_owned(),
                placeholder: None,
                timeout: None,
            })
            .await
        });
        let old_req = read_json(&mut lines).await;
        assert_eq!(old_req["title"], "D_old");
        send_json(
            &mut tx,
            &json!({ "id": "sw1", "type": "switch_session", "sessionPath": target_session }),
        )
        .await;
        let first_seen = read_json(&mut lines).await;
        let second_seen = read_json(&mut lines).await;
        assert_eq!(old_waiter.await.expect("join"), None);
        let (first, second) = if first_seen["title"] == "D_new_1" {
            (first_seen, second_seen)
        } else {
            (second_seen, first_seen)
        };
        assert_eq!(first["title"], "D_new_1");
        assert_eq!(second["title"], "D_new_2");
        send_json(
            &mut tx,
            &json!({ "type": "extension_ui_response", "id": old_req["id"], "value": "stale" }),
        )
        .await;
        send_json(
            &mut tx,
            &json!({ "type": "extension_ui_response", "id": second["id"], "confirmed": false }),
        )
        .await;
        send_json(
            &mut tx,
            &json!({ "type": "extension_ui_response", "id": first["id"], "confirmed": true }),
        )
        .await;
        let sw_reply = read_json(&mut lines).await;
        assert_eq!(sw_reply["id"], "sw1");
        assert_eq!(sw_reply["success"], true);
        assert_eq!(sw_reply["data"]["cancelled"], false);
        drop(tx);
        assert!(lines.next_line().await.expect("eof").is_none());
    };
    assert_eq!(tokio::join!(server, client).0, 0);
    assert_eq!(
        log.snapshot(),
        vec!["switch-trust=(Some(true),Some(false))"]
    );
}

async fn run_live_cancel(via_signal: bool) {
    let dir = tempfile::tempdir().expect("temp");
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
    let options = make_host_options(&dir, vec![Arc::new(DirectUiTestExt { ui_tx })]);
    let (mut sig_tx, signals) = futures::channel::mpsc::channel(2);
    let (mut tx, input) = tokio::io::duplex(4096);
    let (reader, output) = tokio::io::duplex(4096);
    let server = spawn_server(options, input, output, signals);
    let client = async move {
        let mut lines = BufReader::new(reader).lines();
        let ui = capture_ui(&mut tx, &mut lines, &mut ui_rx, "/capture").await;
        let waiter = tokio::spawn(async move {
            ui.input(InputRequest {
                title: "cancel-dialog".to_owned(),
                placeholder: None,
                timeout: None,
            })
            .await
        });
        let req = read_json(&mut lines).await;
        assert_eq!(req["title"], "cancel-dialog");
        if via_signal {
            sig_tx.try_send(ShutdownSignal::Hup).expect("send sighup");
        } else {
            drop(tx);
        }
        assert_eq!(waiter.await.expect("join"), None);
        if !via_signal {
            assert!(lines.next_line().await.expect("eof").is_none());
        }
    };
    let expected = if via_signal { 129 } else { 0 };
    assert_eq!(tokio::join!(server, client).0, expected);
}

async fn run_startup_overload() {
    let dir = tempfile::tempdir().expect("temp");
    let log = Arc::new(RecordedAnswers::default());
    let log_for_start = Arc::clone(&log);
    let mut options = make_host_options(&dir, Vec::new());
    let executor = Arc::new(LocalExecutor::new());
    let exec_for_start = Arc::<LocalExecutor>::clone(&executor);
    let (mut tx, input) = tokio::io::duplex(64 * 1024);
    let (reader, output) = tokio::io::duplex(64 * 1024);
    let (diag_tx, mut diag_rx) = mpsc::unbounded_channel();
    let payload = "{}\n".repeat(513);
    tx.write_all(payload.as_bytes())
        .await
        .expect("write 513 lines");
    tx.flush().await.expect("flush overload payload");
    let server = run_rpc_mode(
        move |ui| async move {
            let answer = ui
                .confirm(ConfirmRequest {
                    title: "Trust".to_owned(),
                    message: "Allow?".to_owned(),
                    timeout: None,
                })
                .await;
            log_for_start.push(format!("startup-confirm={answer:?}"));
            options.ui = ui;
            let runtime = ovo_host::start(options, exec_for_start, |_| {})
                .await
                .expect("host");
            Startup::Session(runtime, CatalogStartup::RestoreOnly)
        },
        executor,
        tokio::runtime::Handle::current(),
        input,
        Box::new(Pipe(output)),
        futures::stream::pending(),
        move |error| drop(diag_tx.send(error.to_owned())),
    );
    let drain = async move {
        let mut lines = BufReader::new(reader).lines();
        while lines.next_line().await.expect("drain").is_some() {}
    };
    let (code, ()) = Box::pin(tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(server, drain)
    }))
    .await
    .expect("startup overload must cancel pending dialog without hanging");
    drop(tx);
    assert_eq!(code, 1);
    assert_eq!(log.snapshot(), vec!["startup-confirm=None"]);
    assert_eq!(
        diag_rx.try_recv().ok().as_deref(),
        Some("RPC reply capacity exceeded; connection closed")
    );
}

async fn run_replacement_overload() {
    let dir = tempfile::tempdir().expect("temp");
    let dir2 = dir.path().join("project-two");
    std::fs::create_dir_all(&dir2).expect("dir2");
    add_trust_marker(&dir2);
    let dir2_canon = dir2.canonicalize().expect("canon dir2");
    let target_session = dir.path().join("target-session.jsonl");
    let header = json!({
        "type": "session",
        "version": 3,
        "id": "target-overload-id",
        "timestamp": "2026-01-01T00:00:00.000Z",
        "cwd": dir2_canon,
    });
    std::fs::write(&target_session, format!("{header}\n")).expect("write target session");
    let log = Arc::new(RecordedAnswers::default());
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
    let mut options = make_host_options(
        &dir,
        vec![Arc::new(ReplaceIsolationExt {
            log: Arc::clone(&log),
            switch_cwd: dir2_canon,
            ui_tx,
        })],
    );
    let executor = Arc::new(LocalExecutor::new());
    let exec_for_start = Arc::<LocalExecutor>::clone(&executor);
    let (mut tx, input) = tokio::io::duplex(64 * 1024);
    let (reader, output) = tokio::io::duplex(64 * 1024);
    let (diag_tx, mut diag_rx) = mpsc::unbounded_channel();
    let server = run_rpc_mode(
        move |ui| async move {
            options.ui = ui;
            let runtime = ovo_host::start(options, exec_for_start, |_| {})
                .await
                .expect("host");
            Startup::Session(runtime, CatalogStartup::RestoreOnly)
        },
        executor,
        tokio::runtime::Handle::current(),
        input,
        Box::new(Pipe(output)),
        futures::stream::pending(),
        move |error| drop(diag_tx.send(error.to_owned())),
    );
    let client = async move {
        let mut lines = BufReader::new(reader).lines();
        let _ui = capture_ui(&mut tx, &mut lines, &mut ui_rx, "/capture-ui").await;
        send_json(
            &mut tx,
            &json!({ "id": "sw1", "type": "switch_session", "sessionPath": target_session }),
        )
        .await;
        let _first = read_json(&mut lines).await;
        let _second = read_json(&mut lines).await;
        let payload = "{}\n".repeat(513);
        tx.write_all(payload.as_bytes())
            .await
            .expect("write 513 lines");
        tx.flush().await.expect("flush overload payload");
        while lines.next_line().await.expect("drain").is_some() {}
        drop(tx);
    };
    let (code, ()) = Box::pin(tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(server, client)
    }))
    .await
    .expect("replacement overload must cancel pending dialogs without hanging");
    assert_eq!(code, 1);
    assert_eq!(log.snapshot(), vec!["switch-trust=(None,None)"]);
    assert_eq!(
        diag_rx.try_recv().ok().as_deref(),
        Some("RPC reply capacity exceeded; connection closed")
    );
}

/// parity: RPC-EXT-UI
#[tokio::test]
async fn extension_ui_round_trip() {
    run_all_methods().await;
    run_dialog_cap().await;
    run_startup_duplex().await;
    run_startup_signal().await;
    run_command_saturation().await;
    run_replacement_isolation().await;
    run_live_cancel(false).await;
    run_live_cancel(true).await;
}

/// parity: RPC-EXT-UI
#[tokio::test]
async fn extension_ui_overload_cancels_dialogs() {
    Box::pin(run_startup_overload()).await;
    Box::pin(run_replacement_overload()).await;
}
