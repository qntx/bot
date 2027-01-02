//! Order disconnect, acknowledgement and model entry independently of event delivery.
#![expect(clippy::indexing_slicing, reason = "assert exact wire fields")]
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use ovo_ai::auth::ApiKeyAuth;
use ovo_ai::provider::ProviderAuth;
use ovo_harness::{AgentSession, AgentSessionRuntime};
use ovo_host::{HostOptions, SessionMode};
use ovo_rpc::rpc::{Startup, run_rpc_mode};
use ovo_testkit::faux::{
    FauxOptions, FauxProvider, FauxResponseStep, faux_assistant_message, faux_provider,
    faux_provider_with_auth, faux_text, faux_tool_call,
};
use ovo_tools::LocalExecutor;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt as _, AsyncWriteExt as _, DuplexStream};
use tokio::sync::{Semaphore, mpsc, oneshot};

#[path = "rpc_commands.rs"]
mod commands;

#[path = "rpc_repairs.rs"]
mod repairs;

const FAUX_MODEL: &str = "faux/faux-1";

struct Host {
    runtime: AgentSessionRuntime,
    executor: Arc<LocalExecutor>,
    faux: FauxProvider,
    hold: Arc<AtomicBool>,
    probes: Arc<Semaphore>,
}

impl Host {
    async fn start(
        root: &Path,
        account: &str,
        mode: SessionMode,
        model: &str,
        key: Option<&str>,
    ) -> Self {
        let mut options = HostOptions::new(
            root.to_owned(),
            ovo_config::AgentDir::new(root.join(account)),
            Arc::new(ovo_session::SystemSources),
        );
        options.session.mode = mode;
        options.model.pattern = Some(model.into());
        options.model.api_key = key.map(Into::into);
        let hold = Arc::new(AtomicBool::new(false));
        let probes = Arc::new(Semaphore::new(0));
        let mut auth = if root.join(account).join("models.json").is_file() {
            // Use the configured key instead of faux's always-authenticated resolver.
            ProviderAuth {
                api_key: Some(ApiKeyAuth::env_api_key("API key", &[])),
                oauth: None,
            }
        } else {
            faux_provider(FauxOptions::default())
                .expect("faux")
                .provider
                .auth()
                .clone()
        };
        let held = Arc::clone(&hold);
        let entered = Arc::clone(&probes);
        auth.api_key.as_mut().expect("key").check = Some(Arc::new(move |_| {
            if held.load(Ordering::SeqCst) {
                entered.add_permits(1);
                Box::pin(std::future::pending())
            } else {
                Box::pin(std::future::ready(Ok(Some("faux".into()))))
            }
        }));
        let faux = faux_provider_with_auth(FauxOptions::default(), auth).expect("faux");
        faux.set_responses(vec![FauxResponseStep::Message(Box::new(
            faux_assistant_message(vec![faux_text("answer")]),
        ))]);
        let provider = Arc::clone(&faux.provider);
        options.providers.push(Arc::new(move |models| {
            models.set_provider(Arc::clone(&provider));
            Ok(())
        }));
        let executor = Arc::new(LocalExecutor::new());
        let marker = key.map(str::to_owned);
        let runtime = ovo_host::start(
            options,
            Arc::<LocalExecutor>::clone(&executor),
            move |diagnostic| {
                if let Some(marker) = &marker {
                    assert!(!diagnostic.message.contains(marker));
                }
            },
        )
        .await
        .expect("host");
        Self {
            runtime,
            executor,
            faux,
            hold,
            probes,
        }
    }

    async fn memory(root: &Path) -> Self {
        Self::start(root, "agent", SessionMode::InMemory, FAUX_MODEL, None).await
    }

    async fn run(self, input: impl AsyncRead + Unpin, output: Output, expected: u8) -> Vec<String> {
        let mut errors = Vec::new();
        let code = Box::pin(run_rpc_mode(
            |_| {
                std::future::ready(Startup::Session(
                    self.runtime,
                    ovo_rpc::rpc::CatalogStartup::RestoreOnly,
                ))
            },
            self.executor,
            tokio::runtime::Handle::current(),
            input,
            Box::new(output),
            futures::stream::pending(),
            |e| errors.push(e.to_owned()),
        ))
        .await;
        assert_eq!(code, expected, "{errors:?}");
        errors
    }
}

struct Output {
    tx: mpsc::UnboundedSender<Value>,
    gate: Option<(&'static str, oneshot::Receiver<()>)>,
}

impl std::io::Write for Output {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        let record: Value = serde_json::from_slice(data)?;
        let held = self.gate.take_if(|(kind, _)| record["type"] == *kind);
        self.tx
            .send(record)
            .map_err(|_| std::io::ErrorKind::BrokenPipe)?;
        if let Some((_, gate)) = held {
            gate.blocking_recv()
                .map_err(|_| std::io::ErrorKind::BrokenPipe)?;
        }
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct Client {
    input: DuplexStream,
    records: mpsc::UnboundedReceiver<Value>,
}

fn pipes() -> (Client, DuplexStream, Output) {
    let (input, reader) = tokio::io::duplex(8192);
    let (tx, records) = mpsc::unbounded_channel();
    (Client { input, records }, reader, Output { tx, gate: None })
}

impl Client {
    async fn send(&mut self, record: Value) {
        self.input
            .write_all(format!("{record}\n").as_bytes())
            .await
            .expect("command");
    }
    async fn fill_preflight(&mut self, probes: &Semaphore, count: usize) {
        for n in 0..count {
            self.send(json!({"type":"prompt","id":n.to_string(),"message":"held"}))
                .await;
            probes.acquire().await.expect("entered").forget();
        }
    }
    async fn live_shell(&mut self) {
        self.send(json!({"type":"bash","command":"printf ready; exec sleep 60"}))
            .await;
        assert_eq!(
            self.next().await,
            json!({"type":"bash_execution_update","delta":"ready"})
        );
    }
    async fn next(&mut self) -> Value {
        self.records.recv().await.expect("record")
    }
    async fn until(&mut self, kind: &str) -> Vec<Value> {
        let mut values = Vec::new();
        loop {
            let record = self.next().await;
            let last = record["type"] == kind;
            values.push(record);
            if last {
                return values;
            }
        }
    }
    async fn close(mut self) -> Vec<Value> {
        drop(self.input);
        let mut tail = Vec::new();
        while let Some(record) = self.records.recv().await {
            tail.push(record);
        }
        tail
    }
}

async fn bounded<T>(work: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(10), work)
        .await
        .expect("RPC made no progress")
}

#[tokio::test]
async fn full_preflight_keeps_control_and_eof_live() {
    let dir = tempfile::tempdir().expect("temp");
    let host = Host::memory(dir.path()).await;
    host.hold.store(true, Ordering::SeqCst);
    let probes = Arc::clone(&host.probes);
    let (mut client, input, output) = pipes();
    let exercise = async move {
        client.fill_preflight(&probes, 256).await;
        client
            .send(json!({"type":"bash","command":"exit 1","id":"overflow"}))
            .await;
        client
            .send(json!({"type":"abort_bash","id":"control"}))
            .await;
        let records = client.close().await;
        assert_eq!(records.len(), 258);
        assert!(
            records
                .iter()
                .any(|r| r["id"] == "control" && r["success"] == true)
        );
        assert!(
            records
                .iter()
                .any(|r| r["id"] == "overflow" && r["error"] == "Too many in-flight commands")
        );
        let ids: std::collections::HashSet<_> = records
            .iter()
            .filter(|r| r["error"] == "Prompt cancelled")
            .map(|r| &r["id"])
            .collect();
        assert_eq!(ids.len(), 256);
    };
    let (errors, ()) = bounded(async { tokio::join!(host.run(input, output, 0), exercise) }).await;
    assert_eq!(errors, Vec::<String>::new());
}

#[tokio::test]
async fn repeated_controls_cannot_exclude_other_cancellation() {
    for (first, last) in [("abort", "abort_bash"), ("abort_bash", "abort")] {
        mixed_controls(first, last).await;
    }
}

async fn mixed_controls(first: &str, last: &str) {
    let dir = tempfile::tempdir().expect("temp");
    let host = Host::memory(dir.path()).await;
    host.hold.store(true, Ordering::SeqCst);
    let probes = Arc::clone(&host.probes);
    let hold = Arc::clone(&host.hold);
    let session = Arc::clone(host.runtime.session());
    let entered = hold_model(&host.faux);
    let (mut client, input, output) = pipes();
    let exercise = async move {
        client.live_shell().await;
        let held = if last == "abort" { 254 } else { 255 };
        client.fill_preflight(&probes, held).await;
        if last == "abort" {
            hold.store(false, Ordering::SeqCst);
            client.send(json!({"type":"prompt","message":"hold"})).await;
            assert_eq!(client.next().await["data"]["disposition"], "started");
            entered.await.expect("active model");
        }
        let batch = format!(
            "{{\"type\":\"{first}\"}}\n{{\"type\":\"{first}\"}}\n{{\"type\":\"{last}\"}}\n"
        );
        client
            .input
            .write_all(batch.as_bytes())
            .await
            .expect("controls");
        let mut responses = Vec::new();
        while responses.len() < 4 {
            let mut records = client.until("response").await;
            let reply = records.pop().expect("reply");
            assert!(
                reply["command"] != last || reply["success"] == true,
                "{reply}"
            );
            responses.push(reply);
        }
        assert!(
            responses
                .iter()
                .any(|r| r["command"] == first && r["success"] == true)
        );
        assert!(
            responses
                .iter()
                .any(|r| r["command"] == last && r["success"] == true)
        );
        assert!(
            responses
                .iter()
                .any(|r| r["command"] == "bash" && r["data"]["cancelled"] == true)
        );
        assert!(!session.is_streaming());
        assert!(!session.is_bash_running());
        assert_eq!(client.close().await.len(), held);
    };
    let (errors, ()) = bounded(async { tokio::join!(host.run(input, output, 0), exercise) }).await;
    assert_eq!(errors, Vec::<String>::new());
}

#[tokio::test]
async fn rejection_pressure_never_hides_disconnect() {
    for busy in [false, true] {
        for count in [256, 257] {
            check_pressure(busy, count, true).await;
        }
        // Overload itself must stop the shell, without a control or EOF.
        check_pressure(busy, 257, false).await;
    }
}

async fn check_pressure(busy: bool, count: usize, half_close: bool) {
    let dir = tempfile::tempdir().expect("temp");
    let host = Host::memory(dir.path()).await;
    let session = Arc::clone(host.runtime.session());
    host.hold.store(true, Ordering::SeqCst);
    let probes = Arc::clone(&host.probes);
    let (mut client, input, mut output) = pipes();
    let (open, gate) = oneshot::channel();
    output.gate = Some(("bash_execution_update", gate));
    let exercise = async move {
        client.live_shell().await;
        let (line, rejected) = if busy {
            client.fill_preflight(&probes, 255).await;
            ("{\"type\":\"get_tree\"}\n", "get_tree")
        } else {
            ("{}\n", "parse")
        };
        let mut batch = line.repeat(count);
        if half_close {
            batch.push_str("{\"type\":\"abort_bash\"}\n");
        }
        client
            .input
            .write_all(batch.as_bytes())
            .await
            .expect("burst");
        if half_close {
            client.input.shutdown().await.expect("EOF");
        }
        wait_idle(&session).await;
        open.send(()).expect("resume");
        let tail = client.close().await;
        assert_eq!(
            tail.iter()
                .filter(|r| r["command"] == rejected && r["success"] == false)
                .count(),
            count
        );
        assert_eq!(
            tail.iter()
                .any(|r| r["command"] == "abort_bash" && r["success"] == true),
            half_close
        );
        assert!(
            tail.iter()
                .any(|r| r["command"] == "bash" && r["data"]["cancelled"] == true)
        );
        assert_eq!(
            tail.len(),
            count + 1 + usize::from(half_close) + if busy { 255 } else { 0 }
        );
    };
    let (errors, ()) =
        bounded(async { tokio::join!(host.run(input, output, u8::from(count > 256)), exercise) })
            .await;
    if count > 256 {
        assert_eq!(errors, ["RPC reply capacity exceeded; connection closed"]);
    } else {
        assert_eq!(errors, Vec::<String>::new());
    }
}

#[tokio::test]
async fn immediate_half_close_settles_every_record() {
    let dir = tempfile::tempdir().expect("temp");
    for kind in [
        "prompt",
        "bash",
        "steer",
        "follow_up",
        "clear_queue",
        "set_steering_mode",
        "set_follow_up_mode",
    ] {
        for ending in ["", "\n"] {
            let host = Host::memory(dir.path()).await;
            let (client, _, output) = pipes();
            let line = json!({"id":"tail","type":kind,"message":"go","command":"touch unexpected","mode":"all"});
            let input = format!("{line}{ending}");
            assert_eq!(
                host.run(input.as_bytes(), output, 0).await,
                Vec::<String>::new()
            );
            let records = client.close().await;
            assert_eq!(records.len(), 1);
            let reply = &records[0];
            assert_eq!(reply["id"], "tail");
            assert_eq!(reply["command"], kind);
            assert_eq!(reply["success"], false);
            assert!(
                reply["error"]
                    .as_str()
                    .expect("error")
                    .contains("cancelled")
            );
            assert!(!dir.path().join("unexpected").exists());
        }
    }
}

fn observe_idle<F: Future<Output = ()>>(test: impl FnOnce(tokio::sync::watch::Receiver<()>) -> F) {
    let (idle, parked) = tokio::sync::watch::channel(());
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .on_thread_park(move || {
            idle.send_replace(());
        })
        .build()
        .expect("runtime");
    rt.block_on(test(parked));
}

#[test]
fn started_write_is_the_model_barrier() {
    for success in [false, true] {
        observe_idle(|parked| check_barrier(success, parked));
    }
}

async fn check_barrier(success: bool, mut parked: tokio::sync::watch::Receiver<()>) {
    use futures::Stream as _;
    let dir = tempfile::tempdir().expect("temp");
    let host = Host::memory(dir.path()).await;
    let events = host.runtime.session().subscribe();
    let state = Arc::clone(&host.faux.state);
    let (mut client, input, mut output) = pipes();
    let (open, gate) = oneshot::channel();
    output.gate = Some(("response", gate));
    let exercise = async move {
        client
            .send(json!({"type":"prompt","id":"p","message":"start"}))
            .await;
        assert_eq!(client.next().await["data"]["disposition"], "started");
        // Give every runnable task a turn while the write is still gated.
        // The independent subscription also sees an early agent start
        // even when provider dispatch is itself awaiting credentials.
        parked.mark_unchanged();
        parked.changed().await.expect("idle");
        assert_eq!(state.lock().expect("state").call_count, 0);
        assert_eq!(events.size_hint().0, 0);
        drop(events);
        if success {
            open.send(()).expect("acknowledge");
            assert!(
                client
                    .until("agent_settled")
                    .await
                    .iter()
                    .all(|r| r["type"] != "response")
            );
        } else {
            drop(open);
            // A failed acknowledgement alone must stop the session, not EOF.
            assert!(client.records.recv().await.is_none());
        }
        assert_eq!(client.close().await, Vec::<Value>::new());
        assert_eq!(
            state.lock().expect("state").call_count,
            usize::from(success)
        );
    };
    let (errors, ()) =
        bounded(async { tokio::join!(host.run(input, output, u8::from(!success)), exercise) })
            .await;
    assert_eq!(errors.len(), usize::from(!success));
}

fn hold_model(faux: &FauxProvider) -> oneshot::Receiver<()> {
    let (step, entry) = held_step();
    faux.set_responses(vec![step]);
    entry
}

fn held_step() -> (FauxResponseStep, oneshot::Receiver<()>) {
    let (entered, entry) = oneshot::channel();
    let notify = std::sync::Mutex::new(Some(entered));
    let step = FauxResponseStep::Factory(Box::new(move |_, options, _, _| {
        notify
            .lock()
            .expect("notify")
            .take()
            .expect("one call")
            .send(())
            .expect("entry");
        let signal = options.base.signal.clone().expect("cancellation");
        Box::pin(async move {
            signal.cancelled().await;
            Err("cancelled".into())
        })
    }));
    (step, entry)
}

#[tokio::test]
async fn settings_errors_are_safe_before_and_after_start() {
    let marker = format!("invalid-{}", std::process::id());
    for invalid in [
        json!({"reserveTokens":marker}),
        json!({"modelOverrides":{"faux/faux-1":marker}}),
        json!({"modelOverrides":{"faux/faux-1":{"keepRecentTokens":marker}}}),
    ] {
        check_settings(
            &marker,
            json!({"compaction":invalid}),
            SettingsCase::Compaction,
        )
        .await;
    }
}

// Even integers above the JS safe range still round-trip through f64 here.
fn numeric_marker() -> i64 {
    (1_i64 << 53) + 2 * i64::from(std::process::id())
}

#[tokio::test]
async fn numeric_compaction_errors_are_safe_between_turns() {
    let number = numeric_marker();
    let marker = number.to_string();
    for value in [json!(number), json!(marker)] {
        check_settings(
            &marker,
            json!({"compaction":{"reserveTokens":value}}),
            SettingsCase::AfterTool,
        )
        .await;
    }
}

#[tokio::test]
async fn compaction_settings_are_safe_between_turns() {
    let marker = format!("invalid-{}", std::process::id());
    check_settings(
        &marker,
        json!({"compaction":{"reserveTokens":[marker]}}),
        SettingsCase::AfterTool,
    )
    .await;
}

#[tokio::test]
async fn http_idle_timeout_errors_stay_in_band() {
    check_timeout("httpIdleTimeoutMs").await;
}

#[tokio::test]
async fn websocket_connect_timeout_errors_stay_in_band() {
    check_timeout("websocketConnectTimeoutMs").await;
}

async fn check_timeout(field: &str) {
    let marker = format!("invalid-{}", std::process::id());
    let expected = format!("Invalid {field} setting");
    let number = -numeric_marker();
    let decimal = number.to_string();
    for (key, value) in [
        (&decimal, json!(number)),
        (&decimal, json!(decimal)),
        (&marker, json!([marker])),
        (&marker, json!(marker)),
        (&marker, json!({"nested":marker})),
    ] {
        check_settings(
            key,
            json!({(field):value}),
            SettingsCase::RequestFailure(&expected),
        )
        .await;
    }
    for value in [json!(-1), Value::Null, json!(false)] {
        let scalar = format!("{expected}: {value}");
        check_settings(
            &marker,
            json!({(field):value}),
            SettingsCase::RequestFailure(&scalar),
        )
        .await;
    }
    check_settings(&marker, json!({(field):30000}), SettingsCase::Valid).await;
}

fn assert_public_chain(mut error: &dyn std::error::Error, marker: &str) {
    loop {
        assert!(!format!("{error} {error:?}").contains(marker));
        let Some(source) = error.source() else {
            return;
        };
        error = source;
    }
}

#[tokio::test]
async fn failed_api_key_command_stays_private_after_start() {
    let marker = format!("private-key-{}", std::process::id());
    check_provider(
        FAUX_MODEL,
        &marker,
        json!({"apiKey":format!("!false {marker}")}),
        SettingsCase::RequestFailure("Failed to resolve API key from shell command"),
    )
    .await;
}

#[tokio::test]
async fn failed_header_command_stays_private_after_start() {
    let marker = format!("private-header-{}", std::process::id());
    check_provider(
        FAUX_MODEL,
        &marker,
        json!({"apiKey":"!printf ok", "headers":{"X-Test":format!("!false {marker}")}}),
        SettingsCase::RequestFailure("Failed to resolve header from shell command"),
    )
    .await;
    check_provider(
        FAUX_MODEL,
        &marker,
        json!({"apiKey":format!("!printf %s {marker}"), "headers":{"X-Test":format!("!printf {marker}")}}),
        SettingsCase::Valid,
    )
    .await;
}

#[tokio::test]
async fn missing_header_variable_stays_private_after_start() {
    check_header_reference("").await;
}

#[tokio::test]
async fn missing_header_variables_stay_private_after_start() {
    let other = format!("OvoOtherRef{}", std::process::id());
    assert!(std::env::var_os(&other).is_none());
    check_header_reference(&format!(" ${{{other}}}")).await;
}

async fn check_header_reference(suffix: &str) {
    let marker = format!("OvoHeaderRef{}", std::process::id());
    assert!(std::env::var_os(&marker).is_none());
    check_provider(
        FAUX_MODEL,
        &marker,
        json!({"apiKey":format!("!printf {marker}"),
               "headers":{"Authorization":format!("Bearer ${marker}{suffix}")}}),
        SettingsCase::RequestFailure("Failed to resolve header from environment variable"),
    )
    .await;
}

#[tokio::test]
async fn failed_header_name_stays_private_after_start() {
    let marker = format!("OvoHeaderName{}", std::process::id());
    check_provider(
        FAUX_MODEL,
        &marker,
        json!({"apiKey":format!("!printf {marker}"), "headers":{(&marker):"!false"}}),
        SettingsCase::RequestFailure("Failed to resolve header from shell command"),
    )
    .await;
}

#[tokio::test]
async fn mistral_invalid_request_header_name_stays_private() {
    let marker = format!("OvoMistral{}", std::process::id());
    check_http_header(
        "mistral",
        "mistral-conversations",
        &marker,
        json!({(format!("Authorization: Bearer {marker}")):"ok"}),
        "Headers.set: invalid header name.",
    )
    .await;
}

#[tokio::test]
async fn openai_invalid_request_header_name_stays_private() {
    let marker = format!("OvoOpenAI{}", std::process::id());
    check_http_header(
        "openai",
        "openai-responses",
        &marker,
        json!({(format!("Authorization: Bearer {marker}")):"ok"}),
        "invalid request header name",
    )
    .await;
}

#[tokio::test]
async fn openai_invalid_request_header_value_stays_private() {
    let marker = format!("OvoOpenAI{}", std::process::id());
    check_http_header(
        "openai",
        "openai-responses",
        &marker,
        json!({(&marker):"first\nsecond"}),
        "invalid request header value",
    )
    .await;
}

// run_case starts the real CLI with an empty environment, so proxy variables
// cannot override httpProxy or bypass the loopback target via NO_PROXY.
fn proxy_prompt(proxy: &str, route: (&str, &str)) -> Value {
    proxy_case(proxy, route, &json!({}), &json!({"enabled":false}))
}

fn proxy_case(proxy: &str, (provider, api): (&str, &str), extra: &Value, retry: &Value) -> Value {
    let mut models = json!({"providers":{(provider):{
        "baseUrl":"http://127.0.0.1:0",
        "apiKey":format!("!printf OvoProbe{}", std::process::id()),
        "headers":{"X-Auth-Token":format!("!printf OvoToken{}", std::process::id()),
                   "X-Api-Key-Token":format!("!printf {}", numeric_marker()), "X-Trace":"ordinary"},
        "models":[{"id":"probe","api":api}]
    }}});
    models["providers"][provider]["headers"]
        .as_object_mut()
        .expect("headers")
        .extend(extra.as_object().expect("overrides").clone());
    super::rpc::run_case(&json!({
        "argv":["--mode","rpc","--model",format!("{provider}/probe")],
        "script":{}, "t0":1_767_323_045_678_i64,
        "files":{
            "agent/models.json":models.to_string(),
            "agent/settings.json":json!({"httpProxy":proxy,"retry":retry}).to_string()
        },
        "steps":[
            {"send":[r#"{"type":"prompt","id":"one","message":"start"}"#],"waitFor":{"kind":"event","type":"agent_settled"}},
            {"send":[r#"{"type":"get_messages"}"#],"waitFor":{"kind":"response"}},
            {"send":[],"waitFor":{"kind":"quiet"}}
        ]
    }))
}

const OPENAI: (&str, &str) = ("openai", "openai-responses");
const GROQ: (&str, &str) = ("groq", "openai-completions");
const ANTHROPIC: (&str, &str) = ("anthropic", "anthropic-messages");
const MISTRAL: (&str, &str) = ("mistral", "mistral-conversations");

#[test]
fn openai_invalid_proxy_stays_private_after_start() {
    let marker = format!("OvoPrivate{}", std::process::id());
    let result = proxy_prompt(&format!("http://user:{marker}@proxy.example:bad"), OPENAI);
    let (records, assistant) = proxy_result(&result, &[&marker]);
    check_assistant(
        &SettingsCase::RequestFailure("proxy resolution failed"),
        assistant,
        records,
        &result["files"].to_string(),
    );
}

fn proxy_result<'a>(result: &'a Value, markers: &[&str]) -> (&'a [Value], &'a Value) {
    assert_eq!(result["exitCode"], 0);
    assert_eq!(result["stderr"], "");
    let records = result["stdout"].as_array().expect("records");
    let stored = result["files"].to_string();
    for marker in markers {
        assert!(!stored.contains(marker));
        assert!(
            records
                .iter()
                .all(|record| !record.to_string().contains(marker))
        );
    }
    let replies: Vec<_> = records.iter().filter(|r| r["type"] == "response").collect();
    assert_eq!(replies.len(), 2);
    assert_eq!(replies[0]["data"]["disposition"], "started");
    assert_eq!(replies[1]["command"], "get_messages");
    let messages = replies[1]["data"]["messages"].as_array().expect("messages");
    (records, messages.last().expect("assistant"))
}

async fn proxy_request(proxy: &tokio::net::TcpListener) -> (tokio::net::TcpStream, String) {
    use tokio::io::{AsyncBufReadExt as _, BufReader};

    let (mut socket, _) = proxy.accept().await.expect("proxied request");
    let mut reader = BufReader::new(&mut socket);
    let mut headers = String::new();
    while !headers.ends_with("\r\n\r\n") {
        assert!(reader.read_line(&mut headers).await.expect("header") > 0);
    }
    // Consume the POST before closing the connection so unread data cannot
    // reset the socket and turn a provider rejection into a transport error.
    let length = headers
        .lines()
        .find_map(|line| line.strip_prefix("content-length: "))
        .expect("content length")
        .parse()
        .expect("bytes");
    let copied = tokio::io::copy(&mut reader.take(length), &mut tokio::io::sink())
        .await
        .expect("body");
    assert_eq!(copied, length);
    (socket, headers)
}

#[tokio::test]
async fn openai_valid_proxy_receives_request() {
    let proxy = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("proxy");
    let url = format!("http://{}", proxy.local_addr().expect("address"));
    let prompt = tokio::task::spawn_blocking(move || proxy_prompt(&url, OPENAI));
    bounded(async {
        let (mut socket, headers) = proxy_request(&proxy).await;
        assert!(headers.starts_with("POST http://127.0.0.1:0/responses HTTP/1.1\r\n"));
        socket
            .write_all(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 13\r\n\r\nproxy reached")
            .await
            .expect("reply");
        let result = prompt.await.expect("prompt");
        assert_eq!(result["exitCode"], 0);
        assert!(result["stdout"].to_string().contains("proxy reached"));
    })
    .await;
}

#[tokio::test]
async fn proxy_http_errors_keep_status_not_credentials() {
    for route in [MISTRAL, ANTHROPIC, GROQ, OPENAI] {
        let assistant = proxy_echo(route, None).await;
        assert!(
            assistant["errorMessage"]
                .as_str()
                .expect("error")
                .contains("407")
        );
    }
}

#[tokio::test]
async fn proxy_stream_errors_keep_details_not_credentials() {
    for route in [ANTHROPIC, GROQ, OPENAI] {
        proxy_echo(
            route,
            Some(|detail| json!({"type":"error","error":{"message":detail}})),
        )
        .await;
    }
}

#[tokio::test]
async fn proxy_response_failed_redacts_status_and_message() {
    let assistant = proxy_echo(OPENAI, Some(|detail| json!({
        "type":"response.failed", "response":{"status":detail, "error":{"code":"failed", "message":detail}}
    }))).await;
    assert_eq!(assistant["rawStopReason"], SAFE_DETAIL);
}

#[tokio::test]
async fn proxy_unknown_stops_are_private_before_the_first_delta() {
    for route in [MISTRAL, GROQ] {
        let assistant = proxy_echo(
            route,
            Some(|detail| {
                json!({
                    "choices":[{"finish_reason":detail,"delta":{"content":"partial"}}]
                })
            }),
        )
        .await;
        assert_eq!(assistant["rawStopReason"], SAFE_DETAIL);
        assert_eq!(assistant["content"][0]["text"], "partial");
    }
}

const SAFE_DETAIL: &str = "ordinary: <redacted> / <redacted> / <redacted> / <redacted>";

#[tokio::test]
async fn proxy_success_redacts_nested_diagnostic_details() {
    let key = format!("OvoProbe{}", std::process::id());
    let start = json!({"type":"message_start","message":{
        "id":"msg_1", "role":"assistant", "model":"probe", "content":[],
        "usage":{"input_tokens":10,"output_tokens":1},
        "input_transformations":[{"type":"cache_control","path":"messages[0]","reason":key},
            {"type":"thinking","reason":[{(&key):format!("safe {key}")}, numeric_marker(), 42]}]
    }});
    let delta = json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}});
    let body = format!(
        "event: message_start\ndata: {start}\n\nevent: message_delta\ndata: {delta}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
    );
    let result = proxy_exchange(ANTHROPIC, "200 OK", "text/event-stream", &body).await;
    let (records, assistant) = proxy_result(&result, &[&key, &numeric_marker().to_string()]);
    assert_eq!(assistant["stopReason"], "stop");
    let diagnostic = &assistant["diagnostics"][0];
    assert_eq!(diagnostic["type"], "anthropic_input_transformations");
    assert_eq!(
        diagnostic["details"]["transformations"],
        json!([
            {"type":"cache_control","path":"messages[0]","reason":"<redacted>"},
            {"type":"thinking","reason":[{"<redacted>":"safe <redacted>"}, "<redacted>", 42]}
        ])
    );
    for kind in ["message_end", "turn_end", "agent_end"] {
        assert!(
            records
                .iter()
                .any(|r| r["type"] == kind && r.to_string().contains("safe <redacted>"))
        );
    }
    assert!(result["files"].to_string().contains("safe <redacted>"));
}

async fn proxy_exchange(
    route: (&'static str, &'static str),
    status: &str,
    mime: &str,
    body: &str,
) -> Value {
    let proxy = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("proxy");
    let addr = proxy.local_addr().expect("address");
    let id = std::process::id();
    let url = format!("http://us%65r:Ovo%2BProxy{id}@{addr}");
    let prompt = tokio::task::spawn_blocking(move || proxy_prompt(&url, route));
    bounded(async {
        let (mut socket, headers) = proxy_request(&proxy).await;
        let [_, basic, key, token] = proxy_markers();
        assert!(headers.contains(&format!("proxy-authorization: Basic {basic}\r\n")));
        assert!(headers.contains(&format!("authorization: Bearer {key}\r\n")) || headers.contains(&format!("x-api-key: {key}\r\n")));
        assert!(headers.contains(&format!("x-auth-token: {token}\r\n")));
        assert!(headers.contains(&format!("x-api-key-token: {}\r\n", numeric_marker())));
        assert!(headers.contains("x-trace: ordinary\r\n"));
        let reply = format!("HTTP/1.1 {status}\r\nContent-Type: {mime}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len());
        socket.write_all(reply.as_bytes()).await.expect("reply");
        drop(socket);
        tokio::select! {
            result = prompt => Some(result.expect("prompt")),
            _ = proxy.accept() => None,
        }.expect("unexpected retry")
    }).await
}

fn proxy_markers() -> [String; 4] {
    use base64::Engine as _;
    let id = std::process::id();
    let password = format!("Ovo+Proxy{id}");
    let basic = base64::engine::general_purpose::STANDARD.encode(format!("user:{password}"));
    [
        password,
        basic,
        format!("OvoProbe{id}"),
        format!("OvoToken{id}"),
    ]
}

async fn proxy_echo(
    route: (&'static str, &'static str),
    event: Option<fn(&str) -> Value>,
) -> Value {
    let markers = proxy_markers();
    let detail = format!("ordinary: {}", markers.join(" / "));
    let (status, mime, body) = match event {
        None => ("407 Proxy Authentication Required", "text/plain", detail),
        Some(make) => {
            let data = make(&detail);
            let name = if data["type"] == "error" {
                "event: error\n"
            } else {
                ""
            };
            (
                "200 OK",
                "text/event-stream",
                format!("{name}data: {data}\n\n"),
            )
        }
    };
    let result = proxy_exchange(route, status, mime, &body).await;
    let (records, assistant) = proxy_result(&result, &markers.each_ref().map(String::as_str));
    assert_eq!(assistant["stopReason"], "error");
    assert!(
        assistant["errorMessage"]
            .as_str()
            .expect("message")
            .contains(SAFE_DETAIL)
    );
    for kind in ["message_end", "turn_end", "agent_end"] {
        assert!(
            records
                .iter()
                .any(|r| r["type"] == kind && r.to_string().contains(SAFE_DETAIL)),
            "{kind}"
        );
    }
    if event.is_none() {
        assert!(
            records
                .iter()
                .any(|r| r["type"] == "message_start" && r.to_string().contains(SAFE_DETAIL))
        );
    }
    assert!(result["files"].to_string().contains(SAFE_DETAIL));
    assistant.clone()
}

async fn check_http_header(
    provider: &str,
    api: &str,
    marker: &str,
    headers: Value,
    expected: &str,
) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("loopback");
    listener.set_nonblocking(true).expect("nonblocking");
    let config = json!({
        "baseUrl": format!("http://{}", listener.local_addr().expect("address")),
        "apiKey": format!("!printf {marker}"),
        "headers": headers,
        "models": [{"id":"probe", "api":api}]
    });
    check_provider(
        &format!("{provider}/probe"),
        marker,
        config,
        SettingsCase::RequestFailure(expected),
    )
    .await;
    assert_eq!(
        listener.accept().expect_err("no HTTP connection").kind(),
        std::io::ErrorKind::WouldBlock
    );
}

async fn check_provider(model: &str, marker: &str, config: Value, case: SettingsCase<'_>) {
    let (provider, _) = model.split_once('/').expect("provider/model");
    let dir = tempfile::tempdir().expect("temp");
    let agent = dir.path().join("agent");
    std::fs::create_dir(&agent).expect("agent");
    std::fs::write(
        agent.join("models.json"),
        json!({"providers":{(provider):config}}).to_string(),
    )
    .expect("models");
    std::fs::write(
        agent.join("settings.json"),
        r#"{"retry":{"enabled":false}}"#,
    )
    .expect("settings");
    let host = Host::start(dir.path(), "agent", SessionMode::Create, model, None).await;
    check_configured_session(host, marker, case).await;
}

enum SettingsCase<'a> {
    Valid,
    RequestFailure(&'a str),
    Compaction,
    AfterTool,
}

async fn check_settings(marker: &str, mut settings: Value, case: SettingsCase<'_>) {
    let dir = tempfile::tempdir().expect("temp");
    std::fs::create_dir(dir.path().join("agent")).expect("agent");
    settings["retry"] = json!({"enabled":false});
    std::fs::write(dir.path().join("agent/settings.json"), settings.to_string()).expect("settings");
    let host = Host::start(
        dir.path(),
        "agent",
        SessionMode::Create,
        FAUX_MODEL,
        Some(marker),
    )
    .await;
    if matches!(case, SettingsCase::AfterTool) {
        // A tool call forces the agent's prepare_next_turn compaction check.
        std::fs::write(dir.path().join("input"), "ok").expect("tool input");
        let args = std::iter::once(("path".to_owned(), json!("input"))).collect();
        let mut answer = faux_assistant_message(vec![faux_tool_call("read", args, Some("read"))]);
        answer.stop_reason = ovo_ai::types::content::StopReason::ToolUse;
        host.faux
            .set_responses(vec![FauxResponseStep::Message(Box::new(answer))]);
    }
    check_configured_session(host, marker, case).await;
}

async fn check_configured_session(host: Host, marker: &str, case: SettingsCase<'_>) {
    let compaction = matches!(case, SettingsCase::Compaction | SettingsCase::AfterTool);
    let session = Arc::clone(host.runtime.session());
    let file = session.session_file().expect("session");
    let state = Arc::clone(&host.faux.state);
    let (mut client, input, output) = pipes();
    let exercise = async move {
        client
            .send(json!({"type":"prompt","id":"one","message":"start"}))
            .await;
        let mut history = client.until("agent_settled").await;
        client.send(json!({"type":"get_messages"})).await;
        history.extend(client.until("response").await);
        if compaction {
            client
                .send(json!({"type":"prompt","id":"two","message":"again"}))
                .await;
            history.push(client.next().await);
            let failure = session
                .compact(None)
                .await
                .outcome()
                .await
                .expect_err("invalid compaction");
            history.extend(client.until("compaction_end").await);
            assert_public_chain(&failure, marker);
            let rejected =
                Box::pin(session.prompt("again".into(), ovo_harness::PromptOptions::default()))
                    .await
                    .expect_err("invalid preflight");
            assert_public_chain(&rejected, marker);
        }
        history.extend(client.close().await);
        history
    };
    let (errors, records) =
        bounded(async { tokio::join!(host.run(input, output, 0), exercise) }).await;
    let stored = std::fs::read_to_string(file).expect("persisted session");
    assert!(!stored.contains(marker));
    assert!(errors.iter().all(|error| !error.contains(marker)));
    assert!(
        records
            .iter()
            .all(|record| !record.to_string().contains(marker))
    );
    let responses: Vec<_> = records.iter().filter(|r| r["type"] == "response").collect();
    assert_eq!(responses.len(), 2 + usize::from(compaction));
    assert_eq!(responses[0]["data"]["disposition"], "started");
    assert_eq!(responses[1]["command"], "get_messages");
    assert_eq!(
        state.lock().expect("state").call_count,
        usize::from(!matches!(case, SettingsCase::RequestFailure(_)))
    );
    if compaction {
        assert_eq!(responses[2]["error"], "Invalid compaction settings");
        assert_eq!(
            errors,
            ["Prompt failed after startup: Invalid compaction settings"]
        );
    } else {
        assert_eq!(errors, Vec::<String>::new());
    }
    let messages = responses[1]["data"]["messages"]
        .as_array()
        .expect("messages");
    check_assistant(
        &case,
        messages.last().expect("assistant"),
        &records,
        &stored,
    );
}

fn check_assistant(case: &SettingsCase<'_>, assistant: &Value, records: &[Value], stored: &str) {
    assert_eq!(assistant["role"], "assistant");
    let failure = match case {
        SettingsCase::RequestFailure(message) => Some(*message),
        SettingsCase::AfterTool => Some("Invalid compaction.reserveTokens setting"),
        SettingsCase::Valid | SettingsCase::Compaction => None,
    };
    if let Some(message) = failure {
        assert_eq!(assistant["stopReason"], "error");
        assert_eq!(assistant["errorMessage"], message);
        let encoded = json!(message).to_string();
        assert!(stored.contains(&encoded));
        for kind in ["message_start", "message_end", "turn_end", "agent_end"] {
            assert!(
                records
                    .iter()
                    .any(|r| r["type"] == kind && r.to_string().contains(&encoded)),
                "{kind}"
            );
        }
    } else {
        assert_eq!(assistant["content"][0]["text"], "answer");
    }
}

#[tokio::test]
async fn missing_skill_reports_once_per_submission() {
    let dir = tempfile::tempdir().expect("temp");
    let skill = dir.path().join("agent/skills/demo/SKILL.md");
    std::fs::create_dir_all(skill.parent().expect("skill")).expect("directory");
    std::fs::write(&skill, "---\nname: demo\ndescription: Demo.\n---\nBody").expect("skill");
    let host = Host::memory(dir.path()).await;
    let entered = hold_model(&host.faux);
    std::fs::remove_file(skill).expect("remove");
    let (mut client, input, output) = pipes();
    let exercise = async move {
        let command = json!({"type":"prompt","message":"/skill:demo"});
        client.send(command.clone()).await;
        assert_eq!(client.next().await["data"]["disposition"], "started");
        entered.await.expect("model");
        client.send(command).await;
        let rejected = client.until("response").await;
        assert!(
            rejected.last().expect("reply")["error"]
                .as_str()
                .expect("error")
                .starts_with("Agent is already processing.")
        );
        for name in ["prompt", "steer", "follow_up"] {
            client
                .send(json!({"type":name,"message":"/skill:demo","streamingBehavior":"steer"}))
                .await;
            assert_eq!(client.next().await["type"], "queue_update");
            assert_eq!(client.next().await["data"]["disposition"], "queued");
        }
        client.close().await
    };
    let (errors, _) = bounded(async { tokio::join!(host.run(input, output, 0), exercise) }).await;
    assert_eq!(errors.len(), 5);
    assert!(
        errors
            .iter()
            .all(|e| e.starts_with("Extension error") && e.contains("SKILL.md"))
    );
}

async fn wait_mode(session: &AgentSession, name: &str) {
    let mode = if name == "set_steering_mode" {
        AgentSession::steering_mode
    } else {
        AgentSession::follow_up_mode
    };
    while mode(session) != ovo_agent::QueueMode::All {
        tokio::task::yield_now().await;
    }
}

#[tokio::test]
async fn settings_lock_does_not_block_control() {
    let dir = tempfile::tempdir().expect("temp");
    let host = Host::memory(dir.path()).await;
    let session = Arc::clone(host.runtime.session());
    let (mut client, input, output) = pipes();
    let exercise = async move {
        let settings = dir.path().join("agent/settings.json");
        std::fs::create_dir_all(dir.path().join("agent")).expect("agent");
        std::fs::write(&settings, "{}").expect("settings");
        let lock = settings.with_extension("json.lock");
        for (name, field) in [
            ("set_steering_mode", "steeringMode"),
            ("set_follow_up_mode", "followUpMode"),
        ] {
            std::fs::create_dir(&lock).expect("contend");
            client.send(json!({"type":name,"mode":"all"})).await;
            wait_mode(&session, name).await;
            client.send(json!({"type":"get_state"})).await;
            assert_eq!(client.next().await["data"][field], "all");
            client.live_shell().await;
            client.send(json!({"type":"abort_bash"})).await;
            let mut replies = [client.next().await, client.next().await];
            replies.sort_by_key(|r| r["command"] == "bash");
            assert_eq!(replies[0]["command"], "abort_bash");
            assert_eq!(replies[1]["data"]["cancelled"], true);
            std::fs::remove_dir(&lock).expect("unlock");
            assert_eq!(client.next().await["command"], name);
            let stored: Value =
                serde_json::from_slice(&std::fs::read(&settings).expect("file")).expect("settings");
            assert_eq!(stored[field], "all");
        }
        client.close().await
    };
    let (errors, _) = bounded(async { tokio::join!(host.run(input, output, 0), exercise) }).await;
    assert_eq!(errors, Vec::<String>::new());
}

fn one_blocking_worker(work: impl Future<Output = ()>) {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .expect("runtime")
        .block_on(bounded(work));
}

#[test]
fn stdout_does_not_occupy_the_only_blocking_worker() {
    one_blocking_worker(single_worker_io());
}

async fn single_worker_io() {
    let dir = tempfile::tempdir().expect("temp");
    let skill = dir.path().join("agent/skills/demo/SKILL.md");
    std::fs::create_dir_all(skill.parent().expect("skill")).expect("directory");
    std::fs::write(skill, "---\nname: demo\ndescription: Demo.\n---\nBody").expect("skill");
    let host = Host::memory(dir.path()).await;
    let (mut client, input, output) = pipes();
    let exercise = async move {
        client.send(json!({"type":"get_messages"})).await;
        assert_eq!(client.next().await["success"], true);
        client
            .send(json!({"type":"set_steering_mode","mode":"all"}))
            .await;
        assert_eq!(client.next().await["success"], true);
        client
            .send(json!({"type":"steer","message":"/skill:demo"}))
            .await;
        assert!(
            client.next().await["steering"][0]
                .as_str()
                .expect("skill")
                .contains("Body")
        );
        assert_eq!(client.next().await["data"]["disposition"], "queued");
        assert_eq!(client.close().await, Vec::<Value>::new());
    };
    let (errors, ()) = tokio::join!(host.run(input, output, 0), exercise);
    assert_eq!(errors, Vec::<String>::new());
}

#[test]
fn skills_share_the_catalog_and_fall_back_to_the_original_template() {
    one_blocking_worker(check_skill_snapshots());
}

async fn check_skill_snapshots() {
    let dir = tempfile::tempdir().expect("temp");
    let skill = dir.path().join("agent/skills/demo/SKILL.md");
    let templates = dir.path().join("agent/prompts");
    std::fs::create_dir_all(skill.parent().expect("skill")).expect("directory");
    std::fs::create_dir_all(&templates).expect("templates");
    std::fs::write(&skill, "---\nname: demo\ndescription: Demo.\n---\nBody").expect("skill");
    std::fs::write(templates.join("unrelated.md"), "x".repeat(4 * 1024 * 1024)).expect("template");
    std::fs::write(templates.join("skill:demo.md"), "fallback $1").expect("fallback");
    let host = Host::memory(dir.path()).await;
    let session = Arc::clone(host.runtime.session());
    let before = session.resources();
    assert_eq!(before.templates.len(), 2);
    // Hold both skill reads in the blocking queue. Each must retain a
    // reference to the existing catalog, not copy the unrelated body.
    let (open, gate) = oneshot::channel();
    let blocker = tokio::task::spawn_blocking(move || gate.blocking_recv());
    let initial = Arc::strong_count(&before.templates);
    let mut steer = std::pin::pin!(session.steer(
        "/skill:demo".into(),
        vec![],
        ovo_harness::InputSource::Interactive
    ));
    let mut follow = std::pin::pin!(session.follow_up(
        "/skill:demo".into(),
        vec![],
        ovo_harness::InputSource::Interactive
    ));
    assert!(futures::poll!(&mut steer).is_pending());
    assert!(futures::poll!(&mut follow).is_pending());
    assert_eq!(Arc::strong_count(&before.templates), initial + 2);
    open.send(()).expect("release");
    blocker.await.expect("worker").expect("gate");
    let (first, second) = tokio::join!(steer, follow);
    assert!(
        matches!(
            first,
            Ok(ovo_harness::QueueOutcome::Queued {
                expansion_error: None
            })
        ) && matches!(
            second,
            Ok(ovo_harness::QueueOutcome::Queued {
                expansion_error: None
            })
        )
    );
    assert!(session.steering_messages()[0].starts_with("<skill "));
    std::fs::remove_file(skill).expect("remove");
    assert!(matches!(
        session
            .steer(
                "/skill:demo arg".into(),
                vec![],
                ovo_harness::InputSource::Interactive
            )
            .await,
        Ok(ovo_harness::QueueOutcome::Queued {
            expansion_error: Some(_)
        })
    ));
    assert_eq!(session.steering_messages()[1], "fallback arg");
    let after = session.resources();
    assert!(Arc::ptr_eq(&before.templates, &after.templates));
    host.runtime.dispose().await;
}

#[tokio::test]
async fn deferred_shell_history_counts_every_failed_append() {
    let dir = tempfile::tempdir().expect("temp");
    let host = Host::start(dir.path(), "agent", SessionMode::Create, FAUX_MODEL, None).await;
    let file = host.runtime.session().session_file().expect("session");
    let entered = hold_model(&host.faux);
    let (mut client, input, output) = pipes();
    let exercise = async move {
        client.send(json!({"type":"prompt","message":"hold"})).await;
        assert_eq!(client.next().await["data"]["disposition"], "started");
        entered.await.expect("started");
        if file.exists() {
            std::fs::rename(&file, file.with_extension("saved")).expect("save");
        }
        std::fs::create_dir_all(file).expect("refuse writes");
        for marker in ["first", "second"] {
            client
                .send(
                    json!({"type":"bash","command":format!("printf x >> count; printf {marker}")}),
                )
                .await;
            let result = client.until("response").await;
            assert_eq!(result.last().expect("reply")["data"]["output"], marker);
        }
        client.send(json!({"type":"abort"})).await;
        let mut aborted = client.until("response").await;
        assert_eq!(aborted.last().expect("abort")["success"], true);
        aborted.extend(client.close().await);
        aborted
    };
    let (errors, aborted) =
        bounded(async { tokio::join!(host.run(input, output, 0), exercise) }).await;
    // Aborting the held model also finalized an assistant message on the refused writer.
    assert!(aborted.iter().any(|event| {
        event["type"] == "message_end" && event["message"]["role"] == "assistant"
    }));
    assert_eq!(
        std::fs::read(dir.path().join("count")).expect("side effects"),
        b"xx"
    );
    assert_eq!(
        errors,
        [
            "Prompt failed after startup: session persistence failed",
            "2 shells completed but session persistence failed"
        ]
    );
}

#[tokio::test]
async fn shell_history_failure_preserves_completed_result() {
    let dir = tempfile::tempdir().expect("temp");
    let host = Host::start(dir.path(), "agent", SessionMode::Create, FAUX_MODEL, None).await;
    let file = host.runtime.session().session_file().expect("session");
    let (mut client, input, output) = pipes();
    let exercise = async move {
        client
            .send(json!({"type":"prompt","message":"commit"}))
            .await;
        client.until("agent_settled").await;
        std::fs::rename(&file, file.with_extension("saved")).expect("save history");
        std::fs::create_dir(file).expect("refuse writes");
        client
            .send(json!({"type":"bash","command":"printf x >> count; printf result"}))
            .await;
        let result = client.until("response").await;
        assert_eq!(result.last().expect("result")["data"]["output"], "result");
        assert_eq!(client.close().await, Vec::<Value>::new());
    };
    let (errors, ()) = bounded(async { tokio::join!(host.run(input, output, 0), exercise) }).await;
    assert_eq!(
        std::fs::read(dir.path().join("count")).expect("side effect"),
        b"x"
    );
    assert_eq!(errors, ["Shell completed but session persistence failed"]);
}

#[tokio::test]
async fn restart_discards_queues_and_held_preflight() {
    let dir = tempfile::tempdir().expect("temp");
    let host = Host::start(dir.path(), "agent", SessionMode::Create, FAUX_MODEL, None).await;
    let file = host.runtime.session().session_file().expect("session");
    let hold = Arc::clone(&host.hold);
    let probes = Arc::clone(&host.probes);
    let (mut client, input, output) = pipes();
    let exercise = async move {
        client
            .send(json!({"type":"prompt","message":"committed-history"}))
            .await;
        client.until("agent_settled").await;
        for name in ["steer", "follow_up"] {
            client
                .send(json!({"type":name,"message":format!("stale-{name}")}))
                .await;
            assert_eq!(client.next().await["type"], "queue_update");
            assert_eq!(client.next().await["data"]["disposition"], "queued");
        }
        hold.store(true, Ordering::SeqCst);
        client
            .send(json!({"type":"prompt","id":"old","message":"stale-pending"}))
            .await;
        probes.acquire().await.expect("held").forget();
        let tail = client.close().await;
        assert_eq!(
            tail,
            [
                json!({"type":"response","command":"prompt","id":"old","success":false,"error":"Prompt cancelled"})
            ]
        );
    };
    let (errors, ()) = bounded(async { tokio::join!(host.run(input, output, 0), exercise) }).await;
    assert_eq!(errors, Vec::<String>::new());
    for (account, mode) in [
        (
            "agent",
            SessionMode::Open(file.to_string_lossy().into_owned()),
        ),
        ("other", SessionMode::Continue),
    ] {
        check_reopened(dir.path(), account, mode).await;
    }
}

async fn check_reopened(root: &Path, account: &str, mode: SessionMode) {
    let fresh = Host::start(root, account, mode, FAUX_MODEL, None).await;
    let (tx, mut requests) = mpsc::unbounded_channel();
    fresh
        .faux
        .set_responses(vec![FauxResponseStep::Factory(Box::new(
            move |ctx, _, _, _| {
                tx.send(format!("{:?}", ctx.messages())).expect("request");
                Box::pin(std::future::ready(Ok(faux_assistant_message(vec![
                    faux_text("ok"),
                ]))))
            },
        ))]);
    let (mut client, input, output) = pipes();
    let exercise = async move {
        client.send(json!({"type":"get_state"})).await;
        assert_eq!(client.next().await["data"]["pendingMessageCount"], 0);
        client.send(json!({"type":"get_messages"})).await;
        let messages = client.next().await.to_string();
        client
            .send(json!({"type":"prompt","message":"fresh","id":"new"}))
            .await;
        let mut records = client.until("agent_settled").await;
        records.extend(client.close().await);
        assert_eq!(
            records.iter().filter(|r| r["type"] == "response").count(),
            1
        );
        assert_eq!(records[0]["id"], "new");
        for text in [messages, requests.recv().await.expect("input")] {
            assert_eq!(text.contains("committed-history"), account == "agent");
            assert!(!text.contains("stale-"));
        }
    };
    let (errors, ()) = bounded(async { tokio::join!(fresh.run(input, output, 0), exercise) }).await;
    assert_eq!(errors, Vec::<String>::new());
}

async fn wait_idle(session: &AgentSession) {
    while session.is_streaming() || session.is_bash_running() {
        tokio::task::yield_now().await;
    }
}

#[test]
fn eof_keeps_committed_queue_update_and_cancels_unwritten_start() {
    observe_idle(check_unwritten_start);
}

async fn check_unwritten_start(mut parked: tokio::sync::watch::Receiver<()>) {
    let dir = tempfile::tempdir().expect("temp");
    let host = Host::memory(dir.path()).await;
    let session = Arc::clone(host.runtime.session());
    let state = Arc::clone(&host.faux.state);
    let (mut client, input, mut output) = pipes();
    let (open, gate) = oneshot::channel();
    output.gate = Some(("response", gate));
    let exercise = async move {
        client.send(json!({"type":"get_state"})).await;
        assert_eq!(client.next().await["command"], "get_state");
        client
            .send(json!({"type":"steer","message":"queued"}))
            .await;
        while session.pending_message_count() == 0 {
            tokio::task::yield_now().await;
        }
        client
            .send(json!({"type":"prompt","id":"p","message":"prepare"}))
            .await;
        while !session.is_streaming() {
            tokio::task::yield_now().await;
        }
        // Let the startup history read finish and the handler reach the
        // acknowledgement behind the blocked query response.
        session.read_session(|_| ()).await.expect("history barrier");
        parked.mark_unchanged();
        parked.changed().await.expect("idle");
        client.input.shutdown().await.expect("EOF");
        wait_idle(&session).await;
        open.send(()).expect("resume");
        let tail = client.close().await;
        assert_eq!(tail.len(), 3);
        assert_eq!(
            tail[0],
            json!({"type":"queue_update","steering":["queued"],"followUp":[]})
        );
        assert_eq!(tail[1]["data"]["disposition"], "queued");
        assert_eq!(
            tail[2],
            json!({"type":"response","command":"prompt","id":"p","success":false,"error":"Prompt cancelled"})
        );
        assert_eq!(state.lock().expect("state").call_count, 0);
    };
    let (errors, ()) = bounded(async { tokio::join!(host.run(input, output, 0), exercise) }).await;
    assert_eq!(errors, Vec::<String>::new());
}

#[tokio::test]
async fn eof_cancels_before_stdout_resumes() {
    let dir = tempfile::tempdir().expect("temp");
    let host = Host::memory(dir.path()).await;
    let session = Arc::clone(host.runtime.session());
    let entered = hold_model(&host.faux);
    let (mut client, input, mut output) = pipes();
    let (open, gate) = oneshot::channel();
    output.gate = Some(("bash_execution_update", gate));
    let exercise = async move {
        client.send(json!({"type":"prompt","message":"hold"})).await;
        entered.await.expect("model");
        client
            .send(json!({"type":"bash","command":"printf ready; exec sleep 60"}))
            .await;
        client.until("bash_execution_update").await;
        client.input.shutdown().await.expect("EOF");
        wait_idle(&session).await;
        open.send(()).expect("resume");
        let records = client.close().await;
        assert!(
            records
                .iter()
                .any(|r| r["command"] == "bash" && r["data"]["cancelled"] == true)
        );
    };
    let (errors, ()) = bounded(async { tokio::join!(host.run(input, output, 0), exercise) }).await;
    assert_eq!(errors, Vec::<String>::new());
}

#[tokio::test]
async fn pipe_failure_settles_live_shell() {
    let dir = tempfile::tempdir().expect("temp");
    for read in [true, false] {
        for probing in [false, true] {
            check_pipe_failure(dir.path(), read, probing).await;
        }
    }
}

async fn check_pipe_failure(root: &Path, read: bool, probing: bool) {
    let host = Host::memory(root).await;
    host.hold.store(probing, Ordering::SeqCst);
    let probes = Arc::clone(&host.probes);
    let session = Arc::clone(host.runtime.session());
    let (mut client, input, mut output) = pipes();
    let (open, gate) = oneshot::channel();
    output.gate = Some(("bash_execution_update", gate));
    let exercise = async move {
        client
            .send(json!({"type":"bash","command":"echo $$; exec sleep 60"}))
            .await;
        let event = client.next().await;
        assert!(session.is_bash_running());
        let group = event["delta"]
            .as_str()
            .expect("pid")
            .trim()
            .parse()
            .expect("group");
        if probing {
            client.send(json!({"type":"get_available_models"})).await;
            probes.acquire().await.expect("credential probe").forget();
        }
        if read {
            open.send(()).expect("ack");
            client.input.shutdown().await.expect("fail read");
        } else {
            drop(open);
        }
        assert!(client.records.recv().await.is_none());
        assert!(!session.is_bash_running());
        assert_eq!(
            super::common::live_group_members(group),
            Vec::<String>::new()
        );
    };
    let (errors, ()) = bounded(async {
        tokio::join!(
            host.run(input.chain(super::tests::FailedRead), output, 1),
            exercise
        )
    })
    .await;
    assert_eq!(errors.len(), 1);
    assert!(errors[0].starts_with(if read {
        "stdin read failed"
    } else {
        "stdout write failed"
    }));
}
