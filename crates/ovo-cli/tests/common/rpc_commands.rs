//! Live command failures and competing operations outside pi's frozen transcripts.
#![expect(clippy::indexing_slicing, reason = "assert exact wire fields")]

use std::sync::Arc;

use ovo_host::SessionMode;
use ovo_testkit::faux::{
    FauxOptions, FauxResponseStep, faux_assistant_message, faux_provider_with_auth, faux_text,
};
use serde_json::{Value, json};

use super::{Client, FAUX_MODEL, Host, bounded, hold_model, pipes};

async fn exercise(host: Host, test: impl AsyncFnOnce(&mut Client)) {
    let (mut client, input, output) = pipes();
    let dialogue = async move {
        test(&mut client).await;
        assert_eq!(client.close().await, Vec::<Value>::new());
    };
    let (errors, ()) = bounded(async { tokio::join!(host.run(input, output, 0), dialogue) }).await;
    assert_eq!(errors, Vec::<String>::new());
}

impl Client {
    async fn command(&mut self, request: Value) -> Value {
        self.send(request.clone()).await;
        let reply = self.until("response").await.pop().expect("response");
        assert_eq!(reply["command"], request["type"]);
        reply
    }

    async fn select_reasoner(&mut self) {
        let switched = self
            .command(json!({"type":"set_model","provider":"second","modelId":"reasoner"}))
            .await;
        assert_eq!(switched["success"], true);
    }
}

/// parity: RPC-COMMANDS
#[tokio::test]
async fn available_models_follow_live_credentials() {
    let dir = tempfile::tempdir().expect("temp");
    let host = Host::memory(dir.path()).await;
    let session = Arc::clone(host.runtime.session());
    session.models().clear_providers();
    session
        .models()
        .set_provider(Arc::clone(&host.faux.provider));
    let mut auth = host.faux.provider.auth().clone();
    let checks = Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new()));
    let credentials = Arc::clone(&checks);
    auth.api_key.as_mut().expect("key").check = Some(Arc::new(move |_| {
        let value = credentials
            .lock()
            .expect("checks")
            .pop_front()
            .expect("scheduled probe");
        Box::pin(std::future::ready(value))
    }));
    let options = FauxOptions {
        provider: Some("second".into()),
        ..FauxOptions::default()
    };
    let second = faux_provider_with_auth(options, auth).expect("second");
    session.models().set_provider(second.provider);
    exercise(host, async move |client| {
        let query = json!({"type":"get_available_models"});
        let select = json!({"type":"set_model","provider":"second","modelId":"faux-1"});
        let available = Ok(Some("local".to_owned()));
        checks
            .lock()
            .expect("checks")
            .extend([Ok(None), available.clone(), Ok(None)]);
        let initial = client.command(query.clone()).await;
        let listed = client.command(query.clone()).await;
        let models = listed["data"]["models"].as_array().expect("models");
        assert_eq!(models.last().expect("added")["provider"], "second");
        assert_eq!(client.command(query.clone()).await, initial);
        // The credential disappears between the availability scan and check_auth.
        checks
            .lock()
            .expect("checks")
            .extend([available.clone(), Ok(None)]);
        assert_eq!(
            client.command(select.clone()).await["error"],
            "No API key for second/faux-1"
        );
        let marker = format!("denied-{}", std::process::id());
        checks.lock().expect("checks").extend([
            Err(marker.clone()),
            Err(marker.clone()),
            available,
            Err(marker.clone()),
        ]);
        for request in [query, json!({"type":"cycle_model"}), select] {
            let reply = client.command(request).await;
            assert_eq!(reply["success"], false);
            assert!(!reply.to_string().contains(&marker));
        }
        assert_eq!(checks.lock().expect("checks").len(), 0);
        assert_eq!(
            session.model().expect("unchanged").provider.as_str(),
            "faux"
        );
    })
    .await;
}

struct Call {
    model: String,
    reasoning: Value,
    messages: Vec<ovo_ai::types::message::Message>,
    respond: tokio::sync::oneshot::Sender<ovo_ai::types::message::AssistantMessage>,
}

impl Call {
    fn assert_reasoner(&self) {
        assert_eq!(self.model, "second/reasoner");
        let system =
            ovo_ai::transcript::get_current_system_message(&self.messages).expect("system");
        assert_eq!(
            system.sections.expect("sections")["model"],
            "<model>\nYou are powered by the model reasoner (provider: second).\n</model>"
        );
    }

    fn answer(self) {
        self.respond
            .send(faux_assistant_message(vec![faux_text("answer")]))
            .expect("complete");
    }
}

fn gate_requests(
    providers: &[&ovo_testkit::faux::FauxProvider],
) -> tokio::sync::mpsc::UnboundedReceiver<Call> {
    let (tx, requests) = tokio::sync::mpsc::unbounded_channel();
    let step = || {
        let tx = tx.clone();
        FauxResponseStep::Factory(Box::new(move |ctx, options, _, model| {
            let (respond, wait) = tokio::sync::oneshot::channel();
            tx.send(Call {
                model: format!("{}/{}", model.provider, model.id),
                reasoning: json!(options.reasoning),
                messages: ctx.messages().to_vec(),
                respond,
            })
            .expect("request");
            Box::pin(async move { Ok(wait.await.expect("release")) })
        }))
    };
    for provider in providers {
        provider.set_responses(std::iter::repeat_with(step).take(4).collect());
    }
    requests
}

fn gated_providers(host: &Host) -> tokio::sync::mpsc::UnboundedReceiver<Call> {
    use ovo_testkit::faux::{FauxModelDefinition, faux_provider};

    let second = faux_provider(FauxOptions {
        provider: Some("second".into()),
        models: vec![FauxModelDefinition {
            id: "reasoner".into(),
            name: None,
            reasoning: true,
            context_window: 128_000,
            max_tokens: 16_384,
            input: None,
            rank: None,
            label: None,
        }],
        ..FauxOptions::default()
    })
    .expect("second");
    let models = host.runtime.session().models();
    models.clear_providers();
    models.set_provider(Arc::clone(&host.faux.provider));
    models.set_provider(Arc::clone(&second.provider));
    gate_requests(&[&host.faux, &second])
}

#[tokio::test]
async fn queued_turns_use_the_last_selection_before_dispatch() {
    for queue in ["steer", "follow_up"] {
        for select_first in [false, true] {
            switch_during_turn(queue, select_first).await;
        }
    }
}

async fn switch_during_turn(queue: &str, select_first: bool) {
    let dir = tempfile::tempdir().expect("temp");
    let host = Host::memory(dir.path()).await;
    let mut requests = gated_providers(&host);
    exercise(host, async move |client| {
        client
            .send(json!({"type":"prompt","message":"start"}))
            .await;
        assert_eq!(client.next().await["data"]["disposition"], "started");
        let mut call = requests.recv().await.expect("active call");
        assert_eq!(call.model, FAUX_MODEL);
        for (level, expected) in [
            ("high", json!("high")),
            ("low", json!("low")),
            ("off", Value::Null),
        ] {
            let enqueue = json!({"type":queue,"message":"next"});
            if !select_first {
                assert_eq!(client.command(enqueue.clone()).await["success"], true);
            }
            if level == "high" {
                client.select_reasoner().await;
            }
            let changed = client
                .command(json!({"type":"set_thinking_level","level":level}))
                .await;
            assert_eq!(changed["success"], true);
            if select_first {
                assert_eq!(client.command(enqueue).await["success"], true);
            }
            call.answer();
            call = requests.recv().await.expect("queued call");
            call.assert_reasoner();
            assert_eq!(call.reasoning, expected);
        }
        call.answer();
        client.until("agent_settled").await;
    })
    .await;
}

#[tokio::test]
async fn retry_uses_the_live_model_section() {
    let dir = tempfile::tempdir().expect("temp");
    std::fs::create_dir(dir.path().join("agent")).expect("agent");
    std::fs::write(
        dir.path().join("agent/settings.json"),
        r#"{"retry":{"baseDelayMs":1}}"#,
    )
    .expect("settings");
    let host = Host::memory(dir.path()).await;
    let mut requests = gated_providers(&host);
    exercise(host, async move |client| {
        client.send(json!({"type":"prompt","message":"try"})).await;
        assert_eq!(client.next().await["data"]["disposition"], "started");
        let first = requests.recv().await.expect("first");
        assert_eq!(first.model, FAUX_MODEL);
        client.select_reasoner().await;
        first.respond.send(overload()).expect("fail");
        client.until("auto_retry_start").await;
        let retry = requests.recv().await.expect("retry");
        retry.assert_reasoner();
        retry.answer();
        client.until("agent_settled").await;
    })
    .await;
}

#[tokio::test]
async fn restart_preserves_selection_across_in_flight_answers() {
    for cycle in [false, true] {
        for select_first in [true, false] {
            reopen_after_switch(cycle, select_first).await;
        }
    }
}

async fn reopen_after_switch(cycle: bool, select_first: bool) {
    let dir = tempfile::tempdir().expect("temp");
    let root = dir.path();
    let host = Host::start(root, "agent", SessionMode::Create, FAUX_MODEL, None).await;
    let mut requests = gated_providers(&host);
    let file = host.runtime.session().session_file().expect("session");
    let providers = host.runtime.session().models().get_providers();
    exercise(host, async move |client| {
        client
            .send(json!({"type":"prompt","message":"first"}))
            .await;
        assert_eq!(client.next().await["data"]["disposition"], "started");
        let first = requests.recv().await.expect("first");
        assert_eq!(first.model, FAUX_MODEL);
        let switch = if cycle {
            json!({"type":"cycle_model"})
        } else {
            json!({"type":"set_model","provider":"second","modelId":"reasoner"})
        };
        if select_first {
            assert_eq!(client.command(switch.clone()).await["success"], true);
        }
        first.answer();
        client.until("agent_settled").await;
        if !select_first {
            assert_eq!(client.command(switch).await["success"], true);
        }
        let state = client.command(json!({"type":"get_state"})).await;
        assert_eq!(state["data"]["model"]["id"], "reasoner");
    })
    .await;
    // A crash can leave any complete JSONL prefix after the acknowledged switch.
    let history = std::fs::read_to_string(&file).expect("history");
    let mut prefix = String::new();
    let mut switched = false;
    let mut answered = false;
    for line in history.split_inclusive('\n') {
        prefix.push_str(line);
        let entry: Value = serde_json::from_str(line).expect("entry");
        switched |= entry["type"] == "model_change" && entry["modelId"] == "reasoner";
        answered |= entry["message"]["role"] == "assistant";
        if switched {
            std::fs::write(&file, &prefix).expect("crash prefix");
            check_reopened_selection(root, &file, providers.clone(), answered).await;
        }
    }
    assert!(switched && answered);
}

async fn check_reopened_selection(
    root: &std::path::Path,
    file: &std::path::Path,
    providers: Vec<Arc<dyn ovo_ai::provider::Provider>>,
    answered: bool,
) {
    use ovo_session::SystemSources;
    use ovo_tools::LocalExecutor;

    let mut options = ovo_host::HostOptions::new(
        root.to_owned(),
        ovo_config::AgentDir::new(root.join("agent")),
        Arc::new(SystemSources),
    );
    options.session.mode = SessionMode::Open(file.to_string_lossy().into_owned());
    options.providers.push(Arc::new(move |models| {
        for provider in &providers {
            models.set_provider(Arc::clone(provider));
        }
        Ok(())
    }));
    let reopened = ovo_host::start(options, Arc::new(LocalExecutor::new()), |_| {})
        .await
        .expect("reopen");
    let selected = reopened.session().model().expect("selection");
    assert_eq!(
        format!("{}/{}", selected.provider, selected.id),
        "second/reasoner"
    );
    let messages = json!(reopened.session().messages());
    let answer = messages
        .as_array()
        .expect("messages")
        .last()
        .expect("answer");
    if answered {
        assert_eq!(answer["role"], "assistant");
        assert_eq!(answer["provider"], "faux");
        assert_eq!(answer["model"], "faux-1");
    } else {
        assert_eq!(answer["role"], "user");
    }
    reopened.dispose().await;
}

#[tokio::test]
async fn failed_selection_write_is_one_error_reply() {
    let dir = tempfile::tempdir().expect("temp");
    let host = Host::start(dir.path(), "agent", SessionMode::Create, FAUX_MODEL, None).await;
    let file = host.runtime.session().session_file().expect("session");
    let models = host.runtime.session().models();
    models.clear_providers();
    models.set_provider(Arc::clone(&host.faux.provider));
    exercise(host, async move |client| {
        client
            .send(json!({"type":"prompt","message":"commit"}))
            .await;
        client.until("agent_settled").await;
        std::fs::rename(&file, file.with_extension("saved")).expect("save history");
        std::fs::create_dir(file).expect("refuse writes");
        let reply = client
            .command(json!({"type":"set_model","provider":"faux","modelId":"faux-1"}))
            .await;
        assert_eq!(reply["error"], "session persistence failed");
    })
    .await;
}

#[tokio::test]
async fn compact_aborts_the_active_run_first() {
    let dir = tempfile::tempdir().expect("temp");
    let host = Host::memory(dir.path()).await;
    let entered = hold_model(&host.faux);
    exercise(host, async move |client| {
        client.send(json!({"type":"prompt","message":"hold"})).await;
        assert_eq!(client.next().await["data"]["disposition"], "started");
        entered.await.expect("active model");
        client.send(json!({"type":"compact"})).await;
        let records = client.until("response").await;
        let mut events = records.iter();
        assert_eq!(
            events
                .find(|event| event["type"] == "agent_settled")
                .expect("settled")["aborted"],
            true
        );
        assert_eq!(events.next().expect("start")["type"], "compaction_start");
        assert_eq!(events.next().expect("end")["type"], "compaction_end");
        assert_eq!(events.next().expect("reply")["command"], "compact");
    })
    .await;
}

#[tokio::test]
async fn summary_retries_use_the_selection_after_the_failed_attempt() {
    let dir = tempfile::tempdir().expect("temp");
    std::fs::create_dir(dir.path().join("agent")).expect("agent");
    std::fs::write(
        dir.path().join("agent/settings.json"),
        r#"{"compaction":{"reserveTokens":8,"keepRecentTokens":8},"retry":{"baseDelayMs":1}}"#,
    )
    .expect("settings");
    let host = Host::memory(dir.path()).await;
    let mut requests = gated_providers(&host);
    exercise(host, async move |client| {
        for message in ["first exchange", "second exchange"] {
            client
                .send(json!({"type":"prompt","message":message}))
                .await;
            requests.recv().await.expect("turn").answer();
            client.until("agent_settled").await;
        }
        client.send(json!({"type":"compact"})).await;
        let first = requests.recv().await.expect("summary");
        assert_eq!(first.model, FAUX_MODEL);
        client.select_reasoner().await;
        let changed = client
            .command(json!({"type":"set_thinking_level","level":"high"}))
            .await;
        assert_eq!(changed["success"], true);
        first.respond.send(overload()).expect("fail first attempt");
        let retry = requests.recv().await.expect("retry");
        assert_eq!(retry.model, "second/reasoner");
        assert_eq!(retry.reasoning, "high");
        retry.answer();
        let records = client.until("response").await;
        assert_eq!(records.last().expect("compact")["success"], true);
    })
    .await;
}

#[tokio::test]
async fn cancelled_summary_has_one_reply() {
    let dir = tempfile::tempdir().expect("temp");
    std::fs::create_dir(dir.path().join("agent")).expect("agent");
    std::fs::write(
        dir.path().join("agent/settings.json"),
        r#"{"compaction":{"reserveTokens":8,"keepRecentTokens":8}}"#,
    )
    .expect("settings");
    let host = Host::memory(dir.path()).await;
    let (held, summary) = super::held_step();
    let answer =
        |text| FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text(text)])));
    host.faux.set_responses(vec![
        answer("first answer"),
        answer("second answer"),
        held,
        FauxResponseStep::Message(Box::new(overload())),
        answer("unexpected retry"),
    ]);
    exercise(host, async move |client| {
        for message in ["first exchange", "second exchange"] {
            client
                .send(json!({"type":"prompt","message":message}))
                .await;
            client.until("agent_settled").await;
        }
        client.send(json!({"type":"compact"})).await;
        summary.await.expect("summary started");
        client.send(json!({"type":"abort"})).await;
        let end = client.until("compaction_end").await;
        assert_eq!(end.last().expect("end")["aborted"], true);
        let mut replies = [client.next().await, client.next().await];
        replies.sort_by_key(|reply| reply["command"].to_string());
        assert_eq!(replies[0]["command"], "abort");
        assert_eq!(replies[1]["error"], "Compaction cancelled");
        let disabled = client
            .command(json!({"type":"set_auto_retry","enabled":false}))
            .await;
        assert_eq!(disabled["success"], true);
        let failed = client.command(json!({"type":"compact"})).await;
        assert_eq!(failed["success"], false);
        assert!(
            failed["error"]
                .as_str()
                .expect("summary error")
                .contains("Overloaded")
        );
    })
    .await;
}

fn overload() -> ovo_ai::types::message::AssistantMessage {
    use ovo_testkit::faux::{FauxMessageOptions, faux_assistant_message_with};
    faux_assistant_message_with(
        vec![],
        &FauxMessageOptions {
            stop_reason: Some(ovo_ai::types::content::StopReason::Error),
            error_message: Some("529 overloaded_error: Overloaded".into()),
            ..FauxMessageOptions::default()
        },
    )
}

#[tokio::test]
async fn abort_retry_does_not_wait_for_stdout() {
    for blocked_at in ["agent_end", "auto_retry_start"] {
        abort_with_blocked_writer(blocked_at).await;
    }
}

async fn abort_with_blocked_writer(blocked_at: &'static str) {
    use futures::StreamExt as _;
    use ovo_harness::SessionEvent;

    let dir = tempfile::tempdir().expect("temp");
    std::fs::create_dir(dir.path().join("agent")).expect("agent");
    std::fs::write(
        dir.path().join("agent/settings.json"),
        r#"{"retry":{"baseDelayMs":30000}}"#,
    )
    .expect("settings");
    let host = Host::memory(dir.path()).await;
    host.faux
        .set_responses(vec![FauxResponseStep::Message(Box::new(overload()))]);
    let session = Arc::clone(host.runtime.session());
    let (mut client, input, mut output) = pipes();
    let (release, gate) = tokio::sync::oneshot::channel();
    output.gate = Some((blocked_at, gate));
    let mut events = session.subscribe();
    let dialogue = async move {
        client
            .send(json!({"type":"prompt","message":"overload"}))
            .await;
        client.until(blocked_at).await;
        while !matches!(
            events.next().await.expect("event"),
            SessionEvent::AutoRetryStart { .. }
        ) {}
        client.send(json!({"type":"abort_retry"})).await;
        while !matches!(
            events.next().await.expect("event"),
            SessionEvent::AgentSettled { .. }
        ) {}
        release.send(()).expect("release");
        let records = client.until("agent_settled").await;
        let mut wire = records.iter();
        assert!(wire.any(|event| event["type"] == "auto_retry_end"));
        assert_eq!(wire.next().expect("reply")["command"], "abort_retry");
        assert_eq!(
            client.command(json!({"type":"abort_retry"})).await["success"],
            true
        );
        assert_eq!(client.close().await, Vec::<Value>::new());
    };
    let (errors, ()) = bounded(async { tokio::join!(host.run(input, output, 0), dialogue) }).await;
    assert_eq!(errors, Vec::<String>::new());
}

#[tokio::test]
async fn unsafe_settings_rewrites_do_not_disable_image_blocking() {
    for before_startup in [true, false] {
        for value in [
            "18446744073709551617",
            "-9223372036854775809",
            r#""\ud800""#,
        ] {
            check_image_blocking(value, before_startup).await;
        }
    }
}

async fn check_image_blocking(value: &str, before_startup: bool) {
    use std::os::unix::fs::PermissionsExt as _;
    const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    let dir = tempfile::tempdir().expect("temp");
    let file = dir.path().join("agent/settings.json");
    std::fs::create_dir(dir.path().join("agent")).expect("agent");
    let original = format!(r#"{{"images":{{"blockImages":true}},"retry":{{"other":[{value}]}}}}"#);
    let initial = if before_startup {
        &original
    } else {
        r#"{"images":{"blockImages":true}}"#
    };
    std::fs::write(&file, initial).expect("settings");
    let host = Host::memory(dir.path()).await;
    if !before_startup {
        std::fs::write(&file, &original).expect("concurrent edit");
    }
    let mode = std::fs::metadata(&file).expect("file").permissions().mode();
    let mut requests = gate_requests(&[&host.faux]);
    exercise(host, async move |client| {
        for command in ["set_auto_compaction", "set_auto_retry"] {
            client
                .send(json!({
                    "type":"prompt", "message":"look",
                    "images":[{"type":"image","data":PNG,"mimeType":"image/png"}]
                }))
                .await;
            let call = requests.recv().await.expect("provider");
            let input = json!(call.messages).to_string();
            assert!(input.contains("Image reading is disabled."));
            assert!(!input.contains("\"type\":\"image\""));
            call.answer();
            client.until("agent_settled").await;
            let reply = client
                .command(json!({"type":command,"enabled":false}))
                .await;
            assert_eq!(reply["error"], "Failed to save setting", "{value}");
        }
    })
    .await;
    assert_eq!(std::fs::read_to_string(&file).expect("unchanged"), original);
    assert_eq!(
        std::fs::metadata(&file).expect("file").permissions().mode(),
        mode
    );
}

#[tokio::test]
async fn failed_recovery_edits_do_not_overwrite_another_host() {
    for (failed, unrelated) in [("retry", "compaction"), ("compaction", "retry")] {
        check_competing_edits(failed, unrelated).await;
    }
}

async fn check_competing_edits(failed: &str, unrelated: &str) {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = tempfile::tempdir().expect("temp");
    let file = dir.path().join("agent/settings.json");
    std::fs::create_dir(dir.path().join("agent")).expect("agent");
    std::fs::write(&file, "{}").expect("settings");
    let first = Host::memory(dir.path()).await;
    let other = Host::memory(dir.path()).await;
    let live = Arc::clone(first.runtime.session());
    Box::pin(exercise(first, async move |a| {
        let edit =
            |key: &str, enabled: bool| json!({"type":format!("set_auto_{key}"),"enabled":enabled});
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o400)).expect("deny");
        assert_eq!(
            a.command(edit(failed, true)).await["error"],
            "Failed to save setting"
        );
        assert_eq!(std::fs::read(&file).expect("refused"), b"{}");
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).expect("allow");
        exercise(other, async |b| {
            assert_eq!(b.command(edit(failed, false)).await["success"], true);
        })
        .await;
        let read = || {
            serde_json::from_slice::<Value>(&std::fs::read(&file).expect("read")).expect("settings")
        };
        assert_eq!(read()[failed]["enabled"], false);
        assert_eq!(a.command(edit(unrelated, false)).await["success"], true);
        let saved = read();
        assert_eq!(saved[failed]["enabled"], false);
        assert_eq!(saved[unrelated]["enabled"], false);
        assert_eq!(live.auto_retry_enabled(), failed == "retry");
        assert_eq!(live.auto_compaction_enabled(), failed == "compaction");
        assert_eq!(a.command(edit(failed, true)).await["success"], true);
        assert_eq!(read()[failed]["enabled"], true);
    }))
    .await;
}

#[tokio::test]
async fn recovery_settings_survive_restart_and_report_failed_writes() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = tempfile::tempdir().expect("temp");
    let file = dir.path().join("agent/settings.json");
    std::fs::create_dir(dir.path().join("agent")).expect("agent");
    let unrelated = json!([9_007_199_254_740_993_u64, u64::MAX, i64::MIN, 0.25]);
    std::fs::write(&file, json!({"unrelated": unrelated}).to_string()).expect("settings");
    let host = Host::memory(dir.path()).await;
    let session = Arc::clone(host.runtime.session());
    exercise(host, async move |client| {
        for kind in ["set_auto_compaction", "set_auto_retry"] {
            let reply = client.command(json!({"type":kind,"enabled":false})).await;
            assert_eq!(reply["success"], true);
            assert!(reply.get("data").is_none());
        }
        assert!(!session.auto_retry_enabled());
        assert!(!session.auto_compaction_enabled());
    })
    .await;
    let settings: Value =
        serde_json::from_slice(&std::fs::read(&file).expect("read")).expect("settings");
    assert_eq!(settings["unrelated"], unrelated);
    let mode = std::fs::metadata(&file)
        .expect("metadata")
        .permissions()
        .mode();
    assert_eq!(mode & 0o077, 0);
    let restarted = Host::memory(dir.path()).await;
    let live = Arc::clone(restarted.runtime.session());
    assert!(!live.auto_retry_enabled());
    assert!(!live.auto_compaction_enabled());
    let invalid = b"{\"unknown\":\"\xff\"}";
    std::fs::write(&file, invalid).expect("undecodable input");
    exercise(restarted, async move |client| {
        for kind in ["set_auto_compaction", "set_auto_retry"] {
            let reply = client.command(json!({"type":kind,"enabled":true})).await;
            assert_eq!(reply["error"], "Failed to save setting");
        }
        assert!(live.auto_retry_enabled());
        assert!(live.auto_compaction_enabled());
    })
    .await;
    assert_eq!(std::fs::read(&file).expect("preserved"), invalid);
    assert_eq!(
        std::fs::metadata(&file)
            .expect("metadata")
            .permissions()
            .mode(),
        mode
    );
}
