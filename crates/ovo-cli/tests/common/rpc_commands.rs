//! Live command failures and competing operations outside pi's frozen transcripts.
#![expect(clippy::indexing_slicing, reason = "assert exact wire fields")]

use std::sync::Arc;

use ovo_host::SessionMode;
use ovo_testkit::faux::{
    FauxOptions, FauxResponseStep, faux_assistant_message, faux_provider_with_auth, faux_text,
};
use serde_json::{Value, json};

use super::{Client, FAUX_MODEL, Host, bounded, hold_model, pipes};

#[path = "rpc_selection.rs"]
mod selection;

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

#[tokio::test]
async fn model_replies_hide_endpoint_credentials_without_changing_transport() {
    use ovo_ai::provider::{ModelOverlay, overlay_models};
    use ovo_ai::types::model::AnyModel;

    let dir = tempfile::tempdir().expect("temp");
    let host = Host::memory(dir.path()).await;
    let session = Arc::clone(host.runtime.session());
    let marker = format!("private-{}", std::process::id());
    let mut model = host.faux.get_model().clone();
    model.base_url = format!("https://user:{marker}@example.test/api?key={marker}#{marker}");
    model.headers = Some(std::iter::once(("Authorization".into(), json!(marker))).collect());
    model.extra.insert("apiKey".into(), json!(marker));
    session.models().clear_providers();
    session.models().set_provider(overlay_models(
        Arc::clone(&host.faux.provider),
        ModelOverlay::new(vec![AnyModel::Chat(Box::new(model.clone()))]),
    ));
    Box::pin(exercise(host, async move |client| {
        for request in [
            json!({"type":"get_available_models"}),
            json!({"type":"set_model","provider":"faux","modelId":"faux-1"}),
            json!({"type":"get_state"}),
        ] {
            let reply = client.command(request).await;
            assert_eq!(reply["success"], true);
            let wire = reply.to_string();
            assert!(!wire.contains(&marker));
            assert!(wire.contains("https://example.test/api"));
        }
        assert!(session.model().is_some_and(|selected| selected == model));
    }))
    .await;
}

#[tokio::test]
async fn model_switch_cannot_redirect_a_prepared_prompt() {
    for provider in ["faux", "second"] {
        let dir = tempfile::tempdir().expect("temp");
        let host = Host::memory(dir.path()).await;
        let session = Arc::clone(host.runtime.session());
        let first = Arc::clone(&host.faux.state);
        let second = ovo_testkit::faux::faux_provider(FauxOptions {
            provider: Some("second".into()),
            ..FauxOptions::default()
        })
        .expect("second");
        session.models().clear_providers();
        session
            .models()
            .set_provider(Arc::clone(&host.faux.provider));
        session.models().set_provider(second.provider);
        let (mut client, input, mut output) = pipes();
        let (release, gate) = tokio::sync::oneshot::channel();
        output.gate = Some(("response", gate));
        let dialogue = async move {
            client
                .send(json!({"type":"prompt","message":"start"}))
                .await;
            assert_eq!(client.next().await["data"]["disposition"], "started");
            Box::pin(session.set_model(provider, "faux-1", std::future::pending::<()>()))
                .await
                .expect("select");
            release.send(()).expect("acknowledge");
            let events = client.until("agent_settled").await;
            assert_eq!(
                events.last().expect("settled")["aborted"],
                provider != "faux"
            );
            assert_eq!(
                first.lock().expect("first").call_count,
                usize::from(provider == "faux")
            );
            assert_eq!(second.state.lock().expect("second").call_count, 0);
            assert_eq!(client.close().await, Vec::<Value>::new());
        };
        let (errors, ()) =
            bounded(async { tokio::join!(host.run(input, output, 0), dialogue) }).await;
        assert_eq!(errors, Vec::<String>::new());
    }
}

#[tokio::test]
async fn broken_input_drops_pending_availability_probes() {
    use tokio::io::AsyncReadExt as _;

    let dir = tempfile::tempdir().expect("temp");
    let host = Host::memory(dir.path()).await;
    host.hold.store(true, std::sync::atomic::Ordering::SeqCst);
    let probes = Arc::clone(&host.probes);
    let (mut client, input, output) = pipes();
    let dialogue = async move {
        client.send(json!({"type":"get_available_models"})).await;
        probes.acquire().await.expect("entered").forget();
        assert_eq!(client.close().await, Vec::<Value>::new());
    };
    let (errors, ()) = bounded(async {
        tokio::join!(
            host.run(input.chain(crate::tests::FailedRead), output, 1),
            dialogue
        )
    })
    .await;
    assert_eq!(errors.len(), 1);
    assert!(errors[0].starts_with("stdin read failed: "));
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
        overload(),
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

fn overload() -> FauxResponseStep {
    use ovo_testkit::faux::{FauxMessageOptions, faux_assistant_message_with};
    let error = faux_assistant_message_with(
        vec![],
        &FauxMessageOptions {
            stop_reason: Some(ovo_ai::types::content::StopReason::Error),
            error_message: Some("529 overloaded_error: Overloaded".into()),
            ..FauxMessageOptions::default()
        },
    );
    FauxResponseStep::Message(Box::new(error))
}

#[tokio::test]
async fn abort_retry_does_not_wait_for_stdout() {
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
    host.faux.set_responses(vec![overload()]);
    let session = Arc::clone(host.runtime.session());
    let (mut client, input, mut output) = pipes();
    let (release, gate) = tokio::sync::oneshot::channel();
    output.gate = Some(("auto_retry_start", gate));
    let dialogue = async move {
        client
            .send(json!({"type":"prompt","message":"overload"}))
            .await;
        client.until("auto_retry_start").await;
        let mut events = session.subscribe();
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

fn seed_integer_settings(file: &std::path::Path, n: i128) {
    use std::os::unix::fs::PermissionsExt as _;

    let text = format!(
        r#"{{"images":{{"blockImages":true}},"compaction":{{"enabled":false}},"unrelated":[{{"n":{n}}}],"quoted":"\"18446744073709551617\"","decimal":1.25e-5}}"#
    );
    std::fs::write(file, text).expect("fixture");
    std::fs::set_permissions(file, std::fs::Permissions::from_mode(0o640)).expect("mode");
}

async fn check_recovery_integer(client: &mut Client, file: &std::path::Path, kind: &str, n: i128) {
    use std::os::unix::fs::PermissionsExt as _;

    let text = std::fs::read_to_string(file).expect("original");
    let mode = || {
        std::fs::metadata(file)
            .expect("metadata")
            .permissions()
            .mode()
    };
    let before = mode();
    let reply = client.command(json!({"type":kind,"enabled":false})).await;
    let saved = std::fs::read_to_string(file).expect("settings");
    if i64::try_from(n).is_ok() || u64::try_from(n).is_ok() {
        assert_eq!(reply["success"], true);
        assert!(saved.contains(&format!(r#""n": {n}"#)));
        assert_eq!(mode() & 0o077, 0);
    } else {
        assert_eq!(reply["error"], "Failed to save setting");
        assert_eq!(saved, text);
        assert_eq!(mode(), before);
    }
}

#[tokio::test]
async fn recovery_edits_preserve_or_refuse_boundary_integers() {
    let dir = tempfile::tempdir().expect("temp");
    let file = dir.path().join("agent/settings.json");
    let host = Host::memory(dir.path()).await;
    std::fs::create_dir_all(file.parent().expect("agent")).expect("dir");
    exercise(host, async move |client| {
        let bounds = [i128::from(i64::MIN), i128::from(u64::MAX)];
        for n in bounds.into_iter().flat_map(|n| n - 2..=n + 2) {
            seed_integer_settings(&file, n);
            check_recovery_integer(client, &file, "set_auto_retry", n).await;
            seed_integer_settings(&file, n);
            check_recovery_integer(client, &file, "set_auto_compaction", n).await;
        }
    })
    .await;
}

#[tokio::test]
async fn startup_integer_limits_do_not_disable_image_blocking() {
    for offset in 0..=2 {
        check_startup_preferences(i128::from(i64::MIN) - offset).await;
        check_startup_preferences(i128::from(u64::MAX) + offset).await;
    }
}

async fn check_startup_preferences(n: i128) {
    let dir = tempfile::tempdir().expect("temp");
    let file = dir.path().join("agent/settings.json");
    std::fs::create_dir(dir.path().join("agent")).expect("agent");
    seed_integer_settings(&file, n);
    let host = Host::memory(dir.path()).await;
    let (tx, mut requests) = tokio::sync::mpsc::unbounded_channel();
    host.faux
        .set_responses(vec![FauxResponseStep::Factory(Box::new(
            move |ctx, _, _, _| {
                tx.send(json!(ctx.messages())).expect("request");
                Box::pin(std::future::ready(Ok(faux_assistant_message(vec![
                    faux_text("answer"),
                ]))))
            },
        ))]);
    exercise(host, async move |client| {
        let state = client.command(json!({"type":"get_state"})).await;
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
        client.send(json!({
            "type":"prompt", "message":"test",
            "images":[{"type":"image","data":png,"mimeType":"image/png"}]
        })).await;
        client.until("agent_settled").await;
        let request = requests.try_recv().expect("provider request");
        let user = request.as_array().expect("messages").last().expect("user");
        assert_eq!(user["content"], json!([
            {"type":"text","text":"test"},
            {"type":"text","text":"Image reading is disabled."}
        ]), "integer {n}");
        assert_eq!(state["data"]["autoCompactionEnabled"], false);
        check_recovery_integer(client, &file, "set_auto_retry", n).await;
    }).await;
}

#[tokio::test]
async fn recovery_settings_survive_restart_and_report_failed_writes() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = tempfile::tempdir().expect("temp");
    let file = dir.path().join("agent/settings.json");
    std::fs::create_dir(dir.path().join("agent")).expect("agent");
    std::fs::write(&file, r#"{"unrelated":9007199254740993}"#).expect("settings");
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
    assert_eq!(settings["unrelated"], 9_007_199_254_740_993_u64);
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
