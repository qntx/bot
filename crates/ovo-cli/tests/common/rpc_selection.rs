//! Selection across tool and writer boundaries.
#![expect(clippy::indexing_slicing, reason = "assert exact wire fields")]

use std::io::Write as _;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use futures::FutureExt as _;
use ovo_ai::types::model::{ModelThinkingLevel, ThinkingLevel};
use ovo_host::{HostOptions, SessionMode};
use ovo_testkit::faux::{
    FauxModelDefinition, FauxOptions, FauxResponseStep, faux_assistant_message, faux_provider,
    faux_text, faux_tool_call,
};
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt as _;
use tokio::sync::{mpsc, oneshot};

use super::{FAUX_MODEL, Host, bounded, exercise, pipes};

#[tokio::test]
async fn held_tool_continues_with_live_selection() {
    let dir = tempfile::tempdir().expect("temp");
    let root = dir.path();
    let host = Host::start(root, "agent", SessionMode::Create, FAUX_MODEL, None).await;
    let session = host.runtime.session();
    let file = session.session_file().expect("file");
    let faux = faux_provider(FauxOptions {
        models: ["faux-1", "faux-2"]
            .map(|id| FauxModelDefinition {
                id: id.into(),
                name: Some(id.into()),
                reasoning: id == "faux-2",
                context_window: 64_000,
                max_tokens: 16_384,
                input: None,
                rank: None,
                label: None,
            })
            .into(),
        ..FauxOptions::default()
    })
    .expect("models");
    session.models().clear_providers();
    session.models().set_provider(Arc::clone(&faux.provider));
    let (tx, mut calls) = mpsc::unbounded_channel();
    let args = std::iter::once(("command".into(), json!("read x < gate"))).collect();
    let mut call = faux_assistant_message(vec![faux_tool_call("bash", args, Some("hold"))]);
    call.stop_reason = ovo_ai::types::content::StopReason::ToolUse;
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(call)),
        FauxResponseStep::Factory(Box::new(move |ctx, options, _, model| {
            let prompt = ovo_ai::transcript::get_current_system_prompt(ctx.messages());
            tx.send((model.id.clone(), options.reasoning, prompt))
                .expect("call");
            Box::pin(std::future::ready(Ok(faux_assistant_message(vec![
                faux_text("answer"),
            ]))))
        })),
    ]);
    let path = root.join("gate");
    assert!(
        tokio::process::Command::new("mkfifo")
            .arg(&path)
            .status()
            .await
            .expect("mkfifo")
            .success()
    );
    let mut gate = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .expect("fifo");
    Box::pin(exercise(host, async move |client| {
        client
            .send(json!({"type":"prompt","message":"start"}))
            .await;
        client.until("tool_execution_start").await;
        for command in [
            json!({"type":"set_model","provider":"faux","modelId":"faux-2"}),
            json!({"type":"set_thinking_level","level":"high"}),
        ] {
            assert_eq!(client.command(command).await["success"], true);
        }
        let state = client.command(json!({"type":"get_state"})).await;
        assert_eq!(state["data"]["model"]["id"], "faux-2");
        assert_eq!(state["data"]["thinkingLevel"], "high");
        gate.write_all(b"ok\n").expect("release");
        let records = client.until("agent_settled").await;
        let (id, reasoning, prompt) = calls.try_recv().expect("second provider request");
        assert_eq!(id, "faux-2");
        assert_eq!(reasoning, Some(ThinkingLevel::High));
        assert!(prompt.contains("faux-2") && !prompt.contains("faux-1"));
        let response = records
            .iter()
            .find(|r| r["type"] == "message_end" && r["message"]["role"] == "assistant")
            .expect("assistant");
        assert_eq!(response["message"]["model"], "faux-2");
        assert_eq!(response["message"]["thinkingLevel"], "high");
    }))
    .await;
    let history = std::fs::read_to_string(&file).expect("history");
    let last: Value = serde_json::from_str(history.lines().last().expect("entry")).expect("json");
    assert_eq!(last["message"]["model"], "faux-2");
    assert_eq!(last["message"]["thinkingLevel"], "high");
    let mut options = HostOptions::new(
        root.to_owned(),
        ovo_config::AgentDir::new(root.join("agent")),
        Arc::new(ovo_session::SystemSources),
    );
    options.session.mode = SessionMode::Open(file.to_string_lossy().into_owned());
    options.providers.push(Arc::new(move |models| {
        models.set_provider(Arc::clone(&faux.provider));
        Ok(())
    }));
    let reopened = Box::pin(ovo_host::start(
        options,
        Arc::new(ovo_tools::LocalExecutor::new()),
        |_| {},
    ))
    .await
    .expect("reopen");
    assert_eq!(reopened.session().model().expect("selected").id, "faux-2");
    assert_eq!(
        reopened.session().thinking_level(),
        ModelThinkingLevel::High
    );
    reopened.dispose().await;
}

#[tokio::test]
async fn selection_eof_after_successful_dispatch() {
    selection_eof(false, "set_model").await;
    selection_eof(false, "cycle_model").await;
}

#[tokio::test]
async fn selection_eof_after_refused_dispatch() {
    selection_eof(true, "set_model").await;
    selection_eof(true, "cycle_model").await;
}

async fn selection_eof(refuse: bool, admitted: &str) {
    let dir = tempfile::tempdir().expect("temp");
    let host = Host::start(dir.path(), "agent", SessionMode::Create, FAUX_MODEL, None).await;
    let session = Arc::clone(host.runtime.session());
    let file = session.session_file().expect("file");
    let second = faux_provider(FauxOptions {
        provider: Some("second".into()),
        ..FauxOptions::default()
    })
    .expect("second");
    session.models().clear_providers();
    session
        .models()
        .set_provider(Arc::clone(&host.faux.provider));
    session.models().set_provider(second.provider);
    let hold = Arc::clone(&host.hold);
    let probes = Arc::clone(&host.probes);
    let (mut client, input, output) = pipes();
    let dialogue = async move {
        client
            .send(json!({"type":"prompt","message":"commit"}))
            .await;
        client.until("agent_settled").await;
        if refuse {
            std::fs::rename(&file, file.with_extension("saved")).expect("save");
            std::fs::create_dir(&file).expect("refuse");
        }
        let (release, gate) = oneshot::channel();
        let (entered, blocked) = oneshot::channel();
        let read = session.read_session(move |_| {
            entered.send(()).expect("writer");
            gate.blocking_recv().expect("release");
        });
        assert!(read.now_or_never().is_none());
        blocked.await.expect("writer blocked");
        let set = json!({"type":"set_model","provider":"second","modelId":"faux-1"});
        let cycle = json!({"type":"cycle_model"});
        let (mut sent, mut probe) = if admitted == "set_model" {
            (set, cycle)
        } else {
            (cycle, set)
        };
        sent["id"] = json!("sent");
        probe["id"] = json!("probe");
        client.send(sent).await;
        while session.model().expect("model").provider.as_str() != "second" {
            tokio::task::yield_now().await;
        }
        hold.store(true, Ordering::SeqCst);
        client.send(probe).await;
        probes.acquire().await.expect("pending").forget();
        client.input.shutdown().await.expect("half close");
        let mut replies = client.until("response").await;
        release.send(()).expect("release writer");
        replies.extend(client.close().await);
        replies.sort_by_key(|reply| reply["id"].to_string());
        assert_eq!(replies.len(), 2);
        assert_eq!(replies[0]["id"], "probe");
        assert_eq!(replies[0]["error"], "Command cancelled");
        assert_eq!(replies[1]["id"], "sent");
        if refuse {
            assert_eq!(replies[1]["error"], "session persistence failed");
        } else {
            let data = &replies[1]["data"];
            let selected = data.get("model").unwrap_or(data);
            assert_eq!(selected["provider"], "second");
            let history = std::fs::read_to_string(file).expect("history");
            let last: Value =
                serde_json::from_str(history.lines().last().expect("entry")).expect("json");
            assert_eq!(last["provider"], "second");
        }
    };
    let (errors, ()) = bounded(async { tokio::join!(host.run(input, output, 0), dialogue) }).await;
    assert_eq!(errors, Vec::<String>::new());
}
