//! Multi-turn pi traces and connection lifetime checks over real upgrades.

use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use ovo_ai::api::openai_codex_responses::OpenAiCodexResponsesApi;
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::{CacheRetention, StreamOptions, Transport};
use ovo_ai::provider::ChatApi;
use ovo_ai::stream::AssistantStream;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_ai::types::model::Model;
use ovo_testkit::support::vector;
use proptest::prelude::*;
use serde_json::{Value, json};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use super::codex::token;
use super::ws_loopback::{ConnectionScript, FrameScript, Loopback, ResponseScript};

fn new_api() -> OpenAiCodexResponsesApi {
    OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())))
}

fn options(account: &str, session: &str) -> StreamOptions {
    let mut base = StreamOptions::default();
    base.api_key = Some(token(account).into());
    base.session_id = Some(session.to_owned());
    base.transport = Some(Transport::Auto);
    base
}

fn model(vectors: &Value, server: &Loopback) -> Model {
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url.clone_from(&server.uri);
    model
}

async fn events(mut stream: AssistantStream) -> Vec<Value> {
    let mut kinds = Vec::new();
    while let Some(event) = tokio::time::timeout(LIMIT, stream.next())
        .await
        .unwrap_or_else(|_| panic!("no next event"))
    {
        kinds.push(json!(event)["type"].clone());
    }
    assert_eq!(
        kinds
            .iter()
            .filter(|k| *k == "done" || *k == "error")
            .count(),
        1,
        "single terminal: {kinds:?}"
    );
    assert!(
        kinds.iter().filter(|k| *k == "start").count() <= 1,
        "duplicate start: {kinds:?}"
    );
    kinds
}

fn frames(server: &Loopback) -> Vec<Vec<Value>> {
    server
        .recording()
        .client_frames
        .iter()
        .map(|frames| {
            frames
                .iter()
                .filter(|f| f["type"] == "text")
                .map(|f| f["data"].clone())
                .collect()
        })
        .collect()
}

/// parity: AI-API-CODEX
#[tokio::test]
async fn codex_continuation_vectors() {
    let vectors = vector("vectors/ai/codex-sessions.json");
    let session = vectors["sessionId"].as_str().unwrap();
    let cases = vectors["cases"].as_array().unwrap();
    assert!(!cases.is_empty(), "no session traces");
    for case in cases {
        let name = &case["name"];
        let scripts = serde_json::from_value(case["connections"].clone()).unwrap();
        let server = Loopback::start(
            scripts,
            vec![ResponseScript {
                sse: Some(vectors["sse"].as_str().unwrap().to_owned()),
                ..ResponseScript::default()
            }],
        )
        .await;
        let model = model(&vectors, &server);
        let api = new_api();
        for turn in case["turns"].as_array().unwrap() {
            let context: Context = serde_json::from_value(turn["context"].clone()).unwrap();
            let opts = &turn["options"];
            let mut base = options(vectors["account"].as_str().unwrap(), session);
            base.transport = opts["transport"].as_str().map(|t| match t {
                "auto" => Transport::Auto,
                "websocket-cached" => Transport::WebsocketCached,
                "websocket" => Transport::Websocket,
                "sse" => Transport::Sse,
                _ => panic!("unexpected transport"),
            });
            if let Some(payload) = opts.get("payload").cloned() {
                base.on_payload = Some(Arc::new(move |_, _| {
                    Box::pin(std::future::ready(Some(payload.clone())))
                }));
            }
            base.temperature = opts["temperature"].as_f64();
            base.max_tokens = opts["maxTokens"].as_u64();
            if opts["cacheRetention"] == "none" {
                base.cache_retention = Some(CacheRetention::None);
            }
            let stream = api
                .clone()
                .stream(&model, normalize_context(&context), base);
            let got = events(stream).await;
            assert_eq!(json!(got), turn["events"], "{name}");
            assert_eq!(
                json!(server.recording().posts.len()),
                turn["posts"],
                "{name}"
            );
            assert_eq!(
                json!(api.websocket_debug_stats(session)),
                turn["stats"],
                "{name}"
            );
        }
        assert_eq!(json!(frames(&server)), case["frames"], "{name}");
    }
}

fn completed(id: &str) -> FrameScript {
    FrameScript::Text {
        data: json!({"type":"response.completed","response":{"id":id,"status":"completed","output":[]}}).to_string(),
    }
}

const SESSION: &str = "shared-session";
const LIMIT: Duration = Duration::from_secs(3);

fn script(index: usize) -> ConnectionScript {
    ConnectionScript {
        frames: vec![completed(&format!("reply-{index}"))],
        frame_delay_ms: Some(0),
        ..ConnectionScript::default()
    }
}

fn start(api: &OpenAiCodexResponsesApi, model: &Model, base: StreamOptions) -> AssistantStream {
    let context = serde_json::from_value(
        json!({"messages":[{"role":"user","content":"repeat","timestamp":0}]}),
    )
    .unwrap_or_else(|e| panic!("context: {e}"));
    api.stream(model, normalize_context(&context), base)
}

/// Empty assistant output makes the repeated user message the *entire*
/// prefix. A response ID names a physical server socket, never an account.
async fn repeat(
    api: &OpenAiCodexResponsesApi,
    server: &Loopback,
    model: &Model,
    base: StreamOptions,
    prior: Option<usize>,
) -> usize {
    let before = frames(server);
    let index = prior.unwrap_or(before.len());
    let stream = start(api, model, base);
    assert_eq!(events(stream).await, ["start", "done"], "successful turn");
    let after = frames(server);
    assert_eq!(
        after.len(),
        before.len() + usize::from(prior.is_none()),
        "physical connections"
    );
    assert_eq!(
        after[index].len(),
        before.get(index).map_or(0, Vec::len) + 1,
        "request routed to socket {index}"
    );
    let text = after[index]
        .last()
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("missing request"));
    let frame: Value = serde_json::from_str(text).unwrap_or_else(|e| panic!("frame: {e}"));
    if prior.is_some() {
        assert_eq!(
            frame["previous_response_id"],
            format!("reply-{index}"),
            "wrong history"
        );
        assert_eq!(frame["input"], json!([]), "empty delta");
    } else {
        assert!(
            frame.get("previous_response_id").is_none(),
            "foreign history"
        );
        assert_eq!(
            frame["input"],
            json!([{"role":"user","content":[{"type":"input_text","text":"repeat"}]}]),
            "full input"
        );
    }
    index
}

async fn advance(minutes: u64) {
    tokio::time::pause();
    tokio::time::advance(Duration::from_mins(minutes)).await;
    tokio::time::resume();
}

#[derive(Clone, Copy, Debug)]
enum Action {
    Repeat,
    Switch,
    Reset,
    Expire,
    Stop,
    Restart,
    Busy,
    CloseBusy,
    Drop,
    Abort,
    Endpoint,
}

fn gated(mut base: StreamOptions) -> (StreamOptions, Arc<Notify>, Arc<Notify>) {
    let arrived = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let ready = Arc::clone(&arrived);
    let gate = Arc::clone(&release);
    base.on_provider_stream_event = Some(Arc::new(move |_, _| {
        ready.notify_one();
        Box::pin(Arc::clone(&gate).notified_owned())
    }));
    (base, arrived, release)
}

async fn contend(
    api: &OpenAiCodexResponsesApi,
    model: &Model,
    server: &Loopback,
    base: &StreamOptions,
    action: Action,
) {
    let signal = CancellationToken::new();
    let (mut held, arrived, release) = gated(base.clone());
    held.signal = Some(signal.clone());
    let stream = start(api, model, held);
    tokio::time::timeout(LIMIT, arrived.notified())
        .await
        .unwrap_or_else(|_| panic!("missing provider callback"));
    match action {
        Action::Busy => {
            repeat(api, server, model, base.clone(), None).await;
            release.notify_one();
            assert_eq!(events(stream).await, ["start", "done"], "owner completion");
        }
        Action::Drop => {
            let finished = server.recording().finished_upgrades;
            drop(stream);
            assert!(
                server
                    .wait_for(|r| r.finished_upgrades > finished, LIMIT)
                    .await,
                "consumer drop leaked a socket"
            );
        }
        Action::CloseBusy => {
            api.close_websocket_sessions(Some(SESSION));
            let replacement = start(api, model, base.clone());
            release.notify_one();
            assert_eq!(events(stream).await, ["error"], "closed owner");
            assert_eq!(events(replacement).await, ["start", "done"], "new owner");
        }
        Action::Abort => {
            signal.cancel();
            assert_eq!(events(stream).await, ["error"], "abort");
        }
        _ => panic!("not a contention action"),
    }
}

async fn sequence(actions: Vec<Action>, cancel_connect: bool, sticky_steps: usize) {
    let mut scripts: Vec<_> = (0..(actions.len() * 2 + 5)).map(script).collect();
    scripts[0].never_open = true;
    scripts[2].frames = vec![FrameScript::Close {
        code: Some(1011),
        reason: None,
    }];
    let vectors = vector("vectors/ai/codex-sessions.json");
    let server = Loopback::start(
        scripts,
        vec![ResponseScript {
            sse: vectors["sse"].as_str().map(str::to_owned),
            ..ResponseScript::default()
        }],
    )
    .await;
    let mut model = model(&vectors, &server);
    let mut api = new_api();
    let opt = |account| options(&format!("account-{account}"), SESSION);
    let signal = CancellationToken::new();
    let mut pending = opt(0);
    pending.signal = Some(signal.clone());
    let connecting = start(&api, &model, pending);
    assert!(
        server.wait_for(|r| r.upgrades.len() == 1, LIMIT).await,
        "missing handshake"
    );
    repeat(&api, &server, &model, opt(0), None).await;
    if cancel_connect {
        signal.cancel();
    } else {
        api.close_websocket_sessions(Some(SESSION));
    }
    assert_eq!(events(connecting).await, ["error"], "stopped handshake");
    for step in 0..sticky_steps {
        assert_eq!(
            events(start(&api, &model, opt(step % 2))).await,
            ["start", "done"],
            "fallback"
        );
        api.close_websocket_sessions(None);
    }
    assert_eq!(
        server.recording().posts.len(),
        sticky_steps,
        "sticky across accounts"
    );
    assert_eq!(
        server.recording().upgrades.len(),
        3,
        "retried despite sticky SSE"
    );
    api.reset_websocket_debug_stats(Some(SESSION));
    let mut last = [None; 2];
    let mut account = 0;
    for action in actions {
        match action {
            Action::Switch => account ^= 1,
            Action::Repeat => {}
            Action::Reset => api.reset_websocket_debug_stats(None),
            Action::Expire | Action::Restart | Action::Stop => {
                match action {
                    Action::Expire => advance(5).await,
                    Action::Restart => api = new_api(),
                    _ => api.close_websocket_sessions(Some(SESSION)),
                }
                last = [None; 2];
            }
            Action::Endpoint => {
                model.base_url.push_str("/other");
                last = [None; 2];
            }
            Action::Busy | Action::Drop | Action::CloseBusy | Action::Abort => {
                let index = last[account].unwrap_or_else(|| frames(&server).len());
                contend(&api, &model, &server, &opt(account), action).await;
                last[account] = match action {
                    Action::Busy => Some(index),
                    Action::CloseBusy => {
                        last = [None; 2];
                        Some(frames(&server).len() - 1)
                    }
                    _ => None,
                };
            }
        }
        last[account] = Some(repeat(&api, &server, &model, opt(account), last[account]).await);
    }
}

#[tokio::test]
async fn codex_late_disposable_cannot_publish_after_restart() {
    let server = Loopback::start((0..4).map(script).collect(), vec![]).await;
    let model = model(&vector("vectors/ai/codex-sessions.json"), &server);
    let api = new_api();
    let base = options("account", SESSION);
    let (held, arrived, release) = gated(base.clone());
    let owner = start(&api, &model, held);
    tokio::time::timeout(LIMIT, arrived.notified())
        .await
        .unwrap();
    let (busy, pending, finish) = gated(base.clone());
    let disposable = start(&api, &model, busy);
    tokio::time::timeout(LIMIT, pending.notified())
        .await
        .unwrap();
    release.notify_one();
    assert_eq!(events(owner).await, ["start", "done"]);
    repeat(&api, &server, &model, base.clone(), Some(0)).await;
    api.close_websocket_sessions(None);
    repeat(&api, &server, &model, base.clone(), None).await;
    finish.notify_one();
    assert_eq!(events(disposable).await, ["start", "done"]);
    repeat(&api, &server, &model, base, Some(2)).await;
}

#[tokio::test]
async fn codex_connection_age_and_idle_expiry() {
    let server = Loopback::start(vec![script(0), script(1)], vec![]).await;
    let model = model(&vector("vectors/ai/codex-sessions.json"), &server);
    let api = new_api();
    let run = |prior| repeat(&api, &server, &model, options("account", SESSION), prior);
    run(None).await;
    for _ in 0..11 {
        advance(4).await;
        run(Some(0)).await;
    }
    advance(1).await;
    run(None).await;
    advance(5).await;
    assert!(
        server.wait_for(|r| r.finished_upgrades == 2, LIMIT).await,
        "timer must close idle socket without another turn"
    );
    let recorded = server.recording();
    for (index, reason) in ["connection_age_limit", "idle_timeout"]
        .into_iter()
        .enumerate()
    {
        assert_eq!(
            recorded.client_frames[index].last().unwrap()["reason"],
            reason
        );
    }
}

#[tokio::test]
async fn codex_original_session_and_adapter_scope() {
    let server = Loopback::start((0..6).map(script).collect(), vec![]).await;
    let model = model(&vector("vectors/ai/codex-sessions.json"), &server);
    let api = new_api();
    let prefix = "a".repeat(64);
    let first = format!("{prefix}1");
    let second = format!("{prefix}2");
    let a = options("account", &first);
    let b = options("account", &second);
    repeat(&api, &server, &model, a.clone(), None).await;
    repeat(&api, &server, &model, b.clone(), None).await;
    repeat(&new_api(), &server, &model, a.clone(), None).await;
    api.close_websocket_sessions(Some(&first));
    api.reset_websocket_debug_stats(Some(&second));
    assert_eq!(api.websocket_debug_stats(&first).unwrap().requests, 1);
    assert_eq!(api.websocket_debug_stats(&second), None);
    assert_eq!(api.websocket_debug_stats(&prefix), None);
    repeat(&api, &server, &model, b, Some(1)).await;
    repeat(&api, &server, &model, a.clone(), None).await;
    api.close_websocket_sessions(Some(""));
    api.reset_websocket_debug_stats(Some(""));
    assert_eq!(api.websocket_debug_stats(&first), None);
    repeat(&api, &server, &model, a, None).await;
}

#[tokio::test]
async fn codex_reuse_redacts_handshake_and_current_headers() {
    let original = uuid::Uuid::now_v7().to_string();
    let current = uuid::Uuid::now_v7().to_string();
    let mut connection = script(0);
    connection.turns = vec![
        vec![completed("reply-0")],
        vec![FrameScript::Close {
            code: Some(1011),
            reason: Some(format!("failure {original} {current}")),
        }],
    ];
    let vectors = vector("vectors/ai/codex-sessions.json");
    let server = Loopback::start(
        vec![connection],
        vec![ResponseScript {
            sse: vectors["sse"].as_str().map(str::to_owned),
            ..ResponseScript::default()
        }],
    )
    .await;
    let model = model(&vectors, &server);
    let api = new_api();
    let marked = |marker: &str| {
        let mut base = options("account", SESSION);
        base.headers = Some(serde_json::from_value(json!({"x-private":marker})).unwrap());
        base
    };
    repeat(&api, &server, &model, marked(&original), None).await;
    let mut stream = start(&api, &model, marked(&current));
    let first = stream.next().await.unwrap();
    assert_eq!(json!(first)["type"], "start");
    let stats = api.websocket_debug_stats(SESSION).unwrap();
    assert_eq!(
        stats.last_websocket_error.as_deref(),
        Some("WebSocket closed 1011 failure <redacted> <redacted>")
    );
    assert_eq!(stats.connections_reused, 1);
    let partial = format!("{:?}", stream.partial());
    let result = stream.result().await;
    let published = format!(
        "{api:?} {stats:?} {} {partial} {result:?} {}",
        json!(stats),
        json!(result)
    );
    for marker in [original, current] {
        assert!(!published.contains(&marker), "header echo");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    /// parity: AI-API-CODEX
    #[test]
    fn codex_session_sequences(
        actions in proptest::collection::vec(prop::sample::select(vec![
            Action::Repeat, Action::Switch, Action::Reset, Action::Expire, Action::Stop,
            Action::Restart, Action::Busy, Action::CloseBusy, Action::Drop, Action::Abort, Action::Endpoint,
        ]), 4..13),
        cancel_connect in any::<bool>(), sticky_steps in 2..5usize,
    ) {
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap()
            .block_on(sequence(actions, cancel_connect, sticky_steps));
    }
}
