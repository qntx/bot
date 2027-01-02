//! Multi-turn pi traces and connection lifetime checks over real upgrades.

use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use ovo_ai::api::openai_codex_responses::{OpenAiCodexResponsesApi, OpenAiCodexResponsesOptions};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::{CacheRetention, StreamOptions, Transport};
use ovo_ai::provider::ChatApi;
use ovo_ai::stream::AssistantStream;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::content::StopReason;
use ovo_ai::types::context::Context;
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use ovo_testkit::support::vector;
use proptest::prelude::*;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Notify;
use tokio_tungstenite::tungstenite::handshake::derive_accept_key;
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
                    Box::pin(std::future::ready(Ok(Some(payload.clone()))))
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
    CancelPre,
    CancelPayload,
    Endpoint,
}

async fn run_cancelled(
    api: &OpenAiCodexResponsesApi,
    model: &Model,
    mut base: StreamOptions,
    via_payload: bool,
) {
    let signal = CancellationToken::new();
    base.signal = Some(signal.clone());
    if via_payload {
        let cancel = signal;
        base.on_payload = Some(Arc::new(move |_, _| {
            cancel.cancel();
            Box::pin(std::future::ready(Ok(None)))
        }));
    } else {
        signal.cancel();
    }
    let mut stream = start(api, model, base);
    let mut kinds = Vec::new();
    while let Some(event) = tokio::time::timeout(LIMIT, stream.next())
        .await
        .unwrap_or_else(|_| panic!("no next event"))
    {
        kinds.push(json!(event)["type"].clone());
    }
    let result = stream.result().await;
    assert_eq!(kinds, ["error"], "cancelled turn events");
    assert_eq!(
        result.stop_reason,
        StopReason::Aborted,
        "cancelled turn stop reason"
    );
    assert_eq!(
        result.error_message.as_deref(),
        Some("Request was aborted"),
        "cancelled turn error message"
    );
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

async fn check_sticky_sse(
    api: &OpenAiCodexResponsesApi,
    model: &Model,
    server: &Loopback,
    opt: impl Fn(usize) -> StreamOptions,
    sticky_steps: usize,
) {
    for step in 0..sticky_steps {
        assert_eq!(
            events(start(api, model, opt(step % 2))).await,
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
    run_cancelled(api, model, opt(0), false).await;
    assert_eq!(
        server.recording().posts.len(),
        sticky_steps,
        "cancelled turn must not dispatch SSE"
    );
    assert_eq!(
        api.websocket_debug_stats(SESSION)
            .map(|stats| stats.sse_fallbacks),
        u64::try_from(sticky_steps).ok(),
        "cancelled turn must not count as SSE fallback"
    );
    api.reset_websocket_debug_stats(Some(SESSION));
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
    check_sticky_sse(&api, &model, &server, opt, sticky_steps).await;
    let mut last = [None; 2];
    let mut account = 0;
    for action in actions {
        match action {
            Action::Switch => account ^= 1,
            Action::Repeat => {}
            Action::CancelPre => run_cancelled(&api, &model, opt(account), false).await,
            Action::CancelPayload => run_cancelled(&api, &model, opt(account), true).await,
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

fn text_frame(value: &Value) -> FrameScript {
    FrameScript::Text {
        data: value.to_string(),
    }
}

async fn collect_stream(mut stream: AssistantStream) -> (Vec<Value>, StopReason) {
    let mut kinds = Vec::new();
    while let Some(event) = tokio::time::timeout(LIMIT, stream.next())
        .await
        .unwrap_or_else(|_| panic!("no next event"))
    {
        kinds.push(json!(event)["type"].clone());
    }
    let result = stream.result().await;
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
    (kinds, result.stop_reason)
}

struct MissingCase {
    name: &'static str,
    first: Vec<FrameScript>,
    second: Vec<FrameScript>,
}

fn block_start_missing_cases() -> (FrameScript, Vec<MissingCase>) {
    let missing_error =
        text_frame(&json!({"type": "error", "code": "previous_response_not_found"}));
    let missing_failed = text_frame(&json!({
        "type": "response.failed",
        "response": {
            "error": {
                "code": "previous_response_not_found",
                "message": "Previous response not found"
            }
        }
    }));
    let unfinished_call = text_frame(&json!({
        "type": "response.output_item.added",
        "output_index": 0,
        "item": {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "delete_file",
            "arguments": "{\"path\":\"/tmp/x\"}"
        }
    }));
    let started_message = text_frame(&json!({
        "type": "response.output_item.added",
        "output_index": 0,
        "item": { "type": "message", "id": "msg_1", "role": "assistant", "content": [] }
    }));
    let text_delta = text_frame(&json!({
        "type": "response.output_text.delta",
        "output_index": 0,
        "content_index": 0,
        "delta": "partial"
    }));
    let started_reasoning = text_frame(&json!({
        "type": "response.output_item.added",
        "output_index": 0,
        "item": { "type": "reasoning", "id": "rs_1", "summary": [] }
    }));
    let finished_message = text_frame(&json!({
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": "partial" }]
        }
    }));
    let close_1011 = FrameScript::Close {
        code: Some(1011),
        reason: Some("lost".into()),
    };
    let cases = vec![
        MissingCase {
            name: "unfinished-tool-error",
            first: vec![unfinished_call.clone(), missing_error.clone()],
            second: vec![completed("reply-1")],
        },
        MissingCase {
            name: "unfinished-tool-response-failed",
            first: vec![unfinished_call, missing_failed],
            second: vec![completed("reply-1")],
        },
        MissingCase {
            name: "started-message-close-retry",
            first: vec![started_message.clone(), text_delta, missing_error.clone()],
            second: vec![close_1011],
        },
        MissingCase {
            name: "started-reasoning",
            first: vec![started_reasoning, missing_error.clone()],
            second: vec![completed("reply-1")],
        },
        MissingCase {
            name: "completed-message",
            first: vec![started_message, finished_message, missing_error.clone()],
            second: vec![completed("reply-1")],
        },
    ];
    (missing_error, cases)
}

#[tokio::test]
async fn codex_previous_response_not_found_does_not_retry_after_block_start() {
    let (missing_error, cases) = block_start_missing_cases();
    let vectors = vector("vectors/ai/codex-sessions.json");
    for transport in [Transport::Auto, Transport::WebsocketCached] {
        for MissingCase {
            name,
            first,
            second,
        } in &cases
        {
            let server = Loopback::start(
                vec![
                    ConnectionScript {
                        frames: first.clone(),
                        frame_delay_ms: Some(0),
                        ..ConnectionScript::default()
                    },
                    ConnectionScript {
                        frames: second.clone(),
                        frame_delay_ms: Some(0),
                        ..ConnectionScript::default()
                    },
                ],
                vec![ResponseScript {
                    sse: vectors["sse"].as_str().map(str::to_owned),
                    ..ResponseScript::default()
                }],
            )
            .await;
            let model = model(&vectors, &server);
            let api = new_api();
            let mut base = options("account", SESSION);
            base.transport = Some(transport);
            let (kinds, stop_reason) = collect_stream(start(&api, &model, base)).await;
            assert_eq!(
                server.recording().upgrades.len(),
                1,
                "{name} ({transport:?}) retried after block start: {kinds:?}"
            );
            assert!(
                server.recording().posts.is_empty(),
                "{name} ({transport:?}) fell back to SSE: {kinds:?}"
            );
            assert_eq!(
                stop_reason,
                StopReason::Error,
                "{name} ({transport:?}) did not terminate with error: {kinds:?}"
            );
            assert_eq!(
                kinds.last(),
                Some(&json!("error")),
                "{name} ({transport:?}) terminal: {kinds:?}"
            );
        }
    }

    let server = Loopback::start(
        vec![abandoned_attempt(missing_error), script(1)],
        vec![ResponseScript {
            sse: vectors["sse"].as_str().map(str::to_owned),
            ..ResponseScript::default()
        }],
    )
    .await;
    let model = model(&vectors, &server);
    let api = new_api();
    let (kinds, stop_reason) =
        collect_stream(start(&api, &model, options("account", SESSION))).await;
    assert_eq!(server.recording().upgrades.len(), 2, "created-only retries");
    assert!(
        server.recording().posts.is_empty(),
        "created-only stays on ws"
    );
    assert_eq!(kinds, ["start", "done"]);
    assert_eq!(stop_reason, StopReason::Stop);
}

fn abandoned_attempt(missing: FrameScript) -> ConnectionScript {
    ConnectionScript {
        frames: vec![
            text_frame(&json!({"type":"response.created","response":{"id":"resp_pending"}})),
            missing,
        ],
        ..script(0)
    }
}

fn completion_without_id() -> Value {
    json!({"type":"response.completed","response":{"status":"completed","output":[]}})
}

#[tokio::test]
async fn codex_retry_uses_only_the_successful_attempt_id() {
    let vectors = vector("vectors/ai/codex-sessions.json");
    let missing = json!({"code":"previous_response_not_found"});
    let no_id = text_frame(&completion_without_id());
    let created = text_frame(&json!({"type":"response.created","response":{"id":"fresh"}}));
    for transport in [Transport::Auto, Transport::WebsocketCached] {
        for failure in [
            text_frame(&json!({"type":"error","error":missing})),
            text_frame(&json!({"type":"response.failed","response":{"error":missing}})),
        ] {
            for (retry, expected) in [
                (vec![no_id.clone()], None),
                (vec![completed("")], None),
                (vec![created.clone(), no_id.clone()], Some("fresh")),
                (vec![created.clone(), completed("final")], Some("final")),
            ] {
                let server = Loopback::start(
                    vec![
                        abandoned_attempt(failure.clone()),
                        ConnectionScript {
                            turns: vec![retry],
                            ..script(1)
                        },
                    ],
                    vec![],
                )
                .await;
                let model = model(&vectors, &server);
                let api = new_api();
                let mut base = options("account", SESSION);
                base.transport = Some(transport);
                let reply = tokio::time::timeout(LIMIT, start(&api, &model, base.clone()).result())
                    .await
                    .unwrap();
                assert_eq!(reply.stop_reason, StopReason::Stop);
                assert_eq!(events(start(&api, &model, base)).await, ["start", "done"]);
                let sent = frames(&server);
                assert_eq!(sent.len(), 2, "reuse the successful retry socket");
                assert_eq!(sent[1][0], sent[0][0], "retry with full input");
                if let Some(id) = expected {
                    let frame: Value = serde_json::from_str(sent[1][1].as_str().unwrap()).unwrap();
                    assert_eq!(frame["previous_response_id"], id);
                    assert_eq!(frame["input"], json!([]));
                } else {
                    assert_eq!(sent[1][1], sent[0][0], "no ID on retry requires full input");
                }
                assert_eq!(reply.response_id.as_deref(), expected);
                let stats = api.websocket_debug_stats(SESSION).unwrap();
                assert_eq!(stats.last_previous_response_id.as_deref(), expected);
            }
        }
    }
}

#[tokio::test]
async fn codex_retry_does_not_forward_abandoned_id_to_sse() {
    let missing = text_frame(&json!({"type":"error","code":"previous_response_not_found"}));
    let limit = text_frame(&json!({"type":"error","code":"websocket_connection_limit_reached"}));
    let server = Loopback::start(
        vec![
            abandoned_attempt(missing),
            ConnectionScript {
                frames: vec![limit],
                ..script(1)
            },
            ConnectionScript {
                refuse_status: Some(503),
                ..script(2)
            },
        ],
        vec![ResponseScript {
            sse: Some(format!("data: {}\n\n", completion_without_id())),
            ..ResponseScript::default()
        }],
    )
    .await;
    let model = model(&vector("vectors/ai/codex-sessions.json"), &server);
    let mut stream = start(&new_api(), &model, options("account", SESSION));
    for kind in ["start", "done"] {
        let event = tokio::time::timeout(LIMIT, stream.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(json!(event)["type"], kind);
    }
    assert_eq!(stream.partial().response_id, None);
    assert_eq!(server.recording().upgrades.len(), 3);
    assert_eq!(server.recording().posts.len(), 1);
}

#[tokio::test]
async fn codex_idle_control_frames_preserve_reuse_and_evict_others() {
    let ping = |data: Vec<u8>| FrameScript::Ping { data: Some(data) };
    let pong = |data: Vec<u8>| FrameScript::Pong { data: Some(data) };
    let vectors = vector("vectors/ai/codex-sessions.json");

    let run_pair = async |trailing: Vec<FrameScript>| {
        let mut turn_0 = vec![completed("reply-0")];
        turn_0.extend(trailing);
        let server = Loopback::start(
            vec![
                ConnectionScript {
                    turns: vec![turn_0, vec![completed("reply-1")]],
                    // Flush completion and the trailing frames together.
                    frame_delay_ms: Some(0),
                    ..ConnectionScript::default()
                },
                script(1),
            ],
            vec![],
        )
        .await;
        let model = model(&vectors, &server);
        let api = new_api();
        let first = options("account", SESSION);
        assert_eq!(events(start(&api, &model, first)).await, ["start", "done"]);
        let mut second = options("account", SESSION);
        second.transport = Some(Transport::WebsocketCached);
        assert_eq!(events(start(&api, &model, second)).await, ["start", "done"]);
        let stats = api.websocket_debug_stats(SESSION).unwrap();
        (server, stats)
    };

    let (ping_server, ping_stats) = run_pair(vec![ping(vec![1, 2, 3]), pong(vec![4, 5])]).await;
    assert_eq!(
        ping_server.recording().upgrades.len(),
        1,
        "ping+pong preserved"
    );
    assert_eq!(ping_stats.connections_created, 1);
    assert_eq!(ping_stats.connections_reused, 1);
    assert_eq!(ping_stats.delta_requests, 1);
    assert_eq!(ping_stats.full_context_requests, 1);
    assert_eq!(
        ping_stats.last_previous_response_id.as_deref(),
        Some("reply-0")
    );
    assert!(
        ping_server.recording().client_frames[0]
            .iter()
            .any(|frame| *frame == json!({"type": "pong", "data": [1, 2, 3]})),
        "auto-pong must flush on reused turn: {:?}",
        ping_server.recording().client_frames[0]
    );

    let (cap_server, cap_stats) = run_pair((0..32).map(|i| ping(vec![i])).collect()).await;
    assert_eq!(
        cap_server.recording().upgrades.len(),
        1,
        "32 pings preserved"
    );
    assert_eq!(cap_stats.connections_created, 1);
    assert_eq!(cap_stats.connections_reused, 1);
    assert_eq!(cap_stats.delta_requests, 1);
    assert_eq!(
        cap_server.recording().client_frames[0]
            .iter()
            .filter(|frame| frame["type"] == "pong")
            .count(),
        32,
        "all 32 idle pings must be drained and ponged"
    );

    let (flood_server, flood_stats) = run_pair((0..33).map(|i| ping(vec![i])).collect()).await;
    assert_eq!(
        flood_server.recording().upgrades.len(),
        2,
        "33 pings evicted"
    );
    assert_eq!(flood_stats.connections_created, 2);
    assert_eq!(flood_stats.connections_reused, 0);
    assert_eq!(flood_stats.delta_requests, 0);
    assert_eq!(flood_stats.full_context_requests, 2);

    for (name, trailing) in [
        (
            "ping-then-close",
            vec![
                ping(vec![9]),
                FrameScript::Close {
                    code: Some(1000),
                    reason: Some("bye".into()),
                },
            ],
        ),
        (
            "ping-then-unsolicited-text",
            vec![ping(vec![9]), text_frame(&json!({"type": "unsolicited"}))],
        ),
    ] {
        let (evict_server, evict_stats) = run_pair(trailing).await;
        assert_eq!(evict_server.recording().upgrades.len(), 2, "{name} evicted");
        assert_eq!(evict_stats.connections_created, 2, "{name}");
        assert_eq!(evict_stats.connections_reused, 0, "{name}");
        assert_eq!(evict_stats.delta_requests, 0, "{name}");
        assert_eq!(evict_stats.full_context_requests, 2, "{name}");
    }
}

fn raw_ws_frame(fin: bool, opcode: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 10);
    out.push((u8::from(fin) << 7) | (opcode & 0x0f));
    if let Ok(len7) = u8::try_from(payload.len())
        && len7 <= 125
    {
        out.push(len7);
    } else if let Ok(len16) = u16::try_from(payload.len()) {
        out.push(126);
        out.extend_from_slice(&len16.to_be_bytes());
    } else {
        out.push(127);
        out.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    }
    out.extend_from_slice(payload);
    out
}

async fn accept_raw_ws(listener: &TcpListener) -> TcpStream {
    let (mut socket, _) = tokio::time::timeout(LIMIT, listener.accept())
        .await
        .unwrap_or_else(|e| panic!("accept timeout: {e}"))
        .unwrap_or_else(|e| panic!("accept: {e}"));
    let mut buf = Vec::new();
    let mut chunk = [0u8; 2048];
    let split = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        let n = tokio::time::timeout(LIMIT, socket.read(&mut chunk))
            .await
            .unwrap_or_else(|e| panic!("upgrade read timeout: {e}"))
            .unwrap_or_else(|e| panic!("upgrade read: {e}"));
        assert!(n > 0, "unexpected EOF reading upgrade");
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..split]);
    let key = head
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.trim()
                .eq_ignore_ascii_case("sec-websocket-key")
                .then(|| value.trim())
        })
        .unwrap_or_else(|| panic!("missing sec-websocket-key"));
    let accept = derive_accept_key(key.as_bytes());
    let response = format!(
        "HTTP/1.1 101 Switching Protocols\r\nupgrade: websocket\r\nconnection: upgrade\r\nsec-websocket-accept: {accept}\r\n\r\n"
    );
    socket
        .write_all(response.as_bytes())
        .await
        .unwrap_or_else(|e| panic!("101: {e}"));
    socket
}

async fn read_raw_client_frame(socket: &mut TcpStream) -> (u8, Vec<u8>) {
    let mut head = [0u8; 2];
    tokio::time::timeout(LIMIT, socket.read_exact(&mut head))
        .await
        .unwrap_or_else(|e| panic!("frame head timeout: {e}"))
        .unwrap_or_else(|e| panic!("frame head: {e}"));
    let opcode = head[0] & 0x0f;
    let masked = head[1] & 0x80 != 0;
    assert!(masked, "client frame must be masked");
    let len = match head[1] & 0x7f {
        126 => {
            let mut ext = [0u8; 2];
            socket
                .read_exact(&mut ext)
                .await
                .unwrap_or_else(|e| panic!("ext16: {e}"));
            usize::from(u16::from_be_bytes(ext))
        }
        127 => {
            let mut ext = [0u8; 8];
            socket
                .read_exact(&mut ext)
                .await
                .unwrap_or_else(|e| panic!("ext64: {e}"));
            usize::try_from(u64::from_be_bytes(ext)).unwrap_or_else(|e| panic!("len usize: {e}"))
        }
        n => usize::from(n),
    };
    let mut mask = [0u8; 4];
    socket
        .read_exact(&mut mask)
        .await
        .unwrap_or_else(|e| panic!("mask: {e}"));
    let mut payload = vec![0u8; len];
    if len > 0 {
        socket
            .read_exact(&mut payload)
            .await
            .unwrap_or_else(|e| panic!("payload: {e}"));
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte ^= mask[i % 4];
        }
    }
    (opcode, payload)
}

fn completed_json(id: &str) -> String {
    json!({"type":"response.completed","response":{"id":id,"status":"completed","output":[]}})
        .to_string()
}

fn raw_model(uri: String) -> Model {
    let vectors = vector("vectors/ai/codex-sessions.json");
    let mut m: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    m.base_url = uri;
    m
}

#[tokio::test]
async fn codex_stale_fragmented_frame_cannot_complete_next_turn() {
    let part1 = br#"{"type":"response.completed","#;
    let part2 = br#""response":{"id":"stale","status":"completed","output":[]}}"#;
    let cases: [(&str, Vec<u8>, bool); 4] = [
        (
            "same-batch-fragmented-text",
            raw_ws_frame(false, 0x1, part1),
            true,
        ),
        (
            "fragmented-text-then-ping",
            [
                raw_ws_frame(false, 0x1, part1),
                raw_ws_frame(true, 0x9, &[1]),
            ]
            .concat(),
            true,
        ),
        (
            "fragmented-binary",
            raw_ws_frame(false, 0x2, b"partial-binary"),
            false,
        ),
        ("partial-text-header", vec![0x81], false),
    ];

    for (name, trailing, send_continuation) in cases {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let uri = format!("http://{}", listener.local_addr().expect("addr"));
        let model = raw_model(uri);
        let api = new_api();
        let finished = Arc::new(Notify::new());
        let done_notify = Arc::clone(&finished);

        let server = tokio::spawn(async move {
            let mut ws0 = accept_raw_ws(&listener).await;
            let (op, _) = read_raw_client_frame(&mut ws0).await;
            assert_eq!(op, 0x1, "{name}: turn 0 request");
            let mut batch = raw_ws_frame(true, 0x1, completed_json("reply-0").as_bytes());
            batch.extend_from_slice(&trailing);
            ws0.write_all(&batch).await.expect("send batch");
            ws0.flush().await.expect("flush batch");
            if send_continuation {
                // If turn 1 mistakenly reuses ws0, deliver the stale tail.
                // A close frame (0x8) proves eviction; keep waiting for ws1.
                let cont = raw_ws_frame(true, 0x0, part2);
                let mut ws0_closed = false;
                loop {
                    tokio::select! {
                        biased;
                        () = done_notify.notified() => break,
                        accepted = listener.accept() => {
                            let (mut ws1, _) = accepted.expect("ws1 accept");
                            handle_raw_ws1(&mut ws1, "reply-1").await;
                            return 2usize;
                        }
                        req = read_raw_client_frame(&mut ws0), if !ws0_closed => {
                            if req.0 == 0x1 {
                                drop(ws0.write_all(&cont).await);
                                drop(ws0.flush().await);
                                return 1usize;
                            }
                            if req.0 == 0x8 {
                                ws0_closed = true;
                            }
                        }
                    }
                }
            }
            let (mut ws1, _) = tokio::time::timeout(LIMIT, listener.accept())
                .await
                .expect("expected fresh ws1")
                .expect("ws1 accept");
            handle_raw_ws1(&mut ws1, "reply-1").await;
            2usize
        });

        let base = options("account", SESSION);
        let first = tokio::time::timeout(LIMIT, start(&api, &model, base.clone()).result())
            .await
            .expect("turn 0");
        assert_eq!(first.stop_reason, StopReason::Stop, "{name}: turn 0");
        assert_eq!(first.response_id.as_deref(), Some("reply-0"), "{name}");

        let mut second_opts = base;
        second_opts.transport = Some(Transport::WebsocketCached);
        let second = tokio::time::timeout(LIMIT, start(&api, &model, second_opts).result())
            .await
            .expect("turn 1");
        finished.notify_one();
        let upgrades = server.await.expect("server task");
        assert_eq!(upgrades, 2, "{name}: stale socket must be evicted");
        assert_eq!(
            second.response_id.as_deref(),
            Some("reply-1"),
            "{name}: turn 1 must not complete with stale frame"
        );
        let stats = api.websocket_debug_stats(SESSION).expect("stats");
        assert_eq!(stats.connections_reused, 0, "{name}");
        assert_eq!(stats.delta_requests, 0, "{name}");
        assert_eq!(stats.full_context_requests, 2, "{name}");
    }
}

async fn handle_raw_ws1(socket: &mut TcpStream, reply_id: &str) {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 2048];
    let split = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        let n = socket
            .read(&mut chunk)
            .await
            .unwrap_or_else(|e| panic!("ws1 read: {e}"));
        assert!(n > 0, "ws1 eof");
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..split]);
    let key = head
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.trim()
                .eq_ignore_ascii_case("sec-websocket-key")
                .then(|| value.trim())
        })
        .unwrap_or_else(|| panic!("ws1 key"));
    let accept = derive_accept_key(key.as_bytes());
    let response = format!(
        "HTTP/1.1 101 Switching Protocols\r\nupgrade: websocket\r\nconnection: upgrade\r\nsec-websocket-accept: {accept}\r\n\r\n"
    );
    socket
        .write_all(response.as_bytes())
        .await
        .unwrap_or_else(|e| panic!("ws1 101: {e}"));
    let (op, _) = read_raw_client_frame(socket).await;
    assert_eq!(op, 0x1, "ws1 request frame");
    let frame = raw_ws_frame(true, 0x1, completed_json(reply_id).as_bytes());
    socket
        .write_all(&frame)
        .await
        .unwrap_or_else(|e| panic!("ws1 reply: {e}"));
    socket
        .flush()
        .await
        .unwrap_or_else(|e| panic!("ws1 flush: {e}"));
}

#[tokio::test]
async fn codex_retry_preserves_prior_handshake_redaction() {
    let vectors = vector("vectors/ai/codex-sessions.json");
    for trigger in [
        json!({"type":"error","code":"previous_response_not_found"}),
        json!({"type":"error","code":"websocket_connection_limit_reached"}),
    ] {
        let secret1 = uuid::Uuid::now_v7().to_string();
        let secret2 = uuid::Uuid::now_v7().to_string();
        let mut conn0 = script(0);
        conn0.turns = vec![vec![completed("reply-0")], vec![text_frame(&trigger)]];
        let conn1 = ConnectionScript {
            frames: vec![FrameScript::Close {
                code: Some(1011),
                reason: Some(format!("echo {secret1} {secret2}")),
            }],
            ..script(1)
        };
        let server = Loopback::start(
            vec![conn0, conn1],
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
            base.headers = Some(serde_json::from_value(json!({"x-private": marker})).unwrap());
            base
        };
        repeat(&api, &server, &model, marked(&secret1), None).await;
        let mut stream = start(&api, &model, marked(&secret2));
        while tokio::time::timeout(LIMIT, stream.next())
            .await
            .expect("next")
            .is_some()
        {}
        let partial = format!("{:?}", stream.partial());
        let result = stream.result().await;
        let stats = api.websocket_debug_stats(SESSION).expect("stats");
        let published = format!(
            "{api:?} {stats:?} {} {partial} {result:?} {}",
            json!(stats),
            json!(result)
        );
        for marker in [&secret1, &secret2] {
            assert!(
                !published.contains(marker),
                "retry ({trigger}) leaked credential: {published}"
            );
        }
        assert!(
            stats
                .last_websocket_error
                .as_deref()
                .is_some_and(|msg| msg.contains("<redacted>")),
            "retry ({trigger}) should preserve redacted diagnostic: {stats:?}"
        );
    }
}

fn effort_model(base: &Model, mapped: &str) -> Model {
    let mut value = serde_json::to_value(base).unwrap_or_else(|e| panic!("model json: {e}"));
    value["compat"] = json!({"supportsMidConvoEffort": true});
    value["thinkingLevelMap"] = json!({"high": mapped});
    serde_json::from_value(value).unwrap_or_else(|e| panic!("effort model: {e}"))
}

#[tokio::test]
async fn codex_effort_is_redacted_before_start() {
    let vectors = vector("vectors/ai/codex-sessions.json");
    let current = uuid::Uuid::now_v7().to_string();
    let original = uuid::Uuid::now_v7().to_string();

    let server = Loopback::start(vec![script(0), script(1), script(2)], vec![]).await;
    let base_model = model(&vectors, &server);
    let marked = |marker: &str| {
        let mut opts = OpenAiCodexResponsesOptions::default();
        opts.base = options("account", SESSION);
        opts.base.headers = Some(serde_json::from_value(json!({"x-private": marker})).unwrap());
        opts.reasoning_effort = Some(ModelThinkingLevel::High);
        opts
    };

    // Sub-case A: current credential echoed in effort.
    let api_a = new_api();
    let model_a = effort_model(&base_model, &format!("effort-{current}"));
    let context: Context = serde_json::from_value(
        json!({"messages":[{"role":"user","content":"repeat","timestamp":0}]}),
    )
    .expect("context");
    let mut stream_a = api_a.stream_with(&model_a, normalize_context(&context), marked(&current));
    let first_a = tokio::time::timeout(LIMIT, stream_a.next())
        .await
        .expect("start timeout")
        .expect("start event");
    assert_eq!(json!(first_a)["type"], "start");
    let partial_a = stream_a.partial().clone();
    assert!(
        !format!("{partial_a:?} {}", json!(partial_a)).contains(&current),
        "current effort leaked at start: {partial_a:?}"
    );
    let result_a = stream_a.result().await;
    assert!(
        !format!("{result_a:?} {}", json!(result_a)).contains(&current),
        "current effort leaked at completion: {result_a:?}"
    );

    // Sub-case B: reused handshake credential + current credential echoed in effort.
    let mut conn0 = script(0);
    conn0.turns = vec![vec![completed("reply-0")], vec![completed("reply-1")]];
    let reuse_server = Loopback::start(vec![conn0, script(1)], vec![]).await;
    let reuse_base = model(&vectors, &reuse_server);
    let api_b = new_api();
    let first_model = effort_model(&reuse_base, "clean-first");
    let first_res = api_b
        .stream_with(&first_model, normalize_context(&context), marked(&original))
        .result()
        .await;
    assert_eq!(first_res.stop_reason, StopReason::Stop);
    let second_model = effort_model(&reuse_base, &format!("effort-{original}-{current}"));
    let mut stream_b =
        api_b.stream_with(&second_model, normalize_context(&context), marked(&current));
    let first_b = tokio::time::timeout(LIMIT, stream_b.next())
        .await
        .expect("start timeout")
        .expect("start event");
    assert_eq!(json!(first_b)["type"], "start");
    let partial_b = stream_b.partial().clone();
    let result_b = stream_b.result().await;
    assert_eq!(
        api_b
            .websocket_debug_stats(SESSION)
            .expect("stats")
            .connections_reused,
        1,
        "sub-case B must reuse socket 0"
    );
    for marker in [&original, &current] {
        assert!(
            !format!("{partial_b:?} {}", json!(partial_b)).contains(marker),
            "reused effort leaked at start: {partial_b:?}"
        );
        assert!(
            !format!("{result_b:?} {}", json!(result_b)).contains(marker),
            "reused effort leaked at completion: {result_b:?}"
        );
    }

    // Sub-case C: clean control preserves exact effort.
    let clean_model = effort_model(&base_model, "custom-high");
    let api_c = new_api();
    let mut stream_c =
        api_c.stream_with(&clean_model, normalize_context(&context), marked(&current));
    let first_c = tokio::time::timeout(LIMIT, stream_c.next())
        .await
        .expect("start timeout")
        .expect("start event");
    assert_eq!(json!(first_c)["type"], "start");
    assert_eq!(
        stream_c.partial().provider_thinking_level.as_deref(),
        Some("custom-high"),
        "clean control at start"
    );
    let result_c = stream_c.result().await;
    assert_eq!(
        result_c.provider_thinking_level.as_deref(),
        Some("custom-high"),
        "clean control at completion"
    );

    // Sub-case D: prepare() error path must also redact effort before returning.
    let mut bad_model = effort_model(&base_model, &format!("effort-{current}"));
    bad_model.base_url = String::from("http://example.invalid/codex?bad=1");
    let api_d = new_api();
    let result_d = api_d
        .stream_with(&bad_model, normalize_context(&context), marked(&current))
        .result()
        .await;
    assert_eq!(result_d.stop_reason, StopReason::Error);
    assert!(
        !format!("{result_d:?} {}", json!(result_d)).contains(&current),
        "prepare error effort leaked: {result_d:?}"
    );
}

#[tokio::test]
async fn codex_ready_callback_close_websocket_sessions_terminates_as_session_closed() {
    let vectors = vector("vectors/ai/codex-sessions.json");
    let added = text_frame(&json!({
        "type": "response.output_item.added",
        "output_index": 0,
        "item": { "type": "message", "id": "msg_1", "role": "assistant", "content": [] }
    }));
    let ignored = text_frame(&json!({"type": ""}));
    for transport in [
        Some(Transport::Auto),
        Some(Transport::WebsocketCached),
        None,
        Some(Transport::Websocket),
    ] {
        for (case_name, frames_0, close_on_type, scope_all) in [
            (
                "on-completed",
                vec![completed("reply-0")],
                "response.completed",
                false,
            ),
            (
                "on-added-coalesced",
                vec![added.clone(), completed("reply-0")],
                "response.output_item.added",
                false,
            ),
            (
                "on-ignored-coalesced",
                vec![ignored.clone(), added.clone(), completed("reply-0")],
                "",
                true,
            ),
        ] {
            let first_conn = ConnectionScript {
                frames: frames_0,
                frame_delay_ms: Some(0),
                ..ConnectionScript::default()
            };
            let server = Loopback::start(vec![first_conn, script(1)], vec![]).await;
            let model = model(&vectors, &server);
            let api = new_api();
            let mut base = options("account", SESSION);
            base.transport = transport;
            let closer = api.clone();
            let fired = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let fired_cb = Arc::clone(&fired);
            base.on_provider_stream_event = Some(Arc::new(move |event, _| {
                if event["type"].as_str() == Some(close_on_type) {
                    fired_cb.store(true, std::sync::atomic::Ordering::SeqCst);
                    closer.close_websocket_sessions((!scope_all).then_some(SESSION));
                }
                Box::pin(std::future::ready(()))
            }));
            let mut stream = start(&api, &model, base.clone());
            let mut kinds = Vec::new();
            while let Some(event) = tokio::time::timeout(LIMIT, stream.next())
                .await
                .unwrap_or_else(|_| panic!("no next event"))
            {
                kinds.push(json!(event)["type"].clone());
            }
            let result = stream.result().await;
            assert!(fired.load(std::sync::atomic::Ordering::SeqCst));
            assert_eq!(
                kinds.last(),
                Some(&json!("error")),
                "{transport:?}/{case_name}: expected error terminal, got {kinds:?}"
            );
            assert_eq!(
                result.stop_reason,
                StopReason::Error,
                "{transport:?}/{case_name}: expected Error stop_reason"
            );
            assert_eq!(
                result.error_message.as_deref(),
                Some("WebSocket session closed"),
                "{transport:?}/{case_name}: expected session-closed error message"
            );
            let mut check_msg = base;
            check_msg.on_provider_stream_event = None;
            let next_res = start(&api, &model, check_msg).result().await;
            assert_eq!(next_res.stop_reason, StopReason::Stop);
            assert_eq!(
                server.recording().upgrades.len(),
                2,
                "{transport:?}/{case_name}: next turn must open a fresh socket"
            );
        }
    }
}

#[tokio::test]
async fn codex_idle_keepalive_services_pongs_across_tcp_splits() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let uri = format!("http://{}", listener.local_addr().expect("addr"));
    let model = raw_model(uri);
    let api = new_api();
    let idle_ready = Arc::new(Notify::new());
    let server_ready = Arc::clone(&idle_ready);
    let pongs_verified = Arc::new(Notify::new());
    let server_pongs_verified = Arc::clone(&pongs_verified);

    let server = tokio::spawn(async move {
        let mut ws = accept_raw_ws(&listener).await;
        let (op0, _) = read_raw_client_frame(&mut ws).await;
        assert_eq!(op0, 0x1, "turn 0 request");
        ws.write_all(&raw_ws_frame(
            true,
            0x1,
            completed_json("reply-0").as_bytes(),
        ))
        .await
        .expect("turn 0 reply");
        ws.flush().await.expect("turn 0 flush");
        server_ready.notified().await;

        // First Ping sent 1 byte at a time while connection is idle.
        for byte in raw_ws_frame(true, 0x9, &[1, 2, 3, 4]) {
            ws.write_all(&[byte]).await.expect("ping1 byte");
            ws.flush().await.expect("ping1 flush");
            tokio::task::yield_now().await;
        }
        let (pong1_op, pong1_payload) = read_raw_client_frame(&mut ws).await;
        assert_eq!(pong1_op, 0xA, "expected pong for split ping 1 while idle");
        assert_eq!(pong1_payload, vec![1, 2, 3, 4]);

        // Second split-TCP Ping followed by Pong while still idle.
        for byte in raw_ws_frame(true, 0x9, &[5, 6]) {
            ws.write_all(&[byte]).await.expect("ping2 byte");
            ws.flush().await.expect("ping2 flush");
            tokio::task::yield_now().await;
        }
        ws.write_all(&raw_ws_frame(true, 0xA, &[9]))
            .await
            .expect("pong");
        ws.flush().await.expect("pong flush");
        let (pong2_op, pong2_payload) = read_raw_client_frame(&mut ws).await;
        assert_eq!(pong2_op, 0xA, "expected pong for split ping 2 while idle");
        assert_eq!(pong2_payload, vec![5, 6]);

        server_pongs_verified.notify_one();

        // Turn 1 must reuse the exact same idle socket.
        let (op1, req) = read_raw_client_frame(&mut ws).await;
        assert_eq!(op1, 0x1, "turn 1 request on reused socket");
        let req_json: Value = serde_json::from_slice(&req).expect("req json");
        assert_eq!(req_json["previous_response_id"], "reply-0");
        ws.write_all(&raw_ws_frame(
            true,
            0x1,
            completed_json("reply-1").as_bytes(),
        ))
        .await
        .expect("turn 1 reply");
        ws.flush().await.expect("turn 1 flush");
    });

    let base = options("account", SESSION);
    let first = tokio::time::timeout(LIMIT, start(&api, &model, base.clone()).result())
        .await
        .expect("turn 0");
    assert_eq!(first.stop_reason, StopReason::Stop);
    idle_ready.notify_one();

    // Wait for the server to verify both idle Pongs BEFORE starting turn 1.
    tokio::time::timeout(LIMIT, pongs_verified.notified())
        .await
        .expect("server did not receive idle pongs before turn 1");
    let mut second_opts = base;
    second_opts.transport = Some(Transport::WebsocketCached);
    let second = tokio::time::timeout(LIMIT, start(&api, &model, second_opts).result())
        .await
        .expect("turn 1");
    assert_eq!(second.stop_reason, StopReason::Stop);
    assert_eq!(second.response_id.as_deref(), Some("reply-1"));
    tokio::time::timeout(LIMIT, server)
        .await
        .expect("server timeout")
        .expect("server panic");
    let stats = api.websocket_debug_stats(SESSION).expect("stats");
    assert_eq!(stats.connections_created, 1);
    assert_eq!(stats.connections_reused, 1);
    assert_eq!(stats.delta_requests, 1);
    assert_eq!(stats.last_previous_response_id.as_deref(), Some("reply-0"));
}

#[tokio::test]
async fn codex_idle_peer_close_evicts_and_acknowledges() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let uri = format!("http://{}", listener.local_addr().expect("addr"));
    let model = raw_model(uri);
    let api = new_api();
    let idle_ready = Arc::new(Notify::new());
    let server_ready = Arc::clone(&idle_ready);
    let close_acked = Arc::new(Notify::new());
    let server_close_acked = Arc::clone(&close_acked);

    let server = tokio::spawn(async move {
        let mut ws0 = accept_raw_ws(&listener).await;
        let (op0, _) = read_raw_client_frame(&mut ws0).await;
        assert_eq!(op0, 0x1, "turn 0 request");
        ws0.write_all(&raw_ws_frame(
            true,
            0x1,
            completed_json("reply-0").as_bytes(),
        ))
        .await
        .expect("turn 0 reply");
        ws0.flush().await.expect("turn 0 flush");
        server_ready.notified().await;

        let mut payload = 1000u16.to_be_bytes().to_vec();
        payload.extend_from_slice(b"bye");
        ws0.write_all(&raw_ws_frame(true, 0x8, &payload))
            .await
            .expect("send close");
        ws0.flush().await.expect("flush close");
        let (ack_op, ack) = read_raw_client_frame(&mut ws0).await;
        assert_eq!(ack_op, 0x8, "idle task must acknowledge peer close");
        assert_eq!(ack, 1000u16.to_be_bytes(), "close ack carries status only");
        server_close_acked.notify_one();

        let mut ws1 = accept_raw_ws(&listener).await;
        let (op1, req) = read_raw_client_frame(&mut ws1).await;
        assert_eq!(op1, 0x1, "turn 1 request on fresh socket");
        let req_json: Value = serde_json::from_slice(&req).expect("req json");
        assert!(req_json.get("previous_response_id").is_none());
        ws1.write_all(&raw_ws_frame(
            true,
            0x1,
            completed_json("reply-1").as_bytes(),
        ))
        .await
        .expect("turn 1 reply");
        ws1.flush().await.expect("turn 1 flush");
    });

    let base = options("account", SESSION);
    let first = tokio::time::timeout(LIMIT, start(&api, &model, base.clone()).result())
        .await
        .expect("turn 0");
    assert_eq!(first.stop_reason, StopReason::Stop);
    idle_ready.notify_one();
    tokio::time::timeout(LIMIT, close_acked.notified())
        .await
        .expect("idle peer close was not acknowledged");

    let mut second_opts = base;
    second_opts.transport = Some(Transport::WebsocketCached);
    let second = tokio::time::timeout(LIMIT, start(&api, &model, second_opts).result())
        .await
        .expect("turn 1");
    assert_eq!(second.stop_reason, StopReason::Stop);
    assert_eq!(second.response_id.as_deref(), Some("reply-1"));
    tokio::time::timeout(LIMIT, server)
        .await
        .expect("server timeout")
        .expect("server panic");
    let stats = api.websocket_debug_stats(SESSION).expect("stats");
    assert_eq!(stats.connections_created, 2);
    assert_eq!(stats.connections_reused, 0);
    assert_eq!(stats.delta_requests, 0);
    assert_eq!(stats.full_context_requests, 2);
}

#[tokio::test]
async fn codex_cancelled_turn_preserves_idle_socket() {
    let vectors = vector("vectors/ai/codex-sessions.json");
    for case in ["pre-cancelled", "on-payload-cancel"] {
        let mut conn0 = script(0);
        conn0.turns = vec![vec![completed("reply-0")], vec![completed("reply-1")]];
        let server = Loopback::start(vec![conn0, script(1)], vec![]).await;
        let model = model(&vectors, &server);
        let api = new_api();
        let base = options("account", SESSION);
        assert_eq!(
            events(start(&api, &model, base.clone())).await,
            ["start", "done"]
        );

        let signal = CancellationToken::new();
        let mut cancelled = base.clone();
        cancelled.signal = Some(signal.clone());
        if case == "pre-cancelled" {
            signal.cancel();
        } else {
            let cancel = signal.clone();
            cancelled.on_payload = Some(Arc::new(move |_, _| {
                cancel.cancel();
                Box::pin(std::future::ready(Ok(None)))
            }));
        }
        let result = tokio::time::timeout(LIMIT, start(&api, &model, cancelled).result())
            .await
            .expect("cancelled result");
        assert_eq!(result.stop_reason, StopReason::Aborted, "{case}");
        assert_eq!(
            result.error_message.as_deref(),
            Some("Request was aborted"),
            "{case}"
        );
        repeat(&api, &server, &model, base, Some(0)).await;
        let stats = api.websocket_debug_stats(SESSION).expect("stats");
        assert_eq!(server.recording().upgrades.len(), 1, "{case}");
        assert_eq!(stats.connections_created, 1, "{case}");
        assert_eq!(stats.connections_reused, 1, "{case}");
        assert_eq!(stats.delta_requests, 1, "{case}");
    }
}

#[tokio::test]
async fn codex_cancelled_turn_preserves_sticky_sse_stats_and_redacts_effort() {
    let vectors = vector("vectors/ai/codex-sessions.json");
    let mut failing = script(0);
    failing.frames = vec![FrameScript::Close {
        code: Some(1011),
        reason: None,
    }];
    let server = Loopback::start(
        vec![failing],
        vec![ResponseScript {
            sse: vectors["sse"].as_str().map(str::to_owned),
            ..ResponseScript::default()
        }],
    )
    .await;
    let base_model = model(&vectors, &server);
    let api = new_api();
    let base = options("account", SESSION);
    assert_eq!(
        events(start(&api, &base_model, base.clone())).await,
        ["start", "done"]
    );
    let before = api.websocket_debug_stats(SESSION).expect("stats");
    assert_eq!(before.websocket_fallback_active, Some(true));
    assert_eq!(before.sse_fallbacks, 1);

    run_cancelled(&api, &base_model, base.clone(), false).await;
    run_cancelled(&api, &base_model, base.clone(), true).await;
    assert_eq!(server.recording().posts.len(), 1);
    assert_eq!(
        api.websocket_debug_stats(SESSION)
            .expect("stats")
            .sse_fallbacks,
        1
    );

    let marker = uuid::Uuid::now_v7().to_string();
    let redacting_model = effort_model(&base_model, &format!("effort-{marker}"));
    let mut opts = OpenAiCodexResponsesOptions::default();
    opts.base = base;
    opts.base.headers = Some(serde_json::from_value(json!({"x-private": marker})).unwrap());
    opts.reasoning_effort = Some(ModelThinkingLevel::High);
    let signal = CancellationToken::new();
    signal.cancel();
    opts.base.signal = Some(signal);
    let context: Context = serde_json::from_value(
        json!({"messages":[{"role":"user","content":"repeat","timestamp":0}]}),
    )
    .expect("context");
    let result = api
        .stream_with(&redacting_model, normalize_context(&context), opts)
        .result()
        .await;
    assert_eq!(result.stop_reason, StopReason::Aborted);
    assert!(
        !format!("{result:?} {}", json!(result)).contains(&marker),
        "pre-cancelled effort leaked: {result:?}"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    /// parity: AI-API-CODEX
    #[test]
    fn codex_session_sequences(
        actions in proptest::collection::vec(prop::sample::select(vec![
            Action::Repeat, Action::Switch, Action::Reset, Action::Expire, Action::Stop,
            Action::Restart, Action::Busy, Action::CloseBusy, Action::Drop, Action::Abort,
            Action::CancelPre, Action::CancelPayload, Action::Endpoint,
        ]), 4..13),
        cancel_connect in any::<bool>(), sticky_steps in 2..5usize,
    ) {
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap()
            .block_on(sequence(actions, cancel_connect, sticky_steps));
    }
}
