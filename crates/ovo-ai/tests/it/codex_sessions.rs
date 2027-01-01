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
async fn codex_effort_is_redacted_before_start() {
    let vectors = vector("vectors/ai/codex-request.json");
    let mut case = vectors["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "simple-max")
        .unwrap()
        .clone();
    let context: Context = serde_json::from_value(case["context"].clone()).unwrap();
    let server = Loopback::start(vec![script(0)], vec![]).await;
    let api = new_api();
    let original = uuid::Uuid::now_v7().to_string();
    let current = uuid::Uuid::now_v7().to_string();
    let clean = uuid::Uuid::now_v7().to_string();
    for (header, effort, expected) in [
        (&original, &original, "<redacted>"),
        (&current, &original, "<redacted>"),
        (&current, &current, "<redacted>"),
        (&current, &clean, clean.as_str()),
    ] {
        case["model"]["thinkingLevelMap"]["max"] = json!(effort);
        let model = model(&case, &server);
        let mut full = OpenAiCodexResponsesOptions::default();
        full.reasoning_effort = Some(ModelThinkingLevel::Max);
        full.base = options("account", SESSION);
        full.base.headers = Some(serde_json::from_value(json!({"x-api-key":header})).unwrap());
        let mut stream = api.stream_with(&model, normalize_context(&context), full);
        let first = tokio::time::timeout(LIMIT, stream.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(json!(first)["type"], "start");
        assert!(
            stream.partial().provider_thinking_level.as_deref() == Some(expected),
            "wrong effort at start"
        );
        let result = tokio::time::timeout(LIMIT, stream.result()).await.unwrap();
        assert_eq!(result.stop_reason, StopReason::Stop);
        assert!(
            json!(result)["providerThinkingLevel"] == expected,
            "wrong effort at completion"
        );
        let published = format!("{result:?} {}", json!(result));
        assert!(!published.contains(&original) && !published.contains(&current));
    }
    let recording = server.recording();
    assert_eq!(recording.upgrades.len(), 1);
    assert!(
        recording.upgrades[0]
            .headers
            .iter()
            .any(|(k, v)| k == "x-api-key" && v == &original)
    );
    assert_eq!(
        api.websocket_debug_stats(SESSION)
            .unwrap()
            .connections_reused,
        3
    );
}

#[tokio::test]
async fn codex_reuse_redacts_handshake_and_current_headers() {
    for retry in [
        None,
        Some("previous_response_not_found"),
        Some("websocket_connection_limit_reached"),
    ] {
        let original = uuid::Uuid::now_v7().to_string();
        let current = uuid::Uuid::now_v7().to_string();
        let close = FrameScript::Close {
            code: Some(1011),
            reason: Some(format!("failure {original} {current}")),
        };
        let response = retry.map_or_else(
            || close.clone(),
            |code| text_frame(&json!({"type":"error","code":code})),
        );
        let mut connection = script(0);
        connection.turns = vec![vec![completed("reply-0")], vec![response]];
        let vectors = vector("vectors/ai/codex-sessions.json");
        let server = Loopback::start(
            vec![
                connection,
                ConnectionScript {
                    frames: vec![close],
                    ..script(1)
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
        let recording = server.recording();
        assert_eq!(recording.posts.len(), 1);
        assert_eq!(recording.upgrades.len(), 1 + usize::from(retry.is_some()));
        for (i, upgrade) in recording.upgrades.iter().enumerate() {
            let expected = if i == 0 { &original } else { &current };
            assert!(
                upgrade
                    .headers
                    .iter()
                    .any(|(k, v)| k == "x-private" && v == expected)
            );
        }
        assert_eq!(stats.connections_reused, 1);
        let partial = format!("{:?}", stream.partial());
        let result = stream.result().await;
        let published = format!(
            "{api:?} {stats:?} {} {partial} {result:?} {}",
            json!(stats),
            json!(result)
        );
        for marker in [original, current] {
            assert!(!published.contains(&marker), "header echo on {retry:?}");
        }
        assert_eq!(
            stats.last_websocket_error.as_deref(),
            Some("WebSocket closed 1011 failure <redacted> <redacted>")
        );
        assert!(partial.contains("failure <redacted> <redacted>"));
        assert!(
            json!(result)
                .to_string()
                .contains("failure <redacted> <redacted>")
        );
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
async fn codex_close_inside_ready_callback_stops_the_fold() {
    for transport in [None, Some(Transport::Websocket), Some(Transport::Auto)] {
        for coalesced in [false, true] {
            let mut connection = script(0);
            if coalesced {
                connection.frames.insert(
                    0,
                    text_frame(&json!({"type":"response.created","response":{"id":"early"}})),
                );
            }
            let server = Loopback::start(vec![connection, script(1)], vec![]).await;
            let model = model(&vector("vectors/ai/codex-sessions.json"), &server);
            let api = new_api();
            let close = api.clone();
            let mut base = options("account", SESSION);
            base.transport = transport;
            let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let count = Arc::clone(&calls);
            base.on_provider_stream_event = Some(Arc::new(move |_, _| {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                close.close_websocket_sessions(Some(SESSION));
                Box::pin(std::future::ready(()))
            }));
            let mut stream = start(&api, &model, base);
            let first = tokio::time::timeout(LIMIT, stream.next())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(json!(first)["type"], "error");
            let result = tokio::time::timeout(LIMIT, stream.result()).await.unwrap();
            assert_eq!(result.stop_reason, StopReason::Error);
            assert_eq!(
                result.error_message.as_deref(),
                Some("WebSocket session closed")
            );
            assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
            assert!(server.recording().posts.is_empty());
            repeat(&api, &server, &model, options("account", SESSION), None).await;
        }
    }
}

#[tokio::test]
async fn codex_idle_fragment_cannot_complete_the_next_turn() {
    let FrameScript::Text { data } = completed("stale") else {
        unreachable!()
    };
    for split in [data.len() - 1, 0, data.len() / 2] {
        let (prefix, suffix) = data.split_at(split);
        let mut connection = script(0);
        connection.turns = vec![
            vec![
                completed("reply-0"),
                FrameScript::Fragment {
                    data: prefix.into(),
                    last: false,
                },
            ],
            vec![
                FrameScript::Fragment {
                    data: suffix.into(),
                    last: true,
                },
                completed("reply-1"),
            ],
        ];
        let server = Loopback::start(vec![connection, script(1)], vec![]).await;
        let model = model(&vector("vectors/ai/codex-sessions.json"), &server);
        let api = new_api();
        let base = options("account", SESSION);
        repeat(&api, &server, &model, base.clone(), None).await;
        let second = start(&api, &model, base.clone());
        let result = tokio::time::timeout(LIMIT, second.result()).await.unwrap();
        assert_eq!(result.response_id.as_deref(), Some("reply-1"));
        assert_eq!(
            api.websocket_debug_stats(SESSION)
                .unwrap()
                .full_context_requests,
            2
        );
        repeat(&api, &server, &model, base, Some(1)).await;
    }
}

#[tokio::test]
async fn codex_idle_ping_is_answered_before_acquisition() {
    let gate = Arc::new(Notify::new());
    let mut connection = script(0);
    connection.turns = vec![vec![
        completed("reply-0"),
        FrameScript::Wait(Arc::clone(&gate)),
        FrameScript::Ping {
            data: Some(vec![42]),
        },
    ]];
    let server = Loopback::start(vec![connection], vec![]).await;
    let model = model(&vector("vectors/ai/codex-sessions.json"), &server);
    let api = new_api();
    let base = options("account", SESSION);
    repeat(&api, &server, &model, base.clone(), None).await;
    gate.notify_one();
    let pong = json!({"type":"pong","data":[42]});
    assert!(
        server
            .wait_for(
                |r| r.client_frames[0].contains(&pong),
                Duration::from_secs(1)
            )
            .await,
        "no idle pong"
    );
    advance(1).await;
    repeat(&api, &server, &model, base, Some(0)).await;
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
