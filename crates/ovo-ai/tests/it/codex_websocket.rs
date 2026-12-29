//! Replays the Codex WebSocket vectors through the production transport on a
//! real loopback upgrade server: scripted frames, closes, truncations and
//! refusals must produce pi's events, frame bytes, close calls, fallback
//! requests, retry guards and diagnostics. A transport failure after the
//! first mapped event terminates the stream once with its partials and never
//! replays the started answer on another transport.

use std::sync::{Arc, Mutex, PoisonError};

use futures::StreamExt;
use ovo_ai::api::openai_codex_responses::{OpenAiCodexResponsesApi, OpenAiCodexResponsesOptions};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::{CacheRetention, StreamOptions, Transport};
use ovo_ai::stream::{AssistantMessageEvent, AssistantStream};
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::content::StopReason;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::{AssistantMessage, Message};
use ovo_ai::types::model::Model;
use ovo_testkit::support::{js_value_eq, vector};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::codex::token;
use super::ws_loopback::{ConnectionScript, FrameScript, Loopback, Recording, ResponseScript};

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn recorded(event: &AssistantMessageEvent, partial: &AssistantMessage) -> Value {
    let mut value: Value = ovo_ai::json::to_string(event)
        .and_then(|text| ovo_ai::json::from_str(&text))
        .unwrap_or_else(|e| panic!("event: {e}"));
    match event {
        AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. } => {
            json!({ "type": value["type"], "reason": value["reason"] })
        }
        AssistantMessageEvent::ToolcallStart { .. } => {
            let mut partial: Value =
                ovo_ai::json::to_string(&Message::Assistant(Box::new(partial.clone())))
                    .and_then(|text| ovo_ai::json::from_str(&text))
                    .unwrap_or_else(|e| panic!("partial: {e}"));
            if let Some(object) = partial.as_object_mut() {
                object.shift_remove("timestamp");
            }
            if let Some(object) = value.as_object_mut() {
                object.insert(String::from("partial"), partial);
            }
            value
        }
        _ => value,
    }
}

struct Capture {
    provider_events: Arc<Mutex<Vec<Value>>>,
    provider_event_models: Arc<Mutex<Vec<Value>>>,
    responses: Arc<Mutex<Vec<Value>>>,
    payload_count: Arc<Mutex<usize>>,
}

fn stream_options(case: &Value, identity: &Value, account: &str) -> (StreamOptions, Capture) {
    let mut options = StreamOptions::default();
    options.api_key = Some(secrecy::SecretString::from(token(account)));
    let opts = &case["options"];
    options.max_retries = opts["maxRetries"]
        .as_u64()
        .and_then(|count| u32::try_from(count).ok());
    options.timeout_ms = opts["timeoutMs"].as_u64();
    options.websocket_connect_timeout_ms = opts["websocketConnectTimeoutMs"].as_u64();
    options.session_id = opts["sessionId"].as_str().map(str::to_owned);
    options.transport = opts["transport"].as_str().map(|transport| match transport {
        "auto" => Transport::Auto,
        "sse" => Transport::Sse,
        "websocket" => Transport::Websocket,
        other => panic!("transport: {other}"),
    });
    if opts["cacheRetention"] == "none" {
        options.cache_retention = Some(CacheRetention::None);
    }
    options.identity =
        serde_json::from_value(identity.clone()).unwrap_or_else(|e| panic!("identity: {e}"));
    let responses = Arc::new(Mutex::new(Vec::<Value>::new()));
    {
        let captured = Arc::clone(&responses);
        options.on_response = Some(Arc::new(move |response, _model| {
            let captured = Arc::clone(&captured);
            let status = response.status;
            let mut headers = response.headers.clone();
            // Added by the loopback transport, not by the scripted response.
            for name in ["transfer-encoding", "connection", "date"] {
                headers.shift_remove(name);
            }
            Box::pin(async move {
                lock(&captured).push(json!({"status": status, "headers": headers}));
            })
        }));
    }
    let provider_events = Arc::new(Mutex::new(Vec::<Value>::new()));
    let provider_event_models = Arc::new(Mutex::new(Vec::<Value>::new()));
    {
        let captured = Arc::clone(&provider_events);
        let captured_models = Arc::clone(&provider_event_models);
        options.on_provider_stream_event = Some(Arc::new(move |data, model| {
            let captured = Arc::clone(&captured);
            let captured_models = Arc::clone(&captured_models);
            let data = data.clone();
            let event_model = json!({
                "id": model.id,
                "provider": model.provider.as_str(),
                "api": model.api.as_str(),
            });
            Box::pin(async move {
                lock(&captured).push(data);
                lock(&captured_models).push(event_model);
            })
        }));
    }
    let payload_count = Arc::new(Mutex::new(0usize));
    {
        let captured = Arc::clone(&payload_count);
        options.on_payload = Some(Arc::new(move |_body, _model| {
            let captured = Arc::clone(&captured);
            Box::pin(async move {
                *lock(&captured) += 1;
                None
            })
        }));
    }
    options.signal = Some(CancellationToken::new());
    (
        options,
        Capture {
            provider_events,
            provider_event_models,
            responses,
            payload_count,
        },
    )
}

fn final_message(message: AssistantMessage) -> Value {
    let message = Message::Assistant(Box::new(message));
    let mut value: Value = ovo_ai::json::to_string(&message)
        .and_then(|text| ovo_ai::json::from_str(&text))
        .unwrap_or_else(|e| panic!("message: {e}"));
    if let Some(object) = value.as_object_mut() {
        object.shift_remove("timestamp");
        object.shift_remove("durationMs");
        if let Some(diagnostics) = object.get_mut("diagnostics").and_then(Value::as_array_mut) {
            for entry in diagnostics {
                if let Some(diagnostic) = entry.as_object_mut() {
                    diagnostic.insert(String::from("timestamp"), Value::from(0));
                }
            }
        }
    }
    value
}

fn is_uuid(text: &str) -> bool {
    uuid::Uuid::try_parse(text).is_ok_and(|id| id.hyphenated().to_string() == text)
}

/// Generated request ids are random `UUIDv7` in both engines; the wire check
/// proves the shape separately and compares positions, not values.
fn normalize_uuids(value: &mut Value) {
    match value {
        Value::String(text) if is_uuid(text) => *text = String::from("<uuid>"),
        Value::Array(items) => items.iter_mut().for_each(normalize_uuids),
        Value::Object(map) => map.values_mut().for_each(normalize_uuids),
        _ => {}
    }
}

fn connection_scripts(case: &Value) -> Vec<ConnectionScript> {
    case["connections"]
        .as_array()
        .map_or_default(|connections| {
            connections
                .iter()
                .map(|script| {
                    serde_json::from_value(script.clone())
                        .unwrap_or_else(|e| panic!("connection script: {e}"))
                })
                .collect()
        })
}

fn fail_connect(case: &Value) -> bool {
    connection_scripts(case)
        .iter()
        .any(|script| script.fail_message.is_some())
}

fn start_case_stream(
    api: &OpenAiCodexResponsesApi,
    model: &Model,
    context: ovo_ai::transcript::TranscriptContext,
    options: StreamOptions,
) -> AssistantStream {
    let mut full = OpenAiCodexResponsesOptions::default();
    full.base = options;
    api.stream_with(model, context, full)
}

struct Outcome {
    events: Vec<Value>,
    message: Value,
}

async fn collect(
    mut stream: AssistantStream,
    signal: &CancellationToken,
    abort_after_start: u64,
) -> Outcome {
    let mut events = Vec::new();
    let mut starts = 0u64;
    while let Some(event) = stream.next().await {
        if matches!(event, AssistantMessageEvent::Start) {
            starts += 1;
            if abort_after_start != 0 && starts >= abort_after_start {
                signal.cancel();
            }
        }
        events.push(recorded(&event, stream.partial()));
    }
    Outcome {
        events,
        message: final_message(stream.result().await),
    }
}

async fn replay_case(http: &Arc<HttpClient>, identity: &Value, case: &Value, account: &str) {
    let name = case["name"].as_str().unwrap_or("?");
    let scripts = connection_scripts(case);
    let posts: Vec<ResponseScript> = case["responses"].as_array().map_or_default(|responses| {
        responses
            .iter()
            .map(|script| {
                serde_json::from_value(script.clone())
                    .unwrap_or_else(|e| panic!("{name}: response script: {e}"))
            })
            .collect()
    });
    let server = Loopback::start(scripts, posts).await;
    let mut model: Model = serde_json::from_value(case["model"].clone())
        .unwrap_or_else(|e| panic!("{name}: model: {e}"));
    let base_path = url::Url::parse(&model.base_url)
        .unwrap_or_else(|e| panic!("{name}: baseUrl: {e}"))
        .path()
        .trim_end_matches('/')
        .to_owned();
    // A scripted pre-open failure is server-side: the loopback accepts the
    // TCP connection and dies mid-handshake, so the SSE fallback can still
    // reach the same origin, like pi's independent fetch mock.
    model.base_url = format!("{}{base_path}", server.uri);
    let context: Context = serde_json::from_value(case["context"].clone())
        .unwrap_or_else(|e| panic!("{name}: context: {e}"));
    let context = normalize_context(&context);
    let (base, capture) = stream_options(case, identity, account);
    let signal = base.signal.clone().unwrap_or_default();
    let abort_after_start = case["abortAfterStartCount"].as_u64().unwrap_or(0);
    let api = OpenAiCodexResponsesApi::new(Arc::clone(http));
    let stream = start_case_stream(&api, &model, context, base);
    let outcome = collect(stream, &signal, abort_after_start).await;
    assert_events(name, case, &outcome.events);
    assert_callbacks(name, case, &capture);
    assert_message(name, case, outcome.message);
    assert_wire(name, case, &server, account).await;
}

fn assert_events(name: &str, case: &Value, events: &[Value]) {
    let events = Value::Array(events.to_vec());
    assert!(
        js_value_eq(&events, &case["events"]),
        "{name}: events\n  got:  {events}\n  want: {}",
        case["events"]
    );
}

fn assert_callbacks(name: &str, case: &Value, capture: &Capture) {
    let provider_events = Value::Array(lock(&capture.provider_events).clone());
    assert!(
        js_value_eq(&provider_events, &case["providerEvents"]),
        "{name}: providerEvents\n  got:  {provider_events}\n  want: {}",
        case["providerEvents"]
    );
    let provider_event_models = Value::Array(lock(&capture.provider_event_models).clone());
    assert!(
        js_value_eq(&provider_event_models, &case["providerEventModels"]),
        "{name}: providerEventModels\n  got:  {provider_event_models}\n  want: {}",
        case["providerEventModels"]
    );
    let responses = Value::Array(lock(&capture.responses).clone());
    assert!(
        js_value_eq(&responses, &case["responseMetadata"]),
        "{name}: responseMetadata\n  got:  {responses}\n  want: {}",
        case["responseMetadata"]
    );
    let payload_count = *lock(&capture.payload_count);
    assert_eq!(
        payload_count as u64,
        case["payloadCount"].as_u64().unwrap_or_default(),
        "{name}: payloadCount"
    );
}

/// Engine-dependent error text is normalized on both sides: JSON parse
/// details and the irreducible pre-open connect failure.
fn normalize_engine_text(value: &mut Value, dead_connect: bool) {
    let Some(object) = value.as_object_mut() else {
        return;
    };
    if let Some(error) = object.get("errorMessage").and_then(Value::as_str) {
        let mut text = error.to_owned();
        if text.starts_with("Invalid Codex WebSocket JSON: ") {
            text = String::from("Invalid Codex WebSocket JSON: <engine>");
        } else if dead_connect {
            text = String::from("<connect-error>");
        }
        object.insert(String::from("errorMessage"), Value::from(text));
    }
    if let Some(diagnostics) = object.get_mut("diagnostics").and_then(Value::as_array_mut) {
        for entry in diagnostics {
            let Some(error_info) = entry.get_mut("error").and_then(Value::as_object_mut) else {
                continue;
            };
            if dead_connect {
                error_info.insert(String::from("message"), Value::from("<connect-error>"));
                error_info.insert(String::from("name"), Value::from("<engine>"));
            }
        }
    }
}

fn assert_message(name: &str, case: &Value, message: Value) {
    let dead_connect = fail_connect(case);
    let mut got = message;
    let mut want = case["message"].clone();
    normalize_engine_text(&mut got, dead_connect);
    normalize_engine_text(&mut want, dead_connect);
    normalize_uuids(&mut got);
    normalize_uuids(&mut want);
    assert!(
        js_value_eq(&got, &want),
        "{name}: message\n  got:  {got}\n  want: {want}"
    );
}

/// Compare custom headers after removing credentials, transport mechanics
/// and hop-by-hop additions; the vector's `originator` records pi's product.
/// `upgrade` additionally skips reqwest's client-wide `accept: */*` default:
/// it is an engine artifact like header ordering, impossible to remove
/// through reqwest's builder, and invisible to pi's fake capture. pi's own
/// SSE POSTs carry the same header from undici.
fn assert_headers(
    name: &str,
    got: &[(String, String)],
    want: &Value,
    account: &str,
    upgrade: bool,
) {
    const SKIP: &[&str] = &[
        "host",
        "connection",
        "upgrade",
        "sec-websocket-key",
        "sec-websocket-version",
        "content-length",
        "transfer-encoding",
    ];
    let mut object = serde_json::Map::new();
    for (header, value) in got {
        if SKIP.contains(&header.as_str()) || (upgrade && header == "accept" && value == "*/*") {
            continue;
        }
        match object.get_mut(header) {
            Some(Value::String(existing)) => {
                existing.push(',');
                existing.push_str(value);
            }
            _ => {
                object.insert(header.clone(), Value::from(value.clone()));
            }
        }
    }
    assert_eq!(
        object.get("authorization").and_then(Value::as_str),
        Some(format!("Bearer {}", token(account))).as_deref(),
        "{name}: authorization"
    );
    assert_eq!(
        object.get("chatgpt-account-id").and_then(Value::as_str),
        Some(account),
        "{name}: account header"
    );
    object.shift_remove("authorization");
    object.shift_remove("chatgpt-account-id");
    let mut want_object = want.as_object().cloned().unwrap_or_default();
    for key in ["authorization", "chatgpt-account-id"] {
        assert!(
            !want_object.contains_key(key),
            "{name}: fixture includes {key}"
        );
    }
    if want_object.get("originator") == Some(&Value::from("pi")) {
        want_object.insert(
            String::from("originator"),
            Value::from(ovo_ai::identity::OVO_PRODUCT),
        );
    }
    let mut got_value = Value::Object(object);
    let mut want_value = Value::Object(want_object);
    normalize_uuids(&mut got_value);
    normalize_uuids(&mut want_value);
    assert!(
        js_value_eq(&got_value, &want_value),
        "{name}: headers\n  got:  {got_value}\n  want: {want_value}"
    );
}

fn assert_uuid_shape(headers: &[(String, String)], case: &str, key: &str) {
    let id = headers
        .iter()
        .find(|(header, _)| header == key)
        .map_or("", |(_, value)| value.as_str());
    assert!(
        is_uuid(id),
        "{case}: generated request id is not a UUID: {id}"
    );
    assert_eq!(
        id.as_bytes()[14],
        b'7',
        "{case}: request id is not UUIDv7: {id}"
    );
}

async fn assert_wire(name: &str, case: &Value, server: &Loopback, account: &str) {
    let wanted_upgrades = case["wsConnections"].as_array().map_or(0, Vec::len);
    assert!(
        server
            .wait_for(
                |recording| recording.finished_upgrades >= wanted_upgrades,
                std::time::Duration::from_secs(2),
            )
            .await,
        "{name}: outstanding upgrade or missing connection"
    );
    let recording = server.recording();
    assert_eq!(
        recording.upgrades.len(),
        wanted_upgrades,
        "{name}: wsConnectionCount"
    );
    let want_connections = case["wsConnections"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let mut generated_id = None;
    for (index, (upgrade, want)) in recording.upgrades.iter().zip(&want_connections).enumerate() {
        let url = url::Url::parse(want["url"].as_str().unwrap_or_default())
            .unwrap_or_else(|e| panic!("{name}: vector url: {e}"));
        assert_eq!(upgrade.path, url.path(), "{name}: upgrade path {index}");
        assert_eq!(upgrade.method, "GET", "{name}: upgrade method");
        assert!(
            upgrade
                .headers
                .iter()
                .any(|(key, value)| key == "upgrade" && value == "websocket"),
            "{name}: upgrade header missing"
        );
        assert!(
            upgrade
                .headers
                .iter()
                .any(|(key, value)| key == "sec-websocket-version" && value == "13"),
            "{name}: websocket version"
        );
        let key = upgrade
            .headers
            .iter()
            .find(|(header, _)| header == "sec-websocket-key")
            .map_or("", |(_, value)| value.as_str());
        assert_eq!(key.len(), 24, "{name}: sec-websocket-key shape");
        if want["headers"]["session-id"].as_str().is_some_and(is_uuid) {
            assert_uuid_shape(&upgrade.headers, name, "session-id");
            assert_uuid_shape(&upgrade.headers, name, "x-client-request-id");
            let session = upgrade
                .headers
                .iter()
                .find(|(header, _)| header == "session-id")
                .map_or_else(String::new, |(_, value)| value.clone());
            let request_id = upgrade
                .headers
                .iter()
                .find(|(header, _)| header == "x-client-request-id")
                .map_or_else(String::new, |(_, value)| value.clone());
            assert_eq!(session, request_id, "{name}: paired request ids");
            assert_eq!(
                generated_id.get_or_insert(session),
                &request_id,
                "{name}: one request id per turn"
            );
        }
        assert_headers(name, &upgrade.headers, &want["headers"], account, true);
    }
    assert_frames(name, case, &recording);
    assert_posts(name, case, &recording, account);
}

fn assert_frames(name: &str, case: &Value, recording: &Recording) {
    let want_connections = case["wsConnections"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    for (index, connection) in want_connections.iter().enumerate() {
        let want_texts: Vec<String> = connection["frames"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
        let want_closes: Vec<Value> = connection["closes"].as_array().cloned().unwrap_or_default();
        let wire_frames = recording
            .client_frames
            .get(index)
            .cloned()
            .unwrap_or_default();
        // The scripted server close is echoed by the client automatically;
        // pi's in-process fake cannot observe that wire frame, so exact
        // echoes of scripted closes are filtered.
        let scripted_closes: Vec<(u16, String)> = case["connections"][index]["frames"]
            .as_array()
            .map_or_else(Vec::new, |scripted| {
                scripted
                    .iter()
                    .filter(|frame| frame["type"] == "close")
                    .map(|frame| {
                        (
                            u16::try_from(frame["code"].as_u64().unwrap_or(1005)).unwrap_or(1005),
                            frame["reason"].as_str().unwrap_or_default().to_owned(),
                        )
                    })
                    .collect()
            });
        let filtered: Vec<&Value> = wire_frames
            .iter()
            .filter(|frame| {
                !(frame["type"] == "close"
                    && scripted_closes.iter().any(|(code, reason)| {
                        frame["code"].as_u64() == Some(u64::from(*code))
                            && frame["reason"].as_str() == Some(reason.as_str())
                    }))
            })
            .collect();
        let texts: Vec<&str> = filtered
            .iter()
            .filter(|frame| frame["type"] == "text")
            .filter_map(|frame| frame["data"].as_str())
            .collect();
        assert_eq!(
            texts.len(),
            want_texts.len(),
            "{name}: conn {index} text frame count: {texts:?}"
        );
        for (got_frame, want_frame) in texts.iter().zip(&want_texts) {
            assert_eq!(
                got_frame, want_frame,
                "{name}: conn {index} frame bytes differ"
            );
        }
        let closes: Vec<Value> = filtered
            .iter()
            .filter(|frame| frame["type"] == "close")
            .map(|frame| {
                let mut close = serde_json::Map::new();
                close.insert(String::from("code"), frame["code"].clone());
                if frame["reason"].as_str().is_some() {
                    close.insert(String::from("reason"), frame["reason"].clone());
                }
                Value::Object(close)
            })
            .collect();
        assert!(
            js_value_eq(
                &Value::Array(closes.clone()),
                &Value::Array(want_closes.clone())
            ),
            "{name}: conn {index} closes\n  got:  {closes:?}\n  want: {want_closes:?}"
        );
    }
}

fn assert_posts(name: &str, case: &Value, recording: &Recording, account: &str) {
    assert_eq!(
        recording.posts.len(),
        case["requestCount"].as_u64().unwrap_or_default() as usize,
        "{name}: requestCount"
    );
    let wanted = case["requests"].as_array().cloned().unwrap_or_default();
    assert_eq!(
        recording.posts.len(),
        wanted.len(),
        "{name}: request capture"
    );
    for (index, (post, want)) in recording.posts.iter().zip(&wanted).enumerate() {
        let encoding = post
            .request
            .headers
            .iter()
            .find(|(header, _)| header == "content-encoding")
            .map(|(_, value)| value.as_str());
        let body = if encoding == Some("zstd") {
            zstd::decode_all(&post.body[..]).unwrap_or_else(|e| panic!("{name}: zstd: {e}"))
        } else {
            post.body.clone()
        };
        assert_eq!(
            String::from_utf8_lossy(&body),
            want["body"].as_str().unwrap_or_default(),
            "{name}: request {index} body"
        );
        assert_eq!(
            post.request.path,
            want["path"].as_str().unwrap_or_default(),
            "{name}: request {index} path"
        );
        assert_headers(
            name,
            &post.request.headers,
            &want["headers"],
            account,
            false,
        );
    }
}

/// parity: AI-API-CODEX
#[tokio::test]
async fn codex_websocket_replays_upstream() {
    let vectors = vector("vectors/ai/codex-websocket.json");
    let cases = vectors["cases"].as_array().cloned().unwrap_or_default();
    assert!(!cases.is_empty(), "no cases");
    let account = vectors["account"].as_str().unwrap_or("synthetic");
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    for case in &cases {
        replay_case(&http, &vectors["identity"], case, account).await;
    }
}

/// Started output is never replayed: a transport failure after the first
/// mapped event terminates the stream once with its partials, without a
/// second connection, retry or SSE fallback.
///
/// parity: AI-API-CODEX
#[tokio::test]
async fn codex_never_replays_started_output() {
    let vectors = vector("vectors/ai/codex-websocket.json");
    let cases = vectors["cases"].as_array().cloned().unwrap_or_default();
    for name in [
        "close-after-start-before-completion",
        "eof-after-start-before-completion",
        "invalid-json-after-partials",
        "idle-timeout-after-start",
        "connection-limit-after-start-never-retries",
    ] {
        let case = cases
            .iter()
            .find(|case| case["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("missing case {name}"));
        assert_eq!(
            case["events"][0]["type"], "start",
            "{name}: pi emitted the start before the failure"
        );
        replay_case(
            &Arc::new(HttpClient::new(HttpClientConfig::default())),
            &vectors["identity"],
            case,
            vectors["account"].as_str().unwrap_or("synthetic"),
        )
        .await;
    }
}

async fn scripted_stream(
    script: ConnectionScript,
    header: &str,
) -> (Loopback, AssistantStream, CancellationToken) {
    let vectors = vector("vectors/ai/codex-websocket.json");
    let case = &vectors["cases"][0];
    let server = Loopback::start(
        vec![script],
        vec![ResponseScript {
            sse: Some(String::from("data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}\n\n")),
            ..ResponseScript::default()
        }],
    ).await;
    let mut model: Model =
        serde_json::from_value(case["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url.clone_from(&server.uri);
    let context: Context =
        serde_json::from_value(case["context"].clone()).unwrap_or_else(|e| panic!("context: {e}"));
    let (mut base, _) = stream_options(case, &vectors["identity"], "test-account");
    let signal = base
        .signal
        .clone()
        .unwrap_or_else(|| panic!("missing signal"));
    base.headers = Some(serde_json::Map::from_iter([(
        String::from("x-private"),
        json!(header),
    )]));
    let api = OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    (
        server,
        start_case_stream(&api, &model, normalize_context(&context), base),
        signal,
    )
}

#[tokio::test]
async fn codex_websocket_releases_idle_socket_before_start() {
    let limit = std::time::Duration::from_secs(2);
    for cancel in [true, false] {
        let (server, stream, signal) =
            scripted_stream(ConnectionScript::default(), "control").await;
        assert!(
            server
                .wait_for(
                    |r| r.client_frames.first().is_some_and(|f| !f.is_empty()),
                    limit
                )
                .await,
            "response.create sent"
        );
        if cancel {
            signal.cancel();
            let message = tokio::time::timeout(limit, stream.result())
                .await
                .unwrap_or_else(|_| panic!("cancellation stalled"));
            assert_eq!(
                message.stop_reason,
                StopReason::Aborted,
                "cancel before start"
            );
            assert!(
                message.diagnostics.is_none(),
                "abort is not a transport failure"
            );
        } else {
            drop(stream);
        }
        assert!(
            server.wait_for(|r| r.finished_upgrades == 1, limit).await,
            "idle socket remained open"
        );
        assert_eq!(
            server.recording().posts.len(),
            0,
            "cancel or drop must not replay"
        );
    }
}

#[tokio::test]
async fn codex_websocket_rejects_invalid_text_without_replaying() {
    let script = ConnectionScript {
        frames: vec![FrameScript::InvalidText],
        ..ConnectionScript::default()
    };
    let (server, stream, _) = scripted_stream(script, "control").await;
    let message = stream.result().await;
    assert_eq!(
        server.recording().posts.len(),
        0,
        "protocol failure must not trigger SSE"
    );
    assert_eq!(message.stop_reason, StopReason::Error, "invalid UTF-8");
    assert!(message.diagnostics.is_none(), "not a transport failure");
}

#[tokio::test]
async fn codex_websocket_masks_header_spellings_before_fallback_start() {
    let marker = uuid::Uuid::now_v7().to_string();
    let header = format!("{marker}ÿ");
    for echo in [&header, &format!("{marker}�")] {
        let close = FrameScript::Close {
            code: Some(1011),
            reason: Some(format!("failure: {echo}")),
        };
        let script = ConnectionScript {
            frames: vec![close],
            ..ConnectionScript::default()
        };
        let (server, mut stream, _) = scripted_stream(script, &header).await;
        assert!(
            matches!(stream.next().await, Some(AssistantMessageEvent::Start)),
            "SSE fallback must start"
        );
        assert!(
            !format!("{:?}", stream.partial()).contains(&marker),
            "first partial leaked a header"
        );
        let message = final_message(stream.result().await);
        assert_eq!(message["stopReason"], "stop", "fallback succeeds");
        assert_eq!(
            message["diagnostics"][0]["error"]["message"],
            "WebSocket closed 1011 failure: <redacted>",
            "close diagnostic"
        );
        assert!(
            !message.to_string().contains(&marker),
            "serialized result leaked a header"
        );
        let recording = server.recording();
        assert_eq!(recording.upgrades.len(), 1, "one upgrade");
        assert_eq!(recording.posts.len(), 1, "one fallback");
        assert!(
            recording.upgrades[0]
                .headers
                .iter()
                .any(|(name, value)| name == "x-private" && value == &format!("{marker}�")),
            "effective header bytes"
        );
    }
}

/// The upgrade handshake is validated exactly: a mismatched accept key or a
/// missing upgrade or connection header fails the connect and falls back
/// before the stream start.
#[tokio::test]
async fn codex_websocket_validates_upgrade_response() {
    for script in [
        ConnectionScript {
            accept_override: Some(String::from("bogus")),
            ..ConnectionScript::default()
        },
        ConnectionScript {
            omit_upgrade: true,
            ..ConnectionScript::default()
        },
        ConnectionScript {
            omit_connection: true,
            ..ConnectionScript::default()
        },
    ] {
        let (server, stream, _) = scripted_stream(script, "upgrade-check").await;
        let message = stream.result().await;
        assert_eq!(
            message.stop_reason,
            StopReason::Stop,
            "invalid upgrade must fall back to SSE: {}",
            message.error_message.unwrap_or_default()
        );
        let recording = server.recording();
        assert_eq!(recording.upgrades.len(), 1, "one upgrade attempt");
        assert_eq!(recording.posts.len(), 1, "one SSE fallback request");
        let diagnostic = &message
            .diagnostics
            .as_ref()
            .unwrap_or_else(|| panic!("diagnostic"))[0];
        assert_eq!(diagnostic.kind, "provider_transport_failure");
        assert_eq!(
            diagnostic
                .details
                .as_ref()
                .and_then(|d| d.get("phase"))
                .and_then(Value::as_str),
            Some("before_message_stream_start")
        );
    }
}
