//! Replays the google-generative-ai response vectors: each scripted SSE body
//! (or error response) is served by a local server and streamed through
//! `GoogleGenerativeAiApi`; events and the final message must equal what the
//! published adapter produced.

use std::sync::Arc;

use futures::StreamExt;
use ovo_ai::api::google_generative_ai::GoogleGenerativeAiApi;
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::StreamOptions;
use ovo_ai::provider::ChatApi;
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::Message;
use ovo_ai::types::model::Model;
use ovo_testkit::support::{js_value_eq, vector};
use serde_json::Value;
use wiremock::matchers::{method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::provider_retry::{self, GOOGLE};

#[tokio::test]
async fn google_retry_error_redacts_effective_key() {
    for api in GOOGLE {
        provider_retry::http_error(api).await;
    }
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_in_stream() {
    for api in GOOGLE {
        provider_retry::stream_metadata(api).await;
    }
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_in_sse_error() {
    for api in GOOGLE {
        provider_retry::stream_error(api).await;
    }
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_in_reason_phrase() {
    for api in GOOGLE {
        let key = provider_retry::marker();
        let status = format!("429 busy {key}");
        let reply = provider_retry::Reply {
            status: &status,
            headers: "",
            ..provider_retry::Reply::json("denied")
        };
        let (message, _) = provider_retry::exchange(api, &key, reply, &[&key]).await;
        let error: Value =
            ovo_ai::json::from_str(&message.error_message.expect("error")).expect("synthetic");
        assert_eq!(error["error"]["status"], "busy <redacted>");
    }
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_after_disconnect() {
    for api in GOOGLE {
        provider_retry::cuts(api, true).await;
    }
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_complete_boundary() {
    for api in GOOGLE {
        provider_retry::boundary(api).await;
    }
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_at_cut() {
    for api in GOOGLE {
        provider_retry::cuts(api, false).await;
    }
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_in_header_names() {
    for api in GOOGLE {
        provider_retry::header_names(api).await;
    }
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_in_fetch_bytes() {
    for api in GOOGLE {
        provider_retry::fetch_bytes(api).await;
    }
}

/// An event as the generator records it: terminal events keep type and reason.
fn recorded(
    event: &AssistantMessageEvent,
    partial: &ovo_ai::types::message::AssistantMessage,
) -> Value {
    let mut value: Value = ovo_ai::json::to_string(event)
        .and_then(|text| ovo_ai::json::from_str(&text))
        .unwrap_or_else(|e| panic!("event: {e}"));
    match event {
        AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. } => {
            serde_json::json!({ "type": value["type"], "reason": value["reason"] })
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

/// The generator scrubs the wall-clock part of adapter-generated tool-call
/// ids (`<name>_<ms>_<n>`) to `<name>_<ts>_<n>`; apply the same scrub to the
/// replayed values before comparing. The `sdkHttpResponse` header set is a
/// transport artifact — the generator's synthetic `Response` carries only
/// `content-type` while a real server adds `content-length`/`date` — so the
/// comparison keeps only `content-type`.
fn scrub(value: &Value) -> Value {
    match value {
        Value::Array(entries) => Value::Array(entries.iter().map(scrub).collect()),
        Value::Object(map) => {
            if let Some(Value::Object(headers)) = map.get("headers")
                && map.len() == 1
                && headers.contains_key("content-type")
            {
                // An `sdkHttpResponse` object: keep only `content-type`.
                let mut kept = serde_json::Map::new();
                kept.insert(
                    String::from("headers"),
                    serde_json::json!({ "content-type": headers["content-type"] }),
                );
                return Value::Object(kept);
            }
            Value::Object(
                map.iter()
                    .map(|(key, entry)| (key.clone(), scrub(entry)))
                    .collect(),
            )
        }
        Value::String(text) => {
            let parts: Vec<&str> = text.split('_').collect();
            if parts.len() == 3
                && !parts[0].is_empty()
                && parts[1].chars().all(|c| c.is_ascii_digit())
                && !parts[1].is_empty()
                && parts[2].chars().all(|c| c.is_ascii_digit())
                && !parts[2].is_empty()
            {
                Value::String(format!("{}_<ts>_<n>", parts[0]))
            } else {
                Value::String(text.clone())
            }
        }
        other => other.clone(),
    }
}

async fn serve_scripted(
    case: &Value,
) -> (
    String,
    Arc<std::sync::atomic::AtomicUsize>,
    Option<MockServer>,
    Option<tokio::task::JoinHandle<()>>,
) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let count = Arc::new(AtomicUsize::new(0));
    let is_fetch_error = case["responses"].as_array().is_some_and(|entries| {
        entries
            .first()
            .is_some_and(|entry| entry.get("fetchError").is_some())
    });
    if is_fetch_error {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap_or_else(|e| panic!("bind: {e}"));
        let uri = format!(
            "http://{}",
            listener
                .local_addr()
                .unwrap_or_else(|e| panic!("addr: {e}"))
        );
        let counter = Arc::clone(&count);
        let handle = tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                counter.fetch_add(1, Ordering::SeqCst);
                drop(socket);
            }
        });
        return (uri, count, None, Some(handle));
    }
    let server = MockServer::start().await;
    if let Some(entries) = case["responses"].as_array() {
        for (index, entry) in entries.iter().enumerate() {
            let mut template = entry["status"].as_u64().map_or_else(
                || {
                    ResponseTemplate::new(200).set_body_raw(
                        entry["sse"].as_str().unwrap_or_default(),
                        "text/event-stream",
                    )
                },
                |status| {
                    let has_explicit_ct = entry["headers"].as_array().is_some_and(|pairs| {
                        pairs.iter().any(|pair| {
                            pair.as_array()
                                .and_then(|p| p.first())
                                .and_then(Value::as_str)
                                .is_some_and(|name| name.eq_ignore_ascii_case("content-type"))
                        })
                    });
                    let mut tpl = ResponseTemplate::new(u16::try_from(status).unwrap_or(500));
                    if has_explicit_ct {
                        tpl = tpl.set_body_bytes(
                            entry["body"]
                                .as_str()
                                .unwrap_or_default()
                                .as_bytes()
                                .to_vec(),
                        );
                    } else {
                        tpl = tpl.set_body_raw(
                            entry["body"].as_str().unwrap_or_default(),
                            "application/json",
                        );
                    }
                    tpl
                },
            );
            if let Some(pairs) = entry["headers"].as_array() {
                for pair in pairs {
                    if let (Some(name), Some(value)) = (
                        pair.get(0).and_then(Value::as_str),
                        pair.get(1).and_then(Value::as_str),
                    ) {
                        template = template.append_header(name, value);
                    }
                }
            }
            let mock = Mock::given(method("POST"))
                .and(path("/models/gemini-2.5-flash:streamGenerateContent"))
                .and(query_param("alt", "sse"))
                .respond_with(template);
            let mock = if index + 1 < entries.len() {
                mock.up_to_n_times(1)
            } else {
                mock
            };
            mock.mount(&server).await;
        }
    } else {
        let response = case["status"].as_u64().map_or_else(
            || {
                ResponseTemplate::new(200).set_body_raw(
                    case["sse"].as_str().unwrap_or_default(),
                    "text/event-stream",
                )
            },
            |status| {
                ResponseTemplate::new(u16::try_from(status).unwrap_or(500)).set_body_raw(
                    case["body"].as_str().unwrap_or_default(),
                    "application/json",
                )
            },
        );
        Mock::given(method("POST"))
            .and(path("/models/gemini-2.5-flash:streamGenerateContent"))
            .and(query_param("alt", "sse"))
            .respond_with(response)
            .mount(&server)
            .await;
    }
    (server.uri(), count, Some(server), None)
}

fn compare_google_callbacks(name: &str, case: &Value, actual: &[Value], events: &Value) {
    let expected = case["responseCallbacks"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let started = events
        .as_array()
        .is_some_and(|arr| arr.first().is_some_and(|ev| ev["type"] == "start"));
    let parse_error =
        !started && engine_error_text(case["message"].get("errorMessage").unwrap_or(&Value::Null));
    if started {
        assert_eq!(
            actual.len(),
            expected.len() + 1,
            "{name}: expected pi callbacks plus ovo 200 callback\n  got:  {actual:?}\n  want: {expected:?}"
        );
        for (got, want) in actual[..expected.len()].iter().zip(expected.iter()) {
            assert_eq!(got, want, "{name}: SDK error callback");
        }
        let success = &actual[expected.len()];
        assert_eq!(success["status"], 200, "{name}: success callback status");
        assert_eq!(
            success["headers"]["content-type"], "text/event-stream",
            "{name}: success callback content-type"
        );
    } else if parse_error {
        assert!(
            expected.is_empty(),
            "{name}: pi SDK emits no callback on parse error"
        );
        let status = case["responses"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|entry| entry["status"].as_u64())
            .or_else(|| case["status"].as_u64())
            .unwrap_or(429);
        assert_eq!(
            actual,
            &[serde_json::json!({"status": status, "headers": {}})],
            "{name}: transport observation on conversion failure"
        );
    } else {
        assert_eq!(
            actual,
            expected.as_slice(),
            "{name}: responseCallbacks\n  got:  {actual:?}\n  want: {expected:?}"
        );
    }
}

/// Whether the case's expected `errorMessage` is a V8 engine parse error
/// (`engine-error-text` class): `serde_json` cannot reproduce V8's wording,
/// so for these the comparison masks the message text but requires a
/// non-empty message.
fn engine_error_text(expected: &Value) -> bool {
    let Some(text) = expected.as_str() else {
        return false;
    };
    text.contains("is not valid JSON")
        || text.contains("in JSON at position")
        || text.starts_with("Expected property name")
}

async fn replay_google_case(case: &Value, default_model: &Value, default_context: &Context) {
    let name = case["name"].as_str().unwrap_or("?");
    let (base_url, fetch_err_count, server, task) = serve_scripted(case).await;
    let mut model: Model =
        serde_json::from_value(default_model.clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = base_url;
    let api = GoogleGenerativeAiApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    let (options, response_callbacks, provider_events) = build_google_replay_options(case);
    let case_context = if let Some(value) = case.get("context") {
        serde_json::from_value(value.clone()).unwrap_or_else(|e| panic!("{name}: context: {e}"))
    } else {
        default_context.clone()
    };
    let mut google_options = ovo_ai::api::google_generative_ai::GoogleOptions::default();
    google_options.base = options;
    let mut stream = api.stream_with(&model, normalize_context(&case_context), google_options);
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(recorded(&event, stream.partial()));
    }
    let message = normalize_google_message(stream.result().await);
    let actual_requests = if let Some(mock_server) = server {
        mock_server
            .received_requests()
            .await
            .unwrap_or_default()
            .len()
    } else {
        fetch_err_count.load(std::sync::atomic::Ordering::SeqCst)
    };
    if let Some(handle) = task {
        handle.abort();
    }
    assert_eq!(
        actual_requests,
        case["requestCount"].as_u64().unwrap_or_default() as usize,
        "{name}: requestCount"
    );
    let events = scrub(&Value::Array(events));
    let captured_callbacks = response_callbacks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_google_replay_outputs(
        name,
        case,
        &events,
        &captured_callbacks,
        &provider_events,
        message,
    );
}

type CapturedValues = Arc<std::sync::Mutex<Vec<Value>>>;

fn build_google_replay_options(case: &Value) -> (StreamOptions, CapturedValues, CapturedValues) {
    let mut options = StreamOptions::default();
    options.api_key = Some(secrecy::SecretString::from(String::from(
        case["apiKey"].as_str().unwrap_or("google-test-key"),
    )));
    options.max_retries = case["maxRetries"]
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .or(Some(0));
    options.max_retry_delay_ms = case["maxRetryDelayMs"].as_f64();
    let signal = tokio_util::sync::CancellationToken::new();
    let abort_mode = case["abort"].as_str().map(str::to_owned);
    if abort_mode.as_deref() == Some("before") {
        signal.cancel();
    }
    let response_callbacks = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
    let cb_cap = Arc::clone(&response_callbacks);
    let cb_signal = signal.clone();
    options.on_response = Some(Arc::new(move |metadata, _model| {
        let cb_cap = Arc::clone(&cb_cap);
        let status = metadata.status;
        let entry = serde_json::json!({ "status": status, "headers": metadata.headers });
        let cb_signal = cb_signal.clone();
        let cb_abort = abort_mode.clone();
        Box::pin(async move {
            cb_cap
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(entry);
            if cb_abort.as_deref() == Some("on-response") && status >= 400 {
                cb_signal.cancel();
            }
        })
    }));
    options.signal = Some(signal);
    let provider_events = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
    let ev_cap = Arc::clone(&provider_events);
    options.on_provider_stream_event = Some(Arc::new(move |data, _model| {
        let ev_cap = Arc::clone(&ev_cap);
        let data = data.clone();
        Box::pin(async move {
            ev_cap
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(data);
        })
    }));
    (options, response_callbacks, provider_events)
}

fn normalize_google_message(result: ovo_ai::types::message::AssistantMessage) -> Value {
    let mut message: Value = ovo_ai::json::to_string(&Message::Assistant(Box::new(result)))
        .and_then(|text| ovo_ai::json::from_str(&text))
        .unwrap_or_else(|e| panic!("message: {e}"));
    if let Some(object) = message.as_object_mut() {
        object.shift_remove("timestamp");
        object.shift_remove("durationMs");
    }
    if let Some(Value::Array(diagnostics)) = message.get_mut("diagnostics") {
        for diagnostic in diagnostics {
            if let Some(object) = diagnostic.as_object_mut() {
                object.shift_remove("timestamp");
            }
        }
    }
    message
}

fn assert_google_replay_outputs(
    name: &str,
    case: &Value,
    events: &Value,
    captured_callbacks: &[Value],
    provider_events: &Arc<std::sync::Mutex<Vec<Value>>>,
    mut message: Value,
) {
    assert!(
        js_value_eq(events, &case["events"]),
        "{name}: events\n  got:  {events}\n  want: {}",
        case["events"]
    );
    compare_google_callbacks(name, case, captured_callbacks, events);
    let captured_events = scrub(&Value::Array(
        provider_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone(),
    ));
    assert!(
        js_value_eq(&captured_events, &case["providerEvents"]),
        "{name}: providerEvents\n  got:  {captured_events}\n  want: {}",
        case["providerEvents"]
    );
    let mut expected_message = case["message"].clone();
    if engine_error_text(expected_message.get("errorMessage").unwrap_or(&Value::Null)) {
        if let Some(object) = expected_message.as_object_mut() {
            object.insert("errorMessage".into(), Value::from("<engine-error-text>"));
        }
        if let Some(object) = message.as_object_mut() {
            let non_empty = object
                .get("errorMessage")
                .and_then(Value::as_str)
                .is_some_and(|text| !text.is_empty());
            assert!(non_empty, "{name}: expected a non-empty errorMessage");
            object.insert("errorMessage".into(), Value::from("<engine-error-text>"));
        }
    }
    if name.starts_with("connection-failure-") {
        let err = message["errorMessage"].as_str().unwrap_or_default();
        assert!(
            err.starts_with("fetch failed: ") && err.len() > "fetch failed: ".len(),
            "{name}: expected fetch failed with deepest cause, got: {err}"
        );
        if let Some(obj) = message.as_object_mut() {
            obj.insert("errorMessage".into(), Value::from("<connection-error>"));
        }
        if let Some(obj) = expected_message.as_object_mut() {
            obj.insert("errorMessage".into(), Value::from("<connection-error>"));
        }
    }
    let scrubbed = scrub(&message);
    assert!(
        js_value_eq(&scrubbed, &expected_message),
        "{name}: message\n  got:  {scrubbed}\n  want: {expected_message}"
    );
}

/// parity: AI-API-GOOGLE
#[tokio::test]
async fn google_stream_replays_upstream_events() {
    let vectors = vector("vectors/ai/google-stream.json");
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    let cases = vectors["cases"].as_array().cloned().unwrap_or_default();
    assert!(!cases.is_empty(), "no cases");
    for case in &cases {
        replay_google_case(case, &vectors["model"], &context).await;
    }
}

/// The registered upstream deviation: the tool-call id counter belongs to
/// the adapter instance, so two streams through one adapter do not both
/// mint `<name>_<ts>_1`.
#[tokio::test]
async fn tool_call_id_counter_is_per_adapter_instance() {
    let vectors = vector("vectors/ai/google-stream.json");
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    let case = vectors["cases"]
        .as_array()
        .and_then(|cases| {
            cases
                .iter()
                .find(|case| case["name"].as_str() == Some("tool-call-without-id"))
        })
        .unwrap_or_else(|| panic!("missing tool-call-without-id case"));
    let (_uri, _count, server, _task) = serve_scripted(case).await;
    let server = server.unwrap_or_else(|| panic!("expected mock server"));
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = server.uri();
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    let api = GoogleGenerativeAiApi::new(http);

    let mut ids = Vec::new();
    for _ in 0..2 {
        let mut google_options = ovo_ai::api::google_generative_ai::GoogleOptions::default();
        google_options.base.api_key =
            Some(secrecy::SecretString::from(String::from("google-test-key")));
        google_options.base.max_retries = Some(0);
        let mut stream = api.stream_with(&model, normalize_context(&context), google_options);
        while stream.next().await.is_some() {}
        let message = stream.result().await;
        let id = message
            .content
            .iter()
            .find_map(|block| match block {
                ovo_ai::types::content::AssistantContentBlock::ToolCall(call) => {
                    Some(call.id.clone())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("stream produced no tool call"));
        ids.push(id);
    }

    let counter = |id: &str| {
        id.rsplit('_')
            .next()
            .and_then(|part| part.parse::<u64>().ok())
            .unwrap_or_else(|| panic!("tool-call id has no counter: {id}"))
    };
    assert_eq!(
        counter(&ids[1]),
        counter(&ids[0]) + 1,
        "adapter-instance counter did not advance: {ids:?}"
    );
}

/// A provider-controlled error body can echo the request's credentials;
/// the stream error must not carry them onward.
#[tokio::test]
async fn provider_error_redacts_auth_credentials() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/models/gemini-2.5-flash:streamGenerateContent"))
        .and(query_param("alt", "sse"))
        .respond_with(
            ResponseTemplate::new(500)
                .set_body_string("echo google-secret-key and bearer-access-token")
                .insert_header("content-type", "text/plain"),
        )
        .mount(&server)
        .await;
    let vectors = vector("vectors/ai/google-stream.json");
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = server.uri();
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    let api = GoogleGenerativeAiApi::new(http);
    let mut google_options = ovo_ai::api::google_generative_ai::GoogleOptions::default();
    google_options.base.api_key = Some(secrecy::SecretString::from(String::from(
        "google-secret-key",
    )));
    google_options.base.max_retries = Some(0);
    google_options.base.headers = Some(serde_json::Map::from_iter([(
        String::from("authorization"),
        Value::from("Bearer bearer-access-token"),
    )]));
    let mut stream = api.stream_with(&model, normalize_context(&context), google_options);
    while stream.next().await.is_some() {}
    let message = stream.result().await;
    let error = message.error_message.unwrap_or_default();
    assert!(!error.is_empty(), "expected a stream error");
    assert!(!error.contains("google-secret-key"), "{error}");
    assert!(!error.contains("bearer-access-token"), "{error}");
}

fn thinking_mapping_model(model: &mut Model, base_url: String) {
    model.id = String::from("gemini-3-pro-preview");
    model.base_url = base_url;
    model.reasoning = true;
    model.thinking_level_map = serde_json::from_value(serde_json::json!({
        "off": null,
        "minimal": null,
        "low": null,
        "medium": null,
        "high": "unknown"
    }))
    .ok();
}

fn simple_high_options(api_key: &str) -> ovo_ai::options::SimpleStreamOptions {
    let mut options = ovo_ai::options::SimpleStreamOptions::default();
    options.reasoning = serde_json::from_value(serde_json::json!("high")).ok();
    options.base.api_key = Some(secrecy::SecretString::from(String::from(api_key)));
    options
}

/// An invalid `thinkingLevelMap` value is upstream's synchronous
/// `streamSimple` error. In the infallible Rust stream API it is the
/// in-band stream error, and crucially no request is dispatched.
#[tokio::test]
async fn invalid_thinking_mapping_fails_gemini_before_dispatch() {
    let server = MockServer::start().await;
    let vectors = vector("vectors/ai/google-stream.json");
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    thinking_mapping_model(&mut model, server.uri());
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    let api = GoogleGenerativeAiApi::new(http);
    let stream = api.stream_simple(
        &model,
        normalize_context(&context),
        simple_high_options("google-test-key"),
    );
    let message = stream.result().await;
    let error = message.error_message.unwrap_or_default();
    assert!(
        error.contains("Unsupported Google thinking level mapping"),
        "{error}"
    );
    let requests = server.received_requests().await.unwrap_or_default();
    assert!(requests.is_empty(), "dispatched despite the mapping error");
}

/// A response that never emits a record delimiter is bounded by the crate's
/// SSE event cap instead of buffering without limit.
#[tokio::test]
async fn delimiterless_sse_response_hits_the_event_cap() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_bytes(vec![b'x'; ovo_ai::http::sse::MAX_SSE_EVENT_BYTES + 4])
                .insert_header("content-type", "text/event-stream"),
        )
        .mount(&server)
        .await;
    let vectors = vector("vectors/ai/google-stream.json");
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = server.uri();
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    let api = GoogleGenerativeAiApi::new(http);
    let mut options = ovo_ai::api::google_generative_ai::GoogleOptions::default();
    options.base.api_key = Some(secrecy::SecretString::from(String::from("google-test-key")));
    options.base.max_retries = Some(0);
    let stream = api.stream_with(&model, normalize_context(&context), options);
    let message = stream.result().await;
    assert_eq!(
        message.error_message.as_deref(),
        Some(
            format!(
                "SSE event exceeded the {} byte limit",
                ovo_ai::http::sse::MAX_SSE_EVENT_BYTES
            )
            .as_str()
        )
    );
}

#[derive(Clone)]
struct DropFlag(Arc<std::sync::atomic::AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

async fn read_http_request(socket: &mut tokio::net::TcpStream) {
    use tokio::io::AsyncReadExt as _;
    let mut buf = Vec::new();
    let end = loop {
        let read = socket.read_buf(&mut buf).await.unwrap_or(0);
        if read == 0 {
            return;
        }
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let headers = String::from_utf8_lossy(&buf[..end]);
    let length: usize = headers
        .lines()
        .find_map(|line| {
            let (name, val) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| val.trim().parse().ok())?
        })
        .unwrap_or(0);
    while buf.len() < end + length {
        if socket.read_buf(&mut buf).await.unwrap_or(0) == 0 {
            break;
        }
    }
}

fn start_google_api(
    api: provider_retry::Api,
    url: &str,
    options: StreamOptions,
) -> ovo_ai::stream::AssistantStream {
    use ovo_ai::api::google_vertex::GoogleVertexApi;
    use ovo_ai::auth::env::MapEnv;
    use ovo_ai::auth::file_read::NoFileRead;
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    let (api_name, provider, chat): (_, _, Box<dyn ChatApi>) = match api {
        provider_retry::Api::Gemini => (
            "google-generative-ai",
            "google",
            Box::new(GoogleGenerativeAiApi::new(http)),
        ),
        provider_retry::Api::Vertex => (
            "google-vertex",
            "google-vertex",
            Box::new(GoogleVertexApi::new(
                http,
                Arc::new(MapEnv::new([])),
                Arc::new(NoFileRead),
            )),
        ),
        provider_retry::Api::Anthropic => unreachable!("google helper only"),
    };
    let model: Model = serde_json::from_value(serde_json::json!({
        "id": "gemini-2.5-flash",
        "name": "Flash",
        "api": api_name,
        "provider": provider,
        "baseUrl": url,
        "input": ["text", "image"],
        "cost": { "input": 0.3, "output": 2.5, "cacheRead": 0.03, "cacheWrite": 0 },
        "reasoning": true,
        "contextWindow": 1_000_000,
        "maxTokens": 65_536
    }))
    .unwrap_or_else(|e| panic!("model: {e}"));
    let context: Context = serde_json::from_value(serde_json::json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    chat.stream(&model, normalize_context(&context), options)
}

const GOOGLE_OK_SSE: &str = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}],\"role\":\"model\"},\"finishReason\":\"STOP\"}]}\r\n\r\n";

#[tokio::test]
async fn google_error_body_outcome_gates_retry() {
    for api in GOOGLE {
        google_ignores_headers_on_429(api).await;
        google_malformed_json_is_terminal(api).await;
        google_bom_recovery_matrix(api).await;
        google_body_read_failure_is_statusless(api).await;
        google_cap_confirmed_vs_overflow(api).await;
    }
}

async fn google_ignores_headers_on_429(api: provider_retry::Api) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(429)
                .insert_header("retry-after", "120")
                .insert_header("x-should-retry", "false")
                .set_body_raw(
                    r#"{"error":{"code":429,"message":"limit","status":"RESOURCE_EXHAUSTED"}}"#,
                    "application/json",
                ),
        )
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(GOOGLE_OK_SSE, "text/event-stream"))
        .mount(&server)
        .await;
    let callbacks = Arc::new(std::sync::Mutex::new(Vec::<(
        u16,
        serde_json::Map<String, Value>,
    )>::new()));
    let cb_cap = Arc::clone(&callbacks);
    let mut options = StreamOptions::default();
    options.api_key = Some("google-test-key".into());
    options.max_retries = Some(1);
    options.on_response = Some(Arc::new(move |meta, _| {
        cb_cap
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((meta.status, meta.headers.clone()));
        Box::pin(async {})
    }));
    let msg = start_google_api(api, &server.uri(), options).result().await;
    assert_eq!(
        msg.stop_reason,
        ovo_ai::types::content::StopReason::Stop,
        "google 429 should ignore retry headers and recover"
    );
    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        2,
        "google 429 should send 2 POSTs"
    );
    let cbs = callbacks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(cbs.len(), 2, "two callbacks on google recovery");
    assert_eq!(cbs[0].0, 429, "first google callback status");
    assert!(cbs[0].1.is_empty(), "google 429 callback headers are empty");
    assert_eq!(cbs[1].0, 200, "second google callback status");
    assert_eq!(
        cbs[1].1.get("content-type").and_then(Value::as_str),
        Some("text/event-stream"),
        "google 200 callback keeps real headers"
    );
}

async fn google_malformed_json_is_terminal(api: provider_retry::Api) {
    for ct_headers in [
        vec![("content-type", "application/json")],
        vec![
            ("content-type", "text/plain"),
            ("content-type", "application/json"),
        ],
    ] {
        let server = MockServer::start().await;
        let mut tpl = ResponseTemplate::new(429)
            .append_header("retry-after", "1")
            .set_body_bytes(b"not json".to_vec());
        for (k, v) in ct_headers {
            tpl = tpl.append_header(k, v);
        }
        Mock::given(method("POST"))
            .respond_with(tpl)
            .mount(&server)
            .await;
        let callbacks = Arc::new(std::sync::Mutex::new(Vec::new()));
        let cb_cap = Arc::clone(&callbacks);
        let mut options = StreamOptions::default();
        options.api_key = Some("google-test-key".into());
        options.max_retries = Some(1);
        options.on_response = Some(Arc::new(move |meta, _| {
            cb_cap
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push((meta.status, meta.headers.clone()));
            Box::pin(async {})
        }));
        let msg = start_google_api(api, &server.uri(), options).result().await;
        assert_eq!(
            msg.stop_reason,
            ovo_ai::types::content::StopReason::Error,
            "malformed google JSON must fail"
        );
        assert_eq!(
            server.received_requests().await.unwrap_or_default().len(),
            1,
            "malformed google JSON must send 1 POST"
        );
        let cbs = callbacks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(
            cbs,
            vec![(429, serde_json::Map::new())],
            "malformed google JSON publishes empty-header 429 observation"
        );
    }
}

async fn google_bom_recovery_matrix(api: provider_retry::Api) {
    for boms in 0..=3usize {
        let server = MockServer::start().await;
        let body = format!(
            "{}{}",
            "\u{FEFF}".repeat(boms),
            r#"{"error":{"code":429,"message":"limit","status":"RESOURCE_EXHAUSTED"}}"#
        );
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(429).set_body_raw(body, "application/json"))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(GOOGLE_OK_SSE, "text/event-stream"),
            )
            .mount(&server)
            .await;
        let mut options = StreamOptions::default();
        options.api_key = Some("google-test-key".into());
        options.max_retries = Some(1);
        let msg = start_google_api(api, &server.uri(), options).result().await;
        let reqs = server.received_requests().await.unwrap_or_default().len();
        if boms <= 2 {
            assert_eq!(reqs, 2, "boms={boms}");
            assert_eq!(
                msg.stop_reason,
                ovo_ai::types::content::StopReason::Stop,
                "boms={boms}"
            );
        } else {
            assert_eq!(reqs, 1, "boms=3");
            assert_eq!(
                msg.stop_reason,
                ovo_ai::types::content::StopReason::Error,
                "boms=3"
            );
        }
    }
}

async fn google_body_read_failure_is_statusless(api: provider_retry::Api) {
    use tokio::io::AsyncWriteExt as _;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind: {e}"));
    let url = format!(
        "http://{}",
        listener
            .local_addr()
            .unwrap_or_else(|e| panic!("addr: {e}"))
    );
    let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let req_cap = Arc::clone(&requests);
    let serve_task = tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            req_cap.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            read_http_request(&mut socket).await;
            socket
                .write_all(b"HTTP/1.1 429 Busy\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{")
                .await
                .ok();
            drop(socket);
        }
    });
    let callbacks = Arc::new(std::sync::Mutex::new(Vec::new()));
    let cb_cap = Arc::clone(&callbacks);
    let mut options = StreamOptions::default();
    options.api_key = Some("google-test-key".into());
    options.max_retries = Some(1);
    options.on_response = Some(Arc::new(move |meta, _| {
        cb_cap
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((meta.status, meta.headers.clone()));
        Box::pin(async {})
    }));
    let msg = start_google_api(api, &url, options).result().await;
    serve_task.abort();
    assert_eq!(
        msg.stop_reason,
        ovo_ai::types::content::StopReason::Error,
        "google body-read failure must fail"
    );
    assert_eq!(
        requests.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "google body-read failure must send 1 POST"
    );
    let cbs = callbacks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        cbs,
        vec![(429, serde_json::Map::new())],
        "google body-read failure publishes empty-header 429 observation"
    );
}

async fn google_cap_confirmed_vs_overflow(api: provider_retry::Api) {
    use ovo_ai::http::client::MAX_ERROR_BODY_BYTES as CAP;
    let valid_prefix = r#"{"error":{"code":429,"message":""#;
    let valid_suffix = r#"","status":"RESOURCE_EXHAUSTED"}}"#;
    let pad_len = CAP - valid_prefix.len() - valid_suffix.len();
    let exact_body = format!("{valid_prefix}{}{valid_suffix}", "a".repeat(pad_len));
    assert_eq!(exact_body.len(), CAP, "exact cap body length");
    for (body, expect_retry) in [
        (exact_body, true),
        (format!("{}{}", "b".repeat(CAP), "x"), false),
    ] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("x-transport", "secret")
                    .set_body_raw(body, "application/json"),
            )
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(GOOGLE_OK_SSE, "text/event-stream"),
            )
            .mount(&server)
            .await;
        let callbacks = Arc::new(std::sync::Mutex::new(Vec::new()));
        let cb_cap = Arc::clone(&callbacks);
        let mut options = StreamOptions::default();
        options.api_key = Some("google-test-key".into());
        options.max_retries = Some(1);
        options.on_response = Some(Arc::new(move |meta, _| {
            cb_cap
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push((meta.status, meta.headers.clone()));
            Box::pin(async {})
        }));
        let msg = start_google_api(api, &server.uri(), options).result().await;
        let reqs = server.received_requests().await.unwrap_or_default().len();
        let cbs = callbacks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if expect_retry {
            assert_eq!(reqs, 2, "exact cap body should retry");
            assert_eq!(
                msg.stop_reason,
                ovo_ai::types::content::StopReason::Stop,
                "exact cap body should recover"
            );
        } else {
            assert_eq!(reqs, 1, "overflow body must send 1 POST");
            assert_eq!(
                msg.stop_reason,
                ovo_ai::types::content::StopReason::Error,
                "overflow body must fail"
            );
            assert_eq!(
                cbs,
                vec![(429, serde_json::Map::new())],
                "overflow body publishes empty-header 429 observation"
            );
            assert!(
                msg.error_message
                    .as_deref()
                    .is_some_and(|m| m.contains("response body exceeded 65536 bytes")),
                "overflow diagnostic message"
            );
        }
    }
}

#[tokio::test]
async fn google_unconfirmed_error_body_never_spawns_a_retry() {
    for api in GOOGLE {
        google_held_body_waits_for_eof(api).await;
        google_unconfirmed_exact_cap_is_terminal(api).await;
    }
}

async fn google_held_body_waits_for_eof(api: provider_retry::Api) {
    use tokio::io::AsyncWriteExt as _;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind: {e}"));
    let url = format!(
        "http://{}",
        listener
            .local_addr()
            .unwrap_or_else(|e| panic!("addr: {e}"))
    );
    let sent_partial = Arc::new(tokio::sync::Notify::new());
    let release_eof = Arc::new(tokio::sync::Notify::new());
    let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (sp, re, req_cap) = (
        Arc::clone(&sent_partial),
        Arc::clone(&release_eof),
        Arc::clone(&requests),
    );
    let serve_task = tokio::spawn(async move {
        let (mut s1, _) = listener
            .accept()
            .await
            .unwrap_or_else(|e| panic!("accept 1: {e}"));
        req_cap.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        read_http_request(&mut s1).await;
        let body = r#"{"error":{"code":429,"message":"limit","status":"RESOURCE_EXHAUSTED"}}"#;
        s1.write_all(
            format!(
                "HTTP/1.1 429 Busy\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                &body[..10]
            )
            .as_bytes(),
        )
        .await
        .unwrap_or_else(|e| panic!("write partial: {e}"));
        s1.flush().await.unwrap_or_else(|e| panic!("flush: {e}"));
        sp.notify_one();
        re.notified().await;
        s1.write_all(&body.as_bytes()[10..])
            .await
            .unwrap_or_else(|e| panic!("write rest: {e}"));
        drop(s1);
        let (mut s2, _) = listener
            .accept()
            .await
            .unwrap_or_else(|e| panic!("accept 2: {e}"));
        req_cap.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        read_http_request(&mut s2).await;
        s2.write_all(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{GOOGLE_OK_SSE}",
                GOOGLE_OK_SSE.len()
            )
            .as_bytes(),
        )
        .await
        .unwrap_or_else(|e| panic!("write 200: {e}"));
    });
    let cb_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let cb_cap = Arc::clone(&cb_count);
    let mut options = StreamOptions::default();
    options.api_key = Some("google-test-key".into());
    options.max_retries = Some(1);
    options.on_response = Some(Arc::new(move |_, _| {
        cb_cap.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async {})
    }));
    let stream = start_google_api(api, &url, options);
    sent_partial.notified().await;
    tokio::task::yield_now().await;
    assert_eq!(
        cb_count.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "no callback before EOF"
    );
    assert_eq!(
        requests.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "no retry before EOF"
    );
    release_eof.notify_one();
    let msg = tokio::time::timeout(std::time::Duration::from_secs(5), stream.result())
        .await
        .unwrap_or_else(|e| panic!("recovery timed out: {e}"));
    serve_task.await.ok();
    assert_eq!(
        msg.stop_reason,
        ovo_ai::types::content::StopReason::Stop,
        "held body should recover after EOF"
    );
    assert_eq!(
        requests.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "held body should send 2 POSTs after EOF"
    );
}

async fn google_unconfirmed_exact_cap_is_terminal(api: provider_retry::Api) {
    use ovo_ai::http::client::MAX_ERROR_BODY_BYTES as CAP;
    use tokio::io::AsyncWriteExt as _;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind: {e}"));
    let url = format!(
        "http://{}",
        listener
            .local_addr()
            .unwrap_or_else(|e| panic!("addr: {e}"))
    );
    let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let req_cap = Arc::clone(&requests);
    let serve_task = tokio::spawn(async move {
        let (mut s, _) = listener
            .accept()
            .await
            .unwrap_or_else(|e| panic!("accept: {e}"));
        req_cap.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        read_http_request(&mut s).await;
        let body = "a".repeat(CAP);
        s.write_all(
            format!(
                "HTTP/1.1 429 Busy\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{CAP:x}\r\n{body}\r\n"
            )
            .as_bytes(),
        )
        .await
        .unwrap_or_else(|e| panic!("write: {e}"));
        std::future::pending::<()>().await;
    });
    let callbacks = Arc::new(std::sync::Mutex::new(Vec::new()));
    let cb_cap = Arc::clone(&callbacks);
    let mut options = StreamOptions::default();
    options.api_key = Some("google-test-key".into());
    options.max_retries = Some(1);
    options.on_response = Some(Arc::new(move |meta, _| {
        cb_cap
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((meta.status, meta.headers.clone()));
        Box::pin(async {})
    }));
    let msg = tokio::time::timeout(
        std::time::Duration::from_secs(4),
        start_google_api(api, &url, options).result(),
    )
    .await
    .unwrap_or_else(|e| panic!("unconfirmed cap timed out: {e}"));
    serve_task.abort();
    assert_eq!(
        requests.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "unconfirmed cap must send 1 POST"
    );
    assert_eq!(
        msg.stop_reason,
        ovo_ai::types::content::StopReason::Error,
        "unconfirmed cap must fail"
    );
    assert!(
        msg.error_message
            .as_deref()
            .is_some_and(|m| m.contains("<truncated>")),
        "unconfirmed cap diagnostic must mark truncation"
    );
    let cbs = callbacks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        cbs,
        vec![(429, serde_json::Map::new())],
        "unconfirmed cap publishes empty-header 429 observation"
    );
}

#[tokio::test]
async fn google_connection_failure_matches_pi() {
    for api in GOOGLE {
        // Accept-and-close loopback with max_retries = 1 -> exactly 1 POST, 0 callbacks.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap_or_else(|e| panic!("bind: {e}"));
        let url = format!(
            "http://{}",
            listener
                .local_addr()
                .unwrap_or_else(|e| panic!("addr: {e}"))
        );
        let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let req_cap = Arc::clone(&requests);
        let serve_task = tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                req_cap.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                drop(socket);
            }
        });
        let cb_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let cb_cap = Arc::clone(&cb_count);
        let mut options = StreamOptions::default();
        options.api_key = Some("google-test-key".into());
        options.max_retries = Some(1);
        options.on_response = Some(Arc::new(move |_, _| {
            cb_cap.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Box::pin(async {})
        }));
        let msg = start_google_api(api, &url, options).result().await;
        serve_task.abort();
        assert_eq!(
            requests.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "google connection failure must send 1 POST"
        );
        assert_eq!(
            cb_count.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "google connection failure invokes no callback"
        );
        assert_eq!(
            msg.stop_reason,
            ovo_ai::types::content::StopReason::Error,
            "google connection failure stops with error"
        );
        let err = msg.error_message.unwrap_or_default();
        assert!(
            err.starts_with("fetch failed: ") && err.len() > "fetch failed: ".len(),
            "{err}"
        );
    }
}

#[tokio::test]
async fn google_response_callback_cancellation_matches_pi() {
    for api in GOOGLE {
        google_cancel_on_error_callback(api).await;
        google_cancel_during_backoff(api).await;
        google_cancel_on_success_callback(api).await;
    }
}

async fn google_cancel_on_error_callback(api: provider_retry::Api) {
    for max_retries in [0u32, 1] {
        for pending in [false, true] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(429).set_body_raw(
                    r#"{"error":{"code":429,"message":"limit","status":"RESOURCE_EXHAUSTED"}}"#,
                    "application/json",
                ))
                .mount(&server)
                .await;
            let signal = tokio_util::sync::CancellationToken::new();
            let cb_signal = signal.clone();
            let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let drop_cap = Arc::clone(&dropped);
            let mut options = StreamOptions::default();
            options.api_key = Some("google-test-key".into());
            options.max_retries = Some(max_retries);
            options.signal = Some(signal);
            options.on_response = Some(Arc::new(move |_, _| {
                let s = cb_signal.clone();
                let guard = DropFlag(Arc::clone(&drop_cap));
                Box::pin(async move {
                    let _g = guard;
                    s.cancel();
                    if pending {
                        std::future::pending::<()>().await;
                    }
                })
            }));
            let msg = tokio::time::timeout(
                std::time::Duration::from_secs(3),
                start_google_api(api, &server.uri(), options).result(),
            )
            .await
            .unwrap_or_else(|e| panic!("error callback cancellation stalled: {e}"));
            assert_eq!(
                msg.stop_reason,
                ovo_ai::types::content::StopReason::Aborted,
                "error callback cancel stop reason"
            );
            assert_eq!(
                msg.error_message.as_deref(),
                Some("Request aborted"),
                "error callback cancel message"
            );
            assert_eq!(
                server.received_requests().await.unwrap_or_default().len(),
                1,
                "error callback cancel sends 1 POST"
            );
            assert!(
                dropped.load(std::sync::atomic::Ordering::SeqCst),
                "error callback future must be dropped"
            );
        }
    }
}

async fn google_cancel_during_backoff(api: provider_retry::Api) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(429).set_body_raw(
            r#"{"error":{"code":429,"message":"limit","status":"RESOURCE_EXHAUSTED"}}"#,
            "application/json",
        ))
        .mount(&server)
        .await;
    let signal = tokio_util::sync::CancellationToken::new();
    let saw_429 = Arc::new(tokio::sync::Notify::new());
    let notify_cap = Arc::clone(&saw_429);
    let statuses = Arc::new(std::sync::Mutex::new(Vec::<u16>::new()));
    let st_cap = Arc::clone(&statuses);
    let mut options = StreamOptions::default();
    options.api_key = Some("google-test-key".into());
    options.max_retries = Some(1);
    options.signal = Some(signal.clone());
    options.on_response = Some(Arc::new(move |meta, _| {
        st_cap
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(meta.status);
        notify_cap.notify_one();
        Box::pin(async {})
    }));
    let mut stream = start_google_api(api, &server.uri(), options);
    saw_429.notified().await;
    signal.cancel();
    let mut events = Vec::new();
    while let Some(ev) = tokio::time::timeout(std::time::Duration::from_secs(3), stream.next())
        .await
        .unwrap_or_else(|e| panic!("backoff cancellation stalled: {e}"))
    {
        events.push(ev);
    }
    let msg = stream.result().await;
    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        1,
        "backoff cancel sends 1 POST"
    );
    assert_eq!(
        *statuses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        vec![429],
        "backoff cancel callback statuses"
    );
    assert_eq!(
        msg.stop_reason,
        ovo_ai::types::content::StopReason::Aborted,
        "backoff cancel stop reason"
    );
    assert_eq!(
        msg.error_message.as_deref(),
        Some("Request aborted"),
        "backoff cancel message"
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, AssistantMessageEvent::Done { .. }))
            .count(),
        0,
        "backoff cancel zero done events"
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, AssistantMessageEvent::Error { .. }))
            .count(),
        1,
        "backoff cancel one error event"
    );
}

fn assert_google_success_callback_abort(
    pending: bool,
    events: &[AssistantMessageEvent],
    msg: &ovo_ai::types::message::AssistantMessage,
    statuses: &[u16],
    dropped: bool,
) {
    assert_eq!(statuses, &[429, 200], "callback statuses");
    assert!(dropped, "callback future must be dropped");
    assert_eq!(
        msg.stop_reason,
        ovo_ai::types::content::StopReason::Aborted,
        "aborted stop reason"
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, AssistantMessageEvent::Done { .. }))
            .count(),
        0,
        "zero done events"
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, AssistantMessageEvent::Error { .. }))
            .count(),
        1,
        "one error event"
    );
    if pending {
        assert_eq!(
            msg.error_message.as_deref(),
            Some("Request aborted"),
            "pending abort message"
        );
        assert_eq!(events.len(), 1, "only aborted terminal event");
    } else {
        assert_eq!(
            msg.error_message.as_deref(),
            Some("Request was aborted"),
            "ready abort message"
        );
        assert!(
            matches!(events.first(), Some(AssistantMessageEvent::Start)),
            "ready callback starts before abort"
        );
    }
}

async fn google_cancel_on_success_callback(api: provider_retry::Api) {
    for pending in [false, true] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(429).set_body_raw(
                r#"{"error":{"code":429,"message":"limit","status":"RESOURCE_EXHAUSTED"}}"#,
                "application/json",
            ))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(GOOGLE_OK_SSE, "text/event-stream"),
            )
            .mount(&server)
            .await;
        let signal = tokio_util::sync::CancellationToken::new();
        let cb_signal = signal.clone();
        let statuses = Arc::new(std::sync::Mutex::new(Vec::<u16>::new()));
        let st_cap = Arc::clone(&statuses);
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let drop_cap = Arc::clone(&dropped);
        let mut options = StreamOptions::default();
        options.api_key = Some("google-test-key".into());
        options.max_retries = Some(1);
        options.signal = Some(signal);
        options.on_response = Some(Arc::new(move |meta, _| {
            st_cap
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(meta.status);
            let s = cb_signal.clone();
            let status = meta.status;
            let guard = DropFlag(Arc::clone(&drop_cap));
            Box::pin(async move {
                let _g = guard;
                if status == 200 {
                    s.cancel();
                    if pending {
                        std::future::pending::<()>().await;
                    }
                }
            })
        }));
        let mut stream = start_google_api(api, &server.uri(), options);
        let mut events = Vec::new();
        while let Some(ev) = tokio::time::timeout(std::time::Duration::from_secs(3), stream.next())
            .await
            .unwrap_or_else(|e| panic!("success callback cancellation stalled: {e}"))
        {
            events.push(ev);
        }
        let msg = stream.result().await;
        assert_eq!(
            server.received_requests().await.unwrap_or_default().len(),
            2,
            "two requests"
        );
        let seen = statuses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_google_success_callback_abort(
            pending,
            &events,
            &msg,
            &seen,
            dropped.load(std::sync::atomic::Ordering::SeqCst),
        );
    }
}

#[tokio::test]
async fn google_provider_event_hook_cancellation_is_bounded() {
    let ok_sse = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}],\"role\":\"model\"},\"finishReason\":\"STOP\"}]}\r\n\r\n";
    for api in GOOGLE {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(ok_sse, "text/event-stream"))
            .mount(&server)
            .await;
        let signal = tokio_util::sync::CancellationToken::new();
        let hook_signal = signal.clone();
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let drop_cap = Arc::clone(&dropped);
        let mut options = StreamOptions::default();
        options.api_key = Some("google-test-key".into());
        options.max_retries = Some(0);
        options.signal = Some(signal);
        options.on_provider_stream_event = Some(Arc::new(move |_, _| {
            let s = hook_signal.clone();
            let guard = DropFlag(Arc::clone(&drop_cap));
            Box::pin(async move {
                let _g = guard;
                s.cancel();
                std::future::pending::<()>().await;
            })
        }));
        let mut stream = start_google_api(api, &server.uri(), options);
        let mut events = Vec::new();
        while let Some(ev) = tokio::time::timeout(std::time::Duration::from_secs(3), stream.next())
            .await
            .unwrap_or_else(|e| panic!("provider event hook cancellation stalled: {e}"))
        {
            events.push(ev);
        }
        let msg = stream.result().await;
        assert!(
            dropped.load(std::sync::atomic::Ordering::SeqCst),
            "provider event hook future must be dropped"
        );
        assert_eq!(
            msg.stop_reason,
            ovo_ai::types::content::StopReason::Aborted,
            "provider event hook cancel stop reason"
        );
        assert_eq!(
            msg.error_message.as_deref(),
            Some("Request was aborted"),
            "provider event hook cancel message"
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, AssistantMessageEvent::Done { .. }))
                .count(),
            0,
            "provider event hook cancel zero done events"
        );
    }
}
