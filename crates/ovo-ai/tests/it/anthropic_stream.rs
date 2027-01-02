//! Replays the anthropic-messages response vectors: each scripted SSE body
//! (or error response) is served by a local server and streamed through
//! `AnthropicMessagesApi`; events and the final message must equal what the
//! published adapter produced.

use std::sync::Arc;

use futures::StreamExt;
use ovo_ai::api::anthropic_messages::AnthropicMessagesApi;
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::StreamOptions;
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::Message;
use ovo_ai::types::model::Model;
use ovo_testkit::support::{js_value_eq, vector};
use serde_json::Value;
use wiremock::matchers::{method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::provider_retry::{self, Api::Anthropic, Reply, exchange, marker};
use super::support::recorded;

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key() {
    provider_retry::http_error(Anthropic).await;
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_in_stream() {
    provider_retry::stream_metadata(Anthropic).await;
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_in_sse_error() {
    provider_retry::stream_error(Anthropic).await;
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_after_disconnect() {
    provider_retry::cuts(Anthropic, true).await;
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_complete_boundary() {
    provider_retry::boundary(Anthropic).await;
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_at_cut() {
    provider_retry::cuts(Anthropic, false).await;
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_at_sse_eof() {
    let prefix = marker();
    let key = format!("{prefix}Z+\"tail");
    for cut in ["", "Z%2", "Z+\\", r"\u005", r"\\u005"] {
        for ending in ["", "\n"] {
            let body = format!("event: error\ndata: overloaded {prefix}{cut}{ending}");
            let (message, _) = exchange(Anthropic, &key, Reply::sse(&body), &[&prefix]).await;
            assert!(ovo_ai::retry::is_retryable_assistant_error(&message));
        }
    }
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_preserves_clean_eof() {
    let key = marker();
    for ending in ["", "\n", "\n\n"] {
        let body = format!("event: error\ndata: overloaded{ending}");
        let (message, _) = exchange(Anthropic, &key, Reply::sse(&body), &[&key]).await;
        assert!(ovo_ai::retry::is_retryable_assistant_error(&message));
        assert_eq!(message.error_message.as_deref(), Some("overloaded"));
    }
    let body = "event: message_start\ndata: broken";
    let (message, _) = exchange(Anthropic, &key, Reply::sse(body), &[&key]).await;
    let diagnostic = message.error_message.expect("diagnostic");
    assert!(diagnostic.starts_with("Could not parse Anthropic SSE event message_start: "));
    assert!(diagnostic.ends_with(r"; data=broken; raw=event: message_start\ndata: broken"));
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_at_malformed_sse_eof() {
    let prefix = marker();
    let key = format!("{prefix}Ztail");
    for cut in ["", r"\u00", "Zta"] {
        let body = format!("event: message_start\ndata: {{\"id\":\"{prefix}{cut}");
        let (message, _) = exchange(Anthropic, &key, Reply::sse(&body), &[&prefix]).await;
        let diagnostic = message.error_message.expect("diagnostic");
        assert!(diagnostic.contains("; data="));
        assert!(diagnostic.contains("; raw="));
    }
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_in_header_names() {
    provider_retry::header_names(Anthropic).await;
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_in_fetch_bytes() {
    provider_retry::fetch_bytes(Anthropic).await;
}

async fn serve_scripted(
    case: &Value,
    expected_path: &str,
    query: Option<(&str, &str)>,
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
            .iter()
            .all(|entry| entry.get("fetchError").is_some())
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
            let mut mock = Mock::given(method("POST")).and(path(expected_path));
            if let Some((k, v)) = query {
                mock = mock.and(query_param(k, v));
            }
            let mock = mock.respond_with(template);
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
        let mut mock = Mock::given(method("POST")).and(path(expected_path));
        if let Some((k, v)) = query {
            mock = mock.and(query_param(k, v));
        }
        mock.respond_with(response).mount(&server).await;
    }
    (server.uri(), count, Some(server), None)
}

fn normalize_callback_headers(actual: &Value, expected: &Value) -> Value {
    let (Some(actual_obj), Some(expected_obj)) = (actual.as_object(), expected.as_object()) else {
        return actual.clone();
    };
    let mut filtered = serde_json::Map::new();
    for (key, val) in actual_obj {
        if matches!(key.as_str(), "content-length" | "date") && !expected_obj.contains_key(key) {
            continue;
        }
        filtered.insert(key.clone(), val.clone());
    }
    Value::Object(filtered)
}

fn compare_anthropic_callbacks(name: &str, actual: &[Value], expected: &Value) {
    let expected_arr = expected.as_array().cloned().unwrap_or_default();
    assert_eq!(
        actual.len(),
        expected_arr.len(),
        "{name}: responseCallbacks len\n  got:  {actual:?}\n  want: {expected_arr:?}"
    );
    for (got, want) in actual.iter().zip(expected_arr.iter()) {
        assert_eq!(got["status"], want["status"], "{name}: callback status");
        let got_headers = normalize_callback_headers(&got["headers"], &want["headers"]);
        assert!(
            js_value_eq(&got_headers, &want["headers"]),
            "{name}: callback headers\n  got:  {got_headers}\n  want: {}",
            want["headers"]
        );
        let got_keys: Vec<_> = got_headers
            .as_object()
            .into_iter()
            .flat_map(serde_json::Map::keys)
            .collect();
        let want_keys: Vec<_> = want["headers"]
            .as_object()
            .into_iter()
            .flat_map(serde_json::Map::keys)
            .collect();
        assert_eq!(got_keys, want_keys, "{name}: callback header key order");
    }
}

fn strict_fixture() -> (Model, Context) {
    let vectors = vector("vectors/ai/anthropic-request.json");
    let case = vectors["cases"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|case| case["name"] == "strict-tools-prefer")
        .unwrap_or_else(|| panic!("strict tools"));
    let context: Context =
        serde_json::from_value(case["context"].clone()).unwrap_or_else(|e| panic!("context: {e}"));
    let model: Model =
        serde_json::from_value(case["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    (model, context)
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_in_strict_fallback() {
    use ovo_ai::provider::ChatApi as _;
    let (mut model, context) = strict_fixture();
    let server = MockServer::start().await;
    model.base_url = server.uri();
    let key = marker();
    let phrase = "Too many strict tools (";
    let rejection = serde_json::json!({"error":{"type":"invalid_request_error","message":format!("{phrase}21) {key}")}});
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_json(rejection))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    let event =
        serde_json::json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"note":key});
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string(format!("event: message_delta\ndata: {event}\n\n")),
        )
        .expect(1)
        .mount(&server)
        .await;
    let mut options = StreamOptions::default();
    options.api_key = Some("replaced".into());
    options.headers = Some(
        [
            ("x-api-key".into(), Value::from(key.clone())),
            ("cookie".into(), Value::from("token=400")),
            (
                "authorization".into(),
                Value::from(format!("Bearer {phrase}")),
            ),
        ]
        .into_iter()
        .collect(),
    );
    let forbidden = key.clone();
    options.on_provider_stream_event = Some(Arc::new(move |published, _| {
        assert!(!published.to_string().contains(&forbidden));
        Box::pin(async {})
    }));
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let stream = api.stream(&model, normalize_context(&context), options);
    let result = provider_retry::private_result(stream, &[&key, phrase]).await;
    assert_eq!(result.stop_reason, ovo_ai::types::content::StopReason::Stop);
    let diagnostics = result.diagnostics.expect("fallback");
    assert_eq!(diagnostics.len(), 1);
    assert!(
        diagnostics[0]
            .error
            .as_ref()
            .expect("rejection")
            .message
            .starts_with("400 {")
    );
    assert_eq!(server.received_requests().await.expect("requests").len(), 2);
}

#[tokio::test]
async fn strict_fallback_and_stream_failure_hide_the_effective_key() {
    let (mut model, context) = strict_fixture();
    let marker = format!("O{}", marker());
    let escaped = marker.replacen('O', r"\u004f", 1);
    for (key, echo, expected) in [
        (marker.as_str(), marker.as_str(), "<redacted>"),
        (marker.as_str(), escaped.as_str(), "<redacted>"),
        ("type", "clean", "clean"),
    ] {
        let server = MockServer::start().await;
        model.base_url = server.uri();
        let mut options = ovo_ai::api::anthropic_messages::AnthropicOptions::default();
        options.base.api_key = Some(secrecy::SecretString::from("replaced"));
        options.base.headers =
            Some(std::iter::once(("x-api-key".to_owned(), Value::from(key))).collect());
        let rejection = format!(
            r#"{{"error":{{"type":"invalid_request_error","message":"Too many strict tools (21) {echo}"}}}}"#
        );
        Mock::given(method("POST"))
            .and(wiremock::matchers::header("x-api-key", key))
            .respond_with(ResponseTemplate::new(400).set_body_raw(rejection, "application/json"))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(wiremock::matchers::header("x-api-key", key))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string(format!("event: error\ndata: denied {key}\n\n")),
            )
            .expect(1)
            .mount(&server)
            .await;
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
        let mut stream = api.stream_with(&model, normalize_context(&context), options);
        while let Some(event) = stream.next().await {
            let partial = stream.partial();
            assert!(!format!("{event:?} {partial:?}").contains(key));
            let encoded = ovo_ai::json::to_string(partial).expect("partial");
            // `type` is also the diagnostic's serialized discriminator.
            assert!(!encoded.contains(&marker));
            assert!(!encoded.contains(&format!("denied {key}")));
        }
        let result = stream.result().await;
        assert_eq!(server.received_requests().await.expect("requests").len(), 2);
        assert_eq!(result.error_message.as_deref(), Some("denied <redacted>"));
        let diagnostics = result.diagnostics.expect("fallback");
        assert_eq!(diagnostics.len(), 1);
        let diagnostic = &diagnostics[0];
        assert_eq!(diagnostic.kind, "anthropic_strict_tools_fallback");
        assert!(
            diagnostic
                .error
                .as_ref()
                .expect("rejection")
                .message
                .contains(&format!("Too many strict tools (21) {expected}"))
        );
    }
}

async fn replay_anthropic_case(case: &Value, default_model: &Value, default_context: &Context) {
    let name = case["name"].as_str().unwrap_or("?");
    let (base_url, fetch_err_count, server, task) =
        serve_scripted(case, "/v1/messages", Some(("beta", "true"))).await;
    let mut model: Model =
        serde_json::from_value(default_model.clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = base_url;
    if let Some(provider) = case.get("provider") {
        model.provider = serde_json::from_value(provider.clone())
            .unwrap_or_else(|e| panic!("{name}: provider: {e}"));
    }
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    let api = match case["settings"]["claudeCodeToolNames"].as_bool() {
        Some(flag) => {
            let mut settings =
                ovo_ai::api::anthropic_messages::AnthropicMessagesSettings::default();
            settings.claude_code_tool_names = Some(flag);
            AnthropicMessagesApi::with_settings(http, settings)
        }
        None => AnthropicMessagesApi::new(http),
    };
    let (options, response_callbacks, provider_events) = build_anthropic_replay_options(case);
    let case_context = if let Some(value) = case.get("context") {
        serde_json::from_value(value.clone()).unwrap_or_else(|e| panic!("{name}: context: {e}"))
    } else {
        default_context.clone()
    };
    let mut anthropic_options = ovo_ai::api::anthropic_messages::AnthropicOptions::default();
    anthropic_options.base = options;
    anthropic_options.claude_code_tool_names = case["claudeCodeToolNames"].as_bool();
    let mut stream = api.stream_with(&model, normalize_context(&case_context), anthropic_options);
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(recorded(&event, stream.partial()));
    }
    let message = normalize_replayed_message(stream.result().await);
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
    let captured_callbacks = response_callbacks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    compare_anthropic_callbacks(name, &captured_callbacks, &case["responseCallbacks"]);
    assert_anthropic_replay_outputs(name, case, &Value::Array(events), &provider_events, message);
}

type CapturedValues = Arc<std::sync::Mutex<Vec<Value>>>;

fn build_anthropic_replay_options(case: &Value) -> (StreamOptions, CapturedValues, CapturedValues) {
    let mut options = StreamOptions::default();
    options.api_key = Some(secrecy::SecretString::from(String::from(
        case["apiKey"].as_str().unwrap_or("sk-ant-api03-test"),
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
            if (cb_abort.as_deref() == Some("on-response") && status >= 400)
                || (cb_abort.as_deref() == Some("on-success") && (200..300).contains(&status))
            {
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

fn normalize_replayed_message(result: ovo_ai::types::message::AssistantMessage) -> Value {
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

fn assert_anthropic_replay_outputs(
    name: &str,
    case: &Value,
    events: &Value,
    provider_events: &Arc<std::sync::Mutex<Vec<Value>>>,
    mut message: Value,
) {
    assert!(
        js_value_eq(events, &case["events"]),
        "{name}: events\n  got:  {events}\n  want: {}",
        case["events"]
    );
    let captured_events = Value::Array(
        provider_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone(),
    );
    assert!(
        js_value_eq(&captured_events, &case["providerEvents"]),
        "{name}: providerEvents\n  got:  {captured_events}\n  want: {}",
        case["providerEvents"]
    );
    let mut expected_message = case["message"].clone();
    if name.starts_with("connection-failure-") {
        let err = message["errorMessage"].as_str().unwrap_or_default();
        assert!(
            err.starts_with("Connection error.: ") && err.len() > "Connection error.: ".len(),
            "{name}: expected Connection error. with deepest cause, got: {err}"
        );
        if let Some(obj) = message.as_object_mut() {
            obj.insert("errorMessage".into(), Value::from("<connection-error>"));
        }
        if let Some(obj) = expected_message.as_object_mut() {
            obj.insert("errorMessage".into(), Value::from("<connection-error>"));
        }
    }
    assert!(
        js_value_eq(&message, &expected_message),
        "{name}: message\n  got:  {message}\n  want: {expected_message}"
    );
}

/// parity: AI-API-ANTHROPIC
#[tokio::test]
async fn anthropic_stream_replays_upstream_events() {
    let vectors = vector("vectors/ai/anthropic-stream.json");
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    let cases = vectors["cases"].as_array().cloned().unwrap_or_default();
    assert!(!cases.is_empty(), "no cases");
    for case in &cases {
        replay_anthropic_case(case, &vectors["model"], &context).await;
    }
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

fn anthropic_model(base_url: &str) -> Model {
    serde_json::from_value(serde_json::json!({
        "id": "claude-test",
        "name": "Claude Test",
        "api": "anthropic-messages",
        "provider": "anthropic",
        "baseUrl": base_url,
        "reasoning": true,
        "input": ["text", "image"],
        "cost": { "input": 3, "output": 15, "cacheRead": 0.3, "cacheWrite": 3.75 },
        "contextWindow": 200_000,
        "maxTokens": 8192
    }))
    .unwrap_or_else(|e| panic!("model: {e}"))
}

fn simple_context() -> Context {
    serde_json::from_value(serde_json::json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"))
}

const ANTHROPIC_OK_SSE: &str = concat!(
    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"claude-test\",\"usage\":{}}}\n\n",
    "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
);

#[tokio::test]
async fn anthropic_error_body_outcome_gates_retry() {
    anthropic_malformed_json_retries().await;
    anthropic_body_read_failure_retries().await;
    anthropic_held_body_waits_for_eof().await;
    anthropic_exact_cap_confirmed_retries().await;
    anthropic_cap_limits_are_terminal().await;
    anthropic_cap_expired_strict_tool_no_downgrade().await;
}

async fn anthropic_malformed_json_retries() {
    use ovo_ai::provider::ChatApi as _;
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(429)
                .insert_header("retry-after-ms", "1")
                .set_body_raw("not json", "application/json"),
        )
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(ANTHROPIC_OK_SSE, "text/event-stream"),
        )
        .mount(&server)
        .await;
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let mut opts = StreamOptions::default();
    opts.api_key = Some("sk-ant-api03-test".into());
    opts.max_retries = Some(1);
    let msg = api
        .stream(
            &anthropic_model(&server.uri()),
            normalize_context(&simple_context()),
            opts,
        )
        .result()
        .await;
    assert_eq!(
        msg.stop_reason,
        ovo_ai::types::content::StopReason::Stop,
        "malformed JSON 429 should recover"
    );
    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        2,
        "malformed JSON 429 should send 2 POSTs"
    );
}

async fn anthropic_body_read_failure_retries() {
    use ovo_ai::provider::ChatApi as _;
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
        let (mut s1, _) = listener
            .accept()
            .await
            .unwrap_or_else(|e| panic!("accept 1: {e}"));
        req_cap.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        read_http_request(&mut s1).await;
        s1.write_all(
            b"HTTP/1.1 429 Busy\r\nContent-Type: application/json\r\nRetry-After-Ms: 1\r\nContent-Length: 100\r\n\r\n{",
        )
        .await
        .unwrap_or_else(|e| panic!("write partial: {e}"));
        drop(s1);
        let (mut s2, _) = listener
            .accept()
            .await
            .unwrap_or_else(|e| panic!("accept 2: {e}"));
        req_cap.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        read_http_request(&mut s2).await;
        s2.write_all(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{ANTHROPIC_OK_SSE}",
                ANTHROPIC_OK_SSE.len()
            )
            .as_bytes(),
        )
        .await
        .unwrap_or_else(|e| panic!("write 200: {e}"));
    });
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let mut opts = StreamOptions::default();
    opts.api_key = Some("sk-ant-api03-test".into());
    opts.max_retries = Some(1);
    let msg = api
        .stream(
            &anthropic_model(&url),
            normalize_context(&simple_context()),
            opts,
        )
        .result()
        .await;
    serve_task.await.ok();
    assert_eq!(
        msg.stop_reason,
        ovo_ai::types::content::StopReason::Stop,
        "body-read failure should recover"
    );
    assert_eq!(
        requests.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "body-read failure should send 2 POSTs"
    );
}

async fn anthropic_held_body_waits_for_eof() {
    use ovo_ai::provider::ChatApi as _;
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
        let body = r#"{"message":"wait"}"#;
        s1.write_all(
            format!(
                "HTTP/1.1 429 Busy\r\nContent-Type: application/json\r\nRetry-After-Ms: 1\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                &body[..5]
            )
            .as_bytes(),
        )
        .await
        .unwrap_or_else(|e| panic!("partial: {e}"));
        s1.flush().await.unwrap_or_else(|e| panic!("flush: {e}"));
        sp.notify_one();
        re.notified().await;
        s1.write_all(&body.as_bytes()[5..])
            .await
            .unwrap_or_else(|e| panic!("rest: {e}"));
        drop(s1);
        let (mut s2, _) = listener
            .accept()
            .await
            .unwrap_or_else(|e| panic!("accept 2: {e}"));
        req_cap.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        read_http_request(&mut s2).await;
        s2.write_all(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{ANTHROPIC_OK_SSE}",
                ANTHROPIC_OK_SSE.len()
            )
            .as_bytes(),
        )
        .await
        .unwrap_or_else(|e| panic!("200: {e}"));
    });
    let cb_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let cb_cap = Arc::clone(&cb_count);
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let mut opts = StreamOptions::default();
    opts.api_key = Some("sk-ant-api03-test".into());
    opts.max_retries = Some(1);
    opts.on_response = Some(Arc::new(move |_, _| {
        cb_cap.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async {})
    }));
    let stream = api.stream(
        &anthropic_model(&url),
        normalize_context(&simple_context()),
        opts,
    );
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

async fn anthropic_exact_cap_confirmed_retries() {
    use ovo_ai::http::client::MAX_ERROR_BODY_BYTES as CAP;
    use ovo_ai::provider::ChatApi as _;
    let valid_prefix = r#"{"message":""#;
    let valid_suffix = r#""}"#;
    let exact_body = format!(
        "{valid_prefix}{}{valid_suffix}",
        "a".repeat(CAP - valid_prefix.len() - valid_suffix.len())
    );
    assert_eq!(exact_body.len(), CAP, "exact cap body length");
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(429)
                .insert_header("retry-after-ms", "1")
                .insert_header("x-fetch-check", "kept")
                .set_body_raw(exact_body, "application/json"),
        )
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(ANTHROPIC_OK_SSE, "text/event-stream"),
        )
        .mount(&server)
        .await;
    let callbacks = Arc::new(std::sync::Mutex::new(Vec::<(
        u16,
        serde_json::Map<String, Value>,
    )>::new()));
    let cb_cap = Arc::clone(&callbacks);
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let mut opts = StreamOptions::default();
    opts.api_key = Some("sk-ant-api03-test".into());
    opts.max_retries = Some(1);
    opts.on_response = Some(Arc::new(move |meta, _| {
        cb_cap
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((meta.status, meta.headers.clone()));
        Box::pin(async {})
    }));
    let msg = api
        .stream(
            &anthropic_model(&server.uri()),
            normalize_context(&simple_context()),
            opts,
        )
        .result()
        .await;
    assert_eq!(
        msg.stop_reason,
        ovo_ai::types::content::StopReason::Stop,
        "exact cap body should recover"
    );
    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        2,
        "exact cap body should send 2 POSTs"
    );
    let cbs = callbacks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(cbs.len(), 2, "two callbacks on exact cap recovery");
    assert_eq!(cbs[0].0, 429, "first callback status");
    assert_eq!(
        cbs[0].1.get("x-fetch-check").and_then(Value::as_str),
        Some("kept"),
        "error callback keeps Fetch header"
    );
    assert_eq!(cbs[1].0, 200, "second callback status");
}

async fn anthropic_cap_limits_are_terminal() {
    use ovo_ai::http::client::MAX_ERROR_BODY_BYTES as CAP;
    use ovo_ai::provider::ChatApi as _;
    use tokio::io::AsyncWriteExt as _;
    for (chunked_hold, body) in [(false, "x".repeat(CAP + 1)), (true, "x".repeat(CAP))] {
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
            if chunked_hold {
                s.write_all(
                    format!(
                        "HTTP/1.1 429 Busy\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{CAP:x}\r\n{body}\r\n"
                    )
                    .as_bytes(),
                )
                .await
                .unwrap_or_else(|e| panic!("write: {e}"));
                std::future::pending::<()>().await;
            } else {
                s.write_all(
                    format!(
                        "HTTP/1.1 429 Busy\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap_or_else(|e| panic!("write: {e}"));
            }
        });
        let callbacks = Arc::new(std::sync::Mutex::new(Vec::new()));
        let cb_cap = Arc::clone(&callbacks);
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
        let mut opts = StreamOptions::default();
        opts.api_key = Some("sk-ant-api03-test".into());
        opts.max_retries = Some(1);
        opts.on_response = Some(Arc::new(move |meta, _| {
            cb_cap
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push((meta.status, meta.headers.clone()));
            Box::pin(async {})
        }));
        let msg = tokio::time::timeout(
            std::time::Duration::from_secs(4),
            api.stream(
                &anthropic_model(&url),
                normalize_context(&simple_context()),
                opts,
            )
            .result(),
        )
        .await
        .unwrap_or_else(|e| panic!("cap case timed out: {e}"));
        serve_task.abort();
        assert_eq!(
            requests.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "cap limit must send 1 POST"
        );
        assert_eq!(
            msg.stop_reason,
            ovo_ai::types::content::StopReason::Error,
            "cap limit must fail"
        );
        let cbs = callbacks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(
            cbs,
            vec![(429, serde_json::Map::new())],
            "cap limit publishes empty-header 429 observation"
        );
    }
}

async fn anthropic_cap_expired_strict_tool_no_downgrade() {
    use ovo_ai::provider::ChatApi as _;
    let (mut model, context) = strict_fixture();
    let server = MockServer::start().await;
    model.base_url = server.uri();
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(400)
                .insert_header("x-should-retry", "true")
                .insert_header("retry-after", "120")
                .set_body_json(serde_json::json!({
                    "error": {
                        "type": "invalid_request_error",
                        "message": "Too many strict tools (21)"
                    }
                })),
        )
        .mount(&server)
        .await;
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let mut opts = StreamOptions::default();
    opts.api_key = Some("sk-ant-api03-test".into());
    opts.max_retries = Some(1);
    let msg = api
        .stream(&model, normalize_context(&context), opts)
        .result()
        .await;
    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        1,
        "cap-expired strict tool sends 1 POST"
    );
    assert_eq!(
        msg.stop_reason,
        ovo_ai::types::content::StopReason::Error,
        "cap-expired strict tool fails"
    );
    assert!(
        msg.diagnostics.is_none(),
        "must not downgrade on cap failure"
    );
    assert!(
        msg.error_message
            .as_deref()
            .is_some_and(|m| m.starts_with("Server requested 120s retry delay (max: 60s). 400 ")),
        "cap-expired error prefix"
    );
}

#[tokio::test]
async fn anthropic_error_header_record_matches_pi() {
    use ovo_ai::provider::ChatApi as _;
    let key = format!("{}é", marker());
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(429)
                .append_header("x-should-retry", "false")
                .append_header("x-should-retry", "true")
                .append_header("retry-after-ms", "1")
                .append_header("z-repeat", "first")
                .append_header("z-repeat", "second")
                .append_header("set-cookie", "a=1")
                .append_header("set-cookie", "b=2")
                .append_header(
                    "a-byte",
                    reqwest::header::HeaderValue::from_bytes(b"caf\xE9")
                        .unwrap_or_else(|e| panic!("latin1: {e}")),
                )
                .set_body_raw(r#"{"message":"busy"}"#, "application/json"),
        )
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
            "text/event-stream",
        ))
        .mount(&server)
        .await;
    let callbacks = Arc::new(std::sync::Mutex::new(Vec::<(
        u16,
        serde_json::Map<String, Value>,
    )>::new()));
    let cb_cap = Arc::clone(&callbacks);
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let mut opts = StreamOptions::default();
    opts.api_key = Some(key.into());
    opts.max_retries = Some(1);
    opts.on_response = Some(Arc::new(move |meta, _| {
        cb_cap
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((meta.status, meta.headers.clone()));
        Box::pin(async {})
    }));
    let msg = api
        .stream(
            &anthropic_model(&server.uri()),
            normalize_context(&simple_context()),
            opts,
        )
        .result()
        .await;
    assert_eq!(
        msg.stop_reason,
        ovo_ai::types::content::StopReason::Stop,
        "header record test should recover"
    );
    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        2,
        "header record test should send 2 POSTs"
    );
    let cbs = callbacks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(cbs[0].0, 429, "first callback status 429");
    let headers = &cbs[0].1;
    let keys: Vec<&String> = headers.keys().collect();
    let mut sorted = keys.clone();
    sorted.sort();
    assert_eq!(
        keys, sorted,
        "callback headers must be lexicographically ordered"
    );
    assert_eq!(
        headers.get("z-repeat").and_then(Value::as_str),
        Some("first, second"),
        "repeated ordinary headers join with comma-space"
    );
    assert_eq!(
        headers.get("set-cookie").and_then(Value::as_str),
        Some("b=2"),
        "set-cookie keeps last value only"
    );
    assert_eq!(
        headers.get("x-should-retry").and_then(Value::as_str),
        Some("false, true"),
        "repeated x-should-retry joins"
    );
    assert_eq!(
        headers.get("a-byte").and_then(Value::as_str),
        Some("caf\u{00E9}"),
        "non-ASCII header bytes project losslessly"
    );

    anthropic_redacted_callback_does_not_affect_hints().await;
}

async fn anthropic_redacted_callback_does_not_affect_hints() {
    use ovo_ai::provider::ChatApi as _;
    for (key, header_name, header_val, expect_cap) in [
        ("false", "x-should-retry", "false", false),
        ("120", "retry-after", "120", true),
    ] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(429)
                    .append_header(header_name, header_val)
                    .set_body_raw(r#"{"message":"busy"}"#, "application/json"),
            )
            .mount(&server)
            .await;
        let callbacks = Arc::new(std::sync::Mutex::new(
            Vec::<serde_json::Map<String, Value>>::new(),
        ));
        let cb_cap = Arc::clone(&callbacks);
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
        let mut opts = StreamOptions::default();
        opts.api_key = Some(key.into());
        opts.max_retries = Some(1);
        opts.on_response = Some(Arc::new(move |meta, _| {
            cb_cap
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(meta.headers.clone());
            Box::pin(async {})
        }));
        let msg = api
            .stream(
                &anthropic_model(&server.uri()),
                normalize_context(&simple_context()),
                opts,
            )
            .result()
            .await;
        assert_eq!(
            server.received_requests().await.unwrap_or_default().len(),
            1,
            "redacted hint case must send 1 POST"
        );
        let cbs = callbacks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(
            cbs[0].get(header_name).and_then(Value::as_str),
            Some("<redacted>"),
            "callback header should be masked"
        );
        let err = msg.error_message.unwrap_or_default();
        if expect_cap {
            assert!(
                err.starts_with("Server requested 120s retry delay (max: 60s). 429 busy"),
                "expected cap error from unredacted retry-after: {err}"
            );
        } else {
            assert_eq!(
                err, "429 busy",
                "expected stop from unredacted x-should-retry"
            );
        }
    }
}

#[tokio::test]
async fn anthropic_connection_failure_matches_pi() {
    use ovo_ai::provider::ChatApi as _;
    for max_retries in [0u32, 1] {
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
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
        let mut opts = StreamOptions::default();
        opts.api_key = Some("sk-ant-api03-test".into());
        opts.max_retries = Some(max_retries);
        opts.on_response = Some(Arc::new(move |_, _| {
            cb_cap.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Box::pin(async {})
        }));
        let msg = api
            .stream(
                &anthropic_model(&url),
                normalize_context(&simple_context()),
                opts,
            )
            .result()
            .await;
        serve_task.abort();
        assert_eq!(
            requests.load(std::sync::atomic::Ordering::SeqCst),
            (max_retries + 1) as usize,
            "connection failure request count"
        );
        assert_eq!(
            cb_count.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "connection failure invokes no callback"
        );
        assert_eq!(
            msg.stop_reason,
            ovo_ai::types::content::StopReason::Error,
            "connection failure stops with error"
        );
        let err = msg.error_message.unwrap_or_default();
        assert!(
            err.starts_with("Connection error.: ") && err.len() > "Connection error.: ".len(),
            "{err}"
        );
    }
}

#[tokio::test]
async fn anthropic_response_callback_cancellation_matches_pi() {
    anthropic_cancel_on_error_callback().await;
    anthropic_cancel_during_backoff().await;
    anthropic_cancel_on_success_callback().await;
}

async fn anthropic_cancel_on_error_callback() {
    use ovo_ai::provider::ChatApi as _;
    for max_retries in [0u32, 1] {
        for pending in [false, true] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(429)
                        .insert_header("retry-after-ms", "1")
                        .set_body_raw(r#"{"message":"busy"}"#, "application/json"),
                )
                .mount(&server)
                .await;
            let signal = tokio_util::sync::CancellationToken::new();
            let cb_signal = signal.clone();
            let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let drop_cap = Arc::clone(&dropped);
            let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
            let mut opts = StreamOptions::default();
            opts.api_key = Some("sk-ant-api03-test".into());
            opts.max_retries = Some(max_retries);
            opts.signal = Some(signal);
            opts.on_response = Some(Arc::new(move |_, _| {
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
                api.stream(
                    &anthropic_model(&server.uri()),
                    normalize_context(&simple_context()),
                    opts,
                )
                .result(),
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

async fn anthropic_cancel_during_backoff() {
    use ovo_ai::provider::ChatApi as _;
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(429)
                .insert_header("retry-after", "60")
                .set_body_raw(r#"{"message":"busy"}"#, "application/json"),
        )
        .mount(&server)
        .await;
    let signal = tokio_util::sync::CancellationToken::new();
    let saw_429 = Arc::new(tokio::sync::Notify::new());
    let notify_cap = Arc::clone(&saw_429);
    let statuses = Arc::new(std::sync::Mutex::new(Vec::<u16>::new()));
    let st_cap = Arc::clone(&statuses);
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let mut opts = StreamOptions::default();
    opts.api_key = Some("sk-ant-api03-test".into());
    opts.max_retries = Some(1);
    opts.signal = Some(signal.clone());
    opts.on_response = Some(Arc::new(move |meta, _| {
        st_cap
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(meta.status);
        notify_cap.notify_one();
        Box::pin(async {})
    }));
    let mut stream = api.stream(
        &anthropic_model(&server.uri()),
        normalize_context(&simple_context()),
        opts,
    );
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

fn assert_success_callback_abort(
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

async fn anthropic_cancel_on_success_callback() {
    use ovo_ai::provider::ChatApi as _;
    let ok_sse = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n";
    for pending in [false, true] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after-ms", "1")
                    .set_body_raw(r#"{"message":"busy"}"#, "application/json"),
            )
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(ok_sse, "text/event-stream"))
            .mount(&server)
            .await;
        let signal = tokio_util::sync::CancellationToken::new();
        let cb_signal = signal.clone();
        let statuses = Arc::new(std::sync::Mutex::new(Vec::<u16>::new()));
        let st_cap = Arc::clone(&statuses);
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let drop_cap = Arc::clone(&dropped);
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
        let mut opts = StreamOptions::default();
        opts.api_key = Some("sk-ant-api03-test".into());
        opts.max_retries = Some(1);
        opts.signal = Some(signal);
        opts.on_response = Some(Arc::new(move |meta, _| {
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
        let mut stream = api.stream(
            &anthropic_model(&server.uri()),
            normalize_context(&simple_context()),
            opts,
        );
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
        assert_success_callback_abort(
            pending,
            &events,
            &msg,
            &seen,
            dropped.load(std::sync::atomic::Ordering::SeqCst),
        );
    }
}

#[tokio::test]
async fn anthropic_provider_event_hook_cancellation_is_bounded() {
    use ovo_ai::provider::ChatApi as _;
    let ok_sse = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n";
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(ok_sse, "text/event-stream"))
        .mount(&server)
        .await;
    let signal = tokio_util::sync::CancellationToken::new();
    let hook_signal = signal.clone();
    let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let drop_cap = Arc::clone(&dropped);
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let mut opts = StreamOptions::default();
    opts.api_key = Some("sk-ant-api03-test".into());
    opts.max_retries = Some(0);
    opts.signal = Some(signal);
    opts.on_provider_stream_event = Some(Arc::new(move |_, _| {
        let s = hook_signal.clone();
        let guard = DropFlag(Arc::clone(&drop_cap));
        Box::pin(async move {
            let _g = guard;
            s.cancel();
            std::future::pending::<()>().await;
        })
    }));
    let mut stream = api.stream(
        &anthropic_model(&server.uri()),
        normalize_context(&simple_context()),
        opts,
    );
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

#[tokio::test]
async fn anthropic_stream_error_eof_classification_matches_pi() {
    use ovo_ai::provider::ChatApi as _;
    let key = marker();
    for ending in ["", "\n", "\n\n"] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                format!("event: error\ndata: overloaded{ending}"),
                "text/event-stream",
            ))
            .mount(&server)
            .await;
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
        let mut opts = StreamOptions::default();
        opts.api_key = Some(key.clone().into());
        opts.max_retries = Some(1);
        let msg = api
            .stream(
                &anthropic_model(&server.uri()),
                normalize_context(&simple_context()),
                opts,
            )
            .result()
            .await;
        assert_eq!(
            server.received_requests().await.unwrap_or_default().len(),
            1,
            "EOF error must not trigger HTTP retry"
        );
        assert_eq!(
            msg.error_message.as_deref(),
            Some("overloaded"),
            "EOF overloaded error preserved"
        );
        assert!(
            ovo_ai::retry::is_retryable_assistant_error(&msg),
            "EOF overloaded error is retryable"
        );
    }
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            format!("event: message_start\ndata: {{\"id\":\"{key}"),
            "text/event-stream",
        ))
        .mount(&server)
        .await;
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let mut opts = StreamOptions::default();
    opts.api_key = Some(key.clone().into());
    opts.max_retries = Some(1);
    let msg = api
        .stream(
            &anthropic_model(&server.uri()),
            normalize_context(&simple_context()),
            opts,
        )
        .result()
        .await;
    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        1,
        "malformed EOF event must not trigger HTTP retry"
    );
    let diag = msg
        .error_message
        .unwrap_or_else(|| panic!("expected parse diagnostic"));
    assert!(
        diag.starts_with("Could not parse Anthropic SSE event message_start: "),
        "parse diagnostic prefix: {diag}"
    );
    assert!(!diag.contains(&key), "parse diagnostic leaked key: {diag}");
}

#[tokio::test]
async fn anthropic_repeated_and_nonfinite_retry_after_matches_pi() {
    use ovo_ai::provider::ChatApi as _;
    use ovo_ai::types::content::StopReason;

    struct RetryAfterCase<'a> {
        label: &'a str,
        headers: &'a [(&'a str, &'a str)],
        max_retry_delay_ms: Option<f64>,
        expected_posts: usize,
        expected_stop: StopReason,
        expected_error: Option<&'a str>,
    }

    let ok_sse = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n";
    let cases = [
        RetryAfterCase {
            label: "duplicate retry-after 120",
            headers: &[("retry-after", "120"), ("retry-after", "120")],
            max_retry_delay_ms: None,
            expected_posts: 1,
            expected_stop: StopReason::Error,
            expected_error: Some("Server requested 120s retry delay (max: 60s). 429 rate limited"),
        },
        RetryAfterCase {
            label: "duplicate retry-after-ms 120000",
            headers: &[("retry-after-ms", "120000"), ("retry-after-ms", "120000")],
            max_retry_delay_ms: None,
            expected_posts: 1,
            expected_stop: StopReason::Error,
            expected_error: Some("Server requested 120s retry delay (max: 60s). 429 rate limited"),
        },
        RetryAfterCase {
            label: "duplicate retry-after 5 exceeds custom 4s cap",
            headers: &[("retry-after", "5"), ("retry-after", "5")],
            max_retry_delay_ms: Some(4_000.0),
            expected_posts: 1,
            expected_stop: StopReason::Error,
            expected_error: Some("Server requested 5s retry delay (max: 4s). 429 rate limited"),
        },
        RetryAfterCase {
            label: "duplicate retry-after-ms first value wins",
            headers: &[("retry-after-ms", "1"), ("retry-after-ms", "120000")],
            max_retry_delay_ms: None,
            expected_posts: 2,
            expected_stop: StopReason::Stop,
            expected_error: None,
        },
        RetryAfterCase {
            label: "single retry-after Infinity uses backoff",
            headers: &[("retry-after", "Infinity")],
            max_retry_delay_ms: None,
            expected_posts: 2,
            expected_stop: StopReason::Stop,
            expected_error: None,
        },
        RetryAfterCase {
            label: "single retry-after inf uses backoff",
            headers: &[("retry-after", "inf")],
            max_retry_delay_ms: None,
            expected_posts: 2,
            expected_stop: StopReason::Stop,
            expected_error: None,
        },
        RetryAfterCase {
            label: "nonfinite retry-after-ms falls through to retry-after",
            headers: &[("retry-after-ms", "Infinity"), ("retry-after", "120")],
            max_retry_delay_ms: None,
            expected_posts: 1,
            expected_stop: StopReason::Error,
            expected_error: Some("Server requested 120s retry delay (max: 60s). 429 rate limited"),
        },
    ];

    for case in cases {
        let server = MockServer::start().await;
        let mut first = ResponseTemplate::new(429)
            .set_body_raw(r#"{"message":"rate limited"}"#, "application/json");
        for (name, value) in case.headers {
            first = first.append_header(*name, *value);
        }
        Mock::given(method("POST"))
            .respond_with(first)
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(ok_sse, "text/event-stream"))
            .mount(&server)
            .await;

        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
        let mut opts = StreamOptions::default();
        opts.api_key = Some("sk-ant-api03-test".into());
        opts.max_retries = Some(1);
        opts.max_retry_delay_ms = case.max_retry_delay_ms;

        let msg = api
            .stream(
                &anthropic_model(&server.uri()),
                normalize_context(&simple_context()),
                opts,
            )
            .result()
            .await;
        let posts = server.received_requests().await.unwrap_or_default().len();
        assert_eq!(posts, case.expected_posts, "{}: POST count", case.label);
        assert_eq!(
            msg.stop_reason, case.expected_stop,
            "{}: stop reason",
            case.label
        );
        assert_eq!(
            msg.error_message.as_deref(),
            case.expected_error,
            "{}: error message",
            case.label
        );
    }
}

fn thread_model(base_url: &str, compat: Option<Value>) -> Model {
    let mut model = anthropic_model(base_url);
    model.compat = compat.and_then(|value| serde_json::from_value(value).ok());
    model
}

fn thread_opts(
    session_id: Option<&str>,
    api_key: &str,
) -> ovo_ai::api::anthropic_messages::AnthropicOptions {
    let mut opts = ovo_ai::api::anthropic_messages::AnthropicOptions::default();
    opts.base.api_key = Some(api_key.into());
    opts.base.session_id = session_id.map(str::to_owned);
    opts.base.max_retries = Some(0);
    opts
}

fn user_msg(text: &str) -> Message {
    Message::User(ovo_ai::types::message::UserMessage {
        content: ovo_ai::types::content::TextOrBlocksWithImages::Text(text.to_owned()),
        timestamp: 0,
    })
}

fn assistant_msg(message: ovo_ai::types::message::AssistantMessage) -> Message {
    Message::Assistant(Box::new(message))
}

fn tool_def(name: &str, strict: bool) -> ovo_ai::types::tool::Tool {
    let mut tool: ovo_ai::types::tool::Tool = serde_json::from_value(serde_json::json!({
        "name": name,
        "description": format!("{name} tool"),
        "parameters": {
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"],
            "additionalProperties": false
        }
    }))
    .unwrap_or_else(|e| panic!("tool fixture: {e}"));
    if strict {
        tool.constrained_sampling = Some(ovo_ai::types::tool::ConstrainedSampling::Config(
            ovo_ai::types::tool::ConstrainedSamplingConfig::JsonSchema {
                strict: ovo_ai::types::tool::StrictMode::Prefer,
            },
        ));
    }
    tool
}

fn thread_context(
    system: Option<&str>,
    tools: Vec<ovo_ai::types::tool::Tool>,
    messages: Vec<Message>,
) -> Context {
    Context {
        system_prompt: system.map(str::to_owned),
        messages,
        tools: Some(tools),
    }
}

fn sse_text_reply(id: &str, model_id: &str, text: &str) -> String {
    format!(
        concat!(
            "event: message_start\n",
            "data: {{\"type\":\"message_start\",\"message\":{{\"id\":\"{id}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{model_id}\",\"content\":[],\"usage\":{{\"input_tokens\":1,\"output_tokens\":0}}}}}}\n\n",
            "event: content_block_start\n",
            "data: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
            "event: content_block_delta\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"{text}\"}}}}\n\n",
            "event: content_block_stop\n",
            "data: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n",
            "event: message_delta\n",
            "data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}},\"usage\":{{\"output_tokens\":1}}}}\n\n",
            "event: message_stop\n",
            "data: {{\"type\":\"message_stop\"}}\n\n"
        ),
        id = id,
        model_id = model_id,
        text = text,
    )
}

fn sse_tool_reply(id: &str, model_id: &str, call_id: &str, tool_name: &str) -> String {
    format!(
        concat!(
            "event: message_start\n",
            "data: {{\"type\":\"message_start\",\"message\":{{\"id\":\"{id}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{model_id}\",\"content\":[],\"usage\":{{\"input_tokens\":1,\"output_tokens\":0}}}}}}\n\n",
            "event: content_block_start\n",
            "data: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}}}\n\n",
            "event: content_block_delta\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"plan\"}}}}\n\n",
            "event: content_block_delta\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"sig_1\"}}}}\n\n",
            "event: content_block_stop\n",
            "data: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n",
            "event: content_block_start\n",
            "data: {{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{{\"type\":\"tool_use\",\"id\":\"{call_id}\",\"name\":\"{tool_name}\",\"input\":{{}}}}}}\n\n",
            "event: content_block_delta\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"{{\\\"path\\\":\\\"a.txt\\\"}}\"}}}}\n\n",
            "event: content_block_stop\n",
            "data: {{\"type\":\"content_block_stop\",\"index\":1}}\n\n",
            "event: message_delta\n",
            "data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"tool_use\"}},\"usage\":{{\"output_tokens\":2}}}}\n\n",
            "event: message_stop\n",
            "data: {{\"type\":\"message_stop\"}}\n\n"
        ),
        id = id,
        model_id = model_id,
        call_id = call_id,
        tool_name = tool_name,
    )
}

fn parsed_body(req: &wiremock::Request) -> Value {
    serde_json::from_slice(&req.body).unwrap_or_else(|e| panic!("request JSON: {e}"))
}

fn beta_header(req: &wiremock::Request) -> &str {
    req.headers
        .get("anthropic-beta")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
}

fn thread_diagnostics(msg: &ovo_ai::types::message::AssistantMessage) -> Vec<(String, String)> {
    msg.diagnostics
        .iter()
        .flatten()
        .filter(|d| d.kind == "anthropic_thread_fallback")
        .map(|d| {
            let reason = d
                .details
                .as_ref()
                .and_then(|details| details.get("reason"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let message = d.error.as_ref().map_or_default(|err| err.message.clone());
            (reason, message)
        })
        .collect()
}

fn sse_no_id_reply(model_id: &str, text: &str) -> String {
    format!(
        concat!(
            "event: message_start\n",
            "data: {{\"type\":\"message_start\",\"message\":{{\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{model_id}\",\"content\":[],\"usage\":{{\"input_tokens\":1,\"output_tokens\":0}}}}}}\n\n",
            "event: content_block_start\n",
            "data: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
            "event: content_block_delta\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"{text}\"}}}}\n\n",
            "event: content_block_stop\n",
            "data: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n",
            "event: message_delta\n",
            "data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}},\"usage\":{{\"output_tokens\":1}}}}\n\n",
            "event: message_stop\n",
            "data: {{\"type\":\"message_stop\"}}\n\n"
        ),
        model_id = model_id,
        text = text,
    )
}

async fn run_thread_turn(
    api: &AnthropicMessagesApi,
    model: &Model,
    context: Context,
    opts: ovo_ai::api::anthropic_messages::AnthropicOptions,
) -> ovo_ai::types::message::AssistantMessage {
    api.stream_with(model, normalize_context(&context), opts)
        .result()
        .await
}

async fn mount_sse(server: &MockServer, body: String, once: bool) {
    let mock = Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"));
    if once {
        mock.up_to_n_times(1).mount(server).await;
    } else {
        mock.mount(server).await;
    }
}

fn assert_continue_key_order(body: &Value) {
    let keys: Vec<&str> = body
        .as_object()
        .map_or_default(|obj| obj.keys().map(String::as_str).collect());
    let pos = |name: &str| {
        keys.iter()
            .position(|k| *k == name)
            .unwrap_or_else(|| panic!("missing key {name} in {keys:?}"))
    };
    assert!(
        pos("model") < pos("messages")
            && pos("messages") < pos("max_tokens")
            && pos("max_tokens") < pos("thread"),
        "continue request key order drifted: {keys:?}"
    );
}

fn assert_turn_requests(reqs: &[wiremock::Request]) {
    assert_eq!(reqs.len(), 3, "expected 3 thread requests");
    for (idx, req) in reqs.iter().enumerate() {
        assert!(
            beta_header(req).contains("message-threads-2026-08-12"),
            "turn {idx} missing message-threads beta: {}",
            beta_header(req)
        );
    }
    let b1 = parsed_body(&reqs[0]);
    assert_eq!(
        b1["thread"],
        serde_json::json!({ "type": "create" }),
        "turn 1 must create thread"
    );
    assert_eq!(
        b1["messages"].as_array().map(Vec::len),
        Some(1),
        "turn 1 message count"
    );
    assert!(
        b1.get("system").is_some() && b1.get("tools").is_some(),
        "turn 1 must send system and tools"
    );

    let b2 = parsed_body(&reqs[1]);
    assert_eq!(
        b2["thread"],
        serde_json::json!({ "type": "continue", "previous_message_id": "msg_1" }),
        "turn 2 must continue msg_1"
    );
    assert_eq!(
        b2["messages"].as_array().map(Vec::len),
        Some(1),
        "turn 2 must send only suffix"
    );
    assert_eq!(
        b2["messages"][0]["role"], "user",
        "turn 2 suffix must be user message"
    );
    assert!(
        b2.get("system").is_none() && b2.get("tools").is_none(),
        "turn 2 continue must omit system and tools"
    );
    assert_continue_key_order(&b2);

    let b3 = parsed_body(&reqs[2]);
    assert_eq!(
        b3["thread"],
        serde_json::json!({ "type": "continue", "previous_message_id": "msg_2" }),
        "turn 3 must continue msg_2"
    );
    assert_eq!(
        b3["messages"].as_array().map(Vec::len),
        Some(1),
        "turn 3 must send only tool_result suffix"
    );
    assert_eq!(
        b3["messages"][0]["content"][0]["type"], "tool_result",
        "turn 3 suffix must be tool_result"
    );
    assert!(
        b3.get("system").is_none() && b3.get("tools").is_none(),
        "turn 3 continue must omit system and tools"
    );
}

fn read_tool_result() -> Message {
    Message::ToolResult(ovo_ai::types::message::ToolResultMessage {
        tool_call_id: "call_1".into(),
        tool_name: "Read".into(),
        content: vec![ovo_ai::types::content::UserContentBlock::Text(
            ovo_ai::types::content::TextContent {
                text: "contents".into(),
                text_signature: None,
            },
        )],
        details: None,
        is_error: false,
        timestamp: 0,
        duration_ms: None,
        nested_calls: None,
        usage: None,
    })
}

async fn verify_thread_happy_path() {
    use ovo_ai::types::content::StopReason;
    let server = MockServer::start().await;
    let model = thread_model(
        &server.uri(),
        Some(serde_json::json!({ "supportsMessageThreads": true })),
    );
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let tools = vec![tool_def("Read", false)];
    let key = "sk-ant-api03-test";

    mount_sse(&server, sse_text_reply("msg_1", &model.id, "hello"), true).await;
    mount_sse(
        &server,
        sse_tool_reply("msg_2", &model.id, "call_1", "Read"),
        true,
    )
    .await;
    mount_sse(&server, sse_text_reply("msg_3", &model.id, "done"), false).await;

    let ctx1 = thread_context(Some("be brief"), tools.clone(), vec![user_msg("hi")]);
    let r1 = run_thread_turn(&api, &model, ctx1, thread_opts(Some("sess-secret-1"), key)).await;
    assert_eq!(r1.stop_reason, StopReason::Stop, "turn 1 stop reason");

    let ctx2 = thread_context(
        Some("be brief"),
        tools.clone(),
        vec![
            user_msg("hi"),
            assistant_msg(r1.clone()),
            user_msg("read it"),
        ],
    );
    let r2 = run_thread_turn(&api, &model, ctx2, thread_opts(Some("sess-secret-1"), key)).await;
    assert_eq!(r2.stop_reason, StopReason::ToolUse, "turn 2 stop reason");

    let tool_result = read_tool_result();
    let ctx3 = thread_context(
        Some("be brief"),
        tools,
        vec![
            user_msg("hi"),
            assistant_msg(r1),
            user_msg("read it"),
            assistant_msg(r2),
            tool_result,
        ],
    );
    let r3 = run_thread_turn(&api, &model, ctx3, thread_opts(Some("sess-secret-1"), key)).await;
    assert_eq!(r3.stop_reason, StopReason::Stop, "turn 3 stop reason");

    let debug = format!("{api:?}");
    assert!(!debug.contains("sess-secret-1"), "Debug leaked session_id");
    assert!(!debug.contains("msg_3"), "Debug leaked reply_id");

    let reqs = server.received_requests().await.unwrap_or_default();
    assert_turn_requests(&reqs);
}

async fn verify_thread_mutations_reset() {
    let key = "sk-ant-api03-test";
    let base_tools = vec![tool_def("Read", false)];
    let cases = [
        "user",
        "system",
        "tools",
        "thinking",
        "effort",
        "tool_choice",
        "beta",
        "fallbacks",
        "model",
        "shorter",
    ];
    for kind in cases {
        let server = MockServer::start().await;
        let model = thread_model(
            &server.uri(),
            Some(serde_json::json!({
                "supportsMessageThreads": true,
                "forceAdaptiveThinking": true
            })),
        );
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
        mount_sse(&server, sse_text_reply("msg_a", &model.id, "ok"), false).await;

        let mut opts1 = thread_opts(Some("sess-mut"), key);
        opts1.thinking_enabled = Some(true);
        opts1.effort = Some("low".into());
        let r1 = run_thread_turn(
            &api,
            &model,
            thread_context(Some("sys"), base_tools.clone(), vec![user_msg("one")]),
            opts1,
        )
        .await;

        let mut model2 = model.clone();
        let mut opts2 = thread_opts(Some("sess-mut"), key);
        opts2.thinking_enabled = Some(true);
        opts2.effort = Some("low".into());
        let mut sys2 = Some("sys");
        let mut tools2 = base_tools.clone();
        let mut msgs2 = vec![user_msg("one"), assistant_msg(r1), user_msg("two")];
        apply_thread_mutation(
            kind,
            &mut model2,
            &mut opts2,
            &mut sys2,
            &mut tools2,
            &mut msgs2,
        );
        run_thread_turn(&api, &model2, thread_context(sys2, tools2, msgs2), opts2).await;

        let reqs = server.received_requests().await.unwrap_or_default();
        assert_eq!(reqs.len(), 2, "{kind}: POST count");
        let b2 = parsed_body(&reqs[1]);
        assert_eq!(
            b2["thread"],
            serde_json::json!({ "type": "create" }),
            "{kind}: mutation must start fresh create thread"
        );
    }
}

fn apply_thread_mutation(
    kind: &str,
    model: &mut Model,
    opts: &mut ovo_ai::api::anthropic_messages::AnthropicOptions,
    sys: &mut Option<&str>,
    tools: &mut Vec<ovo_ai::types::tool::Tool>,
    msgs: &mut Vec<Message>,
) {
    match kind {
        "user" => msgs[0] = user_msg("changed"),
        "system" => *sys = Some("changed"),
        "tools" => tools.push(tool_def("Write", false)),
        "thinking" => opts.thinking_enabled = Some(false),
        "effort" => opts.effort = Some("high".into()),
        "tool_choice" => opts.tool_choice = Some(serde_json::json!({ "type": "auto" })),
        "beta" => {
            let mut headers = serde_json::Map::new();
            headers.insert(
                "anthropic-beta".into(),
                Value::from("custom-beta,message-threads-2026-08-12"),
            );
            opts.base.headers = Some(headers);
        }
        "fallbacks" => {
            let mut compat = model.compat.clone().unwrap_or_default();
            compat.insert(
                "allowedFallbackModels".into(),
                serde_json::json!([{ "provider": "anthropic", "model": "claude-fallback" }]),
            );
            model.compat = Some(compat);
        }
        "model" => model.id = "claude-other".into(),
        "shorter" => *msgs = vec![user_msg("one")],
        _ => {}
    }
}

async fn verify_thread_new_thread_errors() {
    use ovo_ai::types::content::StopReason;
    let secret = marker();
    for code in [
        "thread_not_found",
        "thread_already_continued",
        "thread_continue_in_flight",
        "thread_fingerprint_mismatch",
    ] {
        let server = MockServer::start().await;
        let model = thread_model(
            &server.uri(),
            Some(serde_json::json!({ "supportsMessageThreads": true })),
        );
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
        let err_body = serde_json::json!({
            "error": {
                "type": "invalid_request_error",
                "message": format!("bad thread {secret}"),
                "details": { "error_code": code }
            }
        });
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_json(err_body))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        mount_sse(&server, sse_text_reply("msg_new", &model.id, "ok"), false).await;

        let msg = run_thread_turn(
            &api,
            &model,
            thread_context(None, Vec::new(), vec![user_msg("hi")]),
            thread_opts(Some("sess-err"), &secret),
        )
        .await;
        assert_eq!(msg.stop_reason, StopReason::Stop, "{code}");
        let diags = thread_diagnostics(&msg);
        assert_eq!(diags.len(), 1, "{code}: fallback diagnostic");
        assert_eq!(diags[0].0, code, "{code}: reason");
        assert!(
            !diags[0].1.contains(&secret),
            "{code}: diagnostic leaked key"
        );
        let reqs = server.received_requests().await.unwrap_or_default();
        assert_eq!(reqs.len(), 2, "{code}: resend count");
        assert_eq!(
            parsed_body(&reqs[1])["thread"],
            serde_json::json!({ "type": "create" }),
            "{code}: resend must start new create thread"
        );
    }
}

async fn verify_thread_unsupported_disables_session() {
    use ovo_ai::types::content::StopReason;
    let secret = marker();
    for (label, body, expected_reason) in [
        (
            "unsupported_code",
            serde_json::json!({
                "error": {
                    "type": "invalid_request_error",
                    "message": "unsupported",
                    "details": { "error_code": "thread_unsupported_request" }
                }
            }),
            "thread_unsupported_request",
        ),
        (
            "extra_input_no_code",
            serde_json::json!({
                "error": {
                    "type": "invalid_request_error",
                    "message": "thread: Extra inputs are not permitted"
                }
            }),
            "400",
        ),
    ] {
        let server = MockServer::start().await;
        let model = thread_model(
            &server.uri(),
            Some(serde_json::json!({ "supportsMessageThreads": true })),
        );
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_json(body))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        mount_sse(&server, sse_text_reply("msg_off", &model.id, "ok"), false).await;

        let r1 = run_thread_turn(
            &api,
            &model,
            thread_context(None, Vec::new(), vec![user_msg("hi")]),
            thread_opts(Some("sess-off"), &secret),
        )
        .await;
        assert_eq!(r1.stop_reason, StopReason::Stop, "{label}");
        let diags = thread_diagnostics(&r1);
        assert_eq!(diags.len(), 1, "{label}");
        assert_eq!(diags[0].0, expected_reason, "{label}");

        let r2 = run_thread_turn(
            &api,
            &model,
            thread_context(
                None,
                Vec::new(),
                vec![user_msg("hi"), assistant_msg(r1), user_msg("next")],
            ),
            thread_opts(Some("sess-off"), &secret),
        )
        .await;
        assert_eq!(r2.stop_reason, StopReason::Stop, "{label}: turn 2");
        let reqs = server.received_requests().await.unwrap_or_default();
        assert_eq!(reqs.len(), 3, "{label}: turn 1 retry + turn 2 single send");
        assert!(
            parsed_body(&reqs[1]).get("thread").is_none(),
            "{label}: resend omits thread"
        );
        assert!(
            parsed_body(&reqs[2]).get("thread").is_none(),
            "{label}: session marked off"
        );
        assert!(
            beta_header(&reqs[2]).contains("message-threads-2026-08-12"),
            "{label}: keeps beta"
        );
    }
}

async fn verify_thread_non_thread_error_and_failed_resend() {
    use ovo_ai::types::content::StopReason;
    let secret = marker();
    let plain_server = MockServer::start().await;
    let plain_model = thread_model(
        &plain_server.uri(),
        Some(serde_json::json!({ "supportsMessageThreads": true })),
    );
    let plain_api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_json(serde_json::json!({
            "error": { "type": "invalid_request_error", "message": "prompt too long" }
        })))
        .mount(&plain_server)
        .await;
    let non_thread = run_thread_turn(
        &plain_api,
        &plain_model,
        thread_context(None, Vec::new(), vec![user_msg("hi")]),
        thread_opts(Some("sess-plain-400"), &secret),
    )
    .await;
    assert_eq!(non_thread.stop_reason, StopReason::Error, "non-thread 400");
    assert_eq!(
        thread_diagnostics(&non_thread),
        [],
        "non-thread 400 must emit no fallback diagnostic"
    );
    assert_eq!(
        plain_server
            .received_requests()
            .await
            .unwrap_or_default()
            .len(),
        1,
        "non-thread 400 must not resend"
    );

    let resend_server = MockServer::start().await;
    let resend_model = thread_model(
        &resend_server.uri(),
        Some(serde_json::json!({ "supportsMessageThreads": true })),
    );
    let resend_api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_json(serde_json::json!({
            "error": {
                "type": "invalid_request_error",
                "message": "expired",
                "details": { "error_code": "thread_not_found" }
            }
        })))
        .up_to_n_times(1)
        .mount(&resend_server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500).set_body_json(serde_json::json!({
            "error": { "type": "api_error", "message": "boom" }
        })))
        .mount(&resend_server)
        .await;
    let failed_resend = run_thread_turn(
        &resend_api,
        &resend_model,
        thread_context(None, Vec::new(), vec![user_msg("hi")]),
        thread_opts(Some("sess-fail-resend"), &secret),
    )
    .await;
    assert_eq!(
        failed_resend.stop_reason,
        StopReason::Error,
        "failed resend must error"
    );
    assert_eq!(
        thread_diagnostics(&failed_resend).len(),
        1,
        "failed resend must retain fallback diagnostic"
    );
}

async fn verify_thread_strict_fallback_interaction() {
    use ovo_ai::types::content::StopReason;
    let server = MockServer::start().await;
    let model = thread_model(
        &server.uri(),
        Some(serde_json::json!({
            "supportsMessageThreads": true,
            "supportsStrictTools": true
        })),
    );
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_json(serde_json::json!({
            "error": {
                "type": "invalid_request_error",
                "message": "unsupported",
                "details": { "error_code": "thread_unsupported_request" }
            }
        })))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_json(serde_json::json!({
            "error": {
                "type": "invalid_request_error",
                "message": "Too many strict tools (21)"
            }
        })))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    mount_sse(
        &server,
        sse_text_reply("msg_strict", &model.id, "ok"),
        false,
    )
    .await;
    let msg = run_thread_turn(
        &api,
        &model,
        thread_context(None, vec![tool_def("Read", true)], vec![user_msg("hi")]),
        thread_opts(Some("sess-strict"), "sk-ant-api03-test"),
    )
    .await;
    assert_eq!(msg.stop_reason, StopReason::Stop, "combined fallback stop");
    let kinds: Vec<&str> = msg
        .diagnostics
        .iter()
        .flatten()
        .map(|d| d.kind.as_str())
        .collect();
    assert!(kinds.contains(&"anthropic_thread_fallback"), "{kinds:?}");
    assert!(
        kinds.contains(&"anthropic_strict_tools_fallback"),
        "{kinds:?}"
    );
}

async fn verify_thread_suppression_cases() {
    let secret = marker();
    let server = MockServer::start().await;
    let gateway_model = thread_model(&server.uri(), None);
    let disabled_model = thread_model(
        &server.uri(),
        Some(serde_json::json!({ "supportsMessageThreads": false })),
    );
    let enabled_model = thread_model(
        &server.uri(),
        Some(serde_json::json!({ "supportsMessageThreads": true })),
    );
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    mount_sse(
        &server,
        sse_text_reply("msg_1", &enabled_model.id, "ok"),
        false,
    )
    .await;

    run_thread_turn(
        &api,
        &gateway_model,
        thread_context(None, Vec::new(), vec![user_msg("a")]),
        thread_opts(Some("s1"), &secret),
    )
    .await;
    run_thread_turn(
        &api,
        &disabled_model,
        thread_context(None, Vec::new(), vec![user_msg("a")]),
        thread_opts(Some("s2"), &secret),
    )
    .await;
    run_thread_turn(
        &api,
        &enabled_model,
        thread_context(None, Vec::new(), vec![user_msg("a")]),
        thread_opts(None, &secret),
    )
    .await;
    let mut no_cache = thread_opts(Some("s3"), &secret);
    no_cache.base.cache_retention = Some(ovo_ai::options::CacheRetention::None);
    run_thread_turn(
        &api,
        &enabled_model,
        thread_context(None, Vec::new(), vec![user_msg("a")]),
        no_cache,
    )
    .await;
    let mut disabled = thread_opts(Some("s4"), &secret);
    disabled.base.disable_continuation = Some(true);
    run_thread_turn(
        &api,
        &enabled_model,
        thread_context(None, Vec::new(), vec![user_msg("a")]),
        disabled,
    )
    .await;

    let reqs = server.received_requests().await.unwrap_or_default();
    assert_eq!(reqs.len(), 5, "suppression request count");
    for (i, req) in reqs.iter().enumerate() {
        assert!(
            parsed_body(req).get("thread").is_none(),
            "case {i} must omit thread"
        );
        let want_beta = i == 4;
        assert_eq!(
            beta_header(req).contains("message-threads-2026-08-12"),
            want_beta,
            "case {i} beta mismatch: {}",
            beta_header(req)
        );
    }
}

async fn verify_thread_no_record_cases() {
    use ovo_ai::types::content::StopReason;
    let secret = marker();
    for label in ["fallback_model", "echoed_id", "missing_id", "sse_error"] {
        let srv = MockServer::start().await;
        let model = thread_model(
            &srv.uri(),
            Some(serde_json::json!({ "supportsMessageThreads": true })),
        );
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
        let first_sse = match label {
            "fallback_model" => sse_text_reply("msg_fb", "claude-fallback", "ok"),
            "echoed_id" => sse_text_reply(&secret, &model.id, "ok"),
            "missing_id" => sse_no_id_reply(&model.id, "ok"),
            _ => String::from("event: error\ndata: overloaded\n\n"),
        };
        mount_sse(&srv, first_sse, true).await;
        mount_sse(&srv, sse_text_reply("msg_ok", &model.id, "ok"), false).await;

        let r1 = run_thread_turn(
            &api,
            &model,
            thread_context(None, Vec::new(), vec![user_msg("hi")]),
            thread_opts(Some("s-norec"), &secret),
        )
        .await;
        let expected_stop = if label == "sse_error" {
            StopReason::Error
        } else {
            StopReason::Stop
        };
        assert_eq!(r1.stop_reason, expected_stop, "{label}");
        if label == "echoed_id" {
            assert!(
                !r1.response_id
                    .as_deref()
                    .unwrap_or_default()
                    .contains(&secret),
                "echoed response_id must be redacted"
            );
        }
        let next_msgs = if label == "sse_error" {
            vec![user_msg("hi"), user_msg("next")]
        } else {
            vec![user_msg("hi"), assistant_msg(r1), user_msg("next")]
        };
        run_thread_turn(
            &api,
            &model,
            thread_context(None, Vec::new(), next_msgs),
            thread_opts(Some("s-norec"), &secret),
        )
        .await;
        let captured = srv.received_requests().await.unwrap_or_default();
        assert_eq!(
            parsed_body(&captured[1])["thread"],
            serde_json::json!({ "type": "create" }),
            "{label}: next turn must create fresh thread"
        );
    }
}

async fn verify_thread_concurrent_single_use() {
    use ovo_ai::types::content::StopReason;
    let secret = marker();
    let srv = MockServer::start().await;
    let model = thread_model(
        &srv.uri(),
        Some(serde_json::json!({ "supportsMessageThreads": true })),
    );
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    mount_sse(&srv, sse_text_reply("msg_seed", &model.id, "ok"), true).await;
    let seed = run_thread_turn(
        &api,
        &model,
        thread_context(None, Vec::new(), vec![user_msg("hi")]),
        thread_opts(Some("s-race"), &secret),
    )
    .await;
    mount_sse(&srv, sse_text_reply("msg_race", &model.id, "ok"), false).await;
    let ctx_next = thread_context(
        None,
        Vec::new(),
        vec![user_msg("hi"), assistant_msg(seed), user_msg("two")],
    );
    let (ra, rb) = tokio::join!(
        run_thread_turn(
            &api,
            &model,
            ctx_next.clone(),
            thread_opts(Some("s-race"), &secret),
        ),
        run_thread_turn(&api, &model, ctx_next, thread_opts(Some("s-race"), &secret)),
    );
    assert_eq!(ra.stop_reason, StopReason::Stop, "race branch A");
    assert_eq!(rb.stop_reason, StopReason::Stop, "race branch B");
    let captured = srv.received_requests().await.unwrap_or_default();
    let types: Vec<&str> = captured[1..]
        .iter()
        .filter_map(|req| {
            parsed_body(req)["thread"]["type"]
                .as_str()
                .map(str::to_owned)
        })
        .map(|s| {
            if s == "continue" {
                "continue"
            } else {
                "create"
            }
        })
        .collect();
    assert_eq!(
        types.iter().filter(|t| **t == "continue").count(),
        1,
        "types={types:?}"
    );
    assert_eq!(
        types.iter().filter(|t| **t == "create").count(),
        1,
        "types={types:?}"
    );
}

async fn verify_thread_on_payload_ordering() {
    use ovo_ai::types::content::StopReason;
    let secret = marker();
    let srv = MockServer::start().await;
    let model = thread_model(
        &srv.uri(),
        Some(serde_json::json!({ "supportsMessageThreads": true })),
    );
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let hook_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls_ref = Arc::clone(&hook_calls);
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_json(serde_json::json!({
            "error": {
                "type": "invalid_request_error",
                "message": "expired",
                "details": { "error_code": "thread_not_found" }
            }
        })))
        .up_to_n_times(1)
        .mount(&srv)
        .await;
    mount_sse(&srv, sse_text_reply("msg_hook", &model.id, "ok"), false).await;
    let mut opts = thread_opts(Some("s-hook"), &secret);
    opts.base.on_payload = Some(Arc::new(move |params, _| {
        assert!(
            params.get("thread").is_none(),
            "onPayload must not see thread"
        );
        let n = calls_ref.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut next = params.clone();
        if let Some(obj) = next.as_object_mut() {
            obj.insert(
                "system".into(),
                serde_json::json!([{ "type": "text", "text": format!("hook-{n}") }]),
            );
        }
        Box::pin(async move { Ok(Some(next)) })
    }));
    let r1 = run_thread_turn(
        &api,
        &model,
        thread_context(None, Vec::new(), vec![user_msg("hi")]),
        opts.clone(),
    )
    .await;
    assert_eq!(r1.stop_reason, StopReason::Stop, "onPayload turn 1");
    assert_eq!(
        hook_calls.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "onPayload runs once per turn across thread resend"
    );
    let r2 = run_thread_turn(
        &api,
        &model,
        thread_context(
            None,
            Vec::new(),
            vec![user_msg("hi"), assistant_msg(r1), user_msg("two")],
        ),
        opts,
    )
    .await;
    assert_eq!(r2.stop_reason, StopReason::Stop, "onPayload turn 2");
    let captured = srv.received_requests().await.unwrap_or_default();
    assert_eq!(
        parsed_body(&captured[2])["thread"],
        serde_json::json!({ "type": "create" }),
        "onPayload fixed-field mutation must force fresh create thread"
    );
}

/// parity: AI-API-ANTHROPIC
#[tokio::test]
async fn anthropic_thread_tool_edits() {
    use ovo_ai::types::content::AssistantContentBlock;
    use serde_json::json;
    for (key, edit) in [
        ("cache_control", json!("new")),
        ("content", json!([{"type":"text","text":"a.txt"}])),
    ] {
        let server = MockServer::start().await;
        let model = thread_model(&server.uri(), Some(json!({"supportsMessageThreads":true})));
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
        let opts = thread_opts(Some("tool-edit"), &marker());
        let mut tool = tool_def("Read", false);
        tool.parameters
            .insert("properties".into(), json!({(key):{}}));
        tool.parameters.insert("required".into(), json!([key]));
        mount_sse(&server, sse_text_reply("seed", &model.id, "ok"), true).await;
        mount_sse(
            &server,
            sse_tool_reply("msg_tool", &model.id, "call_1", "Read").replace("path", key),
            true,
        )
        .await;
        mount_sse(&server, sse_text_reply("done", &model.id, "ok"), false).await;
        let mut ctx = thread_context(None, vec![tool], vec![user_msg("hi")]);
        let seed = run_thread_turn(&api, &model, ctx.clone(), opts.clone()).await;
        ctx.messages.extend([assistant_msg(seed), user_msg("read")]);
        let mut reply = run_thread_turn(&api, &model, ctx.clone(), opts.clone()).await;
        let Some(AssistantContentBlock::ToolCall(call)) = reply.content.last_mut() else {
            panic!("missing tool reply")
        };
        assert_eq!(call.arguments[key], "a.txt");
        call.arguments.insert(key.into(), edit.clone());
        ctx.messages
            .extend([assistant_msg(reply), read_tool_result()]);
        run_thread_turn(&api, &model, ctx, opts).await;
        let requests = server.received_requests().await.unwrap_or_default();
        assert_eq!(
            parsed_body(&requests[1])["thread"]["previous_message_id"],
            "seed",
            "cache marker moved"
        );
        let body = parsed_body(&requests[2]);
        assert_eq!(
            body["thread"]["type"], "create",
            "edited tool argument {key}"
        );
        assert_eq!(body["messages"][3]["content"][1]["input"][key], edit);
    }
}

/// parity: AI-API-ANTHROPIC
#[tokio::test]
async fn anthropic_thread_result_shape() {
    use ovo_ai::types::content::StopReason;
    use ovo_ai::types::message::AssistantMessage;
    use serde_json::json;
    for text in ["contents", "edited"] {
        let server = MockServer::start().await;
        let model = thread_model(&server.uri(), Some(json!({"supportsMessageThreads":true})));
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
        mount_sse(&server, sse_text_reply("reply_A", &model.id, "ok"), false).await;
        let mut call = AssistantMessage::empty(&model, 0);
        call.stop_reason = StopReason::ToolUse;
        call.content.push(
            serde_json::from_value(json!({
                "type":"toolCall", "id":"call_1", "name":"Read", "arguments":{"path":"a.txt"}
            }))
            .unwrap_or_else(|_| panic!("tool fixture")),
        );
        let mut ctx = thread_context(
            None,
            vec![tool_def("Read", false)],
            vec![user_msg("hi"), assistant_msg(call), read_tool_result()],
        );
        let mut opts = thread_opts(Some("result-shape"), &marker());
        opts.base.on_payload = Some(Arc::new(move |params, _| {
            let mut next = params.clone();
            if let Some(last) = next["messages"]
                .as_array_mut()
                .and_then(|messages| messages.last_mut())
                && last["content"][0]["type"] == "tool_result"
            {
                last["content"][0]["content"] = json!([{"type":"text", "text":text}]);
            }
            Box::pin(async move { Ok(Some(next)) })
        }));
        let reply = run_thread_turn(&api, &model, ctx.clone(), opts.clone()).await;
        ctx.messages.extend([assistant_msg(reply), user_msg("two")]);
        run_thread_turn(&api, &model, ctx, opts).await;
        let requests = server.received_requests().await.unwrap_or_default();
        assert_eq!(requests.len(), 2);
        let body = parsed_body(&requests[1]);
        if text == "contents" {
            assert_eq!(
                body["thread"]["previous_message_id"], "reply_A",
                "equivalent result shape"
            );
            assert_eq!(body["messages"].as_array().map(Vec::len), Some(1));
            assert_eq!(body["messages"][0]["content"][0]["text"], "two");
        } else {
            assert_eq!(body["thread"]["type"], "create", "result text changed");
            assert_eq!(body["messages"][2]["content"][0]["content"], "contents");
        }
    }
}

/// parity: AI-API-ANTHROPIC
#[tokio::test]
async fn anthropic_thread_hook_betas() {
    let expected = vector("vectors/ai/anthropic-request.json");
    let cases = expected["threadHook"]
        .as_array()
        .unwrap_or_else(|| panic!("thread hook cases"));
    assert_eq!(cases.len(), 5);
    for case in cases {
        check_thread_hook_betas(case).await;
    }
}

async fn check_thread_hook_betas(case: &Value) {
    use serde_json::json;
    let server = MockServer::start().await;
    let mut model = thread_model(&server.uri(), Some(json!({"supportsMessageThreads":true})));
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    mount_sse(&server, sse_text_reply("msg_1", &model.id, "ok"), false).await;
    let mut ctx = simple_context();
    let mut opts = thread_opts(case["sessionId"].as_str(), &marker());
    if let Some(configured) = case.get("configured") {
        model.headers = Some(serde_json::Map::from_iter([(
            "Anthropic-Beta".into(),
            json!("model-beta"),
        )]));
        opts.base.headers = Some(serde_json::Map::from_iter([(
            "anthropic-beta".into(),
            configured.clone(),
        )]));
    }
    let replacement = case.get("betas").cloned();
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let captured = Arc::clone(&seen);
    opts.base.on_payload = Some(Arc::new(move |params, _| {
        captured
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(params["betas"].clone());
        let mut next = params.clone();
        if let Some(value) = &replacement {
            next["betas"] = value.clone();
        } else if let Some(map) = next.as_object_mut() {
            map.shift_remove("betas");
        }
        Box::pin(async move { Ok(Some(next)) })
    }));
    for _ in 0..2 {
        let reply = run_thread_turn(&api, &model, ctx.clone(), opts.clone()).await;
        ctx.messages.extend([assistant_msg(reply), user_msg("two")]);
    }
    opts.base.on_payload = None;
    run_thread_turn(&api, &model, ctx, opts).await;
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(
        requests.len(),
        3,
        "two hooked turns and one unhooked control"
    );
    let betas = seen
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for i in 0..2 {
        let turn = &case["turns"][i];
        assert_eq!(
            requests[i]
                .headers
                .get("anthropic-beta")
                .and_then(|value| value.to_str().ok()),
            turn["beta"].as_str(),
            "effective beta header for {}",
            case["sessionId"]
        );
        assert_eq!(
            turn["body"].as_str().map(str::as_bytes),
            Some(requests[i].body.as_slice()),
            "wire body"
        );
        assert_eq!(betas[i], turn["hookBetas"], "built beta list");
    }
    assert_eq!(
        parsed_body(&requests[2])["thread"]["type"],
        if case.get("configured").is_some() && case["betas"].is_null() {
            "continue"
        } else {
            "create"
        },
        "only changed effective betas reset the thread"
    );
}

/// parity: AI-API-ANTHROPIC
/// parity: EXT-COMPOSE
#[tokio::test]
async fn anthropic_thread_cancel_payload() {
    use std::time::Duration;

    use tokio::sync::Notify;
    use tokio_util::sync::CancellationToken;
    let server = MockServer::start().await;
    let model = thread_model(
        &server.uri(),
        Some(serde_json::json!({"supportsMessageThreads":true})),
    );
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    mount_sse(&server, sse_text_reply("seed", &model.id, "ok"), false).await;
    let opts = thread_opts(Some("cancel-hook"), &marker());
    let mut ctx = simple_context();
    let seed = run_thread_turn(&api, &model, ctx.clone(), opts.clone()).await;
    ctx.messages.extend([assistant_msg(seed), user_msg("two")]);
    let mut rejected = opts.clone();
    rejected.base.on_payload = Some(Arc::new(|_, _| {
        Box::pin(std::future::ready(Err(ovo_ai::options::TransformError)))
    }));
    let failure = api
        .stream_with(&model, normalize_context(&ctx), rejected)
        .result()
        .await;
    assert_eq!(
        failure.stop_reason,
        ovo_ai::types::content::StopReason::Error
    );
    assert_eq!(
        failure.error_message.as_deref(),
        Some("extension transform failed")
    );
    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        1
    );
    for pending in [true, false] {
        let signal = CancellationToken::new();
        let mut cancelled = opts.clone();
        cancelled.base.signal = Some(signal.clone());
        let entered = Arc::new(Notify::new());
        let started = Arc::clone(&entered);
        let cancel = signal.clone();
        cancelled.base.on_payload = Some(Arc::new(move |_, _| {
            started.notify_one();
            if pending {
                return Box::pin(std::future::pending());
            }
            let cancel = cancel.clone();
            Box::pin(async move {
                cancel.cancel();
                Ok(None)
            })
        }));
        let stream = api.stream_with(&model, normalize_context(&ctx), cancelled);
        tokio::time::timeout(Duration::from_secs(3), entered.notified())
            .await
            .unwrap_or_else(|_| panic!("hook not entered"));
        signal.cancel();
        let result = tokio::time::timeout(Duration::from_secs(1), stream.result())
            .await
            .unwrap_or_else(|_| panic!("hook blocked cancellation"));
        assert_eq!(
            result.stop_reason,
            ovo_ai::types::content::StopReason::Aborted
        );
    }
    run_thread_turn(&api, &model, ctx, opts).await;
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(requests.len(), 2, "no cancelled inference");
    assert_eq!(
        parsed_body(&requests[1])["thread"]["previous_message_id"],
        "seed",
        "unsubmitted turns cannot consume a reply"
    );
}

/// parity: AI-API-ANTHROPIC
#[tokio::test]
async fn anthropic_message_threads_continue() {
    verify_thread_happy_path().await;
    verify_thread_mutations_reset().await;
    verify_thread_new_thread_errors().await;
    verify_thread_unsupported_disables_session().await;
    verify_thread_non_thread_error_and_failed_resend().await;
    verify_thread_strict_fallback_interaction().await;
    verify_thread_suppression_cases().await;
    verify_thread_no_record_cases().await;
    verify_thread_concurrent_single_use().await;
    verify_thread_on_payload_ordering().await;
}
