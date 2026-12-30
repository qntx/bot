//! Replays the google-generative-ai response vectors: each scripted SSE body
//! (or error response) is served by a local server and streamed through
//! `GoogleGenerativeAiApi`; events, error response callbacks, request counts
//! and the final message must equal what the published adapter produced.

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

async fn serve(case: &Value) -> MockServer {
    super::provider_retry::serve(
        case,
        "/models/gemini-2.5-flash:streamGenerateContent",
        ("alt", "sse"),
    )
    .await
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

fn expected_responses(case: &Value) -> Vec<Value> {
    let mut expected = case["responseCalls"]
        .as_array()
        .unwrap_or_else(|| panic!("missing response calls"))
        .clone();
    // pi reports SDK status errors only. The transport also exposes
    // successes and the HTTP status behind a malformed JSON response.
    let last = case["responses"].get(expected.len()).unwrap_or(case);
    if last["sse"].is_string() {
        expected
            .push(serde_json::json!({"status":200,"headers":{"content-type":"text/event-stream"}}));
    } else if last["status"].is_number() && engine_error_text(&case["message"]["errorMessage"]) {
        expected.push(serde_json::json!({"status":last["status"],"headers":{}}));
    }
    expected
}

/// parity: AI-API-GOOGLE
#[tokio::test]
async fn google_stream_replays_upstream_events() {
    let vectors = vector("vectors/ai/google-stream.json");
    let pending = GoogleGenerativeAiApi::new(Arc::new(HttpClient::default()));
    super::provider_retry::pending_success(&pending, &vectors).await;
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    let cases = vectors["cases"].as_array().cloned().unwrap_or_default();
    assert!(!cases.is_empty(), "no cases");
    for case in &cases {
        let name = case["name"].as_str().unwrap_or("?");
        let server = serve(case).await;
        let mut model: Model = serde_json::from_value(vectors["model"].clone())
            .unwrap_or_else(|e| panic!("model: {e}"));
        model.base_url = server.uri();
        let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let api = GoogleGenerativeAiApi::new(http);
        let mut options = StreamOptions::default();
        options.api_key = Some(case["apiKey"].as_str().unwrap_or("google-test-key").into());
        let calls = super::provider_retry::observe(case, &mut options);
        let provider_events = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        {
            let captured = Arc::clone(&provider_events);
            options.on_provider_stream_event = Some(Arc::new(move |data, _model| {
                let captured = Arc::clone(&captured);
                let data = data.clone();
                Box::pin(async move {
                    captured
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(data);
                })
            }));
        }
        let case_context = if let Some(value) = case.get("context") {
            serde_json::from_value(value.clone()).unwrap_or_else(|e| panic!("{name}: context: {e}"))
        } else {
            context.clone()
        };
        let mut google_options = ovo_ai::api::google_generative_ai::GoogleOptions::default();
        google_options.base = options;
        let mut stream = api.stream_with(&model, normalize_context(&case_context), google_options);
        let mut events = Vec::new();
        while let Some(event) =
            tokio::time::timeout(std::time::Duration::from_secs(5), stream.next())
                .await
                .unwrap_or_else(|_| panic!("{name}: provider stalled"))
        {
            events.push(recorded(&event, stream.partial()));
        }
        let message = Message::Assistant(Box::new(stream.result().await));
        let mut message: Value = ovo_ai::json::to_string(&message)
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
        let events = scrub(&Value::Array(events));
        assert!(
            js_value_eq(&events, &case["events"]),
            "{name}: events\n  got:  {events}\n  want: {}",
            case["events"]
        );
        let provider_events = {
            let captured = provider_events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            scrub(&Value::Array(captured.clone()))
        };
        assert!(
            js_value_eq(&provider_events, &case["providerEvents"]),
            "{name}: providerEvents\n  got:  {provider_events}\n  want: {}",
            case["providerEvents"]
        );
        let requests = server
            .received_requests()
            .await
            .unwrap_or_else(|| panic!("request recording disabled"));
        assert_eq!(
            Value::from(requests.len()),
            case["requestCount"],
            "{name}: request count"
        );
        assert_eq!(
            *calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            expected_responses(case),
            "{name}: response calls"
        );
        // `engine-error-text`: mask the parse-error wording on both sides.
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
        let message = scrub(&message);
        assert!(
            js_value_eq(&message, &expected_message),
            "{name}: message\n  got:  {message}\n  want: {expected_message}"
        );
    }
}

#[tokio::test]
async fn google_retries_unconfirmed_json_without_an_idle_timeout() {
    use std::time::Duration;

    use ovo_ai::types::content::StopReason;
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    use tokio::net::{TcpListener, TcpStream};

    async fn reply(listener: &TcpListener, response: &str) -> TcpStream {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut method = [0; 4];
        socket.read_exact(&mut method).await.unwrap();
        assert_eq!(&method, b"POST");
        socket.write_all(response.as_bytes()).await.unwrap();
        socket
    }

    let vectors = vector("vectors/ai/google-stream.json");
    let case = vectors["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "http-429-leading-boms-0")
        .unwrap();
    let sse = case["responses"][1]["sse"].as_str().unwrap();
    let success = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{sse}",
        sse.len()
    );
    let context: Context = serde_json::from_value(vectors["context"].clone()).unwrap();
    let mut model: Model = serde_json::from_value(vectors["model"].clone()).unwrap();
    let mut config = HttpClientConfig::default();
    config.idle_timeout = None;
    let api = GoogleGenerativeAiApi::new(Arc::new(HttpClient::new(config)));
    // Neither a valid nor a malformed prefix is a confirmed JSON body without EOF.
    for chunk in ["2\r\n{}\r\n", "1\r\n{\r\n", ""] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        model.base_url = format!("http://{}", listener.local_addr().unwrap());
        let held = format!(
            "HTTP/1.1 429 Limited\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{chunk}"
        );
        let serve = async {
            let first = reply(&listener, &held).await;
            let second = reply(&listener, &success).await;
            (first, second)
        };
        let mut options = StreamOptions::default();
        options.api_key = Some("google-test-key".into());
        let calls = super::provider_retry::observe(case, &mut options);
        let mut stream = api.stream(&model, normalize_context(&context), options);
        let (_sockets, result) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(serve, async {
                while stream.next().await.is_some() {}
                stream.result().await
            })
        })
        .await
        .unwrap_or_else(|_| panic!("stalled with callbacks {:?}", calls.lock().unwrap()));
        assert_eq!(*calls.lock().unwrap(), expected_responses(case));
        assert_eq!(result.stop_reason, StopReason::Stop);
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
    let server = serve(case).await;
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

async fn google_error(
    response: ResponseTemplate,
    key: &str,
    bearer: &str,
    expected_requests: usize,
) -> ovo_ai::types::message::AssistantMessage {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/models/gemini-2.5-flash:streamGenerateContent"))
        .and(query_param("alt", "sse"))
        .respond_with(response)
        .mount(&server)
        .await;
    let vectors = vector("vectors/ai/google-stream.json");
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = server.uri();
    let api = GoogleGenerativeAiApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    let mut options = StreamOptions::default();
    options.api_key = Some("synthetic-base".into());
    options.headers = Some(serde_json::Map::from_iter([
        (
            "X-Goog-Api-Key".into(),
            Value::from(format!("{key}+suffix")),
        ),
        (
            "Authorization".into(),
            Value::from(format!("Bearer {bearer}+suffix")),
        ),
    ]));
    options.max_retries = Some(1);
    let callbacks = super::provider_retry::capture_callbacks(&mut options);
    let stream = api.stream(&model, normalize_context(&context), options);
    let projected = |value: &str| value.bytes().map(char::from).collect::<String>();
    let markers = [key, bearer, &projected(key), &projected(bearer)];
    let result = super::provider_retry::private_result(stream, &markers, &callbacks).await;
    let requests = server
        .received_requests()
        .await
        .unwrap_or_else(|| panic!("request recording disabled"));
    assert_eq!(requests.len(), expected_requests, "Google request count");
    for request in requests {
        assert!(
            request.headers["x-goog-api-key"] == format!("{key}+suffix"),
            "unexpected effective x-goog-api-key"
        );
        assert!(
            request.headers["authorization"] == format!("Bearer {bearer}+suffix"),
            "unexpected effective authorization"
        );
    }
    assert_eq!(
        result.stop_reason,
        ovo_ai::types::content::StopReason::Error,
        "expected a provider failure"
    );
    result
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key() {
    for idle in [None, Some(std::time::Duration::from_secs(30))] {
        let mut config = HttpClientConfig::default();
        config.idle_timeout = idle;
        let api = GoogleGenerativeAiApi::new(Arc::new(HttpClient::new(config)));
        super::provider_retry::body_schedules(&api, &vector("vectors/ai/google-stream.json")).await;
    }
    let key = format!("synthetic-key-{}", std::process::id());
    let bearer = format!("synthetic-bearer-{}", std::process::id());
    let response = ResponseTemplate::new(429)
        .insert_header("retry-after", "61")
        .set_body_json(
            serde_json::json!({"error":{"message":format!("busy {key}+suffix {bearer}+suffix")}}),
        );
    let result = google_error(response, &key, &bearer, 2).await;
    assert_eq!(
        result.error_message.as_deref(),
        Some(r#"{"error":{"message":"busy <redacted> <redacted>"}}"#)
    );
    let text =
        ResponseTemplate::new(400).set_body_string(format!("\u{feff}\u{feff}busy {key}+suffix"));
    let denial = google_error(text, &key, &bearer, 1).await;
    assert_eq!(
        denial.error_message.as_deref(),
        Some(r#"{"error":{"message":"busy <redacted>","code":400,"status":"Bad Request"}}"#)
    );
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_in_fetch_bytes() {
    for suffix in ['é', 'ñ', 'ü'] {
        let key = format!("synthetic-key-{}{suffix}", std::process::id());
        let bearer = format!("synthetic-bearer-{}{suffix}", std::process::id());
        let echo: String = format!("{key}+suffix {bearer}+suffix")
            .bytes()
            .map(char::from)
            .collect();
        let response = ResponseTemplate::new(429)
            .set_body_json(serde_json::json!({"error":{"message":format!("café {echo}")}}));
        let result = google_error(response, &key, &bearer, 2).await;
        assert_eq!(
            result.error_message.as_deref(),
            Some(r#"{"error":{"message":"café <redacted> <redacted>"}}"#)
        );
    }
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_in_header_names() {
    let api = GoogleGenerativeAiApi::new(Arc::new(HttpClient::default()));
    let vectors = vector("vectors/ai/google-stream.json");
    let marker = format!("name{}", std::process::id());
    let key = format!("{marker}Q");
    let sse = "data: {\"candidates\":[{\"finishReason\":\"STOP\"}]}\r\n\r\n";
    let mut reply =
        format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nX-{key}: foo\r\n")
            .into_bytes();
    reply.extend_from_slice(
        b"X-Detail: caf\xe9\r\nSet-Cookie: a\r\nSet-Cookie: b\r\nX-Repeat: a\r\nX-Repeat: b\r\n",
    );
    reply.extend_from_slice(format!("Content-Length: {}\r\n\r\n{sse}", sse.len()).as_bytes());
    let (calls, _) = super::provider_retry::header_callbacks(
        &api,
        &vectors,
        "x-goog-api-key",
        &key,
        &reply,
        &[&key],
    )
    .await;
    assert_eq!(calls.len(), 2);
    let sdk = &calls[1]["sdkHttpResponse"]["headers"];
    assert_eq!(sdk["x-repeat"], "a, b");
    assert_eq!(sdk["set-cookie"], "b");
    for headers in [
        &calls[1]["sdkHttpResponse"]["headers"],
        &calls[0]["headers"],
    ] {
        assert_eq!(headers["x-detail"], "café");
        assert!(
            !headers.to_string().contains(&marker),
            "normalized name leaked the key"
        );
    }
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_in_reason_phrase() {
    let api = GoogleGenerativeAiApi::new(Arc::new(HttpClient::default()));
    let vectors = vector("vectors/ai/google-stream.json");
    let key = format!("synthetic-reason-{}", std::process::id());
    let reply = format!(
        "HTTP/1.1 400 Denied {key}\r\nContent-Type: text/plain\r\nContent-Length: 4\r\n\r\nbusy"
    );
    let (calls, result) = super::provider_retry::header_callbacks(
        &api,
        &vectors,
        "x-goog-api-key",
        &key,
        reply.as_bytes(),
        &[&key],
    )
    .await;
    assert_eq!(
        calls.as_slice(),
        &[serde_json::json!({"status":400,"headers":{}})]
    );
    assert_eq!(
        result.error_message.as_deref(),
        Some(r#"{"error":{"message":"busy","code":400,"status":"Denied <redacted>"}}"#)
    );
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_after_disconnect() {
    let api = GoogleGenerativeAiApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    let vectors = vector("vectors/ai/google-stream.json");
    let result = super::provider_retry::interrupted_error(&api, &vectors, 2).await;
    let error = result.error_message.unwrap();
    assert!(error.contains("<redacted>") && !error.contains("retry delay"));
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_complete_boundary() {
    let key = format!("synthetic-boundary-{}", std::process::id());
    let body = "s".repeat(ovo_ai::http::client::MAX_ERROR_BODY_BYTES);
    let response = ResponseTemplate::new(400).set_body_raw(body.clone(), "text/plain");
    let bearer = format!("synthetic-bearer-{}", std::process::id());
    let result = google_error(response, &key, &bearer, 1).await;
    assert!(result.error_message.unwrap().contains(&body));
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_at_cut() {
    let key = format!("synthetic-cut-{}", std::process::id());
    let bearer = format!("synthetic-bearer-{}", std::process::id());
    for marker in [&key, &bearer] {
        for body in super::provider_retry::cut_echoes(marker) {
            let response = ResponseTemplate::new(400).set_body_raw(body, "text/plain");
            let result = google_error(response, &key, &bearer, 1).await;
            assert_eq!(
                result.error_message.as_deref(),
                Some(
                    r#"{"error":{"message":"response body exceeded 65536 bytes","code":400,"status":""}}"#
                )
            );
        }
    }
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_in_stream() {
    let key = format!("synthetic-stream-{}", std::process::id());
    let bearer = format!("synthetic-bearer-{}", std::process::id());
    let chunk = serde_json::json!({"responseId":format!("id-{bearer}+suffix"),"candidates":[{"finishReason": format!("{key}+suffix")}]});
    let response = ResponseTemplate::new(200)
        .insert_header("x-echo", format!("{bearer}+suffix"))
        .set_body_raw(format!("data: {chunk}\r\n\r\n"), "text/event-stream");
    let result = google_error(response, &key, &bearer, 1).await;
    assert_eq!(result.response_id.as_deref(), Some("id-<redacted>"));
    assert_eq!(result.raw_stop_reason.as_deref(), Some("<redacted>"));
    assert_eq!(
        result.error_message.as_deref(),
        Some("Unhandled stop reason: <redacted>")
    );
}

#[tokio::test]
async fn google_retry_error_redacts_effective_key_in_sse_error() {
    let key = format!("synthetic-sse-{}", std::process::id());
    let bearer = format!("synthetic-bearer-{}", std::process::id());
    let chunk = serde_json::json!({"error":{"code":429,"status":"busy","message":format!("{key}+suffix {bearer}+suffix")}});
    let response = ResponseTemplate::new(200)
        .set_body_raw(format!("data: {chunk}\r\n\r\n"), "text/event-stream");
    let result = google_error(response, &key, &bearer, 1).await;
    assert!(
        result
            .error_message
            .unwrap()
            .starts_with("got status: busy.")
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
