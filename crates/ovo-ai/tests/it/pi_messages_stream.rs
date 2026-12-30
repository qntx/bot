//! `AI-API-PI-MESSAGES` — streaming parity against the upstream dist
//! `stream`/`streamSimple`: serialized pi-messages SSE records are replayed
//! through a local server and the emitted events and final message are
//! compared with the mock-fetch capture.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use ovo_ai::api::pi_messages::PiMessagesApi;
use ovo_ai::auth::env::MapEnv;
use ovo_ai::auth::resolve::ApiKeyAuth;
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::{SimpleStreamOptions, StreamOptions};
use ovo_ai::provider::{
    ApiDispatch, ChatApi, Provider, ProviderAuth, ProviderSpec, create_provider,
};
use ovo_ai::stream::{AssistantMessageEvent, AssistantStream};
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::content::StopReason;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::{AssistantMessage, Message};
use ovo_ai::types::model::{AnyModel, Model, ThinkingLevel};
use ovo_testkit::support::{js_value_eq, vector};
use proptest::prelude::*;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn fixture(url: String) -> (PiMessagesApi, Model, Context, StreamOptions) {
    let vectors = vector("vectors/ai/pi-messages-stream.json");
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = url;
    let context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    let mut options = StreamOptions::default();
    options.api_key = Some(secrecy::SecretString::from(String::from("synthetic")));
    options.max_retries = Some(3);
    options.session_id = Some(String::from("session"));
    let api = PiMessagesApi::new(
        Arc::new(HttpClient::new(HttpClientConfig::default())),
        Arc::new(MapEnv::new([])),
    );
    (api, model, context, options)
}

async fn serve(response: ResponseTemplate) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(response)
        .mount(&server)
        .await;
    server
}

fn capture_hooks(options: &mut StreamOptions) -> Arc<Mutex<Vec<Value>>> {
    let hooks = Arc::new(Mutex::new(Vec::new()));
    let payloads = Arc::clone(&hooks);
    options.on_payload = Some(Arc::new(move |payload, _| {
        payloads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(payload.clone());
        Box::pin(async { None })
    }));
    let responses = Arc::clone(&hooks);
    options.on_response = Some(Arc::new(move |response, _| {
        let seen = Arc::clone(&responses);
        let record = json!([response.status, response.headers["x-trace"]]);
        Box::pin(async move {
            seen.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(record);
        })
    }));
    let seen = Arc::clone(&hooks);
    options.on_provider_stream_event = Some(Arc::new(move |event, _| {
        seen.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(event.clone());
        Box::pin(async {})
    }));
    hooks
}

pub(super) fn scrub_diagnostic_times(message: &mut Value) {
    let Some(Value::Array(diagnostics)) = message.get_mut("diagnostics") else {
        return;
    };
    for diagnostic in diagnostics {
        let Some(object) = diagnostic.as_object_mut() else {
            continue;
        };
        if object.contains_key("timestamp") {
            object.insert(String::from("timestamp"), Value::from(0));
        }
        if let Some(Value::Object(details)) = object.get_mut("details")
            && details.contains_key("timestampMs")
        {
            details.insert(String::from("timestampMs"), Value::from(0));
        }
        if let Some(Value::Object(error)) = object.get_mut("error") {
            error.shift_remove("stack");
        }
    }
}

fn replace_strings(value: &mut Value, needle: &str, replacement: &str) {
    match value {
        Value::String(text) => *text = text.replace(needle, replacement),
        Value::Array(entries) => entries.iter_mut().for_each(|entry| {
            replace_strings(entry, needle, replacement);
        }),
        Value::Object(entries) => entries.values_mut().for_each(|entry| {
            replace_strings(entry, needle, replacement);
        }),
        _ => {}
    }
}

fn rewrite_diagnostic_url(value: &mut Value, base_url: &str) {
    if let Some(Value::Array(diagnostics)) = value.get_mut("diagnostics") {
        for diagnostic in diagnostics {
            if let Some(Value::Object(details)) = diagnostic
                .as_object_mut()
                .and_then(|diagnostic| diagnostic.get_mut("details"))
                && details.get("url").and_then(Value::as_str)
                    == Some("https://radius.example.test/messages")
            {
                details.insert(
                    String::from("url"),
                    Value::from(format!("{base_url}/messages")),
                );
            }
        }
    }
}

fn engine_error_text(expected: &Value) -> bool {
    expected
        .as_str()
        .is_some_and(|text| text.contains("in JSON at position"))
}

async fn collect_replay(mut stream: AssistantStream) -> (Vec<Value>, Value) {
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        let block_index = match &event {
            AssistantMessageEvent::TextStart { content_index }
            | AssistantMessageEvent::TextDelta { content_index, .. }
            | AssistantMessageEvent::TextEnd { content_index, .. }
            | AssistantMessageEvent::ThinkingStart { content_index }
            | AssistantMessageEvent::ThinkingDelta { content_index, .. }
            | AssistantMessageEvent::ThinkingEnd { content_index, .. }
            | AssistantMessageEvent::ToolcallStart { content_index }
            | AssistantMessageEvent::ToolcallDelta { content_index, .. }
            | AssistantMessageEvent::ToolcallEnd { content_index, .. } => Some(*content_index),
            _ => None,
        };
        let mut value = json!(event);
        match event {
            AssistantMessageEvent::Error { .. } => {
                value
                    .as_object_mut()
                    .unwrap_or_else(|| panic!("event serialization is an object"))
                    .shift_remove("errorMessage");
            }
            AssistantMessageEvent::TextEnd { content_index, .. } => {
                if let ovo_ai::types::content::AssistantContentBlock::Text(block) =
                    &stream.partial().content[content_index]
                    && let Some(signature) = &block.text_signature
                {
                    value["contentSignature"] = json!(signature);
                }
            }
            AssistantMessageEvent::ThinkingEnd { content_index, .. } => {
                if let ovo_ai::types::content::AssistantContentBlock::Thinking(block) =
                    &stream.partial().content[content_index]
                {
                    if let Some(signature) = &block.thinking_signature {
                        value["contentSignature"] = json!(signature);
                    }
                    if let Some(redacted) = block.redacted {
                        value["redacted"] = json!(redacted);
                    }
                }
            }
            AssistantMessageEvent::ToolcallStart { content_index } => {
                if let ovo_ai::types::content::AssistantContentBlock::ToolCall(block) =
                    &stream.partial().content[content_index]
                {
                    value["id"] = json!(block.id);
                    value["toolName"] = json!(block.name);
                }
            }
            _ => {}
        }
        if let Some(content_index) = block_index {
            value["block"] = json!(stream.partial().content[content_index]);
        }
        events.push(value);
    }
    let mut message = json!(Message::Assistant(Box::new(stream.result().await)));
    for key in ["timestamp", "durationMs"] {
        message
            .as_object_mut()
            .unwrap_or_else(|| panic!("message serialization is an object"))
            .shift_remove(key);
    }
    (events, message)
}

fn expected_message(case: &Value, base_url: &str, status: u16) -> Value {
    let mut expected = case["message"].clone();
    // pi does not redact provider-controlled error text; ovo does. The
    // fixture key is the ordinary ASCII token `synthetic`, so the
    // structured denial that echoes it differs exactly by the redaction.
    replace_strings(&mut expected, "synthetic", "<redacted>");
    if let Some(phrase) = case.get("statusText").and_then(Value::as_str)
        && let Some(canonical) = reqwest::StatusCode::from_u16(status)
            .ok()
            .and_then(|status| status.canonical_reason())
        && phrase != canonical
    {
        // Wiremock writes the canonical reason. The separate customStatus
        // replay sends a noncanonical reason on a raw socket.
        replace_strings(&mut expected, phrase, canonical);
    }
    rewrite_diagnostic_url(&mut expected, base_url);
    expected
}

/// parity: AI-API-PI-MESSAGES
#[tokio::test]
async fn pi_messages_stream_replays_upstream_events() {
    let vectors = vector("vectors/ai/pi-messages-stream.json");
    let cases = vectors["cases"].as_array().unwrap();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let status = u16::try_from(case["status"].as_u64().unwrap_or(200)).unwrap();
        let server = serve(
            ResponseTemplate::new(status)
                .insert_header("x-trace", "seen")
                .set_body_raw(case["body"].as_str().unwrap(), "text/event-stream"),
        )
        .await;
        let (api, model, context, mut options) = fixture(server.uri());
        let hooks = capture_hooks(&mut options);
        let stream = if case["simple"] == true {
            let mut simple = SimpleStreamOptions::default();
            simple.base = options;
            simple.reasoning = Some(ThinkingLevel::High);
            simple.tool_choice = Some(ovo_ai::types::tool::ToolChoice::Auto);
            api.stream_simple(&model, normalize_context(&context), simple)
        } else {
            api.stream(&model, normalize_context(&context), options)
        };
        let (events, mut message) = collect_replay(stream).await;
        if name == "server-error-without-message" {
            // OVO-019: AssistantMessageEvent::Error carries a String, so the
            // absent upstream errorMessage becomes empty text before the fold.
            assert_eq!(message["errorMessage"], Value::from(""));
            message
                .as_object_mut()
                .unwrap()
                .shift_remove("errorMessage");
        }
        let mut expected_message = expected_message(case, &server.uri(), status);
        scrub_diagnostic_times(&mut message);
        scrub_diagnostic_times(&mut expected_message);
        if let Some(object) = expected_message
            .get_mut("diagnostics")
            .and_then(Value::as_array_mut)
        {
            for diagnostic in object {
                if let Some(error) = diagnostic
                    .as_object_mut()
                    .and_then(|diagnostic| diagnostic.get_mut("error"))
                    .and_then(Value::as_object_mut)
                {
                    error.shift_remove("stack");
                }
            }
        }
        if engine_error_text(expected_message.get("errorMessage").unwrap_or(&Value::Null)) {
            assert!(
                message["errorMessage"]
                    .as_str()
                    .is_some_and(|text| !text.is_empty()),
                "{name}: empty engine error"
            );
            message["errorMessage"] = Value::from("<engine-error-text>");
            expected_message["errorMessage"] = Value::from("<engine-error-text>");
        }
        assert_eq!(events, *case["events"].as_array().unwrap(), "{name}");
        assert!(
            js_value_eq(&message, &expected_message),
            "{name}: message\n  got:  {message}\n  want: {expected_message}"
        );
        assert_eq!(json!(*hooks.lock().unwrap()), case["hooks"], "{name}");
        let requests = server.received_requests().await.unwrap();
        let expected = case["requests"].as_array().unwrap();
        assert_eq!(requests.len(), 1, "{name}: send_single retries nothing");
        assert_eq!(expected.len(), 1);
        let request = &requests[0];
        assert_eq!(request.method.as_str(), expected[0]["method"], "{name}");
        assert_eq!(request.url.path(), expected[0]["path"], "{name}");
        assert_eq!(
            request.body,
            expected[0]["body"].as_str().unwrap().as_bytes(),
            "{name}"
        );
        for (key, value) in expected[0]["headers"].as_object().unwrap() {
            assert_eq!(
                request.headers[key].to_str().unwrap(),
                value,
                "{name}: {key}"
            );
        }
    }
}

// Wiremock always writes the canonical reason, so send this status line directly.
#[tokio::test]
async fn pi_messages_replays_custom_status_text() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let vectors = vector("vectors/ai/pi-messages-stream.json");
    let case = &vectors["customStatus"];
    let status = case["status"].as_u64().unwrap();
    let phrase = case["statusText"].as_str().unwrap();
    let body = case["body"].as_str().unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let (api, model, context, options) =
        fixture(format!("http://{}", listener.local_addr().unwrap()));
    let stream = api.stream(&model, normalize_context(&context), options);
    let response = format!(
        "HTTP/1.1 {status} {phrase}\r\nContent-Length: {}\r\nx-trace: seen\r\n\r\n{body}",
        body.len()
    );
    tokio::time::timeout(Duration::from_secs(5), async {
        let (mut socket, _) = listener.accept().await.unwrap();
        socket.read_exact(&mut [0; 4]).await.unwrap();
        socket.write_all(response.as_bytes()).await.unwrap();
        let message = stream.result().await;
        assert_eq!(message.stop_reason, StopReason::Error);
        assert_eq!(
            message.error_message.as_deref(),
            case["message"]["errorMessage"].as_str()
        );
        let diagnostic = message
            .diagnostics
            .as_ref()
            .and_then(|diagnostics| diagnostics.first())
            .unwrap_or_else(|| panic!("missing response diagnostic"));
        let details = diagnostic.details.as_ref().unwrap();
        assert_eq!(details["statusText"].as_str(), Some(phrase));
    })
    .await
    .unwrap();
}

fn contains_string(value: &Value, needle: &str) -> bool {
    match value {
        Value::String(text) => text.contains(needle),
        Value::Array(entries) => entries.iter().any(|entry| contains_string(entry, needle)),
        Value::Object(entries) => entries
            .iter()
            .any(|(key, entry)| key.contains(needle) || contains_string(entry, needle)),
        _ => false,
    }
}

#[tokio::test]
async fn pi_messages_redacts_before_diagnostics_and_truncation() {
    let server = serve(ResponseTemplate::new(401).set_body_string(
        r#"{"error":{"message":"Bearer synthetic and other-credential","code":"synthetic"}}"#,
    ))
    .await;
    let (api, model, context, mut options) = fixture(server.uri());
    options.headers = Some(
        json!({"x-api-key": "other-credential"})
            .as_object()
            .unwrap()
            .clone(),
    );
    let message = api
        .stream(&model, normalize_context(&context), options)
        .result()
        .await;
    let value = json!(message);
    assert!(!contains_string(&value, "synthetic"), "{value}");
    assert!(!contains_string(&value, "other-credential"), "{value}");
    assert!(contains_string(&value, "<redacted>"), "{value}");

    let padding = "a".repeat(8185);
    let truncation_server = serve(
        ResponseTemplate::new(401)
            .set_body_string(format!("{padding}Bearer syntheticzzzzzzzzzzzzzzzzzzzz")),
    )
    .await;
    let (truncation_api, truncation_model, truncation_context, truncation_options) =
        fixture(truncation_server.uri());
    let truncated_message = truncation_api
        .stream(
            &truncation_model,
            normalize_context(&truncation_context),
            truncation_options,
        )
        .result()
        .await;
    let diagnostic = truncated_message
        .diagnostics
        .as_ref()
        .and_then(|diagnostics| diagnostics.first())
        .unwrap_or_else(|| panic!("missing response diagnostic"));
    let body = diagnostic.details.as_ref().unwrap()["body"]
        .as_str()
        .unwrap_or_default();
    assert_eq!(
        body,
        format!("{}<redact…", "a".repeat(8185)),
        "redaction must happen before the UTF-16 truncation"
    );
}

#[tokio::test]
async fn sanitized_failures_keep_live_recovery_decisions_only() {
    for (text, key, retry, overflow) in [
        ("billing: overloaded", "billing", false, false),
        ("overloaded", "overloaded", true, false),
        ("prompt is too long", "prompt is too long", false, true),
        ("rate limit: prompt is too long", "rate limit", true, false),
    ] {
        let response = ResponseTemplate::new(400).set_body_json(json!({"error":{"message":text}}));
        let server = serve(response).await;
        let (api, model, context, mut options) = fixture(server.uri());
        options.api_key = Some(secrecy::SecretString::from(key.to_owned()));
        let message = api
            .stream(&model, normalize_context(&context), options)
            .result()
            .await;
        assert_eq!(ovo_ai::retry::is_retryable_assistant_error(&message), retry);
        assert_eq!(
            ovo_ai::overflow::is_context_overflow(&message, None),
            overflow
        );
        let wire = json!(message);
        assert!(!wire.to_string().contains(key));
        assert!(wire.get("errorClassification").is_none());
        assert!(
            serde_json::from_value::<AssistantMessage>(wire)
                .expect("message")
                .error_classification
                .is_none()
        );
    }
}

#[tokio::test]
async fn pi_error_selection_precedes_redaction() {
    for key in ["error", "message", "code"] {
        let response = ResponseTemplate::new(401).set_body_string(
            r#"{"error":{"message":"permission denied","code":"perm","source":"validator"}}"#,
        );
        let server = serve(response).await;
        let (api, model, context, mut options) = fixture(server.uri());
        options.api_key = Some(secrecy::SecretString::from(key.to_owned()));
        let message = api
            .stream(&model, normalize_context(&context), options)
            .result()
            .await;
        let expected = "401 Unauthorized: permission denied (perm)";
        assert_eq!(message.error_message.as_deref(), Some(expected), "{key}");
        let diagnostic = &json!(message)["diagnostics"][0];
        assert_eq!(diagnostic["error"]["message"], expected);
        assert_eq!(diagnostic["error"]["code"], "perm");
        let details = &diagnostic["details"];
        assert!(details.get("body").is_none());
        let mut error = json!({"message":"permission denied","code":"perm","source":"validator"});
        if let Some(value) = error.as_object_mut().unwrap().shift_remove(key) {
            error["<redacted>"] = value;
        }
        assert_eq!(details["error"], error, "{key}");
    }
}

async fn depth_response(response: ResponseTemplate, delete: bool) -> AssistantMessage {
    let server = serve(response).await;
    let (api, model, context, mut options) = fixture(server.uri());
    if delete {
        options.headers = Some(Map::from_iter([("authorization".into(), Value::Null)]));
    }
    let message = api
        .stream(&model, normalize_context(&context), options)
        .result()
        .await;
    let requests = server
        .received_requests()
        .await
        .unwrap_or_else(|| panic!("missing request capture"));
    let headers = &requests[0].headers;
    assert_eq!(
        headers.contains_key("authorization"),
        !delete,
        "authorization deletion on the wire"
    );
    assert!(
        !headers.contains_key("api-key") && !headers.contains_key("x-api-key"),
        "unexpected additional key header"
    );
    message
}

#[tokio::test]
async fn pi_escape_depth_is_independent_of_headers() {
    for delete in [true, false] {
        for count in [128, 256] {
            let id = format!("{}u0041", "\\".repeat(count));
            let body = format!("prefix {id} suffix");
            let done = json!({
                "type": "done", "reason": "stop", "responseId": id,
                "usage": ovo_ai::types::usage::Usage::default()
            });
            let events = sse_records(&[r#"{"type":"start"}"#, &done.to_string()]);
            let terminal = depth_response(
                ResponseTemplate::new(200).set_body_raw(events, "text/event-stream"),
                delete,
            )
            .await;
            let error =
                depth_response(ResponseTemplate::new(401).set_body_string(&body), delete).await;
            let expected = if count == 128 {
                (id.as_str(), body.as_str())
            } else {
                ("<redacted>", "<redacted>")
            };
            assert_eq!(
                (
                    terminal.response_id.as_deref().unwrap(),
                    response_body_detail(&error)
                ),
                expected,
                "delete={delete}, count={count}"
            );
        }
    }
}

async fn unauthorized_message(body: String) -> AssistantMessage {
    let server = serve(ResponseTemplate::new(401).set_body_string(body)).await;
    let (api, model, context, options) = fixture(server.uri());
    api.stream(&model, normalize_context(&context), options)
        .result()
        .await
}

fn response_body_detail(message: &AssistantMessage) -> &str {
    message
        .diagnostics
        .as_ref()
        .and_then(|diagnostics| diagnostics.first())
        .and_then(|diagnostic| diagnostic.details.as_ref())
        .and_then(|details| details["body"].as_str())
        .unwrap_or_default()
}

#[tokio::test]
async fn pi_messages_error_body_transport_cap_boundary() {
    let exact = "a".repeat(65_536);
    let message = unauthorized_message(exact.clone()).await;
    assert!(
        message
            .error_message
            .as_deref()
            .is_some_and(|error| error.ends_with(&exact)),
        "exactly capped bodies remain visible"
    );
    assert!(response_body_detail(&message).ends_with('…'));

    for (name, body) in [
        ("one-past-cap", "a".repeat(65_537)),
        (
            "secret-crosses-cap",
            format!("{}synthetic", " ".repeat(65_528)),
        ),
    ] {
        assert_eq!(body.len(), 65_537, "{name}");
        let capped = unauthorized_message(body).await;
        assert_eq!(
            capped.error_message.as_deref(),
            Some("401 Unauthorized: response body exceeded 65536 bytes"),
            "{name}"
        );
        assert_eq!(
            response_body_detail(&capped),
            "response body exceeded 65536 bytes",
            "{name}"
        );
        let serialized = json!(capped).to_string();
        assert!(!serialized.contains("synthetic"), "{name}: {serialized}");
        assert!(!serialized.contains("syntheti"), "{name}: {serialized}");
    }
}

#[tokio::test]
async fn pi_messages_error_body_redacts_before_diagnostic_utf16_cut() {
    let body = format!("{}Bearer syntheticzzzz", "a".repeat(8185));
    let message = unauthorized_message(body).await;
    let serialized = json!(message).to_string();
    assert!(!serialized.contains("synthetic"), "{serialized}");
    assert!(response_body_detail(&message).ends_with('…'));
}

#[tokio::test]
async fn proxy_password_is_removed_before_the_diagnostic_cut() {
    let marker = format!("OvoProxy{}", std::process::id());
    let body = format!("{}{marker}-suffix", "a".repeat(8192 - marker.len()));
    let proxy = serve(ResponseTemplate::new(407).set_body_string(body)).await;
    let (_, model, context, options) = fixture("http://127.0.0.1:0".to_owned());
    let mut config = HttpClientConfig::default();
    let url = format!("http://user:{marker}-suffix@{}", proxy.address());
    config.env = Some(std::iter::once(("HTTP_PROXY".to_owned(), Value::from(url))).collect());
    let api = PiMessagesApi::new(Arc::new(HttpClient::new(config)), Arc::new(MapEnv::new([])));
    let message = api
        .stream(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_eq!(proxy.received_requests().await.unwrap_or_default().len(), 1);
    assert!(!json!(message).to_string().contains(&marker));
    assert!(response_body_detail(&message).ends_with("<redacted>"));
}

#[tokio::test]
async fn pi_messages_json_error_body_with_escaped_secret_is_withheld() {
    let message = unauthorized_message(r#"{"error":"synth\u0065tic"}"#.to_owned()).await;
    assert_eq!(
        message.error_message.as_deref(),
        Some("401 Unauthorized: <redacted>"),
        "the structured error message is redacted, the body fallback withheld"
    );
    let serialized = json!(message).to_string();
    assert!(!serialized.contains("synthetic"), "{serialized}");
    assert!(!serialized.contains("synth"), "{serialized}");
}

enum SocketEnd {
    Close,
    KeepOpen,
    ChunkTerminatorAfter(Duration),
}

async fn raw_response_message(response: &[u8], end: SocketEnd) -> AssistantMessage {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|error| panic!("bind local listener: {error}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("local listener address: {error}"));
    let (api, model, context, options) = fixture(format!("http://{address}"));
    let stream = api.stream(&model, normalize_context(&context), options);
    tokio::time::timeout(Duration::from_secs(5), async {
        let (mut socket, _) = listener
            .accept()
            .await
            .unwrap_or_else(|error| panic!("accept local connection: {error}"));
        socket
            .read_exact(&mut [0; 4])
            .await
            .unwrap_or_else(|error| panic!("read local request: {error}"));
        socket
            .write_all(response)
            .await
            .unwrap_or_else(|error| panic!("write local response: {error}"));
        match end {
            SocketEnd::Close => drop(socket),
            SocketEnd::KeepOpen => {}
            SocketEnd::ChunkTerminatorAfter(delay) => {
                tokio::time::sleep(delay).await;
                socket
                    .write_all(b"0\r\n\r\n")
                    .await
                    .unwrap_or_else(|error| panic!("write chunk terminator: {error}"));
            }
        }
        stream.result().await
    })
    .await
    .unwrap_or_else(|error| panic!("raw response exchange timed out: {error}"))
}

fn raw_fixed_length_response(body_len: usize, declared_len: usize) -> Vec<u8> {
    let mut response = format!(
        "HTTP/1.1 401 Unauthorized\r\nContent-Length: {declared_len}\r\nConnection: close\r\n\r\n"
    )
    .into_bytes();
    response.extend(vec![b'a'; body_len]);
    response
}

fn assert_transport_failure_without_body(message: &AssistantMessage, name: &str) {
    assert_eq!(message.stop_reason, StopReason::Error, "{name}");
    let error = message.error_message.as_deref().unwrap_or_default();
    assert!(
        !error.contains("response body exceeded 65536 bytes"),
        "{name}: incomplete body must not be over-cap: {error}"
    );
    assert!(
        !error.contains("401 Unauthorized"),
        "{name}: no part of the body or status line: {error}"
    );
    assert!(
        !error.contains("aaaa"),
        "{name}: no part of the body: {error}"
    );
    assert!(
        message.diagnostics.is_none(),
        "{name}: transport failure carries no response diagnostic"
    );
}

#[tokio::test]
async fn pi_messages_raw_socket_body_boundaries() {
    let exact = raw_fixed_length_response(65_536, 65_536);
    let exact_message = raw_response_message(&exact, SocketEnd::Close).await;
    assert!(
        exact_message
            .error_message
            .as_deref()
            .is_some_and(|error| error.contains(&"a".repeat(100))),
        "exactly 65536 bytes is a complete visible body: {:?}",
        exact_message.error_message
    );

    let over = raw_fixed_length_response(65_537, 65_537);
    let over_message = raw_response_message(&over, SocketEnd::Close).await;
    assert_eq!(
        over_message.error_message.as_deref(),
        Some("401 Unauthorized: response body exceeded 65536 bytes"),
        "65537 bytes is over-cap"
    );

    let closed = raw_fixed_length_response(65_536, 65_537);
    let closed_message = raw_response_message(&closed, SocketEnd::Close).await;
    assert_transport_failure_without_body(&closed_message, "content-length closed early");

    let mut chunked =
        b"HTTP/1.1 401 Unauthorized\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            .to_vec();
    chunked.extend(format!("{:x}\r\n", 65_536).into_bytes());
    chunked.extend(vec![b'a'; 65_536]);
    chunked.extend(b"\r\n");
    let chunked_message = raw_response_message(&chunked, SocketEnd::Close).await;
    assert_transport_failure_without_body(&chunked_message, "chunked closed without terminator");

    let expected = format!("401 Unauthorized: {}", "a".repeat(65_536));
    for delay in [Duration::ZERO, Duration::from_millis(1_500)] {
        let message = raw_response_message(&chunked, SocketEnd::ChunkTerminatorAfter(delay)).await;
        let text = message.error_message.as_deref().unwrap_or_default();
        assert_eq!(text.len(), expected.len(), "body length after {delay:?}");
        assert_eq!(text, expected, "complete chunked body after {delay:?}");
    }
}

#[tokio::test]
async fn pi_messages_secret_crossing_cap_is_never_partial() {
    let mut response =
        b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 65537\r\nConnection: close\r\n\r\n".to_vec();
    response.extend(vec![b' '; 65_528]);
    response.extend(b"synthetic");
    let message = raw_response_message(&response, SocketEnd::Close).await;
    assert_eq!(
        message.error_message.as_deref(),
        Some("401 Unauthorized: response body exceeded 65536 bytes")
    );
    let serialized = json!(message).to_string();
    assert!(!serialized.contains("synthetic"), "{serialized}");
    assert!(!serialized.contains("syntheti"), "{serialized}");
}

fn sse_records(records: &[&str]) -> String {
    let mut body = String::new();
    for record in records {
        body.push_str("data: ");
        body.push_str(record);
        body.push_str("\r\n\r\n");
    }
    body
}

fn unicode_escape(character: char) -> String {
    format!("\\u{:04x}", character as u32)
}

fn json_string_spelling(secret: &str, escapes: &[bool]) -> String {
    let mut out = String::new();
    for (index, character) in secret.chars().enumerate() {
        if escapes.get(index).copied().unwrap_or(false) {
            out.push_str(&unicode_escape(character));
        } else {
            match character {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                character if character.is_control() => {
                    out.push_str(&unicode_escape(character));
                }
                character => out.push(character),
            }
        }
    }
    out
}

fn unescape_json_level(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut index = 0;
    while let Some(&current) = chars.get(index) {
        if current != '\\' {
            out.push(current);
            index += 1;
            continue;
        }
        if let Some((decoded, consumed)) = decode_json_escape(&chars, index) {
            out.push(decoded);
            index += consumed;
            continue;
        }
        out.push('\\');
        index += 1;
    }
    out
}

fn decode_json_escape(chars: &[char], start: usize) -> Option<(char, usize)> {
    let simple = match chars.get(start + 1)? {
        '"' => '"',
        '\\' => '\\',
        '/' => '/',
        'b' => '\u{0008}',
        'f' => '\u{000C}',
        'n' => '\n',
        'r' => '\r',
        't' => '\t',
        'u' => return decode_unicode_escape(chars, start),
        _ => return None,
    };
    Some((simple, 2))
}

fn decode_unicode_escape(chars: &[char], start: usize) -> Option<(char, usize)> {
    let value = hex4(chars, start + 2)?;
    if (0xDC00..0xE000).contains(&value) {
        return Some(('\u{FFFD}', 6));
    }
    if !(0xD800..0xE000).contains(&value) {
        return char::from_u32(value).map(|character| (character, 6));
    }
    low_surrogate_escape(chars, start).map_or(Some(('\u{FFFD}', 6)), |low| {
        let combined = 0x1_0000 + ((value - 0xD800) << 10) + (low - 0xDC00);
        char::from_u32(combined).map(|character| (character, 12))
    })
}

fn low_surrogate_escape(chars: &[char], start: usize) -> Option<u32> {
    if chars.get(start + 6) != Some(&'\\') || chars.get(start + 7) != Some(&'u') {
        return None;
    }
    let low = hex4(chars, start + 8)?;
    (0xDC00..0xE000).contains(&low).then_some(low)
}

fn hex4(chars: &[char], start: usize) -> Option<u32> {
    let mut value = 0u32;
    for offset in 0..4 {
        let digit = chars.get(start + offset)?.to_digit(16)?;
        value = (value << 4) | digit;
    }
    Some(value)
}

fn assert_secret_free_text(text: &str, secret: &str, path: &str, depth: usize) {
    assert!(
        !text.contains(secret),
        "{path}: credential is visible in {text}"
    );
    let mut probe = text.to_owned();
    for level in 1..=8 {
        let unescaped = unescape_json_level(&probe);
        if unescaped == probe {
            break;
        }
        assert!(
            !unescaped.contains(secret),
            "{path}: credential is visible after {level} unescape levels in {text}"
        );
        probe = unescaped;
    }
    if depth > 0
        && let Ok(decoded) = serde_json::from_str::<Value>(text)
    {
        assert_secret_free_value(&decoded, secret, path, depth - 1);
    }
}

fn assert_secret_free_value(value: &Value, secret: &str, path: &str, depth: usize) {
    match value {
        Value::String(text) => assert_secret_free_text(text, secret, path, depth),
        Value::Array(entries) => {
            for (index, entry) in entries.iter().enumerate() {
                assert_secret_free_value(entry, secret, &format!("{path}/{index}"), depth);
            }
        }
        Value::Object(entries) => {
            for (key, entry) in entries {
                assert_secret_free_text(key, secret, &format!("{path}/<key>"), depth);
                assert_secret_free_value(entry, secret, &format!("{path}/{key}"), depth);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

fn quoted_debug_strings(debug: &str) -> Vec<String> {
    let bytes = debug.as_bytes();
    let mut strings = Vec::new();
    let mut start = 0;
    while start < bytes.len() {
        if bytes[start] != b'"' {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        let mut escaped = false;
        while end < bytes.len() {
            if escaped {
                escaped = false;
            } else if bytes[end] == b'\\' {
                escaped = true;
            } else if bytes[end] == b'"' {
                break;
            }
            end += 1;
        }
        if end < bytes.len()
            && let Ok(text) = serde_json::from_str::<String>(&debug[start..=end])
        {
            strings.push(text);
        }
        start = end.saturating_add(1);
    }
    strings
}

pub(super) fn assert_secret_free(
    message: &(impl serde::Serialize + std::fmt::Debug),
    secret: &str,
) {
    let serialized = json!(message).to_string();
    assert!(
        !serialized.contains(secret),
        "serialized message contains the credential: {serialized}"
    );
    let decoded: Value = serde_json::from_str(&serialized)
        .unwrap_or_else(|error| panic!("message serialization is not JSON: {error}"));
    assert_secret_free_value(&decoded, secret, "message", 4);
    let debug = format!("{message:?}");
    assert!(
        !debug.contains(secret),
        "debug message contains the credential: {debug}"
    );
    for text in quoted_debug_strings(&debug) {
        assert_secret_free_text(&text, secret, "debug", 4);
    }
}

async fn check_error_stream(mut stream: AssistantStream, secret: &str) -> AssistantMessage {
    assert_secret_free(stream.partial(), secret);
    while let Some(event) = stream.next().await {
        assert_secret_free(&event, secret);
        assert_secret_free(stream.partial(), secret);
    }
    let message = stream.result().await;
    assert_eq!(
        message.stop_reason,
        StopReason::Error,
        "provider failure classification"
    );
    assert_secret_free(&message, secret);
    message
}

async fn message_with_secret_response(
    secret: &str,
    response: ResponseTemplate,
) -> AssistantMessage {
    let server = serve(response).await;
    let (api, model, context, mut options) = fixture(server.uri());
    options.api_key = Some(secrecy::SecretString::from(secret.to_owned()));
    let stream = api.stream(&model, normalize_context(&context), options);
    let message = check_error_stream(stream, secret).await;
    let requests = server
        .received_requests()
        .await
        .unwrap_or_else(|| panic!("missing request capture"));
    assert_eq!(requests.len(), 1, "gateway failures must not retry");
    message
}

async fn message_with_secret_raw_response(secret: &str, response: &[u8]) -> AssistantMessage {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|error| panic!("bind local listener: {error}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("local listener address: {error}"));
    let (api, model, context, mut options) = fixture(format!("http://{address}"));
    options.api_key = Some(secrecy::SecretString::from(secret.to_owned()));
    let stream = api.stream(&model, normalize_context(&context), options);
    tokio::time::timeout(Duration::from_secs(5), async {
        let (mut socket, _) = listener
            .accept()
            .await
            .unwrap_or_else(|error| panic!("accept local connection: {error}"));
        socket
            .read_exact(&mut [0; 4])
            .await
            .unwrap_or_else(|error| panic!("read local request: {error}"));
        socket
            .write_all(response)
            .await
            .unwrap_or_else(|error| panic!("write local response: {error}"));
        check_error_stream(stream, secret).await
    })
    .await
    .unwrap_or_else(|error| panic!("raw response exchange timed out: {error}"))
}

fn latin1_bytes(text: &str) -> Vec<u8> {
    text.chars()
        .map(|character| u8::try_from(character as u32).unwrap_or(b'?'))
        .collect()
}

async fn run_secret_property(secret: &str, escapes: &[bool]) {
    let spelling = json_string_spelling(secret, escapes);
    let object_error =
        format!(r#"{{"error":{{"message":"{spelling}","code":"perm"}},"{spelling}":"top-level"}}"#);
    let string_error = format!(r#"{{"error":"{spelling}","{spelling}":"top-level"}}"#);
    let refused_number = format!(r#"{{"error":"{spelling}","n":1e400}}"#);
    let mut refused_nesting = String::new();
    for _ in 0..130 {
        refused_nesting.push('[');
    }
    refused_nesting.push('"');
    refused_nesting.push_str(&spelling);
    refused_nesting.push('"');
    for _ in 0..130 {
        refused_nesting.push(']');
    }
    for body in [object_error, string_error, refused_number, refused_nesting] {
        let message =
            message_with_secret_response(secret, ResponseTemplate::new(401).set_body_string(body))
                .await;
        assert!(
            message
                .error_message
                .as_deref()
                .is_some_and(|error| error.starts_with("401 Unauthorized: ")),
            "{}",
            message.error_message.as_deref().unwrap_or_default()
        );
    }

    let usage = r#"{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}}"#;
    let terminal = format!(
        r#"{{"type":"error","reason":"error","usage":{usage},"responseId":"{spelling}","responseModel":"{spelling}","providerThinkingLevel":"{spelling}","errorMessage":"{spelling}","rewrite":{{"policyId":"{spelling}","policyVersion":2,"changed":true,"tokenCountChange":0,"messageCountChange":0,"systemPromptChanged":false}}}}"#
    );
    let terminal_message = message_with_secret_response(
        secret,
        ResponseTemplate::new(200).set_body_raw(
            sse_records(&[r#"{"type":"start"}"#, &terminal]),
            "text/event-stream",
        ),
    )
    .await;
    assert_eq!(
        terminal_message.provider_thinking_level.as_deref(),
        Some("<redacted>"),
        "{terminal_message:?}"
    );
    assert_eq!(
        terminal_message.error_message.as_deref(),
        Some("<redacted>"),
        "{terminal_message:?}"
    );

    let mut nested = format!(r#""{spelling}""#);
    for wraps in 0..=3 {
        let invalid_reason =
            format!(r#"{{"type":"error","reason":{nested},"usage":{usage},"errorMessage":"x"}}"#);
        let invalid_index =
            format!(r#"{{"type":"text_delta","contentIndex":{nested},"delta":"x"}}"#);
        for (body, expected) in [
            (
                sse_records(&[r#"{"type":"start"}"#, &invalid_reason]),
                "unknown variant",
            ),
            (
                sse_records(&[
                    r#"{"type":"start"}"#,
                    r#"{"type":"text_start","contentIndex":0}"#,
                    &invalid_index,
                ]),
                "Invalid contentIndex",
            ),
        ] {
            let message = message_with_secret_response(
                secret,
                ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"),
            )
            .await;
            assert!(
                message.error_message.as_deref().is_some_and(
                    |error| error.contains(expected) || (wraps > 0 && error == "<redacted>")
                ),
                "{}",
                message.error_message.as_deref().unwrap_or_default()
            );
        }
        nested = Value::String(nested).to_string();
    }

    for phrase in [latin1_bytes(secret), {
        let mut json_phrase = b"\"".to_vec();
        json_phrase.extend(latin1_bytes(&spelling));
        json_phrase.push(b'"');
        json_phrase
    }] {
        let mut response = b"HTTP/1.1 401 ".to_vec();
        response.extend(&phrase);
        response.extend(b"\r\nContent-Length: 6\r\nConnection: close\r\n\r\ndenied");
        let message = message_with_secret_raw_response(secret, &response).await;
        assert!(
            message
                .error_message
                .as_deref()
                .is_some_and(|error| error.starts_with("401 ") && error.ends_with("denied")),
            "{}",
            message.error_message.as_deref().unwrap_or_default()
        );
    }
}

fn secret_and_escapes() -> impl Strategy<Value = (String, Vec<bool>)> {
    (
        "[a-z0-9]{2,8}",
        "[a-z0-9]{1,4}",
        prop::collection::vec(any::<bool>(), 32),
    )
        .prop_map(|(head, tail, escapes)| (format!("{head}\"\\é{tail}"), escapes))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]
    #[test]
    fn numeric_echoes_in_provider_diagnostics_stay_private(offset in any::<u32>()) {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        // The odd integer is stored exactly but rounds down on the JS wire.
        let wire = (1_u64 << 53) + 4 * u64::from(offset);
        let exact = wire + 1;
        for marker in [wire, exact] {
            let response = ResponseTemplate::new(401).set_body_json(json!({
                "error": {"message":"denied", "details":[exact, 42, false]}
            }));
            let message = runtime.block_on(message_with_secret_response(&marker.to_string(), response));
            let diagnostic = &json!(message)["diagnostics"][0]["details"];
            prop_assert_eq!(&diagnostic["error"]["details"], &json!(["<redacted>", 42, false]));
            prop_assert_eq!(&diagnostic["status"], 401);
            runtime.block_on(super::provider_retry::numeric_echoes(
                &exact.to_string(), &wire.to_string(), &marker.to_string(),
            ));
        }
    }

    #[test]
    fn pi_messages_server_text_never_reconstitutes_request_credentials(
        (secret, escapes) in secret_and_escapes()
    ) {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(run_secret_property(&secret, &escapes));
    }
}

#[tokio::test]
async fn pi_messages_rejects_invalid_block_order() {
    let start = r#"{"type":"start"}"#;
    let cases = [
        (
            "missing-index",
            sse_records(&[start, r#"{"type":"text_start"}"#]),
            "Invalid contentIndex undefined in pi-messages text_start event",
        ),
        (
            "repeated-stream-start",
            sse_records(&[start, start]),
            "pi-messages start event repeated",
        ),
        (
            "repeated-block-start",
            sse_records(&[
                start,
                r#"{"type":"text_start","contentIndex":0}"#,
                r#"{"type":"thinking_start","contentIndex":0}"#,
            ]),
            "pi-messages thinking_start event repeats contentIndex 0",
        ),
        (
            "mismatched-delta",
            sse_records(&[
                start,
                r#"{"type":"thinking_start","contentIndex":0}"#,
                r#"{"type":"text_delta","contentIndex":0,"delta":"x"}"#,
            ]),
            "pi-messages text_delta event at contentIndex 0 does not match the thinking block",
        ),
        (
            "delta-after-end",
            sse_records(&[
                start,
                r#"{"type":"text_start","contentIndex":0}"#,
                r#"{"type":"text_end","contentIndex":0,"content":"x"}"#,
                r#"{"type":"text_delta","contentIndex":0,"delta":"x"}"#,
            ]),
            "pi-messages text_delta event at contentIndex 0 uses a closed text block",
        ),
        (
            "missing-stream-start",
            sse_records(&[
                r#"{"type":"done","reason":"stop","usage":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}}}"#,
            ]),
            "pi-messages done event before the start event",
        ),
    ];
    for (name, body, expected) in cases {
        let server =
            serve(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")).await;
        let (api, model, context, options) = fixture(server.uri());
        let message = api
            .stream(&model, normalize_context(&context), options)
            .result()
            .await;
        assert_eq!(message.stop_reason, StopReason::Error, "{name}");
        assert_eq!(message.error_message.as_deref(), Some(expected), "{name}");
        assert_eq!(
            message.content,
            Vec::new(),
            "{name}: partial must be replaced"
        );
    }
}

#[tokio::test]
async fn pi_messages_rejects_malformed_toolcall_records() {
    let malformed_calls = [
        r#"{"type":"text","id":"tc-1","name":"read","arguments":{}}"#,
        r#"{"id":"tc-1","name":"read","arguments":{}}"#,
        r#"{"type":{"toolCall":null},"id":"tc-1","name":"read","arguments":{"path":"final"}}"#,
        r#"{"type":["toolCall"],"id":"tc-1","name":"read","arguments":{"path":"final"}}"#,
    ];
    let mut end_records: Vec<String> = malformed_calls
        .iter()
        .map(|tool_call| {
            format!(r#"{{"type":"toolcall_end","contentIndex":0,"toolCall":{tool_call}}}"#)
        })
        .collect();
    end_records.push(
        r#"{"type":"toolcall_end","contentIndex":0,"toolCall":["toolCall","tc-1","read",{"path":"final"},null,null,null]}"#.to_owned(),
    );
    end_records.push(
        r#"["toolcall_end",0,{"type":"toolCall","id":"tc-1","name":"read","arguments":{"path":"final"}}]"#.to_owned(),
    );

    for end in end_records {
        let body = sse_records(&[
            r#"{"type":"start"}"#,
            r#"{"type":"toolcall_start","contentIndex":0,"id":"tc-1","toolName":"read"}"#,
            &end,
            r#"{"type":"done","reason":"stop","usage":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}}}"#,
        ]);
        let server =
            serve(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")).await;
        let (api, model, context, options) = fixture(server.uri());
        let message = api
            .stream(&model, normalize_context(&context), options)
            .result()
            .await;
        assert_eq!(message.stop_reason, StopReason::Error, "{end}");
        assert!(message.error_message.is_some(), "{end}");
        assert_eq!(
            message.content,
            Vec::new(),
            "malformed tool call must not execute: {end}"
        );
    }
}

#[tokio::test]
async fn pi_messages_cancellation_replaces_open_partial() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let (api, model, context, mut options) =
        fixture(format!("http://{}", listener.local_addr().unwrap()));
    let signal = CancellationToken::new();
    options.signal = Some(signal.clone());
    let mut stream = api.stream(&model, normalize_context(&context), options);
    tokio::time::timeout(Duration::from_secs(5), async {
        let (mut socket, _) = listener.accept().await.unwrap();
        socket.read_exact(&mut [0; 4]).await.unwrap();
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
            .await
            .unwrap();
        let data = sse_records(&[
            r#"{"type":"start"}"#,
            r#"{"type":"text_start","contentIndex":0}"#,
            r#"{"type":"text_delta","contentIndex":0,"delta":"partial"}"#,
        ]);
        socket
            .write_all(format!("{:x}\r\n{data}\r\n", data.len()).as_bytes())
            .await
            .unwrap();
        assert!(matches!(
            stream.next().await,
            Some(AssistantMessageEvent::Start)
        ));
        assert!(matches!(
            stream.next().await,
            Some(AssistantMessageEvent::TextStart { .. })
        ));
        assert!(matches!(
            stream.next().await,
            Some(AssistantMessageEvent::TextDelta { .. })
        ));
        signal.cancel();
        assert!(matches!(
            stream.next().await,
            Some(AssistantMessageEvent::Error {
                reason: ovo_ai::stream::ErrorReason::Aborted,
                ..
            })
        ));
        assert!(stream.next().await.is_none());
        let message = stream.result().await;
        assert_eq!(message.stop_reason, StopReason::Aborted);
        assert_eq!(
            message.error_message.as_deref(),
            Some("This operation was aborted")
        );
        assert_eq!(message.content, Vec::new());
        assert_eq!(message.usage.total_tokens, 0);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn pi_messages_deleted_content_type_uses_fetch_string_default() {
    let body = sse_records(&[
        r#"{"type":"start"}"#,
        r#"{"type":"done","reason":"stop","usage":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}}}"#,
    ]);
    let server = serve(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")).await;
    let (api, model, context, mut options) = fixture(server.uri());
    let mut headers = Map::new();
    headers.insert(String::from("content-type"), Value::Null);
    options.headers = Some(headers);
    let message = api
        .stream(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_eq!(message.stop_reason, StopReason::Stop);
    let requests = server.received_requests().await.unwrap();
    assert_eq!(
        requests[0].headers["content-type"].to_str().unwrap(),
        "text/plain;charset=UTF-8"
    );
}

#[tokio::test]
async fn pi_messages_rejects_credentialed_base_url() {
    let (api, mut model, context, options) = fixture(String::from("http://127.0.0.1:0"));
    model.base_url = String::from("https://user:password@radius.example.test");
    let message = api
        .stream(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_eq!(message.stop_reason, StopReason::Error);
    assert_eq!(
        message.error_message.as_deref(),
        Some("pi-messages base URL must not contain credentials")
    );
}

#[tokio::test]
async fn pi_messages_redacts_diagnostic_url_components() {
    let server = serve(ResponseTemplate::new(401).set_body_string("denied")).await;
    let (api, mut model, context, options) = fixture(server.uri());
    model.base_url = format!("{}/?token=query-secret#fragment-secret", server.uri());
    let message = api
        .stream(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_eq!(message.stop_reason, StopReason::Error);
    let serialized = json!(message).to_string();
    assert!(!serialized.contains("query-secret"), "{serialized}");
    assert!(!serialized.contains("fragment-secret"), "{serialized}");
}

#[tokio::test]
async fn pi_messages_redacts_decoded_structured_error_strings() {
    let server = serve(ResponseTemplate::new(401).set_body_string(
        r#"{"error":{"message":"synth\u0065tic","code":"denied","synth\u0065tic":"key-echo"}}"#,
    ))
    .await;
    let (api, model, context, options) = fixture(server.uri());
    let message = api
        .stream(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_eq!(message.stop_reason, StopReason::Error);
    let serialized = json!(message).to_string();
    assert!(!serialized.contains("synthetic"), "{serialized}");
    assert!(serialized.contains("<redacted>"), "{serialized}");
}

#[tokio::test]
async fn pi_messages_redacts_terminal_echoes_and_rewrite_details() {
    let body = sse_records(&[
        r#"{"type":"start"}"#,
        r#"{"type":"error","reason":"error","usage":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},"errorMessage":"Bearer bearer-secret and synthetic","rewrite":{"policyId":"bearer-secret","policyVersion":2,"changed":true,"tokenCountChange":0,"messageCountChange":0,"systemPromptChanged":false}}"#,
    ]);
    let server = serve(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")).await;
    let (api, model, context, mut options) = fixture(server.uri());
    options.headers = Some(
        json!({"authorization": "Bearer bearer-secret", "x-api-key": "synthetic"})
            .as_object()
            .unwrap()
            .clone(),
    );
    let message = api
        .stream(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_eq!(message.stop_reason, StopReason::Error);
    let serialized = json!(message).to_string();
    assert!(!serialized.contains("synthetic"), "{serialized}");
    assert!(!serialized.contains("bearer-secret"), "{serialized}");
    assert!(serialized.contains("<redacted>"), "{serialized}");
}

#[tokio::test]
async fn pi_messages_redacts_invalid_index_echoes() {
    let body = sse_records(&[
        r#"{"type":"start"}"#,
        r#"{"type":"text_start","contentIndex":0}"#,
        r#"{"type":"text_delta","contentIndex":"synthetic","delta":"x"}"#,
    ]);
    let server = serve(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")).await;
    let (api, model, context, options) = fixture(server.uri());
    let message = api
        .stream(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_eq!(message.stop_reason, StopReason::Error);
    let serialized = json!(message).to_string();
    assert!(!serialized.contains("synthetic"), "{serialized}");
    assert!(serialized.contains("<redacted>"), "{serialized}");
}

fn assert_stream_limit(message: &AssistantMessage) {
    assert_eq!(message.stop_reason, StopReason::Error, "aggregate limit");
    assert_eq!(
        message.error_message.as_deref(),
        Some("pi-messages response exceeded the 16777216 byte limit"),
        "aggregate limit before EOF"
    );
    assert!(
        message.content.is_empty(),
        "partial content must be discarded"
    );
    assert_eq!(
        message.usage,
        ovo_ai::types::usage::Usage::default(),
        "zero usage"
    );
}

async fn open_sse(body: &[u8], split: usize) -> AssistantMessage {
    let mut response =
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
            .to_vec();
    let chunks: [&[u8]; 2] = body.split_at(split).into();
    for chunk in chunks {
        response.extend(format!("{:x}\r\n", chunk.len()).as_bytes());
        response.extend_from_slice(chunk);
        response.extend_from_slice(b"\r\n");
    }
    raw_response_message(&response, SocketEnd::KeepOpen).await
}

#[tokio::test]
async fn pi_messages_enforces_aggregate_stream_budget() {
    const LIMIT: usize = 16 * 1024 * 1024;
    let delta = "a".repeat(4096);
    let mut body = String::from(
        "data: {\"type\":\"start\"}\r\n\r\ndata: {\"type\":\"text_start\",\"contentIndex\":0}\r\n\r\n",
    );
    for _ in 0..4100 {
        body.push_str("data: {\"type\":\"text_delta\",\"contentIndex\":0,\"delta\":\"");
        body.push_str(&delta);
        body.push_str("\"}\r\n\r\n");
    }
    let server = serve(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")).await;
    let (api, model, context, options) = fixture(server.uri());
    let message = api
        .stream(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_stream_limit(&message);

    for (kind, reason) in [("done", "stop"), ("error", "error")] {
        let event = json!({
            "type": kind, "reason": reason, "responseId": "accepted",
            "usage": ovo_ai::types::usage::Usage::default()
        });
        let records = format!("data: {{\"type\":\"start\"}}\n\ndata: {event}\n\n");
        let padding = LIMIT - records.len();
        let at_limit = format!(":{}\n{records}\n", "x".repeat(padding - 2));
        let late = format!("\n{at_limit}");
        for split in [padding, LIMIT] {
            let accepted = open_sse(at_limit.as_bytes(), split).await;
            assert_eq!(
                accepted.response_id.as_deref(),
                Some("accepted"),
                "{kind} at cap, split {split}"
            );
            assert_stream_limit(&open_sse(late.as_bytes(), split).await);
        }
    }

    assert_stream_limit(&open_sse(&vec![b'\n'; LIMIT + 1], LIMIT).await);
    let comments = format!(":{}\r\n\r\n", "x".repeat(1019)).repeat(LIMIT / 1024 + 1);
    assert_stream_limit(&open_sse(comments.as_bytes(), LIMIT).await);
}

// A truncated error body is a transport failure, not a pi-messages HTTP
// response diagnostic: upstream's `response.text()` rejects before the
// PiMessagesResponseError constructor can run.
#[tokio::test]
async fn pi_messages_error_body_read_failure_is_terminal() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let (api, model, context, options) =
        fixture(format!("http://{}", listener.local_addr().unwrap()));
    let stream = api.stream(&model, normalize_context(&context), options);
    tokio::time::timeout(Duration::from_secs(5), async {
        let (mut socket, _) = listener.accept().await.unwrap();
        socket.read_exact(&mut [0; 4]).await.unwrap();
        socket
            .write_all(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 100\r\n\r\npartial")
            .await
            .unwrap();
        drop(socket);
        let message = stream.result().await;
        assert_eq!(message.stop_reason, StopReason::Error);
        assert_eq!(message.content, Vec::new());
        assert!(message.diagnostics.is_none());
        assert!(
            !message
                .error_message
                .as_deref()
                .unwrap_or_default()
                .contains("500 Internal Server Error"),
            "body truncation became a response diagnostic: {:?}",
            message.error_message
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn pi_messages_local_failures_are_terminal() {
    let (api, model, context, mut options) = fixture(String::from("http://127.0.0.1:0"));
    let message = api
        .stream(&model, normalize_context(&context), options.clone())
        .result()
        .await;
    assert_eq!(message.stop_reason, StopReason::Error);
    assert!(message.error_message.is_some_and(|text| !text.is_empty()));
    assert_eq!(message.content, Vec::new());

    options.api_key = None;
    let key_message = api
        .stream(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_eq!(key_message.stop_reason, StopReason::Error);
    assert_eq!(
        key_message.error_message.as_deref(),
        Some("No API key provided for provider \"radius\"")
    );
}

#[tokio::test]
async fn pi_messages_create_provider_dispatch_streams() {
    let vectors = vector("vectors/ai/pi-messages-stream.json");
    let case = vectors["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "simple")
        .unwrap();
    let server = serve(
        ResponseTemplate::new(200)
            .insert_header("x-trace", "seen")
            .set_body_raw(case["body"].as_str().unwrap(), "text/event-stream"),
    )
    .await;
    let (api, mut model, context, options) = fixture(server.uri());
    model.base_url = server.uri();
    let spec = ProviderSpec {
        id: String::from("radius"),
        name: None,
        base_url: Some(server.uri()),
        headers: None,
        auth: ProviderAuth {
            api_key: Some(ApiKeyAuth::env_api_key(
                "Radius API key",
                &["RADIUS_API_KEY"],
            )),
            oauth: None,
        },
        models: vec![AnyModel::Chat(Box::new(model.clone()))],
        api: Some(ApiDispatch::Single(Arc::new(api))),
        images: std::collections::BTreeMap::new(),
        classifiers: std::collections::BTreeMap::new(),
        fetch_models: None,
        filter_models: None,
        filter_all_models: None,
    };
    let provider = create_provider(spec).unwrap_or_else(|error| panic!("spec: {error}"));
    assert_eq!(
        provider
            .auth()
            .api_key
            .as_ref()
            .map(|auth| auth.name.as_str()),
        Some("Radius API key")
    );
    let mut stream = provider.stream(&model, normalize_context(&context), options);
    while stream.next().await.is_some() {}
    let message = stream.result().await;
    assert_eq!(message.stop_reason, StopReason::Stop);
    assert_eq!(
        message.content.first().and_then(|block| match block {
            ovo_ai::types::content::AssistantContentBlock::Text(text) => Some(text.text.as_str()),
            _ => None,
        }),
        Some("yes")
    );
}
