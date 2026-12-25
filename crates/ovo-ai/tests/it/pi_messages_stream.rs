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
use ovo_ai::types::message::Message;
use ovo_ai::types::model::{AnyModel, Model, ThinkingLevel};
use ovo_testkit::support::{js_value_eq, vector};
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

fn scrub_diagnostic_times(message: &mut Value) {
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

fn sse_records(records: &[&str]) -> String {
    let mut body = String::new();
    for record in records {
        body.push_str("data: ");
        body.push_str(record);
        body.push_str("\r\n\r\n");
    }
    body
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
async fn pi_messages_rejects_toolcall_type_conflicts() {
    for tool_call in [
        r#"{"type":"text","id":"tc-1","name":"read","arguments":{}}"#,
        r#"{"id":"tc-1","name":"read","arguments":{}}"#,
    ] {
        let end = format!(r#"{{"type":"toolcall_end","contentIndex":0,"toolCall":{tool_call}}}"#);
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
        assert_eq!(message.stop_reason, StopReason::Error);
        assert_eq!(
            message.error_message.as_deref(),
            Some("data did not match any variant of untagged enum PiMessagesEvent")
        );
        assert_eq!(message.content, Vec::new());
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

#[tokio::test]
async fn pi_messages_enforces_aggregate_stream_budget() {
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
    assert_eq!(message.stop_reason, StopReason::Error);
    assert_eq!(
        message.error_message.as_deref(),
        Some("pi-messages response exceeded the 16777216 byte limit")
    );
    assert_eq!(message.content, Vec::new());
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
