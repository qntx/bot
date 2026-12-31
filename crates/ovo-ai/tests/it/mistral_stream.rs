//! Native Mistral streaming over local HTTP, compared to pi's mock fetch.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use ovo_ai::api::mistral_conversations::MistralConversationsApi;
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::{SimpleStreamOptions, StreamOptions};
use ovo_ai::provider::ChatApi;
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::content::StopReason;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::Message;
use ovo_ai::types::model::{Model, ThinkingLevel};
use ovo_testkit::support::{js_value_eq, vector};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn fixture(url: String) -> (MistralConversationsApi, Model, Context, StreamOptions) {
    let vectors = vector("vectors/ai/mistral-stream.json");
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = url;
    let context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    let mut options = StreamOptions::default();
    options.api_key = Some("synthetic".into());
    options.max_retries = Some(3);
    options.session_id = Some("session".into());
    let api = MistralConversationsApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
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
        Box::pin(async { Ok(None) })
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
    options.on_provider_stream_event = Some(Arc::new(move |chunk, _| {
        seen.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(chunk.clone());
        Box::pin(async {})
    }));
    hooks
}

/// parity: AI-API-MISTRAL
#[tokio::test]
async fn mistral_stream_replays_upstream_events() {
    let vectors = vector("vectors/ai/mistral-stream.json");
    let cases = vectors["cases"].as_array().unwrap();
    assert!(cases.iter().any(|case| case["status"] == 503));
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
        let mut stream = if case["simple"] == true {
            let mut simple = SimpleStreamOptions::default();
            simple.base = options;
            simple.reasoning = Some(ThinkingLevel::High);
            api.stream_simple(&model, normalize_context(&context), simple)
        } else {
            api.stream(&model, normalize_context(&context), options)
        };
        let mut events = Vec::new();
        while let Some(event) = stream.next().await {
            let mut value = json!(event);
            match event {
                AssistantMessageEvent::Error { .. } => {
                    value.as_object_mut().unwrap().shift_remove("errorMessage");
                }
                AssistantMessageEvent::ToolcallStart { content_index }
                | AssistantMessageEvent::ToolcallDelta { content_index, .. }
                | AssistantMessageEvent::ToolcallEnd { content_index, .. } => {
                    value["block"] = json!(stream.partial().content[content_index]);
                }
                _ => {}
            }
            events.push(value);
        }
        let mut message = json!(Message::Assistant(Box::new(stream.result().await)));
        for key in ["timestamp", "durationMs"] {
            message.as_object_mut().unwrap().shift_remove(key);
        }
        // V8 and serde_json describe the same syntax error differently.
        if name == "malformed" {
            assert!(message["errorMessage"].as_str().unwrap().contains("line 1"));
            message["errorMessage"] = case["message"]["errorMessage"].clone();
        }
        assert_eq!(events, *case["events"].as_array().unwrap(), "{name}");
        assert!(
            js_value_eq(&message, &case["message"]),
            "{name}: {message} != {}",
            case["message"]
        );
        assert_eq!(json!(*hooks.lock().unwrap()), case["hooks"], "{name}");
        let requests = server.received_requests().await.unwrap();
        let expected = case["requests"].as_array().unwrap();
        assert_eq!(requests.len(), 1, "{name}: no retries, including 503");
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

#[tokio::test]
async fn mistral_does_not_follow_redirects() {
    let target = MockServer::start().await;
    let server = serve(ResponseTemplate::new(307).insert_header("location", target.uri())).await;
    let (api, model, context, options) = fixture(server.uri());
    let result = api
        .stream(&model, normalize_context(&context), options)
        .result()
        .await;
    assert!(target.received_requests().await.unwrap().is_empty());
    assert_eq!(
        result.error_message.as_deref(),
        Some("Mistral API error (307): Temporary Redirect")
    );
}

#[tokio::test]
async fn mistral_redacts_before_truncating() {
    let server = serve(ResponseTemplate::new(401).set_body_string(format!(
        "Bearer synthetic {}other-credential",
        "a".repeat(3986)
    )))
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
    assert_eq!(
        message.error_message,
        Some(format!(
            "Mistral API error (401): <redacted> {}<re... [truncated 7 chars]",
            "a".repeat(3986)
        ))
    );
}

#[tokio::test]
async fn mistral_transport_errors_are_terminal() {
    let server = serve(ResponseTemplate::new(200).set_delay(Duration::from_secs(5))).await;
    let (api, mut model, context, mut options) = fixture(server.uri());
    options.timeout_ms = Some(30);
    let context = normalize_context(&context);
    let mut stream = api.stream(&model, context.clone(), options.clone());
    assert!(matches!(
        stream.next().await,
        Some(AssistantMessageEvent::Error { .. })
    ));
    assert!(stream.next().await.is_none());
    assert_eq!(
        stream.result().await.error_message.as_deref(),
        Some("Mistral response headers timed out after 30ms")
    );
    let signal = CancellationToken::new();
    signal.cancel();
    options.signal = Some(signal);
    assert_eq!(
        api.stream(&model, context.clone(), options.clone())
            .result()
            .await
            .stop_reason,
        StopReason::Aborted
    );
    options.signal = None;
    options.timeout_ms = None;
    model.base_url = "http://127.0.0.1:0".into();
    let message = api.stream(&model, context, options).result().await;
    assert_eq!(message.stop_reason, StopReason::Error);
    assert_ne!(message.error_message.unwrap(), "");
}

#[tokio::test]
async fn mistral_cancellation_keeps_split_utf8_partial() {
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
        socket.write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n").await.unwrap();
        assert!(matches!(stream.next().await, Some(AssistantMessageEvent::Start)));
        // HTTP chunks force a split inside the emoji even when TCP coalesces the writes.
        let data = "data: {\"choices\":[{\"delta\":{\"content\":\"🌊\"}}]}\n\n";
        let parts: [&[u8]; 2] = data.as_bytes().split_at(data.find('🌊').unwrap() + 1).into();
        for part in parts {
            socket.write_all(format!("{:x}\r\n", part.len()).as_bytes()).await.unwrap();
            socket.write_all(part).await.unwrap();
            socket.write_all(b"\r\n").await.unwrap();
        }
        assert!(matches!(stream.next().await, Some(AssistantMessageEvent::TextStart { .. })));
        assert!(matches!(stream.next().await, Some(AssistantMessageEvent::TextDelta { delta, .. }) if delta == "🌊"));
        signal.cancel();
        assert!(matches!(stream.next().await, Some(AssistantMessageEvent::Error { .. })));
        assert!(stream.next().await.is_none());
        let message = stream.result().await;
        assert_eq!(message.stop_reason, StopReason::Aborted);
        assert_eq!(json!(message.content), json!([{"type":"text","text":"🌊"}]));
    }).await.unwrap();
}

// Wiremock always writes the canonical reason, so send this status line directly.
#[tokio::test]
async fn mistral_replays_custom_status_text() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let vectors = vector("vectors/ai/mistral-stream.json");
    let case = &vectors["customStatus"];
    let status = case["status"].as_u64().unwrap();
    let body = case["body"].as_str().unwrap();
    for (phrase, expected) in [
        (
            case["statusText"].as_str().unwrap(),
            case["message"]["errorMessage"].as_str().unwrap(),
        ),
        (
            "Rejected Bearer synthetic",
            "Mistral API error (403): Rejected <redacted>",
        ),
    ] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (api, model, context, options) =
            fixture(format!("http://{}", listener.local_addr().unwrap()));
        let stream = api.stream(&model, normalize_context(&context), options);
        let response = format!(
            "HTTP/1.1 {status} {phrase}\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        tokio::time::timeout(Duration::from_secs(5), async {
            let (mut socket, _) = listener.accept().await.unwrap();
            socket.read_exact(&mut [0; 4]).await.unwrap();
            socket.write_all(response.as_bytes()).await.unwrap();
            let message = stream.result().await;
            assert_eq!(message.stop_reason, StopReason::Error);
            assert_eq!(message.error_message.as_deref(), Some(expected));
        })
        .await
        .unwrap();
    }
}
