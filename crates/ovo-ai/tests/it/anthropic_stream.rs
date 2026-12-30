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
async fn anthropic_retry_error_redacts_effective_key_at_utf8_eof() {
    let prefix = marker();
    for scalar in ['é', '中', '🦀'] {
        let key = format!("{prefix}{scalar}tail");
        let body = format!("event: error\ndata: overloaded {prefix}{scalar}");
        for cut in 1..scalar.len_utf8() {
            let bytes = &body.as_bytes()[..body.len() - cut];
            let (message, _) = exchange(Anthropic, &key, Reply::sse(bytes), &[&prefix]).await;
            assert!(ovo_ai::retry::is_retryable_assistant_error(&message));
        }
        let clean = format!("overloaded {prefix}�");
        let control = format!("event: error\ndata: {clean}");
        let (message, _) = exchange(Anthropic, &key, Reply::sse(&control), &[&key]).await;
        assert_eq!(message.error_message.as_deref(), Some(clean.as_str()));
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

async fn serve(case: &Value) -> MockServer {
    let server = MockServer::start().await;
    let response = case["status"].as_u64().map_or_else(
        || {
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(case["sse"].as_str().unwrap_or_default())
        },
        |status| {
            ResponseTemplate::new(u16::try_from(status).unwrap_or(500))
                .insert_header("content-type", "application/json")
                .set_body_string(case["body"].as_str().unwrap_or_default())
        },
    );
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(query_param("beta", "true"))
        .respond_with(response)
        .mount(&server)
        .await;
    server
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
    assert_eq!(result.diagnostics.expect("fallback").len(), 1);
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

/// parity: AI-API-ANTHROPIC
#[tokio::test]
async fn anthropic_stream_replays_upstream_events() {
    let vectors = vector("vectors/ai/anthropic-stream.json");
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
        if let Some(provider) = case.get("provider") {
            model.provider = serde_json::from_value(provider.clone())
                .unwrap_or_else(|e| panic!("{name}: provider: {e}"));
        }
        let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let api = match case["settings"]["claudeCodeToolNames"].as_bool() {
            Some(claude_code_tool_names) => {
                let mut settings =
                    ovo_ai::api::anthropic_messages::AnthropicMessagesSettings::default();
                settings.claude_code_tool_names = Some(claude_code_tool_names);
                AnthropicMessagesApi::with_settings(http, settings)
            }
            None => AnthropicMessagesApi::new(http),
        };
        let mut options = {
            let mut value = StreamOptions::default();
            value.api_key = Some(secrecy::SecretString::from(String::from(
                case["apiKey"].as_str().unwrap_or("sk-ant-api03-test"),
            )));
            value.max_retries = Some(0);
            value
        };
        if case["abort"].as_str() == Some("before") {
            let signal = tokio_util::sync::CancellationToken::new();
            signal.cancel();
            options.signal = Some(signal);
        }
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
        let mut anthropic_options = ovo_ai::api::anthropic_messages::AnthropicOptions::default();
        anthropic_options.base = options;
        anthropic_options.claude_code_tool_names = case["claudeCodeToolNames"].as_bool();
        let mut stream =
            api.stream_with(&model, normalize_context(&case_context), anthropic_options);
        let mut events = Vec::new();
        while let Some(event) = stream.next().await {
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
        let events = Value::Array(events);
        assert!(
            js_value_eq(&events, &case["events"]),
            "{name}: events\n  got:  {events}\n  want: {}",
            case["events"]
        );
        let provider_events = {
            let captured = provider_events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Value::Array(captured.clone())
        };
        assert!(
            js_value_eq(&provider_events, &case["providerEvents"]),
            "{name}: providerEvents\n  got:  {provider_events}\n  want: {}",
            case["providerEvents"]
        );
        assert!(
            js_value_eq(&message, &case["message"]),
            "{name}: message\n  got:  {message}\n  want: {}",
            case["message"]
        );
    }
}
