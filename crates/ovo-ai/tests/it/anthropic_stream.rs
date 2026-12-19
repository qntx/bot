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
