//! Replays the openai-responses response vectors: each scripted SSE body
//! (or error response) is served by a local server and streamed through
//! `OpenAiResponsesApi`; events and the final message must equal what the
//! published adapter produced.

use std::sync::Arc;

use futures::StreamExt;
use ovo_ai::api::openai_responses::OpenAiResponsesApi;
use ovo_ai::api::openai_responses::OpenAiResponsesOptions;
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::{SimpleStreamOptions, StreamOptions};
use ovo_ai::provider::ChatApi;
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::Message;
use ovo_ai::types::model::Model;
use ovo_testkit::support::{js_value_eq, vector};
use serde_json::Value;
use tokio_util::sync::CancellationToken;
use wiremock::matchers::{method, path};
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
    let mut response = case["status"].as_u64().map_or_else(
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
    if let Some(headers) = case["headers"].as_object() {
        for (name, value) in headers {
            response = response.insert_header(name.as_str(), value.as_str().unwrap_or_default());
        }
    }
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(response)
        .mount(&server)
        .await;
    server
}

/// engine-error-text: the V8 `JSON.parse` message before an
/// `argumentsError`'s "Received arguments" template is masked.
fn mask_engine_errors(value: &mut Value) {
    match value {
        Value::Object(object) => {
            if let Some(Value::String(error)) = object.get_mut("argumentsError")
                && let Some(at) = error.find("\n\nReceived arguments:\n")
            {
                error.replace_range(..at, "<engine>");
            }
            object.values_mut().for_each(mask_engine_errors);
        }
        Value::Array(items) => items.iter_mut().for_each(mask_engine_errors),
        _ => {}
    }
}

/// The options the generator passes: key, no retries, and the abort setup.
fn stream_options(case: &Value) -> StreamOptions {
    let mut options = {
        let mut value = StreamOptions::default();
        value.api_key = Some(secrecy::SecretString::from(String::from("sk-test")));
        value.max_retries = case["options"]["maxRetries"]
            .as_u64()
            .and_then(|count| u32::try_from(count).ok())
            .or(Some(0));
        value
    };
    let signal = CancellationToken::new();
    match case["abort"].as_str() {
        Some("before") => signal.cancel(),
        Some("on-response") => {
            let token = signal.clone();
            options.on_response = Some(Arc::new(move |_, _| {
                token.cancel();
                Box::pin(async {})
            }));
        }
        _ => {}
    }
    options.signal = Some(signal);
    options
}

/// parity: AI-API-OPENAI-RESPONSES
#[tokio::test]
async fn openai_responses_stream_replays_upstream_events() {
    let vectors = vector("vectors/ai/openai-responses-stream.json");
    let cases = vectors["cases"].as_array().cloned().unwrap_or_default();
    assert!(!cases.is_empty(), "no cases");
    let api = OpenAiResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    for case in &cases {
        let name = case["name"].as_str().unwrap_or("?");
        let server = serve(case).await;
        let mut model: Model = serde_json::from_value(case["model"].clone())
            .unwrap_or_else(|e| panic!("{name}: model: {e}"));
        model.base_url = server.uri();
        let context: Context = serde_json::from_value(case["context"].clone())
            .unwrap_or_else(|e| panic!("{name}: context: {e}"));
        let context = normalize_context(&context);
        let mut options = stream_options(case);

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
        let mut stream = if case["simple"].as_bool() == Some(true) {
            let simple = {
                let mut value = SimpleStreamOptions::default();
                value.base = options;
                value.reasoning = case["options"].get("reasoning").map(|level| {
                    serde_json::from_value(level.clone())
                        .unwrap_or_else(|e| panic!("{name}: reasoning: {e}"))
                });
                value
            };
            api.stream_simple(&model, context, simple)
        } else {
            let responses = {
                let mut value = OpenAiResponsesOptions::default();
                value.base = options;
                value.reasoning_effort = case["options"].get("reasoningEffort").map(|level| {
                    serde_json::from_value(level.clone())
                        .unwrap_or_else(|e| panic!("{name}: reasoningEffort: {e}"))
                });
                value.service_tier = case["options"].get("serviceTier").map(|tier| {
                    serde_json::from_value(tier.clone())
                        .unwrap_or_else(|e| panic!("{name}: serviceTier: {e}"))
                });
                value
            };
            api.stream_with(&model, context, responses)
        };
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
        let mut events = Value::Array(events);
        let mut want_events = case["events"].clone();
        let mut want_message = case["message"].clone();
        for value in [
            &mut events,
            &mut message,
            &mut want_events,
            &mut want_message,
        ] {
            mask_engine_errors(value);
        }
        assert!(
            js_value_eq(&events, &want_events),
            "{name}: events\n  got:  {events}\n  want: {want_events}"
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
            js_value_eq(&message, &want_message),
            "{name}: message\n  got:  {message}\n  want: {want_message}"
        );
    }
}

#[tokio::test]
async fn short_error_preserves_retry_cap() {
    super::http_client::short_cap_response(
        super::http_client::BodyEnd::Short,
        async |url, marker| {
            let vectors = vector("vectors/ai/openai-responses-stream.json");
            let case = &vectors["cases"][0];
            let mut model: Model = serde_json::from_value(case["model"].clone())
                .unwrap_or_else(|e| panic!("model: {e}"));
            model.base_url = url;
            let context: Context = serde_json::from_value(case["context"].clone())
                .unwrap_or_else(|e| panic!("context: {e}"));
            let mut options = StreamOptions::default();
            options.api_key = Some(marker.into());
            options.max_retries = Some(2);
            options.max_retry_delay_ms = Some(60_000.0);
            let api = OpenAiResponsesApi::new(Arc::new(HttpClient::default()));
            let mut stream = api.stream(&model, normalize_context(&context), options);
            let mut errors = 0;
            while let Some(event) = stream.next().await {
                assert!(!format!("{event:?} {:?}", stream.partial()).contains("partial-marker"));
                if matches!(event, AssistantMessageEvent::Error { .. }) {
                    errors += 1;
                }
            }
            assert_eq!(errors, 1);
            let result = stream.result().await;
            assert!(
                !format!("{result:?} {}", serde_json::json!(result)).contains("partial-marker")
            );
            assert_eq!(
                result.error_message.as_deref(),
                Some(
                    "Server requested 120s retry delay (max: 60s). 429 could not read response body"
                )
            );
        },
    )
    .await;
}
