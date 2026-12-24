//! `AI-API-PI-MESSAGES` — streaming parity against the upstream dist
//! `stream`/`streamSimple`: serialized pi-messages SSE records are replayed
//! through a local server and the emitted events and final message are
//! compared with the mock-fetch capture.

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use ovo_ai::api::pi_messages::PiMessagesApi;
use ovo_ai::auth::env::MapEnv;
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::{SimpleStreamOptions, StreamOptions};
use ovo_ai::provider::ChatApi;
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::Message;
use ovo_ai::types::model::{Model, ThinkingLevel};
use ovo_testkit::support::{js_value_eq, vector};
use serde_json::{Value, json};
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
        let mut stream = if case["simple"] == true {
            let mut simple = SimpleStreamOptions::default();
            simple.base = options;
            simple.reasoning = Some(ThinkingLevel::High);
            simple.tool_choice = Some(ovo_ai::types::tool::ToolChoice::Auto);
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
                    value["block"] = json!(stream.partial().content[content_index]);
                }
                AssistantMessageEvent::ToolcallDelta { content_index, .. }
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
        if name == "server-error-without-message" {
            // OVO-019: AssistantMessageEvent::Error carries a String, so the
            // absent upstream errorMessage becomes empty text before the fold.
            assert_eq!(message["errorMessage"], Value::from(""));
            message
                .as_object_mut()
                .unwrap()
                .shift_remove("errorMessage");
        }
        let mut expected_message = case["message"].clone();
        // pi does not redact provider-controlled error text; ovo does. The
        // fixture key is the ordinary ASCII token `synthetic`, so the
        // structured denial that echoes it differs exactly by the redaction.
        replace_strings(&mut expected_message, "synthetic", "<redacted>");
        if let Some(phrase) = case.get("statusText").and_then(Value::as_str)
            && let Some(canonical) = reqwest::StatusCode::from_u16(status)
                .ok()
                .and_then(|status| status.canonical_reason())
            && phrase != canonical
        {
            // Wiremock writes the canonical reason. The separate customStatus
            // replay sends a noncanonical reason on a raw socket.
            replace_strings(&mut expected_message, phrase, canonical);
        }
        rewrite_diagnostic_url(&mut expected_message, &server.uri());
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
