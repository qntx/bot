//! Replays the google-vertex response vectors: each scripted SSE body
//! (or error response) is served by a local server and streamed through
//! `GoogleVertexApi`; events and the final message must equal what the
//! published adapter produced.

use std::sync::Arc;

use futures::StreamExt;
use ovo_ai::api::google_vertex::GoogleVertexApi;
use ovo_ai::auth::env::MapEnv;
use ovo_ai::auth::file_read::NoFileRead;
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::StreamOptions;
use ovo_ai::provider::ChatApi;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::Message;
use ovo_ai::types::model::Model;
use ovo_testkit::support::{js_value_eq, vector};
use serde_json::Value;
use wiremock::matchers::{method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::support::{recorded, scrub_google};

async fn serve(case: &Value) -> MockServer {
    let server = MockServer::start().await;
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
        .and(path(
            "/v1/publishers/google/models/gemini-2.5-flash:streamGenerateContent",
        ))
        .and(query_param("alt", "sse"))
        .respond_with(response)
        .mount(&server)
        .await;
    server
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

/// parity: AI-API-VERTEX
#[tokio::test]
async fn vertex_stream_replays_upstream_events() {
    let vectors = vector("vectors/ai/vertex-stream.json");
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
        let api = GoogleVertexApi::new(http, Arc::new(MapEnv::new([])), Arc::new(NoFileRead));
        let mut options = {
            let mut value = StreamOptions::default();
            value.api_key = Some(secrecy::SecretString::from(String::from(
                case["apiKey"].as_str().unwrap_or("vertex-test-key"),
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
        let mut google_options = ovo_ai::api::google_vertex::GoogleVertexOptions::default();
        google_options.base = options;
        let mut stream = api.stream_with(&model, normalize_context(&case_context), google_options);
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
        let events = scrub_google(&Value::Array(events));
        assert!(
            js_value_eq(&events, &case["events"]),
            "{name}: events\n  got:  {events}\n  want: {}",
            case["events"]
        );
        let provider_events = {
            let captured = provider_events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            scrub_google(&Value::Array(captured.clone()))
        };
        assert!(
            js_value_eq(&provider_events, &case["providerEvents"]),
            "{name}: providerEvents\n  got:  {provider_events}\n  want: {}",
            case["providerEvents"]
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
        let message = scrub_google(&message);
        assert!(
            js_value_eq(&message, &expected_message),
            "{name}: message\n  got:  {message}\n  want: {expected_message}"
        );
    }
}

/// Upstream builds the request payload before the SDK lazily acquires an
/// ADC token: a request whose signal already fired must fail as aborted
/// before credential-file I/O can surface its own error.
#[tokio::test]
async fn vertex_adc_aborted_request_fails_before_credentials_io() {
    let vectors = vector("vectors/ai/vertex-stream.json");
    let model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    let api = GoogleVertexApi::new(http, Arc::new(MapEnv::new([])), Arc::new(NoFileRead));
    let mut options = ovo_ai::api::google_vertex::GoogleVertexOptions::default();
    options.project = Some(String::from("probe-project"));
    options.location = Some(String::from("us-central1"));
    let signal = tokio_util::sync::CancellationToken::new();
    signal.cancel();
    options.base.signal = Some(signal);
    let stream = api.stream_with(&model, normalize_context(&context), options);
    let message = stream.result().await;
    assert_eq!(message.error_message.as_deref(), Some("Request aborted"));
}

/// Empty `project`/`location` option strings are absent values in upstream's
/// truthiness semantics: ADC resolution must reject them with its typed
/// missing-configuration error instead of silently using them in the URL.
#[tokio::test]
async fn vertex_adc_empty_project_and_location_fall_through_to_resolution() {
    let vectors = vector("vectors/ai/vertex-stream.json");
    let model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    for (project, location, expected) in [
        (Some(""), Some("us-central1"), "requires a project ID"),
        (Some("probe-project"), Some(""), "requires a location"),
    ] {
        let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let api = GoogleVertexApi::new(http, Arc::new(MapEnv::new([])), Arc::new(NoFileRead));
        let mut options = ovo_ai::api::google_vertex::GoogleVertexOptions::default();
        options.project = project.map(str::to_owned);
        options.location = location.map(str::to_owned);
        let stream = api.stream_with(&model, normalize_context(&context), options);
        let message = stream.result().await;
        let error = message.error_message.unwrap_or_default();
        assert!(
            error.contains(expected),
            "expected {expected}, got: {error}"
        );
    }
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

/// Vertex shares the same fallible simple-thinking resolution: the error
/// surfaces before any request is dispatched.
#[tokio::test]
async fn invalid_thinking_mapping_fails_vertex_before_dispatch() {
    let server = MockServer::start().await;
    let vectors = vector("vectors/ai/vertex-stream.json");
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    thinking_mapping_model(&mut model, server.uri());
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    let api = GoogleVertexApi::new(http, Arc::new(MapEnv::new([])), Arc::new(NoFileRead));
    let stream = api.stream_simple(
        &model,
        normalize_context(&context),
        simple_high_options("vertex-test-key"),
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
