//! Replays the Azure response vectors through provider dispatch: scripted
//! Responses and Chat Completions wire bodies must produce the events, raw
//! provider-event order, response callbacks, retries and final messages the
//! published provider produced.

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use ovo_ai::auth::env::{Env, MapEnv};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::{SimpleStreamOptions, StreamOptions};
use ovo_ai::provider::Provider;
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::Message;
use ovo_ai::types::model::Model;
use ovo_testkit::support::{js_value_eq, vector};
use serde_json::Value;
use tokio_util::sync::CancellationToken;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

/// An event as the generator records it: terminal events keep type and
/// reason; `toolcall_start` keeps its push-time partial snapshot.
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
    let scripts = case["responses"].as_array().cloned().unwrap_or_default();
    for (index, script) in scripts.iter().enumerate() {
        let mut template = if let Some(status) = script["status"].as_u64() {
            ResponseTemplate::new(u16::try_from(status).unwrap_or(500))
                .insert_header("content-type", "application/json")
                .set_body_string(script["body"].as_str().unwrap_or_default())
        } else {
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(script["sse"].as_str().unwrap_or_default())
        };
        if let Some(headers) = script["headers"].as_object() {
            for (name, value) in headers {
                if let Some(value) = value.as_str() {
                    template = template.insert_header(name.as_str(), value);
                }
            }
        }
        let mock = Mock::given(method("POST")).respond_with(template);
        // Every scripted response except the last is available once; the
        // last remains available so a retry bug is visible in the count.
        let mock = if index + 1 < scripts.len() {
            mock.up_to_n_times(1)
        } else {
            mock
        };
        mock.mount(&server).await;
    }
    server
}

fn ambient(base_url: String) -> Arc<dyn Env> {
    Arc::new(MapEnv::new([(
        String::from("AZURE_OPENAI_BASE_URL"),
        base_url,
    )]))
}

struct Capture {
    provider_events: Arc<Mutex<Vec<Value>>>,
    provider_event_models: Arc<Mutex<Vec<Value>>>,
    response_statuses: Arc<Mutex<Vec<Value>>>,
}

fn stream_options(case: &Value) -> (StreamOptions, Capture) {
    let mut options = StreamOptions::default();
    if case["missingKey"].as_bool() != Some(true) {
        options.api_key = Some(secrecy::SecretString::from(String::from(
            "azure-stream-key",
        )));
    }
    options.max_retries = case["options"]["maxRetries"]
        .as_u64()
        .and_then(|count| u32::try_from(count).ok())
        .or(Some(0));
    if let Some(env) = case["options"]["env"].as_object() {
        options.env = Some(env.clone());
    }
    let signal = CancellationToken::new();
    if case["abort"].as_str() == Some("before") {
        signal.cancel();
    }
    let response_statuses = Arc::new(Mutex::new(Vec::<Value>::new()));
    {
        let captured = Arc::clone(&response_statuses);
        let cancel_on_response = case["abort"].as_str() == Some("on-response");
        let token = signal.clone();
        options.on_response = Some(Arc::new(move |response, _model| {
            let captured = Arc::clone(&captured);
            let status = response.status;
            let token = token.clone();
            Box::pin(async move {
                captured
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(Value::from(status));
                if cancel_on_response {
                    token.cancel();
                }
            })
        }));
    }
    let provider_events = Arc::new(Mutex::new(Vec::<Value>::new()));
    let provider_event_models = Arc::new(Mutex::new(Vec::<Value>::new()));
    {
        let captured = Arc::clone(&provider_events);
        let captured_models = Arc::clone(&provider_event_models);
        options.on_provider_stream_event = Some(Arc::new(move |data, model| {
            let captured = Arc::clone(&captured);
            let captured_models = Arc::clone(&captured_models);
            let data = data.clone();
            let event_model = serde_json::json!({
                "id": model.id,
                "provider": model.provider.as_str(),
                "api": model.api.as_str(),
            });
            Box::pin(async move {
                captured
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(data);
                captured_models
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(event_model);
            })
        }));
    }
    options.signal = Some(signal);
    (
        options,
        Capture {
            provider_events,
            provider_event_models,
            response_statuses,
        },
    )
}

fn final_message(message: ovo_ai::types::message::AssistantMessage) -> Value {
    let message = Message::Assistant(Box::new(message));
    let mut value: Value = ovo_ai::json::to_string(&message)
        .and_then(|text| ovo_ai::json::from_str(&text))
        .unwrap_or_else(|e| panic!("message: {e}"));
    if let Some(object) = value.as_object_mut() {
        object.shift_remove("timestamp");
        object.shift_remove("durationMs");
    }
    value
}

/// Azure error text is provider-controlled input on both routes: when a
/// custom endpoint echoes the credential it was sent, the stored error
/// redacts it instead of persisting the secret.
#[tokio::test]
async fn azure_error_text_redacts_credentials_on_both_routes() {
    use wiremock::matchers::path;

    let key = "azure secret%+ ";
    let parsed_key = key.trim_end();
    for (model_id, route) in [
        ("gpt-4o-mini", "/openai/v1/responses"),
        ("deepseek-v4-pro", "/openai/v1/chat/completions"),
    ] {
        let server = MockServer::start().await;
        let echoed = format!("parsed token only: {parsed_key}");
        let body = serde_json::json!({
            "error": { "message": format!("echoed {echoed}") }
        })
        .to_string();
        Mock::given(method("POST"))
            .and(path(route))
            .respond_with(
                ResponseTemplate::new(400)
                    .insert_header("content-type", "application/json")
                    .set_body_string(body),
            )
            .mount(&server)
            .await;
        let env = ambient(format!("{}/openai/v1", server.uri()));
        let provider = ovo_ai::providers::azure(
            &Arc::new(HttpClient::new(HttpClientConfig::default())),
            &env,
        )
        .unwrap_or_else(|e| panic!("provider: {e}"));
        let models = provider.get_models();
        let model = models
            .iter()
            .find(|model| model.id == model_id)
            .unwrap_or_else(|| panic!("missing {model_id}"));
        let context: Context = serde_json::from_value(serde_json::json!({
            "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
        }))
        .unwrap_or_else(|e| panic!("context: {e}"));
        let mut options = StreamOptions::default();
        options.api_key = Some(secrecy::SecretString::from(String::from(key)));
        if route.ends_with("chat/completions") {
            options.headers = Some(
                serde_json::json!({
                    "authorization": format!("Bearer  {key}")
                })
                .as_object()
                .cloned()
                .unwrap_or_default(),
            );
        }
        options.max_retries = Some(0);
        let stream = provider.stream(model, normalize_context(&context), options);
        let message = stream.result().await;
        let error = message.error_message.unwrap_or_default();
        assert!(
            !error.contains(key),
            "{model_id} leaked the credential: {error}"
        );
        assert!(
            !error.contains(parsed_key),
            "{model_id} leaked the parsed credential: {error}"
        );
        assert!(
            error.contains("<redacted>"),
            "{model_id} did not redact the echoed token: {error}"
        );
        assert!(
            !error.contains(&format!("Bearer {parsed_key}")),
            "{model_id} leaked the bearer value: {error}"
        );
        assert!(
            error.contains("<redacted>"),
            "{model_id} did not redact: {error}"
        );
    }
}

/// Upstream's lazy Completions dispatch turns endpoint-setup failures into
/// an in-band error. Azure does not forward the caller's signal into that
/// setup branch, so even an already-aborted call ends as `error`.
#[tokio::test]
async fn azure_completions_endpoint_error_stays_error_when_prior_abort() {
    let env: Arc<dyn Env> = Arc::new(MapEnv::new([]));
    let provider = ovo_ai::providers::azure(
        &Arc::new(HttpClient::new(HttpClientConfig::default())),
        &env,
    )
    .unwrap_or_else(|e| panic!("provider: {e}"));
    let models = provider.get_models();
    let model = models
        .iter()
        .find(|model| model.id == "deepseek-v4-pro")
        .unwrap_or_else(|| panic!("missing deepseek-v4-pro"));
    let context: Context = serde_json::from_value(serde_json::json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    let signal = CancellationToken::new();
    signal.cancel();
    let mut options = StreamOptions::default();
    options.api_key = Some(secrecy::SecretString::from(String::from(
        "azure-stream-key",
    )));
    options.signal = Some(signal);
    let mut stream = provider.stream(model, normalize_context(&context), options);
    let event = stream
        .next()
        .await
        .unwrap_or_else(|| panic!("missing error event"));
    assert!(
        matches!(
            event,
            AssistantMessageEvent::Error {
                reason: ovo_ai::stream::ErrorReason::Error,
                ..
            }
        ),
        "event: {event:?}"
    );
    assert!(
        stream.next().await.is_none(),
        "endpoint error emitted twice"
    );
    let message = stream.result().await;
    assert_eq!(
        message.stop_reason,
        ovo_ai::types::content::StopReason::Error
    );
    assert_eq!(
        message.error_message.as_deref(),
        Some(
            "Azure OpenAI base URL is required. Set AZURE_OPENAI_BASE_URL or AZURE_OPENAI_RESOURCE_NAME, or pass azureBaseUrl, azureResourceName, or model.baseUrl."
        )
    );
}

/// Offline transport failures terminate once in-band on both Azure routes.
/// The deepest cause is platform text, so this checks the stable SDK prefix
/// rather than freezing bytes into a vector.
#[tokio::test]
async fn azure_connect_failure_terminates_once_on_both_routes() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap_or_else(|e| panic!("{e}"));
    let port = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("{e}"))
        .port();
    drop(listener);
    let env = ambient(format!("http://127.0.0.1:{port}/openai/v1"));
    let provider = ovo_ai::providers::azure(
        &Arc::new(HttpClient::new(HttpClientConfig::default())),
        &env,
    )
    .unwrap_or_else(|e| panic!("provider: {e}"));
    let context: Context = serde_json::from_value(serde_json::json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    for model_id in ["gpt-4o-mini", "deepseek-v4-pro"] {
        let models = provider.get_models();
        let model = models
            .iter()
            .find(|model| model.id == model_id)
            .unwrap_or_else(|| panic!("missing {model_id}"));
        let mut options = StreamOptions::default();
        options.api_key = Some(secrecy::SecretString::from(String::from(
            "azure-stream-key",
        )));
        options.max_retries = Some(0);
        let mut stream = provider.stream(model, normalize_context(&context), options);
        let mut events = Vec::new();
        while let Some(event) = stream.next().await {
            events.push(event);
        }
        assert_eq!(events.len(), 1, "{model_id} events: {events:?}");
        assert!(
            matches!(
                events[0],
                AssistantMessageEvent::Error {
                    reason: ovo_ai::stream::ErrorReason::Error,
                    ..
                }
            ),
            "{model_id} event: {:?}",
            events[0]
        );
        let message = stream.result().await;
        assert_eq!(
            message.stop_reason,
            ovo_ai::types::content::StopReason::Error,
            "{model_id}"
        );
        let error = message.error_message.unwrap_or_default();
        assert!(
            error.contains("Connection error."),
            "{model_id} SDK message present: {error}"
        );
        assert!(
            error.len() > "Connection error.".len() + 2,
            "{model_id} cause detail appended: {error}"
        );
    }
}

/// Endpoint and deployment resolution are request inputs: switching a
/// mutable injected environment after `stream` returns must not retarget a
/// request that was already created.
#[tokio::test(flavor = "current_thread")]
async fn azure_stream_snapshots_endpoint_and_deployment_at_creation() {
    #[derive(Debug)]
    struct MutableEnv {
        values: std::sync::RwLock<std::collections::HashMap<String, String>>,
    }

    impl Env for MutableEnv {
        fn get(&self, name: &str) -> Option<String> {
            self.values
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(name)
                .cloned()
        }
    }

    impl MutableEnv {
        fn set(&self, name: &str, value: String) {
            self.values
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(name.to_owned(), value);
        }
    }

    const SSE: &str = concat!(
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"output\":[]}}\n",
        "\n"
    );
    let first = MockServer::start().await;
    let second = MockServer::start().await;
    for server in [&first, &second] {
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(SSE),
            )
            .mount(server)
            .await;
    }

    let env = Arc::new(MutableEnv {
        values: std::sync::RwLock::new(std::collections::HashMap::from([
            (
                String::from("AZURE_OPENAI_BASE_URL"),
                format!("{}/openai/v1", first.uri()),
            ),
            (
                String::from("AZURE_OPENAI_DEPLOYMENT_NAME_MAP"),
                String::from("gpt-4o-mini=deployment-a"),
            ),
        ])),
    });
    let env_clone = Arc::clone(&env);
    let env_dyn: Arc<dyn Env> = env_clone;
    let provider = ovo_ai::providers::azure(
        &Arc::new(HttpClient::new(HttpClientConfig::default())),
        &env_dyn,
    )
    .unwrap_or_else(|e| panic!("provider: {e}"));
    let models = provider.get_models();
    let model = models
        .iter()
        .find(|model| model.id == "gpt-4o-mini")
        .unwrap_or_else(|| panic!("missing gpt-4o-mini"));
    let context: Context = serde_json::from_value(serde_json::json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    let mut options = ovo_ai::api::azure_openai_responses::AzureOpenAiResponsesOptions::default();
    options.base.api_key = Some(secrecy::SecretString::from(String::from("key-a")));
    let api = ovo_ai::api::azure_openai_responses::AzureOpenAiResponsesApi::new(
        Arc::new(HttpClient::new(HttpClientConfig::default())),
        env_dyn,
    );
    let stream = api.stream_with(model, normalize_context(&context), options);
    env.set(
        "AZURE_OPENAI_BASE_URL",
        format!("{}/openai/v1", second.uri()),
    );
    env.set(
        "AZURE_OPENAI_DEPLOYMENT_NAME_MAP",
        String::from("gpt-4o-mini=deployment-b"),
    );
    let message = stream.result().await;
    assert_eq!(
        message.stop_reason,
        ovo_ai::types::content::StopReason::Stop,
        "message: {message:?}"
    );
    let first_requests = first.received_requests().await.unwrap_or_default();
    assert_eq!(
        first_requests.len(),
        1,
        "the original endpoint owns the request"
    );
    assert!(
        second
            .received_requests()
            .await
            .unwrap_or_default()
            .is_empty(),
        "the switched endpoint received the request"
    );
    let body: Value = serde_json::from_slice(&first_requests[0].body)
        .unwrap_or_else(|e| panic!("request body: {e}"));
    assert_eq!(body["model"].as_str(), Some("deployment-a"));
}

/// URLs can carry credentials in userinfo, query or fragment components.
/// Diagnostics keep the transport target opaque there instead of storing
/// those components in debug output or terminal errors.
#[tokio::test]
async fn azure_diagnostics_redact_sensitive_url_components() {
    let secret = "private-signature";
    let inputs = [
        format!("//user:password@proxy.example/v1?sig={secret}"),
        format!("user:password@not-a-url?sig={secret}"),
        format!("https://user:password@proxy.example/v1?sig={secret}#fragment"),
    ];
    for input in &inputs {
        let mut options =
            ovo_ai::api::azure_openai_responses::AzureOpenAiResponsesOptions::default();
        options.azure_base_url = Some(input.clone());
        let debug = format!("{options:?}");
        assert!(!debug.contains(secret), "options debug: {debug}");
        assert!(!debug.contains("password"), "options debug: {debug}");
    }

    let request = ovo_ai::api::azure_openai_responses::AzureRequest {
        url: format!("https://proxy.example/openai/v1/responses?sig={secret}"),
        headers: serde_json::Map::new(),
        body: Vec::new(),
        grammar_tool_input_properties: std::collections::BTreeMap::new(),
    };
    let request_debug = format!("{request:?}");
    assert!(
        !request_debug.contains(secret),
        "request debug: {request_debug}"
    );

    let env: Arc<dyn Env> = Arc::new(MapEnv::new([]));
    let api = ovo_ai::api::azure_openai_responses::AzureOpenAiResponsesApi::new(
        Arc::new(HttpClient::new(HttpClientConfig::default())),
        Arc::clone(&env),
    );
    let provider = ovo_ai::providers::azure(
        &Arc::new(HttpClient::new(HttpClientConfig::default())),
        &env,
    )
    .unwrap_or_else(|e| panic!("provider: {e}"));
    let models = provider.get_models();
    let model = models
        .iter()
        .find(|model| model.id == "gpt-4o-mini")
        .unwrap_or_else(|| panic!("missing gpt-4o-mini"));
    let context: Context = serde_json::from_value(serde_json::json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    for input in &inputs[..2] {
        let mut invalid_options =
            ovo_ai::api::azure_openai_responses::AzureOpenAiResponsesOptions::default();
        invalid_options.base.api_key = Some(secrecy::SecretString::from(String::from("key")));
        invalid_options.azure_base_url = Some(input.clone());
        let stream = api.stream_with(model, normalize_context(&context), invalid_options);
        let message = stream.result().await;
        let error = message.error_message.unwrap_or_default();
        assert!(!error.contains(secret), "stored error: {error}");
        assert!(!error.contains("password"), "stored error: {error}");
        if input.starts_with("//") {
            assert_eq!(error, "Invalid Azure OpenAI base URL: [redacted URL]");
        }
    }

    // Default-policy observer regression through public Azure stream surface:
    // repeated x-detail keeps only the prior last-value projection.
    let observer_server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(503)
                .append_header("x-detail", "secret-first")
                .append_header("x-detail", "clean-second")
                .set_body_string("busy"),
        )
        .expect(1)
        .mount(&observer_server)
        .await;
    let observer_env = ambient(format!("{}/openai/v1", observer_server.uri()));
    let observer_provider = ovo_ai::providers::azure(
        &Arc::new(HttpClient::new(HttpClientConfig::default())),
        &observer_env,
    )
    .unwrap_or_else(|e| panic!("provider: {e}"));
    let observed_headers = Arc::new(Mutex::new(Vec::<serde_json::Map<String, Value>>::new()));
    let captured_headers = Arc::clone(&observed_headers);
    let mut observer_options = StreamOptions::default();
    observer_options.api_key = Some(secrecy::SecretString::from(String::from(
        "azure-stream-key",
    )));
    observer_options.max_retries = Some(0);
    observer_options.on_response = Some(Arc::new(move |metadata, _| {
        captured_headers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(metadata.headers.clone());
        Box::pin(async {})
    }));
    let _ = observer_provider
        .stream(model, normalize_context(&context), observer_options)
        .result()
        .await;
    let observed = observed_headers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(observed.len(), 1);
    assert_eq!(
        observed[0].get("x-detail").and_then(Value::as_str),
        Some("clean-second")
    );
    assert!(
        !format!("{observed:?}").contains("secret-first"),
        "default observer leaked secret-first: {observed:?}"
    );
}

/// parity: AI-API-AZURE
#[tokio::test]
async fn azure_stream_replays_upstream_events() {
    let vectors = vector("vectors/ai/azure-stream.json");
    let cases = vectors["cases"].as_array().cloned().unwrap_or_default();
    assert!(!cases.is_empty(), "no cases");
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    for case in &cases {
        let name = case["name"].as_str().unwrap_or("?");
        let server = serve(case).await;
        let env = ambient(format!("{}/openai/v1", server.uri()));
        let provider = ovo_ai::providers::azure(&http, &env)
            .unwrap_or_else(|e| panic!("{name}: provider: {e}"));
        let model: Model = serde_json::from_value(case["model"].clone())
            .unwrap_or_else(|e| panic!("{name}: model: {e}"));
        let context: Context = serde_json::from_value(case["context"].clone())
            .unwrap_or_else(|e| panic!("{name}: context: {e}"));
        let context = normalize_context(&context);
        let (options, capture) = stream_options(case);
        let mut stream = if case["simple"].as_bool() == Some(true) {
            let mut simple = SimpleStreamOptions::default();
            simple.base = options;
            simple.reasoning = case["options"].get("reasoning").map(|level| {
                serde_json::from_value(level.clone())
                    .unwrap_or_else(|e| panic!("{name}: reasoning: {e}"))
            });
            provider.stream_simple(&model, context, simple)
        } else {
            provider.stream(&model, context, options)
        };
        let mut events = Vec::new();
        while let Some(event) = stream.next().await {
            events.push(recorded(&event, stream.partial()));
        }
        let message = final_message(stream.result().await);
        let events = Value::Array(events);
        assert!(
            js_value_eq(&events, &case["events"]),
            "{name}: events\n  got:  {events}\n  want: {}",
            case["events"]
        );
        let provider_events = {
            let captured = capture
                .provider_events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Value::Array(captured.clone())
        };
        assert!(
            js_value_eq(&provider_events, &case["providerEvents"]),
            "{name}: providerEvents\n  got:  {provider_events}\n  want: {}",
            case["providerEvents"]
        );
        let provider_event_models = {
            let captured = capture
                .provider_event_models
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Value::Array(captured.clone())
        };
        assert!(
            js_value_eq(&provider_event_models, &case["providerEventModels"]),
            "{name}: providerEventModels\n  got:  {provider_event_models}\n  want: {}",
            case["providerEventModels"]
        );
        let statuses = {
            let captured = capture
                .response_statuses
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Value::Array(captured.clone())
        };
        assert!(
            js_value_eq(&statuses, &case["responseStatuses"]),
            "{name}: responseStatuses\n  got:  {statuses}\n  want: {}",
            case["responseStatuses"]
        );
        let requests = server.received_requests().await.unwrap_or_default();
        assert_eq!(
            requests.len(),
            case["requestCount"].as_u64().unwrap_or_default() as usize,
            "{name}: requestCount"
        );
        if name.ends_with("deployment-map-keeps-catalog-id") {
            let expected = if name.starts_with("responses-") {
                "my-gpt"
            } else {
                "my-deepseek"
            };
            let body: Value = serde_json::from_slice(&requests[0].body)
                .unwrap_or_else(|e| panic!("{name}: request body: {e}"));
            assert_eq!(
                body["model"].as_str(),
                Some(expected),
                "{name}: outgoing deployment"
            );
        }
        assert!(
            js_value_eq(&message, &case["message"]),
            "{name}: message\n  got:  {message}\n  want: {}",
            case["message"]
        );
    }
}
