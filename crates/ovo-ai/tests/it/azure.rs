//! `AI-API-AZURE`: request-shape parity for both Azure routes against the
//! published provider. Responses cases replay through the adapter's single
//! `prepare` path; Chat Completions cases go through provider dispatch so the
//! endpoint resolution and deployment-substituting wrapper are exercised.

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use ovo_ai::api::azure_openai_responses::{AzureOpenAiResponsesApi, AzureOpenAiResponsesOptions};
use ovo_ai::auth::env::{Env, MapEnv};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::{CacheRetention, SimpleStreamOptions, StreamOptions};
use ovo_ai::provider::Provider;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_ai::types::model::Model;
use ovo_testkit::support::{js_value_eq, vector_cases};
use serde_json::{Map, Value};
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn vectors() -> Vec<Value> {
    vector_cases("vectors/ai/azure-request.json")
}

fn http() -> Arc<HttpClient> {
    Arc::new(HttpClient::new(HttpClientConfig::default()))
}

/// The stream option fields the vectors set.
fn stream_options(options: &Value) -> StreamOptions {
    let mut value = StreamOptions::default();
    value.api_key = options["apiKey"]
        .as_str()
        .map(|key| secrecy::SecretString::from(key.to_owned()));
    value.temperature = options["temperature"].as_f64();
    value.max_tokens = options["maxTokens"].as_u64();
    value.max_retries = options["maxRetries"]
        .as_u64()
        .and_then(|count| u32::try_from(count).ok());
    value.cache_retention = options["cacheRetention"]
        .as_str()
        .map(|retention| match retention {
            "long" => CacheRetention::Long,
            "none" => CacheRetention::None,
            _ => CacheRetention::Short,
        });
    value.session_id = options["sessionId"].as_str().map(str::to_owned);
    value.env = options["env"].as_object().cloned();
    value.headers = options["headers"].as_object().cloned();
    value.sampling_params = options["samplingParams"].as_object().cloned();
    value
}

fn decoded<T: serde::de::DeserializeOwned>(options: &Value, key: &str) -> Option<T> {
    options
        .get(key)
        .filter(|value| !value.is_null())
        .map(|value| serde_json::from_value(value.clone()).unwrap_or_else(|e| panic!("{key}: {e}")))
}

fn azure_options(options: &Value) -> AzureOpenAiResponsesOptions {
    let mut value = AzureOpenAiResponsesOptions::default();
    value.base = stream_options(options);
    value.reasoning_effort = decoded(options, "reasoningEffort");
    value.reasoning_summary = decoded(options, "reasoningSummary");
    value.tool_choice = options.get("toolChoice").cloned();
    value.azure_base_url = options["azureBaseUrl"].as_str().map(str::to_owned);
    value.azure_resource_name = options["azureResourceName"].as_str().map(str::to_owned);
    value.azure_api_version = options["azureApiVersion"].as_str().map(str::to_owned);
    value.azure_deployment_name = options["azureDeploymentName"].as_str().map(str::to_owned);
    value
}

fn simple_options(options: &Value) -> SimpleStreamOptions {
    let mut value = SimpleStreamOptions::default();
    value.base = stream_options(options);
    value.reasoning = decoded(options, "reasoning");
    value.tool_choice = decoded(options, "toolChoice");
    value
}

/// The generator's deterministic `onPayload`: capture the substituted
/// params, delete keys, then assign set keys in JavaScript object order.
fn install_payload_hook(case: &Value, options: &mut StreamOptions) -> Arc<Mutex<Vec<Value>>> {
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    if case["payloadPatch"].is_null()
        && case["payloadUndefined"].as_bool() != Some(true)
        && case["payloadNull"].as_bool() != Some(true)
        && case["captureHook"].as_bool() != Some(true)
    {
        return seen;
    }
    let patch = case["payloadPatch"].clone();
    let undefined = case["payloadUndefined"].as_bool() == Some(true);
    let null_replacement = case["payloadNull"].as_bool() == Some(true);
    let captured = Arc::clone(&seen);
    options.on_payload = Some(Arc::new(move |payload, model| {
        let patch = patch.clone();
        let payload = payload.clone();
        let catalog_id = model.id.clone();
        let captured = Arc::clone(&captured);
        Box::pin(async move {
            captured
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(serde_json::json!({
                    "model": payload,
                    "catalogId": catalog_id,
                }));
            if null_replacement {
                return Ok(Some(Value::Null));
            }
            if undefined {
                return Ok(None);
            }
            if patch.is_null() {
                return Ok(None);
            }
            let mut params = payload.as_object().cloned().unwrap_or_default();
            if let Some(keys) = patch["delete"].as_array() {
                for key in keys {
                    params.shift_remove(key.as_str().unwrap_or_default());
                }
            }
            if let Some(set) = patch["set"].as_object() {
                for (key, value) in set {
                    params.insert(key.clone(), value.clone());
                }
            }
            Ok(Some(Value::Object(params)))
        })
    }));
    seen
}

fn ambient(case: &Value) -> Arc<dyn Env> {
    Arc::new(MapEnv::new(
        case["ambientEnv"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(key, value)| (key.clone(), value.as_str().unwrap_or_default().to_owned())),
    ))
}

fn model_and_context(case: &Value) -> (Model, Context) {
    let name = case["name"].as_str().unwrap_or("?");
    let model: Model = serde_json::from_value(case["model"].clone())
        .unwrap_or_else(|e| panic!("{name}: model: {e}"));
    let context: Context = serde_json::from_value(case["context"].clone())
        .unwrap_or_else(|e| panic!("{name}: context: {e}"));
    (model, context)
}

fn header_pairs(headers: &Map<String, Value>, skip_user_agent: bool) -> Vec<(String, String)> {
    let mut pairs: Vec<(String, String)> = headers
        .iter()
        .filter(|(name, _)| !skip_user_agent || !name.eq_ignore_ascii_case("user-agent"))
        .map(|(name, value)| {
            (
                name.to_lowercase(),
                value.as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect();
    pairs.sort();
    pairs
}

fn expected_header_pairs(request: &Value) -> Vec<(String, String)> {
    let mut pairs: Vec<(String, String)> = request["headers"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(name, value)| (name.clone(), value.as_str().unwrap_or_default().to_owned()))
        .collect();
    pairs.sort();
    pairs
}

fn assert_hook_seen(case: &Value, hook_seen: &Arc<Mutex<Vec<Value>>>) {
    let name = case["name"].as_str().unwrap_or("?");
    if let Some(expected_hook) = case.get("hookSeen") {
        let seen = hook_seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(seen.len(), 1, "{name}: hook calls");
        assert!(
            js_value_eq(&seen[0], expected_hook),
            "{name}: hook order\n  got:  {}\n  want: {expected_hook}",
            seen[0]
        );
    }
}

async fn replay_responses(case: &Value) {
    let name = case["name"].as_str().unwrap_or("?");
    let (model, context) = model_and_context(case);
    let transcript = normalize_context(&context);
    let mut options = if case["simple"].as_bool() == Some(true) {
        AzureOpenAiResponsesOptions::from_simple(
            &model,
            &transcript,
            &simple_options(&case["options"]),
        )
    } else {
        azure_options(&case["options"])
    };
    let hook_seen = install_payload_hook(case, &mut options.base);
    let api = AzureOpenAiResponsesApi::new(http(), ambient(case));
    let built = api.prepare(&model, &transcript, &options).await;
    if let Some(expected) = case["request"]["error"].as_str() {
        assert_eq!(built.err().as_deref(), Some(expected), "{name}: error");
        assert_hook_seen(case, &hook_seen);
        return;
    }
    let request = built.unwrap_or_else(|e| panic!("{name}: prepare: {e}"));
    assert_hook_seen(case, &hook_seen);
    assert_eq!(
        request.url,
        case["request"]["url"].as_str().unwrap_or_default(),
        "{name}: url"
    );
    assert_eq!(
        String::from_utf8_lossy(&request.body),
        case["request"]["body"].as_str().unwrap_or_default(),
        "{name}: body"
    );
    let expected = expected_header_pairs(&case["request"]);
    let keeps_user_agent = expected.iter().any(|(header, _)| header == "user-agent");
    assert_eq!(
        header_pairs(&request.headers, !keeps_user_agent),
        expected,
        "{name}: headers"
    );
}

/// Rewrite only the endpoint host of a successful Completions case to the
/// mock server, preserving the path and query the case's endpoint resolves
/// to. The frozen vector still supplies the expected path, headers and body;
/// the wrapper's own resolution path runs unchanged underneath.
fn completions_replay_base(case: &Value, server_uri: &str) -> String {
    let source = case["options"]["env"]["AZURE_OPENAI_BASE_URL"].as_str();
    let Some(source) = source else {
        return format!("{server_uri}/openai/v1");
    };
    let Ok(url) = url::Url::parse(source.trim().trim_end_matches('/')) else {
        return format!("{server_uri}/openai/v1");
    };
    let host = url.host_str().unwrap_or_default();
    let azure_host = host.ends_with(".openai.azure.com")
        || host.ends_with(".cognitiveservices.azure.com")
        || host.ends_with(".ai.azure.com");
    let normalized_path = url.path().trim_end_matches('/');
    let normalize = azure_host
        && (normalized_path.is_empty()
            || normalized_path == "/"
            || normalized_path == "/openai"
            || normalized_path == "/openai/v1/responses");
    let mut rewritten =
        url::Url::parse(server_uri).unwrap_or_else(|error| panic!("mock server url: {error}"));
    if normalize {
        rewritten.set_path("/openai/v1");
        rewritten.set_query(None);
    } else {
        rewritten.set_path(normalized_path);
        rewritten.set_query(url.query());
    }
    rewritten.to_string().trim_end_matches('/').to_owned()
}

fn completions_replay_options(case: &Value, base_url: &str) -> Value {
    let mut options = case["options"].clone();
    if let Some(object) = options.as_object_mut() {
        // Rust's typed provider entry point cannot carry the Responses-only
        // azureBaseUrl field; the same value enters the completions wrapper
        // through the provider-scoped environment it resolves per call.
        let env = object
            .entry(String::from("env"))
            .or_insert_with(|| Value::Object(Map::new()));
        if let Some(env) = env.as_object_mut() {
            env.insert("AZURE_OPENAI_BASE_URL".into(), Value::from(base_url));
        }
    }
    options
}

async fn replay_completions(case: &Value) {
    let name = case["name"].as_str().unwrap_or("?");
    let (model, context) = model_and_context(case);
    let transcript = normalize_context(&context);
    if let Some(expected) = case["request"]["error"].as_str() {
        let provider = ovo_ai::providers::azure(&http(), &ambient(case))
            .unwrap_or_else(|e| panic!("{name}: provider: {e}"));
        let stream = provider.stream(&model, transcript, stream_options(&case["options"]));
        let message = stream.result().await;
        assert_eq!(
            message.error_message.as_deref(),
            Some(expected),
            "{name}: error"
        );
        return;
    }

    let server = MockServer::start().await;
    let sse = [
        r#"data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":0,"model":"deployment","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}"#,
        "",
        r#"data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":0,"model":"deployment","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        "",
        r#"data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":0,"model":"deployment","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#,
        "",
        "data: [DONE]",
        "",
        "",
    ]
    .join("\n");
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse),
        )
        .mount(&server)
        .await;

    let replay_base = completions_replay_base(case, &server.uri());
    let raw_options = completions_replay_options(case, &replay_base);
    let mut base = stream_options(&raw_options);
    let hook_seen = install_payload_hook(case, &mut base);
    let provider = ovo_ai::providers::azure(&http(), &ambient(case))
        .unwrap_or_else(|e| panic!("{name}: provider: {e}"));
    let mut stream = if case["simple"].as_bool() == Some(true) {
        let mut simple = simple_options(&raw_options);
        simple.base = base;
        provider.stream_simple(&model, transcript, simple)
    } else {
        provider.stream(&model, transcript, base)
    };
    while stream.next().await.is_some() {}
    let _ = stream.result().await;

    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(requests.len(), 1, "{name}: request count");
    let sent = &requests[0];
    let expected_url = url::Url::parse(case["request"]["url"].as_str().unwrap_or_default())
        .unwrap_or_else(|e| panic!("{name}: expected url: {e}"));
    assert_eq!(sent.url.path(), expected_url.path(), "{name}: path");
    assert_eq!(sent.url.query(), expected_url.query(), "{name}: query");
    assert_eq!(
        String::from_utf8_lossy(&sent.body),
        case["request"]["body"].as_str().unwrap_or_default(),
        "{name}: body"
    );
    for (header, expected) in expected_header_pairs(&case["request"]) {
        let got = sent
            .headers
            .get(&header)
            .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned());
        assert_eq!(
            got.as_deref(),
            Some(expected.as_str()),
            "{name}: header {header}"
        );
    }
    assert!(
        !sent.headers.contains_key("x-drop"),
        "{name}: suppressed header was sent"
    );
    assert_hook_seen(case, &hook_seen);
}

/// parity: AI-API-AZURE
#[tokio::test]
async fn azure_request() {
    for case in vectors() {
        match case["model"]["api"].as_str() {
            Some("azure-openai-responses") => replay_responses(&case).await,
            Some("openai-completions") => replay_completions(&case).await,
            other => panic!("unknown api {other:?}"),
        }
    }
}
