//! `AI-API-PI-MESSAGES` — request preparation parity against the upstream
//! dist `stream`/`streamSimple`: the pre-hook payload, then the method, URL,
//! headers and exact wire bytes after `onPayload`.

use std::sync::{Arc, Mutex};

use ovo_ai::api::pi_messages::{PiMessagesApi, PiMessagesOptions};
use ovo_ai::auth::env::{Env, MapEnv};
use ovo_ai::http::client::{HttpClient, HttpClientConfig, RequestPolicy};
use ovo_ai::options::{CacheRetention, SimpleStreamOptions, StreamOptions};
use ovo_ai::provider::ChatApi;
use ovo_ai::transcript::normalize_context;
use ovo_testkit::support::{js_value_eq, vector_cases};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

fn vectors() -> Vec<Value> {
    vector_cases("vectors/ai/pi-messages-request.json")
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
    value.identity = options
        .get("identity")
        .filter(|identity| !identity.is_null())
        .map(|identity| {
            serde_json::from_value(identity.clone()).unwrap_or_else(|e| panic!("identity: {e}"))
        });
    value
}

fn decoded<T: serde::de::DeserializeOwned>(options: &Value, key: &str) -> Option<T> {
    options
        .get(key)
        .filter(|value| !value.is_null())
        .map(|value| serde_json::from_value(value.clone()).unwrap_or_else(|e| panic!("{key}: {e}")))
}

fn pi_messages_options(options: &Value) -> PiMessagesOptions {
    let mut value = PiMessagesOptions::default();
    value.base = stream_options(options);
    value.reasoning = decoded(options, "reasoning");
    value.tool_choice = options.get("toolChoice").cloned();
    value.debug = options["debug"].as_bool() == Some(true);
    value
}

fn simple_options(options: &Value) -> SimpleStreamOptions {
    let mut value = SimpleStreamOptions::default();
    value.base = stream_options(options);
    value.reasoning = decoded(options, "reasoning");
    value.tool_choice = decoded(options, "toolChoice");
    value
}

/// The generator's deterministic `onPayload`: capture the pre-hook object,
/// then return the case's replacement or `undefined`.
fn install_payload_hook(case: &Value, options: &mut StreamOptions) -> Arc<Mutex<Vec<Value>>> {
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    if case["captureHook"].as_bool() != Some(true) {
        return seen;
    }
    let replacement = case.get("payloadReplacement").cloned();
    let captured = Arc::clone(&seen);
    options.on_payload = Some(Arc::new(move |payload, _| {
        let replacement = replacement.clone();
        let payload = payload.clone();
        let captured = Arc::clone(&captured);
        Box::pin(async move {
            captured
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(payload.clone());
            Ok(replacement)
        })
    }));
    seen
}

/// Object keys are part of the object a hook can observe (`Object.keys` and
/// spread order), so the pre-hook comparison checks order recursively even
/// though equality of the values themselves is order-insensitive.
fn same_json_key_order(got: &Value, want: &Value) -> bool {
    match (got, want) {
        (Value::Object(got), Value::Object(want)) => {
            got.keys().eq(want.keys())
                && got.iter().all(|(key, value)| {
                    want.get(key)
                        .is_some_and(|want| same_json_key_order(value, want))
                })
        }
        (Value::Array(got), Value::Array(want)) => {
            got.len() == want.len()
                && got
                    .iter()
                    .zip(want.iter())
                    .all(|(got, want)| same_json_key_order(got, want))
        }
        _ => true,
    }
}

fn assert_hook_seen(case: &Value, hook_seen: &Arc<Mutex<Vec<Value>>>) {
    let name = case["name"].as_str().unwrap_or("?");
    let seen = hook_seen
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let expected = case
        .get("hookSeen")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    assert_eq!(seen.len(), expected.len(), "{name}: hook call count");
    for (index, (got, want)) in seen.iter().zip(expected.iter()).enumerate() {
        assert!(
            js_value_eq(got, want),
            "{name}: pre-hook payload {index}\n  got:  {got}\n  want: {want}"
        );
        assert!(
            same_json_key_order(got, want),
            "{name}: pre-hook key order {index}\n  got:  {got}\n  want: {want}"
        );
    }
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

fn header_pairs(headers: &Map<String, Value>, keep_user_agent: bool) -> Vec<(String, String)> {
    let mut pairs: Vec<(String, String)> = headers
        .iter()
        .filter(|(name, _)| keep_user_agent || !name.eq_ignore_ascii_case("user-agent"))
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

/// parity: AI-API-PI-MESSAGES
#[tokio::test]
async fn pi_messages_request() {
    for case in vectors() {
        let name = case["name"].as_str().unwrap_or("?");
        let model: ovo_ai::types::model::Model = serde_json::from_value(case["model"].clone())
            .unwrap_or_else(|e| panic!("{name}: model: {e}"));
        let context: ovo_ai::types::context::Context =
            serde_json::from_value(case["context"].clone())
                .unwrap_or_else(|e| panic!("{name}: context: {e}"));
        let transcript = normalize_context(&context);
        let (options, hook_seen) = if case["simple"].as_bool() == Some(true) {
            let mut simple = simple_options(&case["options"]);
            let hook_seen = install_payload_hook(&case, &mut simple.base);
            let options = PiMessagesOptions::from_simple(&simple);
            (options, hook_seen)
        } else {
            let mut options = pi_messages_options(&case["options"]);
            let hook_seen = install_payload_hook(&case, &mut options.base);
            (options, hook_seen)
        };
        let api = PiMessagesApi::new(http(), ambient(&case));
        let prepared = api.prepare(&model, &transcript, &options).await;
        assert_hook_seen(&case, &hook_seen);
        if let Some(expected_error) = case["request"]["error"].as_str() {
            // header-error-values: retain the operation, not Node's quoted input.
            let expected_error = match expected_error {
                "Headers.append: \"bad name\" is an invalid header name." => {
                    "Headers.append: invalid header name."
                }
                other => other,
            };
            assert_eq!(
                prepared.err().as_deref(),
                Some(expected_error),
                "{name}: error"
            );
            continue;
        }
        let request = prepared.unwrap_or_else(|e| panic!("{name}: prepare: {e}"));
        assert_eq!(
            case["request"]["method"].as_str(),
            Some("POST"),
            "{name}: vector method"
        );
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
        let keep_user_agent = expected.iter().any(|(header, _)| header == "user-agent");
        assert_eq!(
            header_pairs(&request.headers, keep_user_agent),
            expected,
            "{name}: headers"
        );
    }
}

#[tokio::test]
async fn pi_header_bytes_are_local() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(204))
        .mount(&server)
        .await;
    let client = http();
    client
        .post_json(
            &server.uri(),
            &bytes::Bytes::from_static(b"{}"),
            &[("x-label", "café")],
            &RequestPolicy::default(),
            &CancellationToken::new(),
            &|| 0.5,
        )
        .await
        .unwrap();
    let mut case = vectors()[0].clone();
    case["model"]["baseUrl"] = Value::from(server.uri());
    case["options"]["headers"] = serde_json::json!({"x-label": "café"});
    let model = serde_json::from_value(case["model"].clone()).unwrap();
    let context = serde_json::from_value(case["context"].clone()).unwrap();
    let api = PiMessagesApi::new(client, ambient(&case));
    api.stream(
        &model,
        normalize_context(&context),
        stream_options(&case["options"]),
    )
    .result()
    .await;
    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests[0].headers["x-label"].as_bytes(), b"caf\xc3\xa9");
    assert_eq!(requests[1].headers["x-label"].as_bytes(), b"caf\xe9");
}

#[tokio::test]
async fn pi_messages_prepare_debug_hides_request_values() {
    let mut case = vectors()[0].clone();
    case["model"]["baseUrl"] = serde_json::json!("https://example.test?token=query-secret");
    case["options"]["headers"] = serde_json::json!({"x-api-key": "header-secret"});
    let model: ovo_ai::types::model::Model =
        serde_json::from_value(case["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    let context: ovo_ai::types::context::Context =
        serde_json::from_value(case["context"].clone()).unwrap_or_else(|e| panic!("context: {e}"));
    let transcript = normalize_context(&context);
    let options = pi_messages_options(&case["options"]);
    let api = PiMessagesApi::new(http(), ambient(&case));

    let request = api
        .prepare(&model, &transcript, &options)
        .await
        .unwrap_or_else(|e| panic!("prepare: {e}"));
    let debug = format!("{request:?}");

    for hidden in [
        "radius-test-key",
        "header-secret",
        "query-secret",
        "example.test",
        "hello",
    ] {
        assert!(!debug.contains(hidden), "{hidden} visible in {debug}");
    }
}
