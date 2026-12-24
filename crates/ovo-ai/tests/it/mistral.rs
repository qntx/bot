//! parity: AI-API-MISTRAL
//!
//! `AI-API-MISTRAL` — request preparation parity against the upstream dist
//! `stream`/`streamSimple`: the pre-hook payload, then the method, URL,
//! headers and exact wire bytes after `onPayload` and Mistral's rename pass.

use std::sync::{Arc, Mutex};

use ovo_ai::api::mistral_conversations::{
    MistralConversationsApi, MistralOptions, MistralPromptMode, MistralReasoningEffort,
};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::{CacheRetention, SimpleStreamOptions, StreamOptions};
use ovo_ai::transcript::normalize_context;
use ovo_testkit::support::{js_value_eq, vector_cases};
use serde_json::{Map, Value};

fn vectors() -> Vec<Value> {
    vector_cases("vectors/ai/mistral-request.json")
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
    value.headers = options["headers"].as_object().cloned();
    value.identity = options
        .get("identity")
        .filter(|identity| !identity.is_null())
        .map(|identity| {
            serde_json::from_value(identity.clone()).unwrap_or_else(|e| panic!("identity: {e}"))
        });
    value
}

fn reasoning_effort(value: &str) -> MistralReasoningEffort {
    match value {
        "none" => MistralReasoningEffort::None,
        "low" => MistralReasoningEffort::Low,
        "medium" => MistralReasoningEffort::Medium,
        "high" => MistralReasoningEffort::High,
        "max" => MistralReasoningEffort::Max,
        other => panic!("unknown reasoning effort {other}"),
    }
}

/// `MistralOptions` from a vector case's full stream options.
fn mistral_options(options: &Value) -> MistralOptions {
    let mut value = MistralOptions::default();
    value.base = stream_options(options);
    value.tool_choice = options.get("toolChoice").cloned();
    value.prompt_mode = options["promptMode"].as_str().map(|mode| match mode {
        "reasoning" => MistralPromptMode::Reasoning,
        other => panic!("unknown prompt mode {other}"),
    });
    value.reasoning_effort = options["reasoningEffort"].as_str().map(reasoning_effort);
    value
}

/// `SimpleStreamOptions` from a vector case's options.
fn simple_options(options: &Value) -> SimpleStreamOptions {
    let mut value = SimpleStreamOptions::default();
    value.base = stream_options(options);
    value.reasoning = options
        .get("reasoning")
        .and_then(|level| serde_json::from_value(level.clone()).ok());
    value.tool_choice = options
        .get("toolChoice")
        .and_then(|choice| serde_json::from_value(choice.clone()).ok());
    value
}

/// Install the same deterministic hook the generator installs for every
/// case: capture the pre-hook object, then apply the case's patch,
/// replacement, or `undefined` result.
fn install_payload_hook(case: &Value, options: &mut StreamOptions) -> Arc<Mutex<Vec<Value>>> {
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let patch = case.get("payloadPatch").cloned();
    let replacement = case.get("payloadReplacement").cloned();
    let has_replacement = case
        .as_object()
        .is_some_and(|case| case.contains_key("payloadReplacement"));
    let captured = Arc::clone(&seen);
    options.on_payload = Some(Arc::new(move |payload, _| {
        let patch = patch.clone();
        let replacement = replacement.clone();
        let payload = payload.clone();
        let captured = Arc::clone(&captured);
        Box::pin(async move {
            captured
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(payload.clone());
            if let Some(patch) = patch {
                let mut next = payload.as_object().cloned().unwrap_or_default();
                if let Some(keys) = patch["delete"].as_array() {
                    for key in keys {
                        next.shift_remove(key.as_str().unwrap_or_default());
                    }
                }
                if let Some(set) = patch["set"].as_object() {
                    for (key, value) in set {
                        next.insert(key.clone(), value.clone());
                    }
                }
                return Some(Value::Object(next));
            }
            if has_replacement {
                return replacement;
            }
            None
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

/// parity: AI-API-MISTRAL
#[tokio::test]
async fn mistral_request() {
    let api = MistralConversationsApi::new(http());
    for case in vectors() {
        let name = case["name"].as_str().unwrap_or("?");
        assert_eq!(
            case["request"]["method"].as_str().unwrap_or("POST"),
            "POST",
            "{name}: vector method"
        );
        let model: ovo_ai::types::model::Model = serde_json::from_value(case["model"].clone())
            .unwrap_or_else(|e| panic!("{name}: model: {e}"));
        let context: ovo_ai::types::context::Context =
            serde_json::from_value(case["context"].clone())
                .unwrap_or_else(|e| panic!("{name}: context: {e}"));
        let transcript = normalize_context(&context);
        let mut options = if case["simple"].as_bool() == Some(true) {
            MistralOptions::from_simple(&model, &transcript, &simple_options(&case["options"]))
                .unwrap_or_else(|error| panic!("{name}: simple options: {error}"))
        } else {
            mistral_options(&case["options"])
        };
        let hook_seen = install_payload_hook(&case, &mut options.base);
        let prepared = api.prepare(&model, &transcript, &options).await;
        assert_hook_seen(&case, &hook_seen);
        if let Some(expected_error) = case["request"]["error"].as_str() {
            assert_eq!(
                prepared.err().as_deref(),
                Some(expected_error),
                "{name}: error"
            );
            continue;
        }
        let request = prepared.unwrap_or_else(|e| panic!("{name}: prepare: {e}"));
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

/// Concurrent preparation shares neither the collision maps nor header state,
/// and request `Debug` cannot leak the bearer tokens those headers carry.
#[tokio::test]
async fn mistral_prepare_state_is_request_local_and_debug_redacts() {
    let case = vectors()
        .into_iter()
        .find(|case| case["name"].as_str() == Some("foreign-tool-call-id-collisions"))
        .unwrap_or_else(|| panic!("collision vector missing"));
    let model: ovo_ai::types::model::Model =
        serde_json::from_value(case["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    let context: ovo_ai::types::context::Context =
        serde_json::from_value(case["context"].clone()).unwrap_or_else(|e| panic!("context: {e}"));
    let transcript = normalize_context(&context);
    let make_options = |key: &str| {
        let mut options = mistral_options(&case["options"]);
        options.base.api_key = Some(secrecy::SecretString::from(key.to_owned()));
        options
    };
    let first_options = make_options("sk-first");
    let second_options = make_options("sk-second");
    let api = MistralConversationsApi::new(http());
    let (first, second) = tokio::join!(
        api.prepare(&model, &transcript, &first_options),
        api.prepare(&model, &transcript, &second_options)
    );
    let first = first.unwrap_or_else(|error| panic!("first: {error}"));
    let second = second.unwrap_or_else(|error| panic!("second: {error}"));
    assert_eq!(first.body, second.body, "tool ids are request-local");
    assert_eq!(
        first.headers["authorization"].as_str(),
        Some("Bearer sk-first")
    );
    assert_eq!(
        second.headers["authorization"].as_str(),
        Some("Bearer sk-second")
    );
    let debug = format!("{first:?} {second:?}");
    assert!(!debug.contains("sk-first"), "first key in Debug: {debug}");
    assert!(!debug.contains("sk-second"), "second key in Debug: {debug}");
    assert!(!debug.contains("Bearer"), "bearer value in Debug: {debug}");
}
