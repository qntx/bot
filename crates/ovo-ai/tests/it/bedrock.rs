//! parity: AI-API-BEDROCK
//!
//! `AI-API-BEDROCK` — command-input, encoded-path and body-byte parity for
//! Bedrock request preparation, including the SDK schema reordering applied
//! after payload-hook replacement.

use std::sync::{Arc, Mutex};

use ovo_ai::api::bedrock_converse_stream::{
    BedrockOptions, BedrockThinkingDisplay, prepare_payload,
};
use ovo_ai::auth::env::MapEnv;
use ovo_testkit::support::vector_cases;
use serde_json::{Map, Value};

fn parse_model(case: &Value) -> ovo_ai::types::model::Model {
    let name = case["name"].as_str().unwrap_or("?");
    serde_json::from_value(case["model"].clone()).unwrap_or_else(|e| panic!("{name}: model: {e}"))
}

fn bedrock_options(options: &Value) -> BedrockOptions {
    let mut value = BedrockOptions::default();
    value.base.api_key = options["apiKey"]
        .as_str()
        .map(|key| secrecy::SecretString::from(key.to_owned()));
    value.base.temperature = options["temperature"].as_f64();
    value.base.max_tokens = options["maxTokens"].as_u64();
    value.base.session_id = options["sessionId"].as_str().map(str::to_owned);
    value.base.env = options["env"].as_object().cloned();
    value.base.cache_retention = options
        .get("cacheRetention")
        .and_then(|retention| serde_json::from_value(retention.clone()).ok());
    value.region = options["region"].as_str().map(str::to_owned);
    value.profile = options["profile"].as_str().map(str::to_owned);
    value.bearer_token = options["bearerToken"]
        .as_str()
        .map(|token| secrecy::SecretString::from(token.to_owned()));
    value.tool_choice = options.get("toolChoice").cloned();
    value.reasoning = options
        .get("reasoning")
        .and_then(|level| serde_json::from_value(level.clone()).ok());
    value.thinking_budgets = options
        .get("thinkingBudgets")
        .and_then(|budgets| serde_json::from_value(budgets.clone()).ok());
    value.interleaved_thinking = options["interleavedThinking"].as_bool();
    value.thinking_display = options["thinkingDisplay"]
        .as_str()
        .map(|display| match display {
            "summarized" => BedrockThinkingDisplay::Summarized,
            "omitted" => BedrockThinkingDisplay::Omitted,
            other => panic!("unknown thinking display {other}"),
        });
    value.request_metadata = options["requestMetadata"].as_object().cloned();
    value
}

/// The process environment a vector case establishes while pi runs.
fn ambient_env(case: &Value) -> MapEnv {
    let values = case
        .get("processEnv")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(key, value)| value.as_str().map(|value| (key.clone(), value.to_owned())))
        .collect::<Vec<_>>();
    MapEnv::new(values)
}

/// `SimpleStreamOptions` from a vector case's options.
fn simple_options(options: &Value) -> ovo_ai::options::SimpleStreamOptions {
    let mut value = ovo_ai::options::SimpleStreamOptions::default();
    value.base.api_key = options["apiKey"]
        .as_str()
        .map(|key| secrecy::SecretString::from(key.to_owned()));
    value.base.temperature = options["temperature"].as_f64();
    value.base.max_tokens = options["maxTokens"].as_u64();
    value.base.session_id = options["sessionId"].as_str().map(str::to_owned);
    value.base.env = options["env"].as_object().cloned();
    value.base.cache_retention = options
        .get("cacheRetention")
        .and_then(|retention| serde_json::from_value(retention.clone()).ok());
    value.reasoning = options
        .get("reasoning")
        .and_then(|level| serde_json::from_value(level.clone()).ok());
    value.tool_choice = options
        .get("toolChoice")
        .and_then(|choice| serde_json::from_value(choice.clone()).ok());
    value.thinking_budgets = options
        .get("thinkingBudgets")
        .and_then(|budgets| serde_json::from_value(budgets.clone()).ok());
    value
}

/// Build the vector case's `onPayload` callback and capture the exact input it sees.
fn payload_hook(case: &Value, seen: Arc<Mutex<Vec<Value>>>) -> ovo_ai::options::OnPayload {
    let patch = case.get("payloadPatch").and_then(Value::as_object).cloned();
    Arc::new(move |params, _| {
        if let Ok(mut seen) = seen.lock() {
            seen.push(params.clone());
        }
        let Some(patch) = patch.clone() else {
            return Box::pin(async move { None });
        };
        let deletes: Vec<String> = patch
            .get("delete")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
        let set = patch
            .get("set")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let mut next: Map<String, Value> = params.as_object().cloned().unwrap_or_default();
        for key in &deletes {
            next.shift_remove(key);
        }
        for (key, value) in &set {
            next.insert(key.clone(), value.clone());
        }
        Box::pin(async move { Some(Value::Object(next)) })
    })
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_request() {
    let cases = vector_cases("vectors/ai/bedrock-request.json");
    assert!(!cases.is_empty(), "no request cases");
    for case in &cases {
        let name = case["name"].as_str().unwrap_or("?");
        let model = parse_model(case);
        let context: ovo_ai::types::context::Context =
            serde_json::from_value(case["context"].clone())
                .unwrap_or_else(|e| panic!("{name}: context: {e}"));
        let transcript = ovo_ai::transcript::normalize_context(&context);
        let mut options = if case["simple"].as_bool() == Some(true) {
            let simple = simple_options(&case["options"]);
            BedrockOptions::from_simple(&model, &transcript, &simple)
        } else {
            bedrock_options(&case["options"])
        };
        let seen = Arc::new(Mutex::new(Vec::new()));
        options.base.on_payload = Some(payload_hook(case, Arc::clone(&seen)));
        let ambient_env = ambient_env(case);
        let prepared = prepare_payload(
            &model,
            &transcript,
            &options,
            &ambient_env,
            case["disablePreferredStrictTools"].as_bool() == Some(true),
        )
        .await;
        let seen_values = {
            let seen = seen
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            seen.clone()
        };
        let expected_hook = case.get("hookPayload").filter(|value| !value.is_null());
        if let Some(expected_hook) = expected_hook {
            assert_eq!(seen_values.len(), 1, "{name}: payload hook call count");
            let actual_hook = ovo_ai::json::to_string(&seen_values[0])
                .unwrap_or_else(|error| panic!("{name}: hook payload json: {error}"));
            let expected_hook = ovo_ai::json::to_string(expected_hook)
                .unwrap_or_else(|error| panic!("{name}: expected hook json: {error}"));
            assert_eq!(actual_hook, expected_hook, "{name}: hook payload");
        } else {
            assert!(
                seen_values.is_empty(),
                "{name}: payload hook unexpectedly ran"
            );
        }
        if let Some(expected_error) = case["request"]["error"].as_str() {
            assert_eq!(
                prepared.err().as_deref(),
                Some(expected_error),
                "{name}: error"
            );
            continue;
        }
        let payload = prepared.unwrap_or_else(|e| panic!("{name}: prepare: {e}"));
        assert_eq!(
            payload.path,
            case["request"]["path"].as_str().unwrap_or_default(),
            "{name}: path"
        );
        let expected = case["request"]["body"].as_str().unwrap_or_default();
        assert_eq!(
            String::from_utf8_lossy(&payload.body),
            expected,
            "{name}: body\n  got: {}\n  want: {expected}",
            String::from_utf8_lossy(&payload.body)
        );
        assert_eq!(
            payload.has_preferred_strict_tools,
            case["expectHasPreferredStrictTools"].as_bool() == Some(true),
            "{name}: preferred strict tools flag"
        );
    }
}

#[tokio::test]
async fn bedrock_rejects_malformed_hook_payload() {
    let cases = vector_cases("vectors/ai/bedrock-request.json");
    let case = &cases[0];
    let model = parse_model(case);
    let context: ovo_ai::types::context::Context =
        serde_json::from_value(case["context"].clone()).unwrap_or_else(|e| panic!("context: {e}"));
    let transcript = ovo_ai::transcript::normalize_context(&context);
    let mut options = BedrockOptions::default();
    let model_id = model.id.clone();
    options.base.on_payload = Some(Arc::new(move |_, _| {
        let replacement = serde_json::json!({"modelId": model_id, "messages": "not-an-array"});
        Box::pin(async move { Some(replacement) })
    }));
    let error = prepare_payload(&model, &transcript, &options, &MapEnv::default(), false)
        .await
        .err()
        .unwrap_or_else(|| panic!("malformed payload prepared successfully"));
    assert!(
        error.contains("$.messages") && error.contains("expected an array"),
        "unexpected error: {error}"
    );
}

#[tokio::test]
async fn bedrock_rejects_invalid_request_metadata() {
    let cases = vector_cases("vectors/ai/bedrock-request.json");
    let case = &cases[0];
    let model = parse_model(case);
    let context: ovo_ai::types::context::Context =
        serde_json::from_value(case["context"].clone()).unwrap_or_else(|e| panic!("context: {e}"));
    let transcript = ovo_ai::transcript::normalize_context(&context);
    let too_many =
        Map::from_iter((0..51).map(|index| (format!("key-{index}"), Value::from("value"))));
    let long_key = Map::from_iter([("k".repeat(65), Value::from("value"))]);
    let reserved_key = Map::from_iter([("aws:account".to_owned(), Value::from("value"))]);
    let long_value = Map::from_iter([("key".to_owned(), Value::from("v".repeat(257)))]);
    for (metadata, expected) in [
        (too_many, "at most 50 metadata pairs"),
        (long_key, "at most 64 characters"),
        (reserved_key, "without the aws: prefix"),
        (long_value, "at most 256 characters"),
    ] {
        let mut options = BedrockOptions::default();
        options.request_metadata = Some(metadata);
        let error = prepare_payload(&model, &transcript, &options, &MapEnv::default(), false)
            .await
            .err()
            .unwrap_or_else(|| panic!("invalid metadata prepared successfully"));
        assert!(
            error.contains("$.requestMetadata") && error.contains(expected),
            "unexpected error: {error}"
        );
    }
}

#[test]
fn bedrock_options_debug_redacts_private_contents() {
    let mut options = BedrockOptions::default();
    options.bearer_token = Some(secrecy::SecretString::from("bedrock-secret".to_owned()));
    options.request_metadata = Some(Map::from_iter([(
        "team".to_owned(),
        Value::from("metadata-secret"),
    )]));
    let debug = format!("{options:?}");
    assert!(!debug.contains("bedrock-secret"), "{debug}");
    assert!(!debug.contains("metadata-secret"), "{debug}");

    let payload = ovo_ai::api::bedrock_converse_stream::BedrockPayload {
        path: "/model/model-id/converse-stream".to_owned(),
        body: b"private prompt contents".to_vec(),
        has_preferred_strict_tools: false,
    };
    let payload_debug = format!("{payload:?}");
    assert!(
        !payload_debug.contains("private prompt contents"),
        "{payload_debug}"
    );
}
