//! parity: AI-API-BEDROCK
//!
//! `AI-API-BEDROCK` — command-input, encoded-path and body-byte parity for
//! Bedrock request preparation, including the SDK schema reordering applied
//! after payload-hook replacement.

use std::sync::{Arc, Mutex};

use ovo_ai::api::bedrock_converse_stream::{
    BedrockOptions, BedrockPrepareError, BedrockThinkingDisplay, RequestMetadata, prepare_payload,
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
    value.request_metadata = options["requestMetadata"].as_object().map(|metadata| {
        metadata
            .iter()
            .map(|(key, metadata_value)| {
                (
                    key.clone(),
                    metadata_value
                        .as_str()
                        .unwrap_or_else(|| panic!("vector metadata value must be a string"))
                        .to_owned(),
                )
            })
            .collect()
    });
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

/// The first vector case as a typed model and transcript.
fn first_vector_model_transcript() -> (
    ovo_ai::types::model::Model,
    ovo_ai::transcript::TranscriptContext,
) {
    let cases = vector_cases("vectors/ai/bedrock-request.json");
    let case = &cases[0];
    let model = parse_model(case);
    let context: ovo_ai::types::context::Context =
        serde_json::from_value(case["context"].clone()).unwrap_or_else(|e| panic!("context: {e}"));
    let transcript = ovo_ai::transcript::normalize_context(&context);
    (model, transcript)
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
    let replace = case.get("payloadReplace").cloned();
    Arc::new(move |params, _| {
        if let Ok(mut seen) = seen.lock() {
            seen.push(params.clone());
        }
        if let Some(replace) = replace.clone() {
            return Box::pin(async move { Ok(Some(replace)) });
        }
        let Some(patch) = patch.clone() else {
            return Box::pin(async move { Ok(None) });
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
        Box::pin(async move { Ok(Some(Value::Object(next))) })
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
            let actual_error = prepared.as_ref().err().map(ToString::to_string);
            assert_eq!(
                actual_error.as_deref(),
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

#[test]
fn bedrock_simple_clamps_thinking_to_pi_context_margin() {
    let cases = vector_cases("vectors/ai/bedrock-request.json");
    let case = cases
        .iter()
        .find(|case| case["name"].as_str() == Some("simple-budget-claude"))
        .unwrap_or_else(|| panic!("simple-budget-claude case missing"));
    let model = parse_model(case);
    let usage = serde_json::json!({
        "input": 0,
        "output": 0,
        "cacheRead": 0,
        "cacheWrite": 0,
        "totalTokens": 129_997,
        "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0 }
    });
    let context: ovo_ai::types::context::Context = serde_json::from_value(serde_json::json!({
        "messages": [
            {
                "role": "assistant",
                "content": [{ "type": "text", "text": "prior answer" }],
                "api": serde_json::to_value(&model.api).unwrap_or_else(|e| panic!("api: {e}")),
                "provider": serde_json::to_value(&model.provider).unwrap_or_else(|e| panic!("provider: {e}")),
                "model": model.id,
                "usage": usage,
                "stopReason": "stop",
                "timestamp": 0
            },
            { "role": "user", "content": "continue", "timestamp": 0 }
        ]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    let transcript = ovo_ai::transcript::normalize_context(&context);
    let mut simple = ovo_ai::options::SimpleStreamOptions::default();
    simple.reasoning = Some(ovo_ai::types::model::ThinkingLevel::High);
    simple.thinking_budgets = Some(ovo_ai::simple_options::ThinkingBudgets {
        high: Some(70_000),
        ..Default::default()
    });
    let options = BedrockOptions::from_simple(&model, &transcript, &simple);
    assert_eq!(options.base.max_tokens, Some(50_500));
    assert_eq!(
        options.thinking_budgets.and_then(|budgets| budgets.high),
        Some(49_476)
    );
}

#[tokio::test]
async fn bedrock_invalid_image_base64_error_is_typed() {
    let cases = vector_cases("vectors/ai/bedrock-request.json");
    let case = cases
        .iter()
        .find(|case| case["name"].as_str() == Some("user-image-noncanonical-base64"))
        .unwrap_or_else(|| panic!("user-image-noncanonical-base64 case missing"));
    let model = parse_model(case);
    let mut context_json = case["context"].clone();
    context_json["messages"][0]["content"][0]["data"] = Value::from("not base64!");
    let context: ovo_ai::types::context::Context =
        serde_json::from_value(context_json).unwrap_or_else(|e| panic!("context: {e}"));
    let transcript = ovo_ai::transcript::normalize_context(&context);
    let hook_ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut options = BedrockOptions::default();
    let flag = Arc::clone(&hook_ran);
    options.base.on_payload = Some(Arc::new(move |_, _| {
        flag.store(true, std::sync::atomic::Ordering::Relaxed);
        Box::pin(async move { Ok(None) })
    }));
    let error = prepare_payload(&model, &transcript, &options, &MapEnv::default(), false)
        .await
        .err()
        .unwrap_or_else(|| panic!("invalid image base64 prepared successfully"));
    assert!(
        matches!(error, BedrockPrepareError::InvalidBase64),
        "unexpected error kind: {error}"
    );
    assert!(
        !hook_ran.load(std::sync::atomic::Ordering::Relaxed),
        "invalid image must fail before the payload hook runs"
    );
}

/// The serializer's blob arm: hook replacements carry blobs as base64 strings,
/// canonicalized like `atob`+`btoa`; anything else is malformed at its path.
#[tokio::test]
async fn bedrock_hook_blob_strings_are_canonicalized_or_rejected() {
    let (model, transcript) = first_vector_model_transcript();
    let image_block = |bytes: Value| {
        serde_json::json!({
            "role": "user",
            "content": [{ "image": { "format": "png", "source": { "bytes": bytes } } }],
        })
    };
    // Canonical and non-canonical-but-valid strings serialize to the canonical form.
    for (input, canonical) in [
        ("AAEC", "AAEC"),
        ("AB==", "AA=="),       // trailing bits ignored
        (" A A E C\n", "AAEC"), // ascii whitespace dropped
        ("AAECAAAA", "AAECAAAA"),
    ] {
        let model_id = model.id.clone();
        let block = image_block(Value::from(input));
        let mut options = BedrockOptions::default();
        options.base.on_payload = Some(Arc::new(move |_, _| {
            let replacement = serde_json::json!({ "modelId": model_id, "messages": [block] });
            Box::pin(async move { Ok(Some(replacement)) })
        }));
        let payload = prepare_payload(&model, &transcript, &options, &MapEnv::default(), false)
            .await
            .unwrap_or_else(|error| panic!("{input}: valid base64 rejected: {error}"));
        let body = String::from_utf8_lossy(&payload.body);
        assert!(
            body.contains(&format!("\"bytes\":\"{canonical}\"")),
            "{input}: canonical form missing from body: {body}"
        );
    }
    // Invalid base64 and the SDK's indexed byte objects are malformed at their path.
    for bytes in [
        Value::from("not base64!"),
        serde_json::json!({ "0": 0, "1": 1, "2": 2 }),
    ] {
        let model_id = model.id.clone();
        let block = image_block(bytes.clone());
        let mut options = BedrockOptions::default();
        options.base.on_payload = Some(Arc::new(move |_, _| {
            let replacement = serde_json::json!({ "modelId": model_id, "messages": [block] });
            Box::pin(async move { Ok(Some(replacement)) })
        }));
        let error = prepare_payload(&model, &transcript, &options, &MapEnv::default(), false)
            .await
            .err()
            .unwrap_or_else(|| panic!("{bytes}: malformed blob prepared successfully"));
        assert!(
            matches!(error, BedrockPrepareError::MalformedPayload(_)),
            "{bytes}: unexpected error kind: {error}"
        );
        let error = error.to_string();
        assert!(
            error.contains("source.bytes"),
            "{bytes}: error without the blob path: {error}"
        );
    }
}

#[tokio::test]
async fn bedrock_rejects_hook_metadata_null_values_without_leaking_keys() {
    let (model, transcript) = first_vector_model_transcript();
    let mut options = BedrockOptions::default();
    options.base.on_payload = Some(Arc::new(|params, _| {
        let mut next = params.as_object().cloned().unwrap_or_default();
        next.insert(
            "requestMetadata".to_owned(),
            serde_json::json!({"team": null}),
        );
        Box::pin(async move { Ok(Some(Value::Object(next))) })
    }));
    let error = prepare_payload(&model, &transcript, &options, &MapEnv::default(), false)
        .await
        .err()
        .unwrap_or_else(|| panic!("null metadata value prepared successfully"));
    let error = error.to_string();
    assert!(error.contains("$.requestMetadata"), "{error}");
    assert!(error.contains("string values"), "{error}");
    assert!(!error.contains("team"), "{error}");
}

#[tokio::test]
async fn bedrock_required_members() {
    let cases = vector_cases("vectors/ai/bedrock-request.json");
    let mut checked = 0usize;
    for case in &cases {
        let name = case["name"].as_str().unwrap_or("?");
        let Some(pointers) = case.get("requiredMemberPointers").and_then(Value::as_array) else {
            continue;
        };
        let Some(replacement) = case.get("payloadReplace") else {
            panic!("{name}: required-member case without a replacement payload");
        };
        let model = parse_model(case);
        let context: ovo_ai::types::context::Context =
            serde_json::from_value(case["context"].clone())
                .unwrap_or_else(|e| panic!("{name}: context: {e}"));
        let transcript = ovo_ai::transcript::normalize_context(&context);
        // The recorded payload is accepted as-is before any mutation.
        let mut accept_options = bedrock_options(&case["options"]);
        let accepted = replacement.clone();
        accept_options.base.on_payload = Some(Arc::new(move |_, _| {
            let accepted = accepted.clone();
            Box::pin(async move { Ok(Some(accepted)) })
        }));
        prepare_payload(
            &model,
            &transcript,
            &accept_options,
            &MapEnv::default(),
            false,
        )
        .await
        .unwrap_or_else(|error| panic!("{name}: recorded payload rejected: {error}"));
        for pointer in pointers.iter().filter_map(Value::as_str) {
            for null_instead_of_remove in [false, true] {
                let mut mutated = replacement.clone();
                mutate_pointer(&mut mutated, pointer, null_instead_of_remove);
                let mut hook_options = bedrock_options(&case["options"]);
                hook_options.base.on_payload = Some(Arc::new(move |_, _| {
                    let mutated = mutated.clone();
                    Box::pin(async move { Ok(Some(mutated)) })
                }));
                let outcome = prepare_payload(
                    &model,
                    &transcript,
                    &hook_options,
                    &MapEnv::default(),
                    false,
                )
                .await;
                let mode = if null_instead_of_remove {
                    "null"
                } else {
                    "removed"
                };
                let error = outcome.err().unwrap_or_else(|| {
                    panic!("{name}: {pointer} {mode}: payload prepared successfully")
                });
                assert!(
                    matches!(error, BedrockPrepareError::MalformedPayload(_)),
                    "{name}: {pointer} {mode}: {error}"
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 0, "no required-member pointers recorded");
}

/// Apply the vector's JSON pointer mutation: object members by key, array items
/// by index; either remove the target or overwrite it with null.
fn mutate_pointer(target: &mut Value, pointer: &str, null_instead_of_remove: bool) {
    let segments: Vec<String> = pointer
        .trim_start_matches('/')
        .split('/')
        .map(|segment| segment.replace("~1", "/").replace("~0", "~"))
        .collect();
    mutate_segments(target, &segments, null_instead_of_remove);
}

fn mutate_segments(target: &mut Value, segments: &[String], null_instead_of_remove: bool) {
    let [first, rest @ ..] = segments else {
        return;
    };
    if rest.is_empty() {
        match target {
            Value::Object(object) => {
                if null_instead_of_remove {
                    object.insert(first.clone(), Value::Null);
                } else {
                    object.shift_remove(first);
                }
            }
            Value::Array(items) => {
                if let Ok(index) = first.parse::<usize>() {
                    if null_instead_of_remove {
                        if let Some(item) = items.get_mut(index) {
                            *item = Value::Null;
                        }
                    } else if index < items.len() {
                        items.remove(index);
                    }
                }
            }
            _ => {}
        }
        return;
    }
    let next = match target {
        Value::Object(object) => object.get_mut(first),
        Value::Array(items) => first
            .parse::<usize>()
            .ok()
            .and_then(|index| items.get_mut(index)),
        _ => None,
    };
    if let Some(next) = next {
        mutate_segments(next, rest, null_instead_of_remove);
    }
}

#[tokio::test]
async fn bedrock_root_type_overflow_never_copies_model_id_into_body() {
    let (model, transcript) = first_vector_model_transcript();
    let mut options = BedrockOptions::default();
    options.base.on_payload = Some(Arc::new(|params, _| {
        let mut next = params.as_object().cloned().unwrap_or_default();
        next.insert("__type".to_owned(), Value::from("hook.type"));
        Box::pin(async move { Ok(Some(Value::Object(next))) })
    }));
    let payload = prepare_payload(&model, &transcript, &options, &MapEnv::default(), false)
        .await
        .unwrap_or_else(|error| panic!("prepare: {error}"));
    let body = String::from_utf8_lossy(&payload.body);
    assert!(!body.contains("modelId"), "{body}");
    assert!(!body.contains(&model.id), "{body}");
}

#[tokio::test]
async fn bedrock_accepts_noncanonical_base64_like_atob() {
    let (model, _) = first_vector_model_transcript();
    let context: ovo_ai::types::context::Context = serde_json::from_value(serde_json::json!({
        "messages": [{
            "role": "user",
            "content": [{ "type": "image", "mimeType": "image/png", "data": "AB==" }],
            "timestamp": 0
        }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    let transcript = ovo_ai::transcript::normalize_context(&context);
    let payload = prepare_payload(
        &model,
        &transcript,
        &BedrockOptions::default(),
        &MapEnv::default(),
        false,
    )
    .await
    .unwrap_or_else(|error| panic!("prepare: {error}"));
    let body = String::from_utf8_lossy(&payload.body);
    assert!(body.contains("AA=="), "{body}");

    let redacted_context: ovo_ai::types::context::Context = serde_json::from_value(serde_json::json!({
        "messages": [
            {
                "role": "assistant",
                "content": [{
                    "type": "thinking",
                    "thinking": "",
                    "thinkingSignature": "AB==",
                    "redacted": true
                }],
                "api": serde_json::to_value(&model.api).unwrap_or_else(|e| panic!("api: {e}")),
                "provider": serde_json::to_value(&model.provider).unwrap_or_else(|e| panic!("provider: {e}")),
                "model": model.id.clone(),
                "usage": {
                    "input": 0,
                    "output": 0,
                    "cacheRead": 0,
                    "cacheWrite": 0,
                    "totalTokens": 0,
                    "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0 }
                },
                "stopReason": "stop",
                "timestamp": 0
            },
            { "role": "user", "content": "continue", "timestamp": 0 }
        ]
    }))
    .unwrap_or_else(|e| panic!("redacted context: {e}"));
    let redacted_transcript = ovo_ai::transcript::normalize_context(&redacted_context);
    let redacted = prepare_payload(
        &model,
        &redacted_transcript,
        &BedrockOptions::default(),
        &MapEnv::default(),
        false,
    )
    .await
    .unwrap_or_else(|error| panic!("redacted prepare: {error}"));
    let redacted_body = String::from_utf8_lossy(&redacted.body);
    assert!(redacted_body.contains("redactedContent"), "{redacted_body}");
    assert!(redacted_body.contains("AA=="), "{redacted_body}");
}

#[tokio::test]
async fn bedrock_rejects_hook_metadata_limits_without_leaking_keys() {
    let long_key = "k".repeat(65);
    let cases = [
        (
            Value::Object(
                (0..51)
                    .map(|index| (format!("key-{index}"), Value::from("value")))
                    .collect::<Map<String, Value>>(),
            ),
            "at most 50 metadata pairs",
            "key-50",
        ),
        (
            Value::Object(Map::from_iter([(long_key.clone(), Value::from("value"))])),
            "at most 64 characters",
            long_key.as_str(),
        ),
        (
            serde_json::json!({ "aws:account": "value" }),
            "without the aws: prefix",
            "aws:account",
        ),
        (
            serde_json::json!({ "key": "v".repeat(257) }),
            "at most 256 characters",
            "key",
        ),
    ];
    for (metadata, expected, forbidden_key) in cases {
        let (model, transcript) = first_vector_model_transcript();
        let mut options = BedrockOptions::default();
        options.base.on_payload = Some(Arc::new(move |params, _| {
            let mut next = params.as_object().cloned().unwrap_or_default();
            next.insert("requestMetadata".to_owned(), metadata.clone());
            Box::pin(async move { Ok(Some(Value::Object(next))) })
        }));
        let error = prepare_payload(&model, &transcript, &options, &MapEnv::default(), false)
            .await
            .err()
            .unwrap_or_else(|| panic!("invalid hook metadata prepared successfully"));
        assert!(
            matches!(error, BedrockPrepareError::MalformedPayload(_)),
            "unexpected error kind: {error}"
        );
        let error = error.to_string();
        assert!(
            error.contains("$.requestMetadata") && error.contains(expected),
            "unexpected error: {error}"
        );
        assert!(
            !error.contains(forbidden_key),
            "metadata key leaked in error: {error}"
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
        Box::pin(async move { Ok(Some(replacement)) })
    }));
    let error = prepare_payload(&model, &transcript, &options, &MapEnv::default(), false)
        .await
        .err()
        .unwrap_or_else(|| panic!("malformed payload prepared successfully"));
    assert!(
        matches!(error, BedrockPrepareError::MalformedPayload(_)),
        "unexpected error kind: {error}"
    );
    let error = error.to_string();
    assert!(
        error.contains("$.messages") && error.contains("expected an array"),
        "unexpected error: {error}"
    );
}

#[test]
fn bedrock_request_metadata_keeps_first_position_on_replace() {
    let mut metadata = RequestMetadata::new();
    assert_eq!(metadata.insert("first", "one"), None);
    assert_eq!(metadata.insert("second", "two"), None);
    assert_eq!(
        metadata.insert("first", "replacement"),
        Some("one".to_owned())
    );
    let pairs = metadata.iter().collect::<Vec<_>>();
    assert_eq!(pairs, [("first", "replacement"), ("second", "two")]);
}

#[tokio::test]
async fn bedrock_validates_caller_metadata_before_hook_replacement() {
    let (model, transcript) = first_vector_model_transcript();
    let mut options = BedrockOptions::default();
    options.request_metadata =
        Some(std::iter::once(("aws:account".to_owned(), "value".to_owned())).collect());
    options.base.on_payload = Some(Arc::new(|params, _| {
        let mut next = params.as_object().cloned().unwrap_or_default();
        next.shift_remove("requestMetadata");
        Box::pin(async move { Ok(Some(Value::Object(next))) })
    }));
    let error = prepare_payload(&model, &transcript, &options, &MapEnv::default(), false)
        .await
        .err()
        .unwrap_or_else(|| panic!("invalid caller metadata prepared successfully"));
    assert!(
        matches!(error, BedrockPrepareError::MalformedPayload(_)),
        "unexpected error kind: {error}"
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
    let too_many: RequestMetadata = (0..51)
        .map(|index| (format!("key-{index}"), "value".to_owned()))
        .collect();
    let long_key: RequestMetadata = std::iter::once(("k".repeat(65), "value".to_owned())).collect();
    let reserved_key: RequestMetadata =
        std::iter::once(("aws:account".to_owned(), "value".to_owned())).collect();
    let long_value: RequestMetadata =
        std::iter::once(("key".to_owned(), "v".repeat(257))).collect();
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
            matches!(error, BedrockPrepareError::MalformedPayload(_)),
            "unexpected error kind: {error}"
        );
        let error = error.to_string();
        assert!(
            error.contains("$.requestMetadata") && error.contains(expected),
            "unexpected error: {error}"
        );
    }
}

#[tokio::test]
async fn bedrock_required_strict_tool_error_is_typed() {
    let cases = vector_cases("vectors/ai/bedrock-request.json");
    let case = cases
        .iter()
        .find(|case| case["name"].as_str() == Some("tools-required-incompatible"))
        .unwrap_or_else(|| panic!("tools-required-incompatible case missing"));
    let model = parse_model(case);
    let context: ovo_ai::types::context::Context =
        serde_json::from_value(case["context"].clone()).unwrap_or_else(|e| panic!("context: {e}"));
    let transcript = ovo_ai::transcript::normalize_context(&context);
    let options = bedrock_options(&case["options"]);
    let error = prepare_payload(&model, &transcript, &options, &MapEnv::default(), false)
        .await
        .err()
        .unwrap_or_else(|| panic!("incompatible strict tool prepared successfully"));
    assert!(
        matches!(error, BedrockPrepareError::StrictSamplingRequired(_)),
        "unexpected error kind: {error}"
    );
    assert_eq!(
        error.to_string(),
        case["request"]["error"].as_str().unwrap_or_default()
    );
}

#[test]
fn bedrock_options_debug_redacts_private_contents() {
    let mut options = BedrockOptions::default();
    options.bearer_token = Some(secrecy::SecretString::from("bedrock-secret".to_owned()));
    options.base.session_id = Some("session-private".to_owned());
    options.profile = Some("aws-profile-private".to_owned());
    options.request_metadata =
        Some(std::iter::once(("team-private".to_owned(), "metadata-secret".to_owned())).collect());
    let debug = format!("{options:?}");
    for private in [
        "bedrock-secret",
        "metadata-secret",
        "session-private",
        "aws-profile-private",
        "team-private",
    ] {
        assert!(!debug.contains(private), "{private} leaked in {debug}");
    }

    let payload = ovo_ai::api::bedrock_converse_stream::BedrockPayload {
        path: "/model/arn%3Aaws-bedrock%3Aus-east-1%3A123456789012%3Aapplication-inference-profile%2Fprivate-profile/converse-stream".to_owned(),
        body: b"private prompt contents".to_vec(),
        has_preferred_strict_tools: false,
    };
    let payload_debug = format!("{payload:?}");
    for private in [
        "private prompt contents",
        "123456789012",
        "private-profile",
        "arn%3Aaws-bedrock",
    ] {
        assert!(
            !payload_debug.contains(private),
            "{private} leaked in {payload_debug}"
        );
    }
}
