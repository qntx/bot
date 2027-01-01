//! Shared integration-test helpers for `crates/ovo-ai/tests/it`.

use std::sync::{Arc, Mutex};

use ovo_ai::options::{CacheRetention, StreamOptions};
#[cfg(feature = "http")]
use ovo_ai::stream::AssistantMessageEvent;
#[cfg(feature = "http")]
use ovo_ai::types::message::{AssistantMessage, Message};
#[cfg(feature = "http")]
use ovo_testkit::support::js_value_eq;
use serde_json::{Map, Value, json};
#[cfg(feature = "http")]
use tokio_util::sync::CancellationToken;

/// An event as the generator records it: terminal events keep type and
/// reason; `toolcall_start` keeps its push-time partial snapshot.
#[cfg(feature = "http")]
pub(super) fn recorded(event: &AssistantMessageEvent, partial: &AssistantMessage) -> Value {
    let mut value: Value = ovo_ai::json::to_string(event)
        .and_then(|text| ovo_ai::json::from_str(&text))
        .unwrap_or_else(|e| panic!("event: {e}"));
    match event {
        AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. } => {
            json!({ "type": value["type"], "reason": value["reason"] })
        }
        AssistantMessageEvent::ToolcallStart { .. } => {
            value["partial"] = recorded_partial(partial);
            value
        }
        _ => value,
    }
}

#[cfg(feature = "http")]
pub(super) fn recorded_partial(partial: &AssistantMessage) -> Value {
    let mut snapshot: Value =
        ovo_ai::json::to_string(&Message::Assistant(Box::new(partial.clone())))
            .and_then(|text| ovo_ai::json::from_str(&text))
            .unwrap_or_else(|e| panic!("partial: {e}"));
    snapshot
        .as_object_mut()
        .unwrap_or_else(|| panic!("partial object"))
        .shift_remove("timestamp");
    snapshot
}

/// Apply a vector case's `payloadPatch` (`delete` then `set` in JS order) to
/// `params`, returning `None` when the case leaves the payload untouched.
pub(super) fn apply_payload_patch(
    case: &Value,
    params: &Map<String, Value>,
) -> Option<Map<String, Value>> {
    if case["payloadUndefined"].as_bool() == Some(true) || case["payloadPatch"].is_null() {
        return None;
    }
    let mut params = params.clone();
    if let Some(keys) = case["payloadPatch"]["delete"].as_array() {
        for key in keys {
            params.shift_remove(key.as_str().unwrap_or_default());
        }
    }
    if let Some(set) = case["payloadPatch"]["set"].as_object() {
        for (key, value) in set {
            params.insert(key.clone(), value.clone());
        }
    }
    Some(params)
}

/// `payloadPatch`/`payloadUndefined` — the deterministic `onPayload`
/// the vectors' generator applies before the request is sent.
pub(super) fn patched_body(case: &Value, params: &Map<String, Value>, body: &[u8]) -> Vec<u8> {
    let Some(params) = apply_payload_patch(case, params) else {
        return body.to_vec();
    };
    ovo_ai::json::to_vec(&Value::Object(params)).unwrap_or_else(|e| panic!("patched body: {e}"))
}

/// The generator scrubs the wall-clock part of adapter-generated tool-call
/// ids (`<name>_<ms>_<n>`) to `<name>_<ts>_<n>`; apply the same scrub to the
/// replayed values before comparing. The `sdkHttpResponse` header set is a
/// transport artifact — the generator's synthetic `Response` carries only
/// `content-type` while a real server adds `content-length`/`date` — so the
/// comparison keeps only `content-type`.
#[cfg(feature = "http")]
pub(super) fn scrub_google(value: &Value) -> Value {
    match value {
        Value::Array(entries) => Value::Array(entries.iter().map(scrub_google).collect()),
        Value::Object(map) => {
            if let Some(Value::Object(headers)) = map.get("headers")
                && map.len() == 1
                && headers.contains_key("content-type")
            {
                let mut kept = Map::new();
                kept.insert(
                    String::from("headers"),
                    json!({ "content-type": headers["content-type"] }),
                );
                return Value::Object(kept);
            }
            Value::Object(
                map.iter()
                    .map(|(key, entry)| (key.clone(), scrub_google(entry)))
                    .collect(),
            )
        }
        Value::String(text) => {
            let parts: Vec<&str> = text.split('_').collect();
            if parts.len() == 3
                && !parts[0].is_empty()
                && parts[1].chars().all(|c| c.is_ascii_digit())
                && !parts[1].is_empty()
                && parts[2].chars().all(|c| c.is_ascii_digit())
                && !parts[2].is_empty()
            {
                Value::String(format!("{}_<ts>_<n>", parts[0]))
            } else {
                Value::String(text.clone())
            }
        }
        other => other.clone(),
    }
}

/// engine-error-text: the V8 `JSON.parse` message before an
/// `argumentsError`'s "Received arguments" template is masked.
#[cfg(feature = "http")]
pub(super) fn mask_engine_errors(value: &mut Value) {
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

/// The stream option fields the request vectors set.
pub(super) fn stream_options(options: &Value) -> StreamOptions {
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
    value.metadata = options["metadata"].as_object().cloned();
    value.env = options["env"].as_object().cloned();
    value.headers = options["headers"].as_object().cloned();
    value.sampling_params = options["samplingParams"].as_object().cloned();
    value.identity = options
        .get("identity")
        .filter(|identity| !identity.is_null())
        .map(|identity| {
            serde_json::from_value(identity.clone()).unwrap_or_else(|e| panic!("identity: {e}"))
        });
    value
}

/// The options the `OpenAI` stream generators pass: key, no retries, and abort setup.
#[cfg(feature = "http")]
pub(super) fn openai_stream_options(case: &Value) -> StreamOptions {
    let mut options = StreamOptions::default();
    options.api_key = Some(secrecy::SecretString::from(String::from("sk-test")));
    options.max_retries = case["options"]["maxRetries"]
        .as_u64()
        .and_then(|count| u32::try_from(count).ok())
        .or(Some(0));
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

/// Object keys are part of the object a hook can observe (`Object.keys` and
/// spread order), so the pre-hook comparison checks order recursively even
/// though equality of the values themselves is order-insensitive.
#[cfg(feature = "http")]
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

#[cfg(feature = "http")]
pub(super) fn assert_hook_seen(case: &Value, hook_seen: &Arc<Mutex<Vec<Value>>>) {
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

pub(super) fn header_pairs(
    headers: &Map<String, Value>,
    keep_user_agent: bool,
) -> Vec<(String, String)> {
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

pub(super) fn expected_header_pairs(request: &Value) -> Vec<(String, String)> {
    let mut pairs: Vec<(String, String)> = request["headers"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(name, value)| (name.clone(), value.as_str().unwrap_or_default().to_owned()))
        .collect();
    pairs.sort();
    pairs
}

pub(super) fn capture_hooks(options: &mut StreamOptions) -> Arc<Mutex<Vec<Value>>> {
    let hooks = Arc::new(Mutex::new(Vec::new()));
    let payloads = Arc::clone(&hooks);
    options.on_payload = Some(Arc::new(move |payload, _| {
        payloads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(payload.clone());
        Box::pin(async { Ok(None) })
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
