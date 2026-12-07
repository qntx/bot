//! `AI-API-OPENAI-COMPLETIONS`: `build_request` against the requests the
//! published `openai-completions` adapter sends.

use ovo_ai::api::openai_completions::{OpenAiCompletionsOptions, build_request};
use ovo_ai::options::{CacheRetention, SimpleStreamOptions, StreamOptions};
use ovo_ai::types::context::Context;
use ovo_ai::types::model::Model;
use ovo_testkit::support::vector_cases;
use serde_json::Value;

fn vectors() -> Vec<Value> {
    vector_cases("vectors/ai/openai-completions-request.json")
}

/// parity: AI-API-OPENAI-COMPLETIONS
/// `payloadPatch`/`payloadUndefined` — the deterministic `onPayload`
/// the vectors' generator applies before the request is sent.
fn patched_body(
    case: &Value,
    params: &serde_json::Map<String, Value>,
    body: &[u8],
    merge_stream: bool,
) -> Vec<u8> {
    if case["payloadUndefined"].as_bool() == Some(true) || case["payloadPatch"].is_null() {
        return body.to_vec();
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
    if merge_stream {
        params.insert("stream".into(), Value::Bool(true));
    }
    ovo_ai::json::to_vec(&Value::Object(params)).unwrap_or_else(|e| panic!("patched body: {e}"))
}

#[test]
fn openai_completions_request() {
    for case in vectors() {
        let name = case["name"].as_str().unwrap_or("?");
        let model: Model = serde_json::from_value(case["model"].clone())
            .unwrap_or_else(|e| panic!("{name}: model: {e}"));
        let context: Context = serde_json::from_value(case["context"].clone())
            .unwrap_or_else(|e| panic!("{name}: context: {e}"));
        let transcript = ovo_ai::transcript::normalize_context(&context);
        let options = if case["simple"].as_bool() == Some(true) {
            OpenAiCompletionsOptions::from_simple(
                &model,
                &transcript,
                &simple_options(&case["options"]),
            )
        } else {
            completions_options(&case["options"])
        };
        let built = build_request(&model, &transcript, &options);
        if let Some(expected) = case["request"]["error"].as_str() {
            assert_eq!(built.err().as_deref(), Some(expected), "{name}: error");
            continue;
        }
        let request = built.unwrap_or_else(|e| panic!("{name}: build_request: {e}"));
        assert_eq!(
            request.url,
            case["request"]["url"].as_str().unwrap_or_default(),
            "{name}: url"
        );
        assert_eq!(
            String::from_utf8_lossy(&patched_body(&case, &request.params, &request.body, false)),
            case["request"]["body"].as_str().unwrap_or_default(),
            "{name}: body"
        );
        let expected = case["request"]["headers"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        // The identity `user-agent` names ovo, not pi and Node.
        let sent: Vec<(String, String)> = request
            .headers
            .iter()
            .filter(|(header, _)| !header.eq_ignore_ascii_case("user-agent"))
            .map(|(header, value)| {
                (
                    header.to_lowercase(),
                    value.as_str().unwrap_or_default().to_owned(),
                )
            })
            .collect();
        let wanted: Vec<(String, String)> = expected
            .iter()
            .filter(|(header, _)| header.as_str() != "user-agent")
            .map(|(header, value)| {
                (
                    header.clone(),
                    value.as_str().unwrap_or_default().to_owned(),
                )
            })
            .collect();
        let (mut sent, mut wanted) = (sent, wanted);
        sent.sort();
        wanted.sort();
        assert_eq!(sent, wanted, "{name}: headers");
    }
}

/// The stream option fields the vectors set.
fn stream_options(options: &Value) -> StreamOptions {
    {
        let mut value = StreamOptions::default();
        value.api_key = options["apiKey"]
            .as_str()
            .map(|k| secrecy::SecretString::from(k.to_owned()));
        value.temperature = options["temperature"].as_f64();
        value.max_tokens = options["maxTokens"].as_u64();
        value.max_retries = options["maxRetries"]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok());
        value.cache_retention =
            options["cacheRetention"]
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
        value.identity = options.get("identity").map(|identity| {
            serde_json::from_value(identity.clone()).unwrap_or_else(|e| panic!("identity: {e}"))
        });
        value
    }
}

fn completions_options(options: &Value) -> OpenAiCompletionsOptions {
    {
        let mut value = OpenAiCompletionsOptions::default();
        value.base = stream_options(options);
        value.tool_choice = options.get("toolChoice").cloned();
        value.reasoning_effort = options.get("reasoningEffort").map(|level| {
            serde_json::from_value(level.clone()).unwrap_or_else(|e| panic!("reasoningEffort: {e}"))
        });
        value.thinking_budgets = options.get("thinkingBudgets").map(|budgets| {
            serde_json::from_value(budgets.clone())
                .unwrap_or_else(|e| panic!("thinkingBudgets: {e}"))
        });
        value
    }
}

fn simple_options(options: &Value) -> SimpleStreamOptions {
    {
        let mut value = SimpleStreamOptions::default();
        value.base = stream_options(options);
        value.reasoning = options.get("reasoning").map(|level| {
            serde_json::from_value(level.clone()).unwrap_or_else(|e| panic!("reasoning: {e}"))
        });
        value.tool_choice = options.get("toolChoice").map(|choice| {
            serde_json::from_value(choice.clone()).unwrap_or_else(|e| panic!("toolChoice: {e}"))
        });
        value.thinking_budgets = options.get("thinkingBudgets").map(|budgets| {
            serde_json::from_value(budgets.clone())
                .unwrap_or_else(|e| panic!("thinkingBudgets: {e}"))
        });
        value
    }
}
