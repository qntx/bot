//! Cache-warming policy vectors and boundary properties.

use ovo_ai::cache_warming::{
    CacheWarmingAction, CacheWarmingDecision, CacheWarmingPhase, evaluate_cache_warming,
    get_cache_warming_delay_ms, get_cache_warming_request_options, get_prompt_cache_ttl_ms,
    is_cache_warming_replayable,
};
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::types::model::Model;
use ovo_testkit::support::{js_value_eq, vector_cases};
use proptest::prelude::*;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

fn decode<T: serde::de::DeserializeOwned>(name: &str, value: &Value) -> T {
    match serde_json::from_value(value.clone()) {
        Ok(v) => v,
        Err(error) => panic!("{name}: decode: {error}"),
    }
}

fn options_from(value: &Value) -> SimpleStreamOptions {
    let object = value.as_object();
    let mut options = SimpleStreamOptions::default();
    if let Some(object) = object {
        options.base.temperature = object.get("temperature").and_then(Value::as_f64);
        options.base.max_tokens = object.get("maxTokens").and_then(Value::as_u64);
        options.base.max_retries = object
            .get("maxRetries")
            .and_then(Value::as_u64)
            .map(|retries| retries as u32);
        options.base.cache_retention = object
            .get("cacheRetention")
            .map(|retention| decode("cacheRetention", retention));
        options.base.session_id = object
            .get("sessionId")
            .and_then(Value::as_str)
            .map(str::to_owned);
        options.base.disable_continuation =
            object.get("disableContinuation").and_then(Value::as_bool);
        options.base.env = object.get("env").and_then(Value::as_object).cloned();
        options.base.metadata = object.get("metadata").and_then(Value::as_object).cloned();
        options.tool_choice = object
            .get("toolChoice")
            .map(|choice| decode("toolChoice", choice));
        options.reasoning = object
            .get("reasoning")
            .map(|reasoning| decode("reasoning", reasoning));
    }
    options
}

fn options_json(options: &SimpleStreamOptions) -> Value {
    json!({
        "temperature": options.base.temperature,
        "maxTokens": options.base.max_tokens,
        "maxRetries": options.base.max_retries,
        "cacheRetention": options.base.cache_retention,
        "sessionId": options.base.session_id,
        "disableContinuation": options.base.disable_continuation,
        "env": options.base.env,
        "metadata": options.base.metadata,
        "toolChoice": options.tool_choice,
        "reasoning": options.reasoning,
    })
}

fn phase_json(phase: CacheWarmingPhase) -> Value {
    match phase {
        CacheWarmingPhase::Streaming => json!("streaming"),
        CacheWarmingPhase::Idle => json!("idle"),
    }
}

fn action_json(action: CacheWarmingAction) -> Value {
    match action {
        CacheWarmingAction::Warm => json!("warm"),
        CacheWarmingAction::Stop => json!("stop"),
    }
}

fn decision_json(decision: &CacheWarmingDecision) -> Value {
    json!({
        "phase": phase_json(decision.phase),
        "warmCost": decision.warm_cost,
        "missCost": decision.miss_cost,
        "continuationProbability": decision.continuation_probability,
        "expectedSavings": decision.expected_savings,
        "economicsAvailable": decision.economics_available,
        "action": action_json(decision.action),
    })
}

fn optional_u64_json(value: Option<u64>) -> Value {
    value.map_or(Value::Null, Value::from)
}

fn optional_options(args: &Value) -> Option<SimpleStreamOptions> {
    (!args.is_null()).then(|| options_from(args))
}

/// parity: RUNTIME-CACHE-WARM
#[test]
fn economics_match_pi() {
    for case in vector_cases("vectors/ai/cache-warming.json") {
        let name = case["name"].as_str().unwrap_or("?");
        let kind = case["kind"].as_str().unwrap_or("?");
        let args = &case["args"];
        let actual = match kind {
            "getCacheWarmingDelayMs" => optional_u64_json(get_cache_warming_delay_ms(
                args.as_u64().unwrap_or_default(),
            )),
            "getPromptCacheTtlMs" => {
                let model: Model = decode(name, &args[0]);
                let options = optional_options(&args[1]);
                optional_u64_json(get_prompt_cache_ttl_ms(&model, options.as_ref()))
            }
            "isCacheWarmingReplayable" => {
                let model: Model = decode(name, &args[0]);
                let options = optional_options(&args[1]);
                Value::from(is_cache_warming_replayable(&model, options.as_ref()))
            }
            "getCacheWarmingRequestOptions" => {
                let options = options_from(args);
                let replay = get_cache_warming_request_options(&options, CancellationToken::new());
                options_json(&replay)
            }
            "evaluateCacheWarming" => {
                let model: Model = decode(name, &args[0]);
                let prompt_tokens = args[1].as_u64().unwrap_or_default();
                let phase = match args[2].as_str() {
                    Some("streaming") => CacheWarmingPhase::Streaming,
                    Some("idle") => CacheWarmingPhase::Idle,
                    other => panic!("{name}: unknown phase {other:?}"),
                };
                decision_json(&evaluate_cache_warming(&model, prompt_tokens, phase))
            }
            other => panic!("unknown kind {other}"),
        };
        assert!(
            js_value_eq(&actual, &case["result"]),
            "{name}: differs\n{actual}\n{}",
            case["result"]
        );
    }

    assert_eq!(get_cache_warming_delay_ms(10_000), None);
    assert_eq!(get_cache_warming_delay_ms(10_001), Some(1));
}

#[test]
fn request_replay_uses_independent_cancellation() {
    let mut options = SimpleStreamOptions::default();
    let original = CancellationToken::new();
    options.base.signal = Some(original.clone());
    options.base.max_tokens = Some(8_000);
    options.base.max_retries = Some(3);
    options.base.disable_continuation = Some(false);

    let replay_token = CancellationToken::new();
    let replay = get_cache_warming_request_options(&options, replay_token.clone());
    assert_eq!(replay.base.max_tokens, Some(1));
    assert_eq!(replay.base.max_retries, Some(0));
    assert_eq!(replay.base.disable_continuation, Some(true));

    let signal = replay.base.signal.expect("replay signal");
    signal.cancel();
    assert!(replay_token.is_cancelled());
    assert!(!original.is_cancelled());
}

#[cfg(feature = "http")]
#[test]
fn replay_options_suppress_anthropic_thread() {
    let model: Model = decode(
        "model",
        &json!({
            "id":"claude-test","name":"Claude","api":"anthropic-messages","provider":"anthropic",
            "baseUrl":"https://api.anthropic.com","input":["text"],"reasoning":false,
            "cost":{"input":1,"output":5,"cacheRead":0.1,"cacheWrite":1.25},
            "contextWindow":1000,"maxTokens":100,
            "promptCache":{"short":300,"long":3600}
        }),
    );
    let context: ovo_ai::types::context::Context = decode(
        "context",
        &json!({"messages":[{"role":"user","content":"hello","timestamp":1}]}),
    );
    let transcript = ovo_ai::transcript::normalize_context(&context);
    let mut options = SimpleStreamOptions::default();
    options.base.session_id = Some("cache-warm-session".into());
    let normal = ovo_ai::api::anthropic_messages::AnthropicOptions::from_simple(
        &model,
        &transcript,
        &options,
    );
    let normal_request =
        ovo_ai::api::anthropic_messages::build_request(&model, &transcript, &normal, false)
            .unwrap_or_else(|error| panic!("normal request: {error}"));
    assert!(normal_request.thread.is_some());
    let normal_body: Value = serde_json::from_slice(&normal_request.body).expect("normal body");
    assert_eq!(
        normal_body.get("thread"),
        Some(&json!({ "type": "create" }))
    );

    let replay_options = get_cache_warming_request_options(&options, CancellationToken::new());
    let replay = ovo_ai::api::anthropic_messages::AnthropicOptions::from_simple(
        &model,
        &transcript,
        &replay_options,
    );
    let replay_request =
        ovo_ai::api::anthropic_messages::build_request(&model, &transcript, &replay, false)
            .unwrap_or_else(|error| panic!("replay request: {error}"));
    assert!(replay_request.thread.is_none());
    let replay_body: Value = serde_json::from_slice(&replay_request.body).expect("replay body");
    assert!(replay_body.get("thread").is_none());
}

#[test]
fn ttl_conversion_boundaries() {
    let case = |seconds: f64| {
        let mut model: Model = decode(
            "model",
            &json!({
                "id":"m","name":"M","api":"openai-completions","provider":"test",
                "baseUrl":"https://x.test","input":["text"],"reasoning":false,
                "cost":{"input":1,"output":1,"cacheRead":0,"cacheWrite":0},
                "contextWindow":1000,"maxTokens":100,
                "promptCache":{"short":seconds}
            }),
        );
        if let Some(prompt_cache) = model.prompt_cache.as_mut() {
            prompt_cache.short = Some(seconds);
        }
        model
    };
    for seconds in [f64::NAN, f64::INFINITY, -1.0, 18_446_744_073_709_551_616.0] {
        assert_eq!(get_prompt_cache_ttl_ms(&case(seconds), None), None);
    }
    assert_eq!(get_prompt_cache_ttl_ms(&case(10.0005), None), Some(10_000));
}

proptest! {
    #[test]
    fn delay_stays_inside_ttl(ttl in 0u64..=u64::MAX) {
        let delay = get_cache_warming_delay_ms(ttl);
        if ttl <= 10_000 {
            prop_assert_eq!(delay, None);
        } else {
            let delay = delay.expect("ttl above the floor has a delay");
            prop_assert!(delay >= 1);
            prop_assert!(delay < ttl);
        }
    }

    #[test]
    fn evaluation_is_pure(prompt_tokens in 0u64..=1_000_000_000u64, idle in proptest::bool::ANY) {
        let model: Model = decode(
            "model",
            &json!({
                "id":"m","name":"M","api":"openai-completions","provider":"test",
                "baseUrl":"https://x.test","input":["text"],"reasoning":false,
                "cost":{"input":2,"output":8,"cacheRead":0.5,"cacheWrite":0},
                "contextWindow":1000,"maxTokens":100
            }),
        );
        let phase = if idle {
            CacheWarmingPhase::Idle
        } else {
            CacheWarmingPhase::Streaming
        };
        prop_assert_eq!(
            evaluate_cache_warming(&model, prompt_tokens, phase),
            evaluate_cache_warming(&model, prompt_tokens, phase)
        );
    }
}
