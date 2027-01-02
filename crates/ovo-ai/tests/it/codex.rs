//! Offline Codex request replay against pi's captured SSE fetch.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use base64::{Engine, engine::general_purpose::STANDARD_NO_PAD};
use ovo_ai::api::openai_codex_responses::{OpenAiCodexResponsesApi, OpenAiCodexResponsesOptions};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::{CacheRetention, SimpleStreamOptions, StreamOptions};
use ovo_ai::transcript::{TranscriptContext, normalize_context};
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use ovo_testkit::support::vector_cases;
use serde_json::{Value, json};

pub(super) fn token<T: serde::Serialize + ?Sized>(account: &T) -> String {
    let payload = json!({"https://api.openai.com/auth":{"chatgpt_account_id":account}});
    format!(
        "header.{}.signature",
        STANDARD_NO_PAD.encode(ovo_ai::json::to_vec(&payload).unwrap_or_else(|e| panic!("{e}")))
    )
}

fn options(
    model: &Model,
    context: &TranscriptContext,
    case: &Value,
    base: StreamOptions,
) -> OpenAiCodexResponsesOptions {
    let opts = &case["options"];
    if case["simple"] == true {
        let mut simple = SimpleStreamOptions::default();
        simple.base = base;
        simple.reasoning =
            serde_json::from_value(opts["reasoning"].clone()).unwrap_or_else(|e| panic!("{e}"));
        simple.tool_choice =
            serde_json::from_value(opts["toolChoice"].clone()).unwrap_or_else(|e| panic!("{e}"));
        return OpenAiCodexResponsesOptions::from_simple(model, context, &simple);
    }
    let mut full = OpenAiCodexResponsesOptions::default();
    full.base = base;
    full.reasoning_effort = match opts["reasoningEffort"].as_str() {
        Some("none") => Some(ModelThinkingLevel::Off),
        _ => serde_json::from_value(opts["reasoningEffort"].clone())
            .unwrap_or_else(|e| panic!("{e}")),
    };
    full.reasoning_summary =
        serde_json::from_value(opts["reasoningSummary"].clone()).unwrap_or_else(|e| panic!("{e}"));
    full.text_verbosity =
        serde_json::from_value(opts["textVerbosity"].clone()).unwrap_or_else(|e| panic!("{e}"));
    full.tool_choice =
        serde_json::from_value(opts["toolChoice"].clone()).unwrap_or_else(|e| panic!("{e}"));
    full.service_tier =
        serde_json::from_value(opts["serviceTier"].clone()).unwrap_or_else(|e| panic!("{e}"));
    full
}

/// parity: AI-API-CODEX
#[tokio::test]
async fn codex_request() {
    let api = OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    for case in vector_cases("vectors/ai/codex-request.json") {
        let name = case["name"].as_str().unwrap();
        let model = serde_json::from_value(case["model"].clone()).unwrap();
        let context = normalize_context(&serde_json::from_value(case["context"].clone()).unwrap());
        let opts = &case["options"];
        let mut base = StreamOptions::default();
        let key = token(&json!("route-a"));
        base.api_key = Some(key.clone().into());
        base.identity = serde_json::from_value(case["identity"].clone()).unwrap();
        base.headers = opts["headers"].as_object().cloned();
        base.session_id = opts["sessionId"].as_str().map(str::to_owned);
        base.temperature = opts["temperature"].as_f64();
        base.max_tokens = opts["maxTokens"].as_u64();
        base.sampling_params = opts["samplingParams"].as_object().cloned();
        if opts["cacheRetention"] == "none" {
            base.cache_retention = Some(CacheRetention::None);
        }
        let calls = Arc::new(AtomicUsize::new(0));
        if case["replace"] == true {
            let count = Arc::clone(&calls);
            base.on_payload = Some(Arc::new(move |body, _| {
                assert_eq!(body["max_output_tokens"], 128);
                count.fetch_add(1, Ordering::Relaxed);
                Box::pin(async { Ok(Some(json!({"replacement":true}))) })
            }));
        }
        let options = options(&model, &context, &case, base);
        let mut request = api.prepare(&model, &context, &options).await.unwrap();
        assert_eq!(
            calls.load(Ordering::Relaxed),
            usize::from(case["replace"] == true)
        );
        let expected = &case["request"];
        assert_eq!(request.url, expected["url"].as_str().unwrap(), "{name}");
        assert_eq!(
            request.body,
            expected["body"].as_str().unwrap().as_bytes(),
            "{name}"
        );
        assert_eq!(
            request.provider_thinking_level.as_deref(),
            case["providerThinkingLevel"].as_str(),
            "{name}"
        );
        if name == "tools-and-headers" {
            assert_eq!(request.grammar_tool_input_properties["edit"], "input");
        }
        let debug = format!("{request:?}");
        assert!(
            !debug.contains(&key) && !debug.contains("route-a") && !debug.contains("example/1")
        );
        assert!(
            request
                .headers
                .shift_remove("authorization")
                .is_some_and(|v| v == format!("Bearer {key}"))
        );
        assert!(
            request
                .headers
                .shift_remove("chatgpt-account-id")
                .is_some_and(|v| v == "route-a")
        );
        let mut headers = expected["headers"].clone();
        if headers["originator"] == "pi" {
            headers["originator"] = json!(ovo_ai::identity::OVO_PRODUCT);
        }
        assert_eq!(Value::Object(request.headers), headers, "{name}");
    }
}

#[tokio::test]
async fn codex_rejects_invalid_routing() {
    let api = OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    let case = &vector_cases("vectors/ai/codex-request.json")[0];
    let model = serde_json::from_value(case["model"].clone()).unwrap();
    let context = normalize_context(&serde_json::from_value(case["context"].clone()).unwrap());
    let mut opts = OpenAiCodexResponsesOptions::default();
    for bad in [
        "invalid".into(),
        "a.%%%.b".into(),
        "a.e30.b".into(),
        "a.YQ.b".into(),
        token(&json!("t")).replace(".signature", "=.signature"),
        token(&json!("")),
        token(&json!(123)),
        token(&json!("bad\nvalue")),
        format!("{}.extra", token(&json!("hidden"))),
    ] {
        opts.base.api_key = Some(bad.into());
        assert_eq!(
            api.prepare(&model, &context, &opts).await.unwrap_err(),
            "Failed to extract accountId from token"
        );
    }
    opts.base.api_key = Some(
        token(&json!("route-a"))
            .replace(".signature", "==.signature")
            .into(),
    );
    let first = api.prepare(&model, &context, &opts).await.unwrap();
    opts.base.api_key = Some(token(&json!("route-b")).into());
    let request = api.prepare(&model, &context, &opts).await.unwrap();
    assert!(
        first
            .headers
            .get("chatgpt-account-id")
            .is_some_and(|v| v == "route-a")
    );
    assert!(
        request
            .headers
            .get("chatgpt-account-id")
            .is_some_and(|v| v == "route-b")
    );
}

#[tokio::test]
async fn codex_fetch_headers() {
    let api = OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    let case = &vector_cases("vectors/ai/codex-request.json")[0];
    let mut model: Model = serde_json::from_value(case["model"].clone()).unwrap();
    let context = normalize_context(&serde_json::from_value(case["context"].clone()).unwrap());
    let mut opts = OpenAiCodexResponsesOptions::default();
    opts.base.api_key = Some(token(&json!("route-b")).into());
    opts.base.session_id = Some("secret-☃".into());
    assert_eq!(
        api.prepare(&model, &context, &opts).await.unwrap_err(),
        "Invalid Codex session ID"
    );
    opts.base.session_id = Some(" \tlatin-ÿ \t".into());
    opts.base.headers = Some(
        json!({"X-Text":" \tA\u{b}\u{c}\u{7f}ÿ \t"})
            .as_object()
            .unwrap()
            .clone(),
    );
    let request = api.prepare(&model, &context, &opts).await.unwrap();
    assert_eq!(request.headers["x-text"], "A\u{b}\u{c}\u{7f}ÿ");
    assert_eq!(request.headers["session-id"], "latin-ÿ");
    assert_eq!(request.headers["x-client-request-id"], "latin-ÿ");
    model.headers = Some(json!({"x-text":"secret-☃"}).as_object().unwrap().clone());
    assert_eq!(
        api.prepare(&model, &context, &opts).await.unwrap_err(),
        "Invalid Codex header"
    );
    model.headers = None;
    opts.base.headers = Some(json!({"X-Text":"secret-☃"}).as_object().unwrap().clone());
    assert_eq!(
        api.prepare(&model, &context, &opts).await.unwrap_err(),
        "Invalid Codex header"
    );
}
