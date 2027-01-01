//! parity: AI-API-GOOGLE
//!
//! `AI-API-GOOGLE` — `build_request` + the SDK wire transformation parity
//! against the upstream dist `stream`/`streamSimple` (vectors capture the
//! request the SDK sends after any `onPayload` replacement).
use ovo_ai::api::google_shared::{GoogleApiThinkingLevel, GoogleThinking};
use ovo_testkit::support::vector_cases;
use serde_json::Value;

use super::support::{apply_payload_patch, stream_options};

fn thinking_level(level: &str) -> GoogleApiThinkingLevel {
    match level {
        "THINKING_LEVEL_UNSPECIFIED" => GoogleApiThinkingLevel::Unspecified,
        "MINIMAL" => GoogleApiThinkingLevel::Minimal,
        "LOW" => GoogleApiThinkingLevel::Low,
        "MEDIUM" => GoogleApiThinkingLevel::Medium,
        "HIGH" => GoogleApiThinkingLevel::High,
        "XHIGH" => GoogleApiThinkingLevel::Xhigh,
        other => panic!("unknown thinking level {other}"),
    }
}

/// `GoogleOptions` from a vector case's options.
fn google_options(options: &Value) -> ovo_ai::api::google_generative_ai::GoogleOptions {
    let mut value = ovo_ai::api::google_generative_ai::GoogleOptions::default();
    value.base = stream_options(options);
    value.tool_choice = options["toolChoice"].as_str().map(str::to_owned);
    if let Some(thinking) = options.get("thinking").filter(|v| v.is_object()) {
        value.thinking = Some(GoogleThinking {
            enabled: thinking["enabled"].as_bool().unwrap_or_default(),
            budget_tokens: thinking["budgetTokens"].as_i64(),
            level: thinking["level"].as_str().map(thinking_level),
        });
    }
    value
}

/// `SimpleStreamOptions` from a vector case's options.
fn simple_options(options: &Value) -> ovo_ai::options::SimpleStreamOptions {
    let mut value = ovo_ai::options::SimpleStreamOptions::default();
    value.base = stream_options(options);
    value.reasoning = options
        .get("reasoning")
        .and_then(|level| serde_json::from_value(level.clone()).ok());
    value.tool_choice = options
        .get("toolChoice")
        .and_then(|choice| serde_json::from_value(choice.clone()).ok());
    value
}

/// parity: AI-API-GOOGLE
#[test]
fn google_request() {
    for case in &vector_cases("vectors/ai/google-request.json") {
        let name = case["name"].as_str().unwrap_or("?");
        let model: ovo_ai::types::model::Model = serde_json::from_value(case["model"].clone())
            .unwrap_or_else(|e| panic!("{name}: model: {e}"));
        let context: ovo_ai::types::context::Context =
            serde_json::from_value(case["context"].clone())
                .unwrap_or_else(|e| panic!("{name}: context: {e}"));
        let transcript = ovo_ai::transcript::normalize_context(&context);
        let built = if case["simple"].as_bool() == Some(true) {
            let simple = simple_options(&case["options"]);
            ovo_ai::api::google_generative_ai::GoogleOptions::from_simple(
                &model,
                &transcript,
                &simple,
            )
            .and_then(|mapped| {
                ovo_ai::api::google_generative_ai::build_request(&model, &transcript, &mapped)
            })
        } else {
            let options = google_options(&case["options"]);
            ovo_ai::api::google_generative_ai::build_request(&model, &transcript, &options)
        };
        let wired = built.and_then(|request| {
            let params = apply_payload_patch(case, &request.params)
                .unwrap_or_else(|| request.params.clone());
            ovo_ai::api::google_generative_ai::wire_request(
                &request.url_base,
                &Value::Object(params),
            )
            .map(|(url, body)| (request, url, body))
        });
        if let Some(expected_error) = case["request"]["error"].as_str() {
            assert_eq!(
                wired.err().as_deref(),
                Some(expected_error),
                "{name}: error"
            );
            continue;
        }
        let (request, url, body) = wired.unwrap_or_else(|e| panic!("{name}: wire request: {e}"));
        assert_eq!(
            url,
            case["request"]["url"].as_str().unwrap_or_default(),
            "{name}: url"
        );
        let expected = case["request"]["body"].as_str().unwrap_or_default();
        assert_eq!(
            String::from_utf8_lossy(&body),
            expected,
            "{name}: body\n  got: {}\n  want: {expected}",
            String::from_utf8_lossy(&body)
        );
        // Compared headers: the pi-visible `content-type`/`x-goog-api-key`.
        // The SDK prepends its own `google-genai-sdk/<ver> gl-node/<node>`
        // user-agent and adds `x-goog-api-client` — machine/pinned-node
        // dependent, the `sdk-headers` difference class — so `user-agent`
        // is not compared.
        for (key, value) in case["request"]["headers"]
            .as_object()
            .cloned()
            .unwrap_or_default()
        {
            if key == "user-agent" {
                continue;
            }
            assert_eq!(
                request
                    .headers
                    .iter()
                    .find(|(header, _)| header.eq_ignore_ascii_case(&key))
                    .and_then(|(_, sent)| sent.as_str())
                    .unwrap_or_default(),
                value.as_str().unwrap_or_default(),
                "{name}: header {key}"
            );
        }
    }
}

/// `requiresToolCallId`'s unanchored version scan must stay on UTF-8
/// character boundaries for custom model ids.
#[test]
fn non_ascii_model_prefix_does_not_panic_tool_call_id_detection() {
    assert!(ovo_ai::api::google_shared::requires_tool_call_id(
        "é-gemini-3-flash-custom"
    ));
}

/// Disabling thinking on a level-controlled model uses the model's fallback
/// mapping; an unsupported mapped value is an error, not a silent budget of
/// zero.
#[test]
fn disabled_thinking_mapping_error_is_not_swallowed() {
    let case = &vector_cases("vectors/ai/google-request.json")[0];
    let mut model: ovo_ai::types::model::Model =
        serde_json::from_value(case["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.id = String::from("gemini-3-pro-preview");
    model.thinking_level_map = serde_json::from_value(serde_json::json!({
        "off": null,
        "minimal": null,
        "low": null,
        "medium": null,
        "high": "unknown"
    }))
    .ok();
    let context: ovo_ai::types::context::Context =
        serde_json::from_value(case["context"].clone()).unwrap_or_else(|e| panic!("context: {e}"));
    let transcript = ovo_ai::transcript::normalize_context(&context);
    let mut options = ovo_ai::api::google_generative_ai::GoogleOptions::default();
    options.thinking = Some(GoogleThinking {
        enabled: false,
        budget_tokens: None,
        level: None,
    });
    let error = ovo_ai::api::google_generative_ai::build_request(&model, &transcript, &options)
        .err()
        .unwrap_or_else(|| panic!("unsupported fallback mapping should fail request construction"));
    assert!(
        error.contains("Unsupported Google thinking level mapping"),
        "{error}"
    );
}

#[test]
fn explicit_tool_choice_still_validates_late_strict_tools() {
    let google = vector_cases("vectors/ai/google-request.json")
        .into_iter()
        .find(|case| case["name"] == "tools-strict-gemini3")
        .unwrap_or_else(|| panic!("missing strict Gemini vector"));
    let invalid_tool = serde_json::json!({
        "name": "probe",
        "description": "probe",
        "parameters": {
            "type": "object",
            "properties": {
                "r": { "$ref": "#/$defs/x" }
            },
            "$defs": {
                "x": { "type": "string" }
            }
        },
        "constrainedSampling": {
            "type": "json_schema",
            "strict": "require"
        }
    });
    let expected_error = "Tool \"probe\" requires JSON-schema constrained sampling, but $defs schemas are unsupported.";
    let model =
        serde_json::from_value(google["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    let mut context: ovo_ai::types::context::Context =
        serde_json::from_value(google["context"].clone())
            .unwrap_or_else(|e| panic!("context: {e}"));
    let update = serde_json::json!({
        "role": "system", "content": "", "timestamp": 1, "toolsAdded": [invalid_tool]
    });
    context
        .messages
        .push(serde_json::from_value(update).unwrap_or_else(|e| panic!("update: {e}")));
    let transcript = ovo_ai::transcript::normalize_context(&context);
    for choice in ["none", "any"] {
        let result = ovo_ai::api::google_shared::build_params(
            &model,
            &transcript,
            &ovo_ai::options::StreamOptions::default(),
            Some(choice),
            None,
        );
        let Err(error) = result else {
            panic!("{choice} bypassed strict tool validation");
        };
        assert_eq!(error, expected_error, "{choice}");
    }
}

/// Direct `google_shared::build_params` calls collapse mid-conversation system
/// messages before reading the initial system instruction and tools.
#[test]
fn build_params_collapses_mid_convo_system_messages_directly() {
    let case = &vector_cases("vectors/ai/google-request.json")[0];
    let model: ovo_ai::types::model::Model =
        serde_json::from_value(case["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    let options = ovo_ai::options::StreamOptions::default();

    let with_initial: ovo_ai::types::context::Context = serde_json::from_value(serde_json::json!({
        "systemPrompt": "Base prompt",
        "messages": [
            { "role": "user", "content": "hi", "timestamp": 0 },
            { "role": "system", "content": "Mid-convo update", "timestamp": 1 },
            { "role": "user", "content": "follow-up", "timestamp": 2 }
        ]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    let transcript = ovo_ai::transcript::normalize_context(&with_initial);
    let direct =
        ovo_ai::api::google_shared::build_params(&model, &transcript, &options, None, None)
            .unwrap_or_else(|e| panic!("direct build_params: {e}"));
    let collapsed = ovo_ai::transcript::collapse_system_messages(&transcript);
    let expected =
        ovo_ai::api::google_shared::build_params(&model, &collapsed, &options, None, None)
            .unwrap_or_else(|e| panic!("collapsed build_params: {e}"));
    assert_eq!(
        direct["config"]["systemInstruction"],
        serde_json::json!("Base prompt\n\nMid-convo update"),
        "direct build_params should merge mid-convo system updates into systemInstruction"
    );
    assert_eq!(
        direct, expected,
        "direct build_params should match pre-collapsed build_params"
    );

    let mid_only: ovo_ai::types::context::Context = serde_json::from_value(serde_json::json!({
        "messages": [
            { "role": "user", "content": "hi", "timestamp": 0 },
            { "role": "system", "content": "Late instruction", "timestamp": 1 },
            { "role": "user", "content": "next", "timestamp": 2 }
        ]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    let mid_transcript = ovo_ai::transcript::normalize_context(&mid_only);
    let mid_direct =
        ovo_ai::api::google_shared::build_params(&model, &mid_transcript, &options, None, None)
            .unwrap_or_else(|e| panic!("mid-only build_params: {e}"));
    assert_eq!(
        mid_direct["config"]["systemInstruction"],
        serde_json::json!("Late instruction"),
        "direct build_params should promote mid-convo system message when no leading prompt exists"
    );
}
