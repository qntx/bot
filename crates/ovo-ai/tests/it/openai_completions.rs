//! `AI-API-OPENAI-COMPLETIONS`: `build_request` against the requests the
//! published `openai-completions` adapter sends.

use ovo_ai::api::openai_completions::{OpenAiCompletionsOptions, build_request};
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::types::context::Context;
use ovo_ai::types::model::Model;
use ovo_testkit::support::vector_cases;
use serde_json::Value;

use super::support::{header_pairs, patched_body, stream_options};

fn vectors() -> Vec<Value> {
    vector_cases("vectors/ai/openai-completions-request.json")
}

/// parity: AI-API-OPENAI-COMPLETIONS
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
            String::from_utf8_lossy(&patched_body(&case, &request.params, &request.body)),
            case["request"]["body"].as_str().unwrap_or_default(),
            "{name}: body"
        );
        let expected = case["request"]["headers"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        // The identity `user-agent` names ovo, not pi and Node.
        let sent = header_pairs(&request.headers, false);
        let mut wanted: Vec<(String, String)> = expected
            .iter()
            .filter(|(header, _)| header.as_str() != "user-agent")
            .map(|(header, value)| {
                (
                    header.clone(),
                    value.as_str().unwrap_or_default().to_owned(),
                )
            })
            .collect();
        wanted.sort();
        assert_eq!(sent, wanted, "{name}: headers");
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
