//! Models decoder fuzz: arbitrary text must never panic pure models.json
//! parsing, override application, catalog composition, or serialization.

#![no_main]

use std::path::Path;

use libfuzzer_sys::fuzz_target;
use ovo_ai::types::model::AnyModel;
use ovo_config::fuzzing::models as fuzz_models;
use ovo_config::models::{ModelsConfig, compose_models};
use serde_json::Value;

const OVERRIDE_KEYS: &[&str] = &[
    "name",
    "reasoning",
    "input",
    "contextWindow",
    "maxTokens",
    "thinkingLevelMap",
    "inputLimits",
    "cost",
    "promptCache",
    "samplingParams",
    "samplingParamsByThinkingLevel",
    "compat",
];

fn base_models() -> Vec<AnyModel> {
    serde_json::from_value(serde_json::json!([
        {
            "id": "base",
            "name": "base",
            "api": "openai-completions",
            "provider": "test",
            "baseUrl": "https://base.example.test",
            "reasoning": false,
            "input": ["text"],
            "cost": {"input": 1, "output": 2, "cacheRead": 3, "cacheWrite": 4},
            "contextWindow": 1000,
            "maxTokens": 100,
            "futureOvoKey": {"nested": [1, 2]}
        },
        {
            "id": "other",
            "name": "other",
            "api": "openai-completions",
            "provider": "test",
            "baseUrl": "https://base.example.test",
            "reasoning": true,
            "input": ["text"],
            "cost": {"input": 1, "output": 2, "cacheRead": 3, "cacheWrite": 4},
            "contextWindow": 2000,
            "maxTokens": 200
        }
    ]))
    .expect("fixed base models")
}

fn assert_override_is_local(base: &Value, overlay_key: &str, overlay_value: &Value) {
    let mut single = serde_json::Map::new();
    single.insert(overlay_key.to_owned(), overlay_value.clone());
    let updated = fuzz_models::apply_model_override(base, &Value::Object(single));
    let Some(base_object) = base.as_object() else {
        return;
    };
    let Some(updated_object) = updated.as_object() else {
        panic!("model override stopped being an object");
    };
    for (key, value) in base_object {
        if key != overlay_key || !OVERRIDE_KEYS.contains(&overlay_key) {
            assert_eq!(
                updated_object.get(key),
                Some(value),
                "model override changed an unrelated model key"
            );
        }
    }
}

fuzz_target!(|bytes: &[u8]| {
    let text = String::from_utf8_lossy(bytes);
    let loaded = ModelsConfig::parse(&text, Path::new("fuzz-models.json"));
    let _ = loaded.error.as_ref().map(ToString::to_string);
    if loaded.error.is_some() {
        return;
    }

    let encoded = fuzz_models::serialize(&loaded.config).expect("models serialization");
    let reparsed = ModelsConfig::parse(&encoded, Path::new("fuzz-models.json"));
    assert!(reparsed.error.is_none(), "models reparse error");
    let reencoded = fuzz_models::serialize(&reparsed.config).expect("models reserialization");
    assert_eq!(encoded, reencoded, "models fixed point");

    let base = base_models();
    let base_json = serde_json::to_value(&base[0]).expect("base model serialization");
    for provider in loaded.config.providers() {
        let config = loaded.config.provider(provider);
        let _ = compose_models(provider, &base, config.as_ref());
        let Some(config) = config else {
            continue;
        };
        for (_id, override_config) in config.model_overrides() {
            for (key, value) in override_config.raw() {
                assert_override_is_local(&base_json, key, value);
            }
        }
    }
});
