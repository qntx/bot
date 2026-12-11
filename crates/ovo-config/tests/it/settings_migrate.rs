//! `CLI-IMPORT-PI` legacy-settings migration against the recorded upstream
//! documents.

use ovo_config::settings::migrate_legacy_settings;
use ovo_testkit::support::vector_cases;
use serde_json::Value;

/// Cases whose first step is a `get` with a recorded value: migrate
/// `input.files.global` and compare the migrated value (the whole document
/// for `globalSettings`, the named key otherwise) by serialized bytes, so
/// key order is part of the comparison.
#[test]
/// parity: CLI-IMPORT-PI
fn legacy_settings_migrate_like_upstream() {
    let mut compared = 0_usize;
    for case in vector_cases("vectors/config/settings.json") {
        let name = case["name"].as_str().expect("name");
        if !name.starts_with("legacy/") && !name.starts_with("notices/") {
            continue;
        }
        let Some(text) = case["input"]["files"]["global"].as_str() else {
            continue;
        };
        let first_input = &case["input"]["steps"][0];
        if first_input["op"].as_str() != Some("get") {
            continue;
        }
        let first_expected = &case["expected"]["steps"][0];
        let Some(expected) = first_expected.get("value") else {
            continue;
        };
        let mut document: serde_json::Map<String, Value> = ovo_ai::json::from_str::<Value>(text)
            .expect("valid global json")
            .as_object()
            .expect("object")
            .clone();
        migrate_legacy_settings(&mut document);
        let get_name = first_input["name"].as_str().expect("get name");
        let actual = if get_name == "globalSettings" {
            Value::Object(document)
        } else {
            document.get(get_name).cloned().unwrap_or(Value::Null)
        };
        assert_eq!(
            ovo_ai::json::to_string(&actual).expect("actual json"),
            ovo_ai::json::to_string(expected).expect("expected json"),
            "{name}: migrated document differs"
        );
        compared += 1;
    }
    assert!(
        compared >= 4,
        "expected at least four migration cases, got {compared}"
    );
}
