//! `CONFIG-KEYBINDINGS` vector replay.

// parity: CONFIG-KEYBINDINGS

use ovo_config::keybindings::{
    KEY_ID_BASE_KEYS, KeybindingPlatform, is_key_id, keybinding_definitions, load_keybindings,
};
use ovo_testkit::support::{js_value_eq, vector_cases};
use serde_json::{Value, json};

fn definitions_json(platform: KeybindingPlatform) -> Value {
    Value::Array(
        keybinding_definitions(platform)
            .into_iter()
            .map(|definition| {
                json!({
                    "id": definition.id,
                    "defaultKeys": definition.default_keys,
                    "description": definition.description,
                })
            })
            .collect(),
    )
}

fn legacy_expected(name: &str) -> Vec<&'static str> {
    match name {
        "load/legacy-names" => vec!["interrupt", "clear"],
        "load/legacy-and-new-name" => vec!["interrupt"],
        _ => Vec::new(),
    }
}

fn compare_error(actual: &str, expected: &str, engine: bool, label: &str) {
    if engine {
        let marker = "keybindings.json: ";
        let actual_prefix = actual
            .find(marker)
            .map(|index| &actual[..index + marker.len()]);
        let expected_prefix = expected
            .find(marker)
            .map(|index| &expected[..index + marker.len()]);
        assert_eq!(
            actual_prefix, expected_prefix,
            "{label}: engine error prefix"
        );
        assert!(
            actual_prefix.is_some_and(|prefix| actual.len() > prefix.len()),
            "{label}: missing engine message"
        );
    } else {
        assert_eq!(actual, expected, "{label}: error");
    }
}

#[test]
fn config_keybindings_vectors() {
    for case in vector_cases("vectors/config/keybindings.json") {
        let name = case["name"].as_str().unwrap_or_default();
        let expected = &case["expected"];
        if name == "key-id/grammar" {
            let actual = Value::Array(
                KEY_ID_BASE_KEYS
                    .iter()
                    .map(|key| Value::String((*key).to_owned()))
                    .collect(),
            );
            assert!(
                js_value_eq(&actual, &expected["baseKeys"]),
                "base keys differ\nactual: {actual}\nexpected: {}",
                expected["baseKeys"]
            );
        } else if name == "key-id/validation" {
            let samples = case["input"]["samples"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>();
            let accepted = samples
                .iter()
                .filter(|sample| is_key_id(sample))
                .map(|sample| Value::String((*sample).to_owned()))
                .collect::<Vec<_>>();
            let rejected = samples
                .iter()
                .filter(|sample| !is_key_id(sample))
                .map(|sample| Value::String((*sample).to_owned()))
                .collect::<Vec<_>>();
            assert!(js_value_eq(&Value::Array(accepted), &expected["accepted"]));
            assert!(js_value_eq(&Value::Array(rejected), &expected["rejected"]));
        } else if name == "defaults/non-windows" {
            let platform = &case["input"]["platform"];
            let actual = definitions_json(KeybindingPlatform::new(
                platform["windows"].as_bool().unwrap_or_default(),
                platform["wsl"].as_bool().unwrap_or_default(),
                platform["macos"].as_bool().unwrap_or_default(),
            ));
            assert!(
                js_value_eq(&actual, &expected["definitions"]),
                "definitions differ\nactual: {actual}\nexpected: {}",
                expected["definitions"]
            );
        } else if name.starts_with("load/") {
            let root = tempfile::tempdir().unwrap_or_else(|e| panic!("{name}: tempdir: {e}"));
            let agent = root.path().join("agent");
            std::fs::create_dir_all(&agent).unwrap_or_else(|e| panic!("{name}: mkdir: {e}"));
            let path = agent.join("keybindings.json");
            if let Some(content) = case["input"]["content"].as_str() {
                std::fs::write(&path, content).unwrap_or_else(|e| panic!("{name}: write: {e}"));
            }
            let load = load_keybindings(&path);
            let bindings = load.bindings.clone();
            let classes = case["classes"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>();
            if classes.contains(&"no-migrations") {
                let expected_legacy = legacy_expected(name);
                assert_eq!(
                    load.legacy_names
                        .iter()
                        .map(String::as_str)
                        .collect::<Vec<_>>(),
                    expected_legacy,
                    "{name}: legacy names"
                );
                let raw = ovo_ai::json::from_str::<Value>(
                    case["input"]["content"].as_str().unwrap_or_default(),
                )
                .unwrap_or_else(|e| panic!("{name}: input json: {e}"));
                let mut raw_bindings = raw.as_object().cloned().unwrap_or_default();
                raw_bindings.shift_remove("$schema");
                let actual = Value::Object(bindings);
                assert!(
                    js_value_eq(&actual, &Value::Object(raw_bindings)),
                    "{name}: ovo must keep legacy keys without migration"
                );
            } else {
                let actual = Value::Object(bindings);
                assert!(
                    js_value_eq(&actual, &expected["bindings"]),
                    "{name}: bindings differ\nactual: {actual}\nexpected: {}",
                    expected["bindings"]
                );
            }
            match (load.error.as_ref(), expected["error"].as_str()) {
                (None, None) => {}
                (Some(error), Some(expected_error)) => {
                    let actual = error
                        .to_string()
                        .replace(&root.path().to_string_lossy().into_owned(), "$ROOT");
                    compare_error(
                        &actual,
                        expected_error,
                        classes.contains(&"engine-error-text"),
                        name,
                    );
                }
                (actual, expected) => panic!("{name}: error presence {actual:?} vs {expected:?}"),
            }
        } else {
            panic!("unknown keybindings vector case {name}");
        }
    }
}
