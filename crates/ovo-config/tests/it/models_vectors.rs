//! `CONFIG-MODELS` vector replay.

// parity: CONFIG-MODELS

use std::path::Path;

use ovo_ai::types::model::AnyModel;
use ovo_config::models::{ModelsConfig, compose_models};
use ovo_testkit::support::{js_value_eq, vector_cases};
use serde_json::Value;

fn unmask(value: &str, root: &Path) -> String {
    value.replace(&root.display().to_string(), "$ROOT")
}

fn assert_models_eq(actual: &[AnyModel], expected: &Value, case: &str) {
    let actual =
        serde_json::to_value(actual).unwrap_or_else(|error| panic!("{case}: serialize: {error}"));
    assert!(
        js_value_eq(&actual, expected),
        "{case}: models differ\nactual: {actual}\nexpected: {expected}"
    );
}

fn load_case(case: &Value) {
    let name = case["name"].as_str().unwrap_or_default();
    let root = tempfile::tempdir().unwrap_or_else(|error| panic!("{name}: tempdir: {error}"));
    let agent = root.path().join("agent");
    std::fs::create_dir_all(&agent).unwrap_or_else(|error| panic!("{name}: mkdir: {error}"));
    let path = agent.join("models.json");
    if let Some(file) = case["input"].get("file").and_then(Value::as_str) {
        std::fs::write(&path, file).unwrap_or_else(|error| panic!("{name}: write: {error}"));
    }
    let load = ModelsConfig::load(&path);
    let expected = &case["expected"];
    let ids: Vec<&str> = expected["providerIds"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(load.config.providers(), ids, "{name}: provider ids");
    let providers = Value::Object(load.config.raw_providers().clone());
    assert!(
        js_value_eq(&providers, &expected["providers"]),
        "{name}: providers differ\nactual: {providers}\nexpected: {}",
        expected["providers"]
    );
    match (
        load.error.as_ref(),
        expected.get("error").and_then(Value::as_str),
    ) {
        (None, None) => {}
        (Some(error), Some(expected_error)) => {
            let actual = unmask(&error.to_string(), root.path());
            let classes: Vec<&str> = case["classes"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect();
            if classes.contains(&"engine-error-text") {
                let marker = "models.json: ";
                let actual_prefix = actual
                    .find(marker)
                    .map(|index| &actual[..index + marker.len()]);
                let expected_prefix = expected_error
                    .find(marker)
                    .map(|index| &expected_error[..index + marker.len()]);
                assert_eq!(
                    actual_prefix, expected_prefix,
                    "{name}: engine error prefix"
                );
                assert!(
                    actual_prefix.is_some_and(|prefix| actual.len() > prefix.len()),
                    "{name}: missing engine message"
                );
            } else if classes.contains(&"schema-error-enumeration") {
                assert!(
                    actual.starts_with("Invalid models.json schema:\n  - "),
                    "{name}: schema header: {actual}"
                );
                assert!(
                    actual.ends_with("\n\nFile: $ROOT/agent/models.json"),
                    "{name}: schema file tail: {actual}"
                );
            } else {
                assert_eq!(actual, expected_error, "{name}: error text");
            }
        }
        (actual, expected) => panic!("{name}: error presence differs: {actual:?} vs {expected:?}"),
    }
}

fn compose_case(case: &Value) {
    let name = case["name"].as_str().unwrap_or_default();
    let input = &case["input"];
    let base: Vec<AnyModel> = serde_json::from_value(case["expected"]["baseModels"].clone())
        .unwrap_or_else(|error| panic!("{name}: decode base models: {error}"));
    let text = ovo_ai::json::to_string(&input["models"])
        .unwrap_or_else(|error| panic!("{name}: json: {error}"));
    let load = ModelsConfig::parse(&text, Path::new("models.json"));
    if let Some(error) = load.error {
        panic!("{name}: compose input failed schema validation: {error}");
    }
    let requested = input["provider"].as_str().unwrap_or_default();
    let providers = input["models"]["providers"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    let compose_provider = if providers.contains_key(requested) {
        requested.to_owned()
    } else {
        providers.keys().next().cloned().unwrap_or_default()
    };
    let config = load
        .config
        .provider(&compose_provider)
        .unwrap_or_else(|| panic!("{name}: provider config"));
    let expected_error = case["expected"].get("error").and_then(Value::as_str);
    let compose_base: &[AnyModel] = if compose_provider == requested {
        &base
    } else {
        &[]
    };
    match (
        compose_models(&compose_provider, compose_base, Some(&config)),
        expected_error,
    ) {
        (Ok(models), None) => assert_models_eq(&models, &case["expected"]["models"], name),
        (Err(error), Some(expected)) => {
            assert_eq!(error.registry_message(), expected, "{name}: registry error");
            assert_models_eq(&base, &case["expected"]["models"], name);
        }
        (Ok(_), Some(expected)) => panic!("{name}: expected compose error {expected}"),
        (Err(error), None) => panic!("{name}: unexpected compose error {error}"),
    }
}

#[test]
fn config_models_vectors() {
    for case in vector_cases("vectors/config/models.json") {
        let name = case["name"].as_str().unwrap_or_default();
        if name == "schema/published-models-schema" {
            use sha2::Digest;
            let digest = sha2::Sha256::digest(include_bytes!("../../schemas/models.schema.json"));
            assert_eq!(
                format!("{digest:x}"),
                case["expected"]["sha256"].as_str().unwrap_or_default()
            );
            assert_eq!(
                include_bytes!("../../schemas/models.schema.json").len() as u64,
                case["expected"]["byteLength"].as_u64().unwrap_or_default()
            );
        } else if name.starts_with("load/") {
            load_case(&case);
        } else if name.starts_with("compose/") {
            compose_case(&case);
        } else {
            panic!("unknown models vector case {name}");
        }
    }
}
