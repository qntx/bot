//! Settings decoder fuzz: arbitrary bytes must never panic the pure parse,
//! typed-access, unknown-key-preserving update, or serialization fixed point.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_config::fuzzing::settings as fuzz_settings;
use ovo_config::settings::SettingsManager;
use serde_json::Value;

fn js_eq(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, value)| b.get(key).is_some_and(|other| js_eq(value, other)))
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| js_eq(a, b))
        }
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        _ => left == right,
    }
}

fn input_text(bytes: &[u8]) -> std::borrow::Cow<'_, str> {
    let text = String::from_utf8_lossy(bytes);
    let without_bom = text.strip_prefix('\u{feff}').unwrap_or(&text);
    std::borrow::Cow::Owned(without_bom.to_owned())
}

fuzz_target!(|bytes: &[u8]| {
    let text = input_text(bytes);
    let Ok(document) = fuzz_settings::parse(&text) else {
        return;
    };

    let encoded = fuzz_settings::serialize(&document).expect("settings serialization");
    let reparsed = fuzz_settings::parse(&encoded).expect("settings reparse");
    let reencoded = fuzz_settings::serialize(&reparsed).expect("settings reserialization");
    assert_eq!(encoded, reencoded, "settings fixed point");

    let mut settings = SettingsManager::in_memory(document.clone());
    let _ = settings.theme();
    let _ = settings.default_provider();
    let _ = settings.default_model();
    let _ = settings.compaction_enabled();
    let _ = settings.retry_enabled();
    let _ = settings.branch_summary_settings();
    assert!(settings.set_theme("fuzz").is_ok(), "memory settings write");
    for (key, value) in &document {
        if key != "theme" {
            assert!(
                settings
                    .global_settings()
                    .get(key)
                    .is_some_and(|written| js_eq(written, value)),
                "typed write changed an unrelated settings key"
            );
        }
    }

    let key = String::from("theme");
    let mut snapshot = document.clone();
    snapshot.insert(key.clone(), Value::String(String::from("fuzz")));
    let updated = fuzz_settings::merge_write(&document, &snapshot, &[key.clone()], &[]);
    assert_eq!(
        updated.get(&key),
        Some(&Value::String(String::from("fuzz"))),
        "settings update missing"
    );
    for (other_key, value) in &document {
        if other_key != &key {
            assert_eq!(
                updated.get(other_key),
                Some(value),
                "merge changed an unrelated settings key"
            );
        }
    }
    let expected_len = document.len() + usize::from(!document.contains_key(&key));
    assert_eq!(
        updated.len(),
        expected_len,
        "settings merge changed key count"
    );

    let encoded = fuzz_settings::serialize(&updated).expect("updated settings serialization");
    let reparsed = fuzz_settings::parse(&encoded).expect("updated settings reparse");
    let reencoded = fuzz_settings::serialize(&reparsed).expect("updated settings reserialization");
    assert_eq!(encoded, reencoded, "updated settings fixed point");
});
