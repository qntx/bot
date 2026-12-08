//! Keybindings decoder fuzz: arbitrary bytes must never panic pure parsing,
//! valid-key filtering, single-key map updates, or serialization.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_config::fuzzing::keybindings as fuzz_keybindings;
use ovo_config::keybindings::is_key_id;
use serde_json::Value;

fn input_text(bytes: &[u8]) -> std::borrow::Cow<'_, str> {
    let text = String::from_utf8_lossy(bytes);
    let without_bom = text.strip_prefix('\u{feff}').unwrap_or(&text);
    std::borrow::Cow::Owned(without_bom.to_owned())
}

fn valid_value(value: &Value) -> bool {
    match value {
        Value::String(key) => is_key_id(key),
        Value::Array(keys) => keys.iter().all(|key| key.as_str().is_some_and(is_key_id)),
        _ => false,
    }
}

fuzz_target!(|bytes: &[u8]| {
    let text = input_text(bytes);
    let loaded = fuzz_keybindings::parse(&text);
    if loaded.error.is_some() {
        return;
    }

    if let Ok(Value::Object(input)) = ovo_ai::json::from_str::<Value>(&text) {
        for (key, value) in &input {
            if key != "$schema" && valid_value(value) {
                assert_eq!(
                    loaded.bindings.get(key),
                    Some(value),
                    "valid unknown keybinding key was dropped"
                );
            }
        }
    }
    for value in loaded.bindings.values() {
        assert!(valid_value(value), "invalid keybinding survived parsing");
    }

    let encoded = fuzz_keybindings::serialize(&loaded.bindings).expect("keybindings serialization");
    let reparsed = fuzz_keybindings::parse(&encoded);
    assert!(reparsed.error.is_none(), "keybindings reparse error");
    let reencoded =
        fuzz_keybindings::serialize(&reparsed.bindings).expect("keybindings reserialization");
    assert_eq!(encoded, reencoded, "keybindings fixed point");

    let update_key = "app.fuzz";
    let mut updated = loaded.bindings.clone();
    updated.insert(
        String::from(update_key),
        Value::String(String::from("ctrl+shift+f")),
    );
    for (key, value) in &loaded.bindings {
        if key != update_key {
            assert_eq!(
                updated.get(key),
                Some(value),
                "keybinding update changed an unrelated key"
            );
        }
    }
    let expected_len =
        loaded.bindings.len() + usize::from(!loaded.bindings.contains_key(update_key));
    assert_eq!(
        updated.len(),
        expected_len,
        "keybinding update changed key count"
    );

    let encoded = fuzz_keybindings::serialize(&updated).expect("updated keybindings serialization");
    let reparsed = fuzz_keybindings::parse(&encoded);
    assert!(
        reparsed.error.is_none(),
        "updated keybindings reparse error"
    );
    let reencoded = fuzz_keybindings::serialize(&reparsed.bindings)
        .expect("updated keybindings reserialization");
    assert_eq!(encoded, reencoded, "updated keybindings fixed point");
});
