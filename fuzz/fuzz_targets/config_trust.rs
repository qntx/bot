//! Trust decoder fuzz: arbitrary bytes must never panic pure trust lookup,
//! lexical update, unknown-key preservation, or serialization.

#![no_main]

use std::path::Path;

use libfuzzer_sys::fuzz_target;
use ovo_config::fuzzing::trust as fuzz_trust;
use serde_json::Value;

fn input_text(bytes: &[u8]) -> std::borrow::Cow<'_, str> {
    let text = String::from_utf8_lossy(bytes);
    let without_bom = text.trim_prefix('\u{feff}');
    std::borrow::Cow::Owned(without_bom.to_owned())
}

fuzz_target!(|bytes: &[u8]| {
    let text = input_text(bytes);
    let Ok(document) = fuzz_trust::parse(&text) else {
        return;
    };

    let encoded = fuzz_trust::serialize(&document).expect("trust serialization");
    let reparsed = fuzz_trust::parse(&encoded).expect("trust reparse");
    let reencoded = fuzz_trust::serialize(&reparsed).expect("trust reserialization");
    assert_eq!(encoded, reencoded, "trust fixed point");

    let update_path = Path::new("/project");
    let lookup_path = Path::new("/project/child");
    let _ = fuzz_trust::nearest_entry(&document, lookup_path);

    let expected_child_decision = document
        .iter()
        .find_map(|(key, value)| {
            if fuzz_trust::paths_equal(Path::new(key), lookup_path) {
                value.as_bool()
            } else {
                None
            }
        })
        .unwrap_or(true);

    let updated = fuzz_trust::apply_update(&document, update_path, Some(true));
    let updated_entry =
        fuzz_trust::nearest_entry(&updated, update_path).expect("updated trust entry");
    assert!(
        updated_entry.decision,
        "updated trust decision at /project is not trusted"
    );
    let child_entry =
        fuzz_trust::nearest_entry(&updated, lookup_path).expect("updated child trust entry");
    assert_eq!(
        child_entry.decision, expected_child_decision,
        "updated child trust decision did not match expected override"
    );

    let mut unrelated = 0_usize;
    for (key, value) in &document {
        if !fuzz_trust::paths_equal(Path::new(key), update_path) {
            unrelated += 1;
            assert_eq!(
                updated.get(key),
                Some(value),
                "trust update changed an unrelated path key"
            );
        }
    }
    assert_eq!(
        updated.len(),
        unrelated + 1,
        "trust update changed unrelated key count"
    );
    assert_eq!(
        updated.get("/project"),
        Some(&Value::Bool(true)),
        "trust update missing canonical key"
    );

    let encoded = fuzz_trust::serialize(&updated).expect("updated trust serialization");
    let reparsed = fuzz_trust::parse(&encoded).expect("updated trust reparse");
    let reencoded = fuzz_trust::serialize(&reparsed).expect("updated trust reserialization");
    assert_eq!(encoded, reencoded, "updated trust fixed point");
});
