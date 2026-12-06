//! Session-file loading fuzz: arbitrary bytes must never panic the parse,
//! load, projection, or serialization paths, and re-parsing serialized
//! output must yield the same records.

#![no_main]

use std::sync::Arc;

use libfuzzer_sys::fuzz_target;
use ovo_session::{NewSessionOptions, Session, SystemSources, parse_session_lines};

/// JS equality: numbers compare as doubles (`-0` is `0` once serialized).
fn js_eq(left: &serde_json::Value, right: &serde_json::Value) -> bool {
    use serde_json::Value;
    match (left, right) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter().all(|(key, value)| b.get(key).is_some_and(|other| js_eq(value, other)))
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| js_eq(a, b))
        }
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        _ => left == right,
    }
}

fuzz_target!(|bytes: &[u8]| {
    let text = String::from_utf8_lossy(bytes);
    let records = parse_session_lines(&text);
    // The crate's header rule: type "session" with a string id. Anything
    // else makes from_records synthesize a header, adding one object.
    let first_is_header = records
        .first()
        .and_then(|value| value.as_object())
        .is_some_and(|map| {
            map.get("type").and_then(serde_json::Value::as_str) == Some("session")
                && map.get("id").is_some_and(serde_json::Value::is_string)
        });
    if !first_is_header {
        return;
    }
    let sources: Arc<dyn ovo_session::Sources> = Arc::new(SystemSources);
    if let Ok(session) =
        Session::from_records("/fuzz", NewSessionOptions::default(), records.clone(), sources)
    {
        let _ = session.tree();
        let _ = session.build_session_context();
        let _ = session.session_name();
        for entry in session.entries() {
            let _ = entry.kind();
        }
        if let Ok(out) = session.to_jsonl() {
            let reparsed = parse_session_lines(&out);
            let original_objects: Vec<&serde_json::Value> =
                records.iter().filter(|value| value.is_object()).collect();
            let reparsed_objects: Vec<&serde_json::Value> =
                reparsed.iter().filter(|value| value.is_object()).collect();
            assert_eq!(
                reparsed_objects.len(),
                original_objects.len(),
                "re-parse lost objects"
            );
            for (original, reparsed) in original_objects.iter().zip(reparsed_objects.iter()) {
                assert!(js_eq(original, reparsed), "re-parsed record differs");
            }
        }
    }
});
