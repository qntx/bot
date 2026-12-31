//! Shared helpers for integration tests: parity vector loaders.

fn vector_full_path(path: &str) -> String {
    format!("{}/../../{}", env!("CARGO_MANIFEST_DIR"), path)
}

fn load_vector_envelope(path: &str, full: &str) -> serde_json::Map<String, serde_json::Value> {
    let text = std::fs::read_to_string(full).unwrap_or_else(|e| panic!("{path}: {e}"));
    let value: serde_json::Value =
        ovo_ai::json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}"));
    let serde_json::Value::Object(map) = value else {
        panic!("{path}: missing the generator header");
    };
    let generator = map.get("generator");
    assert!(
        generator.is_some_and(|g| g.get("script").is_some() && g.get("node").is_some()),
        "{path}: missing the generator header"
    );
    let cases = map.get("cases").and_then(serde_json::Value::as_array);
    assert!(cases.is_some(), "{path}: no cases array");
    assert!(
        cases.is_some_and(|cases| !cases.is_empty()),
        "{path}: empty cases array"
    );
    map
}

/// Load one vector file as parsed JSON. `path` is a repo-relative
/// literal (`vectors/ai/sse.json`); the file must carry the `generator`
/// header every generator writes and a non-empty `cases` array.
///
/// # Panics
///
/// The file is missing, invalid JSON, lacks the generator header, or has no
/// non-empty `cases` array.
#[must_use]
pub fn vector(path: &str) -> serde_json::Value {
    let full = vector_full_path(path);
    load_vector(path, &full)
}

fn load_vector(path: &str, full: &str) -> serde_json::Value {
    serde_json::Value::Object(load_vector_envelope(path, full))
}

fn load_vector_cases(path: &str, full: &str) -> Vec<serde_json::Value> {
    match load_vector_envelope(path, full).swap_remove("cases") {
        Some(serde_json::Value::Array(cases)) => cases,
        _ => panic!("{path}: no cases array"),
    }
}

/// The `cases` array of a vector file.
///
/// # Panics
///
/// The file is missing, invalid JSON, lacks the generator header, or has no
/// non-empty `cases` array.
#[must_use]
pub fn vector_cases(path: &str) -> Vec<serde_json::Value> {
    let full = vector_full_path(path);
    load_vector_cases(path, &full)
}

/// Compare two JSON values with JS semantics: objects order-insensitive,
/// arrays ordered, numbers equal when their `f64` values are equal.
#[must_use]
pub fn js_value_eq(left: &serde_json::Value, right: &serde_json::Value) -> bool {
    use serde_json::Value::{Array, Number, Object};
    match (left, right) {
        (Number(a), Number(b)) => a.as_f64() == b.as_f64(),
        (Object(a), Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, value)| b.get(key).is_some_and(|other| js_value_eq(value, other)))
        }
        (Array(a), Array(b)) => {
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| js_value_eq(x, y))
        }
        _ => left == right,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    struct TempFile {
        path: std::path::PathBuf,
    }

    impl TempFile {
        fn new(name: &str) -> Self {
            Self {
                path: std::env::temp_dir().join(format!(
                    "ovo-vector-{name}-{}-{}",
                    std::process::id(),
                    unique_nanos()
                )),
            }
        }

        fn write(name: &str, text: &str) -> Self {
            let file = Self::new(name);
            std::fs::write(&file.path, text)
                .unwrap_or_else(|error| panic!("write {:?}: {error}", file.path));
            file
        }

        fn path(&self) -> &str {
            self.path.to_str().unwrap_or_default()
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            std::fs::remove_file(&self.path).ok();
        }
    }

    fn unique_nanos() -> u128 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos())
    }

    #[test]
    #[should_panic(expected = "missing-vector")]
    fn vector_panics_on_a_missing_file() {
        let file = TempFile::new("missing-vector");
        load_vector("missing-vector", file.path());
    }

    #[test]
    #[should_panic(expected = "invalid-json")]
    fn vector_panics_on_invalid_json() {
        let full = TempFile::write("invalid-json", "not json");
        load_vector("invalid-json", full.path());
    }

    #[test]
    #[should_panic(expected = "missing the generator header")]
    fn vector_panics_without_the_generator_header() {
        let full = TempFile::write("missing-generator", r#"{"cases":[{}]}"#);
        load_vector("missing-generator", full.path());
    }

    #[test]
    #[should_panic(expected = "no cases array")]
    fn vector_panics_without_cases() {
        let full = TempFile::write(
            "missing-cases",
            r#"{"generator":{"script":"x","node":"v"}}"#,
        );
        load_vector("missing-cases", full.path());
    }

    #[test]
    #[should_panic(expected = "empty cases array")]
    fn vector_panics_on_empty_cases() {
        let full = TempFile::write(
            "empty-cases",
            r#"{"generator":{"script":"x","node":"v"},"cases":[]}"#,
        );
        load_vector("empty-cases", full.path());
    }

    fn panic_message(run: impl FnOnce() + std::panic::UnwindSafe) -> String {
        let payload = std::panic::catch_unwind(run)
            .err()
            .unwrap_or_else(|| panic!("expected panic"));
        payload
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_else(|| {
                payload.downcast_ref::<&str>().map_or_else(
                    || panic!("non-string panic payload"),
                    |text| (*text).to_owned(),
                )
            })
    }

    #[test]
    fn cases_preserve_order_and_reject_bad_envelopes() {
        let ordered = TempFile::write(
            "ordered-cases",
            r#"{"generator":{"script":"gen.ts","node":"v22"},"cases":[{"name":"first","id":1},{"name":"second","id":2},{"name":"third","id":3}]}"#,
        );
        let cases = load_vector_cases("ordered-cases", ordered.path());
        assert_eq!(
            cases,
            vec![
                json!({"name": "first", "id": 1}),
                json!({"name": "second", "id": 2}),
                json!({"name": "third", "id": 3}),
            ],
            "cases preserve exact order and values"
        );

        let expected_faux = vector("vectors/ai/faux.json")
            .get("cases")
            .and_then(serde_json::Value::as_array)
            .cloned()
            .unwrap_or_else(|| panic!("faux cases"));
        assert_eq!(
            vector_cases("vectors/ai/faux.json"),
            expected_faux,
            "public vector_cases matches vector envelope cases"
        );

        let missing = TempFile::new("missing-cases-file");
        let missing_err = panic_message(|| {
            let _ = load_vector_cases("missing-cases-file", missing.path());
        });
        assert!(
            missing_err.contains("missing-cases-file"),
            "missing file error names path: {missing_err}"
        );

        let bad_envelopes = [
            ("bad-json-cases", "not json", "bad-json-cases"),
            ("non-object-cases", "[]", "missing the generator header"),
            (
                "missing-gen-cases",
                r#"{"cases":[{}]}"#,
                "missing the generator header",
            ),
            (
                "incomplete-gen-cases",
                r#"{"generator":{"script":"x"},"cases":[{}]}"#,
                "missing the generator header",
            ),
            (
                "missing-array-cases",
                r#"{"generator":{"script":"x","node":"v"}}"#,
                "no cases array",
            ),
            (
                "non-array-cases",
                r#"{"generator":{"script":"x","node":"v"},"cases":{}}"#,
                "no cases array",
            ),
            (
                "empty-array-cases",
                r#"{"generator":{"script":"x","node":"v"},"cases":[]}"#,
                "empty cases array",
            ),
        ];
        for (label, body, expected_reason) in bad_envelopes {
            let file = TempFile::write(label, body);
            let message = panic_message(|| {
                let _ = load_vector_cases(label, file.path());
            });
            assert!(
                message.contains(label) && message.contains(expected_reason),
                "{label}: expected path and {expected_reason:?}, got {message:?}"
            );
        }
    }

    #[test]
    fn compares_numbers_by_f64() {
        assert!(js_value_eq(&json!(1), &json!(1.0)));
        assert!(!js_value_eq(&json!(1), &json!(2)));
    }

    #[test]
    fn compares_objects_order_insensitive() {
        assert!(js_value_eq(
            &json!({"a": 1, "b": {"c": 2}}),
            &json!({"b": {"c": 2}, "a": 1})
        ));
        assert!(!js_value_eq(&json!({"a": 1}), &json!({"a": 1, "b": 2})));
        assert!(!js_value_eq(&json!({"a": 1}), &json!({"b": 1})));
    }

    #[test]
    fn compares_arrays_ordered() {
        assert!(js_value_eq(&json!([1, 2]), &json!([1, 2])));
        assert!(!js_value_eq(&json!([1, 2]), &json!([2, 1])));
    }
}
