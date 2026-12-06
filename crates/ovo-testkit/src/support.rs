//! Shared helpers for integration tests: parity vector loaders.

/// Load one vector file as parsed JSON. `path` is a repo-relative
/// literal (`vectors/ai/sse.json`); the file must carry the `generator`
/// header every generator writes.
///
/// # Panics
///
/// The file is missing, invalid JSON, or lacks the generator header.
#[must_use]
pub fn vector(path: &str) -> serde_json::Value {
    let full = format!("{}/../../{}", env!("CARGO_MANIFEST_DIR"), path);
    let text = std::fs::read_to_string(&full).unwrap_or_else(|e| panic!("{path}: {e}"));
    let value: serde_json::Value =
        ovo_ai::json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}"));
    let generator = value.get("generator");
    assert!(
        generator.is_some_and(|g| g.get("script").is_some() && g.get("node").is_some()),
        "{path}: missing the generator header"
    );
    value
}

/// The `cases` array of a vector file.
///
/// # Panics
///
/// The file is missing or has no `cases` array.
#[must_use]
pub fn vector_cases(path: &str) -> Vec<serde_json::Value> {
    vector(path)
        .get("cases")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("{path}: no cases array"))
        .clone()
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
