//! Shared frozen-vector replay support.

use serde_json::Value;

pub(crate) fn vector(path: &str) -> Value {
    let full = format!("{}/../../{}", env!("CARGO_MANIFEST_DIR"), path);
    let text = std::fs::read_to_string(&full).unwrap_or_else(|error| panic!("{path}: {error}"));
    let value: Value =
        ovo_ai::json::from_str(&text).unwrap_or_else(|error| panic!("{path}: {error}"));
    assert!(
        value.get("generator").is_some_and(
            |generator| generator.get("script").is_some() && generator.get("node").is_some()
        ),
        "{path}: missing the generator header"
    );
    value
}

pub(crate) fn vector_cases(path: &str) -> Vec<Value> {
    vector(path)
        .get("cases")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{path}: no cases array"))
        .clone()
}

pub(crate) fn js_value_eq(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, value)| b.get(key).is_some_and(|other| js_value_eq(value, other)))
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| js_value_eq(a, b))
        }
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        _ => left == right,
    }
}

/// First difference between two JSON values, for failure messages.
pub(crate) fn first_diff(left: &Value, right: &Value, path: &str) -> Option<String> {
    match (left, right) {
        (Value::Object(a), Value::Object(b)) => {
            if a.len() != b.len() {
                return Some(format!(
                    "{path}: object keys actual {:?} expected {:?}",
                    a.keys().collect::<Vec<_>>(),
                    b.keys().collect::<Vec<_>>()
                ));
            }
            for (key, value) in a {
                if let Some(other) = b.get(key) {
                    if let Some(diff) = first_diff(value, other, &format!("{path}.{key}")) {
                        return Some(diff);
                    }
                } else {
                    return Some(format!("{path}.{key}: missing in expected"));
                }
            }
            None
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return Some(format!(
                    "{path}: array length actual {} expected {}\nactual {}\nexpected {}",
                    a.len(),
                    b.len(),
                    short(a),
                    short(b)
                ));
            }
            for (index, (value, other)) in a.iter().zip(b).enumerate() {
                if let Some(diff) = first_diff(value, other, &format!("{path}[{index}]")) {
                    return Some(diff);
                }
            }
            None
        }
        (Value::Number(a), Value::Number(b)) if a.as_f64() == b.as_f64() => None,
        _ if left == right => None,
        _ => Some(format!(
            "{path}: actual {} expected {}",
            short(left),
            short(right)
        )),
    }
}

fn short(value: &impl serde::Serialize) -> String {
    let text = serde_json::to_string(value).unwrap_or_default();
    if text.len() > 2000 {
        format!("{}...", &text[..2000])
    } else {
        text
    }
}

/// `root` as it appears inside an encoded session directory name.
pub(crate) fn encoded_root(root: &str) -> String {
    let without_lead = root.strip_prefix(['/', '\\']).unwrap_or(root);
    without_lead.replace(['/', '\\', ':'], "-")
}

/// Replace `$ROOT` and `$ENCODED_ROOT` in every string of an expected value.
pub(crate) fn substitute(value: &Value, root: &str, encoded: &str) -> Value {
    match value {
        Value::String(text) => Value::String(
            text.replace("$ENCODED_ROOT", encoded)
                .replace("$ROOT", root),
        ),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| substitute(item, root, encoded))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, child)| (key.clone(), substitute(child, root, encoded)))
                .collect(),
        ),
        _ => value.clone(),
    }
}
