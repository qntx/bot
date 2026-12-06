//! Shared frozen-vector replay support.

use serde_json::Value;

pub(crate) use ovo_testkit::support::{js_value_eq, vector_cases};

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
    let text = ovo_ai::json::to_string(value).unwrap_or_default();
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
