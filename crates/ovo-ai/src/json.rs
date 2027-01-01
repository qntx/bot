//! ECMAScript-flavored JSON read and write.
//!
//! [`to_string`] and [`to_vec`] produce the same bytes as `JSON.stringify`
//! (compact form) of the same value: numbers follow ECMAScript
//! `Number::toString` (`1`, `0`, `12345678901234567000`), object keys that are
//! canonical array-index strings sort numerically before all other keys, and
//! escaping matches `serde_json`'s, which already equals `JSON.stringify` for
//! valid Unicode input.
//!
//! [`from_str`] accepts the same documents as `JSON.parse` with two
//! documented limits (class `input-limits`): numbers outside the `f64` range
//! and nesting deeper than `serde_json`'s 128-level cap are rejected. Lone
//! UTF-16 surrogate escapes (`\ud800` without a low partner, or a lone low
//! one) are replaced with `U+FFFD` on parse (class `lone-surrogates`); pi
//! strips them through `sanitizeSurrogates` before sending.

mod formatter;
pub mod repair;
pub mod streaming;
mod surrogates;

use std::borrow::Cow;
use std::io;
use std::rc::Rc;

use formatter::{JsFormatter, SharedBuffer};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Serializer;

/// Error from the underlying `serde_json` read or write.
#[derive(Debug, thiserror::Error)]
#[error(transparent)]
pub struct JsonError(serde_json::Error);

/// JavaScript truthiness of a JSON value.
#[must_use]
pub fn is_truthy(value: &serde_json::Value) -> bool {
    use serde_json::Value;
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|n| n != 0.0 && !n.is_nan()),
        Value::String(text) => !text.is_empty(),
        Value::Array(_) | Value::Object(_) => true,
    }
}

#[cfg(feature = "http")]
pub(crate) const PRIMITIVE_ERROR: &str = "Cannot convert object to primitive value";

/// JSON cannot supply a callable replacement for Object.prototype.toString.
/// Array.join implicitly converts every non-null element in turn.
#[cfg(feature = "http")]
pub(crate) fn try_js_string(value: &serde_json::Value) -> Result<String, &'static str> {
    fn throws(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Array(items) => items.iter().any(throws),
            serde_json::Value::Object(object) => object.contains_key("toString"),
            _ => false,
        }
    }
    if throws(value) {
        return Err(PRIMITIVE_ERROR);
    }
    Ok(js_string(value))
}

/// Render a JSON value like `String(value)` with the built-in object methods.
#[must_use]
pub fn js_string(value: &serde_json::Value) -> String {
    use serde_json::Value;
    match value {
        Value::String(text) => text.clone(),
        Value::Object(_) => String::from("[object Object]"),
        Value::Array(items) => items
            .iter()
            .map(|item| {
                if item.is_null() {
                    String::new()
                } else {
                    js_string(item)
                }
            })
            .collect::<Vec<_>>()
            .join(","),
        other => to_string(other).unwrap_or_default(),
    }
}

/// The entries of `map` in JavaScript property order (`Object.entries`,
/// `Object.values`): canonical array-index keys ascending, then the other
/// keys in insertion order.
#[must_use]
pub fn js_entries(
    map: &serde_json::Map<String, serde_json::Value>,
) -> Vec<(&String, &serde_json::Value)> {
    let mut indexed = Vec::new();
    let mut named = Vec::with_capacity(map.len());
    for (key, value) in map {
        if let Some(index) = array_index(key) {
            indexed.push((index, key, value));
        } else {
            named.push((key, value));
        }
    }
    if indexed.is_empty() {
        return named;
    }
    indexed.sort_unstable_by_key(|&(index, _, _)| index);
    let mut entries = Vec::with_capacity(map.len());
    entries.extend(indexed.into_iter().map(|(_, key, value)| (key, value)));
    entries.extend(named);
    entries
}

/// The numeric value of canonical array-index key bytes (`0` to `2^32 - 2`,
/// no leading zeros).
pub(crate) fn array_index_bytes(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() || bytes.len() > 10 || (bytes.len() > 1 && bytes.first() == Some(&b'0')) {
        return None;
    }
    let mut value = 0u64;
    for &byte in bytes {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value * 10 + u64::from(byte - b'0');
    }
    u32::try_from(value).ok().filter(|&index| index != u32::MAX)
}

/// The numeric value of a canonical array-index key (`0` to `2^32 - 2`, no
/// leading zeros).
pub(crate) fn array_index(key: &str) -> Option<u32> {
    array_index_bytes(key.as_bytes())
}

/// `JSON.stringify({ [name]: value, ...text })` for a non-index name. The
/// indexed properties come first, one per UTF-16 unit. Surrogate halves
/// cannot be Rust strings and must be escaped independently.
#[cfg(feature = "http")]
pub(crate) fn with_string_spread(
    name: &str,
    value: &str,
    text: &str,
) -> Result<Vec<u8>, JsonError> {
    use std::io::Write as _;

    let mut bytes = vec![b'{'];
    for (index, unit) in text.encode_utf16().enumerate() {
        write!(bytes, r#""{index}":"#).map_err(|e| JsonError(serde_json::Error::io(e)))?;
        if let Some(ch) = char::from_u32(u32::from(unit)) {
            ch.serialize(&mut Serializer::new(&mut bytes))
                .map_err(JsonError)?;
        } else {
            write!(bytes, r#""\u{unit:04x}""#).map_err(|e| JsonError(serde_json::Error::io(e)))?;
        }
        bytes.push(b',');
    }
    bytes.extend(to_vec(name)?);
    bytes.push(b':');
    bytes.extend(to_vec(value)?);
    bytes.push(b'}');
    Ok(bytes)
}

/// Serialize `value` into the exact bytes `JSON.stringify(value)` produces.
///
/// # Errors
/// Returns the `serde_json` error when serialization fails.
pub fn to_string<T: ?Sized + Serialize>(value: &T) -> Result<String, JsonError> {
    let bytes = to_vec(value)?;
    // serde_json only ever emits valid UTF-8.
    String::from_utf8(bytes).map_err(|error| {
        JsonError(serde_json::Error::io(io::Error::new(
            io::ErrorKind::InvalidData,
            error,
        )))
    })
}

/// Serialize `value` into the exact bytes `JSON.stringify(value)` produces.
///
/// # Errors
/// Returns the `serde_json` error when serialization fails.
pub fn to_vec<T: ?Sized + Serialize>(value: &T) -> Result<Vec<u8>, JsonError> {
    let (writer, buffer) = SharedBuffer::pair();
    {
        let formatter = JsFormatter::new(Rc::clone(&buffer));
        let mut serializer = Serializer::with_formatter(writer, formatter);
        value.serialize(&mut serializer).map_err(JsonError)?;
    }
    Ok(std::mem::take(&mut *buffer.borrow_mut()))
}

/// Serialize `value` into the exact bytes `JSON.stringify(value, null, 2)`
/// produces: two-space indentation, `[]`/`{}` for empty containers, the
/// same number formatting and array-index-key ordering as [`to_string`].
///
/// # Errors
/// Returns the `serde_json` error when serialization fails.
pub fn to_string_pretty<T: ?Sized + Serialize>(value: &T) -> Result<String, JsonError> {
    to_string_pretty_with_indent(value, "  ")
}

/// Serialize `value` into the exact bytes `JSON.stringify(value, null, indent)`
/// produces. As in JavaScript, a string indent is truncated to ten UTF-16
/// code units and an empty indent means compact output.
///
/// One exception: when the truncation cuts through a surrogate pair,
/// JavaScript keeps the lone high surrogate as the tenth code unit while
/// this helper drops the character, because a Rust string cannot hold a
/// lone surrogate.
///
/// # Errors
/// Returns the `serde_json` error when serialization fails.
pub fn to_string_pretty_with_indent<T: ?Sized + Serialize>(
    value: &T,
    indent: &str,
) -> Result<String, JsonError> {
    let bytes = to_vec_pretty_with_indent(value, indent)?;
    // serde_json only ever emits valid UTF-8.
    String::from_utf8(bytes).map_err(|error| {
        JsonError(serde_json::Error::io(io::Error::new(
            io::ErrorKind::InvalidData,
            error,
        )))
    })
}

fn to_vec_pretty_with_indent<T: ?Sized + Serialize>(
    value: &T,
    indent: &str,
) -> Result<Vec<u8>, JsonError> {
    // JSON.stringify truncates a string indent to ten UTF-16 code units,
    // and an empty indent means compact output.
    let mut width = 0usize;
    let mut cut = indent.len();
    for (offset, character) in indent.char_indices() {
        width += character.len_utf16();
        if width > 10 {
            cut = offset;
            break;
        }
    }
    let indent = indent.get(..cut).unwrap_or(indent);
    if indent.is_empty() {
        return to_vec(value);
    }
    let (writer, buffer) = SharedBuffer::pair();
    {
        let formatter = JsFormatter::pretty_with_indent(Rc::clone(&buffer), indent.as_bytes());
        let mut serializer = Serializer::with_formatter(writer, formatter);
        value.serialize(&mut serializer).map_err(JsonError)?;
    }
    Ok(std::mem::take(&mut *buffer.borrow_mut()))
}

/// Serialize a persisted JSON value compactly with JavaScript object-key
/// ordering and exact integer decimal values.
///
/// Unlike [`to_string`], this is not an ECMAScript wire writer: integers
/// outside the safe `f64` range round-trip unchanged. Use it only for
/// machine-owned persisted compact formats (such as JSONL records) whose
/// schema types integers.
///
/// # Errors
/// Returns the `serde_json` error when serialization fails.
pub fn to_string_exact<T: ?Sized + Serialize>(value: &T) -> Result<String, JsonError> {
    let (writer, buffer) = SharedBuffer::pair();
    {
        let formatter = JsFormatter::compact_exact(Rc::clone(&buffer));
        let mut serializer = Serializer::with_formatter(writer, formatter);
        value.serialize(&mut serializer).map_err(JsonError)?;
    }
    // serde_json only ever emits valid UTF-8.
    String::from_utf8(std::mem::take(&mut *buffer.borrow_mut())).map_err(|error| {
        JsonError(serde_json::Error::io(io::Error::new(
            io::ErrorKind::InvalidData,
            error,
        )))
    })
}

/// Serialize a persisted JSON value with two-space indentation, JavaScript
/// object-key ordering, and exact integer decimal values.
///
/// Unlike [`to_string_pretty`], this is not an ECMAScript wire writer:
/// integers outside the safe `f64` range round-trip unchanged. Use it only
/// for machine-owned persisted formats whose schema types integers.
///
/// # Errors
/// Returns the `serde_json` error when serialization fails.
pub fn to_string_pretty_exact<T: ?Sized + Serialize>(value: &T) -> Result<String, JsonError> {
    let (writer, buffer) = SharedBuffer::pair();
    {
        let formatter = JsFormatter::pretty_exact(Rc::clone(&buffer));
        let mut serializer = Serializer::with_formatter(writer, formatter);
        value.serialize(&mut serializer).map_err(JsonError)?;
    }
    // serde_json only ever emits valid UTF-8.
    String::from_utf8(std::mem::take(&mut *buffer.borrow_mut())).map_err(|error| {
        JsonError(serde_json::Error::io(io::Error::new(
            io::ErrorKind::InvalidData,
            error,
        )))
    })
}

/// Deserialize `text` the way `JSON.parse` would, minus the documented
/// `input-limits` cases.
///
/// # Errors
/// Returns the `serde_json` error when parsing fails. On the first failure
/// the text is scanned once for lone surrogate escapes; if any are repaired
/// with `\ufffd` the parse is retried once, otherwise the original error is
/// returned unchanged.
pub fn from_str<T: DeserializeOwned>(text: &str) -> Result<T, JsonError> {
    from_str_with_source(text).map(|(value, _)| value)
}

/// Keep the accepted source for consumers that need exact numeric tokens.
/// Surrogate repair changes string escapes, never number spellings.
pub(crate) fn from_str_with_source<T: DeserializeOwned>(
    text: &str,
) -> Result<(T, Cow<'_, str>), JsonError> {
    match serde_json::from_str(text) {
        Ok(value) => Ok((value, Cow::Borrowed(text))),
        Err(error) => {
            let repaired = surrogates::repair_lone_surrogates(text).ok_or(JsonError(error))?;
            let value = serde_json::from_str(&repaired).map_err(JsonError)?;
            Ok((value, Cow::Owned(repaired)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_canonical_array_indices() {
        let indices: Vec<Option<u32>> = ["b", "10", "0", "02", "4294967294", "4294967295", "-1"]
            .iter()
            .map(|key| array_index(key))
            .collect();
        assert_eq!(
            indices,
            [
                None,
                Some(10),
                Some(0),
                None,
                Some(4_294_967_294),
                None,
                None
            ]
            .to_vec()
        );
    }

    #[test]
    fn js_entries_put_array_indices_first() {
        let map: serde_json::Map<String, serde_json::Value> = ["b", "10", "a", "02", "2"]
            .iter()
            .map(|key| ((*key).to_owned(), (*key).into()))
            .collect();
        let keys: Vec<&str> = js_entries(&map)
            .into_iter()
            .map(|(key, _)| key.as_str())
            .collect();
        assert_eq!(keys, ["2", "10", "b", "a", "02"], "Object.keys order");
    }

    #[test]
    fn js_string_matches_javascript_coercion() {
        assert_eq!(
            js_string(&serde_json::json!([null, {}, [1]])),
            ",[object Object],1"
        );
        assert_eq!(js_string(&serde_json::json!(null)), "null");
        assert_eq!(js_string(&serde_json::json!(true)), "true");
        assert_eq!(js_string(&serde_json::json!(1.0)), "1");
        assert_eq!(js_string(&serde_json::json!("hi")), "hi");
    }

    #[test]
    fn to_string_exact_preserves_u64_max_and_float_integers() {
        let mut map = serde_json::Map::new();
        map.insert("b".to_owned(), serde_json::json!(100.0));
        map.insert("2".to_owned(), serde_json::json!(u64::MAX));
        map.insert("1".to_owned(), serde_json::json!(i64::MIN));
        let text = to_string_exact(&map).expect("exact json");
        assert_eq!(
            text,
            format!(r#"{{"1":{},"2":{},"b":100}}"#, i64::MIN, u64::MAX)
        );
    }
}
