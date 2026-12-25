//! `headers.ts`: header records and `providerHeadersToRecord`'s
//! case-insensitive merge with `null` suppression.

#[cfg(feature = "http")]
mod fetch;
#[cfg(feature = "http")]
pub(crate) use fetch::FetchHeaders;
use serde_json::{Map, Value};

/// `Record<string, string>` as upstream sees it (`Headers` already
/// folds case; lookup is case-insensitive).
#[derive(Clone, Debug, Default)]
pub struct HeaderRecord {
    /// `(display-name, value)` keyed by lowercase name.
    entries: Vec<(String, String)>,
}

impl HeaderRecord {
    /// `headers.get(name)` — case-insensitive.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&str> {
        let needle = name.to_lowercase();
        self.entries
            .iter()
            .find(|(k, _)| *k == needle)
            .map(|(_, v)| v.as_str())
    }

    /// `Object.entries` over a JSON `Record<string, string>`.
    #[must_use]
    pub fn from_record(record: &Map<String, Value>) -> Self {
        let mut entries = Vec::new();
        for (key, value) in record {
            if let Some(v) = value.as_str() {
                entries.push((key.clone(), v.to_owned()));
            }
        }
        Self { entries }
    }
}

/// Response header values grouped by lowercase name in `Headers.entries()`
/// order. Fetch sorts entries by name; repetition order inside one name is
/// wire order.
#[cfg(feature = "http")]
fn wire_header_values(
    headers: &reqwest::header::HeaderMap,
) -> std::collections::BTreeMap<String, Vec<String>> {
    let mut grouped: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for (name, value) in headers {
        let value = value
            .as_bytes()
            .iter()
            .map(|&byte| char::from(byte))
            .collect::<String>();
        grouped
            .entry(name.as_str().to_owned())
            .or_default()
            .push(value);
    }
    grouped
}

/// `headersToRecord(response.headers)` over a wire header map. Undici
/// comma-joins repeated ordinary fields before `entries()` iterates them,
/// while repeated `set-cookie` fields stay separate entries and the record
/// assignment keeps the last one.
#[cfg(feature = "http")]
pub(crate) fn headers_to_record(headers: &reqwest::header::HeaderMap) -> Map<String, Value> {
    let mut record = Map::new();
    for (name, values) in wire_header_values(headers) {
        if name == reqwest::header::SET_COOKIE.as_str() {
            if let Some(value) = values.last() {
                record.insert(name, Value::from(value.clone()));
            }
        } else {
            record.insert(name, Value::from(values.join(", ")));
        }
    }
    record
}

/// The `Headers.get(name)` view used by retry classification: every repeated
/// field comma-joins, including `set-cookie`.
#[cfg(feature = "http")]
pub(crate) fn header_record(headers: &reqwest::header::HeaderMap) -> HeaderRecord {
    let entries = wire_header_values(headers)
        .into_iter()
        .map(|(name, values)| (name, values.join(", ")))
        .collect();
    HeaderRecord { entries }
}

/// The fetch `Headers` value normalization: strip leading and trailing
/// HTTP whitespace (tab, line feed, carriage return and space), leaving
/// the interior untouched.
#[cfg(feature = "http")]
pub(crate) fn trim_http_whitespace(value: &str) -> &str {
    value.trim_matches(|ch| matches!(ch, '\t' | '\n' | '\r' | ' '))
}

/// `WebIDL`'s `ByteString` conversion error for header names and values. The
/// text carries only the index and code unit, never the offending value.
#[cfg(feature = "http")]
pub(crate) fn byte_string_error(value: &str) -> Option<String> {
    for (index, unit) in value.encode_utf16().enumerate() {
        if unit > 0xff {
            return Some(format!(
                "Cannot convert argument to a ByteString because the character at index {index} has a value of {unit} which is greater than 255."
            ));
        }
    }
    None
}

#[cfg(feature = "http")]
const fn is_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

/// Fetch `Headers` name validation (`Headers.set`/`Headers.delete`).
#[cfg(feature = "http")]
pub(crate) fn validate_header_name(operation: &str, name: &str) -> Result<(), String> {
    if name.is_empty() || !name.bytes().all(is_token_byte) {
        return Err(format!(
            "Headers.{operation}: \"{name}\" is an invalid header name."
        ));
    }
    Ok(())
}

/// Fetch `Headers` value normalization and validation. Control bytes use
/// redacted text because authorization and custom headers can carry
/// credentials.
#[cfg(feature = "http")]
pub(crate) fn normalized_header_value(operation: &str, value: &str) -> Result<String, String> {
    let normalized = trim_http_whitespace(value);
    if normalized
        .chars()
        .any(|character| matches!(character, '\0' | '\r' | '\n'))
    {
        return Err(format!("Headers.{operation}: invalid header value."));
    }
    Ok(normalized.to_owned())
}

/// `ProviderHeaders = Record<string, string | null>` — a `null` value
/// suppresses a provider default header of the same name.
pub type ProviderHeaders = Map<String, Value>;

/// `providerHeadersToRecord`: later sources override; a `null` removes
/// the name; the surviving entry keeps its last-written display case.
///
/// Iteration follows JavaScript object property order. `undefined` when
/// nothing is left.
#[must_use]
pub fn provider_headers_to_record(
    sources: &[Option<&ProviderHeaders>],
) -> Option<Map<String, Value>> {
    let mut merged: Vec<(String, (String, String))> = Vec::new();
    for source in sources.iter().copied().flatten() {
        for (name, value) in crate::json::js_entries(source) {
            let normalized = name.to_lowercase();
            merged.retain(|(k, _)| k != &normalized);
            if let Some(v) = value.as_str() {
                merged.push((normalized, (name.clone(), v.to_owned())));
            }
        }
    }
    if merged.is_empty() {
        return None;
    }
    let mut unordered = Map::new();
    for (_, (display, value)) in merged {
        unordered.insert(display, Value::String(value));
    }
    // `Object.fromEntries` exposes canonical array-index names in numeric
    // order before the remaining insertion-ordered names.
    let mut out = Map::new();
    for (name, value) in crate::json::js_entries(&unordered) {
        out.insert(name.clone(), value.clone());
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "http")]
    use reqwest::header::{HeaderMap, HeaderName, HeaderValue};

    use super::*;

    #[cfg(feature = "http")]
    #[test]
    fn wire_headers_match_fetch_entries_and_get() {
        let mut headers = HeaderMap::new();
        headers.append(
            HeaderName::from_static("zeta"),
            HeaderValue::from_static("1"),
        );
        headers.append(
            HeaderName::from_static("alpha"),
            HeaderValue::from_static("a"),
        );
        headers.append(
            HeaderName::from_static("alpha"),
            HeaderValue::from_static("b"),
        );
        headers.append(
            HeaderName::from_static("set-cookie"),
            HeaderValue::from_static("x=1"),
        );
        headers.append(
            HeaderName::from_static("set-cookie"),
            HeaderValue::from_static("y=2"),
        );
        headers.append(
            HeaderName::from_static("x-latin"),
            HeaderValue::from_bytes(b"caf\xe9").unwrap_or_else(|_| HeaderValue::from_static("")),
        );
        let record = headers_to_record(&headers);
        let keys = record.keys().map(String::as_str).collect::<Vec<_>>();
        assert_eq!(keys, ["alpha", "set-cookie", "x-latin", "zeta"]);
        assert_eq!(record.get("alpha").and_then(Value::as_str), Some("a, b"));
        assert_eq!(
            record.get("set-cookie").and_then(Value::as_str),
            Some("y=2")
        );
        assert_eq!(record.get("x-latin").and_then(Value::as_str), Some("café"));
        let get_view = header_record(&headers);
        assert_eq!(get_view.get("ALPHA"), Some("a, b"));
        assert_eq!(get_view.get("set-cookie"), Some("x=1, y=2"));
        assert_eq!(get_view.get("x-latin"), Some("café"));
    }

    #[test]
    fn provider_headers_expose_javascript_numeric_key_order() {
        let mut caller = Map::new();
        caller.insert(String::from("zeta"), Value::from("z"));
        caller.insert(String::from("2"), Value::from("two"));
        caller.insert(String::from("10"), Value::from("ten"));
        caller.insert(String::from("1"), Value::from("one"));
        let merged = provider_headers_to_record(&[Some(&caller)]).unwrap_or_default();
        let keys = merged.keys().map(String::as_str).collect::<Vec<_>>();
        assert_eq!(keys, ["1", "2", "10", "zeta"]);
    }
}
