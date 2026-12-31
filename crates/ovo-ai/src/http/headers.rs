// Ported from earendil-works/pi packages/ai/src/utils/headers.ts (MIT).
//! `headers.ts`: header records and `providerHeadersToRecord`'s
//! case-insensitive merge with `null` suppression.

#[cfg(feature = "http")]
mod fetch;
#[cfg(feature = "http")]
pub(crate) use fetch::FetchHeaders;
use serde_json::{Map, Value};

/// Fetch's HTTP/1 status text preserves one Unicode character per byte.
#[cfg(feature = "http")]
pub(crate) fn response_status_text(response: &reqwest::Response) -> String {
    response
        .extensions()
        .get::<hyper::ext::ReasonPhrase>()
        .map(|phrase| phrase.as_bytes().iter().copied().map(char::from).collect())
        .or_else(|| response.status().canonical_reason().map(str::to_owned))
        .unwrap_or_default()
}

/// Fetch's byte-string response projection, before adapter-specific masking.
#[cfg(feature = "http")]
pub(crate) fn fetch_metadata(response: &reqwest::Response) -> crate::options::ResponseMetadata {
    let headers = response.headers();
    let mut metadata = crate::options::ResponseMetadata {
        status: response.status().as_u16(),
        ..crate::options::ResponseMetadata::default()
    };
    for name in headers.keys() {
        let mut value = String::new();
        for (index, part) in headers.get_all(name).iter().enumerate() {
            // Headers.entries exposes Set-Cookie separately; the last record wins.
            if name == reqwest::header::SET_COOKIE {
                value.clear();
            } else if index != 0 {
                value.push_str(", ");
            }
            value.extend(part.as_bytes().iter().copied().map(char::from));
        }
        metadata
            .headers
            .insert(name.as_str().into(), Value::String(value));
    }
    metadata
}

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
        self.entries
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// `headers.entries()` in order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v.as_str()))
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

    /// `(name, value)` pairs in order, keeping the original casing.
    #[cfg(feature = "http")]
    #[must_use]
    pub(crate) fn from_pairs<'a>(pairs: impl IntoIterator<Item = (&'a str, &'a str)>) -> Self {
        Self {
            entries: pairs
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v.to_owned()))
                .collect(),
        }
    }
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

/// Fetch `Headers` validation. A malformed name can contain a whole credential.
#[cfg(feature = "http")]
pub(crate) fn validate_header_name(operation: &str, name: &str) -> Result<(), String> {
    if name.is_empty() || !name.bytes().all(is_token_byte) {
        return Err(format!("Headers.{operation}: invalid header name."));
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
/// `undefined` when nothing is left.
#[must_use]
pub fn provider_headers_to_record(
    sources: &[Option<&ProviderHeaders>],
) -> Option<Map<String, Value>> {
    let mut merged: Vec<(String, (String, String))> = Vec::new();
    for source in sources.iter().copied().flatten() {
        for (name, value) in source {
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
    let mut out = Map::new();
    for (_, (display, value)) in merged {
        out.insert(display, Value::String(value));
    }
    Some(out)
}
