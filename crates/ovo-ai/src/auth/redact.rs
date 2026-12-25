//! Secret-redaction helpers for provider-controlled error text.
//!
//! Server errors are untrusted input: a provider or intermediary can echo
//! request credentials verbatim or in the transport encodings the request
//! used. These helpers remove the canonical raw, form and JSON-string
//! renderings before error text is stored or surfaced.

#[cfg(feature = "http")]
use serde_json::Value;

/// One uppercase hex digit of a nibble (0–15).
fn hex_digit(nibble: u8) -> char {
    if nibble < 10 {
        char::from(b'0' + nibble)
    } else {
        char::from(b'A' + nibble - 10)
    }
}

/// `URLSearchParams` percent-encoding: `*` unescaped, space as `+`, every
/// other byte outside the unreserved range as uppercase `%XX`.
pub(crate) fn form_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'*' | b'-' | b'.' | b'_' => {
                out.push(char::from(byte));
            }
            b' ' => out.push('+'),
            _ => {
                out.push('%');
                out.push(hex_digit(byte >> 4));
                out.push(hex_digit(byte & 0xF));
            }
        }
    }
    out
}

/// Replace exact, form-encoded and JSON-string-encoded occurrences of
/// secret values in text that came from a server or transport. Longest
/// values first so overlapping credentials cannot partially survive.
#[cfg(feature = "http")]
pub(crate) fn redact_secret_values<I, S>(text: String, secrets: I) -> String
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let secrets = canonical_secret_values(secrets);
    redact_with_canonical_secrets(text, &secrets)
}

#[cfg(feature = "http")]
fn canonical_secret_values<I, S>(secrets: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut secrets: Vec<String> = secrets
        .into_iter()
        .map(|secret| secret.as_ref().to_owned())
        .filter(|secret| !secret.is_empty())
        .collect();
    secrets.sort();
    secrets.dedup();
    secrets.sort_by_key(String::len);
    secrets.reverse();
    secrets
}

#[cfg(feature = "http")]
fn redact_with_canonical_secrets(mut text: String, secrets: &[String]) -> String {
    for secret in secrets {
        let encoded = form_encode(secret);
        text = text.replace(secret, "<redacted>");
        if encoded != *secret {
            text = text.replace(&encoded, "<redacted>");
        }
        if let Ok(json) = crate::json::to_string(&Value::String(secret.clone()))
            && json.len() >= 2
        {
            let json_encoded = &json[1..json.len() - 1];
            if json_encoded != secret {
                text = text.replace(json_encoded, "<redacted>");
            }
        }
    }
    text
}

/// Push the raw and transport-normalized forms of a credential header
/// value. Fetch's `Headers` normalization strips edge HTTP whitespace, so a
/// server can echo either the source credential or the parsed token.
#[cfg(feature = "http")]
fn push_header_value_variants(value: &str, secrets: &mut Vec<String>) {
    for candidate in [value, crate::http::headers::trim_http_whitespace(value)] {
        secrets.push(candidate.to_owned());
        if let Some(prefix) = candidate.get(.."Bearer ".len())
            && prefix.eq_ignore_ascii_case("Bearer ")
            && candidate.len() > "Bearer ".len()
        {
            let token = &candidate["Bearer ".len()..];
            secrets.push(token.to_owned());
            secrets.push(crate::http::headers::trim_http_whitespace(token).to_owned());
        }
    }
}

/// Redact credential-bearing key and bearer headers from provider-controlled
/// error text. The full `Authorization` value, its bearer token, and every
/// named API-key header are secrets; custom endpoints can echo any of them.
#[cfg(feature = "http")]
pub(crate) fn redact_key_and_bearer_header_values(
    error: &str,
    headers: &serde_json::Map<String, Value>,
    key_header_names: &[&str],
) -> String {
    let secrets = key_and_bearer_header_secrets(headers, key_header_names);
    redact_secret_values(error.to_owned(), secrets.iter().map(String::as_str))
}

#[cfg(feature = "http")]
fn key_and_bearer_header_secrets(
    headers: &serde_json::Map<String, Value>,
    key_header_names: &[&str],
) -> Vec<String> {
    let mut secrets = Vec::new();
    for (name, value) in headers {
        let Some(value) = value.as_str().filter(|value| !value.is_empty()) else {
            continue;
        };
        if key_header_names
            .iter()
            .any(|key_name| name.eq_ignore_ascii_case(key_name))
            || name.eq_ignore_ascii_case("authorization")
        {
            push_header_value_variants(value, &mut secrets);
        }
    }
    secrets
}

/// Redact the common `api-key`/`x-api-key` headers and bearer credentials
/// from provider-controlled error text.
#[cfg(feature = "http")]
pub(crate) fn redact_api_key_and_bearer_header_values(
    error: &str,
    headers: &serde_json::Map<String, Value>,
) -> String {
    redact_key_and_bearer_header_values(error, headers, &["api-key", "x-api-key"])
}

/// Apply the same credential redaction to every string inside decoded
/// provider JSON. Structured values are decoded after raw-body redaction,
/// so escaped renderings can otherwise reconstitute a secret.
#[cfg(feature = "http")]
fn redact_json_values(value: &mut Value, secrets: &[String]) {
    match value {
        Value::String(text) => {
            *text = redact_with_canonical_secrets(std::mem::take(text), secrets);
        }
        Value::Array(values) => {
            for item in values {
                redact_json_values(item, secrets);
            }
        }
        Value::Object(values) => {
            redact_json_object(values, secrets);
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// Redact every string and key directly inside a decoded provider JSON
/// object, recursively.
#[cfg(feature = "http")]
pub(crate) fn redact_api_key_and_bearer_json_object(
    values: &mut serde_json::Map<String, Value>,
    headers: &serde_json::Map<String, Value>,
) {
    let secrets = canonical_secret_values(
        key_and_bearer_header_secrets(headers, &["api-key", "x-api-key"])
            .iter()
            .map(String::as_str),
    );
    redact_json_object(values, &secrets);
}

#[cfg(feature = "http")]
fn redact_json_object(values: &mut serde_json::Map<String, Value>, secrets: &[String]) {
    let entries = std::mem::take(values);
    for (key, mut item) in entries {
        redact_json_values(&mut item, secrets);
        let key = redact_with_canonical_secrets(key, secrets);
        values.insert(key, item);
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "http")]
    use super::*;

    #[cfg(feature = "http")]
    #[test]
    fn redacts_raw_form_and_json_renderings() {
        let secret = "line one\nline%two";
        let json = crate::json::to_string(&Value::String(secret.to_owned()))
            .unwrap_or_else(|_| String::new());
        let json_encoded = &json[1..json.len() - 1];
        let text = format!("{secret}|{}|{json_encoded}", form_encode(secret));
        assert_eq!(
            redact_secret_values(text, [secret]),
            "<redacted>|<redacted>|<redacted>"
        );
    }
}
