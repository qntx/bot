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
pub(crate) fn redact_secret_values<I, S>(mut text: String, secrets: I) -> String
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
    for secret in secrets {
        let encoded = form_encode(&secret);
        text = text.replace(&secret, "<redacted>");
        if encoded != secret {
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
