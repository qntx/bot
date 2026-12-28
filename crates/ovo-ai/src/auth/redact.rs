//! Validate effective HTTP credentials and decide disclosure before rendering.

/// One uppercase hex digit of a nibble (0–15).
fn hex_digit(nibble: u8) -> char {
    if nibble < 10 {
        char::from(b'0' + nibble)
    } else {
        char::from(b'A' + nibble - 10)
    }
}

/// `URLSearchParams` percent-encoding, also used without the HTTP feature.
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
                out.push(hex_digit(byte & 15));
            }
        }
    }
    out
}

#[cfg(feature = "http")]
use secrecy::{ExposeSecret, SecretString};
#[cfg(feature = "http")]
use serde_json::Value;

#[cfg(feature = "runtime")]
use crate::http::headers::ProviderHeaders;

#[cfg(feature = "runtime")]
#[derive(Debug, thiserror::Error)]
#[error(
    "invalid request header value: credentials require visible ASCII without double quotes or backslashes"
)]
pub(crate) struct InvalidCredential;

#[cfg(feature = "runtime")]
impl From<InvalidCredential> for String {
    fn from(error: InvalidCredential) -> Self {
        error.to_string()
    }
}

/// A token, never the authorization scheme. Its JSON, Debug and literal
/// spellings agree, so no encoding probes are needed at publication.
#[cfg(feature = "runtime")]
struct Credential<'a>(&'a str);

#[cfg(feature = "runtime")]
impl<'a> TryFrom<&'a [u8]> for Credential<'a> {
    type Error = InvalidCredential;

    fn try_from(bytes: &'a [u8]) -> Result<Self, Self::Error> {
        let token = std::str::from_utf8(bytes)
            .map_err(|_| InvalidCredential)?
            .trim();
        if token.is_empty()
            || !token
                .bytes()
                .all(|b| b.is_ascii_graphic() && !matches!(b, b'"' | b'\\'))
        {
            return Err(InvalidCredential);
        }
        Ok(Self(token))
    }
}

#[cfg(feature = "runtime")]
pub(crate) fn credential_header(name: &str) -> bool {
    [
        "authorization",
        "api-key",
        "x-api-key",
        "x-goog-api-key",
        "cf-aig-authorization",
    ]
    .iter()
    .any(|key| name.eq_ignore_ascii_case(key))
}

#[cfg(feature = "runtime")]
fn split_bearer(value: &str) -> (&str, &str) {
    let value = value.trim_start();
    match value.split_at_checked(7) {
        Some((scheme, token)) if scheme.eq_ignore_ascii_case("Bearer ") => (scheme, token),
        _ => ("", value),
    }
}

/// Return a replacement only if trimming changes the transmitted value.
#[cfg(feature = "runtime")]
pub(crate) fn checked_value(name: &str, bytes: &[u8]) -> Result<Option<String>, InvalidCredential> {
    if !credential_header(name) {
        return Ok(None);
    }
    let (scheme, token) = split_bearer(std::str::from_utf8(bytes).map_err(|_| InvalidCredential)?);
    let key = Credential::try_from(token.as_bytes())?;
    if scheme.len() + key.0.len() == bytes.len() {
        return Ok(None);
    }
    Ok(Some(format!("{scheme}{}", key.0)))
}

/// Validate only the values left after case-insensitive overrides and deletion.
#[cfg(feature = "runtime")]
pub(crate) fn checked_headers(
    mut headers: ProviderHeaders,
) -> Result<ProviderHeaders, InvalidCredential> {
    for (name, value) in &mut headers {
        if let Some(text) = value.as_str()
            && let Some(key) = checked_value(name, text.as_bytes())?
        {
            *value = key.into();
        }
    }
    Ok(headers)
}

#[cfg(feature = "http")]
#[derive(Debug, Default)]
pub(crate) struct CredentialRedactor(Vec<SecretString>);

#[cfg(feature = "http")]
impl CredentialRedactor {
    pub(crate) const EMPTY: Self = Self(Vec::new());

    pub(crate) fn from_headers<'a>(headers: impl IntoIterator<Item = (&'a str, &'a str)>) -> Self {
        let mut snapshot = Self::default();
        for (name, text) in headers {
            let (_, token) = split_bearer(text);
            if credential_header(name) && token.len() >= 8 {
                snapshot.add(token);
            }
        }
        snapshot
    }

    fn add(&mut self, token: &str) {
        for form in [token.to_owned(), form_encode(token)] {
            if !form.is_empty() && !self.0.iter().any(|v| v.expose_secret() == form) {
                self.0.push(form.into());
            }
        }
    }

    /// All fields in one publication share a disclosure decision. Pass decoded
    /// scalars without their protocol labels; keys inside `details` are data.
    pub(crate) fn publish<const N: usize>(
        &self,
        fields: [&str; N],
        mut details: Value,
    ) -> ([Published<String>; N], Published<Value>) {
        let matches = |s: &str| self.0.iter().any(|key| s.contains(key.expose_secret()));
        let mut pending = Vec::new();
        if !details.is_null() {
            pending.push(&details);
        }
        let mut echo = fields.into_iter().any(matches);
        while !echo && let Some(value) = pending.pop() {
            match value {
                Value::String(text) => echo = matches(text),
                Value::Array(items) => pending.extend(items),
                Value::Object(map) => {
                    echo = map.keys().any(|key| matches(key));
                    pending.extend(map.values());
                }
                _ => {}
            }
        }
        if echo {
            return (fields.map(|_| Published(None)), Published(None));
        }
        limit_json(&mut details);
        let fields = fields.map(|s| {
            let mut text = s.to_owned();
            limit_depth(&mut text);
            Published(Some(text))
        });
        (fields, Published(Some(details)))
    }
}

/// Only the gate can construct publishable provider data. An absent value
/// means the whole failure was withheld, not a missing wire field.
#[cfg(feature = "http")]
#[derive(Clone, Debug)]
pub(crate) struct Published<T>(Option<T>);

#[cfg(feature = "http")]
impl<T> Published<T> {
    pub(crate) fn into_inner(self) -> Option<T> {
        self.0
    }
    pub(crate) fn map<U>(self, format: impl FnOnce(T) -> U) -> Published<U> {
        Published(self.0.map(format))
    }
    pub(crate) fn render(self, format: impl FnOnce(T) -> String) -> String {
        self.0.map_or_else(|| "<redacted>".into(), format)
    }
}

#[cfg(feature = "http")]
impl Published<Value> {
    /// A decoder can quote arbitrary inputs in its error. Its preformatted
    /// message is usable only if every quoted input survived unchanged.
    pub(crate) fn quoted(self, source: &Value, message: String) -> String {
        match self.0 {
            Some(value) if &value == source => message,
            _ => "<redacted>".into(),
        }
    }
}

#[cfg(feature = "http")]
impl Published<String> {
    pub(crate) fn text(self) -> String {
        self.render(std::convert::identity)
    }
}

/// #256 limits nesting independently of credentials. No intermediate
/// spelling participates in matching.
#[cfg(feature = "http")]
fn exceeds_depth(text: &str) -> bool {
    let mut current = std::borrow::Cow::Borrowed(text);
    for _ in 0..=8 {
        if !current.contains('\\') {
            return false;
        }
        let mut rest = current.as_ref();
        let mut next = String::with_capacity(rest.len());
        while let Some((prefix, suffix)) = rest.split_once('\\') {
            next.push_str(prefix);
            rest = suffix;
            match suffix.split_at_checked(1) {
                Some(("u", tail))
                    if let Some((digits, after)) = tail.split_at_checked(4)
                        && digits.bytes().all(|b| b.is_ascii_hexdigit())
                        && let Ok(unit) = u32::from_str_radix(digits, 16) =>
                {
                    next.push(char::from_u32(unit).unwrap_or(char::REPLACEMENT_CHARACTER));
                    rest = after;
                }
                Some(("\\", tail)) => {
                    next.push('\\');
                    rest = tail;
                }
                Some(("\"" | "/" | "n" | "t" | "r" | "f" | "b", tail)) => {
                    next.push(' ');
                    rest = tail;
                }
                _ => next.push('\\'),
            }
        }
        next.push_str(rest);
        if next == current {
            return false;
        }
        current = next.into();
    }
    true
}

#[cfg(feature = "http")]
fn limit_depth(text: &mut String) {
    if exceeds_depth(text) {
        *text = "<redacted>".into();
    }
}

#[cfg(feature = "http")]
fn limit_json(value: &mut Value) {
    match value {
        Value::String(s) => limit_depth(s),
        Value::Array(items) => items.iter_mut().for_each(limit_json),
        Value::Object(entries) => {
            for (mut key, mut item) in std::mem::take(entries) {
                limit_depth(&mut key);
                limit_json(&mut item);
                entries.insert(key, item);
            }
        }
        _ => {}
    }
}

/// GCP exchanges grants rather than chat headers. Their secrets are not
/// local-server placeholders, regardless of length.
#[cfg(feature = "http")]
pub(crate) fn redact_secret_values<'a>(
    text: &str,
    secrets: impl IntoIterator<Item = &'a str>,
) -> String {
    let mut snapshot = CredentialRedactor::default();
    for secret in secrets {
        snapshot.add(secret);
    }
    let ([safe], _) = snapshot.publish([text], Value::Null);
    safe.text()
}

#[cfg(test)]
#[cfg(feature = "runtime")]
mod tests {
    use proptest::prelude::*;

    use super::Credential;

    fn check(bytes: &[u8]) {
        let expected = std::str::from_utf8(bytes).ok().map(str::trim).filter(|s| {
            !s.is_empty()
                && s.chars()
                    .all(|c| ('!'..='~').contains(&c) && c != '"' && c != '\\')
        });
        assert_eq!(
            Credential::try_from(bytes).ok().map(|c| c.0),
            expected,
            "credential grammar"
        );
    }

    #[test]
    fn every_credential_byte() {
        for byte in 0..=255 {
            check(&[byte]);
            check(&[b'a', byte, b'b']);
            check(&[byte, b'a', byte]);
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig { rng_seed: proptest::test_runner::RngSeed::Fixed(355), ..ProptestConfig::default() })]
        #[test]
        fn credential_byte_strings(bytes in prop_oneof![
            prop::collection::vec(any::<u8>(), 0..256),
            prop::collection::vec(0x21u8..=0x7e, 1..128),
            r"[ \t\r\n]{0,3}[!#-\[\]-~]{1,64}[ \t\r\n]{0,3}".prop_map(String::into_bytes),
        ]) { check(&bytes); }
    }
}
