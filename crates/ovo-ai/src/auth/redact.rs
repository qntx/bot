//! Secret-redaction helpers for provider-controlled error text.
//!
//! Server errors are untrusted input: a provider or intermediary can echo
//! request credentials verbatim or in the transport encodings the request
//! used. These helpers remove the canonical raw, form and JSON-string
//! renderings before error text is stored or surfaced.

#[cfg(feature = "http")]
use secrecy::{ExposeSecret, SecretString};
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
pub(crate) fn form_encode(input: impl AsRef<[u8]>) -> String {
    let input = input.as_ref();
    let mut out = String::with_capacity(input.len());
    for &byte in input {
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

/// GCP supplies credential values directly rather than as request headers.
#[cfg(feature = "http")]
pub(crate) fn redact_secret_values<I, S>(text: impl AsRef<str>, secrets: I) -> String
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut forms = Vec::new();
    for secret in secrets {
        add_forms(&mut forms, secret.as_ref().as_bytes());
    }
    let mut output = text.as_ref().to_owned();
    CredentialRedactor::new(forms).redact_field(&mut output);
    output
}

/// Only the credential spellings of the current outgoing request survive.
#[cfg(feature = "http")]
#[derive(Debug)]
pub(crate) struct CredentialRedactor {
    // A request with no credentials still enforces the escape-depth limit.
    forms: Option<Vec<SecretString>>,
}

#[cfg(feature = "http")]
impl From<&crate::http::headers::ProviderHeaders> for CredentialRedactor {
    fn from(headers: &crate::http::headers::ProviderHeaders) -> Self {
        Self::from_headers(
            headers
                .iter()
                .filter_map(|(name, value)| Some((name.as_str(), value.as_str()?.as_bytes()))),
        )
    }
}

#[cfg(feature = "http")]
impl CredentialRedactor {
    pub(crate) const fn unconfigured() -> Self {
        Self { forms: None }
    }

    pub(crate) const fn is_configured(&self) -> bool {
        self.forms.is_some()
    }

    pub(crate) fn from_headers<'a>(headers: impl IntoIterator<Item = (&'a str, &'a [u8])>) -> Self {
        Self::snapshot(headers, add_forms)
    }

    pub(crate) fn from_byte_strings(headers: &[(&str, Vec<u8>)]) -> Self {
        let wire = headers
            .iter()
            .map(|(name, bytes)| (*name, bytes.as_slice()));
        Self::snapshot(wire, |forms, bytes| {
            let original: String = bytes.iter().copied().map(char::from).collect();
            add_forms(forms, original.as_bytes());
            add_forms(forms, bytes);
            // ByteString has one byte per character, including non-UTF-8
            // whitespace. Trim before lossy decoding can destroy that boundary.
            let visible = |&byte: &u8| !crate::text::is_js_whitespace(char::from(byte));
            if let (Some(start), Some(end)) = (
                bytes.iter().position(visible),
                bytes.iter().rposition(visible),
            ) && let Some(trimmed) = bytes.get(start..=end).filter(|s| *s != bytes)
            {
                add_forms(forms, trimmed);
            }
        })
    }

    fn snapshot<'a>(
        headers: impl IntoIterator<Item = (&'a str, &'a [u8])>,
        add: fn(&mut Vec<String>, &[u8]),
    ) -> Self {
        const NAMES: [&str; 5] = [
            "authorization",
            "api-key",
            "x-api-key",
            "x-goog-api-key",
            "cf-aig-authorization",
        ];
        let mut forms = Vec::new();
        for (name, bytes) in headers {
            if !NAMES.iter().any(|key| name.eq_ignore_ascii_case(key)) {
                continue;
            }
            add(&mut forms, bytes);
            if let Some((scheme, token)) = bytes.trim_ascii().split_at_checked(7)
                && scheme.eq_ignore_ascii_case(b"Bearer ")
            {
                add(&mut forms, token);
            }
        }
        Self::new(forms)
    }

    fn new(mut forms: Vec<String>) -> Self {
        forms.sort_unstable_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        forms.dedup();
        Self {
            forms: Some(forms.into_iter().map(SecretString::from).collect()),
        }
    }

    fn matches(&self, text: &str) -> bool {
        let forms = self.forms.as_deref().unwrap_or_default();
        let contains = |s: &str| forms.iter().any(|form| s.contains(form.expose_secret()));
        if forms.is_empty() {
            return false;
        }
        let rendered = |quoted: &str| quoted_payload(quoted).is_none_or(contains);
        contains(text)
            || crate::json::to_string(text).map_or(true, |json| rendered(&json))
            || rendered(&format!("{text:?}"))
    }

    /// Inspect the intact field and bounded escape layers. Only a real echo
    /// suppresses the rest of an event; the depth limit applies per string.
    pub(crate) fn record(&self, text: &str) -> Record {
        let mut probe = std::borrow::Cow::Borrowed(text);
        for depth in 0..=8 {
            if self.matches(&probe) {
                return Record::Echo;
            }
            if !probe.contains('\\') {
                break;
            }
            let next = unescape_json_level(&probe);
            if next == probe {
                break;
            }
            if depth == 8 {
                return Record::Deep;
            }
            probe = next.into();
        }
        Record::Clean
    }

    pub(crate) fn redact_field(&self, text: &mut String) -> bool {
        let record = self.record(text);
        if record != Record::Clean {
            *text = "<redacted>".into();
        }
        record == Record::Echo
    }

    pub(crate) fn exposed(&self, text: &str) -> bool {
        self.record(text) == Record::Echo
    }

    /// An echo discards the entire event. Only over-deep strings can be
    /// withheld individually in a clean display copy.
    pub(crate) fn check_json(&self, value: &mut Value) -> bool {
        match value {
            Value::String(text) => self.redact_field(text),
            Value::Array(items) => items.iter_mut().any(|v| self.check_json(v)),
            Value::Object(entries) => {
                std::mem::take(entries)
                    .into_iter()
                    .any(|(mut key, mut entry)| {
                        let echo = self.redact_field(&mut key) || self.check_json(&mut entry);
                        entries.insert(key, entry);
                        echo
                    })
            }
            _ => false,
        }
    }
}

#[cfg(feature = "http")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Record {
    Clean,
    Deep,
    Echo,
}

#[cfg(feature = "http")]
impl Record {
    pub(crate) fn text(self, value: impl Into<String>) -> String {
        if self == Self::Echo {
            "<redacted>".into()
        } else {
            value.into()
        }
    }
}

#[cfg(feature = "http")]
fn add_forms(forms: &mut Vec<String>, bytes: &[u8]) {
    // ByteString need not be UTF-8. Encode the wire bytes before lossy decoding.
    for value in [bytes, bytes.trim_ascii()] {
        if !value.is_empty() {
            forms.push(form_encode(value));
        }
    }
    let raw = String::from_utf8_lossy(bytes);
    for text in [raw.as_ref(), crate::text::js_trim(&raw)] {
        if text.is_empty() {
            continue;
        }
        forms.push(text.to_owned());
        forms.push(form_encode(text));
        if let Ok(json) = crate::json::to_string(text)
            && let Some(escaped) = quoted_payload(&json)
        {
            forms.push(escaped.to_owned());
        }
    }
}

#[cfg(feature = "http")]
fn quoted_payload(quoted: &str) -> Option<&str> {
    quoted.strip_prefix('"')?.strip_suffix('"')
}

/// Undo one level of JSON string escapes over the whole text, wherever they
/// stand: `\uXXXX` (surrogate pairs combined, lone surrogates as U+FFFD),
/// the simple escapes, and `\/`; any other backslash is left as it is.
/// One pass, left to right: decoded output is never re-examined in the same
/// pass, so nested encodings peel one level at a time.
#[cfg(feature = "http")]
fn unescape_json_level(mut text: &str) -> String {
    let mut units = Vec::with_capacity(text.len());
    while let Some((prefix, rest)) = text.split_once('\\') {
        units.extend(prefix.encode_utf16());
        if let Some((unit, suffix)) = decode_json_escape(rest) {
            units.push(unit);
            text = suffix;
        } else {
            units.push(u16::from(b'\\'));
            text = rest;
        }
    }
    units.extend(text.encode_utf16());
    String::from_utf16_lossy(&units)
}

#[cfg(feature = "http")]
fn decode_json_escape(rest: &str) -> Option<(u16, &str)> {
    let (tag, suffix) = rest.split_at_checked(1)?;
    let simple = match tag {
        "\"" => b'"',
        "\\" => b'\\',
        "/" => b'/',
        "b" => 8,
        "f" => 12,
        "n" => b'\n',
        "r" => b'\r',
        "t" => b'\t',
        "u" => {
            let (digits, tail) = suffix.split_at_checked(4)?;
            let unit = digits.bytes().try_fold(0u16, |value, byte| {
                let digit = char::from(byte).to_digit(16)?;
                Some(value * 16 + u16::try_from(digit).ok()?)
            })?;
            return Some((unit, tail));
        }
        _ => return None,
    };
    Some((u16::from(simple), suffix))
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "http")]
    use super::*;

    #[cfg(feature = "http")]
    #[test]
    fn redacts_raw_form_and_json_renderings() {
        let secret = "line one\nline%two";
        let text = format!(
            "{secret}|{}|{}",
            form_encode(secret),
            json_string_wrap(secret)
        );
        assert_eq!(redact_secret_values("unchanged", [" \t\n"]), "unchanged");
        for credential in [secret.to_owned(), format!(" \t{secret}\r\n")] {
            assert_eq!(
                redact_secret_values(text.clone(), [credential]),
                "<redacted>"
            );
        }
    }

    #[cfg(feature = "http")]
    fn unescape_levels(text: &str, levels: usize) -> Vec<String> {
        let mut out = Vec::new();
        let mut current = text.to_owned();
        for _ in 0..levels {
            current = unescape_json_level(&current);
            out.push(current.clone());
        }
        out
    }

    #[cfg(feature = "http")]
    #[test]
    fn escaped_spelling_in_prose_withholds_the_whole_string() {
        let text = String::from(r#"prefix {"code":"synth\u0065tic"} suffix"#);
        assert!(text.contains("\\u0065"), "test input must be escaped");
        let redacted = redact_secret_values(text, ["synthetic"]);
        assert_eq!(redacted, "<redacted>");
    }

    #[cfg(feature = "http")]
    #[test]
    fn nested_escape_levels_are_searched() {
        // `synthetic` spelled inside three levels of JSON string encoding.
        let mut spelling = String::from("synth\\u0065tic");
        for _ in 0..2 {
            spelling = spelling.replace('\\', "\\\\").replace('"', "\\\"");
        }
        let redacted = redact_secret_values(format!("error: {spelling}"), ["synthetic"]);
        assert_eq!(redacted, "<redacted>", "deep spelling must be found");
    }

    #[cfg(feature = "http")]
    #[test]
    fn escape_free_text_is_unchanged() {
        let redacted = redact_secret_values(String::from("ordinary error text"), ["synthetic"]);
        assert_eq!(redacted, "ordinary error text");
    }

    #[cfg(feature = "http")]
    #[test]
    fn shallow_innocent_escapes_are_unchanged() {
        let text = String::from(r"path C:\new\file and A letter");
        let redacted = redact_secret_values(text.clone(), ["synthetic"]);
        assert_eq!(redacted, text, "few levels and no secret: unchanged");
    }

    #[cfg(feature = "http")]
    #[test]
    fn escape_limit_allows_exactly_eight_levels() {
        let stable = format!("{}u0041", "\\".repeat(128));
        let deeper = format!("{}u0041", "\\".repeat(256));
        assert_eq!(redact_secret_values(stable.clone(), ["synthetic"]), stable);
        assert_eq!(redact_secret_values(deeper, ["synthetic"]), "<redacted>");
    }

    #[cfg(feature = "http")]
    #[test]
    fn lone_surrogates_and_pairs_unescape() {
        assert_eq!(unescape_json_level("\\u0041"), "A");
        assert_eq!(unescape_json_level("\\uD83D\\uDE00"), "\u{1F600}");
        assert_eq!(unescape_json_level("\\uD83D x"), "\u{FFFD} x");
        assert_eq!(unescape_json_level("\\uDE00"), "\u{FFFD}");
        assert_eq!(unescape_json_level("\\u12"), "\\u12");
        assert_eq!(unescape_json_level("\\q"), "\\q");
        assert_eq!(
            unescape_json_level("\\n\\t\\r\\b\\f\\/\\\"\\\\"),
            "\n\t\r\u{0008}\u{000C}/\"\\"
        );
        assert_eq!(unescape_json_level("\\"), "\\");
    }

    #[cfg(feature = "http")]
    fn escape_spelling(secret: &str, escapes: &[bool]) -> String {
        let mut out = String::new();
        for (index, character) in secret.chars().enumerate() {
            let escaped = escapes.get(index).copied().unwrap_or(false);
            let simple = match character {
                '"' if !escaped => Some("\\\""),
                '\\' if !escaped => Some("\\\\"),
                _ => None,
            };
            if let Some(simple) = simple {
                out.push_str(simple);
            } else if escaped {
                let escape = format!("\\u{:04x}", character as u32);
                out.push_str(&escape);
            } else {
                out.push(character);
            }
        }
        out
    }

    #[cfg(feature = "http")]
    fn json_string_wrap(text: &str) -> String {
        let json = Value::String(text.to_owned()).to_string();
        json[1..json.len() - 1].to_owned()
    }

    #[cfg(feature = "http")]
    fn assert_secret_absent_deep(output: &str, secret: &str) {
        assert!(
            !output.contains(secret),
            "output contains the secret: {output}"
        );
        for (level, unescaped) in unescape_levels(output, 8).iter().enumerate() {
            assert!(
                !unescaped.contains(secret),
                "output unescaped {level} levels contains the secret: {unescaped}"
            );
        }
    }

    #[cfg(feature = "http")]
    fn run_escape_property(
        secret: &str,
        escapes: &[bool],
        wraps: usize,
        padding: &(String, String),
    ) {
        let mut spelling = escape_spelling(secret, escapes);
        for _ in 0..wraps {
            spelling = json_string_wrap(&spelling);
        }
        let text = format!("{}{spelling}{}", padding.0, padding.1);
        let output = redact_secret_values(text, [secret]);
        assert_secret_absent_deep(&output, secret);
    }

    #[cfg(feature = "http")]
    fn padding_strategy() -> impl proptest::strategy::Strategy<Value = (String, String)> {
        use proptest::prelude::*;
        // Stray backslashes never precede escape letters or hex, so the
        // padding itself stays far below eight escape levels.
        let piece = prop::collection::vec(
            prop_oneof![
                4 => "[A-Z0-9 .,]",
                1 => Just(String::from("\\ ")),
                1 => Just(String::from("\\")),
            ],
            0..12,
        );
        (piece.clone(), piece).prop_map(|(head, tail)| {
            let join = |pieces: Vec<String>| pieces.concat();
            (join(head), join(tail))
        })
    }

    #[cfg(feature = "http")]
    mod proptest_cases {
        use proptest::prelude::*;

        use super::*;

        proptest! {
            #![proptest_config(ProptestConfig::with_cases(24))]
            #[test]
            fn escaped_spellings_never_reconstitute_the_secret(
                (secret, escapes, wraps, padding) in (
                    "[a-z0-9]{2,8}",
                    "[a-z0-9]{1,4}",
                    prop::collection::vec(any::<bool>(), 32),
                    0..4usize,
                    padding_strategy(),
                )
                    .prop_map(|(head, tail, escapes, wraps, padding)| {
                        (format!("{head}\"\\é{tail}"), escapes, wraps, padding)
                    })
            ) {
                run_escape_property(&secret, &escapes, wraps, &padding);
            }

            #[test]
            fn trimmed_echoes_are_redacted(
                prefix in "[ \t\r\n]{0,4}", suffix in "[ \t\r\n]{0,4}",
                (secret, escapes) in ("[a-z0-9]{2,8}", prop::collection::vec(any::<bool>(), 16))
            ) {
                let token = format!("{secret}\"\\é");
                let credential = format!("{prefix}{token}{suffix}\n");
                for value in [&credential, &token] {
                    for echo in [value.clone(), form_encode(value), json_string_wrap(value)] {
                        prop_assert_eq!(redact_secret_values(echo, [&credential]), "<redacted>");
                    }
                    let output = redact_secret_values(escape_spelling(value, &escapes), [&credential]);
                    prop_assert!(output.contains("<redacted>"));
                    assert_secret_absent_deep(&output, &token);
                }
            }

            #[test]
            fn text_without_secret_or_deep_escapes_is_unchanged(
                padding in padding_strategy(),
                middle in "[A-Z0-9 .,]{0,12}",
            ) {
                let text = format!("{}{middle}{}", padding.0, padding.1);
                let output = redact_secret_values(text.clone(), ["a0\"\\éa"]);
                prop_assert_eq!(output, text);
            }
        }
    }
}
