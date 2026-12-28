//! Secret-redaction helpers for provider-controlled error text.
//!
//! Server errors are untrusted input: a provider or intermediary can echo
//! request credentials verbatim or in the transport encodings the request
//! used. These helpers remove the canonical raw, form and JSON-string
//! renderings before error text is stored or surfaced.

#[cfg(feature = "http")]
pub(crate) mod request;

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

/// A server can echo a trimmed credential. Keep both forms longest-first
/// so a shorter match cannot leave part of the original behind.
#[cfg(feature = "http")]
pub(crate) fn canonical_secret_values<I, S>(secrets: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut values = Vec::new();
    for secret in secrets {
        let original = secret.as_ref();
        if !original.is_empty() {
            values.push(original.to_owned());
        }
        let trimmed = crate::text::js_trim(original);
        if !trimmed.is_empty() && trimmed != original {
            values.push(trimmed.to_owned());
        }
    }
    values.sort();
    values.dedup();
    values.sort_by_key(String::len);
    values.reverse();
    values
}

/// Replace exact, form-encoded and JSON-string-encoded occurrences of an
/// already canonicalized secret list, then search for escaped spellings:
/// undo one level of JSON escapes at a time, at most eight, and withhold
/// the whole string when a known form appears at any level or the text
/// still changes after the eighth. The search never depends on a JSON
/// parser, so prose, nested string levels and inputs a parser refuses are
/// all covered by the same rule.
#[cfg(feature = "http")]
pub(crate) fn redact_with_canonical_secrets(text: String, secrets: &[String]) -> String {
    // Some adapters render and truncate diagnostics themselves. Their header
    // lists cannot see proxy authentication added by the transport.
    let active = request::current();
    if active.0.is_empty() {
        return replace_secrets(text, secrets);
    }
    let all = canonical_secret_values(active.0.iter().chain(secrets));
    replace_secrets(text, &all)
}

#[cfg(feature = "http")]
fn replace_secrets(mut text: String, secrets: &[String]) -> String {
    let mut forms: Vec<String> = Vec::new();
    for secret in secrets {
        forms.push(secret.clone());
        let encoded = form_encode(secret);
        if encoded != *secret {
            forms.push(encoded);
        }
        if let Ok(json) = crate::json::to_string(&Value::String(secret.clone()))
            && json.len() >= 2
        {
            let json_encoded = &json[1..json.len() - 1];
            if json_encoded != secret {
                forms.push(json_encoded.to_owned());
            }
        }
    }
    for form in &forms {
        text = text.replace(form.as_str(), "<redacted>");
    }
    if !text.contains('\\') {
        return text;
    }
    let mut probe = text.clone();
    for _ in 0..8 {
        let unescaped = unescape_json_level(&probe);
        if unescaped == probe {
            return text;
        }
        probe = unescaped;
        if forms.iter().any(|form| probe.contains(form.as_str())) {
            return String::from("<redacted>");
        }
    }
    if unescape_json_level(&probe) == probe {
        text
    } else {
        String::from("<redacted>")
    }
}

/// Walk only display data: protocol keys must be selected before this pass.
#[cfg(feature = "http")]
pub(crate) fn redact_json(value: &mut Value, redact: &impl Fn(String) -> String) {
    match value {
        Value::String(text) => *text = redact(std::mem::take(text)),
        Value::Array(entries) => {
            for entry in entries {
                redact_json(entry, redact);
            }
        }
        Value::Object(entries) => {
            for (key, mut entry) in std::mem::take(entries) {
                redact_json(&mut entry, redact);
                entries.insert(redact(key), entry);
            }
        }
        Value::Number(number) => {
            // A provider can echo a decimal credential as a JSON number. Debug
            // retains exact integers while the RPC and session writers use JS numbers.
            let exact = number.to_string();
            let matches = |text: &str| redact(text.to_owned()) != text;
            if matches(&exact)
                || number
                    .as_f64()
                    .map(crate::text::js_number_to_string)
                    .is_some_and(|wire| wire != exact && matches(&wire))
            {
                *value = Value::String("<redacted>".into());
            }
        }
        Value::Null | Value::Bool(_) => {}
    }
}

/// Undo one level of JSON string escapes over the whole text, wherever they
/// stand: `\uXXXX` (surrogate pairs combined, lone surrogates as U+FFFD),
/// the simple escapes, and `\/`; any other backslash is left as it is.
/// One pass, left to right: decoded output is never re-examined in the same
/// pass, so nested encodings peel one level at a time.
#[cfg(feature = "http")]
fn unescape_json_level(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut index = 0;
    while let Some(&current) = chars.get(index) {
        if current != '\\' {
            out.push(current);
            index += 1;
            continue;
        }
        if let Some((decoded, consumed)) = decode_json_escape(&chars, index) {
            out.push(decoded);
            index += consumed;
            continue;
        }
        out.push('\\');
        index += 1;
    }
    out
}

/// The escape starting at the backslash at `start`, as the decoded character
/// and the number of input characters it spans.
#[cfg(feature = "http")]
fn decode_json_escape(chars: &[char], start: usize) -> Option<(char, usize)> {
    let simple = match chars.get(start + 1)? {
        '"' => '"',
        '\\' => '\\',
        '/' => '/',
        'b' => '\u{0008}',
        'f' => '\u{000C}',
        'n' => '\n',
        'r' => '\r',
        't' => '\t',
        'u' => return decode_unicode_escape(chars, start),
        _ => return None,
    };
    Some((simple, 2))
}

/// A `\uXXXX` escape at the backslash at `start`; surrogate pairs combine,
/// a lone surrogate becomes U+FFFD.
#[cfg(feature = "http")]
fn decode_unicode_escape(chars: &[char], start: usize) -> Option<(char, usize)> {
    let value = hex4(chars, start + 2)?;
    if (0xDC00..0xE000).contains(&value) {
        return Some(('\u{FFFD}', 6));
    }
    if !(0xD800..0xE000).contains(&value) {
        return char::from_u32(value).map(|character| (character, 6));
    }
    low_surrogate_escape(chars, start).map_or(Some(('\u{FFFD}', 6)), |low| {
        let combined = 0x1_0000 + ((value - 0xD800) << 10) + (low - 0xDC00);
        char::from_u32(combined).map(|character| (character, 12))
    })
}

/// The low half of a surrogate pair directly after the `\uXXXX` at `start`.
#[cfg(feature = "http")]
fn low_surrogate_escape(chars: &[char], start: usize) -> Option<u32> {
    if chars.get(start + 6) != Some(&'\\') || chars.get(start + 7) != Some(&'u') {
        return None;
    }
    let low = hex4(chars, start + 8)?;
    (0xDC00..0xE000).contains(&low).then_some(low)
}

/// Four hexadecimal digits of a `\uXXXX` escape as a number.
#[cfg(feature = "http")]
fn hex4(chars: &[char], start: usize) -> Option<u32> {
    let mut value = 0u32;
    for offset in 0..4 {
        let digit = chars.get(start + offset)?.to_digit(16)?;
        value = (value << 4) | digit;
    }
    Some(value)
}

/// Push the raw and transport-normalized forms of a credential header
/// value. Fetch's `Headers` normalization strips edge HTTP whitespace, so a
/// server can echo either the source credential or the parsed token.
#[cfg(feature = "http")]
fn push_header_value_variants(name: &str, value: &str, secrets: &mut Vec<String>) {
    if name.eq_ignore_ascii_case("cookie") {
        secrets.extend(value.split(';').filter_map(|pair| {
            let (_, token) = pair.split_once('=')?;
            let token = token.trim().trim_matches('"');
            (!token.is_empty()).then(|| token.to_owned())
        }));
    }
    for candidate in [value, crate::http::headers::trim_http_whitespace(value)] {
        secrets.push(candidate.to_owned());
        if let Some((scheme, token)) = candidate.split_once(' ')
            && (scheme.eq_ignore_ascii_case("Bearer") || scheme.eq_ignore_ascii_case("Basic"))
        {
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

/// Collect the full and normalized forms of credential-bearing key and
/// bearer headers without redacting anything yet.
#[cfg(feature = "http")]
pub(crate) fn key_and_bearer_header_secrets(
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
            push_header_value_variants(name, value, &mut secrets);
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
        assert_eq!(
            redact_secret_values("unchanged".to_owned(), [" \t\n"]),
            "unchanged"
        );
        for credential in [secret.to_owned(), format!(" \t{secret}\r\n")] {
            assert_eq!(
                redact_secret_values(text.clone(), [credential]),
                "<redacted>|<redacted>|<redacted>"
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
