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

/// GCP supplies credential values directly rather than as request headers.
#[cfg(feature = "http")]
pub(crate) fn redact_secret_values<I, S>(text: impl AsRef<str>, secrets: I) -> String
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut redactor = CredentialRedactor::unconfigured();
    redactor.extend(
        secrets
            .into_iter()
            .enumerate()
            .map(|(i, s)| (Source::Credential(i), s)),
    );
    redactor
        .checked_text(text.as_ref(), |_| ())
        .unwrap_or_else(|| "<redacted>".into())
}

/// Whether an open replay field may be published before its final fragment.
#[cfg(feature = "http")]
pub(crate) enum ReplayFragment {
    Safe,
    Pending,
    Withhold,
}

/// Only forms from the same source may nest inside one another.
#[cfg(feature = "http")]
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Source {
    #[cfg(feature = "bedrock")]
    SigV4,
    Credential(usize),
    Proxy,
}

/// Only the credential spellings of the current outgoing request survive.
#[cfg(feature = "http")]
#[derive(Clone, Debug)]
pub(crate) struct CredentialRedactor {
    // None is offline.
    forms: Option<Vec<(SecretString, Source)>>,
}

#[cfg(feature = "http")]
impl From<&crate::http::headers::ProviderHeaders> for CredentialRedactor {
    fn from(headers: &crate::http::headers::ProviderHeaders) -> Self {
        Self::from_headers(
            headers
                .iter()
                .filter_map(|(name, value)| value.as_str().map(|text| (name.as_str(), text))),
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

    fn forms(&self) -> &[(SecretString, Source)] {
        self.forms.as_deref().unwrap_or_default()
    }

    pub(crate) fn from_headers<'a, S: AsRef<str>>(
        headers: impl IntoIterator<Item = (&'a str, S)>,
    ) -> Self {
        let mut snapshot = Self::unconfigured();
        snapshot.extend_headers(headers);
        snapshot
    }

    pub(crate) fn extend_headers<'a, S: AsRef<str>>(
        &mut self,
        headers: impl IntoIterator<Item = (&'a str, S)>,
    ) {
        self.extend_confidential_headers(
            headers
                .into_iter()
                .filter(|(name, _)| crate::auth::is_credential_header(name)),
        );
    }

    /// Codex treats all final headers, including account routing and custom
    /// values with arbitrary names, as confidential.
    pub(crate) fn extend_confidential_headers<'a, S: AsRef<str>>(
        &mut self,
        headers: impl IntoIterator<Item = (&'a str, S)>,
    ) {
        let base_id = self
            .forms()
            .iter()
            .filter_map(|(_, source)| {
                if let Source::Credential(id) = source {
                    Some(*id)
                } else {
                    None
                }
            })
            .max()
            .map_or(0, |max_id| max_id.saturating_add(1));
        self.extend_header_forms(
            headers
                .into_iter()
                .enumerate()
                .map(|(offset, (name, value))| {
                    let id = base_id.saturating_add(offset);
                    (Source::Credential(id), name, value)
                }),
        );
    }

    /// The signed authorization embeds the access ID and signature. Keep
    /// these forms together across attempts, separate from all other headers.
    #[cfg(feature = "bedrock")]
    pub(super) fn extend_sigv4(&mut self, value: &str) {
        self.extend_header_forms([(Source::SigV4, "authorization", value)]);
    }

    fn extend_header_forms<'a, S: AsRef<str>>(
        &mut self,
        headers: impl IntoIterator<Item = (Source, &'a str, S)>,
    ) {
        fn cookie_token(pair: &str) -> Option<&str> {
            let (_, token) = pair.split_once('=')?;
            Some(token.trim().trim_matches('"'))
        }

        let mut values = Vec::new();
        for (id, name, value) in headers {
            let raw = value.as_ref();
            if name.eq_ignore_ascii_case("cookie") {
                values.extend(
                    raw.split(';')
                        .filter_map(cookie_token)
                        .map(|v| (id, v.to_owned())),
                );
            }
            let trimmed = crate::http::headers::trim_http_whitespace(raw);
            values.extend([(id, raw.to_owned()), (id, trimmed.to_owned())]);
            if let Some((scheme, token)) = raw.split_once(' ')
                && (scheme.eq_ignore_ascii_case("Bearer") || scheme.eq_ignore_ascii_case("Basic"))
            {
                values.push((id, token.to_owned()));
            }
            if let Some((scheme, token)) = trimmed.split_once(' ')
                && (scheme.eq_ignore_ascii_case("Bearer") || scheme.eq_ignore_ascii_case("Basic"))
            {
                values.push((id, token.to_owned()));
                values.push((
                    id,
                    crate::http::headers::trim_http_whitespace(token).to_owned(),
                ));
            }
        }
        self.extend(values);
    }

    /// Only the selected proxy's userinfo contributes to this request.
    pub(crate) fn add_proxy(&mut self, proxy: Option<&url::Url>) {
        use base64::Engine as _;
        use percent_encoding::percent_decode_str;

        let Some(url) = proxy.filter(|u| !u.username().is_empty() || u.password().is_some()) else {
            return;
        };
        let user = percent_decode_str(url.username()).decode_utf8_lossy();
        let raw = url.password().unwrap_or_default();
        let password = percent_decode_str(raw).decode_utf8_lossy();
        let token = base64::engine::general_purpose::STANDARD.encode(format!("{user}:{password}"));
        self.extend([
            (Source::Proxy, raw),
            (Source::Proxy, password.as_ref()),
            (Source::Proxy, &token),
        ]);
    }

    fn extend<S: AsRef<str>>(&mut self, values: impl IntoIterator<Item = (Source, S)>) {
        let forms = self.forms.get_or_insert_default();
        let mut add = |id, text: &str| {
            if text.is_empty() {
                return;
            }
            forms.push((SecretString::from(text), id));
            forms.push((SecretString::from(form_encode(text)), id));
            if let Ok(json) = crate::json::to_string(text)
                && let Some(escaped) = quoted_payload(&json)
            {
                forms.push((SecretString::from(escaped), id));
            }
        };
        for (id, value) in values {
            let raw = value.as_ref();
            add(id, raw);
            let trimmed = crate::text::js_trim(raw);
            if trimmed != raw {
                add(id, trimmed);
            }
        }
        self.deduplicate();
    }

    /// Project intact spellings, retaining their source for overlap checks.
    pub(crate) fn project(&self, projection: impl Fn(&str) -> Option<String>) -> Self {
        let mut projected = Self {
            forms: Some(
                self.forms()
                    .iter()
                    .filter_map(|(form, id)| {
                        projection(form.expose_secret()).map(|text| (SecretString::from(text), *id))
                    })
                    .collect(),
            ),
        };
        projected.deduplicate();
        projected
    }

    pub(crate) fn merge(&mut self, other: Self) {
        self.forms
            .get_or_insert_default()
            .extend(other.forms.into_iter().flatten());
        self.deduplicate();
    }

    fn deduplicate(&mut self) {
        let forms = self.forms.get_or_insert_default();
        forms.sort_unstable_by(|(a, i), (b, j)| {
            let (a, b) = (a.expose_secret(), b.expose_secret());
            b.len()
                .cmp(&a.len())
                .then_with(|| a.cmp(b))
                .then_with(|| i.cmp(j))
        });
        forms.dedup_by(|a, b| a.0.expose_secret() == b.0.expose_secret());
    }

    /// Merge matches on the intact input. A bearer and its own token can
    /// nest; intersecting credentials cannot safely be edited in place.
    fn literals(&self, text: &str) -> Option<String> {
        let mut scans: Vec<_> = self
            .forms()
            .iter()
            .map(|(form, id)| {
                text.match_indices(form.expose_secret())
                    .map(move |(start, s)| (start, start + s.len(), id))
                    .peekable()
            })
            .collect();
        let mut result = String::new();
        let mut cursor = 0;
        let mut owner = None;
        while let Some((_, scan)) = scans
            .iter_mut()
            .filter_map(|scan| Some((scan.peek()?.0, scan)))
            .min_by_key(|&(start, _)| start)
        {
            let (start, end, id) = scan.next()?;
            if start < cursor && (owner != Some(id) || end > cursor) {
                return None;
            }
            if start < cursor {
                continue;
            }
            result.push_str(&text[cursor..start]);
            result.push_str("<redacted>");
            cursor = end;
            owner = Some(id);
        }
        result.push_str(&text[cursor..]);
        Some(result)
    }

    pub(crate) fn contains_form(&self, text: &str) -> bool {
        self.forms()
            .iter()
            .any(|(form, _)| text.contains(form.expose_secret()))
    }

    /// A transport EOF can split a literal, a form escape or one of the
    /// JSON escape levels that `checked_text` would otherwise decode.
    pub(crate) fn has_partial_suffix(&self, text: &str) -> bool {
        self.delta_boundary(text) != text.len()
    }

    /// Keep only the unfinished credential prefix across provider deltas.
    /// Map decoded offsets back to the original bytes before splitting.
    pub(crate) fn delta_boundary(&self, text: &str) -> usize {
        let mut level = std::borrow::Cow::Borrowed(text);
        let mut boundary = text.len();
        for depth in 0..=8 {
            if let Some(start) = self
                .forms()
                .iter()
                .filter_map(|(form, _)| partial_suffix(&level, form.expose_secret()))
                .min()
            {
                boundary = boundary.min(original_offset(text, depth, start));
            }
            if !level.contains('\\') {
                break;
            }
            let decoded = unescape_json_level(&level);
            if decoded == level {
                break;
            }
            level = decoded.into();
        }
        boundary
    }

    // Masking before and after rendering must agree. Otherwise a match
    // exists only in the rendering, or one credential obscures another.
    fn agrees(&self, original: &str, masked: &str) -> bool {
        !self.contains_form(masked)
            && (!self.contains_form(original) || self.literals(original).as_deref() == Some(masked))
    }

    /// Commit only after checking the intact field and its proposed display.
    pub(crate) fn redact_field(&self, text: &mut String) {
        *text = self
            .checked_field(text, |_| ())
            .unwrap_or_else(|| "<redacted>".into());
    }

    /// A replay signature must stay byte-for-byte intact or be withheld.
    pub(crate) fn safe_to_replay(&self, text: &str) -> bool {
        self.checked_field(text, |_| ()).as_deref() == Some(text)
    }

    /// Inspect the same decoded, JSON and Debug views as the complete-field
    /// check. A later fragment can complete an echo in any of those views.
    pub(crate) fn replay_fragment(&self, text: &str) -> ReplayFragment {
        let mut pending = false;
        let checked = self.checked_field(text, |view| {
            pending = pending || self.ends_with_credential_prefix(view);
        });
        if checked.as_deref() != Some(text) {
            ReplayFragment::Withhold
        } else if pending {
            ReplayFragment::Pending
        } else {
            ReplayFragment::Safe
        }
    }

    fn ends_with_credential_prefix(&self, text: &str) -> bool {
        // A split inside an escape leaves its preceding text visible until
        // the next fragment makes the escape decodable.
        let before_escape = text.rsplit_once('\\').and_then(|(before, tail)| {
            let unfinished = tail.is_empty()
                || tail.strip_prefix('u').is_some_and(|digits| {
                    digits.len() < 4 && digits.bytes().all(|b| b.is_ascii_hexdigit())
                });
            unfinished.then_some(before)
        });
        self.forms().iter().any(|(secret, _)| {
            let form = secret.expose_secret();
            form.char_indices()
                .skip(1)
                .take_while(|&(end, _)| end <= text.len())
                .any(|(end, _)| {
                    let prefix = &form[..end];
                    text.ends_with(prefix) || before_escape.is_some_and(|s| s.ends_with(prefix))
                })
        })
    }

    fn checked_field(&self, text: &str, mut inspect: impl FnMut(&str)) -> Option<String> {
        let masked = self.checked_text(text, &mut inspect)?;
        if self.forms().is_empty() {
            return Some(masked);
        }
        let mut check = |before: &str, after: &str| {
            let original = quoted_payload(before)?;
            inspect(original);
            self.agrees(original, quoted_payload(after)?).then_some(())
        };
        check(
            &crate::json::to_string(text).ok()?,
            &crate::json::to_string(&masked).ok()?,
        )?;
        check(&format!("{text:?}"), &format!("{masked:?}"))?;
        Some(masked)
    }

    fn checked_text(&self, text: &str, mut inspect: impl FnMut(&str)) -> Option<String> {
        inspect(text);
        let masked = self.literals(text)?;
        if !text.contains('\\') {
            return Some(masked);
        }
        let mut original = std::borrow::Cow::Borrowed(text);
        let mut probe = std::borrow::Cow::Borrowed(masked.as_str());
        for _ in 0..8 {
            let next = unescape_json_level(&original);
            if next == original {
                return Some(masked);
            }
            original = next.into();
            inspect(&original);
            probe = unescape_json_level(&probe).into();
            if !self.agrees(&original, &probe) {
                return None;
            }
        }
        (unescape_json_level(&original) == original).then_some(masked)
    }

    /// Executable provider data must survive projection without any edits.
    pub(crate) fn safe_json(&self, value: &Value) -> bool {
        let mut projected = value.clone();
        self.redact_json(&mut projected);
        projected == *value
    }

    pub(crate) fn redact_json(&self, value: &mut Value) {
        self.redact_strings(value, Self::redact_field);
    }

    /// SDK JSON is itself embedded in a string. Check that extra escape
    /// layer on each payload, never on the surrounding SDK punctuation.
    pub(crate) fn redact_diagnostic_json(&self, value: &mut Value) {
        self.redact_strings(value, |matcher, text| {
            matcher.redact_field(text);
            let quoted = crate::json::to_string(text).ok();
            let payload = quoted.as_deref().and_then(quoted_payload);
            if !payload.is_some_and(|s| s == text || matcher.safe_to_replay(s)) {
                *text = "<redacted>".into();
            }
        });
    }

    /// A field that needs no edit stays intact until the JSON display is
    /// rendered. A literal in that display can still be replaced in place.
    pub(crate) fn prepare_display(&self, value: &mut Value) {
        self.redact_strings(value, |redactor, text| {
            if text.contains('\\') || redactor.contains_form(text) {
                redactor.redact_field(text);
            }
        });
    }

    fn redact_strings(&self, value: &mut Value, redact: fn(&Self, &mut String)) {
        match value {
            Value::String(text) => redact(self, text),
            Value::Array(items) => {
                for item in items {
                    self.redact_strings(item, redact);
                }
            }
            Value::Object(entries) => {
                for (mut key, mut entry) in std::mem::take(entries) {
                    self.redact_strings(&mut entry, redact);
                    redact(self, &mut key);
                    entries.insert(key, entry);
                }
            }
            Value::Number(n) => {
                // The session wire uses JS numbers; Debug can retain exact integers.
                if self.contains_form(&n.to_string())
                    || n.as_f64()
                        .is_some_and(|x| self.contains_form(&crate::text::js_number_to_string(x)))
                {
                    *value = Value::String("<redacted>".into());
                }
            }
            Value::Null | Value::Bool(_) => {}
        }
    }
}

/// Linear suffix/prefix matching, even for a repeated-byte credential. The
/// last scalar may itself be partway through a JSON UTF-16 escape pair.
#[cfg(feature = "http")]
fn partial_suffix(text: &str, form: &str) -> Option<usize> {
    let pattern = form.as_bytes();
    let advance = |links: &[usize], matched: usize, byte: u8| {
        prefixes(links, matched)
            .find(|&n| pattern.get(n) == Some(&byte))
            .map_or(0, |n| n + 1)
    };
    let mut links = vec![0];
    let mut border = 0;
    for &byte in pattern.iter().skip(1) {
        border = advance(&links, border, byte);
        links.push(border);
    }
    let mut matched = 0;
    let start = text.len().saturating_sub(pattern.len() + 11);
    for (offset, &byte) in text.as_bytes().iter().enumerate().skip(start) {
        if byte == b'\\'
            && text.len() - offset < 12
            && let Some(tail) = text.get(offset..)
            && let Some(n) = prefixes(&links, matched).find(|&n| {
                form.get(n..)
                    .and_then(|s| s.chars().next())
                    .is_some_and(|c| cuts_escape(tail, c))
            })
        {
            return Some(offset - n);
        }
        matched = advance(&links, matched, byte);
    }
    (matched > 0 && matched < pattern.len()).then_some(text.len() - matched)
}

#[cfg(feature = "http")]
fn prefixes(links: &[usize], matched: usize) -> impl Iterator<Item = usize> {
    std::iter::successors(Some(matched), |n| links.get(n.checked_sub(1)?).copied())
}

#[cfg(feature = "http")]
fn cuts_escape(tail: &str, next: char) -> bool {
    let mut units = [0; 2];
    let escape = match next.encode_utf16(&mut units) {
        [high, low] => format!("\\u{high:04x}\\u{low:04x}"),
        _ => format!("\\u{:04x}", u32::from(next)),
    };
    tail.len() < escape.len() && escape.starts_with(&tail.to_ascii_lowercase())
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
fn unescape_json_level(text: &str) -> String {
    decode_level(text, |_, _| {})
}

#[cfg(feature = "http")]
fn original_offset(text: &str, depth: usize, offset: usize) -> usize {
    if depth == 0 {
        return offset;
    }
    let decoded = unescape_json_level(text);
    let target = original_offset(&decoded, depth - 1, offset);
    let mut original = 0;
    decode_level(text, |input, output| {
        if output == target {
            original = input;
        }
    });
    original
}

#[cfg(feature = "http")]
fn decode_level(text: &str, mut position: impl FnMut(usize, usize)) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut index = 0;
    let mut input = 0;
    while let Some(&current) = chars.get(index) {
        position(input, out.len());
        if current != '\\' {
            input += current.len_utf8();
            out.push(current);
            index += 1;
            continue;
        }
        if let Some((decoded, consumed)) = decode_json_escape(&chars, index) {
            out.push(decoded);
            index += consumed;
            input += consumed;
            continue;
        }
        input += 1;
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
