//! JS-semantics string helpers and the upstream `utils/text.ts` +
//! `utils/sanitize-unicode.ts` ports.
//!
//! ECMAScript indexes and slices strings by UTF-16 code units and trims the
//! ECMAScript whitespace set (U+FEFF included, U+0085 excluded). Every later
//! port that mirrors JS string behavior goes through these helpers rather
//! than Rust's `char`/`trim` semantics.

use crate::types::content::{SystemContentBlock, TextContent, UserContentBlock};
use crate::types::message::SystemMessage;

/// The ECMAScript whitespace set.
///
/// `String.prototype.trim`/`trimStart`/`trimEnd` and the `\s` regex class —
/// the `WhiteSpace` production plus the `LineTerminator` code points LF and
/// CR. Note U+FEFF is included and U+0085 (NEL) is not.
#[must_use]
pub const fn is_js_whitespace(c: char) -> bool {
    matches!(
        c,
        '\u{9}'
            | '\u{a}'
            | '\u{b}'
            | '\u{c}'
            | '\u{d}'
            | '\u{20}'
            | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'
            ..='\u{200a}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202f}'
                | '\u{205f}'
                | '\u{3000}'
                | '\u{feff}'
    )
}

/// `text.length` — the UTF-16 code unit count, not the `char` count.
#[must_use]
pub fn js_len(text: &str) -> usize {
    text.chars().map(char::len_utf16).sum()
}

/// `text.slice(start, end)` with UTF-16 code-unit indices. A cut inside a
/// surrogate pair drops the half character (`lone-surrogates` class: JS
/// strings can hold the half code unit, Rust `String` cannot).
#[must_use]
pub fn js_slice(text: &str, start: usize, end: usize) -> &str {
    let mut from = text.len();
    let mut to = text.len();
    let mut units = 0usize;
    for (offset, c) in text.char_indices() {
        let next = units + c.len_utf16();
        if units <= start && start <= next {
            // A cut inside the pair drops the half character.
            from = if start == units {
                offset
            } else {
                offset + c.len_utf8()
            };
        }
        if units < end && end <= next {
            to = if end == next {
                offset + c.len_utf8()
            } else {
                offset
            };
            break;
        }
        units = next;
    }
    &text[from.min(to)..to]
}

/// `text.slice(start, end)` as an owned `String`, the upstream
/// `ownedSlice`.
///
/// In V8 a long slice keeps the whole original alive, so the upstream
/// helper forces a copy — in Rust `&str` borrows are already the cheap
/// view, so this exists only for parity with upstream call sites.
#[must_use]
pub fn owned_slice(text: &str, start: usize, end: usize) -> String {
    js_slice(text, start, end).to_owned()
}

/// `text.trim()` with the ECMAScript whitespace set.
#[must_use]
pub fn js_trim(text: &str) -> &str {
    text.trim_matches(is_js_whitespace)
}

/// `text.trimStart()` with the ECMAScript whitespace set.
#[must_use]
pub fn js_trim_start(text: &str) -> &str {
    text.trim_start_matches(is_js_whitespace)
}

/// `text.trimEnd()` with the ECMAScript whitespace set.
#[must_use]
pub fn js_trim_end(text: &str) -> &str {
    text.trim_end_matches(is_js_whitespace)
}

/// `replace(/[^a-zA-Z0-9_-]/g, "_")`, the id sanitizing both `OpenAI`
/// adapters apply: the regex matches UTF-16 code units, so a surrogate pair
/// becomes two underscores.
#[must_use]
pub fn replace_non_id_chars(id: &str) -> String {
    let mut out = String::with_capacity(id.len());
    for c in id.chars() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            out.push(c);
        } else {
            out.extend(std::iter::repeat_n('_', c.len_utf16()));
        }
    }
    out
}

/// `sanitizeSurrogates` removes unpaired UTF-16 code units from a JS
/// string.
///
/// Rust `String`/`&str` cannot hold lone surrogates, so this is the
/// identity on valid input — the upstream behavior is only observable on
/// values that arrived as raw UTF-16, which the streaming layer handles on
/// its own units.
#[must_use]
pub const fn sanitize_surrogates(text: &str) -> &str {
    text
}

/// Content which carries text among its blocks.
pub trait HasTextBlocks {
    /// The text blocks in order.
    fn text_blocks(&self) -> Vec<&TextContent>;
}

impl HasTextBlocks for [TextContent] {
    fn text_blocks(&self) -> Vec<&TextContent> {
        self.iter().collect()
    }
}

/// `contentText(content, separator)`: the text blocks joined.
///
/// Accepts the block list of any content union that can hold text; string
/// content is returned by the caller side (`system_content_text`).
#[must_use]
pub fn content_text_blocks(blocks: &[impl TextBlock], separator: &str) -> String {
    let mut parts = Vec::new();
    for block in blocks {
        if let Some(text) = block.text() {
            parts.push(text);
        }
    }
    parts.join(separator)
}

/// A content block which may carry text.
pub trait TextBlock {
    /// The text when this is a text block.
    fn text(&self) -> Option<&str>;
}

impl TextBlock for SystemContentBlock {
    fn text(&self) -> Option<&str> {
        match self {
            Self::Text(content) => Some(&content.text),
        }
    }
}

impl TextBlock for UserContentBlock {
    fn text(&self) -> Option<&str> {
        match self {
            Self::Text(content) => Some(&content.text),
            Self::Image(_) => None,
        }
    }
}

impl TextBlock for crate::types::content::AssistantContentBlock {
    fn text(&self) -> Option<&str> {
        match self {
            Self::Text(content) => Some(&content.text),
            Self::Thinking(_) | Self::ToolCall(_) => None,
        }
    }
}

/// `contentText(message.content)` for a system message (`string | blocks`).
#[must_use]
pub fn system_content_text(content: &crate::types::content::TextOrBlocks) -> String {
    match content {
        crate::types::content::TextOrBlocks::Text(text) => text.clone(),
        crate::types::content::TextOrBlocks::Blocks(blocks) => content_text_blocks(blocks, "\n"),
    }
}

/// `getSystemMessageText`: the complete prompt — content followed by each
/// non-null section, joined by blank lines.
#[must_use]
pub fn get_system_message_text(message: &SystemMessage) -> String {
    let mut parts = vec![system_content_text(&message.content)];
    if let Some(sections) = &message.sections {
        for (_, text) in crate::json::js_entries(sections) {
            if let Some(text) = text.as_str() {
                parts.push(text.to_owned());
            }
        }
    }
    parts.retain(|part| !part.is_empty());
    parts.join("\n\n")
}

/// `renderSystemMessageUpdate`: a later system message framed by section
/// name for APIs that accept system messages mid-conversation.
#[must_use]
pub fn render_system_message_update(message: &SystemMessage) -> String {
    let mut parts = Vec::new();
    let text = system_content_text(&message.content);
    if !text.is_empty() {
        parts.push(text);
    }
    if let Some(sections) = &message.sections {
        for (name, value) in crate::json::js_entries(sections) {
            if let Some(value) = value.as_str() {
                parts.push(format!(
                    "Updated system prompt section \"{name}\":\n\n{value}"
                ));
            } else {
                parts.push(format!("Removed system prompt section \"{name}\"."));
            }
        }
    }
    parts.join("\n\n")
}

/// `jsNumberToString`: `String(number)` as JavaScript writes it — the
/// same shortest-roundtrip form `JSON.stringify` emits, `NaN`,
/// `Infinity`, `-Infinity` spelled out; `-0` is `"0"`.
#[must_use]
pub fn js_number_to_string(n: f64) -> String {
    if n.is_nan() {
        return "NaN".to_owned();
    }
    if n == f64::INFINITY {
        return "Infinity".to_owned();
    }
    if n == f64::NEG_INFINITY {
        return "-Infinity".to_owned();
    }
    if n == 0.0 {
        return "0".to_owned();
    }
    crate::json::to_string(&serde_json::json!(n)).unwrap_or_default()
}

/// Convert a non-decimal integer literal with round-to-nearest-even precision.
///
/// `Number()` evaluates the full integer mathematically before converting it
/// to a double. Accumulating directly in `f64` rounds at every digit and can
/// drift by one bit long before the value overflows to `Infinity`.
fn radix_digits_to_f64(digits: &str, radix: u32) -> f64 {
    if digits.is_empty() {
        return f64::NAN;
    }
    let radix_bits = radix.trailing_zeros();
    let mut head = 0u64;
    // Only the count through 1024 significant bits affects the result: 53
    // bits are exact, the 54th is the rounding guard, and an exponent above
    // 1023 is Infinity. Saturating there keeps every later digit sticky work
    // without an unbounded counter or a conversion guard.
    let mut significant_bits = 0u16;
    let mut sticky = false;
    for &byte in digits.as_bytes() {
        let digit = match byte {
            b'0'..=b'9' => u32::from(byte - b'0'),
            b'a'..=b'f' => u32::from(byte - b'a') + 10,
            b'A'..=b'F' => u32::from(byte - b'A') + 10,
            _ => u32::MAX,
        };
        if digit >= radix {
            return f64::NAN;
        }
        for shift in (0..radix_bits).rev() {
            let bit = (digit >> shift) & 1;
            if significant_bits == 0 && bit == 0 {
                continue;
            }
            if significant_bits < 54 {
                head = (head << 1) | u64::from(bit);
            } else {
                sticky |= bit != 0;
            }
            significant_bits = significant_bits.saturating_add(1).min(1024);
        }
    }
    if significant_bits == 0 {
        return 0.0;
    }
    if significant_bits <= 53 {
        return head as f64;
    }
    let mut mantissa = head >> 1;
    if head & 1 == 1 && (sticky || mantissa & 1 == 1) {
        mantissa += 1;
    }
    let exponent = significant_bits - 1;
    if exponent > 1023 {
        return f64::INFINITY;
    }
    (mantissa as f64) * 2.0_f64.powi(i32::from(exponent) - 52)
}

/// `parseFloat(string)`: trim leading JS whitespace, then consume the
/// longest decimal or `Infinity` prefix.
///
/// Unlike `Number(string)`, trailing text does not invalidate the number and
/// hexadecimal text stops after its leading zero.
#[cfg(feature = "runtime")]
#[must_use]
pub(crate) fn js_parse_float(text: &str) -> f64 {
    let trimmed = js_trim_start(text);
    let (sign, unsigned) = trimmed.strip_prefix('-').map_or_else(
        || {
            trimmed
                .strip_prefix('+')
                .map_or((1f64, trimmed), |rest| (1f64, rest))
        },
        |rest| (-1f64, rest),
    );
    if unsigned.starts_with("Infinity") {
        return sign * f64::INFINITY;
    }
    let bytes = unsigned.as_bytes();
    let mut end = 0usize;
    while bytes.get(end).is_some_and(u8::is_ascii_digit) {
        end += 1;
    }
    let integer_digits = end;
    let fraction_digits = if bytes.get(end).copied() == Some(b'.') {
        end += 1;
        let fraction_start = end;
        while bytes.get(end).is_some_and(u8::is_ascii_digit) {
            end += 1;
        }
        end - fraction_start
    } else {
        0
    };
    if integer_digits + fraction_digits == 0 {
        return f64::NAN;
    }
    if matches!(bytes.get(end).copied(), Some(b'e' | b'E')) {
        let exponent_marker = end;
        let mut cursor = end + 1;
        if matches!(bytes.get(cursor).copied(), Some(b'+' | b'-')) {
            cursor += 1;
        }
        let exponent_start = cursor;
        while bytes.get(cursor).is_some_and(u8::is_ascii_digit) {
            cursor += 1;
        }
        end = if cursor == exponent_start {
            exponent_marker
        } else {
            cursor
        };
    }
    unsigned
        .get(..end)
        .and_then(|literal| literal.parse::<f64>().ok())
        .map_or(f64::NAN, |value| sign * value)
}

/// `jsNumberFromStr`: ECMAScript `Number(string)` — JS-whitespace trim,
/// empty → 0, `0x`/`0o`/`0b` prefixes, `Infinity`/`+Infinity`/
/// `-Infinity`, decimal literal grammar, anything else → `NaN`.
#[must_use]
pub fn js_number_from_str(text: &str) -> f64 {
    let trimmed = js_trim(text);
    if trimmed.is_empty() {
        return 0.0;
    }
    match trimmed {
        "Infinity" | "+Infinity" => return f64::INFINITY,
        "-Infinity" => return f64::NEG_INFINITY,
        _ => {}
    }
    if !trimmed.starts_with('+') && !trimmed.starts_with('-') {
        if let Some(hex) = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
        {
            return radix_digits_to_f64(hex, 16);
        }
        if let Some(oct) = trimmed
            .strip_prefix("0o")
            .or_else(|| trimmed.strip_prefix("0O"))
        {
            return radix_digits_to_f64(oct, 8);
        }
        if let Some(bin) = trimmed
            .strip_prefix("0b")
            .or_else(|| trimmed.strip_prefix("0B"))
        {
            return radix_digits_to_f64(bin, 2);
        }
    }
    // Decimal grammar: digits[.digits][e[+-]digits], .digits, or digits.
    let decimal = r"^[+-]?[0-9]*\.?[0-9]*(?:[eE][+-]?[0-9]+)?$";
    if let Ok(re) = regex::Regex::new(decimal)
        && re.is_match(trimmed)
        && trimmed.chars().any(|c| c.is_ascii_digit())
    {
        return trimmed.parse::<f64>().unwrap_or(f64::NAN);
    }
    f64::NAN
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn js_trim_removes_line_terminators_like_javascript() {
        assert_eq!(js_trim("\n\r\t x \r\n"), "x");
        assert!(is_js_whitespace('\n'));
        assert!(is_js_whitespace('\r'));
    }

    #[test]
    fn number_and_parse_float_keep_their_distinct_grammars() {
        assert_eq!(js_number_from_str("+5"), 5.0);
        assert!(js_number_from_str("++5").is_nan());
        assert_eq!(js_number_from_str("0x10"), 16.0);
        assert!(js_number_from_str("+0x10").is_nan());
        assert_eq!(
            js_number_from_str("0x10000000000000000"),
            1.844_674_407_370_955_2e19
        );
        assert_eq!(
            js_number_from_str("0x52e9414b1ea9ca7"),
            3.733_986_357_235_294e17
        );
        assert_eq!(
            js_number_from_str(concat!("0x", "ffffffffffffffffffffffffffffffff")),
            3.402_823_669_209_385e38
        );
        assert_eq!(
            js_number_from_str("0x10000000000000001"),
            1.844_674_407_370_955_2e19
        );
        assert_eq!(
            js_number_from_str("0x10000000000000003"),
            1.844_674_407_370_955_2e19
        );
        assert_eq!(
            js_number_from_str(&format!("0x1{}", "0".repeat(255))),
            1.123_558_209_288_947_4e307
        );
        assert_eq!(
            js_number_from_str(&format!("0x{}", "f".repeat(255))),
            1.123_558_209_288_947_4e307
        );
        assert_eq!(
            js_number_from_str(&format!("0x{}", "f".repeat(256))),
            f64::INFINITY
        );
    }

    #[cfg(feature = "runtime")]
    #[test]
    fn parse_float_consumes_only_its_decimal_prefix() {
        assert_eq!(js_parse_float("0x10"), 0.0);
        assert_eq!(js_parse_float("2.5 seconds"), 2.5);
        assert_eq!(js_parse_float(".5e2x"), 50.0);
        assert!(js_parse_float("infinity").is_nan());
    }
}
