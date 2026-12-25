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
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        return radix_number(hex, Radix::Hexadecimal).unwrap_or(f64::NAN);
    }
    if let Some(oct) = trimmed
        .strip_prefix("0o")
        .or_else(|| trimmed.strip_prefix("0O"))
    {
        return radix_number(oct, Radix::Octal).unwrap_or(f64::NAN);
    }
    if let Some(bin) = trimmed
        .strip_prefix("0b")
        .or_else(|| trimmed.strip_prefix("0B"))
    {
        return radix_number(bin, Radix::Binary).unwrap_or(f64::NAN);
    }
    decimal_number(trimmed).unwrap_or(f64::NAN)
}

#[derive(Clone, Copy)]
enum Radix {
    Hexadecimal,
    Octal,
    Binary,
}

impl Radix {
    const fn base(self) -> u32 {
        match self {
            Self::Hexadecimal => 16,
            Self::Octal => 8,
            Self::Binary => 2,
        }
    }

    const fn bits(self) -> u32 {
        match self {
            Self::Hexadecimal => 4,
            Self::Octal => 3,
            Self::Binary => 1,
        }
    }
}

/// An unsigned power-of-two radix integer rounded once to the nearest
/// `f64`, as ECMAScript's `Number` conversion does. Keeping the first 53
/// bits plus round/sticky bits avoids the precision loss of repeated
/// floating-point multiplication on very long literals.
fn radix_number(digits: &str, radix: Radix) -> Option<f64> {
    if digits.is_empty() {
        return None;
    }
    let width = radix.bits();
    let mut significand = 0u64;
    let mut bits_seen = 0u16;
    let mut round = false;
    let mut sticky = false;
    for digit in digits.chars() {
        let digit = digit.to_digit(radix.base())?;
        for bit_index in (0..width).rev() {
            let bit = u64::from((digit >> bit_index) & 1);
            if bits_seen == 0 && bit == 0 {
                continue;
            }
            if bits_seen == 1024 {
                return Some(f64::INFINITY);
            }
            bits_seen += 1;
            if bits_seen <= 53 {
                significand = (significand << 1) | bit;
            } else if bits_seen == 54 {
                round = bit != 0;
            } else {
                sticky |= bit != 0;
            }
        }
    }
    if bits_seen == 0 {
        return Some(0.0);
    }
    if bits_seen <= 53 {
        return Some(significand as f64);
    }
    let mut exponent = bits_seen - 53;
    if round && (sticky || significand & 1 == 1) {
        significand += 1;
        if significand == 1u64 << 53 {
            significand >>= 1;
            exponent += 1;
        }
    }
    Some((significand as f64) * 2f64.powi(i32::from(exponent)))
}

/// One complete ECMAScript decimal literal, including its optional sign and
/// exponent. Radix literals are handled separately: `Number("+0x1")` is NaN.
fn decimal_number(text: &str) -> Option<f64> {
    let bytes = text.as_bytes();
    let mut index = usize::from(matches!(bytes.first(), Some(b'+' | b'-')));
    let integer_start = index;
    while bytes.get(index).is_some_and(u8::is_ascii_digit) {
        index += 1;
    }
    let integer_digits = index - integer_start;
    let fraction_digits = if bytes.get(index) == Some(&b'.') {
        index += 1;
        let fraction_start = index;
        while bytes.get(index).is_some_and(u8::is_ascii_digit) {
            index += 1;
        }
        index - fraction_start
    } else {
        0
    };
    if integer_digits + fraction_digits == 0 {
        return None;
    }
    if matches!(bytes.get(index), Some(b'e' | b'E')) {
        index += 1;
        if matches!(bytes.get(index), Some(b'+' | b'-')) {
            index += 1;
        }
        let exponent_start = index;
        while bytes.get(index).is_some_and(u8::is_ascii_digit) {
            index += 1;
        }
        if index == exponent_start {
            return None;
        }
    }
    if index != text.len() {
        return None;
    }
    text.parse::<f64>().ok()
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
    fn js_number_from_str_matches_number_conversion() {
        assert_eq!(js_number_from_str("+1"), 1.0);
        assert_eq!(js_number_from_str(" 1e+2 "), 100.0);
        assert_eq!(js_number_from_str("1."), 1.0);
        assert_eq!(js_number_from_str(".5"), 0.5);
        assert_eq!(js_number_from_str("0x10"), 16.0);
        assert_eq!(js_number_from_str("0x10000000000000000"), 2f64.powi(64));
        assert_eq!(
            js_number_from_str("0xfffffffffffff400"),
            2f64.powi(64) - 4096.0
        );
        assert_eq!(
            js_number_from_str("0xfffffffffffff401"),
            2f64.powi(64) - 2048.0
        );
        assert_eq!(js_number_from_str("0xfffffffffffffc00"), 2f64.powi(64));
        assert_eq!(
            js_number_from_str("0xfffffffffffffbff"),
            2f64.powi(64) - 2048.0
        );
        assert_eq!(js_number_from_str("0o777777777777777777777"), 2f64.powi(63));
        assert_eq!(
            js_number_from_str(&format!("0b1{}", "0".repeat(100))),
            2f64.powi(100)
        );
        assert_eq!(js_number_from_str(""), 0.0);
        assert!(js_number_from_str("+0x10").is_nan());
        assert!(js_number_from_str("-0x10").is_nan());
        assert!(js_number_from_str("1e+").is_nan());
        assert!(js_number_from_str("61junk").is_nan());
    }
}
