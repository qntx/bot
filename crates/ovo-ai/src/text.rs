// Ported from earendil-works/pi packages/ai/src/utils/sanitize-unicode.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/utils/text.ts (MIT).
//! JS-semantics string helpers and the upstream `utils/text.ts` +
//! `utils/sanitize-unicode.ts` ports.
//!
//! ECMAScript indexes and slices strings by UTF-16 code units and trims the
//! ECMAScript whitespace set (U+FEFF included, U+0085 excluded). Every later
//! port that mirrors JS string behavior goes through these helpers rather
//! than Rust's `char`/`trim` semantics.

use crate::types::content::{SystemContentBlock, UserContentBlock};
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
    if end == 0 || start >= end {
        return "";
    }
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
    let content = system_content_text(&message.content);
    let Some(sections) = &message.sections else {
        return content;
    };
    let mut parts = Vec::new();
    if !content.is_empty() {
        parts.push(content.as_str());
    }
    for (_, text) in crate::json::js_entries(sections) {
        if let Some(text) = text.as_str().filter(|text| !text.is_empty()) {
            parts.push(text);
        }
    }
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
    ryu_js::Buffer::new().format_finite(n).to_owned()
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
        // Overflow fixes the magnitude, but trailing junk still makes the whole literal NaN.
        if bits_seen > 1024 {
            continue;
        }
        for bit_index in (0..width).rev() {
            let bit = u64::from((digit >> bit_index) & 1);
            if bits_seen == 0 && bit == 0 {
                continue;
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
    if bits_seen > 1024 {
        return Some(f64::INFINITY);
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

/// One complete ECMAScript decimal literal. Rust's float parser owns the
/// sign, fraction, exponent and trailing-input grammar; alphabetic tokens
/// other than an exponent marker are JavaScript `NaN` inputs that Rust would
/// otherwise accept as its case-insensitive `inf`/`infinity` spellings.
fn decimal_number(text: &str) -> Option<f64> {
    if text
        .bytes()
        .any(|byte| byte.is_ascii_alphabetic() && !matches!(byte, b'e' | b'E'))
    {
        return None;
    }
    text.parse::<f64>().ok()
}

/// Largest time value a JS `Date` can hold (`+275760-09-13T00:00:00.000Z`).
pub(crate) const MAX_JS_TIME_MS: i64 = 8_640_000_000_000_000;
const MS_PER_DAY: i64 = 86_400_000;

fn take_two_digits(bytes: &[u8], pos: &mut usize) -> Option<i64> {
    let pair = bytes.get(*pos..*pos + 2)?;
    if !pair.iter().all(u8::is_ascii_digit) {
        return None;
    }
    *pos += 2;
    Some(parse_date_digits(pair))
}

/// Result of parsing an ECMAScript ISO date-time string.
///
/// Date-only strings (`YYYY`, `YYYY-MM`, `YYYY-MM-DD`) and strings with an
/// explicit offset (`Z`, `±HH:MM`, `±HHMM`) resolve directly to UTC
/// milliseconds. Date-time strings with a time component and no trailing
/// offset must be interpreted in the process local timezone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParsedJsIsoDate {
    /// Already resolved to UTC milliseconds within `±8.64e15`.
    UtcMs(i64),
    /// Naive date-time milliseconds relative to `1970-01-01T00:00:00` (with
    /// day overflow and `24:00:00` already normalized), awaiting local TZ
    /// resolution. Guaranteed within `±(8.64e15 + 86_400_000)`.
    LocalNaiveMs(i64),
}

/// Parse an ECMAScript ISO date-time string, preserving whether an explicit
/// offset or time component was present.
///
/// Forms outside the ISO grammar that V8's legacy parser accepts (`Jan 1 2025`,
/// `2025/01/01`) return `None`.
#[must_use]
pub fn parse_js_iso_date(text: &str) -> Option<ParsedJsIsoDate> {
    let bytes = text.as_bytes();
    let mut pos = 0usize;

    let negative = match bytes.first() {
        Some(b'+') => {
            pos += 1;
            false
        }
        Some(b'-') => {
            pos += 1;
            true
        }
        _ => false,
    };
    let signed = matches!(bytes.first(), Some(b'+' | b'-'));
    let digits = if signed { 6 } else { 4 };
    let year_text = bytes.get(pos..pos + digits)?;
    if !year_text.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let magnitude = parse_date_digits(year_text);
    pos += digits;
    if negative && magnitude == 0 {
        return None;
    }
    let year = if negative { -magnitude } else { magnitude };

    let mut month = 1i64;
    let mut day = 1i64;
    let mut has_day = false;
    if bytes.get(pos) == Some(&b'-') {
        pos += 1;
        month = take_two_digits(bytes, &mut pos)?;
        if bytes.get(pos) == Some(&b'-') {
            pos += 1;
            day = take_two_digits(bytes, &mut pos)?;
            has_day = true;
        }
    }

    // ISO permits T after a year or year-month. Only a full date admits a space.
    let separator = bytes.get(pos);
    let has_time = matches!(separator, Some(b'T' | b't')) || (has_day && separator == Some(&b' '));
    let time = if has_time {
        pos += 1;
        iso_time_and_offset(bytes, &mut pos)?
    } else {
        IsoTime::default()
    };

    if pos != bytes.len() {
        return None;
    }

    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    if !(0..=24).contains(&time.hour)
        || !(0..=59).contains(&time.minute)
        || !(0..=59).contains(&time.second)
        || (time.hour == 24 && (time.minute != 0 || time.second != 0))
    {
        return None;
    }

    let days = js_days_from_civil(year, month, day);
    let time_ms = days * MS_PER_DAY
        + time.hour * 3_600_000
        + time.minute * 60_000
        + time.second * 1000
        + time.millis
        - time.offset_ms;
    if has_time && !time.has_offset {
        if time_ms.abs() > MAX_JS_TIME_MS + MS_PER_DAY {
            return None;
        }
        return Some(ParsedJsIsoDate::LocalNaiveMs(time_ms));
    }
    if time_ms.abs() > MAX_JS_TIME_MS {
        return None;
    }
    Some(ParsedJsIsoDate::UtcMs(time_ms))
}

/// V8's ISO date-time parser (not the legacy parser), defaulting offset-less
/// date-times to UTC.
///
/// Used by timezone-independent callers such as HTTP retry headers. Session
/// callers use [`parse_js_iso_date`] to apply the local timezone to
/// offset-less date-times.
#[must_use]
pub fn js_iso_date_parse(text: &str) -> Option<i64> {
    match parse_js_iso_date(text)? {
        ParsedJsIsoDate::UtcMs(ms) => Some(ms),
        ParsedJsIsoDate::LocalNaiveMs(ms) => (ms.abs() <= MAX_JS_TIME_MS).then_some(ms),
    }
}

#[derive(Default)]
struct IsoTime {
    hour: i64,
    minute: i64,
    second: i64,
    millis: i64,
    offset_ms: i64,
    has_offset: bool,
}

/// `HH:mm` with optional seconds, fraction and zone in an ISO date-time.
/// `pos` ends at the first trailing byte.
fn iso_time_and_offset(bytes: &[u8], pos: &mut usize) -> Option<IsoTime> {
    let hour = take_two_digits(bytes, pos)?;
    if bytes.get(*pos) != Some(&b':') {
        return None;
    }
    *pos += 1;
    let minute = take_two_digits(bytes, pos)?;
    let mut second = 0;
    let mut millis = 0;
    if bytes.get(*pos) == Some(&b':') {
        *pos += 1;
        second = take_two_digits(bytes, pos)?;
        if bytes.get(*pos) == Some(&b'.') {
            *pos += 1;
            let start = *pos;
            while bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
                *pos += 1;
            }
            // At 24:00 even digits past millisecond precision must be zero.
            if hour == 24 && bytes.get(start..*pos)?.iter().any(|&digit| digit != b'0') {
                return None;
            }
            let count = (*pos - start).min(3);
            let scale = match count {
                0 => return None,
                1 => 100,
                2 => 10,
                _ => 1,
            };
            millis = parse_date_digits(bytes.get(start..start + count)?) * scale;
        }
    }
    let mut offset_ms = 0;
    let mut has_offset = false;
    match bytes.get(*pos) {
        Some(b'Z' | b'z') => {
            *pos += 1;
            has_offset = true;
        }
        Some(b'+' | b'-') => {
            let sign = if bytes.get(*pos) == Some(&b'-') {
                -1i64
            } else {
                1
            };
            *pos += 1;
            let offset_hour = take_two_digits(bytes, pos)?;
            if bytes.get(*pos) == Some(&b':') {
                *pos += 1;
            }
            let offset_minute = take_two_digits(bytes, pos)?;
            if !(0..=23).contains(&offset_hour) || !(0..=59).contains(&offset_minute) {
                return None;
            }
            offset_ms = sign * (offset_hour * 3_600_000 + offset_minute * 60_000);
            has_offset = true;
        }
        _ => {}
    }
    Some(IsoTime {
        hour,
        minute,
        second,
        millis,
        offset_ms,
        has_offset,
    })
}

/// Days since the Unix epoch of the given date (1-based month and day),
/// using the proleptic Gregorian calendar (Howard Hinnant's algorithm).
pub(crate) fn js_days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let adjusted_year = year - i64::from(month <= 2);
    let era = adjusted_year.div_euclid(400);
    let year_of_era = adjusted_year - era * 400;
    let month_prime = if month > 2 { month - 3 } else { month + 9 };
    let day_of_year = (153 * month_prime + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// Callers have checked the field width (at most six) and ASCII digits.
pub(crate) fn parse_date_digits(digits: &[u8]) -> i64 {
    digits
        .iter()
        .fold(0, |value, digit| value * 10 + i64::from(digit - b'0'))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `slice(start, 0)` is empty for every `start` — end index 0 clamps
    /// before any content. Positive ranges and cuts inside a surrogate
    /// pair are unchanged.
    #[test]
    fn js_slice_empty_when_end_is_zero() {
        assert_eq!(js_slice("abc", 0, 0), "");
        assert_eq!(js_slice("abc", 2, 0), "");
        assert_eq!(js_slice("abc", 1, 1), "");
        assert_eq!(js_slice("abc", 0, 2), "ab");
        assert_eq!(js_slice("abc", 1, 3), "bc");
        assert_eq!(js_slice("abc", 0, usize::MAX), "abc");
        // "a\u{1F600}b" is four UTF-16 units; a cut inside the pair drops
        // the half character.
        assert_eq!(js_slice("a\u{1F600}b", 0, 2), "a");
        assert_eq!(js_slice("a\u{1F600}b", 2, 4), "b");
        assert_eq!(js_slice("a\u{1F600}b", 1, 2), "");
        assert_eq!(js_slice("a\u{1F600}b", 0, 3), "a\u{1F600}");
    }

    #[test]
    fn js_trim_removes_line_terminators_like_javascript() {
        assert_eq!(js_trim("\n\r\t x \r\n"), "x");
        assert!(is_js_whitespace('\n'));
        assert!(is_js_whitespace('\r'));
    }

    #[test]
    fn radix_overflow_still_checks_trailing_digits() {
        for (prefix, digit, zeros) in [("0x", '1', 256), ("0o", '2', 341), ("0b", '1', 1024)] {
            let overflow = format!("{prefix}000{digit}{}", "0".repeat(zeros));
            assert_eq!(
                js_number_from_str(&overflow),
                f64::INFINITY,
                "{prefix} overflow"
            );
            assert!(
                js_number_from_str(&format!("{overflow}g")).is_nan(),
                "{prefix} suffix"
            );
        }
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

    #[test]
    fn js_number_to_string_matches_ecmascript() {
        assert_eq!(js_number_to_string(f64::NAN), "NaN");
        assert_eq!(js_number_to_string(f64::INFINITY), "Infinity");
        assert_eq!(js_number_to_string(f64::NEG_INFINITY), "-Infinity");
        assert_eq!(js_number_to_string(0.0), "0");
        assert_eq!(js_number_to_string(-0.0), "0");
        assert_eq!(js_number_to_string(1.0), "1");
        assert_eq!(js_number_to_string(-42.5), "-42.5");
        assert_eq!(js_number_to_string(1e21), "1e+21");
        assert_eq!(js_number_to_string(1e-7), "1e-7");
    }
}
