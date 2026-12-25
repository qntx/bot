//! Bounded streaming extraction of the Google RPC error fields used by
//! the Interactions error classifier.
//!
//! The complete wire body must influence classification, while display and
//! retained facts remain bounded. This is deliberately a fact extractor
//! rather than a tokenizing JSON parser: tokenizing parsers materialize a
//! whole string before reporting it, which would again make one long
//! `message` or `quotaValue` the memory bound. The slice boundary also
//! rules out a new third-party parser dependency.

use std::collections::VecDeque;
use std::sync::LazyLock;

use regex::Regex;
use tokio_util::sync::CancellationToken;

use crate::http::client::SendError;
use crate::http::error_body::MAX_PROVIDER_ERROR_BODY_CHARS;
use crate::text::is_js_whitespace;

const MAX_DEPTH: usize = 128;
const KEY_CAP: usize = 256;
const FACT_CAP: usize = 1024;
const MESSAGE_CAP: usize = MAX_PROVIDER_ERROR_BODY_CHARS * 3 + 3;

/// JSON's four structural whitespace bytes — unlike ECMAScript trim
/// whitespace, form feed and vertical tab are invalid here.
const fn is_json_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
}

/// UTF-8 forms of the non-ASCII ECMAScript whitespace characters. JSON
/// itself allows only four ASCII whitespace bytes, but upstream trims these
/// characters away at the edges before JSON.parse.
const JS_UNICODE_WHITESPACES: [&[u8]; 19] = [
    &[0xC2, 0xA0],
    &[0xE1, 0x9A, 0x80],
    &[0xE2, 0x80, 0x80],
    &[0xE2, 0x80, 0x81],
    &[0xE2, 0x80, 0x82],
    &[0xE2, 0x80, 0x83],
    &[0xE2, 0x80, 0x84],
    &[0xE2, 0x80, 0x85],
    &[0xE2, 0x80, 0x86],
    &[0xE2, 0x80, 0x87],
    &[0xE2, 0x80, 0x88],
    &[0xE2, 0x80, 0x89],
    &[0xE2, 0x80, 0x8A],
    &[0xE2, 0x80, 0xA8],
    &[0xE2, 0x80, 0xA9],
    &[0xE2, 0x80, 0xAF],
    &[0xE2, 0x81, 0x9F],
    &[0xE3, 0x80, 0x80],
    &[0xEF, 0xBB, 0xBF],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnicodeWhitespaceStatus {
    Invalid,
    Pending,
    Complete,
}

fn unicode_whitespace_status(bytes: &[u8]) -> UnicodeWhitespaceStatus {
    if JS_UNICODE_WHITESPACES.contains(&bytes) {
        return UnicodeWhitespaceStatus::Complete;
    }
    if JS_UNICODE_WHITESPACES
        .iter()
        .any(|whitespace| whitespace.len() > bytes.len() && whitespace.starts_with(bytes))
    {
        return UnicodeWhitespaceStatus::Pending;
    }
    UnicodeWhitespaceStatus::Invalid
}

/// Recognizes complete non-ASCII ECMAScript whitespace characters in an
/// otherwise byte-oriented stream. The matcher reports only the final byte
/// of a complete sequence; malformed input is simply non-whitespace here.
#[derive(Default)]
struct UnicodeWhitespaceScan {
    pending: [u8; 3],
    len: u8,
}

impl UnicodeWhitespaceScan {
    fn feed(&mut self, byte: u8) -> bool {
        if self.len == 0 {
            if unicode_whitespace_status(&[byte]) == UnicodeWhitespaceStatus::Pending {
                self.pending[0] = byte;
                self.len = 1;
            }
            return false;
        }
        let len = usize::from(self.len);
        if len >= self.pending.len() {
            self.len = 0;
            return false;
        }
        let Some(slot) = self.pending.get_mut(len) else {
            self.len = 0;
            return false;
        };
        *slot = byte;
        let len = len + 1;
        let bytes = self.pending.get(..len).unwrap_or(&[]);
        match unicode_whitespace_status(bytes) {
            UnicodeWhitespaceStatus::Complete => {
                self.len = 0;
                true
            }
            UnicodeWhitespaceStatus::Pending => {
                self.len = u8::try_from(len).unwrap_or(0);
                false
            }
            UnicodeWhitespaceStatus::Invalid => {
                self.len = 0;
                if unicode_whitespace_status(&[byte]) == UnicodeWhitespaceStatus::Pending {
                    self.pending[0] = byte;
                    self.len = 1;
                }
                false
            }
        }
    }
}

#[derive(Default)]
struct Utf8ScalarScan {
    pending: [u8; 4],
    len: usize,
    expected: usize,
}

impl Utf8ScalarScan {
    fn feed(&mut self, byte: u8) -> Option<char> {
        if byte < 0x80 {
            self.len = 0;
            self.expected = 0;
            return Some(char::from(byte));
        }
        if self.len == 0 {
            self.expected = match byte {
                0xC2..=0xDF => 2,
                0xE0..=0xEF => 3,
                0xF0..=0xF4 => 4,
                _ => 0,
            };
            if self.expected == 0 {
                return Some('\u{FFFD}');
            }
            if let Some(slot) = self.pending.first_mut() {
                *slot = byte;
            }
            self.len = 1;
            return None;
        }
        let Some(slot) = self.pending.get_mut(self.len) else {
            self.len = 0;
            self.expected = 0;
            return Some('\u{FFFD}');
        };
        *slot = byte;
        self.len += 1;
        if self.len < self.expected {
            return None;
        }
        let bytes = self.pending.get(..self.len).unwrap_or(&[]);
        let character = std::str::from_utf8(bytes)
            .ok()
            .and_then(|text| text.chars().next())
            .unwrap_or('\u{FFFD}');
        self.len = 0;
        self.expected = 0;
        Some(character)
    }

    const fn has_pending(&self) -> bool {
        self.len != 0
    }

    const fn finish(&mut self) -> bool {
        let incomplete = self.has_pending();
        self.len = 0;
        self.expected = 0;
        incomplete
    }
}

const SIGNIFICANT_DIGIT_CAP: usize = 752;

/// Constant-memory decimal magnitude facts. The first 752 significant
/// digits decide whether a value near the binary64 underflow boundary is
/// zero; a nonzero digit beyond that prefix is compressed to a sticky bit.
/// The boundary itself is half the minimum positive subnormal,
/// 2^-1075 = 2.470328229206232720...e-324, whose exact decimal expansion
/// terminates after 752 significant digits.
struct DecimalMagnitudeScan {
    significant: bool,
    net_exponent: i64,
    exponent_negative: bool,
    exponent_magnitude: i64,
    digits: [u8; SIGNIFICANT_DIGIT_CAP],
    digits_len: usize,
    extra_nonzero: bool,
}

impl DecimalMagnitudeScan {
    const fn new() -> Self {
        Self {
            significant: false,
            net_exponent: 0,
            exponent_negative: false,
            exponent_magnitude: 0,
            digits: [0; SIGNIFICANT_DIGIT_CAP],
            digits_len: 0,
            extra_nonzero: false,
        }
    }

    fn feed_integer_digit(&mut self, digit: u8) {
        if self.significant {
            self.net_exponent = self.net_exponent.saturating_add(1);
            self.record_digit(digit);
        } else if digit != 0 {
            self.significant = true;
            self.net_exponent = self.net_exponent.saturating_add(1);
            self.record_digit(digit);
        }
    }

    fn feed_fraction_digit(&mut self, digit: u8) {
        if self.significant {
            self.record_digit(digit);
        } else if digit == 0 {
            self.net_exponent = self.net_exponent.saturating_sub(1);
        } else {
            self.significant = true;
            self.record_digit(digit);
        }
    }

    fn feed_exponent_digit(&mut self, digit: u8) {
        self.exponent_magnitude = self
            .exponent_magnitude
            .saturating_mul(10)
            .saturating_add(i64::from(digit));
    }

    const fn negate_exponent(&mut self) {
        self.exponent_negative = true;
    }

    fn record_digit(&mut self, digit: u8) {
        if self.digits_len < SIGNIFICANT_DIGIT_CAP
            && let Some(slot) = self.digits.get_mut(self.digits_len)
        {
            *slot = digit;
            self.digits_len += 1;
        } else {
            self.extra_nonzero |= digit != 0;
        }
    }

    /// Whether the decimal input rounds to zero as a binary64 value. Exact
    /// zero inputs are represented by the absent first significant digit.
    fn rounds_zero(&self) -> bool {
        if !self.significant {
            return true;
        }
        let exponent = if self.exponent_negative {
            -self.exponent_magnitude
        } else {
            self.exponent_magnitude
        };
        let power = exponent.saturating_add(self.net_exponent).saturating_sub(1);
        if power <= -325 {
            return true;
        }
        power == -324 && self.boundary_rounds_zero()
    }

    /// Compare the compressed normalized significand at exponent -324 by
    /// parsing at most 753 significant digits. Rust float parsing is
    /// correctly rounded; the sticky digit only has to preserve whether the
    /// exact input is above the terminating boundary expansion.
    fn boundary_rounds_zero(&self) -> bool {
        let mut normalized = String::with_capacity(self.digits_len + 16);
        for (index, digit) in self.digits.iter().take(self.digits_len).enumerate() {
            if index == 1 {
                normalized.push('.');
            }
            normalized.push(char::from(b'0' + *digit));
        }
        if self.extra_nonzero {
            if self.digits_len == 1 {
                normalized.push('.');
            }
            normalized.push('1');
        }
        normalized.push_str("e-324");
        normalized.parse::<f64>().is_ok_and(|value| value == 0.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumberZeroState {
    LeadingWhitespace,
    DecimalStart,
    Integer { can_prefix: bool },
    Fraction { requires_digit: bool },
    ExponentStart,
    ExponentSign,
    ExponentDigits,
    RadixStart { radix: u8 },
    RadixDigits { radix: u8 },
    TrailingWhitespace,
    Failed,
}

/// Streaming recognizer for the strings ECMAScript `Number()` evaluates to
/// exactly zero. Decimal digits are compressed by `DecimalMagnitudeScan` so
/// mathematically nonzero inputs that round to binary64 zero still classify
/// exactly; invalid, infinite and nonzero inputs all collapse to false.
struct JsNumberZeroScan {
    utf8: Utf8ScalarScan,
    state: NumberZeroState,
    decimal: DecimalMagnitudeScan,
}

impl JsNumberZeroScan {
    fn new() -> Self {
        Self {
            utf8: Utf8ScalarScan::default(),
            state: NumberZeroState::LeadingWhitespace,
            decimal: DecimalMagnitudeScan::new(),
        }
    }

    fn feed_byte(&mut self, byte: u8) {
        if byte < 0x80 && self.utf8.has_pending() {
            self.feed_char('\u{FFFD}');
        }
        if let Some(character) = self.utf8.feed(byte) {
            self.feed_char(character);
        }
    }

    fn feed_char(&mut self, character: char) {
        if self.state == NumberZeroState::Failed {
            return;
        }
        if is_js_whitespace(character) {
            self.state = match self.state {
                NumberZeroState::LeadingWhitespace | NumberZeroState::TrailingWhitespace => {
                    self.state
                }
                NumberZeroState::Integer { .. }
                | NumberZeroState::Fraction {
                    requires_digit: false,
                }
                | NumberZeroState::ExponentDigits
                | NumberZeroState::RadixDigits { .. } => NumberZeroState::TrailingWhitespace,
                _ => NumberZeroState::Failed,
            };
            return;
        }
        self.state = match self.state {
            NumberZeroState::LeadingWhitespace => match character {
                '+' | '-' => NumberZeroState::DecimalStart,
                '0'..='9' => {
                    self.decimal.feed_integer_digit(decimal_digit(character));
                    NumberZeroState::Integer {
                        can_prefix: character == '0',
                    }
                }
                '.' => NumberZeroState::Fraction {
                    requires_digit: true,
                },
                _ => NumberZeroState::Failed,
            },
            NumberZeroState::DecimalStart => match character {
                '0'..='9' => {
                    self.decimal.feed_integer_digit(decimal_digit(character));
                    NumberZeroState::Integer { can_prefix: false }
                }
                '.' => NumberZeroState::Fraction {
                    requires_digit: true,
                },
                _ => NumberZeroState::Failed,
            },
            NumberZeroState::Integer { can_prefix } => match character {
                '0'..='9' => {
                    self.decimal.feed_integer_digit(decimal_digit(character));
                    NumberZeroState::Integer { can_prefix: false }
                }
                '.' => NumberZeroState::Fraction {
                    requires_digit: false,
                },
                'e' | 'E' => NumberZeroState::ExponentStart,
                'x' | 'X' if can_prefix => NumberZeroState::RadixStart { radix: 16 },
                'o' | 'O' if can_prefix => NumberZeroState::RadixStart { radix: 8 },
                'b' | 'B' if can_prefix => NumberZeroState::RadixStart { radix: 2 },
                _ => NumberZeroState::Failed,
            },
            NumberZeroState::Fraction { requires_digit } => match character {
                '0'..='9' => {
                    self.decimal.feed_fraction_digit(decimal_digit(character));
                    NumberZeroState::Fraction {
                        requires_digit: false,
                    }
                }
                'e' | 'E' if !requires_digit => NumberZeroState::ExponentStart,
                _ => NumberZeroState::Failed,
            },
            NumberZeroState::ExponentStart => match character {
                '+' | '-' => {
                    if character == '-' {
                        self.decimal.negate_exponent();
                    }
                    NumberZeroState::ExponentSign
                }
                '0'..='9' => {
                    self.decimal.feed_exponent_digit(decimal_digit(character));
                    NumberZeroState::ExponentDigits
                }
                _ => NumberZeroState::Failed,
            },
            NumberZeroState::ExponentSign => match character {
                '0'..='9' => {
                    self.decimal.feed_exponent_digit(decimal_digit(character));
                    NumberZeroState::ExponentDigits
                }
                _ => NumberZeroState::Failed,
            },
            NumberZeroState::ExponentDigits => {
                if character.is_ascii_digit() {
                    self.decimal.feed_exponent_digit(decimal_digit(character));
                    NumberZeroState::ExponentDigits
                } else {
                    NumberZeroState::Failed
                }
            }
            NumberZeroState::RadixStart { radix } | NumberZeroState::RadixDigits { radix } => {
                match ascii_digit_value(character, radix) {
                    Some(0) => NumberZeroState::RadixDigits { radix },
                    _ => NumberZeroState::Failed,
                }
            }
            NumberZeroState::TrailingWhitespace | NumberZeroState::Failed => {
                NumberZeroState::Failed
            }
        };
    }

    fn finish(mut self) -> bool {
        if self.utf8.finish() {
            self.feed_char('\u{FFFD}');
        }
        matches!(
            self.state,
            NumberZeroState::Integer { .. }
                | NumberZeroState::Fraction {
                    requires_digit: false,
                }
                | NumberZeroState::ExponentDigits
                | NumberZeroState::RadixDigits { .. }
                | NumberZeroState::TrailingWhitespace
        ) && self.decimal.rounds_zero()
    }
}

fn decimal_digit(character: char) -> u8 {
    if character.is_ascii_digit() {
        u8::try_from(u32::from(character) - u32::from('0')).unwrap_or(0)
    } else {
        0
    }
}

fn ascii_digit_value(character: char, radix: u8) -> Option<u8> {
    let digit = match character {
        '0'..='9' => u8::try_from(u32::from(character) - u32::from('0')).ok()?,
        'a'..='f' => u8::try_from(u32::from(character) - u32::from('a') + 10).ok()?,
        'A'..='F' => u8::try_from(u32::from(character) - u32::from('A') + 10).ok()?,
        _ => return None,
    };
    (digit < radix).then_some(digit)
}

/// The bounded result of reading an error response body.
pub(crate) struct ErrorBodyScan {
    /// Lossy-decoded prefix of the wire body, capped by the caller.
    pub(crate) prefix: String,
    /// Whether bytes followed the retained prefix.
    pub(crate) truncated: bool,
    /// Facts extracted while the complete body streamed through the parser.
    pub(crate) facts: ErrorJsonFacts,
}

/// Provider-shape property access errors upstream exposes before its
/// classified HTTP error exists. Their text is V8's `Error.message`, so no
/// status prefix or provider body is added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ErrorShapeError {
    DetailType,
    QuotaId,
}

impl ErrorShapeError {
    pub(crate) const fn text(self) -> &'static str {
        match self {
            Self::DetailType => "Cannot read properties of null (reading '@type')",
            Self::QuotaId => "Cannot read properties of null (reading 'quotaId')",
        }
    }
}

/// Facts of the first `error` object in a JSON object or array body.
#[derive(Default)]
pub(crate) struct ErrorJsonFacts {
    /// Whether the complete input was one syntactically valid JSON value.
    pub(crate) valid: bool,
    /// The bounded `error.message` string.
    pub(crate) message: Option<ScannedText>,
    /// The first `ErrorInfo` reason.
    pub(crate) reason: Option<String>,
    /// The selected quota violation is one of the period quota ids.
    pub(crate) quota_allowance: bool,
    /// The selected quota value is exactly zero under JavaScript `Number()`.
    pub(crate) quota_limit_zero: bool,
    /// Null-shaped detail or violation access upstream does not survive.
    pub(crate) shape_error: Option<ErrorShapeError>,
    /// Classification facts for the decoded `error.message`, scanned over
    /// its complete contents even when only a prefix is retained.
    pub(crate) message_facts: MessageFacts,
    /// Classification facts for the complete decoded body. Upstream falls
    /// back to the whole trimmed body whenever no `error.message` parses.
    pub(crate) body_facts: MessageFacts,
}

/// A bounded string and whether its end was outside the retained prefix.
pub(crate) struct ScannedText {
    pub(crate) text: String,
    pub(crate) truncated: bool,
    /// Complete decoded length in JavaScript UTF-16 units.
    pub(crate) utf16_len: usize,
    tail: ByteTail,
    quota_id_allowance: bool,
    quota_limit_zero: bool,
}

/// Read the complete error body with constant memory, retaining only the
/// capped display prefix and streaming the rest through the JSON extractor.
pub(crate) async fn read_error_body_scan(
    response: &mut reqwest::Response,
    cap: usize,
    token: &CancellationToken,
) -> Result<ErrorBodyScan, SendError> {
    let mut prefix: Vec<u8> = Vec::new();
    let mut read = 0usize;
    let mut scanner = ErrorInputScanner::new();
    loop {
        let next = tokio::select! {
            biased;
            () = token.cancelled() => return Err(SendError::Aborted),
            next = response.chunk() => next,
        };
        match next {
            Ok(Some(chunk)) => {
                scanner.feed(&chunk);
                read = read.saturating_add(chunk.len());
                if prefix.len() < cap {
                    let remaining = cap - prefix.len();
                    prefix.extend(chunk.iter().copied().take(remaining));
                }
            }
            Ok(None) => break,
            Err(error) => return Err(SendError::Request(error)),
        }
    }
    let facts = scanner.finish();
    Ok(ErrorBodyScan {
        prefix: String::from_utf8_lossy(&prefix).into_owned(),
        truncated: read > cap,
        facts,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Key {
    Error,
    Details,
    Violations,
    Message,
    Type,
    Reason,
    QuotaId,
    QuotaValue,
    Other,
}

impl Key {
    fn parse(text: &str) -> Self {
        match text {
            "error" => Self::Error,
            "details" => Self::Details,
            "violations" => Self::Violations,
            "message" => Self::Message,
            "@type" => Self::Type,
            "reason" => Self::Reason,
            "quotaId" => Self::QuotaId,
            "quotaValue" => Self::QuotaValue,
            _ => Self::Other,
        }
    }

    const fn bit(self) -> u16 {
        match self {
            Self::Error => 1 << 0,
            Self::Details => 1 << 1,
            Self::Violations => 1 << 2,
            Self::Message => 1 << 3,
            Self::Type => 1 << 4,
            Self::Reason => 1 << 5,
            Self::QuotaId => 1 << 6,
            Self::QuotaValue => 1 << 7,
            Self::Other => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContainerKind {
    Object,
    Array,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArrayRole {
    Details,
    Violations,
}

struct Container {
    kind: ContainerKind,
    key: Option<Key>,
    segment: Option<Key>,
    /// Direct array values completed before the current one.
    next_index: usize,
    /// Relevant keys already seen in this object. JSON.parse keeps the
    /// last duplicate member, so a repeated extraction key resets the
    /// earlier value before the new one is read.
    seen_keys: u16,
    /// Whether this array is the direct `error.details` or violations
    /// list whose immediate elements upstream inspects.
    array_role: Option<ArrayRole>,
    detail: Option<DetailScan>,
    violation: Option<ViolationScan>,
    /// Recursive `String(array)` suffix state when this array is the
    /// `@type` value or a direct element of such an array.
    type_tail: Option<ArrayTypeTail>,
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "type matches, violation selection and null sequencing are independent upstream facts"
)]
#[derive(Default)]
struct DetailScan {
    error_info_type: bool,
    quota_failure_type: bool,
    reason: Option<String>,
    /// Upstream's selected violation: the first allowance violation when
    /// one occurs anywhere in the list, otherwise the first violation.
    selected_violation: Option<ViolationScan>,
    selected_is_allowance: bool,
    /// A direct null occurred before the first allowance violation.
    null_before_allowance: bool,
}

#[derive(Default)]
struct ViolationScan {
    quota_id_allowance: bool,
    quota_limit_zero: bool,
}

/// Whether the conversion of the last completed array element ends with
/// each upstream detail-type suffix. `String(array)` joins elements with
/// commas, so only the final element can determine either suffix; nested
/// arrays recurse by the same rule. Empty and non-string scalar conversions
/// cannot end in either alphabetic suffix.
#[derive(Default)]
struct ArrayTypeTail {
    root: bool,
    error_info: bool,
    quota_failure: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Capture {
    None,
    ErrorMessage,
    DetailType,
    DetailReason,
    ViolationQuotaId,
    ViolationQuotaValue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Start,
    Value,
    ObjectKey { allow_end: bool },
    ObjectColon,
    ObjectAfterValue,
    ArrayValue { allow_end: bool },
    ArrayAfterValue,
    End,
}

enum Escape {
    None,
    Start,
    Unicode { value: u32, digits: u8 },
}

struct OpenString {
    key: bool,
    capture: Capture,
    bytes: Vec<u8>,
    tail: ByteTail,
    quota_id_allowance: bool,
    number_zero_scan: Option<JsNumberZeroScan>,
    cap: usize,
    truncated: bool,
    escape: Escape,
    /// A high surrogate from `\uD800`–`\uDBFF`, waiting for the next
    /// decoded unit. Rust strings cannot hold a lone half; a pair combines
    /// into its scalar and any other continuation emits U+FFFD.
    pending_high_surrogate: Option<u32>,
    message_scan: Option<MessageScan>,
    utf16_len: usize,
}

impl OpenString {
    fn new(key: bool, capture: Capture) -> Self {
        let cap = if key {
            KEY_CAP
        } else {
            match capture {
                Capture::ErrorMessage => MESSAGE_CAP,
                Capture::None => 0,
                _ => FACT_CAP,
            }
        };
        Self {
            key,
            capture,
            bytes: Vec::new(),
            tail: ByteTail::new(),
            quota_id_allowance: false,
            number_zero_scan: matches!(capture, Capture::ViolationQuotaValue)
                .then(JsNumberZeroScan::new),
            cap,
            truncated: false,
            escape: Escape::None,
            pending_high_surrogate: None,
            message_scan: matches!(capture, Capture::ErrorMessage).then(MessageScan::new),
            utf16_len: 0,
        }
    }

    fn push_byte(&mut self, byte: u8) {
        self.tail.push(byte);
        if self.capture == Capture::ViolationQuotaId {
            self.quota_id_allowance |= QUOTA_ID_ALLOWANCE_PATTERNS
                .iter()
                .any(|pattern| self.tail.ends_with(pattern, false));
        }
        if let Some(scan) = &mut self.number_zero_scan {
            scan.feed_byte(byte);
        }
        if byte & 0xC0 != 0x80 {
            self.utf16_len = self
                .utf16_len
                .saturating_add(if byte >= 0xF0 { 2 } else { 1 });
        }
        if let Some(scan) = &mut self.message_scan {
            scan.feed_byte(byte);
        }
        if self.bytes.len() < self.cap {
            self.bytes.push(byte);
        } else {
            self.truncated = true;
        }
    }

    fn push_raw_char(&mut self, character: char) {
        let mut encoded = [0; 4];
        for byte in character.encode_utf8(&mut encoded).as_bytes() {
            self.push_byte(*byte);
        }
    }

    fn flush_pending_surrogate(&mut self) {
        if self.pending_high_surrogate.take().is_some() {
            self.push_raw_char('\u{FFFD}');
        }
    }

    /// Push one non-surrogate decoded character, first completing any
    /// pending high surrogate as a lone half.
    fn push_decoded_char(&mut self, character: char) {
        self.flush_pending_surrogate();
        self.push_raw_char(character);
    }

    /// Push one decoded UTF-16 unit from a `\uXXXX` escape. Adjacent
    /// high/low halves combine exactly as JSON.parse's UTF-16 string does.
    fn push_unicode_unit(&mut self, value: u32) {
        if (0xD800..0xDC00).contains(&value) {
            if self.pending_high_surrogate.replace(value).is_some() {
                self.push_raw_char('\u{FFFD}');
            }
            return;
        }
        if (0xDC00..0xE000).contains(&value) {
            let character = self
                .pending_high_surrogate
                .take()
                .and_then(|high| {
                    char::from_u32(0x1_0000 + ((high - 0xD800) << 10) + (value - 0xDC00))
                })
                .unwrap_or('\u{FFFD}');
            self.push_raw_char(character);
            return;
        }
        self.flush_pending_surrogate();
        if let Some(character) = char::from_u32(value) {
            self.push_raw_char(character);
        }
    }

    fn finish(mut self) -> (ScannedText, Option<MessageFacts>) {
        self.flush_pending_surrogate();
        let facts = self.message_scan.as_mut().map(MessageScan::finish);
        let text = String::from_utf8_lossy(&self.bytes).into_owned();
        (
            ScannedText {
                text,
                truncated: self.truncated,
                utf16_len: self.utf16_len,
                tail: self.tail,
                quota_id_allowance: self.quota_id_allowance,
                quota_limit_zero: self.number_zero_scan.is_some_and(JsNumberZeroScan::finish),
            },
            facts,
        )
    }
}

struct OpenPrimitive {
    capture: Capture,
    scan: JsonPrimitiveScan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JsonPrimitiveState {
    Start,
    Literal { literal: usize, index: usize },
    LiteralComplete,
    NumberStart,
    IntegerZero,
    IntegerDigits,
    FractionStart,
    FractionDigits,
    ExponentStart,
    ExponentSign,
    ExponentDigits,
    Invalid,
}

/// Streaming validator for JSON `true`/`false`/`null`/number primitives.
/// Numeric validity stays separate from the compressed magnitude facts used
/// to decide whether the complete number rounds to binary64 zero.
struct JsonPrimitiveScan {
    state: JsonPrimitiveState,
    numeric: bool,
    decimal: DecimalMagnitudeScan,
    null_literal: bool,
}

impl JsonPrimitiveScan {
    const LITERALS: [&[u8]; 3] = [b"true", b"false", b"null"];

    const fn new() -> Self {
        Self {
            state: JsonPrimitiveState::Start,
            numeric: false,
            decimal: DecimalMagnitudeScan::new(),
            null_literal: false,
        }
    }

    fn feed(&mut self, byte: u8) {
        if self.state == JsonPrimitiveState::Invalid {
            return;
        }
        self.state = match self.state {
            JsonPrimitiveState::Start => match byte {
                b't' => Self::literal(0),
                b'f' => Self::literal(1),
                b'n' => {
                    self.null_literal = true;
                    Self::literal(2)
                }
                b'-' => {
                    self.numeric = true;
                    JsonPrimitiveState::NumberStart
                }
                b'0' => {
                    self.numeric = true;
                    self.decimal.feed_integer_digit(0);
                    JsonPrimitiveState::IntegerZero
                }
                b'1'..=b'9' => {
                    self.numeric = true;
                    self.decimal.feed_integer_digit(byte - b'0');
                    JsonPrimitiveState::IntegerDigits
                }
                _ => JsonPrimitiveState::Invalid,
            },
            JsonPrimitiveState::Literal { literal, index } => {
                let Some(expected) = Self::LITERALS.get(literal).and_then(|text| text.get(index))
                else {
                    self.state = JsonPrimitiveState::Invalid;
                    return;
                };
                if byte != *expected {
                    JsonPrimitiveState::Invalid
                } else if index + 1 == Self::LITERALS.get(literal).map_or(0, |text| text.len()) {
                    JsonPrimitiveState::LiteralComplete
                } else {
                    JsonPrimitiveState::Literal {
                        literal,
                        index: index + 1,
                    }
                }
            }
            JsonPrimitiveState::NumberStart => match byte {
                b'0' => {
                    self.decimal.feed_integer_digit(0);
                    JsonPrimitiveState::IntegerZero
                }
                b'1'..=b'9' => {
                    self.decimal.feed_integer_digit(byte - b'0');
                    JsonPrimitiveState::IntegerDigits
                }
                _ => JsonPrimitiveState::Invalid,
            },
            JsonPrimitiveState::IntegerZero => match byte {
                b'.' => JsonPrimitiveState::FractionStart,
                b'e' | b'E' => JsonPrimitiveState::ExponentStart,
                _ => JsonPrimitiveState::Invalid,
            },
            JsonPrimitiveState::IntegerDigits => match byte {
                b'0'..=b'9' => {
                    self.decimal.feed_integer_digit(byte - b'0');
                    JsonPrimitiveState::IntegerDigits
                }
                b'.' => JsonPrimitiveState::FractionStart,
                b'e' | b'E' => JsonPrimitiveState::ExponentStart,
                _ => JsonPrimitiveState::Invalid,
            },
            JsonPrimitiveState::FractionStart => match byte {
                b'0'..=b'9' => {
                    self.decimal.feed_fraction_digit(byte - b'0');
                    JsonPrimitiveState::FractionDigits
                }
                _ => JsonPrimitiveState::Invalid,
            },
            JsonPrimitiveState::FractionDigits => match byte {
                b'0'..=b'9' => {
                    self.decimal.feed_fraction_digit(byte - b'0');
                    JsonPrimitiveState::FractionDigits
                }
                b'e' | b'E' => JsonPrimitiveState::ExponentStart,
                _ => JsonPrimitiveState::Invalid,
            },
            JsonPrimitiveState::ExponentStart => match byte {
                b'+' | b'-' => {
                    if byte == b'-' {
                        self.decimal.negate_exponent();
                    }
                    JsonPrimitiveState::ExponentSign
                }
                b'0'..=b'9' => {
                    self.decimal.feed_exponent_digit(byte - b'0');
                    JsonPrimitiveState::ExponentDigits
                }
                _ => JsonPrimitiveState::Invalid,
            },
            JsonPrimitiveState::ExponentSign => match byte {
                b'0'..=b'9' => {
                    self.decimal.feed_exponent_digit(byte - b'0');
                    JsonPrimitiveState::ExponentDigits
                }
                _ => JsonPrimitiveState::Invalid,
            },
            JsonPrimitiveState::ExponentDigits => {
                if byte.is_ascii_digit() {
                    self.decimal.feed_exponent_digit(byte - b'0');
                    JsonPrimitiveState::ExponentDigits
                } else {
                    JsonPrimitiveState::Invalid
                }
            }
            JsonPrimitiveState::LiteralComplete | JsonPrimitiveState::Invalid => {
                JsonPrimitiveState::Invalid
            }
        };
    }

    const fn literal(literal: usize) -> JsonPrimitiveState {
        JsonPrimitiveState::Literal { literal, index: 1 }
    }

    fn finish(&self) -> (bool, bool) {
        let valid = matches!(
            self.state,
            JsonPrimitiveState::LiteralComplete
                | JsonPrimitiveState::IntegerZero
                | JsonPrimitiveState::IntegerDigits
                | JsonPrimitiveState::FractionDigits
                | JsonPrimitiveState::ExponentDigits
        );
        (valid, valid && self.numeric && self.decimal.rounds_zero())
    }
}

/// Boolean facts of the classification text upstream tests with regular
/// expressions and exact substring searches.
#[expect(
    clippy::struct_excessive_bools,
    reason = "each field is an independent upstream predicate"
)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MessageFacts {
    pub(crate) allowance_message: bool,
    pub(crate) sanitized_rate_limit: bool,
    pub(crate) sanitized_limit_zero: bool,
    pub(crate) upgrade_tier: bool,
    pub(crate) retry_in: bool,
    pub(crate) not_supported_for_quota: bool,
    pub(crate) insufficient_authentication_scopes: bool,
    pub(crate) oauth_client_not_authorized: bool,
}

const TEXT_TAIL_CAP: usize = 64;
const QUOTA_ID_ALLOWANCE_PATTERNS: [&[u8]; 4] = [b"Month", b"Per30Days", b"Week", b"PerDay"];

struct ByteTail {
    bytes: VecDeque<u8>,
}

impl ByteTail {
    fn new() -> Self {
        Self {
            bytes: VecDeque::with_capacity(TEXT_TAIL_CAP),
        }
    }

    fn push(&mut self, byte: u8) {
        if self.bytes.len() == TEXT_TAIL_CAP {
            self.bytes.pop_front();
        }
        self.bytes.push_back(byte);
    }

    fn ends_with(&self, pattern: &[u8], insensitive: bool) -> bool {
        if self.bytes.len() < pattern.len() {
            return false;
        }
        let start = self.bytes.len() - pattern.len();
        pattern.iter().enumerate().all(|(offset, &expected)| {
            let actual = self.bytes.get(start + offset).copied().unwrap_or(0);
            if insensitive {
                actual.to_ascii_lowercase() == expected
            } else {
                actual == expected
            }
        })
    }
}

impl MessageFacts {
    /// Scan a complete in-memory classification text through the same
    /// streaming matcher used for over-cap bodies.
    pub(crate) fn scan(text: &str) -> Self {
        let mut scan = MessageScan::new();
        for &byte in text.as_bytes() {
            scan.feed_byte(byte);
        }
        scan.finish()
    }
}

/// Constant-memory matcher for the fixed upstream message patterns. It is
/// intentionally specialized: a general streaming capture-regex engine would
/// be much larger, while the only capture used upstream is whether the first
/// sanitized rate-limit match has exactly `limit: 0`.
#[expect(
    clippy::struct_excessive_bools,
    reason = "scan bits mirror the independent fact fields"
)]
struct MessageScan {
    tail: ByteTail,
    position: u64,
    allowance_prefix_seen: bool,
    allowance_message: bool,
    upgrade_tier: bool,
    retry_in: bool,
    not_supported_for_quota: bool,
    insufficient_authentication_scopes: bool,
    oauth_client_not_authorized: bool,
    unicode_whitespace: UnicodeWhitespaceScan,
    sanitized: SanitizedRateLimitScan,
}

impl MessageScan {
    fn new() -> Self {
        Self {
            tail: ByteTail::new(),
            position: 0,
            allowance_prefix_seen: false,
            allowance_message: false,
            upgrade_tier: false,
            retry_in: false,
            not_supported_for_quota: false,
            insufficient_authentication_scopes: false,
            oauth_client_not_authorized: false,
            unicode_whitespace: UnicodeWhitespaceScan::default(),
            sanitized: SanitizedRateLimitScan::new(),
        }
    }

    fn feed_byte(&mut self, byte: u8) {
        self.tail.push(byte);
        self.upgrade_tier |= self.tail.ends_with(b"Please upgrade your tier", false);
        self.retry_in |= self.tail.ends_with(b"Please retry in", false);
        self.insufficient_authentication_scopes |= self
            .tail
            .ends_with(b"insufficient authentication scopes", true);
        self.oauth_client_not_authorized |=
            self.tail.ends_with(b"oauth client is not authorized", true);
        self.not_supported_for_quota |= self
            .tail
            .ends_with(b"not supported for per-user quota", true)
            || self
                .tail
                .ends_with(b"isn't supported for this request", true)
            || self
                .tail
                .ends_with(b"aren't supported for this request", true);

        if self.line_terminator_at_tail() {
            self.allowance_prefix_seen = false;
        } else {
            self.allowance_prefix_seen |= self.tail.ends_with(b"reached your monthly ", true)
                || self.tail.ends_with(b"reached today's ", true);
            self.allowance_message |= self.allowance_prefix_seen
                && (self.tail.ends_with(b"allowance", true) || self.tail.ends_with(b"limit", true));
        }

        let unicode_whitespace_end = self.unicode_whitespace.feed(byte);
        self.sanitized
            .feed_byte(byte, self.position, unicode_whitespace_end);
        self.position = self.position.saturating_add(1);
    }

    fn line_terminator_at_tail(&self) -> bool {
        self.tail.ends_with(b"\n", false)
            || self.tail.ends_with(b"\r", false)
            || self.tail.ends_with(&[0xE2, 0x80, 0xA8], false)
            || self.tail.ends_with(&[0xE2, 0x80, 0xA9], false)
    }

    fn finish(&mut self) -> MessageFacts {
        let (sanitized_rate_limit, sanitized_limit_zero) = self.sanitized.finish();
        MessageFacts {
            allowance_message: self.allowance_message,
            sanitized_rate_limit,
            sanitized_limit_zero,
            upgrade_tier: self.upgrade_tier,
            retry_in: self.retry_in,
            not_supported_for_quota: self.not_supported_for_quota,
            insufficient_authentication_scopes: self.insufficient_authentication_scopes,
            oauth_client_not_authorized: self.oauth_client_not_authorized,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SanitizedState {
    Prefix {
        index: usize,
        start: u64,
    },
    AfterPrefix {
        start: u64,
    },
    ModelIntro {
        index: usize,
        start: u64,
    },
    ModelStart {
        start: u64,
    },
    ModelToken {
        start: u64,
    },
    EndedSpace {
        start: u64,
    },
    AfterOpen {
        start: u64,
    },
    LimitIntro {
        index: usize,
        start: u64,
    },
    DigitsStart {
        start: u64,
    },
    Digits {
        start: u64,
        exact_zero: bool,
    },
    AfterDigits {
        start: u64,
        exact_zero: bool,
    },
    Unit {
        unit: usize,
        index: usize,
        start: u64,
        exact_zero: bool,
    },
    Per {
        index: usize,
        start: u64,
        exact_zero: bool,
    },
    PeriodStart {
        start: u64,
        exact_zero: bool,
    },
    Period {
        period: usize,
        index: usize,
        start: u64,
        exact_zero: bool,
    },
    Close {
        start: u64,
        exact_zero: bool,
    },
}

impl SanitizedState {
    const fn key(self) -> (u8, usize, usize, bool) {
        match self {
            Self::Prefix { index, .. } => (0, index, 0, false),
            Self::AfterPrefix { .. } => (1, 0, 0, false),
            Self::ModelIntro { index, .. } => (2, index, 0, false),
            Self::ModelStart { .. } => (3, 0, 0, false),
            Self::ModelToken { .. } => (4, 0, 0, false),
            Self::EndedSpace { .. } => (5, 0, 0, false),
            Self::AfterOpen { .. } => (6, 0, 0, false),
            Self::LimitIntro { index, .. } => (7, index, 0, false),
            Self::DigitsStart { .. } => (8, 0, 0, false),
            Self::Digits { exact_zero, .. } => (9, 0, 0, exact_zero),
            Self::AfterDigits { exact_zero, .. } => (10, 0, 0, exact_zero),
            Self::Unit {
                unit,
                index,
                exact_zero,
                ..
            } => (11, unit, index, exact_zero),
            Self::Per {
                index, exact_zero, ..
            } => (12, index, 0, exact_zero),
            Self::PeriodStart { exact_zero, .. } => (13, 0, 0, exact_zero),
            Self::Period {
                period,
                index,
                exact_zero,
                ..
            } => (14, period, index, exact_zero),
            Self::Close { exact_zero, .. } => (15, 0, 0, exact_zero),
        }
    }

    const fn start(self) -> u64 {
        match self {
            Self::Prefix { start, .. }
            | Self::AfterPrefix { start }
            | Self::ModelIntro { start, .. }
            | Self::ModelStart { start }
            | Self::ModelToken { start }
            | Self::EndedSpace { start }
            | Self::AfterOpen { start }
            | Self::LimitIntro { start, .. }
            | Self::DigitsStart { start }
            | Self::Digits { start, .. }
            | Self::AfterDigits { start, .. }
            | Self::Unit { start, .. }
            | Self::Per { start, .. }
            | Self::PeriodStart { start, .. }
            | Self::Period { start, .. }
            | Self::Close { start, .. } => start,
        }
    }
}

/// Streaming NFA for upstream's one capture-bearing message regex:
/// `rate limit exceeded(?: for model \S+)? \((?:limit: (\d+) )?(?:tokens|requests|usage|allowance) per (?:month|day)\)`.
/// Candidates with identical NFA states collapse to their earliest start,
/// preserving leftmost-match semantics without retaining the text.
struct SanitizedRateLimitScan {
    states: Vec<SanitizedState>,
    scratch: Vec<SanitizedState>,
    best: Option<(u64, bool)>,
}

impl SanitizedRateLimitScan {
    const fn new() -> Self {
        Self {
            states: Vec::new(),
            scratch: Vec::new(),
            best: None,
        }
    }

    fn feed_byte(&mut self, byte: u8, position: u64, unicode_whitespace_end: bool) {
        let lower = byte.to_ascii_lowercase();
        let states = std::mem::take(&mut self.states);
        for state in states {
            self.advance(state, lower, byte, unicode_whitespace_end);
        }
        if lower == b'r' {
            Self::push_state(
                &mut self.scratch,
                SanitizedState::Prefix {
                    index: 1,
                    start: position,
                },
            );
        }
        self.states = std::mem::take(&mut self.scratch);
    }

    fn push_state(states: &mut Vec<SanitizedState>, state: SanitizedState) {
        if let Some(existing) = states
            .iter_mut()
            .find(|existing| existing.key() == state.key())
        {
            if state.start() < existing.start() {
                *existing = state;
            }
        } else {
            states.push(state);
        }
    }

    fn push_unit_start(states: &mut Vec<SanitizedState>, lower: u8, start: u64, exact_zero: bool) {
        const UNITS: [&[u8]; 4] = [b"tokens", b"requests", b"usage", b"allowance"];
        for (unit, text) in UNITS.iter().enumerate() {
            if text.first().copied() == Some(lower) {
                Self::push_state(
                    states,
                    SanitizedState::Unit {
                        unit,
                        index: 1,
                        start,
                        exact_zero,
                    },
                );
            }
        }
    }

    fn push_period_start(
        states: &mut Vec<SanitizedState>,
        lower: u8,
        start: u64,
        exact_zero: bool,
    ) {
        const PERIODS: [&[u8]; 2] = [b"month", b"day"];
        for (period, text) in PERIODS.iter().enumerate() {
            if text.first().copied() == Some(lower) {
                Self::push_state(
                    states,
                    SanitizedState::Period {
                        period,
                        index: 1,
                        start,
                        exact_zero,
                    },
                );
            }
        }
    }

    fn advance_literal(
        states: &mut Vec<SanitizedState>,
        literal: &[u8],
        index: usize,
        lower: u8,
        continue_state: impl FnOnce(usize) -> SanitizedState,
        complete_state: impl FnOnce() -> SanitizedState,
    ) {
        if literal.get(index).copied() != Some(lower) {
            return;
        }
        if index + 1 == literal.len() {
            Self::push_state(states, complete_state());
        } else {
            Self::push_state(states, continue_state(index + 1));
        }
    }

    fn advance(
        &mut self,
        state: SanitizedState,
        lower: u8,
        byte: u8,
        unicode_whitespace_end: bool,
    ) {
        match state {
            SanitizedState::Prefix { .. }
            | SanitizedState::AfterPrefix { .. }
            | SanitizedState::ModelIntro { .. }
            | SanitizedState::ModelStart { .. }
            | SanitizedState::ModelToken { .. }
            | SanitizedState::EndedSpace { .. } => {
                self.advance_prefix(state, lower, byte, unicode_whitespace_end);
            }
            SanitizedState::AfterOpen { .. }
            | SanitizedState::LimitIntro { .. }
            | SanitizedState::DigitsStart { .. }
            | SanitizedState::Digits { .. }
            | SanitizedState::AfterDigits { .. }
            | SanitizedState::Unit { .. } => {
                self.advance_capture(state, lower, byte);
            }
            SanitizedState::Per { .. }
            | SanitizedState::PeriodStart { .. }
            | SanitizedState::Period { .. }
            | SanitizedState::Close { .. } => {
                self.advance_period(state, lower);
            }
        }
    }

    fn advance_prefix(
        &mut self,
        state: SanitizedState,
        lower: u8,
        byte: u8,
        unicode_whitespace_end: bool,
    ) {
        const PREFIX: &[u8] = b"rate limit exceeded";
        const MODEL_INTRO: &[u8] = b" for model ";
        let states = &mut self.scratch;
        match state {
            SanitizedState::Prefix { index, start } => Self::advance_literal(
                states,
                PREFIX,
                index,
                lower,
                |next| SanitizedState::Prefix { index: next, start },
                || SanitizedState::AfterPrefix { start },
            ),
            SanitizedState::AfterPrefix { start } => {
                if lower == b' ' {
                    Self::push_state(states, SanitizedState::EndedSpace { start });
                    Self::push_state(states, SanitizedState::ModelIntro { index: 1, start });
                }
            }
            SanitizedState::ModelIntro { index, start } => Self::advance_literal(
                states,
                MODEL_INTRO,
                index,
                lower,
                |next| SanitizedState::ModelIntro { index: next, start },
                || SanitizedState::ModelStart { start },
            ),
            SanitizedState::ModelStart { start } => {
                if !is_ascii_js_whitespace(byte) && !unicode_whitespace_end {
                    Self::push_state(states, SanitizedState::ModelToken { start });
                }
            }
            SanitizedState::ModelToken { start } => {
                if byte == b' ' {
                    Self::push_state(states, SanitizedState::EndedSpace { start });
                } else if !is_ascii_js_whitespace(byte) && !unicode_whitespace_end {
                    Self::push_state(states, SanitizedState::ModelToken { start });
                }
            }
            SanitizedState::EndedSpace { start } if lower == b'(' => {
                Self::push_state(states, SanitizedState::AfterOpen { start });
            }
            _ => {}
        }
    }

    fn advance_capture(&mut self, state: SanitizedState, lower: u8, byte: u8) {
        const LIMIT_INTRO: &[u8] = b"limit: ";
        const UNITS: [&[u8]; 4] = [b"tokens", b"requests", b"usage", b"allowance"];
        let states = &mut self.scratch;
        match state {
            SanitizedState::AfterOpen { start } => {
                if lower == b'l' {
                    Self::push_state(states, SanitizedState::LimitIntro { index: 1, start });
                }
                Self::push_unit_start(states, lower, start, false);
            }
            SanitizedState::LimitIntro { index, start } => Self::advance_literal(
                states,
                LIMIT_INTRO,
                index,
                lower,
                |next| SanitizedState::LimitIntro { index: next, start },
                || SanitizedState::DigitsStart { start },
            ),
            SanitizedState::DigitsStart { start } => {
                if byte.is_ascii_digit() {
                    Self::push_state(
                        states,
                        SanitizedState::Digits {
                            start,
                            exact_zero: byte == b'0',
                        },
                    );
                }
            }
            SanitizedState::Digits { start, exact_zero } => {
                if byte.is_ascii_digit() {
                    Self::push_state(
                        states,
                        SanitizedState::Digits {
                            start,
                            exact_zero: false,
                        },
                    );
                } else if byte == b' ' {
                    Self::push_state(states, SanitizedState::AfterDigits { start, exact_zero });
                }
            }
            SanitizedState::AfterDigits { start, exact_zero } => {
                Self::push_unit_start(states, lower, start, exact_zero);
            }
            SanitizedState::Unit {
                unit,
                index,
                start,
                exact_zero,
            } => {
                let Some(literal) = UNITS.get(unit).copied() else {
                    return;
                };
                Self::advance_literal(
                    states,
                    literal,
                    index,
                    lower,
                    |next| SanitizedState::Unit {
                        unit,
                        index: next,
                        start,
                        exact_zero,
                    },
                    || SanitizedState::Per {
                        index: 0,
                        start,
                        exact_zero,
                    },
                );
            }
            _ => {}
        }
    }

    fn advance_period(&mut self, state: SanitizedState, lower: u8) {
        const PER: &[u8] = b" per ";
        const PERIODS: [&[u8]; 2] = [b"month", b"day"];
        match state {
            SanitizedState::Per {
                index,
                start,
                exact_zero,
            } => Self::advance_literal(
                &mut self.scratch,
                PER,
                index,
                lower,
                |next| SanitizedState::Per {
                    index: next,
                    start,
                    exact_zero,
                },
                || SanitizedState::PeriodStart { start, exact_zero },
            ),
            SanitizedState::PeriodStart { start, exact_zero } => {
                Self::push_period_start(&mut self.scratch, lower, start, exact_zero);
            }
            SanitizedState::Period {
                period,
                index,
                start,
                exact_zero,
            } => {
                let Some(literal) = PERIODS.get(period).copied() else {
                    return;
                };
                Self::advance_literal(
                    &mut self.scratch,
                    literal,
                    index,
                    lower,
                    |next| SanitizedState::Period {
                        period,
                        index: next,
                        start,
                        exact_zero,
                    },
                    || SanitizedState::Close { start, exact_zero },
                );
            }
            SanitizedState::Close { start, exact_zero } => {
                self.complete_match(start, exact_zero, lower);
            }
            _ => {}
        }
    }

    fn complete_match(&mut self, start: u64, exact_zero: bool, lower: u8) {
        if lower != b')' {
            return;
        }
        let replace = self.best.is_none_or(|(best_start, best_zero)| {
            start < best_start || (start == best_start && exact_zero && !best_zero)
        });
        if replace {
            self.best = Some((start, exact_zero));
        }
    }

    fn finish(&self) -> (bool, bool) {
        self.best.map_or((false, false), |(_, zero)| (true, zero))
    }
}

const fn is_ascii_js_whitespace(byte: u8) -> bool {
    matches!(byte, b'\t' | b'\n' | 0x0B | 0x0C | b'\r' | b' ')
}

/// Whether the wire body itself is JSON or an SSE-like text body whose
/// first `data:` line upstream extracts before `JSON.parse`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputMode {
    Undecided,
    Json,
    Sse,
}

/// Feed the exact JSON text upstream would parse into the streaming
/// extractor. SSE input keeps only the first `data:` payload and ignores all
/// later frames; no line or payload is materialized as a whole.
struct ErrorInputScanner {
    mode: InputMode,
    json: ErrorJsonScanner,
    body_scan: MessageScan,
    /// Bytes of one possibly multi-byte UTF-8 character at the start of
    /// the body. Upstream decodes the body before `trim()`, so a split
    /// Unicode whitespace character must not decide the input mode early.
    prefix_pending: Vec<u8>,
    at_line_start: bool,
    data_prefix: usize,
    in_data: bool,
    data_done: bool,
}

impl ErrorInputScanner {
    fn new() -> Self {
        Self {
            mode: InputMode::Undecided,
            json: ErrorJsonScanner::new(),
            body_scan: MessageScan::new(),
            prefix_pending: Vec::new(),
            at_line_start: true,
            data_prefix: 0,
            in_data: false,
            data_done: false,
        }
    }

    fn feed(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.body_scan.feed_byte(byte);
        }
        if self.mode == InputMode::Json {
            self.json.feed(bytes);
            return;
        }
        for &byte in bytes {
            self.feed_byte(byte);
        }
    }

    fn feed_byte(&mut self, byte: u8) {
        if self.mode == InputMode::Undecided {
            self.prefix_pending.push(byte);
            if self.prefix_character_incomplete() {
                return;
            }
            self.resolve_prefix_character();
            return;
        }
        if self.mode == InputMode::Json {
            self.json.feed(&[byte]);
        } else {
            self.feed_sse_byte(byte);
        }
    }

    /// Whether the pending leading bytes cannot yet decide whether they
    /// form one whitespace character. Valid UTF-8 sequences are at most
    /// four bytes; invalid input is a non-whitespace replacement character
    /// upstream and becomes decidable once its sequence length is known.
    fn prefix_character_incomplete(&self) -> bool {
        let Some(&first) = self.prefix_pending.first() else {
            return false;
        };
        let expected = match first {
            0xc2..=0xdf => 2,
            0xe0..=0xef => 3,
            0xf0..=0xf4 => 4,
            _ => 1,
        };
        self.prefix_pending.len() < expected
    }

    /// Consume one complete leading character. ECMAScript whitespace is
    /// trim input and never reaches the JSON/SSE extractor; the first
    /// other character selects upstream's JSON versus SSE-line path.
    fn resolve_prefix_character(&mut self) {
        let pending = std::mem::take(&mut self.prefix_pending);
        if std::str::from_utf8(&pending)
            .ok()
            .and_then(|text| text.chars().next())
            .is_some_and(is_js_whitespace)
        {
            return;
        }
        if pending.first() == Some(&b'{') || pending.first() == Some(&b'[') {
            self.mode = InputMode::Json;
            self.json.feed(&pending);
        } else {
            self.mode = InputMode::Sse;
            for byte in pending {
                self.feed_sse_byte(byte);
            }
        }
    }

    fn feed_sse_byte(&mut self, byte: u8) {
        if self.data_done {
            return;
        }
        if self.in_data {
            if byte == b'\n' {
                self.in_data = false;
                self.data_done = true;
            } else {
                self.json.feed(&[byte]);
            }
            return;
        }
        if self.at_line_start {
            let Some(&expected) = b"data:".get(self.data_prefix) else {
                self.at_line_start = false;
                self.data_prefix = 0;
                return;
            };
            if byte == expected {
                self.data_prefix += 1;
                self.in_data = self.data_prefix == b"data:".len();
                return;
            }
            self.at_line_start = false;
            self.data_prefix = 0;
        }
        if byte == b'\n' {
            self.at_line_start = true;
            self.data_prefix = 0;
        }
    }

    fn finish(mut self) -> ErrorJsonFacts {
        if self.mode == InputMode::Undecided && !self.prefix_pending.is_empty() {
            // An incomplete trailing sequence decodes as U+FFFD upstream:
            // non-whitespace input that cannot be JSON.
            self.mode = InputMode::Sse;
            let pending = std::mem::take(&mut self.prefix_pending);
            for byte in pending {
                self.feed_sse_byte(byte);
            }
        }
        let mut facts = self.json.finish();
        facts.body_facts = self.body_scan.finish();
        facts
    }
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "JSON validity, matched detail state and null sequencing are independent scanner facts"
)]
struct ErrorJsonScanner {
    state: State,
    stack: Vec<Container>,
    string: Option<OpenString>,
    primitive: Option<OpenPrimitive>,
    invalid: bool,
    facts: ErrorJsonFacts,
    error_info_detail_seen: bool,
    quota_detail_seen: bool,
    details_null_type_error: bool,
    violation_null_type_error: bool,
    edge_whitespace: [u8; 3],
    edge_whitespace_len: u8,
}

impl ErrorJsonScanner {
    fn new() -> Self {
        Self {
            state: State::Start,
            stack: Vec::new(),
            string: None,
            primitive: None,
            invalid: false,
            facts: ErrorJsonFacts {
                valid: false,
                message: None,
                reason: None,
                quota_allowance: false,
                quota_limit_zero: false,
                shape_error: None,
                message_facts: MessageFacts::default(),
                body_facts: MessageFacts::default(),
            },
            error_info_detail_seen: false,
            quota_detail_seen: false,
            details_null_type_error: false,
            violation_null_type_error: false,
            edge_whitespace: [0; 3],
            edge_whitespace_len: 0,
        }
    }

    /// Feed one chunk. Once input is known invalid the scanner remains a
    /// constant-memory sink; the caller still drains the wire for EOF and
    /// cancellation semantics.
    fn feed(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            if self.invalid {
                break;
            }
            while !self.step(byte) {}
        }
    }

    fn finish(mut self) -> ErrorJsonFacts {
        if self.string.is_some()
            || !self.stack.is_empty()
            || self.state == State::Start
            || self.edge_whitespace_len != 0
        {
            self.invalid = true;
        }
        if self.primitive.is_some() {
            self.finish_primitive();
        }
        self.facts.valid = !self.invalid && self.state == State::End;
        self.facts.shape_error = if self.details_null_type_error {
            Some(ErrorShapeError::DetailType)
        } else if self.violation_null_type_error {
            Some(ErrorShapeError::QuotaId)
        } else {
            None
        };
        self.facts
    }

    /// Returns whether the byte was consumed; `false` requests one
    /// reprocessing step for a delimiter that closed a primitive.
    fn step(&mut self, byte: u8) -> bool {
        if self.edge_whitespace_len != 0 {
            self.step_edge_whitespace(byte);
            return true;
        }
        if self.string.is_some() {
            return self.step_string(byte);
        }
        if self.primitive.is_some() {
            return self.step_primitive(byte);
        }
        if is_json_whitespace(byte) {
            return true;
        }
        if matches!(byte, 0x0B | 0x0C) && matches!(self.state, State::Start | State::End) {
            return true;
        }
        if byte >= 0x80 {
            self.start_edge_whitespace(byte);
            return true;
        }
        match self.state {
            State::Start | State::Value => self.start_value(byte),
            State::ObjectKey { allow_end } => {
                if byte == b'"' {
                    self.string = Some(OpenString::new(true, Capture::None));
                } else if byte == b'}' && allow_end {
                    self.close_container();
                } else {
                    self.invalid = true;
                }
                true
            }
            State::ObjectColon => {
                if byte == b':' {
                    self.state = State::Value;
                } else {
                    self.invalid = true;
                }
                true
            }
            State::ObjectAfterValue => {
                if byte == b',' {
                    self.state = State::ObjectKey { allow_end: false };
                } else if byte == b'}' {
                    self.close_container();
                } else {
                    self.invalid = true;
                }
                true
            }
            State::ArrayValue { allow_end } => {
                if byte == b']' && allow_end {
                    self.close_container();
                    true
                } else {
                    self.state = State::Value;
                    false
                }
            }
            State::ArrayAfterValue => {
                if byte == b',' {
                    self.state = State::Value;
                } else if byte == b']' {
                    self.close_container();
                } else {
                    self.invalid = true;
                }
                true
            }
            State::End => {
                self.invalid = true;
                true
            }
        }
    }

    fn start_edge_whitespace(&mut self, byte: u8) {
        if !matches!(self.state, State::Start | State::End)
            || unicode_whitespace_status(&[byte]) != UnicodeWhitespaceStatus::Pending
        {
            self.invalid = true;
            return;
        }
        self.edge_whitespace[0] = byte;
        self.edge_whitespace_len = 1;
    }

    fn step_edge_whitespace(&mut self, byte: u8) {
        let len = usize::from(self.edge_whitespace_len);
        if len >= self.edge_whitespace.len() {
            self.invalid = true;
            self.edge_whitespace_len = 0;
            return;
        }
        let Some(slot) = self.edge_whitespace.get_mut(len) else {
            self.invalid = true;
            self.edge_whitespace_len = 0;
            return;
        };
        *slot = byte;
        let len = len + 1;
        let bytes = self.edge_whitespace.get(..len).unwrap_or(&[]);
        match unicode_whitespace_status(bytes) {
            UnicodeWhitespaceStatus::Complete => self.edge_whitespace_len = 0,
            UnicodeWhitespaceStatus::Pending => {
                self.edge_whitespace_len = u8::try_from(len).unwrap_or(0);
            }
            UnicodeWhitespaceStatus::Invalid => {
                self.invalid = true;
                self.edge_whitespace_len = 0;
            }
        }
    }

    fn start_value(&mut self, byte: u8) -> bool {
        match byte {
            b'{' => {
                self.push_container(ContainerKind::Object);
                self.state = State::ObjectKey { allow_end: true };
            }
            b'[' => {
                self.push_container(ContainerKind::Array);
                self.state = State::ArrayValue { allow_end: true };
            }
            b'"' => {
                let capture = self.capture_for_value();
                self.string = Some(OpenString::new(false, capture));
            }
            b'0'..=b'9' | b'-' | b'a'..=b'z' => {
                let capture = self.capture_for_value();
                let mut scan = JsonPrimitiveScan::new();
                scan.feed(byte);
                self.primitive = Some(OpenPrimitive { capture, scan });
            }
            _ => self.invalid = true,
        }
        true
    }

    fn push_container(&mut self, kind: ContainerKind) {
        if self.stack.len() >= MAX_DEPTH {
            self.invalid = true;
            return;
        }
        let segment = self.stack.last().and_then(|parent| {
            (parent.kind == ContainerKind::Object)
                .then_some(parent.key)
                .flatten()
        });
        let path = self.path_segments();
        let extraction_active = self.extraction_active();
        let capture = self.capture_for_value();
        let parent_type_tail = self.stack.last().is_some_and(|parent| {
            parent.kind == ContainerKind::Array && parent.type_tail.is_some()
        });
        let type_tail = (kind == ContainerKind::Array
            && (capture == Capture::DetailType || parent_type_tail))
            .then(|| ArrayTypeTail {
                root: capture == Capture::DetailType,
                ..ArrayTypeTail::default()
            });
        let array_role = if kind == ContainerKind::Array && extraction_active {
            let parent = self.stack.last();
            match (
                parent.map(|container| container.kind),
                parent.and_then(|container| container.key),
                path.as_slice(),
            ) {
                (Some(ContainerKind::Object), Some(Key::Details), [Key::Error]) => {
                    Some(ArrayRole::Details)
                }
                (
                    Some(ContainerKind::Object),
                    Some(Key::Violations),
                    [Key::Error, Key::Details],
                ) => Some(ArrayRole::Violations),
                _ => None,
            }
        } else {
            None
        };
        let direct_detail_element = self
            .stack
            .last()
            .is_some_and(|parent| parent.array_role == Some(ArrayRole::Details));
        let direct_violation_element = self
            .stack
            .last()
            .is_some_and(|parent| parent.array_role == Some(ArrayRole::Violations));
        let detail = (extraction_active && kind == ContainerKind::Object && direct_detail_element)
            .then(DetailScan::default);
        let violation =
            (extraction_active && kind == ContainerKind::Object && direct_violation_element)
                .then(ViolationScan::default);
        self.stack.push(Container {
            kind,
            key: None,
            segment,
            next_index: 0,
            seen_keys: 0,
            array_role,
            detail,
            violation,
            type_tail,
        });
    }

    fn close_container(&mut self) {
        let Some(container) = self.stack.pop() else {
            self.invalid = true;
            return;
        };
        let type_tail = container
            .type_tail
            .as_ref()
            .map_or((false, false, false), |tail| {
                (tail.root, tail.error_info, tail.quota_failure)
            });
        if let Some(violation) = container.violation {
            self.complete_violation(violation);
        }
        if let Some(detail) = container.detail {
            self.complete_detail(detail);
        }
        let (root, error_info, quota_failure) = type_tail;
        if root && let Some(detail) = self.nearest_detail() {
            detail.error_info_type = error_info;
            detail.quota_failure_type = quota_failure;
        }
        self.record_type_tail_value(error_info, quota_failure);
        self.after_value();
    }

    fn after_value(&mut self) {
        let Some(parent) = self.stack.last_mut() else {
            self.state = State::End;
            return;
        };
        parent.key = None;
        if parent.kind == ContainerKind::Array {
            parent.next_index = parent.next_index.saturating_add(1);
        }
        self.state = match parent.kind {
            ContainerKind::Object => State::ObjectAfterValue,
            ContainerKind::Array => State::ArrayAfterValue,
        };
    }

    fn path_segments(&self) -> Vec<Key> {
        self.stack
            .iter()
            .filter_map(|container| container.segment)
            .collect()
    }

    /// Upstream uses only the first item of a top-level JSON array body.
    fn extraction_active(&self) -> bool {
        self.stack
            .first()
            .is_none_or(|root| root.kind != ContainerKind::Array || root.next_index == 0)
    }

    fn capture_for_value(&self) -> Capture {
        if !self.extraction_active() {
            return Capture::None;
        }
        let Some(parent) = self.stack.last() else {
            return Capture::None;
        };
        if parent.kind != ContainerKind::Object {
            return Capture::None;
        }
        let path = self.path_segments();
        match (parent.key, path.as_slice()) {
            (Some(Key::Message), [Key::Error]) => Capture::ErrorMessage,
            (Some(Key::Type), [Key::Error, Key::Details]) => Capture::DetailType,
            (Some(Key::Reason), [Key::Error, Key::Details]) => Capture::DetailReason,
            (Some(Key::QuotaId), [Key::Error, Key::Details, Key::Violations]) => {
                Capture::ViolationQuotaId
            }
            (Some(Key::QuotaValue), [Key::Error, Key::Details, Key::Violations]) => {
                Capture::ViolationQuotaValue
            }
            _ => Capture::None,
        }
    }

    fn step_string(&mut self, byte: u8) -> bool {
        let Some(mut open) = self.string.take() else {
            self.invalid = true;
            return true;
        };
        let mut closed = false;
        match open.escape {
            Escape::None => match byte {
                b'"' => closed = true,
                b'\\' => open.escape = Escape::Start,
                0..=0x1F => self.invalid = true,
                _ => {
                    open.flush_pending_surrogate();
                    open.push_byte(byte);
                }
            },
            Escape::Start => {
                match byte {
                    b'"' => open.push_decoded_char('"'),
                    b'\\' => open.push_decoded_char('\\'),
                    b'/' => open.push_decoded_char('/'),
                    b'b' => open.push_decoded_char('\u{0008}'),
                    b'f' => open.push_decoded_char('\u{000C}'),
                    b'n' => open.push_decoded_char('\n'),
                    b'r' => open.push_decoded_char('\r'),
                    b't' => open.push_decoded_char('\t'),
                    b'u' => {
                        open.escape = Escape::Unicode {
                            value: 0,
                            digits: 0,
                        };
                        self.string = Some(open);
                        return true;
                    }
                    _ => self.invalid = true,
                }
                open.escape = Escape::None;
            }
            Escape::Unicode { mut value, digits } => {
                let Some(digit) = char::from(byte).to_digit(16) else {
                    self.invalid = true;
                    self.string = Some(open);
                    return true;
                };
                value = (value << 4) | digit;
                if digits + 1 == 4 {
                    open.push_unicode_unit(value);
                    open.escape = Escape::None;
                } else {
                    open.escape = Escape::Unicode {
                        value,
                        digits: digits + 1,
                    };
                }
            }
        }
        if closed {
            self.finish_string(open);
        } else {
            self.string = Some(open);
        }
        true
    }

    fn finish_string(&mut self, open: OpenString) {
        let key = open.key;
        let capture = open.capture;
        let (text, message_facts) = open.finish();
        if key {
            let parsed = if text.truncated {
                Key::Other
            } else {
                Key::parse(&text.text)
            };
            let mut duplicate = false;
            if let Some(container) = self.stack.last_mut() {
                let bit = parsed.bit();
                duplicate = bit != 0 && container.seen_keys & bit != 0;
                container.seen_keys |= bit;
                container.key = Some(parsed);
                self.state = State::ObjectColon;
            } else {
                self.invalid = true;
            }
            if duplicate {
                self.reset_duplicate_key(parsed);
            }
            return;
        }
        let type_error_info = text.tail.ends_with(b"google.rpc.ErrorInfo", false);
        let type_quota_failure = text.tail.ends_with(b"google.rpc.QuotaFailure", false);
        self.record_text(capture, text, message_facts);
        self.record_type_tail_value(type_error_info, type_quota_failure);
        self.after_value();
    }

    fn step_primitive(&mut self, byte: u8) -> bool {
        if matches!(byte, b',' | b'}' | b']') || is_json_whitespace(byte) {
            self.finish_primitive();
            return false;
        }
        let Some(primitive) = &mut self.primitive else {
            self.invalid = true;
            return true;
        };
        primitive.scan.feed(byte);
        true
    }

    fn finish_primitive(&mut self) {
        let Some(primitive) = self.primitive.take() else {
            return;
        };
        let null_literal = primitive.scan.null_literal;
        let (valid, zero) = primitive.scan.finish();
        if !valid {
            self.invalid = true;
            return;
        }
        if null_literal {
            self.record_null_array_element();
        }
        if primitive.capture == Capture::ViolationQuotaValue {
            self.record_quota_value_zero(zero);
        }
        self.record_type_tail_value(false, false);
        self.after_value();
    }

    fn record_null_array_element(&mut self) {
        if !self.extraction_active() {
            return;
        }
        let role = self.stack.last().and_then(|parent| parent.array_role);
        match role {
            Some(ArrayRole::Details) => {
                if !self.error_info_detail_seen || !self.quota_detail_seen {
                    self.details_null_type_error = true;
                }
            }
            Some(ArrayRole::Violations) => {
                if let Some(detail) = self.nearest_detail()
                    && !detail.selected_is_allowance
                {
                    detail.null_before_allowance = true;
                }
            }
            None => {}
        }
    }

    fn record_type_tail_value(&mut self, error_info: bool, quota_failure: bool) {
        let Some(parent) = self.stack.last_mut() else {
            return;
        };
        if parent.kind == ContainerKind::Array
            && let Some(tail) = parent.type_tail.as_mut()
        {
            tail.error_info = error_info;
            tail.quota_failure = quota_failure;
        }
    }

    fn reset_duplicate_key(&mut self, key: Key) {
        let path = self.path_segments();
        if key == Key::Error && path.is_empty() && self.extraction_active() {
            self.reset_error_extraction();
        }
        if path == [Key::Error] {
            match key {
                Key::Message => {
                    self.facts.message = None;
                    self.facts.message_facts = MessageFacts::default();
                }
                Key::Details => self.reset_details_extraction(),
                _ => {}
            }
        }
        let Some(container) = self.stack.last_mut() else {
            return;
        };
        if let Some(detail) = container.detail.as_mut() {
            match key {
                Key::Type => {
                    detail.error_info_type = false;
                    detail.quota_failure_type = false;
                }
                Key::Reason => detail.reason = None,
                Key::Violations => {
                    detail.selected_violation = None;
                    detail.selected_is_allowance = false;
                    detail.null_before_allowance = false;
                }
                _ => {}
            }
        }
        if let Some(violation) = container.violation.as_mut() {
            match key {
                Key::QuotaId => violation.quota_id_allowance = false,
                Key::QuotaValue => violation.quota_limit_zero = false,
                _ => {}
            }
        }
    }

    fn reset_error_extraction(&mut self) {
        self.facts.message = None;
        self.facts.message_facts = MessageFacts::default();
        self.reset_details_extraction();
    }

    fn reset_details_extraction(&mut self) {
        self.facts.reason = None;
        self.facts.quota_allowance = false;
        self.facts.quota_limit_zero = false;
        self.error_info_detail_seen = false;
        self.quota_detail_seen = false;
        self.details_null_type_error = false;
        self.violation_null_type_error = false;
    }

    fn record_text(
        &mut self,
        capture: Capture,
        text: ScannedText,
        message_facts: Option<MessageFacts>,
    ) {
        match capture {
            Capture::ErrorMessage => {
                self.facts.message_facts = message_facts.unwrap_or_default();
                self.facts.message = Some(text);
            }
            Capture::DetailType => {
                if let Some(detail) = self.nearest_detail() {
                    detail.error_info_type = text.tail.ends_with(b"google.rpc.ErrorInfo", false);
                    detail.quota_failure_type =
                        text.tail.ends_with(b"google.rpc.QuotaFailure", false);
                }
            }
            Capture::DetailReason => {
                if !text.truncated
                    && let Some(detail) = self.nearest_detail()
                {
                    detail.reason = Some(text.text);
                }
            }
            Capture::ViolationQuotaId => {
                if let Some(violation) = self.nearest_violation() {
                    violation.quota_id_allowance = text.quota_id_allowance;
                }
            }
            Capture::ViolationQuotaValue => {
                if let Some(violation) = self.nearest_violation() {
                    violation.quota_limit_zero = text.quota_limit_zero;
                }
            }
            Capture::None => {}
        }
    }

    fn record_quota_value_zero(&mut self, zero: bool) {
        if let Some(violation) = self.nearest_violation() {
            violation.quota_limit_zero = zero;
        }
    }

    fn nearest_detail(&mut self) -> Option<&mut DetailScan> {
        self.stack
            .iter_mut()
            .rev()
            .find_map(|container| container.detail.as_mut())
    }

    fn nearest_violation(&mut self) -> Option<&mut ViolationScan> {
        self.stack
            .iter_mut()
            .rev()
            .find_map(|container| container.violation.as_mut())
    }

    fn complete_violation(&mut self, violation: ViolationScan) {
        let allowance = violation.quota_id_allowance;
        let first_element = self
            .stack
            .last()
            .is_some_and(|parent| parent.next_index == 0);
        if let Some(detail) = self.nearest_detail() {
            let replace = if allowance {
                detail.selected_violation.is_none() || !detail.selected_is_allowance
            } else {
                detail.selected_violation.is_none() && first_element
            };
            if replace {
                detail.selected_violation = Some(violation);
                detail.selected_is_allowance = allowance;
            }
        }
    }

    fn complete_detail(&mut self, detail: DetailScan) {
        if detail.error_info_type && !self.error_info_detail_seen {
            self.error_info_detail_seen = true;
            if let Some(reason) = detail.reason {
                self.facts.reason = Some(reason);
            }
        }
        if !detail.quota_failure_type || self.quota_detail_seen {
            return;
        }
        self.quota_detail_seen = true;
        self.violation_null_type_error = detail.null_before_allowance;
        let Some(violation) = detail.selected_violation else {
            return;
        };
        self.facts.quota_allowance = violation.quota_id_allowance;
        self.facts.quota_limit_zero = violation.quota_limit_zero;
    }
}

pub(crate) fn quota_id_is_allowance(quota_id: &str) -> bool {
    static QUOTA_ID_ALLOWANCE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(r"Month|Per30Days|Week|PerDay").ok());
    QUOTA_ID_ALLOWANCE
        .as_ref()
        .is_some_and(|regex| regex.is_match(quota_id))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan_chunks(body: &str, size: usize) -> ErrorJsonFacts {
        let mut scanner = ErrorInputScanner::new();
        for chunk in body.as_bytes().chunks(size.max(1)) {
            scanner.feed(chunk);
        }
        scanner.finish()
    }

    #[test]
    fn scanner_extracts_padded_quota_facts() {
        let body = format!(
            "{{\"error\":{{\"message\":\"daily quota\",{}\"details\":[{{\"@type\":\"type.googleapis.com/google.rpc.QuotaFailure\",\"violations\":[{{\"quotaId\":\"GenerateRequestsPerDayPerUserPerProject\",\"quotaValue\":\"5\"}}]}}]}}}}",
            " ".repeat(65_536)
        );
        for size in [1, 17, 65_536] {
            let facts = scan_chunks(&body, size);
            assert!(facts.valid, "size {size}");
            assert_eq!(
                facts.message.as_ref().map(|message| message.text.as_str()),
                Some("daily quota"),
                "size {size}"
            );
            assert!(facts.quota_allowance, "size {size}");
            assert!(!facts.quota_limit_zero, "size {size}");
        }
    }

    #[test]
    fn message_facts_match_sanitized_rate_limit_capture_semantics() {
        let zero = MessageFacts::scan("RATE LIMIT EXCEEDED (LIMIT: 0 requests per day)");
        assert!(zero.sanitized_rate_limit);
        assert!(zero.sanitized_limit_zero);

        let nonzero = MessageFacts::scan("rate limit exceeded (limit: 5 requests per day)");
        assert!(nonzero.sanitized_rate_limit);
        assert!(!nonzero.sanitized_limit_zero);

        let multiple_zeroes =
            MessageFacts::scan("rate limit exceeded (limit: 00 requests per day)");
        assert!(multiple_zeroes.sanitized_rate_limit);
        assert!(!multiple_zeroes.sanitized_limit_zero);

        let model =
            MessageFacts::scan("rate limit exceeded for model gemini-4-hydrogen (usage per month)");
        assert!(model.sanitized_rate_limit);
        assert!(!model.sanitized_limit_zero);

        // `exec` reports the capture of the leftmost overall match. A later
        // zero-limit match must not reinterpret an earlier nonzero match.
        let leftmost_nonzero = MessageFacts::scan(
            "rate limit exceeded (limit: 5 requests per day) rate limit exceeded (limit: 0 requests per day)",
        );
        assert!(leftmost_nonzero.sanitized_rate_limit);
        assert!(!leftmost_nonzero.sanitized_limit_zero);

        let malformed_first = MessageFacts::scan(
            "rate limit exceeded badly rate limit exceeded (limit: 0 requests per day)",
        );
        assert!(malformed_first.sanitized_rate_limit);
        assert!(malformed_first.sanitized_limit_zero);
        let unicode_model =
            MessageFacts::scan("rate limit exceeded for model gemini-π (usage per month)");
        assert!(unicode_model.sanitized_rate_limit);

        let line_separator_model =
            MessageFacts::scan("rate limit exceeded for model gemini-\u{2028} (usage per month)");
        assert!(!line_separator_model.sanitized_rate_limit);

        let nbsp_model =
            MessageFacts::scan("rate limit exceeded for model gemini-\u{a0} (usage per month)");
        assert!(!nbsp_model.sanitized_rate_limit);
    }

    #[test]
    fn message_facts_cross_the_display_cap() {
        let long_message = format!(
            "{} reached your monthly Google AI Ultra allowance in third-party apps.",
            "x".repeat(MESSAGE_CAP + 100)
        );
        assert!(MessageFacts::scan(&long_message).allowance_message);

        let body = format!("{{\"error\":{{\"message\":\"{long_message}\"}}}}");
        let facts = scan_chunks(&body, 17);
        assert!(facts.valid);
        assert!(
            facts
                .message
                .as_ref()
                .is_some_and(|message| message.truncated)
        );
        assert!(facts.message_facts.allowance_message);
    }

    #[test]
    fn scanner_combines_escaped_surrogate_pairs() {
        let body = "{\"error\":{\"message\":\"\\ud83d\\ude00 ok\"}}";
        let mut scanner = ErrorInputScanner::new();
        scanner.feed(body.as_bytes());
        let facts = scanner.finish();
        assert!(facts.valid);
        assert_eq!(
            facts.message.as_ref().map(|message| message.text.as_str()),
            Some("😀 ok")
        );
    }

    #[test]
    fn scanner_rejects_form_feed_inside_json() {
        let body = "{\"error\":\u{c}{\"message\":\"bad\"}}";
        let mut scanner = ErrorInputScanner::new();
        scanner.feed(body.as_bytes());
        assert!(!scanner.finish().valid);
    }

    #[test]
    fn scanner_treats_split_unicode_whitespace_as_json_prefix() {
        let body = "\u{feff}\u{2000}{\"error\":{\"message\":\"unicode\"}}";
        let mut scanner = ErrorInputScanner::new();
        for byte in body.as_bytes() {
            scanner.feed(&[*byte]);
        }
        let facts = scanner.finish();
        assert!(facts.valid);
        assert_eq!(
            facts.message.as_ref().map(|message| message.text.as_str()),
            Some("unicode")
        );
    }

    #[test]
    fn scanner_extracts_only_first_sse_data_payload() {
        let body = concat!(
            "event: step.start\n",
            "data: {\"event_type\":\"step.start\"}\n\n",
            "event: error\n",
            "data: {\"error\":{\"message\":\"ignored\"}}\n\n"
        );
        let non_error_facts = scan_chunks(body, 3);
        assert!(non_error_facts.valid);
        assert!(non_error_facts.message.is_none());

        let error_body = concat!(
            "event: error\n",
            "data: {\"error\":{\"message\":\"Permission denied.\",\"details\":[{\"@type\":\"type.googleapis.com/google.rpc.ErrorInfo\",\"reason\":\"SERVICE_DISABLED\"}]}}\n\n",
            "event: error\n",
            "data: {\"error\":{\"message\":\"ignored\"}}\n\n"
        );
        let error_facts = scan_chunks(error_body, 2);
        assert!(error_facts.valid);
        assert_eq!(
            error_facts
                .message
                .as_ref()
                .map(|message| message.text.as_str()),
            Some("Permission denied.")
        );
        assert_eq!(error_facts.reason.as_deref(), Some("SERVICE_DISABLED"));
    }

    #[test]
    fn scanner_quota_selection_scans_every_violation() {
        let mut violations = Vec::new();
        for index in 0..17 {
            violations.push(format!(
                "{{\"quotaId\":\"GenerateRequestsPerMinutePerUser\",\"quotaValue\":\"{index}\"}}"
            ));
        }
        violations.push(String::from(
            "{\"quotaId\":\"GenerateRequestsPerDayPerUserPerProject\",\"quotaValue\":\"7\"}",
        ));
        let body = format!(
            "{{\"error\":{{\"message\":\"quota\",\"details\":[{{\"@type\":\"type.googleapis.com/google.rpc.QuotaFailure\",\"violations\":[{}]}}]}}}}",
            violations.join(",")
        );
        let facts = scan_chunks(&body, 3);
        assert!(facts.valid);
        assert!(facts.quota_allowance);
        assert!(!facts.quota_limit_zero);
    }

    #[test]
    fn scanner_first_errorinfo_detail_wins_without_reason() {
        let body = concat!(
            "{\"error\":{\"message\":\"denied\",\"details\":[",
            "{\"@type\":\"type.googleapis.com/google.rpc.ErrorInfo\"},",
            "{\"@type\":\"type.googleapis.com/google.rpc.ErrorInfo\",\"reason\":\"SERVICE_DISABLED\"}",
            "]}}"
        );
        let facts = scan_chunks(body, 2);
        assert!(facts.valid);
        assert!(facts.reason.is_none());
    }

    #[test]
    fn scanner_trims_unicode_whitespace_at_json_edges() {
        let body = concat!(
            "{\"error\":{\"message\":\"edge\"}}",
            "\u{feff}\u{2028}\u{a0}\u{b}\u{c}"
        );
        let facts = scan_chunks(body, 1);
        assert!(facts.valid);
        assert_eq!(
            facts.message.as_ref().map(|message| message.text.as_str()),
            Some("edge")
        );
    }

    #[test]
    fn scanner_trims_unicode_whitespace_at_sse_payload_edges() {
        let body = concat!(
            "data: \u{2000}{\"error\":{\"message\":\"edge\"}}\u{2028}\n",
            "data: {\"error\":{\"message\":\"ignored\"}}\n"
        );
        let facts = scan_chunks(body, 1);
        assert!(facts.valid);
        assert_eq!(
            facts.message.as_ref().map(|message| message.text.as_str()),
            Some("edge")
        );
    }

    #[test]
    fn scanner_rejects_unicode_whitespace_inside_json() {
        let body = "{\"error\":\u{2028}{\"message\":\"edge\"}}";
        assert!(!scan_chunks(body, 1).valid);
    }

    #[test]
    fn scanner_rejects_trailing_garbage_after_json() {
        let body = "{\"error\":{\"message\":\"edge\"}} garbage";
        assert!(!scan_chunks(body, 1).valid);
    }

    #[test]
    fn js_number_zero_scan_matches_number_edges() {
        for (text, expected) in [
            ("0", true),
            ("-0", true),
            ("+0", true),
            ("00.000e-999", true),
            ("0x000", true),
            ("0o0", true),
            ("0b0", true),
            ("\u{2028}0\u{2028}", true),
            ("", false),
            (" \t", false),
            ("1", false),
            ("01", false),
            ("0.1", false),
            ("1e-999", true),
            ("1e-324", true),
            ("3e-324", false),
            ("0.0001e-320", true),
            ("0.0003e-320", false),
            ("2.4703282292062327e-324", true),
            ("2.4703282292062328e-324", false),
            ("+0x0", false),
            ("00x0", false),
            ("0x", false),
            (".", false),
            ("0e", false),
            ("0 0", false),
            ("Infinity", false),
            ("NaN", false),
        ] {
            let mut scan = JsNumberZeroScan::new();
            for byte in text.as_bytes() {
                scan.feed_byte(*byte);
            }
            assert_eq!(scan.finish(), expected, "{text:?}");
        }
    }

    #[test]
    fn js_number_zero_scan_compares_the_exact_underflow_boundary() {
        const BOUNDARY_DIGITS: &str = concat!(
            "24703282292062327208828439643411068618252990130716238221279284125033775363510437",
            "59326499181808179961898982823477228588654633283551779698981993873980053909390631",
            "50356595155702263922908583924491051844359318028499365361525003193704576782492193",
            "65623669863658480757001585769269903706311928279558551332927834338409351978015531",
            "24659726357957462276646527282722005637400648549997709659947045402082816622623785",
            "73934507363390079677619305775067401763246736009689513405355374585166611342237666",
            "78604162159680461914467291840300530057530849048765391711386591646239524912623653",
            "88187963623937328042389101867234849766823508986338858792562830275599565752445550",
            "72551893136908362547791869486679949683240497058210285131854513962138377228261454",
            "37693412532098591327667236328125"
        );
        assert_eq!(BOUNDARY_DIGITS.len(), 752);
        let (first, rest) = BOUNDARY_DIGITS.split_at(1);
        let exact = format!("{first}.{rest}e-324");
        let above = format!("{first}.{rest}0001e-324");
        for (text, expected) in [(exact, true), (above, false)] {
            let mut scan = JsNumberZeroScan::new();
            for byte in text.as_bytes() {
                scan.feed_byte(*byte);
            }
            assert_eq!(scan.finish(), expected);
        }
    }

    #[test]
    fn json_primitive_scan_validates_number_grammar() {
        for (text, valid, zero) in [
            ("true", true, false),
            ("false", true, false),
            ("null", true, false),
            ("tru", false, false),
            ("0", true, true),
            ("-0", true, true),
            ("0.000e12", true, true),
            ("0e999999999999999999999", true, true),
            ("1", true, false),
            ("1e999999999999999999999", true, false),
            ("1e-999", true, true),
            ("1e-324", true, true),
            ("3e-324", true, false),
            ("0.0001e-320", true, true),
            ("0.0003e-320", true, false),
            ("2.4703282292062327e-324", true, true),
            ("2.4703282292062328e-324", true, false),
            ("01", false, false),
            ("1.", false, false),
            ("1e", false, false),
            ("+1", false, false),
        ] {
            let mut scan = JsonPrimitiveScan::new();
            for byte in text.as_bytes() {
                scan.feed(*byte);
            }
            assert_eq!(scan.finish(), (valid, zero), "{text:?}");
        }
    }

    #[test]
    fn scanner_type_arrays_use_javascript_string_conversion() {
        let direct = concat!(
            "{\"error\":{\"message\":\"denied\",\"details\":[",
            "{\"@type\":[\"type.googleapis.com/google.rpc.ErrorInfo\"],\"reason\":\"SERVICE_DISABLED\"}",
            "]}}"
        );
        let direct_facts = scan_chunks(direct, 2);
        assert!(direct_facts.valid);
        assert_eq!(direct_facts.reason.as_deref(), Some("SERVICE_DISABLED"));

        let nested = concat!(
            "{\"error\":{\"message\":\"denied\",\"details\":[",
            "{\"@type\":[null,[\"type.googleapis.com/google.rpc.ErrorInfo\"]],\"reason\":\"SERVICE_DISABLED\"}",
            "]}}"
        );
        let nested_facts = scan_chunks(nested, 2);
        assert!(nested_facts.valid);
        assert_eq!(nested_facts.reason.as_deref(), Some("SERVICE_DISABLED"));

        let trailing_null = concat!(
            "{\"error\":{\"message\":\"denied\",\"details\":[",
            "{\"@type\":[\"type.googleapis.com/google.rpc.ErrorInfo\",null],\"reason\":\"SERVICE_DISABLED\"}",
            "]}}"
        );
        let trailing_facts = scan_chunks(trailing_null, 2);
        assert!(trailing_facts.valid);
        assert!(trailing_facts.reason.is_none());
    }

    #[test]
    fn scanner_nonobject_first_violation_is_selected() {
        let body = concat!(
            "{\"error\":{\"message\":\"quota\",\"details\":[",
            "{\"@type\":\"type.googleapis.com/google.rpc.QuotaFailure\",",
            "\"violations\":[false,{\"quotaId\":\"OtherQuota\",\"quotaValue\":\"0\"}]}",
            "]}}"
        );
        let facts = scan_chunks(body, 2);
        assert!(facts.valid);
        assert!(!facts.quota_limit_zero);
    }

    #[test]
    fn scanner_null_details_and_violations_are_shape_errors() {
        let detail_body = concat!(
            "{\"error\":{\"message\":\"denied\",\"details\":[",
            "null,{\"@type\":\"type.googleapis.com/google.rpc.ErrorInfo\",\"reason\":\"SERVICE_DISABLED\"}",
            "]}}"
        );
        let detail_facts = scan_chunks(detail_body, 2);
        assert!(detail_facts.valid);
        assert_eq!(detail_facts.shape_error, Some(ErrorShapeError::DetailType));

        let mut padded_detail_body = String::from("{\"error\":");
        padded_detail_body.push_str(&" ".repeat(65_536));
        padded_detail_body.push_str(
            "{\"message\":\"denied\",\"details\":[null,{\"@type\":\"type.googleapis.com/google.rpc.ErrorInfo\",\"reason\":\"SERVICE_DISABLED\"}]}",
        );
        padded_detail_body.push('}');
        let padded_detail_facts = scan_chunks(&padded_detail_body, 17);
        assert!(padded_detail_facts.valid);
        assert_eq!(
            padded_detail_facts.shape_error,
            Some(ErrorShapeError::DetailType),
            "padded detail scan"
        );

        let violation_body = concat!(
            "{\"error\":{\"message\":\"quota\",\"details\":[",
            "{\"@type\":\"type.googleapis.com/google.rpc.QuotaFailure\",",
            "\"violations\":[null,{\"quotaId\":\"OtherQuota\",\"quotaValue\":\"0\"}]}",
            "]}}"
        );
        let violation_facts = scan_chunks(violation_body, 2);
        assert!(violation_facts.valid);
        assert_eq!(violation_facts.shape_error, Some(ErrorShapeError::QuotaId));
    }

    #[test]
    fn scanner_null_after_matching_details_is_not_an_error() {
        let body = concat!(
            "{\"error\":{\"message\":\"denied\",\"details\":[",
            "{\"@type\":\"type.googleapis.com/google.rpc.ErrorInfo\",\"reason\":\"SERVICE_DISABLED\"},",
            "{\"@type\":\"type.googleapis.com/google.rpc.QuotaFailure\",\"violations\":[]},",
            "null]}}"
        );
        let facts = scan_chunks(body, 2);
        assert!(facts.valid);
        assert_eq!(facts.shape_error, None);
        assert_eq!(facts.reason.as_deref(), Some("SERVICE_DISABLED"));
    }

    #[test]
    fn scanner_nested_array_elements_are_not_direct_details_or_violations() {
        let detail_body = concat!(
            "{\"error\":{\"message\":\"denied\",\"details\":[",
            "[{\"@type\":\"type.googleapis.com/google.rpc.ErrorInfo\",\"reason\":\"SERVICE_DISABLED\"}]",
            "]}}"
        );
        let detail_facts = scan_chunks(detail_body, 2);
        assert!(detail_facts.valid);
        assert!(detail_facts.reason.is_none());
        assert_eq!(detail_facts.shape_error, None);

        let violation_body = concat!(
            "{\"error\":{\"message\":\"quota\",\"details\":[",
            "{\"@type\":\"type.googleapis.com/google.rpc.QuotaFailure\",",
            "\"violations\":[[{\"quotaId\":\"OtherQuota\",\"quotaValue\":\"0\"}]]}",
            "]}}"
        );
        let violation_facts = scan_chunks(violation_body, 2);
        assert!(violation_facts.valid);
        assert!(!violation_facts.quota_limit_zero);
    }

    #[test]
    fn scanner_uses_the_documented_json_depth_limit() {
        let mut padding = String::from("1");
        for _ in 0..100 {
            padding = format!("[{padding}]");
        }
        let body = format!("{{\"error\":{{\"message\":\"edge\",\"padding\":{padding}}}}}");
        let facts = scan_chunks(&body, 3);
        assert!(facts.valid);
    }

    #[test]
    fn scanner_duplicate_leaf_keys_use_the_last_value() {
        let quota_body = concat!(
            "{\"error\":{\"message\":\"quota\",\"details\":[",
            "{\"@type\":\"type.googleapis.com/google.rpc.QuotaFailure\",\"violations\":[",
            "{\"quotaId\":\"GenerateRequestsPerDayPerUserPerProject\",\"quotaId\":\"OtherQuota\",\"quotaValue\":\"7\"}",
            "]}]}}"
        );
        let quota_facts = scan_chunks(quota_body, 2);
        assert!(quota_facts.valid);
        assert!(!quota_facts.quota_allowance);

        let type_body = concat!(
            "{\"error\":{\"message\":\"denied\",\"details\":[",
            "{\"@type\":\"type.googleapis.com/google.rpc.ErrorInfo\",\"reason\":\"SERVICE_DISABLED\",\"@type\":\"type.googleapis.com/other\"}",
            "]}}"
        );
        let type_facts = scan_chunks(type_body, 2);
        assert!(type_facts.valid);
        assert!(type_facts.reason.is_none());
    }

    #[test]
    fn scanner_duplicate_container_keys_use_the_last_value() {
        let violations_body = concat!(
            "{\"error\":{\"message\":\"quota\",\"details\":[",
            "{\"@type\":\"type.googleapis.com/google.rpc.QuotaFailure\",",
            "\"violations\":[{\"quotaId\":\"GenerateRequestsPerDayPerUserPerProject\",\"quotaValue\":\"7\"}],",
            "\"violations\":[]}",
            "]}}"
        );
        let violation_facts = scan_chunks(violations_body, 2);
        assert!(violation_facts.valid);
        assert!(!violation_facts.quota_allowance);

        let details_body = concat!(
            "{\"error\":{\"message\":\"quota\",",
            "\"details\":[{\"@type\":\"type.googleapis.com/google.rpc.QuotaFailure\",\"violations\":[{\"quotaId\":\"GenerateRequestsPerDayPerUserPerProject\",\"quotaValue\":\"7\"}]}],",
            "\"details\":[]}}"
        );
        let detail_facts = scan_chunks(details_body, 2);
        assert!(detail_facts.valid);
        assert!(!detail_facts.quota_allowance);

        let error_body = concat!(
            "{\"error\":{\"message\":\"first\",\"details\":[{\"@type\":\"type.googleapis.com/google.rpc.QuotaFailure\",\"violations\":[{\"quotaId\":\"GenerateRequestsPerDayPerUserPerProject\",\"quotaValue\":\"7\"}]}]},",
            "\"error\":{\"message\":\"second\"}}"
        );
        let error_facts = scan_chunks(error_body, 2);
        assert!(error_facts.valid);
        assert_eq!(
            error_facts
                .message
                .as_ref()
                .map(|message| message.text.as_str()),
            Some("second")
        );
        assert!(!error_facts.quota_allowance);
    }

    #[test]
    fn scanner_reads_zero_quota_values_past_the_fact_caps() {
        let zero_string = "0".repeat(FACT_CAP + 100);
        let string_body = format!(
            "{{\"error\":{{\"message\":\"quota\",\"details\":[{{\"@type\":\"type.googleapis.com/google.rpc.QuotaFailure\",\"violations\":[{{\"quotaId\":\"GenerateRequestsPerDayPerUserPerProject\",\"quotaValue\":\"{zero_string}\"}}]}}]}}}}"
        );
        let string_facts = scan_chunks(&string_body, 3);
        assert!(string_facts.valid);
        assert!(string_facts.quota_limit_zero);

        let fraction_zeros = "0".repeat(228);
        let primitive_body = format!(
            "{{\"error\":{{\"message\":\"quota\",\"details\":[{{\"@type\":\"type.googleapis.com/google.rpc.QuotaFailure\",\"violations\":[{{\"quotaId\":\"GenerateRequestsPerDayPerUserPerProject\",\"quotaValue\":0.{fraction_zeros}e12}}]}}]}}}}"
        );
        let primitive_facts = scan_chunks(&primitive_body, 3);
        assert!(primitive_facts.valid);
        assert!(primitive_facts.quota_limit_zero);
    }

    #[test]
    fn scanner_reads_type_suffixes_and_quota_ids_past_the_fact_cap() {
        let type_padding = "x".repeat(FACT_CAP + 100);
        let type_body = format!(
            "{{\"error\":{{\"message\":\"quota\",\"details\":[{{\"@type\":\"{type_padding}type.googleapis.com/google.rpc.QuotaFailure\",\"violations\":[{{\"quotaId\":\"GenerateRequestsPerDayPerUserPerProject\",\"quotaValue\":\"7\"}}]}}]}}}}"
        );
        let type_facts = scan_chunks(&type_body, 3);
        assert!(type_facts.valid);
        assert!(type_facts.quota_allowance);
        assert!(!type_facts.quota_limit_zero);

        let quota_padding = "x".repeat(FACT_CAP + 100);
        let quota_body = format!(
            "{{\"error\":{{\"message\":\"quota\",\"details\":[{{\"@type\":\"type.googleapis.com/google.rpc.QuotaFailure\",\"violations\":[{{\"quotaId\":\"{quota_padding}PerDay-suffix\",\"quotaValue\":\"7\"}}]}}]}}}}"
        );
        let quota_facts = scan_chunks(&quota_body, 3);
        assert!(quota_facts.valid);
        assert!(quota_facts.quota_allowance);
        assert!(!quota_facts.quota_limit_zero);
    }

    #[test]
    fn scanner_extracts_only_first_array_item() {
        let body = concat!(
            "[{},",
            "{\"error\":{\"message\":\"second\",\"details\":[",
            "{\"@type\":\"type.googleapis.com/google.rpc.ErrorInfo\",\"reason\":\"SERVICE_DISABLED\"}",
            "]}}]"
        );
        let empty_facts = scan_chunks(body, 5);
        assert!(empty_facts.valid);
        assert!(empty_facts.message.is_none());
        assert!(empty_facts.reason.is_none());

        let error_body = concat!(
            "[{\"error\":{\"message\":\"first\",\"details\":[",
            "{\"@type\":\"type.googleapis.com/google.rpc.ErrorInfo\",\"reason\":\"SERVICE_DISABLED\"}",
            "]}},{}]"
        );
        let error_facts = scan_chunks(error_body, 5);
        assert!(error_facts.valid);
        assert_eq!(
            error_facts
                .message
                .as_ref()
                .map(|message| message.text.as_str()),
            Some("first")
        );
        assert_eq!(error_facts.reason.as_deref(), Some("SERVICE_DISABLED"));
    }
}
