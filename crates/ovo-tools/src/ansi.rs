// Ported from earendil-works/pi packages/coding-agent/src/utils/ansi.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/utils/shell.ts (MIT).
//! ANSI escape sequence stripping (`utils/ansi.ts`) and binary-output
//! sanitization (`utils/shell.ts` `sanitizeBinaryOutput`).
//!
//! `strip_ansi` ports the upstream regular expression with the `regex`
//! crate, whose leftmost-first semantics match JavaScript's backtracking
//! order for the features this pattern uses. `split_incomplete_ansi_suffix`
//! is a scanner because the upstream pattern carries a negative lookahead
//! the `regex` crate does not support; the scans below are exact because the
//! unfinished pattern is end-anchored, so greedy consumption and full
//! backtracking reach the end in the same cases.

use std::sync::LazyLock;

const ESC: char = '\u{1b}';
const C1_CSI: char = '\u{9b}';
const BEL: char = '\u{7}';
const C1_ST: char = '\u{9c}';

/// `utils/ansi.ts` `MAX_PENDING_ANSI_LENGTH`.
const MAX_PENDING_ANSI_LENGTH: usize = 256;

/// Upstream `ansiRegex` (utils/ansi.ts): OSC sequences non-greedy to their
/// terminator, then CSI and related sequences. `\d` is written `[0-9]`
/// because the crate's `\d` is Unicode-aware while JavaScript's is ASCII.
const STRIP_PATTERN: &str = concat!(
    r"(?:\x1b\](?s:.*?)(?:\x07|\x1b\x5c|\u{9c}))",
    r"|(?:(?:\x1b\[|\u{9b})[<=>]|[\x1b\u{9b}][\[\]()#;?]*)",
    r"(?:[0-9]{1,4}(?:[;:][0-9]{0,4})*)?[0-9A-PR-TZcf-nq-uy=><~]",
);

static STRIP_REGEX: LazyLock<Option<regex::Regex>> =
    LazyLock::new(|| regex::Regex::new(STRIP_PATTERN).ok());

/// `stripAnsi` (utils/ansi.ts): remove every complete ANSI escape sequence.
#[must_use]
pub fn strip_ansi(value: &str) -> String {
    if !value.contains(ESC) && !value.contains(C1_CSI) {
        return value.to_owned();
    }
    STRIP_REGEX.as_ref().map_or_else(
        || value.to_owned(),
        |regex| regex.replace_all(value, "").into_owned(),
    )
}

/// `sanitizeBinaryOutput` (utils/shell.ts L248-L251): drop control
/// characters and Unicode interlinear annotation anchors.
///
/// All removed characters are single UTF-16 code units, so surrogate pairs
/// are never split.
#[must_use]
pub fn sanitize_binary_output(value: &str) -> String {
    value
        .chars()
        .filter(|ch| {
            !matches!(
                *ch,
                '\u{0}'..='\u{8}' | '\u{b}' | '\u{c}' | '\u{e}'..='\u{1f}' | '\u{fff9}'..='\u{fffb}'
            )
        })
        .collect()
}

const fn is_intermediate(ch: char) -> bool {
    matches!(ch, '[' | ']' | '(' | ')' | '#' | ';' | '?')
}

/// Whether the CSI parameter part starting at `start` extends exactly to
/// the end of `chars` (the sequence is unfinished).
fn params_reach_end(chars: &[char], start: usize) -> bool {
    scan_params_capped(chars, start) == chars.len()
}

/// `scan_params` with the four-digit cap applied per group, matching
/// `\d{1,4}` exactly: a fifth consecutive digit terminates the parameter
/// part rather than extending it.
fn scan_params_capped(chars: &[char], start: usize) -> usize {
    let mut index = start;
    let mut digits = 0;
    while let Some(&ch) = chars.get(index) {
        if !ch.is_ascii_digit() || digits == 4 {
            break;
        }
        index += 1;
        digits += 1;
    }
    if digits == 0 {
        return start;
    }
    loop {
        let Some(&separator) = chars.get(index) else {
            return index;
        };
        if !matches!(separator, ';' | ':') {
            return index;
        }
        index += 1;
        let mut group = 0;
        while let Some(&ch) = chars.get(index) {
            if !ch.is_ascii_digit() || group == 4 {
                break;
            }
            index += 1;
            group += 1;
        }
    }
}

/// Whether text at `start` is an unfinished CSI sequence reaching exactly
/// the end: `CSI_START` followed by end-of-input (utils/ansi.ts
/// `unfinishedAnsiAtEndRegex`, second alternative).
fn csi_unfinished_reaches_end(chars: &[char], start: usize) -> bool {
    if chars
        .get(start)
        .is_none_or(|ch| !matches!(*ch, ESC | C1_CSI))
    {
        return false;
    }
    // First alternative: a real CSI introducer (`ESC[` or C1 CSI) followed
    // by exactly one private prefix byte, then parameters.
    let c1 = chars.get(start) == Some(&C1_CSI);
    let esc_bracket = chars.get(start) == Some(&ESC) && chars.get(start + 1) == Some(&'[');
    if c1 || esc_bracket {
        let after_introducer = start + if esc_bracket { 2 } else { 1 };
        if let Some(&private) = chars.get(after_introducer)
            && matches!(private, '<' | '=' | '>')
            && params_reach_end(chars, after_introducer + 1)
        {
            return true;
        }
    }
    // Second alternative: the escape byte, greedy intermediate bytes, then
    // parameters.
    let mut index = start + 1;
    while let Some(&ch) = chars.get(index) {
        if !is_intermediate(ch) {
            break;
        }
        index += 1;
    }
    params_reach_end(chars, index)
}

/// Whether text at `start` is an unfinished OSC sequence reaching exactly
/// the end: `ESC ]` then body characters that are neither terminators nor
/// part of one, to end-of-input (utils/ansi.ts `unfinishedAnsiAtEndRegex`,
/// first alternative).
fn osc_unfinished_reaches_end(chars: &[char], start: usize) -> bool {
    if chars.get(start) != Some(&ESC) || chars.get(start + 1) != Some(&']') {
        return false;
    }
    let mut index = start + 2;
    while let Some(&ch) = chars.get(index) {
        if ch == BEL || ch == C1_ST {
            return false;
        }
        if ch == ESC && chars.get(index + 1) == Some(&'\\') {
            return false;
        }
        index += 1;
    }
    true
}

/// The earliest scalar boundary whose suffix fits within `max_units`
/// UTF-16 code units. A boundary that would split a surrogate pair rounds
/// forward so the returned slice stays valid UTF-8 and preserves every
/// ANSI-relevant escape byte.
fn trailing_utf16_window_start(text: &str, max_units: usize) -> usize {
    let mut units = 0usize;
    let mut start = text.len();
    for (byte, ch) in text.char_indices().rev() {
        let next = units + ch.len_utf16();
        if next > max_units {
            break;
        }
        units = next;
        start = byte;
    }
    start
}

/// `splitIncompleteAnsiSuffix` (utils/ansi.ts): split streamed text into a
/// part safe to strip now and a trailing unfinished escape sequence that
/// should be prepended to the next chunk.
#[must_use]
pub fn split_incomplete_ansi_suffix(value: &str) -> (String, String) {
    let window_byte_start = trailing_utf16_window_start(value, MAX_PENDING_ANSI_LENGTH);
    let window = value.get(window_byte_start..).unwrap_or_default();
    if !window.contains(ESC) && !window.contains(C1_CSI) {
        return (value.to_owned(), String::new());
    }
    let chars: Vec<char> = window.chars().collect();
    for (index, ch) in chars.iter().enumerate() {
        if !matches!(*ch, ESC | C1_CSI) {
            continue;
        }
        if osc_unfinished_reaches_end(&chars, index) || csi_unfinished_reaches_end(&chars, index) {
            let byte_index = window
                .char_indices()
                .nth(index)
                .map_or(window.len(), |(byte, _)| byte);
            let split = window_byte_start + byte_index;
            return (
                value.get(..split).unwrap_or_default().to_owned(),
                value.get(split..).unwrap_or_default().to_owned(),
            );
        }
    }
    (value.to_owned(), String::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_pattern_compiles() {
        assert!(STRIP_REGEX.is_some(), "ansi strip pattern must compile");
    }

    #[test]
    fn strip_plain_text() {
        assert_eq!(strip_ansi("hello"), "hello");
    }

    #[test]
    fn strip_sgr() {
        assert_eq!(strip_ansi("\x1b[1m bold \x1b[0m"), " bold ");
    }

    #[test]
    fn strip_osc_title_with_bel() {
        assert_eq!(strip_ansi("\x1b]0;title\x07rest"), "rest");
    }

    #[test]
    fn strip_osc_with_esc_backslash() {
        assert_eq!(strip_ansi("\x1b]0;title\x1b\\rest"), "rest");
    }

    #[test]
    fn strip_osc_body_includes_newlines() {
        assert_eq!(strip_ansi("\x1b]0;first\nsecond\x07rest"), "rest");
    }

    #[test]
    fn strip_csi_private_prefix() {
        assert_eq!(strip_ansi("\x1b[?25lx"), "x");
    }

    #[test]
    fn strip_esc_keypad_modes_keep_digits() {
        // `ESC =` is a final byte itself: the digits after it are text.
        assert_eq!(strip_ansi("\x1b=123"), "123");
    }

    #[test]
    fn strip_mouse_report() {
        assert_eq!(strip_ansi("\x1b[<35;59;1Mend"), "end");
    }

    #[test]
    fn strip_intermediate_charsets() {
        assert_eq!(strip_ansi("\x1b(Bx"), "x");
    }

    #[test]
    fn strip_esc_backslash_is_not_csi() {
        assert_eq!(strip_ansi("x\x1b\\123"), "x\x1b\\123");
    }

    #[test]
    fn unterminated_osc_body_parses_as_csi() {
        // Verified against upstream's regex under Node: the escape byte,
        // intermediate `]`, parameters `0;` and final byte `t` form a
        // complete CSI-shaped sequence, so only `itle` remains.
        assert_eq!(strip_ansi("\x1b]0;title"), "itle");
    }

    #[test]
    fn split_five_digits_is_complete() {
        // `\\d{1,4}` caps the parameter part: the fifth digit is a final
        // byte, so nothing is pending (verified under Node).
        let (complete, pending) = split_incomplete_ansi_suffix("abc\x1b[12345");
        assert_eq!(complete, "abc\x1b[12345");
        assert_eq!(pending, "");
    }

    #[test]
    fn split_none_when_clean() {
        assert_eq!(
            split_incomplete_ansi_suffix("plain"),
            ("plain".to_owned(), String::new())
        );
    }

    #[test]
    fn split_trailing_esc() {
        let (complete, pending) = split_incomplete_ansi_suffix("abc\x1b");
        assert_eq!(complete, "abc");
        assert_eq!(pending, "\x1b");
    }

    #[test]
    fn split_trailing_partial_csi() {
        let (complete, pending) = split_incomplete_ansi_suffix("abc\x1b[38;2");
        assert_eq!(complete, "abc");
        assert_eq!(pending, "\x1b[38;2");
    }

    #[test]
    fn split_trailing_esc_backslash_is_complete_text() {
        let (complete, pending) = split_incomplete_ansi_suffix("abc\x1b\\");
        assert_eq!(complete, "abc\x1b\\");
        assert_eq!(pending, "");
    }

    #[test]
    fn split_trailing_private_prefix_is_unfinished() {
        let (complete, pending) = split_incomplete_ansi_suffix("abc\x1b[<");
        assert_eq!(complete, "abc");
        assert_eq!(pending, "\x1b[<");
    }

    #[test]
    fn split_question_after_private_is_complete() {
        // `<` is a private prefix byte but not an intermediate, and `?` can
        // neither start parameters nor extend them, so nothing reaches the
        // end unfinished.
        let (complete, pending) = split_incomplete_ansi_suffix("abc\x1b[<?");
        assert_eq!(complete, "abc\x1b[<?");
        assert_eq!(pending, "");
    }

    #[test]
    fn split_trailing_esc_bracket_question_is_unfinished() {
        let (complete, pending) = split_incomplete_ansi_suffix("abc\x1b[?");
        assert_eq!(complete, "abc");
        assert_eq!(pending, "\x1b[?");
    }

    #[test]
    fn split_window_rounds_forward_out_of_a_surrogate_pair() {
        // 257 UTF-16 units put the 256-unit window boundary in the middle
        // of the leading emoji. Upstream still finds the later unfinished
        // CSI; verified under Node as splitAt 253.
        let prefix = format!("😀{}", "a".repeat(251));
        let value = format!("{prefix}\x1b[12");
        assert_eq!(value.encode_utf16().count(), 257);
        let (complete, pending) = split_incomplete_ansi_suffix(&value);
        assert_eq!(complete, prefix);
        assert_eq!(pending, "\x1b[12");
    }

    #[test]
    fn split_ignores_escape_before_256_unit_window() {
        let value = format!("\x1b[{}", "a".repeat(256));
        let (complete, pending) = split_incomplete_ansi_suffix(&value);
        assert_eq!(complete, value);
        assert_eq!(pending, "");
    }

    #[test]
    fn split_unfinished_osc() {
        let (complete, pending) = split_incomplete_ansi_suffix("abc\x1b]0;ti");
        assert_eq!(complete, "abc");
        assert_eq!(pending, "\x1b]0;ti");
    }

    #[test]
    fn split_terminated_osc_is_complete() {
        let (complete, pending) = split_incomplete_ansi_suffix("abc\x1b]0;t\x07");
        assert_eq!(complete, "abc\x1b]0;t\x07");
        assert_eq!(pending, "");
    }

    #[test]
    fn sanitize_drops_controls() {
        assert_eq!(sanitize_binary_output("a\x00\x08b\x1fc"), "abc");
    }

    #[test]
    fn sanitize_keeps_tab_lf_cr() {
        assert_eq!(sanitize_binary_output("a\tb\nc\rd"), "a\tb\nc\rd");
    }
}
