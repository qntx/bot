//! Boolean `.test()` semantics for upstream JavaScript regex fragments.
//!
//! The supported fragment syntax is deliberately small. A fragment using an
//! unsupported construct yields `None` so tests fail instead of silently
//! changing the upstream meaning.

use regex::Regex;

/// The JS `\s` class as a Rust regex class: JS includes U+FEFF and
/// excludes U+0085, unlike the Rust Unicode `\s`.
const JS_SPACE_CLASS: &str = r"[\t\n\x0B\x0C\r \u{A0}\u{1680}\u{2000}-\u{200A}\u{2028}\u{2029}\u{202F}\u{205F}\u{3000}\u{FEFF}]";
/// The JS `\S` class (negation of [`JS_SPACE_CLASS`]).
const JS_NON_SPACE_CLASS: &str = r"[^\t\n\x0B\x0C\r \u{A0}\u{1680}\u{2000}-\u{200A}\u{2028}\u{2029}\u{202F}\u{205F}\u{3000}\u{FEFF}]";
/// A single JS `.` as a Rust class: JS excludes the line terminators
/// `\n\r\u{2028}\u{2029}` and matches one UTF-16 unit, so a whole astral
/// character is never one `.`; Rust strings carry no lone surrogates, so
/// excluding astral scalars reproduces the `.test()` semantics.
const JS_DOT_CLASS: &str = r"[^\n\r\u{2028}\u{2029}\u{10000}-\u{10FFFF}]";
/// Under an unbounded `*`/`+` repetition the UTF-16 unit count does not
/// matter for `.test()`: JS can spend two iterations on an astral scalar
/// and Rust one, reaching the same positions.
const JS_DOT_REPEATED_CLASS: &str = r"[^\n\r\u{2028}\u{2029}]";

/// Translate one upstream regex fragment into the exact Rust regex with
/// the same boolean `.test()` semantics under the JS non-unicode `i`
/// flag. Handles exactly the constructs the upstream fragments use:
/// ASCII letters (per-letter classes — the JS non-unicode `i` flag folds
/// no non-ASCII letters, unlike Rust's Unicode-aware `(?i)`), `.`, `\s`,
/// `\S`, `\d`, the supported look-arounds, operators and literals.
/// Look-arounds become consuming boundary classes, which is exact for the
/// exists-a-match question `.test()` asks. Anything else (e.g. a `[` class
/// or `{}` repetition in a future upstream edit) yields `None` so the
/// compile test flags it.
pub(crate) fn js_i_fragment_to_rust(fragment: &str) -> Option<String> {
    let mut out = String::new();
    let mut rest = fragment;
    'outer: while !rest.is_empty() {
        for (lookaround, replacement) in [
            ("(?<![a-z0-9])", "(?:^|[^a-zA-Z0-9])"),
            ("(?<![a-z0-9_])", "(?:^|[^a-zA-Z0-9_])"),
            ("(?![a-z0-9])", "(?:[^a-zA-Z0-9]|$)"),
            ("(?![a-z0-9_])", "(?:[^a-zA-Z0-9_]|$)"),
            ("(?![0-9])", "(?:[^0-9]|$)"),
        ] {
            if let Some(tail) = rest.strip_prefix(lookaround) {
                out.push_str(replacement);
                rest = tail;
                continue 'outer;
            }
        }
        let c = rest.chars().next()?;
        rest = &rest[c.len_utf8()..];
        match c {
            'a'..='z' | 'A'..='Z' => {
                out.push('[');
                out.push(c.to_ascii_lowercase());
                out.push(c.to_ascii_uppercase());
                out.push(']');
            }
            '.' if rest.starts_with('*') || rest.starts_with('+') => {
                out.push_str(JS_DOT_REPEATED_CLASS);
            }
            '.' => out.push_str(JS_DOT_CLASS),
            '\\' => {
                let escaped = rest.chars().next()?;
                rest = &rest[escaped.len_utf8()..];
                match escaped {
                    's' => out.push_str(JS_SPACE_CLASS),
                    'S' => out.push_str(JS_NON_SPACE_CLASS),
                    'd' => out.push_str("[0-9]"),
                    punctuation if punctuation.is_ascii_punctuation() => {
                        out.push('\\');
                        out.push(punctuation);
                    }
                    _ => return None,
                }
            }
            '(' | ')' | '?' | '*' | '+' | '|' => out.push(c),
            '^' => out.push('^'),
            '[' | ']' | '{' | '}' | '$' => return None,
            literal if literal.is_ascii() && !literal.is_ascii_control() => out.push(literal),
            _ => return None,
        }
    }
    Some(out)
}

/// Compile case-insensitive upstream fragments joined with `|`.
pub(crate) fn compile_i_patterns(fragments: &[&str]) -> Option<Regex> {
    let translated = fragments
        .iter()
        .map(|fragment| js_i_fragment_to_rust(fragment))
        .collect::<Option<Vec<_>>>()?;
    Regex::new(&translated.join("|")).ok()
}

/// Compile one case-insensitive upstream fragment.
#[cfg(feature = "http")]
pub(crate) fn compile_i_pattern(fragment: &str) -> Option<Regex> {
    Regex::new(&js_i_fragment_to_rust(fragment)?).ok()
}

#[cfg(test)]
#[expect(clippy::panic, reason = "test code asserts freely")]
mod tests {
    use super::*;

    #[test]
    fn translated_regex_uses_javascript_case_and_dot_semantics() {
        let regex = compile_i_patterns(&[r"rate.*?limit \d+"]).unwrap_or_else(|| {
            panic!("test fragment must translate");
        });
        assert!(regex.is_match("rate limit 42"));
        assert!(!regex.is_match("rate\rlimit 42"));
        assert!(!regex.is_match("rate\u{2028}limit 42"));
        assert!(!regex.is_match("rate limit x42"));

        let case = compile_i_patterns(&["socket"])
            .unwrap_or_else(|| panic!("case fragment must translate"));
        assert!(case.is_match("SOCKET"));
        assert!(!case.is_match("\u{17f}ocket"));
        assert!(!case.is_match("so\u{212a}ket"));
    }

    #[test]
    fn unsupported_constructs_are_rejected() {
        assert!(js_i_fragment_to_rust(r"[a-z]+").is_none());
        assert!(js_i_fragment_to_rust(r"x{2}").is_none());
    }
}
