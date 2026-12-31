// Ported from earendil-works/pi packages/ai/src/utils/json-parse.ts (MIT).
//! Lenient JSON repair and finished-argument parsing (`repairJson`, `parseJsonWithRepair`,
//! `parseToolCallArguments`; `parseStreamingJson` is unused upstream and
//! not ported).

use serde_json::{Map, Value};

use super::JsonError;

/// Repair malformed JSON string literals: escape raw control characters
/// inside strings and double backslashes before invalid escape characters.
#[must_use]
pub fn repair_json(text: &str) -> String {
    let mut repaired = String::with_capacity(text.len() + 8);
    let mut in_string = false;
    let mut chars = text.chars().peekable();
    while let Some(char) = chars.next() {
        if !in_string {
            repaired.push(char);
            if char == '"' {
                in_string = true;
            }
            continue;
        }
        if char == '"' {
            repaired.push(char);
            in_string = false;
            continue;
        }
        if char == '\\' {
            let Some(&next) = chars.peek() else {
                repaired.push_str("\\\\");
                continue;
            };
            if next == 'u' && try_push_unicode_escape(&mut chars, &mut repaired) {
                continue;
            }
            if matches!(next, '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't') {
                repaired.push('\\');
                repaired.push(next);
                chars.next();
                continue;
            }
            repaired.push_str("\\\\");
            continue;
        }
        push_escaped_char(&mut repaired, char);
    }
    repaired
}

/// Consume the `u` plus four hex digits and append `\uXXXX` when a valid
/// unicode escape follows the backslash.
fn try_push_unicode_escape(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    out: &mut String,
) -> bool {
    let mut lookahead = chars.clone();
    lookahead.next();
    let mut digits = ['\0'; 4];
    for slot in &mut digits {
        let Some(ch) = lookahead.next().filter(char::is_ascii_hexdigit) else {
            return false;
        };
        *slot = ch;
    }
    for _ in 0..5 {
        chars.next();
    }
    out.push_str("\\u");
    for ch in digits {
        out.push(ch);
    }
    true
}

fn push_escaped_char(out: &mut String, ch: char) {
    match ch {
        '\u{08}' => out.push_str("\\b"),
        '\u{0c}' => out.push_str("\\f"),
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        '\u{00}'..='\u{1f}' => {
            let code = ch as u32;
            out.push_str("\\u00");
            out.push(if code < 0x10 { '0' } else { '1' });
            if let Some(hex) = char::from_digit(code & 0xf, 16) {
                out.push(hex);
            }
        }
        other => out.push(other),
    }
}

/// Parse `text` like upstream `parseJsonWithRepair`: `JSON.parse`
/// semantics first, one `repairJson` retry when it changed the text.
///
/// # Errors
/// Returns the first parse error when the input cannot be parsed even after
/// repair (the error's message is class `engine-error-text`).
pub fn parse_json_with_repair(text: &str) -> Result<Value, JsonError> {
    match super::from_str(text) {
        Ok(value) => Ok(value),
        Err(error) => {
            let repaired = repair_json(text);
            if repaired == text {
                Err(error)
            } else {
                super::from_str(&repaired)
            }
        }
    }
}

/// The parsed arguments of a finished tool call.
#[derive(Debug, PartialEq)]
#[expect(
    clippy::derive_partial_eq_without_eq,
    reason = "Value cannot implement Eq (f64)"
)]
pub struct ToolCallArguments {
    /// The arguments object; empty when the text was malformed.
    pub arguments: Map<String, Value>,
    /// The problem with the text, including the text the model sent.
    pub arguments_error: Option<String>,
}

/// Parse the model's complete arguments text of a finished tool call. Text
/// that is not a valid JSON object means malformed arguments: `arguments`
/// is then empty and `arguments_error` describes the problem.
#[must_use]
pub fn parse_tool_call_arguments(text: &str) -> ToolCallArguments {
    if text.trim().is_empty() {
        return ToolCallArguments {
            arguments: Map::new(),
            arguments_error: None,
        };
    }
    match parse_json_with_repair(text) {
        Ok(Value::Object(arguments)) => ToolCallArguments {
            arguments,
            arguments_error: None,
        },
        Ok(_) => ToolCallArguments {
            arguments: Map::new(),
            arguments_error: Some(format!(
                "Tool arguments must be a JSON object\n\nReceived arguments:\n{text}"
            )),
        },
        Err(error) => ToolCallArguments {
            arguments: Map::new(),
            arguments_error: Some(format!("{error}\n\nReceived arguments:\n{text}")),
        },
    }
}
