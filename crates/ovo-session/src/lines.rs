// Ported from earendil-works/pi packages/coding-agent/src/core/session-manager.ts (MIT).
//! Session file line parsing: JS-truthy JSON values in file order.

use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;

use ovo_ai::json;
use ovo_ai::text::js_trim;
use serde_json::Value;

/// One parsed line of a session file: JS-truthy JSON values in file order.
///
/// Splits on `\n` only, skips lines whose `js_trim` is empty, skips parse
/// failures and JS-falsy values (`null`, `0`, `false`, `""`) exactly as
/// `loadEntriesFromFile` (`if (entry) entries.push(entry)`). Truthy
/// non-objects are returned: the header check uses them (`5\n{header}` is
/// not a session) and the session record loader drops them.
#[must_use]
pub fn parse_session_lines(text: &str) -> Vec<Value> {
    text.split('\n').filter_map(parse_line).collect()
}

fn parse_line(line: &str) -> Option<Value> {
    if js_trim(line).is_empty() {
        return None;
    }
    json::from_str::<Value>(line).ok().filter(json::is_truthy)
}

/// Check the first truthy record without repairing the file or loading its history.
/// Unlike discovery, this accepts headers beyond the listing scan limit.
///
/// # Errors
/// Returns filesystem and UTF-8 errors encountered while reading the header.
pub fn has_session_header(path: &Path) -> io::Result<bool> {
    let file = std::fs::File::open(path)?;
    let length = file.metadata()?.len();
    let mut reader = BufReader::new(file.take(length));
    let mut line = String::new();
    while reader.read_line(&mut line)? != 0 {
        if let Some(value) = parse_line(&line) {
            return Ok(is_header(&value));
        }
        line.clear();
    }
    Ok(false)
}

/// True when the value is a session header: an object with `type` `"session"`
/// and a string `id`.
#[must_use]
pub(crate) fn is_header(value: &Value) -> bool {
    value.get("type").and_then(Value::as_str) == Some("session")
        && value.get("id").is_some_and(Value::is_string)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn parses_truthy_values_in_order() {
        let text = "{\"type\":\"session\",\"id\":\"a\"}\n\n  \n{\"type\":\"x\"}\n";
        let values = parse_session_lines(text);
        assert_eq!(values.len(), 2);
    }

    #[test]
    fn skips_falsy_and_malformed() {
        let text = "null\n0\nfalse\n\"\"\nnot json\n{\"a\":1}\ntrue\n5\n\"x\"\n";
        let values = parse_session_lines(text);
        assert_eq!(
            values,
            vec![json!({"a": 1}), json!(true), json!(5), json!("x")]
        );
    }

    #[test]
    fn trailing_cr_is_json_whitespace() {
        let values = parse_session_lines("{\"a\":1}\r\n");
        assert_eq!(values, vec![json!({"a": 1})]);
    }

    #[test]
    fn header_predicate() {
        assert!(is_header(&json!({"type": "session", "id": "x"})));
        assert!(!is_header(&json!({"type": "session"})));
        assert!(!is_header(&json!({"type": "session", "id": 5})));
        assert!(!is_header(&json!({"type": "message", "id": "x"})));
        assert!(!is_header(&json!(5)));
    }
}
