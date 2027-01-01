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

pub(crate) fn parse_line(line: &str) -> Option<Value> {
    if js_trim(line).is_empty() {
        return None;
    }
    json::from_str::<Value>(line).ok().filter(json::is_truthy)
}

/// Open a session for a raw read or import, without parsing or repair. Blocking.
///
/// # Errors
/// Returns an I/O error for inaccessible or non-regular targets.
pub fn open_session_reader(path: &Path) -> io::Result<std::fs::File> {
    // Check before open: a FIFO can wait indefinitely for its other endpoint.
    if !path.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a regular session file",
        ));
    }
    std::fs::File::open(path)
}

pub(crate) fn read_session_bytes(path: &Path) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    open_session_reader(path)?.read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Read the first truthy record's session ID without repair or loading history.
///
/// Returns `None` if the session loader would not recognize a header.
/// Unlike discovery, this accepts headers beyond the listing scan limit.
///
/// # Errors
/// Returns filesystem and UTF-8 errors encountered while reading the header.
pub fn session_header_id(path: &Path) -> io::Result<Option<String>> {
    let file = open_session_reader(path)?;
    let length = file.metadata()?.len();
    let mut reader = BufReader::new(file.take(length));
    let mut line = String::new();
    while reader.read_line(&mut line)? != 0 {
        if let Some(value) = parse_line(&line) {
            return Ok(header_id(&value).map(str::to_owned));
        }
        line.clear();
    }
    Ok(None)
}

pub(crate) fn header_id(value: &Value) -> Option<&str> {
    if value.get("type")?.as_str()? != "session" {
        return None;
    }
    value.get("id")?.as_str()
}

/// True when the value is a session header: an object with `type` `"session"`
/// and a string `id`.
#[must_use]
pub(crate) fn is_header(value: &Value) -> bool {
    header_id(value).is_some()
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
