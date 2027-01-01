//! Session-file import support: rewriting the header `parentSession` when
//! a session tree is copied between agent directories.

use std::path::Path;

use serde_json::Value;

/// Rewrite a session file's header `parentSession` that lies inside
/// `from_dir` to the same relative path inside `to_dir`.
///
/// Returns `None` (copy the bytes unchanged) when the first line is not a
/// `type: "session"` object, has no string `parentSession`, or that path
/// is not inside `from_dir`. Every byte after the header line is kept as
/// is.
#[must_use]
pub fn retarget_parent_session(bytes: &[u8], from_dir: &Path, to_dir: &Path) -> Option<Vec<u8>> {
    let line_end = bytes.iter().position(|byte| *byte == b'\n');
    let header_end = line_end.unwrap_or(bytes.len());
    let header_bytes = bytes.get(..header_end)?;
    // A CRLF line keeps its `\r` with the header text; it is JSON
    // whitespace for the parse and is re-appended after serialization.
    let crlf = header_bytes.last() == Some(&b'\r');
    let header = std::str::from_utf8(header_bytes).ok()?;
    let Value::Object(mut object) = ovo_ai::json::from_str::<Value>(header).ok()? else {
        return None;
    };
    if object.get("type").and_then(Value::as_str) != Some("session") {
        return None;
    }
    let parent = object.get("parentSession")?.as_str()?.to_owned();
    let relative = Path::new(&parent).strip_prefix(from_dir).ok()?;
    let retargeted = to_dir.join(relative).to_string_lossy().into_owned();
    object.insert("parentSession".to_owned(), Value::from(retargeted));
    let mut out = ovo_ai::json::to_string_exact(&Value::Object(object))
        .ok()?
        .into_bytes();
    if crlf {
        out.push(b'\r');
    }
    if let Some(tail) = line_end.and_then(|end| bytes.get(end..)) {
        out.extend_from_slice(tail);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pi_dir() -> &'static Path {
        Path::new("/pi/agent/sessions")
    }

    fn ovo_dir() -> &'static Path {
        Path::new("/ovo/agent/sessions")
    }

    #[test]
    fn rewrites_parent_inside_from_dir() {
        let input = b"{\"type\":\"session\",\"id\":\"s1\",\"parentSession\":\"/pi/agent/sessions/--a--/parent.jsonl\"}\n{\"type\":\"message\"}\n";
        let out = retarget_parent_session(input, pi_dir(), ovo_dir()).expect("rewritten");
        let text = String::from_utf8(out).expect("utf8");
        assert_eq!(
            text,
            "{\"type\":\"session\",\"id\":\"s1\",\"parentSession\":\"/ovo/agent/sessions/--a--/parent.jsonl\"}\n{\"type\":\"message\"}\n"
        );
    }

    #[test]
    fn parent_outside_from_dir_is_untouched() {
        let input = b"{\"type\":\"session\",\"parentSession\":\"/elsewhere/parent.jsonl\"}\nrest\n";
        assert!(retarget_parent_session(input, pi_dir(), ovo_dir()).is_none());
    }

    #[test]
    fn non_header_first_line_is_untouched() {
        let input = b"{\"type\":\"message\",\"parentSession\":\"/pi/agent/sessions/x.jsonl\"}\n";
        assert!(retarget_parent_session(input, pi_dir(), ovo_dir()).is_none());
        let garbage = b"not json at all\n";
        assert!(retarget_parent_session(garbage, pi_dir(), ovo_dir()).is_none());
    }

    #[test]
    fn invalid_utf8_is_untouched() {
        let input = b"\xff\xfe{\"type\":\"session\"}\n";
        assert!(retarget_parent_session(input, pi_dir(), ovo_dir()).is_none());
    }

    #[test]
    fn header_without_trailing_newline() {
        let input =
            b"{\"type\":\"session\",\"parentSession\":\"/pi/agent/sessions/--a--/p.jsonl\"}";
        let out = retarget_parent_session(input, pi_dir(), ovo_dir()).expect("rewritten");
        assert_eq!(
            String::from_utf8(out).expect("utf8"),
            "{\"type\":\"session\",\"parentSession\":\"/ovo/agent/sessions/--a--/p.jsonl\"}"
        );
    }

    #[test]
    fn crlf_carriage_return_survives() {
        let input = b"{\"type\":\"session\",\"parentSession\":\"/pi/agent/sessions/--a--/p.jsonl\"}\r\n{\"type\":\"message\"}\r\n";
        let out = retarget_parent_session(input, pi_dir(), ovo_dir()).expect("rewritten");
        assert_eq!(
            out,
            b"{\"type\":\"session\",\"parentSession\":\"/ovo/agent/sessions/--a--/p.jsonl\"}\r\n{\"type\":\"message\"}\r\n"
        );
    }
}
