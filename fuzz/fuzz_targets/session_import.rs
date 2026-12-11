//! Session-import parent rewrite fuzz: arbitrary bytes must never panic
//! the header rewrite, a rewritten output must keep every byte after the
//! header line, parse as a session header with the parent inside the
//! destination tree, and must not rewrite a second time.

#![no_main]

use std::path::Path;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|bytes: &[u8]| {
    let from = Path::new("/pi/agent/sessions");
    let to = Path::new("/ovo/agent/sessions");
    let Some(out) = ovo_session::retarget_parent_session(bytes, from, to) else {
        return;
    };
    // The bytes from the first newline on are identical to the input's.
    if let Some(end) = bytes.iter().position(|byte| *byte == b'\n') {
        let header_len = out.len() - (bytes.len() - end);
        assert_eq!(&out[header_len..], &bytes[end..], "tail bytes preserved");
    }
    // The rewritten header parses and its parent is inside the target tree.
    let header_end = out.iter().position(|byte| *byte == b'\n').unwrap_or(out.len());
    let header = std::str::from_utf8(&out[..header_end]).expect("header utf8");
    let parsed = ovo_ai::json::from_str::<serde_json::Value>(header).expect("header parses");
    let parent = parsed["parentSession"].as_str().expect("parent string");
    assert!(
        parent.starts_with("/ovo/agent/sessions"),
        "parent retargeted: {parent}"
    );
    // A second rewrite attempt returns None: the parent is outside from_dir.
    assert!(ovo_session::retarget_parent_session(&out, from, to).is_none());
});
