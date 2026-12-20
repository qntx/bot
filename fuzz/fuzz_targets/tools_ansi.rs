//! ANSI fuzz: the scanner and strippers never panic on arbitrary UTF-8, the
//! split reassembles the input, and the held-back suffix stays inside the
//! 256 UTF-16 unit window.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_tools::{sanitize_binary_output, split_incomplete_ansi_suffix, strip_ansi};

fuzz_target!(|bytes: &[u8]| {
    let text = String::from_utf8_lossy(bytes);
    let stripped = strip_ansi(&text);
    assert!(stripped.len() <= text.len());
    let _ = sanitize_binary_output(&text);
    let (complete, pending) = split_incomplete_ansi_suffix(&text);
    assert_eq!(format!("{complete}{pending}"), text);
    assert!(pending.encode_utf16().count() <= 256);
});
