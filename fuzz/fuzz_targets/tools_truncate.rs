//! Truncation fuzz: arbitrary text and small limits must never panic head,
//! tail, or line truncation.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_tools::{TruncationOptions, truncate_head, truncate_line, truncate_tail};

fuzz_target!(|bytes: &[u8]| {
    let max_lines = usize::from(bytes.first().copied().unwrap_or_default()) % 32;
    let max_bytes = usize::from(bytes.get(1).copied().unwrap_or_default()) * 4;
    let text = String::from_utf8_lossy(bytes.get(2..).unwrap_or_default());
    let mut options = TruncationOptions::default();
    options.max_lines = Some(max_lines);
    options.max_bytes = Some(max_bytes);
    let head = truncate_head(&text, options);
    let tail = truncate_tail(&text, options);
    assert_eq!(head.output_bytes, head.content.len());
    assert_eq!(tail.output_bytes, tail.content.len());
    let line = text.lines().next().unwrap_or_default();
    let _ = truncate_line(line, max_bytes);
});
