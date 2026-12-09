//! Frontmatter fuzz: arbitrary UTF-8 must never panic parsing or
//! stripping, and the body and accessors must stay consistent.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_harness::resources::frontmatter::{parse_frontmatter, strip_frontmatter};

fuzz_target!(|text: &str| {
    if let Ok(parsed) = parse_frontmatter(text) {
        let _ = parsed.string("description");
        let _ = parsed.is_true("hidden");
        if let Ok(body) = strip_frontmatter(text) {
            assert_eq!(body, parsed.body);
        }
    }
});
