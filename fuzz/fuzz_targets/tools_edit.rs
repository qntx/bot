//! Edit fuzz: arbitrary content plus one to three edits must never panic the
//! apply, edit-diff, or patch pipeline.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_tools::fuzzing::apply_edits_and_diff;

fuzz_target!(|bytes: &[u8]| {
    let text = String::from_utf8_lossy(bytes);
    let mut fields = text.split('\0');
    let content = fields.next().unwrap_or_default();
    let fields = fields.collect::<Vec<_>>();
    let mut edits = Vec::new();
    for pair in fields.chunks(2).take(3) {
        let old = pair.first().copied().unwrap_or_default();
        let new = pair.get(1).copied().unwrap_or_default();
        if !old.is_empty() {
            edits.push((old.to_owned(), new.to_owned()));
        }
    }
    if edits.is_empty() {
        return;
    }
    if let Ok((new_content, diff, patch)) = apply_edits_and_diff("fuzz.txt", content, &edits) {
        let generated = ovo_tools::generate_unified_patch("fuzz.txt", content, &new_content, 3);
        let _ = (diff.len(), patch.len(), generated.len());
    }
});
