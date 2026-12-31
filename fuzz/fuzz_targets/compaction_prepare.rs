//! Compaction preparation fuzz: arbitrary JSONL sessions must never panic
//! cut-point, projection-estimation, compaction, or branch preparation.

#![no_main]

use std::sync::Arc;

use libfuzzer_sys::fuzz_target;
use ovo_harness::compaction::{
    CompactionSettings, estimate_projected_context_tokens, find_cut_point, prepare_branch_entries,
    prepare_compaction,
};
use ovo_session::{
    Entry, LeafSelector, NewSessionOptions, Session, SystemSources, build_session_projection,
    entry_context_messages, parse_session_lines,
};

fn is_valid_cut_point(entry: &Entry) -> bool {
    entry.entry_type() != Some("compaction")
        && entry_context_messages(entry).iter().any(|message| {
            matches!(
                message.role(),
                Some(
                    "user"
                        | "assistant"
                        | "bashExecution"
                        | "custom"
                        | "branchSummary"
                        | "compactionSummary"
                )
            )
        })
}

fuzz_target!(|bytes: &[u8]| {
    let text = String::from_utf8_lossy(bytes);
    let records = parse_session_lines(&text);
    let first_is_header = records
        .first()
        .and_then(|value| value.as_object())
        .is_some_and(|map| {
            map.get("type").and_then(serde_json::Value::as_str) == Some("session")
                && map.get("id").is_some_and(serde_json::Value::is_string)
        });
    if !first_is_header {
        return;
    }
    let sources: Arc<dyn ovo_session::Sources> = Arc::new(SystemSources);
    let Ok(session) =
        Session::from_records("/fuzz", NewSessionOptions::default(), records, sources)
    else {
        return;
    };
    let branch = session.branch_path(None);
    if branch.is_empty() {
        return;
    }

    let mut settings = CompactionSettings::default();
    settings.keep_recent_tokens = 256;
    settings.reserve_tokens = 128;
    let end = branch.len();
    for start in [0, end / 2, end.saturating_sub(1)] {
        let cut = find_cut_point(&branch, start, end, settings.keep_recent_tokens);
        assert!(cut.first_kept_entry_index <= end);
        let has_valid_cut_point = branch
            .iter()
            .skip(start)
            .any(|entry| is_valid_cut_point(entry));
        if has_valid_cut_point {
            let entry = branch
                .get(cut.first_kept_entry_index)
                .expect("valid cut point index out of range");
            assert!(
                entry_context_messages(entry)
                    .iter()
                    .all(|message| message.role() != Some("toolResult")),
                "cut point is a tool result entry"
            );
        } else {
            assert_eq!(
                cut.first_kept_entry_index, start,
                "cut point without valid candidates did not fall back to start"
            );
        }
    }
    let projection = build_session_projection(&branch, LeafSelector::Last);
    let _ = estimate_projected_context_tokens(&projection, &branch);
    let preparation = prepare_compaction(&branch, settings);
    if let Some(preparation) = preparation {
        assert!(
            branch
                .iter()
                .any(|entry| entry.id() == Some(preparation.first_kept_entry_id.as_str()))
        );
    }
    for budget in [0, 1, 256, u64::MAX / 2] {
        let branch_preparation = prepare_branch_entries(&branch, budget);
        assert!(branch_preparation.messages.len() <= branch.len());
    }
});
