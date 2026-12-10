//! Context compaction: pure preparation plus model-driven summary generation.

pub mod branch_summary;
pub mod estimate;
pub mod generate;
pub mod prepare;
pub mod summary;

pub use branch_summary::{
    BranchPreparation, BranchSummaryOptions, BranchSummaryResult,
    collect_entries_for_branch_summary, generate_branch_summary, prepare_branch_entries,
};
pub use estimate::{
    CompactionModelOverride, CompactionOptions, CompactionSettings, estimate_context_tokens,
    estimate_projected_context_tokens, estimate_tokens, last_assistant_usage, should_compact,
};
pub use generate::{
    CompactionResult, SummarizationError, SummarizationRequest, compact, complete_summarization,
};
pub use prepare::{
    CompactionPreparation, CutPointResult, find_cut_point, find_turn_start_index,
    prepare_compaction,
};
pub use summary::{
    FileOperations, combine_usage, compute_file_lists, extract_file_ops_from_message,
    format_file_operations, serialize_conversation, summarization_failure,
};

#[cfg(test)]
pub(crate) mod testutil {
    #![expect(
        clippy::needless_pass_by_value,
        reason = "test fixtures mirror upstream values and only inspect their object shape"
    )]
    use ovo_session::Entry;
    use serde_json::{Map, Value, json};

    pub(crate) fn entry(value: Value) -> Entry {
        Entry::from_map(value.as_object().cloned().unwrap_or_default())
    }

    pub(crate) fn message_entry(id: &str, parent: Option<&str>, message: Value) -> Entry {
        entry(json!({
            "type":"message","id":id,"parentId":parent,"timestamp":"2025-01-01T00:00:00.000Z","message":message
        }))
    }

    pub(crate) fn user(id: &str, parent: Option<&str>, text: &str) -> Entry {
        message_entry(
            id,
            parent,
            json!({"role":"user","content":text,"timestamp":1}),
        )
    }

    pub(crate) fn assistant(
        id: &str,
        parent: Option<&str>,
        text: &str,
        input: u64,
        output: u64,
        cache_read: u64,
        cache_write: u64,
    ) -> Entry {
        message_entry(
            id,
            parent,
            json!({
                "role":"assistant",
                "content":[{"type":"text","text":text}],
                "api":"anthropic-messages","provider":"anthropic","model":"claude-sonnet-4-5",
                "usage":{"input":input,"output":output,"cacheRead":cache_read,"cacheWrite":cache_write,"totalTokens":input+output+cache_read+cache_write,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
                "stopReason":"stop","timestamp":1
            }),
        )
    }

    pub(crate) fn compaction(
        id: &str,
        parent: Option<&str>,
        summary: &str,
        first_kept: &str,
    ) -> Entry {
        entry(json!({
            "type":"compaction","id":id,"parentId":parent,"timestamp":"2025-01-01T00:00:00.000Z",
            "summary":summary,"firstKeptEntryId":first_kept,"tokensBefore":10000
        }))
    }

    pub(crate) fn custom(id: &str, parent: Option<&str>, content: &str) -> Entry {
        entry(json!({
            "type":"custom_message","id":id,"parentId":parent,"timestamp":"2025-01-01T00:00:00.000Z",
            "customType":"test","content":content,"display":true
        }))
    }

    pub(crate) fn context_edit(
        id: &str,
        parent: Option<&str>,
        target: &str,
        replacement: Value,
    ) -> Entry {
        entry(json!({
            "type":"context_edit","id":id,"parentId":parent,"timestamp":"2025-01-01T00:00:00.000Z",
            "targetId":target,"replacement":replacement
        }))
    }

    pub(crate) fn custom_entry(id: &str, parent: Option<&str>) -> Entry {
        entry(json!({
            "type":"custom","id":id,"parentId":parent,"timestamp":"2025-01-01T00:00:00.000Z",
            "customType":"bookkeeping","content":{"source":"test"}
        }))
    }

    pub(crate) fn custom_message_entry(id: &str, parent: Option<&str>, content: &str) -> Entry {
        entry(json!({
            "type":"custom_message","id":id,"parentId":parent,"timestamp":"2025-01-01T00:00:00.000Z",
            "customType":"next-work","content":content,"display":false
        }))
    }

    pub(crate) fn refs(entries: &[Entry]) -> Vec<&Entry> {
        entries.iter().collect()
    }

    pub(crate) fn context_message(message: Value) -> ovo_session::ContextMessage {
        let raw: Map<String, Value> = message.as_object().cloned().unwrap_or_default();
        ovo_session::ContextMessage::from_map(raw)
    }

    pub(crate) fn assistant_message(
        text: &str,
        input: u64,
        output: u64,
        cache_read: u64,
        cache_write: u64,
    ) -> ovo_session::ContextMessage {
        context_message(json!({
            "role":"assistant",
            "content":[{"type":"text","text":text}],
            "api":"anthropic-messages","provider":"anthropic","model":"claude-sonnet-4-5",
            "usage":{"input":input,"output":output,"cacheRead":cache_read,"cacheWrite":cache_write,"totalTokens":input+output+cache_read+cache_write,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
            "stopReason":"stop","timestamp":1
        }))
    }

    pub(crate) fn user_message(text: &str) -> ovo_session::ContextMessage {
        context_message(json!({"role":"user","content":text,"timestamp":1}))
    }
}
