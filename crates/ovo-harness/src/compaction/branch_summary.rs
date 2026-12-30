// Ported from earendil-works/pi packages/coding-agent/src/core/compaction/branch-summarization.ts (MIT).
//! Branch-history collection, preparation, and generation (`branch-summarization.ts` port).

use ovo_ai::retry::RetryCallbacks;
use ovo_session::{ContextMessage, Entry, Session, entry_context_messages, project_context_entry};
use serde_json::Value;

use super::estimate::estimate_tokens;
use super::generate::{
    SummarizationRequest, complete_summarization, context_to_llm, has_tool_call, response_text,
    summarization_context,
};
use super::summary::{
    FileOperations, compute_file_lists, extract_file_ops_from_message, format_file_operations,
    serialize_conversation, summarization_failure,
};

/// Entries selected for branch summarization.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct BranchPreparation {
    /// Messages in chronological order.
    pub messages: Vec<ContextMessage>,
    /// File operations collected across the whole branch selection.
    pub file_ops: FileOperations,
    /// Estimated tokens of the selected messages.
    pub total_tokens: u64,
}

/// `collectEntriesForBranchSummary`: the entries unique to the old branch
/// back to the deepest common ancestor. `None` as the new leaf means root.
#[must_use]
pub fn collect_entries_for_branch_summary(
    session: &Session,
    old_leaf: Option<&str>,
    new_leaf: Option<&str>,
) -> (Vec<Entry>, Option<String>) {
    let Some(old_leaf) = old_leaf else {
        return (Vec::new(), None);
    };
    let old_path: std::collections::HashSet<&str> = session
        .branch_path(Some(old_leaf))
        .iter()
        .filter_map(|entry| entry.id())
        .collect();
    let new_path = new_leaf.map_or_else(Vec::new, |leaf| session.branch_path(Some(leaf)));
    let mut common_ancestor = None;
    for entry in new_path.iter().rev() {
        if entry.id().is_some_and(|id| old_path.contains(id)) {
            common_ancestor = entry.id().map(str::to_owned);
            break;
        }
    }

    let mut entries = Vec::new();
    let mut current = Some(old_leaf.to_owned());
    while let Some(id) = current {
        if common_ancestor.as_deref() == Some(id.as_str()) {
            break;
        }
        let Some(entry) = session.entry(&id) else {
            break;
        };
        entries.push(entry.clone());
        current = entry
            .parent_id()
            .filter(|parent| !parent.is_empty())
            .map(str::to_owned);
    }
    entries.reverse();
    (entries, common_ancestor)
}

fn first_projected_message(entry: &Entry, edit: Option<&Entry>) -> Option<ContextMessage> {
    project_context_entry(entry, edit).first().cloned()
}

fn message_from_entry(entry: &Entry, edit: Option<&Entry>) -> Option<ContextMessage> {
    match entry.entry_type() {
        Some("message") => {
            let role = entry
                .as_map()
                .get("message")
                .and_then(|message| message.get("role"))
                .and_then(Value::as_str);
            if role == Some("toolResult") {
                None
            } else {
                first_projected_message(entry, edit)
            }
        }
        Some("custom_message") => first_projected_message(entry, edit),
        Some("branch_summary") => entry_context_messages(entry).first().cloned(),
        Some("compaction") => entry_context_messages(entry)
            .iter()
            .find(|message| message.role() == Some("compactionSummary"))
            .cloned(),
        _ => None,
    }
}

fn extract_branch_summary_details(entry: &Entry, file_ops: &mut FileOperations) {
    if entry.entry_type() != Some("branch_summary")
        || entry.as_map().get("fromHook").and_then(Value::as_bool) == Some(true)
    {
        return;
    }
    let Some(details) = entry.as_map().get("details").and_then(Value::as_object) else {
        return;
    };
    if let Some(read_files) = details.get("readFiles").and_then(Value::as_array) {
        for path in read_files.iter().filter_map(Value::as_str) {
            if !file_ops.read.iter().any(|existing| existing == path) {
                file_ops.read.push(path.to_owned());
            }
        }
    }
    if let Some(modified_files) = details.get("modifiedFiles").and_then(Value::as_array) {
        for path in modified_files.iter().filter_map(Value::as_str) {
            if !file_ops.edited.iter().any(|existing| existing == path) {
                file_ops.edited.push(path.to_owned());
            }
        }
    }
}

/// `prepareBranchEntries`: honor latest context edits and walk newest to
/// oldest until the token budget. File operations are collected from every
/// entry, even those the budget excludes.
#[must_use]
pub fn prepare_branch_entries(entries: &[&Entry], token_budget: u64) -> BranchPreparation {
    let mut file_ops = FileOperations::default();
    for entry in entries {
        extract_branch_summary_details(entry, &mut file_ops);
    }

    let mut edits: std::collections::HashMap<&str, &Entry> = std::collections::HashMap::new();
    for entry in entries {
        if entry.entry_type() == Some("context_edit")
            && let Some(target) = entry.as_map().get("targetId").and_then(Value::as_str)
        {
            edits.insert(target, entry);
        }
    }

    let mut messages = Vec::new();
    let mut total_tokens = 0u64;
    for entry in entries.iter().rev() {
        let edit = entry.id().and_then(|id| edits.get(id)).copied();
        let Some(message) = message_from_entry(entry, edit) else {
            continue;
        };
        extract_file_ops_from_message(message.as_map(), &mut file_ops);
        let tokens = estimate_tokens(message.as_map());
        if token_budget > 0 && total_tokens.saturating_add(tokens) > token_budget {
            if matches!(entry.entry_type(), Some("compaction" | "branch_summary"))
                && (total_tokens as f64) < token_budget as f64 * 0.9
            {
                messages.insert(0, message);
                total_tokens = total_tokens.saturating_add(tokens);
            }
            break;
        }
        messages.insert(0, message);
        total_tokens = total_tokens.saturating_add(tokens);
    }

    BranchPreparation {
        messages,
        file_ops,
        total_tokens,
    }
}

/// Result of a branch-summary generation call.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct BranchSummaryResult {
    /// Generated summary (`"No content to summarize"` for an empty branch).
    pub summary: Option<String>,
    /// Provider usage of the summarization call.
    pub usage: Option<ovo_ai::types::usage::Usage>,
    /// Files only read in the branch.
    pub read_files: Option<Vec<String>>,
    /// Files modified in the branch.
    pub modified_files: Option<Vec<String>>,
    /// Whether the call was aborted.
    pub aborted: bool,
    /// Upstream error text.
    pub error: Option<String>,
}

pub(crate) const BRANCH_SUMMARY_PREAMBLE: &str =
    include_str!("../../assets/prompts/branch-summary-preamble.txt");

pub(crate) const BRANCH_SUMMARY_PROMPT: &str =
    include_str!("../../assets/prompts/branch-summary.txt");

pub(crate) fn branch_prompt(
    conversation_text: &str,
    custom_instructions: Option<&str>,
    replace_instructions: bool,
) -> String {
    let instructions = if replace_instructions && custom_instructions.is_some() {
        custom_instructions.unwrap_or_default().to_owned()
    } else if let Some(custom) = custom_instructions {
        format!("{BRANCH_SUMMARY_PROMPT}\n\nAdditional focus: {custom}")
    } else {
        BRANCH_SUMMARY_PROMPT.to_owned()
    };
    format!("<conversation>\n{conversation_text}\n</conversation>\n\n{instructions}")
}

/// Options of `generateBranchSummary`.
#[derive(Debug)]
#[non_exhaustive]
pub struct BranchSummaryOptions {
    /// Shared summarization request.
    pub request: SummarizationRequest,
    /// Additional focus appended to the default instructions.
    pub custom_instructions: Option<String>,
    /// Use custom instructions instead of the default prompt.
    pub replace_instructions: bool,
    /// Tokens reserved from the model context window (default 16384).
    pub reserve_tokens: Option<u64>,
    /// Retry lifecycle callbacks; empty callbacks are used when absent.
    pub callbacks: Option<RetryCallbacks>,
}

impl BranchSummaryOptions {
    /// Construct branch-summary options with upstream defaults.
    #[must_use]
    pub const fn new(request: SummarizationRequest) -> Self {
        Self {
            request,
            custom_instructions: None,
            replace_instructions: false,
            reserve_tokens: None,
            callbacks: None,
        }
    }
}

/// `generateBranchSummary`: select branch context within budget and summarize
/// it. Failures are part of the result, as upstream.
#[must_use]
pub async fn generate_branch_summary(
    entries: &[&Entry],
    options: BranchSummaryOptions,
) -> BranchSummaryResult {
    let reserve_tokens = options.reserve_tokens.unwrap_or(16_384);
    let context_window = if options.request.model.context_window == 0 {
        128_000
    } else {
        options.request.model.context_window
    };
    let token_budget = context_window.saturating_sub(reserve_tokens);
    let preparation = prepare_branch_entries(entries, token_budget);
    if preparation.messages.is_empty() {
        return BranchSummaryResult {
            summary: Some("No content to summarize".to_owned()),
            usage: None,
            read_files: None,
            modified_files: None,
            aborted: false,
            error: None,
        };
    }

    let llm_messages = context_to_llm(&preparation.messages);
    let conversation_text = serialize_conversation(&llm_messages);
    let prompt = branch_prompt(
        &conversation_text,
        options.custom_instructions.as_deref(),
        options.replace_instructions,
    );
    let context = summarization_context(prompt, options.request.sources.now_ms());
    let mut callbacks = options.callbacks.unwrap_or_default();
    let response = match complete_summarization(&options.request, &context, &mut callbacks).await {
        Ok(response) => response,
        Err(error) => {
            return BranchSummaryResult {
                summary: None,
                usage: None,
                read_files: None,
                modified_files: None,
                aborted: false,
                error: Some(error.to_string()),
            };
        }
    };
    if response.stop_reason == ovo_ai::types::content::StopReason::Aborted {
        return BranchSummaryResult {
            summary: None,
            usage: None,
            read_files: None,
            modified_files: None,
            aborted: true,
            error: None,
        };
    }
    if let Some(failure) = summarization_failure(&response, "Branch summarization") {
        return BranchSummaryResult {
            summary: None,
            usage: None,
            read_files: None,
            modified_files: None,
            aborted: false,
            error: Some(failure),
        };
    }
    if has_tool_call(&response) {
        return BranchSummaryResult {
            summary: None,
            usage: None,
            read_files: None,
            modified_files: None,
            aborted: false,
            error: Some("Branch summarization attempted to call a tool".to_owned()),
        };
    }

    let mut summary = format!("{BRANCH_SUMMARY_PREAMBLE}{}", response_text(&response));
    let (read_files, modified_files) = compute_file_lists(&preparation.file_ops);
    summary.push_str(&format_file_operations(&read_files, &modified_files));
    if summary.is_empty() {
        "No summary generated".clone_into(&mut summary);
    }
    BranchSummaryResult {
        summary: Some(summary),
        usage: Some(response.usage),
        read_files: Some(read_files),
        modified_files: Some(modified_files),
        aborted: false,
        error: None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ovo_session::{NewSessionOptions, Session, SystemSources};
    use serde_json::json;

    use super::*;

    fn message_record(id: &str, parent: Option<&str>) -> Value {
        json!({
            "type":"message",
            "id":id,
            "parentId":parent,
            "timestamp":"2025-01-01T00:00:00.000Z",
            "message":{"role":"user","content":id,"timestamp":1}
        })
    }

    #[test]
    fn collect_branch_entries_stops_at_deepest_common_ancestor() {
        let session = Session::from_records(
            "/repo",
            NewSessionOptions::default(),
            vec![
                message_record("root", None),
                message_record("old-1", Some("root")),
                message_record("old-2", Some("old-1")),
                message_record("new-1", Some("root")),
            ],
            Arc::new(SystemSources),
        )
        .expect("session");

        let (entries, common) =
            collect_entries_for_branch_summary(&session, Some("old-2"), Some("new-1"));
        assert_eq!(common.as_deref(), Some("root"));
        assert_eq!(
            entries.iter().filter_map(Entry::id).collect::<Vec<_>>(),
            ["old-1", "old-2"]
        );

        let (root_entries, no_common) =
            collect_entries_for_branch_summary(&session, Some("old-2"), None);
        assert_eq!(no_common, None);
        assert_eq!(
            root_entries
                .iter()
                .filter_map(Entry::id)
                .collect::<Vec<_>>(),
            ["root", "old-1", "old-2"]
        );
        assert!(
            collect_entries_for_branch_summary(&session, None, Some("new-1"))
                .0
                .is_empty()
        );
    }
}
