// Ported from earendil-works/pi packages/coding-agent/src/core/compaction/compaction.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/compaction.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-context-edit.test.ts (MIT).
//! Cut-point selection and compaction preparation (`compaction.ts`).

use ovo_session::{
    ContextMessage, Entry, LeafSelector, ProjectedEntry, build_session_projection,
    entry_context_messages,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::estimate::{CompactionSettings, estimate_projected_context_tokens, estimate_tokens};
use super::summary::{FileOperations, extract_file_ops_from_message};

/// Result of cut-point detection. Upstream's `-1` indices are `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct CutPointResult {
    /// Index of the first entry to keep.
    pub first_kept_entry_index: usize,
    /// Index of the message starting the split turn.
    pub turn_start_index: Option<usize>,
    /// Whether the cut is inside a turn.
    pub is_split_turn: bool,
}

fn role_is_cut_point(role: Option<&str>) -> bool {
    matches!(
        role,
        Some(
            "user"
                | "assistant"
                | "bashExecution"
                | "custom"
                | "branchSummary"
                | "compactionSummary"
        )
    )
}

fn role_is_turn_start(role: Option<&str>) -> bool {
    matches!(
        role,
        Some("user" | "bashExecution" | "custom" | "branchSummary" | "compactionSummary")
    )
}

fn is_cut_point_message(message: &ContextMessage) -> bool {
    role_is_cut_point(message.role())
}

fn is_turn_start_message(message: &ContextMessage) -> bool {
    role_is_turn_start(message.role())
}

fn is_turn_start_entry(entry: &Entry) -> bool {
    if entry.entry_type() == Some("compaction") {
        return false;
    }
    entry_context_messages(entry)
        .iter()
        .any(is_turn_start_message)
}

fn find_valid_cut_points(entries: &[&Entry], start_index: usize, end_index: usize) -> Vec<usize> {
    let mut cut_points = Vec::new();
    for index in start_index..end_index.min(entries.len()) {
        let Some(entry) = entries.get(index) else {
            continue;
        };
        if entry.entry_type() == Some("compaction") {
            continue;
        }
        if entry_context_messages(entry)
            .iter()
            .any(is_cut_point_message)
        {
            cut_points.push(index);
        }
    }
    cut_points
}

/// `findTurnStartIndex`: the context-visible user-like entry that starts the
/// turn containing `entry_index`, scanning no farther back than `start_index`.
#[must_use]
pub fn find_turn_start_index(
    entries: &[&Entry],
    entry_index: usize,
    start_index: usize,
) -> Option<usize> {
    let mut index = entry_index.min(entries.len().saturating_sub(1));
    loop {
        if entries
            .get(index)
            .is_some_and(|entry| is_turn_start_entry(entry))
        {
            return Some(index);
        }
        if index == start_index || index == 0 {
            return None;
        }
        index -= 1;
    }
}

/// `findCutPoint` over raw, non-projected branch entries.
#[must_use]
pub fn find_cut_point(
    entries: &[&Entry],
    start_index: usize,
    end_index: usize,
    keep_recent_tokens: u64,
) -> CutPointResult {
    let end_index = end_index.min(entries.len());
    let start_index = start_index.min(end_index);
    let cut_points = find_valid_cut_points(entries, start_index, end_index);
    let Some(first_cut_point) = cut_points.first().copied() else {
        return CutPointResult {
            first_kept_entry_index: start_index,
            turn_start_index: None,
            is_split_turn: false,
        };
    };

    let mut accumulated_tokens = 0u64;
    let mut cut_index = first_cut_point;
    for index in (start_index..end_index).rev() {
        let message_tokens: u64 = entries.get(index).map_or(0, |entry| {
            entry_context_messages(entry)
                .iter()
                .map(|message| estimate_tokens(message.as_map()))
                .sum()
        });
        if message_tokens == 0 {
            continue;
        }
        accumulated_tokens = accumulated_tokens.saturating_add(message_tokens);
        if accumulated_tokens >= keep_recent_tokens {
            cut_index = cut_points
                .iter()
                .copied()
                .find(|candidate| *candidate >= index)
                .or_else(|| cut_points.last().copied())
                .unwrap_or(first_cut_point);
            break;
        }
    }

    while cut_index > start_index {
        let Some(previous) = entries.get(cut_index.saturating_sub(1)).copied() else {
            break;
        };
        if previous.entry_type() == Some("compaction")
            || !entry_context_messages(previous).is_empty()
        {
            break;
        }
        cut_index -= 1;
    }

    let starts_turn = entries
        .get(cut_index)
        .is_some_and(|entry| is_turn_start_entry(entry));
    let turn_start_index = if starts_turn {
        None
    } else {
        find_turn_start_index(entries, cut_index, start_index)
    };
    CutPointResult {
        first_kept_entry_index: cut_index,
        turn_start_index,
        is_split_turn: !starts_turn && turn_start_index.is_some(),
    }
}

fn is_projected_turn_start(entry: &ProjectedEntry<'_>) -> bool {
    if entry.source.entry_type() == Some("compaction") {
        return false;
    }
    entry.messages.iter().any(is_turn_start_message)
}

fn find_projected_turn_start_index(
    entries: &[ProjectedEntry<'_>],
    entry_index: usize,
    start_index: usize,
) -> Option<usize> {
    let mut index = entry_index.min(entries.len().saturating_sub(1));
    loop {
        if entries.get(index).is_some_and(is_projected_turn_start) {
            return Some(index);
        }
        if index == start_index || index == 0 {
            return None;
        }
        index -= 1;
    }
}

fn is_intrinsically_visible(entry: &ProjectedEntry<'_>) -> bool {
    entry.source.entry_type() != Some("context_edit")
        && !entry_context_messages(entry.source).is_empty()
}

fn is_omitted(entry: &ProjectedEntry<'_>) -> bool {
    is_intrinsically_visible(entry) && entry.messages.is_empty()
}

fn find_projected_cut_point(
    entries: &[ProjectedEntry<'_>],
    start_index: usize,
    end_index: usize,
    keep_recent_tokens: u64,
) -> CutPointResult {
    let end_index = end_index.min(entries.len());
    let start_index = start_index.min(end_index);
    let mut cut_points = Vec::new();
    for index in start_index..end_index {
        if let Some(entry) = entries.get(index)
            && entry.source.entry_type() != Some("compaction")
            && entry.messages.iter().any(is_cut_point_message)
        {
            cut_points.push(index);
        }
    }
    let Some(first_cut_point) = cut_points.first().copied() else {
        return CutPointResult {
            first_kept_entry_index: start_index,
            turn_start_index: None,
            is_split_turn: false,
        };
    };

    let mut accumulated_tokens = 0u64;
    let mut exceeded_budget = false;
    let mut cut_index = first_cut_point;
    for index in (start_index..end_index).rev() {
        let message_tokens: u64 = entries.get(index).map_or(0, |entry| {
            entry
                .messages
                .iter()
                .map(|message| estimate_tokens(message.as_map()))
                .sum()
        });
        if message_tokens == 0 {
            continue;
        }
        accumulated_tokens = accumulated_tokens.saturating_add(message_tokens);
        if accumulated_tokens >= keep_recent_tokens {
            exceeded_budget = true;
            cut_index = cut_points
                .iter()
                .copied()
                .find(|candidate| *candidate >= index)
                .or_else(|| cut_points.last().copied())
                .unwrap_or(first_cut_point);
            break;
        }
    }

    // Recovery omission suffix rule (compaction.ts L823-L851): advance only
    // across a closed suffix whose visible entries are all omissions.
    let suffix_start = cut_index.saturating_add(1).min(end_index);
    let suffix = entries.get(suffix_start..end_index).unwrap_or_default();
    let omitted_suffix_ids: std::collections::HashSet<&str> = suffix
        .iter()
        .filter(|entry| is_omitted(entry))
        .filter_map(|entry| entry.source.id())
        .collect();
    let has_external_replacement = suffix.iter().any(|entry| {
        if entry.source.entry_type() != Some("context_edit") {
            return false;
        }
        let replacement_is_null =
            matches!(entry.source.as_map().get("replacement"), Some(Value::Null));
        let target_is_omitted = entry
            .source
            .as_map()
            .get("targetId")
            .and_then(Value::as_str)
            .is_some_and(|target| omitted_suffix_ids.contains(target));
        !replacement_is_null && !target_is_omitted
    });
    let has_omitted_assistant = suffix.iter().any(|entry| {
        entry.source.entry_type() == Some("message")
            && entry
                .source
                .as_map()
                .get("message")
                .and_then(|message| message.get("role"))
                .and_then(Value::as_str)
                == Some("assistant")
            && is_omitted(entry)
    });
    let closed_suffix = suffix.iter().all(|entry| {
        entry.source.entry_type() != Some("compaction")
            && (!is_intrinsically_visible(entry) || is_omitted(entry))
    });
    if exceeded_budget && !has_external_replacement && has_omitted_assistant && closed_suffix {
        cut_index = cut_index.saturating_add(1).min(end_index.saturating_sub(1));
    }

    while cut_index > start_index {
        let Some(previous) = entries.get(cut_index.saturating_sub(1)) else {
            break;
        };
        if previous.source.entry_type() == Some("compaction") || !previous.messages.is_empty() {
            break;
        }
        cut_index -= 1;
    }
    let starts_turn = entries.get(cut_index).is_some_and(is_projected_turn_start);
    let turn_start_index = if starts_turn {
        None
    } else {
        find_projected_turn_start_index(entries, cut_index, start_index)
    };
    CutPointResult {
        first_kept_entry_index: cut_index,
        turn_start_index,
        is_split_turn: !starts_turn && turn_start_index.is_some(),
    }
}

/// Data needed to generate one compaction summary.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CompactionPreparation {
    /// Id of the first entry retained verbatim.
    pub first_kept_entry_id: String,
    /// Messages summarized and discarded.
    pub messages_to_summarize: Vec<ContextMessage>,
    /// Messages summarized as a split-turn prefix.
    pub turn_prefix_messages: Vec<ContextMessage>,
    /// Whether the cut splits a turn.
    pub is_split_turn: bool,
    /// Estimated context tokens before compaction.
    pub tokens_before: u64,
    /// Previous compaction summary for iterative update.
    pub previous_summary: Option<String>,
    /// File operations collected from the summarized messages.
    pub file_ops: FileOperations,
    /// Settings used for this preparation.
    pub settings: CompactionSettings,
}

fn context_messages_json(messages: &[ContextMessage]) -> Vec<Map<String, Value>> {
    messages
        .iter()
        .map(|message| message.as_map().clone())
        .collect()
}

impl Serialize for CompactionPreparation {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct as _;
        let len = if self.previous_summary.is_some() {
            8
        } else {
            7
        };
        let mut state = serializer.serialize_struct("CompactionPreparation", len)?;
        state.serialize_field("firstKeptEntryId", &self.first_kept_entry_id)?;
        state.serialize_field(
            "messagesToSummarize",
            &context_messages_json(&self.messages_to_summarize),
        )?;
        state.serialize_field(
            "turnPrefixMessages",
            &context_messages_json(&self.turn_prefix_messages),
        )?;
        state.serialize_field("isSplitTurn", &self.is_split_turn)?;
        state.serialize_field("tokensBefore", &self.tokens_before)?;
        if let Some(previous) = &self.previous_summary {
            state.serialize_field("previousSummary", previous)?;
        }
        state.serialize_field("fileOps", &self.file_ops)?;
        state.serialize_field("settings", &self.settings)?;
        state.end()
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CompactionPreparationWire {
    first_kept_entry_id: String,
    #[serde(default)]
    messages_to_summarize: Vec<Map<String, Value>>,
    #[serde(default)]
    turn_prefix_messages: Vec<Map<String, Value>>,
    #[serde(default)]
    is_split_turn: bool,
    #[serde(default)]
    tokens_before: u64,
    #[serde(default)]
    previous_summary: Option<String>,
    #[serde(default)]
    file_ops: FileOperations,
    #[serde(default)]
    settings: CompactionSettings,
}

impl<'de> Deserialize<'de> for CompactionPreparation {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = CompactionPreparationWire::deserialize(deserializer)?;
        Ok(Self {
            first_kept_entry_id: wire.first_kept_entry_id,
            messages_to_summarize: wire
                .messages_to_summarize
                .into_iter()
                .map(ContextMessage::from_map)
                .collect(),
            turn_prefix_messages: wire
                .turn_prefix_messages
                .into_iter()
                .map(ContextMessage::from_map)
                .collect(),
            is_split_turn: wire.is_split_turn,
            tokens_before: wire.tokens_before,
            previous_summary: wire.previous_summary,
            file_ops: wire.file_ops,
            settings: wire.settings,
        })
    }
}

fn projected_conversation_messages(entry: &ProjectedEntry<'_>) -> Vec<ContextMessage> {
    if entry.source.entry_type() == Some("compaction") {
        return Vec::new();
    }
    entry
        .messages
        .iter()
        .filter(|message| message.role() != Some("system"))
        .cloned()
        .collect()
}

fn extract_previous_file_ops(
    entries: &[ProjectedEntry<'_>],
    index: Option<usize>,
    file_ops: &mut FileOperations,
) {
    let Some(index) = index else {
        return;
    };
    let Some(entry) = entries.get(index) else {
        return;
    };
    if entry.source.entry_type() != Some("compaction")
        || entry
            .source
            .as_map()
            .get("fromHook")
            .and_then(Value::as_bool)
            == Some(true)
    {
        return;
    }
    let Some(details) = entry
        .source
        .as_map()
        .get("details")
        .and_then(Value::as_object)
    else {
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

/// `prepareCompaction`: choose the retained suffix and the projected messages
/// that must be summarized. `None` means there is nothing useful to compact.
#[must_use]
pub fn prepare_compaction(
    path_entries: &[&Entry],
    settings: CompactionSettings,
) -> Option<CompactionPreparation> {
    if path_entries
        .last()
        .is_some_and(|entry| entry.entry_type() == Some("compaction"))
    {
        return None;
    }

    let projection = build_session_projection(path_entries, LeafSelector::Last);
    let projected_entries = &projection.entries;
    let previous_compaction_index = projected_entries.iter().position(|entry| {
        entry.source.entry_type() == Some("compaction") && !entry.messages.is_empty()
    });
    let mut previous_summary = None;
    let boundary_start = previous_compaction_index.map_or(0, |index| {
        previous_summary = projected_entries
            .get(index)
            .and_then(|entry| entry.source.as_map().get("summary"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        index.saturating_add(1)
    });
    let boundary_end = projected_entries.len();
    let tokens_before = estimate_projected_context_tokens(&projection, path_entries).tokens;
    let cut_point = find_projected_cut_point(
        projected_entries,
        boundary_start,
        boundary_end,
        settings.keep_recent_tokens,
    );
    let first_kept_entry_id = projected_entries
        .get(cut_point.first_kept_entry_index)
        .and_then(|entry| entry.source.id())
        .map(str::to_owned)?;

    let history_end = if cut_point.is_split_turn {
        cut_point
            .turn_start_index
            .unwrap_or(cut_point.first_kept_entry_index)
    } else {
        cut_point.first_kept_entry_index
    };
    let messages_to_summarize = projected_entries
        .get(boundary_start..history_end.min(boundary_end))
        .unwrap_or_default()
        .iter()
        .flat_map(projected_conversation_messages)
        .collect::<Vec<_>>();
    let turn_prefix_messages = if cut_point.is_split_turn {
        projected_entries
            .get(
                cut_point
                    .turn_start_index
                    .unwrap_or(cut_point.first_kept_entry_index)
                    ..cut_point.first_kept_entry_index.min(boundary_end),
            )
            .unwrap_or_default()
            .iter()
            .flat_map(projected_conversation_messages)
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    if messages_to_summarize.is_empty() && turn_prefix_messages.is_empty() {
        return None;
    }

    let mut file_ops = FileOperations::default();
    extract_previous_file_ops(projected_entries, previous_compaction_index, &mut file_ops);
    for message in &messages_to_summarize {
        extract_file_ops_from_message(message.as_map(), &mut file_ops);
    }
    if cut_point.is_split_turn {
        for message in &turn_prefix_messages {
            extract_file_ops_from_message(message.as_map(), &mut file_ops);
        }
    }

    Some(CompactionPreparation {
        first_kept_entry_id,
        messages_to_summarize,
        turn_prefix_messages,
        is_split_turn: cut_point.is_split_turn,
        tokens_before,
        previous_summary,
        file_ops,
        settings,
    })
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::panic,
        clippy::indexing_slicing,
        clippy::excessive_nesting,
        clippy::shadow_unrelated,
        reason = "unit tests use fixed inputs and independent cases in sequence"
    )]
    use ovo_ai::json;
    use serde_json::json;

    use super::*;
    use crate::compaction::testutil::{
        assistant, compaction, custom, entry, message_entry, refs, user,
    };

    fn settings(keep_recent_tokens: u64) -> CompactionSettings {
        CompactionSettings {
            enabled: true,
            reserve_tokens: 16_384,
            keep_recent_tokens,
        }
    }

    fn summarized_text(messages: &[ContextMessage]) -> String {
        messages
            .iter()
            .filter_map(|message| {
                message
                    .as_map()
                    .get("content")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .or_else(|| {
                        message
                            .as_map()
                            .get("content")
                            .and_then(Value::as_array)
                            .map(|blocks| {
                                blocks
                                    .iter()
                                    .filter_map(|block| block.get("text").and_then(Value::as_str))
                                    .collect::<Vec<_>>()
                                    .join(" ")
                            })
                    })
                    .or_else(|| {
                        message
                            .as_map()
                            .get("summary")
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                    })
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn cut_point_uses_valid_message_entries() {
        // Ports compaction.test.ts L314-L333.
        let mut entries = Vec::new();
        for index in 0..10 {
            let user_id = format!("u{index}");
            let assistant_id = format!("a{index}");
            let parent = entries.last().and_then(Entry::id).map(str::to_owned);
            entries.push(user(&user_id, parent.as_deref(), &format!("User {index}")));
            let parent = entries.last().and_then(Entry::id).map(str::to_owned);
            entries.push(assistant(
                &assistant_id,
                parent.as_deref(),
                &format!("Assistant {index}"),
                0,
                100,
                (u64::try_from(index).unwrap_or(0) + 1) * 1_000,
                0,
            ));
        }
        let result = find_cut_point(&refs(&entries), 0, entries.len(), 2_500);
        assert!(matches!(
            entries[result.first_kept_entry_index]
                .as_map()
                .get("message")
                .and_then(|message| message.get("role"))
                .and_then(Value::as_str),
            Some("user" | "assistant")
        ));
    }

    #[test]
    fn cut_point_start_fallbacks_and_split_turn() {
        // Ports compaction.test.ts L335-L373.
        let single = [assistant("a", None, "a", 100, 50, 0, 0)];
        let result = find_cut_point(&refs(&single), 0, 1, 1_000);
        assert_eq!(result.first_kept_entry_index, 0);

        let fitting = [
            user("u1", None, "1"),
            assistant("a1", Some("u1"), "a", 0, 50, 500, 0),
            user("u2", Some("a1"), "2"),
            assistant("a2", Some("u2"), "b", 0, 50, 1_000, 0),
        ];
        assert_eq!(
            find_cut_point(&refs(&fitting), 0, fitting.len(), 50_000).first_kept_entry_index,
            0
        );

        let split = [
            user("u1", None, "Turn 1"),
            assistant("a1", Some("u1"), "A1", 0, 100, 1_000, 0),
            user("u2", Some("a1"), "Turn 2"),
            assistant("a21", Some("u2"), "A2-1", 0, 100, 5_000, 0),
            assistant("a22", Some("a21"), "A2-2", 0, 100, 8_000, 0),
            assistant("a23", Some("a22"), "A2-3", 0, 100, 10_000, 0),
        ];
        let result = find_cut_point(&refs(&split), 0, split.len(), 3_000);
        if split[result.first_kept_entry_index]
            .as_map()
            .get("message")
            .and_then(|message| message.get("role"))
            .and_then(Value::as_str)
            == Some("assistant")
        {
            assert!(result.is_split_turn);
            assert_eq!(result.turn_start_index, Some(2));
        }
    }

    #[test]
    fn cut_point_budgets_context_visible_custom_messages() {
        // Ports compaction.test.ts L375-L392.
        let long = "x".repeat(4_000);
        let entries = [
            user("u", None, "hi"),
            assistant("a", Some("u"), "hello", 100, 50, 0, 0),
            custom("c", Some("a"), &long),
            assistant("ok", Some("c"), "ok", 100, 50, 0, 0),
        ];
        let tiny = find_cut_point(&refs(&entries), 0, entries.len(), 1);
        assert_eq!(tiny.first_kept_entry_index, 3);
        assert!(tiny.is_split_turn);
        assert_eq!(tiny.turn_start_index, Some(2));

        let custom_fits = find_cut_point(&refs(&entries), 0, entries.len(), 2);
        assert_eq!(custom_fits.first_kept_entry_index, 2);
        assert!(!custom_fits.is_split_turn);
        assert_eq!(custom_fits.turn_start_index, None);
    }

    #[test]
    fn cut_point_falls_back_before_oversized_tool_result_and_prepares_turn_prefix() {
        // Ports compaction.test.ts L394-L428 (regression #9740).
        let tool_call_message = json!({
            "role":"assistant",
            "content":[{"type":"toolCall","id":"call-1","name":"read","arguments":{"path":"big.txt"}}],
            "api":"anthropic-messages","provider":"anthropic","model":"claude-sonnet-4-5",
            "usage":{"input":100,"output":50,"cacheRead":0,"cacheWrite":0,"totalTokens":150,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
            "stopReason":"toolUse","timestamp":1
        });
        let entries = [
            user("u-old", None, "old history"),
            assistant("a-old", Some("u-old"), "old answer", 100, 50, 0, 0),
            user("u-current", Some("a-old"), "read the large file"),
            message_entry("tool-call", Some("u-current"), tool_call_message),
            message_entry(
                "tool-result",
                Some("tool-call"),
                json!({
                    "role":"toolResult","toolCallId":"call-1","toolName":"read",
                    "content":[{"type":"text","text":"x".repeat(8_000)}],"isError":false,"timestamp":1
                }),
            ),
        ];
        let result = find_cut_point(&refs(&entries), 0, entries.len(), 1_000);
        assert_eq!(result.first_kept_entry_index, 3);
        assert_eq!(result.turn_start_index, Some(2));
        assert!(result.is_split_turn);

        let preparation = prepare_compaction(&refs(&entries), settings(1_000))
            .unwrap_or_else(|| panic!("preparation"));
        assert_eq!(preparation.first_kept_entry_id, "tool-call");
        assert_eq!(
            summarized_text(&preparation.messages_to_summarize),
            "old history\nold answer"
        );
        assert_eq!(
            summarized_text(&preparation.turn_prefix_messages),
            "read the large file"
        );
    }

    #[test]
    fn prepare_compaction_does_not_treat_system_as_conversation_history() {
        // Ports compaction.test.ts L517-L537.
        let entries = [
            message_entry(
                "sys",
                None,
                json!({"role":"system","content":"","sections":{"preamble":"current prompt"},"timestamp":1}),
            ),
            user("u", Some("sys"), "one long turn"),
            assistant("a", Some("u"), "assistant suffix", 100, 50, 0, 0),
        ];
        let preparation = prepare_compaction(&refs(&entries), settings(1))
            .unwrap_or_else(|| panic!("preparation"));
        assert_eq!(preparation.first_kept_entry_id, "a");
        assert!(preparation.is_split_turn);
        assert!(preparation.messages_to_summarize.is_empty());
        assert_eq!(
            summarized_text(&preparation.turn_prefix_messages),
            "one long turn"
        );
    }

    #[test]
    fn prepare_compaction_skips_when_previous_kept_window_still_fits() {
        // Ports compaction.test.ts L540-L556.
        let entries = [
            user("u1", None, "user msg 1 (summarized by compaction1)"),
            assistant("a1", Some("u1"), "assistant msg 1", 100, 50, 0, 0),
            user("u2", Some("a1"), "user msg 2 - kept by compaction1"),
            assistant("a2", Some("u2"), "assistant msg 2", 100, 50, 0, 0),
            user("u3", Some("a2"), "user msg 3 - kept by compaction1"),
            assistant("a3", Some("u3"), "assistant msg 3", 5_000, 1_000, 0, 0),
            compaction("c1", Some("a3"), "First summary", "u2"),
            user("u4", Some("c1"), "user msg 4 (new after compaction1)"),
            assistant("a4", Some("u4"), "assistant msg 4", 8_000, 2_000, 0, 0),
        ];
        assert!(prepare_compaction(&refs(&entries), CompactionSettings::default()).is_none());
    }

    #[test]
    fn prepare_compaction_resummarizes_previous_kept_messages_when_window_moves() {
        // Ports compaction.test.ts L558-L581.
        let repeat = |text: &str, count: usize| text.repeat(count);
        let entries = [
            user(
                "u1",
                None,
                &repeat("user msg 1 (summarized by compaction1)", 4),
            ),
            assistant(
                "a1",
                Some("u1"),
                &repeat("assistant msg 1", 4),
                100,
                50,
                0,
                0,
            ),
            user(
                "u2",
                Some("a1"),
                &repeat("user msg 2 - kept by compaction1 ", 12),
            ),
            assistant(
                "a2",
                Some("u2"),
                &repeat("assistant msg 2 ", 12),
                100,
                50,
                0,
                0,
            ),
            user(
                "u3",
                Some("a2"),
                &repeat("user msg 3 - kept by compaction1 ", 12),
            ),
            assistant(
                "a3",
                Some("u3"),
                &repeat("assistant msg 3 ", 12),
                5_000,
                1_000,
                0,
                0,
            ),
            compaction("c1", Some("a3"), "First summary", "u2"),
            user(
                "u4",
                Some("c1"),
                &repeat("user msg 4 (new after compaction1) ", 12),
            ),
            assistant(
                "a4",
                Some("u4"),
                &repeat("assistant msg 4 ", 12),
                8_000,
                2_000,
                0,
                0,
            ),
        ];
        let preparation = prepare_compaction(&refs(&entries), settings(100))
            .unwrap_or_else(|| panic!("preparation"));
        let summarized = summarized_text(&preparation.messages_to_summarize);
        assert!(summarized.contains("user msg 2 - kept by compaction1"));
        assert!(summarized.contains("user msg 3 - kept by compaction1"));
        assert!(!summarized.contains("First summary"));
        assert_eq!(
            preparation.previous_summary.as_deref(),
            Some("First summary")
        );
    }

    #[test]
    fn prepare_compaction_declines_when_latest_entry_is_compaction() {
        // Ports compaction.ts prepareCompaction L902-L905.
        let entries = [
            user("u", None, "hello"),
            compaction("c", Some("u"), "summary", "u"),
        ];
        assert!(prepare_compaction(&refs(&entries), settings(1)).is_none());
    }
    #[test]
    fn projected_estimate_does_not_trust_pre_edit_usage() {
        // Ports session-context-edit.test.ts L201-L221.
        use ovo_session::{LeafSelector, build_session_projection};

        use crate::compaction::estimate::estimate_projected_context_tokens;
        use crate::compaction::testutil::context_edit;
        let entries = [
            user("u-large", None, &"discarded input ".repeat(2_000)),
            assistant("a", Some("u-large"), "small answer", 10_000, 1, 0, 0),
            context_edit("edit-u", Some("a"), "u-large", Value::Null),
        ];
        let projection = build_session_projection(&refs(&entries), LeafSelector::Last);
        let estimate = estimate_projected_context_tokens(&projection, &refs(&entries));
        assert_eq!(estimate.usage_tokens, 0);
        assert!(estimate.tokens < 100);

        let entries = [
            user("u-large", None, &"discarded input ".repeat(2_000)),
            assistant("a", Some("u-large"), "small answer", 10_000, 1, 0, 0),
            context_edit("edit-u", Some("a"), "u-large", Value::Null),
            context_edit("edit-a", Some("edit-u"), "a", Value::Null),
        ];
        let projection = build_session_projection(&refs(&entries), LeafSelector::Last);
        assert_eq!(
            estimate_projected_context_tokens(&projection, &refs(&entries)).tokens,
            0
        );
    }

    #[test]
    fn projected_estimate_uses_usage_after_latest_edit_but_not_after_compaction() {
        // Ports session-context-edit.test.ts L223-L257.
        use ovo_session::{LeafSelector, build_session_projection};

        use crate::compaction::estimate::estimate_projected_context_tokens;
        use crate::compaction::testutil::context_edit;
        let entries = [
            user("u", None, "original"),
            context_edit("edit-u", Some("u"), "u", json!({"content":"edited"})),
            assistant("a", Some("edit-u"), "answer", 4_000, 100, 0, 0),
            user("next", Some("a"), "next"),
        ];
        let projection = build_session_projection(&refs(&entries), LeafSelector::Last);
        let estimate = estimate_projected_context_tokens(&projection, &refs(&entries));
        assert_eq!(estimate.usage_tokens, 4_100);
        assert_eq!(estimate.trailing_tokens, 1);
        assert_eq!(estimate.tokens, 4_101);

        let entries = [
            user("u", None, "small input"),
            context_edit("edit-u", Some("u"), "u", json!({"content":"edited input"})),
            assistant("a", Some("edit-u"), "answer", 50_000, 1, 0, 0),
            compaction("c", Some("a"), "small summary", "u"),
        ];
        let projection = build_session_projection(&refs(&entries), LeafSelector::Last);
        let estimate = estimate_projected_context_tokens(&projection, &refs(&entries));
        assert_eq!(estimate.usage_tokens, 0);
        assert!(estimate.tokens < 100);
    }

    #[test]
    fn projected_estimate_includes_effective_system_and_tool_context_after_edit() {
        // Ports session-context-edit.test.ts L259-L281.
        use ovo_session::{LeafSelector, build_session_projection};

        use crate::compaction::estimate::estimate_projected_context_tokens;
        use crate::compaction::testutil::context_edit;
        let entries = [
            message_entry(
                "sys",
                None,
                json!({
                    "role":"system","content":"system prompt ".repeat(3_000),
                    "toolsAdded":[{"name":"example","description":"tool declaration ".repeat(100),"parameters":{"type":"object","properties":{}}}],
                    "timestamp":1
                }),
            ),
            user("u", Some("sys"), "ask"),
            assistant("a", Some("u"), "done", 10, 1, 0, 0),
            context_edit("edit-u", Some("a"), "u", json!({"content":"ask"})),
        ];
        let projection = build_session_projection(&refs(&entries), LeafSelector::Last);
        assert!(estimate_projected_context_tokens(&projection, &refs(&entries)).tokens > 10_000);
    }

    #[test]
    fn prepare_does_not_advance_past_boundary_replacement_of_candidate_input() {
        // Ports session-context-edit.test.ts L283-L309.
        use crate::compaction::testutil::context_edit;
        use crate::compaction::testutil::custom_entry;
        let entries = [
            user("u-old", None, "old request"),
            assistant("a-old", Some("u-old"), "old answer", 10, 1, 0, 0),
            user("u-replaced", Some("a-old"), "original input"),
            assistant(
                "a-replaced",
                Some("u-replaced"),
                "answered original input",
                10,
                1,
                0,
                0,
            ),
            context_edit(
                "edit-u",
                Some("a-replaced"),
                "u-replaced",
                json!({"content":"NEW-INSTRUCTION ".repeat(100)}),
            ),
            context_edit("edit-a", Some("edit-u"), "a-replaced", Value::Null),
            custom_entry("bookkeeping", Some("edit-a")),
        ];
        let preparation = prepare_compaction(&refs(&entries), settings(1))
            .unwrap_or_else(|| panic!("preparation"));
        assert_eq!(preparation.first_kept_entry_id, "u-replaced");
        let serialized = json::to_string(
            &preparation
                .messages_to_summarize
                .iter()
                .map(ContextMessage::as_map)
                .collect::<Vec<_>>(),
        )
        .unwrap_or_default()
            + &json::to_string(
                &preparation
                    .turn_prefix_messages
                    .iter()
                    .map(ContextMessage::as_map)
                    .collect::<Vec<_>>(),
            )
            .unwrap_or_default();
        assert!(!serialized.contains("NEW-INSTRUCTION"));
    }

    #[test]
    fn prepare_does_not_let_metadata_move_cut_past_unsent_input() {
        // Ports session-context-edit.test.ts L311-L330.
        use crate::compaction::testutil::{custom_entry, custom_message_entry};
        let entries = [
            user("u-old", None, "old request"),
            assistant("a-old", Some("u-old"), "old answer", 10, 1, 0, 0),
            custom_message_entry(
                "instruction",
                Some("a-old"),
                &"UNSENT-INSTRUCTION ".repeat(100),
            ),
            custom_entry("bookkeeping", Some("instruction")),
        ];
        let preparation = prepare_compaction(&refs(&entries), settings(1))
            .unwrap_or_else(|| panic!("preparation"));
        assert_eq!(preparation.first_kept_entry_id, "instruction");
        let serialized = json::to_string(
            &preparation
                .messages_to_summarize
                .iter()
                .map(ContextMessage::as_map)
                .collect::<Vec<_>>(),
        )
        .unwrap_or_default()
            + &json::to_string(
                &preparation
                    .turn_prefix_messages
                    .iter()
                    .map(ContextMessage::as_map)
                    .collect::<Vec<_>>(),
            )
            .unwrap_or_default();
        assert!(!serialized.contains("UNSENT-INSTRUCTION"));
    }

    #[test]
    fn omitted_custom_message_is_not_a_recovery_attempt() {
        // Ports session-context-edit.test.ts L332-L349.
        use crate::compaction::testutil::{context_edit, custom_message_entry};
        let entries = [
            user("u", None, &"unanswered input ".repeat(100)),
            custom_message_entry("temporary", Some("u"), "temporary context"),
            context_edit("omit", Some("temporary"), "temporary", Value::Null),
        ];
        assert!(prepare_compaction(&refs(&entries), settings(1)).is_none());
    }

    #[test]
    fn recovery_omission_suffix_advances_past_input_but_keeps_turn_prefix() {
        // Ports session-context-edit.test.ts L351-L377.
        use crate::compaction::testutil::{context_edit, custom_entry};
        let entries = [
            user("u", None, &"recovery input ".repeat(100)),
            assistant("attempt", Some("u"), "failed attempt", 10, 1, 0, 0),
            context_edit("omit", Some("attempt"), "attempt", Value::Null),
            custom_entry("bookkeeping", Some("omit")),
        ];
        let preparation = prepare_compaction(&refs(&entries), settings(1))
            .unwrap_or_else(|| panic!("preparation"));
        assert_eq!(preparation.first_kept_entry_id, "attempt");
        assert!(summarized_text(&preparation.turn_prefix_messages).contains("recovery input"));
        assert!(!summarized_text(&preparation.messages_to_summarize).contains("recovery input"));
    }

    #[test]
    fn prepare_compaction_uses_edited_model_content() {
        // Ports session-context-edit.test.ts L379-L399.
        use crate::compaction::testutil::context_edit;
        let entries = [
            user("omit-me", None, &"OMIT-ME ".repeat(100)),
            assistant(
                "old",
                Some("omit-me"),
                &"old answer ".repeat(100),
                10,
                1,
                0,
                0,
            ),
            context_edit("omit", Some("old"), "omit-me", Value::Null),
            user("keep", Some("omit"), "keep"),
            assistant("suffix", Some("keep"), "suffix", 10, 1, 0, 0),
        ];
        let preparation = prepare_compaction(&refs(&entries), settings(1))
            .unwrap_or_else(|| panic!("preparation"));
        let serialized = json::to_string(
            &preparation
                .messages_to_summarize
                .iter()
                .map(ContextMessage::as_map)
                .collect::<Vec<_>>(),
        )
        .unwrap_or_default()
            + &json::to_string(
                &preparation
                    .turn_prefix_messages
                    .iter()
                    .map(ContextMessage::as_map)
                    .collect::<Vec<_>>(),
            )
            .unwrap_or_default();
        assert!(!serialized.contains("OMIT-ME"));
    }
    #[test]
    fn build_session_context_without_compaction_loads_all_messages() {
        // Ports compaction.test.ts L431-L444.
        use ovo_session::{LeafSelector, build_session_projection};
        let entries = [
            user("u1", None, "1"),
            assistant("a1", Some("u1"), "a", 100, 50, 0, 0),
            user("u2", Some("a1"), "2"),
            assistant("a2", Some("u2"), "b", 100, 50, 0, 0),
        ];
        let loaded = build_session_projection(&refs(&entries), LeafSelector::Last);
        assert_eq!(loaded.messages.len(), 4);
        assert_eq!(loaded.thinking_level, "off");
        let model = loaded.model.expect("model");
        assert_eq!(model.provider, "anthropic");
        assert_eq!(model.model_id, "claude-sonnet-4-5");
    }

    #[test]
    fn build_session_context_single_multiple_and_keep_all_compactions() {
        // Ports compaction.test.ts L446-L500.
        use ovo_session::{LeafSelector, build_session_projection};
        let single = [
            user("u1", None, "1"),
            assistant("a1", Some("u1"), "a", 100, 50, 0, 0),
            user("u2", Some("a1"), "2"),
            assistant("a2", Some("u2"), "b", 100, 50, 0, 0),
            compaction("c", Some("a2"), "Summary of 1,a,2,b", "u2"),
            user("u3", Some("c"), "3"),
            assistant("a3", Some("u3"), "c", 100, 50, 0, 0),
        ];
        let loaded = build_session_projection(&refs(&single), LeafSelector::Last);
        assert_eq!(loaded.messages.len(), 5);
        assert_eq!(loaded.messages[0].role(), Some("compactionSummary"));
        assert!(
            loaded.messages[0]
                .as_map()
                .get("summary")
                .and_then(Value::as_str)
                .expect("summary")
                .contains("Summary of 1,a,2,b")
        );

        let multiple = [
            user("u1", None, "1"),
            assistant("a1", Some("u1"), "a", 100, 50, 0, 0),
            compaction("c1", Some("a1"), "First summary", "u1"),
            user("u2", Some("c1"), "2"),
            assistant("b", Some("u2"), "b", 100, 50, 0, 0),
            user("u3", Some("b"), "3"),
            assistant("c", Some("u3"), "c", 100, 50, 0, 0),
            compaction("c2", Some("c"), "Second summary", "u3"),
            user("u4", Some("c2"), "4"),
            assistant("d", Some("u4"), "d", 100, 50, 0, 0),
        ];
        let loaded = build_session_projection(&refs(&multiple), LeafSelector::Last);
        assert_eq!(loaded.messages.len(), 5);
        assert!(
            loaded.messages[0]
                .as_map()
                .get("summary")
                .and_then(Value::as_str)
                .expect("summary")
                .contains("Second summary")
        );

        let keep_all = [
            user("u1", None, "1"),
            assistant("a1", Some("u1"), "a", 100, 50, 0, 0),
            compaction("c1", Some("a1"), "First summary", "u1"),
            user("u2", Some("c1"), "2"),
            assistant("b", Some("u2"), "b", 100, 50, 0, 0),
        ];
        assert_eq!(
            build_session_projection(&refs(&keep_all), LeafSelector::Last)
                .messages
                .len(),
            5
        );
    }

    #[test]
    fn build_session_context_tracks_model_and_thinking_level_changes() {
        // Ports compaction.test.ts L502-L514.
        use ovo_session::{LeafSelector, build_session_projection};
        let entries = [
            user("u1", None, "1"),
            entry(
                json!({"type":"model_change","id":"mc","parentId":"u1","timestamp":"2025-01-01T00:00:00.000Z","provider":"openai","modelId":"gpt-4"}),
            ),
            assistant("a1", Some("mc"), "a", 100, 50, 0, 0),
            entry(
                json!({"type":"thinking_level_change","id":"tl","parentId":"a1","timestamp":"2025-01-01T00:00:00.000Z","thinkingLevel":"high"}),
            ),
        ];
        let loaded = build_session_projection(&refs(&entries), LeafSelector::Last);
        let model = loaded.model.expect("model");
        assert_eq!(model.provider, "anthropic");
        assert_eq!(model.model_id, "claude-sonnet-4-5");
        assert_eq!(loaded.thinking_level, "high");
    }
}
