//! Property tests for compaction preparation invariants.

use ovo_harness::compaction::{CompactionSettings, estimate_tokens, prepare_compaction};
use ovo_session::{Entry, LeafSelector, ProjectedEntry, build_session_projection};
use proptest::prelude::*;
use serde_json::{Value, json};

fn entry(value: Value) -> Entry {
    Entry::from_map(value.as_object().cloned().unwrap_or_default())
}

fn message_entry(index: usize, message: Value) -> Entry {
    entry(json!({
        "type":"message",
        "id":format!("e{index}"),
        "parentId":if index == 0 { Value::Null } else { json!(format!("e{}", index - 1)) },
        "timestamp":"2025-01-01T00:00:00.000Z",
        "message":message,
    }))
}

fn state_entry(index: usize, kind: &str) -> Entry {
    let mut object = json!({
        "type":kind,
        "id":format!("e{index}"),
        "parentId":if index == 0 { Value::Null } else { json!(format!("e{}", index - 1)) },
        "timestamp":"2025-01-01T00:00:00.000Z",
    });
    if kind == "custom" || kind == "custom_message" {
        object["customType"] = json!("property");
        object["content"] = json!({"note":index});
        object["display"] = json!(false);
    }
    if kind == "context_edit" {
        object["targetId"] = json!("missing");
        object["replacement"] = Value::Null;
    }
    entry(object)
}

#[derive(Clone, Debug)]
enum GeneratedEntry {
    User(String),
    AssistantText(String),
    AssistantToolCall(String),
    ToolResult(String, String),
    Bash(String),
    CustomMessage(String),
    BranchSummary(String),
    CompactionSummary(String),
    Metadata,
    ContextEdit,
}

fn generated_entry_strategy() -> impl Strategy<Value = GeneratedEntry> {
    prop_oneof![
        3 => "[a-z ]{1,30}".prop_map(GeneratedEntry::User),
        3 => "[a-z ]{1,30}".prop_map(GeneratedEntry::AssistantText),
        2 => "[a-z]{1,12}".prop_map(GeneratedEntry::AssistantToolCall),
        2 => ("[a-z]{1,12}", "[a-z ]{0,30}").prop_map(|(id, text)| GeneratedEntry::ToolResult(id, text)),
        1 => "[a-z ]{1,30}".prop_map(GeneratedEntry::Bash),
        1 => "[a-z ]{1,30}".prop_map(GeneratedEntry::CustomMessage),
        1 => "[a-z ]{1,30}".prop_map(GeneratedEntry::BranchSummary),
        1 => "[a-z ]{1,30}".prop_map(GeneratedEntry::CompactionSummary),
        1 => Just(GeneratedEntry::Metadata),
        1 => Just(GeneratedEntry::ContextEdit),
    ]
}

fn usage() -> Value {
    json!({"input":1,"output":1,"cacheRead":0,"cacheWrite":0,"totalTokens":2,
           "cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}})
}

fn materialize(generated: &[GeneratedEntry]) -> (Vec<Entry>, Vec<bool>) {
    let mut canonical: Vec<GeneratedEntry> = Vec::new();
    for item in generated {
        match item {
            GeneratedEntry::AssistantToolCall(id) => {
                canonical.push(GeneratedEntry::User(format!("use {id}")));
                canonical.push(GeneratedEntry::AssistantToolCall(id.clone()));
                canonical.push(GeneratedEntry::ToolResult(id.clone(), "result".to_owned()));
                canonical.push(GeneratedEntry::AssistantText("done".to_owned()));
            }
            GeneratedEntry::ToolResult(_, text) => {
                canonical.push(GeneratedEntry::User(text.clone()));
            }
            other => canonical.push(other.clone()),
        }
    }
    let mut out = Vec::new();
    let mut visible_appends = Vec::new();
    for (index, item) in canonical.iter().enumerate() {
        visible_appends.push(item.matches_visible_append());
        let entry = match item {
            GeneratedEntry::User(text) => message_entry(
                index,
                json!({"role":"user","content":text,"timestamp":index as i64}),
            ),
            GeneratedEntry::AssistantText(text) => message_entry(
                index,
                json!({"role":"assistant","content":[{"type":"text","text":text}],
                       "api":"anthropic-messages","provider":"anthropic","model":"m",
                       "usage":usage(),"stopReason":"stop","timestamp":index as i64}),
            ),
            GeneratedEntry::AssistantToolCall(id) => message_entry(
                index,
                json!({"role":"assistant","content":[{"type":"toolCall","id":id,"name":"read","arguments":{"path":"x"}}],
                       "api":"anthropic-messages","provider":"anthropic","model":"m",
                       "usage":usage(),"stopReason":"toolUse","timestamp":index as i64}),
            ),
            GeneratedEntry::ToolResult(id, text) => message_entry(
                index,
                json!({"role":"toolResult","toolCallId":id,"toolName":"read",
                       "content":[{"type":"text","text":text}],"isError":false,"timestamp":index as i64}),
            ),
            GeneratedEntry::Bash(text) => message_entry(
                index,
                json!({"role":"bashExecution","command":text,"output":text,"exitCode":0,
                       "cancelled":false,"truncated":false,"timestamp":index as i64}),
            ),
            GeneratedEntry::CustomMessage(text) => message_entry(
                index,
                json!({"role":"custom","customType":"property","content":text,"display":false,"timestamp":index as i64}),
            ),
            GeneratedEntry::BranchSummary(text) => message_entry(
                index,
                json!({"role":"branchSummary","summary":text,"timestamp":index as i64,"fromId":null}),
            ),
            GeneratedEntry::CompactionSummary(text) => message_entry(
                index,
                json!({"role":"compactionSummary","summary":text,"tokensBefore":1,"timestamp":index as i64}),
            ),
            GeneratedEntry::Metadata => state_entry(index, "custom"),
            GeneratedEntry::ContextEdit => state_entry(index, "context_edit"),
        };
        out.push(entry);
    }
    (out, visible_appends)
}

fn refs(entries: &[Entry]) -> Vec<&Entry> {
    entries.iter().collect()
}

fn message_json(message: &ovo_session::ContextMessage) -> Value {
    Value::Object(message.as_map().clone())
}

fn context_message_value(entry: &ProjectedEntry<'_>) -> Vec<Value> {
    entry.messages.iter().map(message_json).collect()
}

fn tool_calls(messages: &[Value]) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    for message in messages {
        if message.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        if let Some(content) = message.get("content").and_then(Value::as_array) {
            for block in content {
                if block.get("type").and_then(Value::as_str) == Some("toolCall")
                    && let Some(id) = block.get("id").and_then(Value::as_str)
                {
                    out.insert(id.to_owned());
                }
            }
        }
    }
    out
}

fn compaction_checkpoint(index: usize, first_kept: &str) -> Entry {
    entry(json!({
        "type":"compaction",
        "id":format!("c{index}"),
        "parentId":format!("e{}", index - 1),
        "timestamp":"2025-01-01T00:00:00.001Z",
        "summary":"summary",
        "firstKeptEntryId":first_kept,
        "tokensBefore":1,
    }))
}

fn same_preparation(entries: &[&Entry], settings: CompactionSettings) -> Result<(), TestCaseError> {
    let first = prepare_compaction(entries, settings);
    let second = prepare_compaction(entries, settings);
    match (first, second) {
        (None, None) => Ok(()),
        (Some(a), Some(b)) => {
            prop_assert_eq!(a.first_kept_entry_id, b.first_kept_entry_id);
            prop_assert_eq!(a.is_split_turn, b.is_split_turn);
            prop_assert_eq!(a.tokens_before, b.tokens_before);
            prop_assert_eq!(
                a.messages_to_summarize
                    .iter()
                    .map(message_json)
                    .collect::<Vec<_>>(),
                b.messages_to_summarize
                    .iter()
                    .map(message_json)
                    .collect::<Vec<_>>()
            );
            prop_assert_eq!(
                a.turn_prefix_messages
                    .iter()
                    .map(message_json)
                    .collect::<Vec<_>>(),
                b.turn_prefix_messages
                    .iter()
                    .map(message_json)
                    .collect::<Vec<_>>()
            );
            Ok(())
        }
        _ => Err(TestCaseError::fail(
            "prepare_compaction is nondeterministic",
        )),
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: Some(Box::new(
            proptest::test_runner::FileFailurePersistence::Direct(
                "proptest-regressions/compaction_properties.txt",
            ),
        )),
        ..ProptestConfig::with_cases(128)
    })]

    #[test]
    fn compaction_preparation_invariants(
        generated in prop::collection::vec(generated_entry_strategy(), 1..24),
        keep_recent in 1u64..240,
    ) {
        let (entries, visible_appends) = materialize(&generated);
        let references = refs(&entries);
        let mut settings = CompactionSettings::default();
        settings.reserve_tokens = 1;
        settings.keep_recent_tokens = keep_recent;
        same_preparation(&references, settings)?;

        // Token sums over ordinary projected messages are monotone as entries are appended.
        let mut previous = 0u64;
        for end in 1..=entries.len() {
            let prefix = refs(&entries[..end]);
            let projection = build_session_projection(&prefix, LeafSelector::Last);
            let sum: u64 = projection.messages.iter().map(|m| estimate_tokens(m.as_map())).sum();
            if visible_appends[end - 1] {
                prop_assert!(sum >= previous, "token sum decreased at {end}: {sum} < {previous}");
            }
            previous = sum;
        }

        let Some(preparation) = prepare_compaction(&references, settings) else {
            return Ok(());
        };
        prop_assert!(preparation.tokens_before < u64::MAX, "tokens_before is not finite");
        let projection = build_session_projection(&references, LeafSelector::Last);
        let kept_index = projection.entries.iter().position(|entry| {
            entry.source.id() == Some(preparation.first_kept_entry_id.as_str())
        }).expect("first kept id is in projection");

        // No kept entry is itself a tool result entry, and every kept result has
        // its call either kept before it or included in the split-turn prefix.
        let kept_messages: Vec<Value> = projection.entries[kept_index..]
            .iter()
            .flat_map(context_message_value)
            .filter(|message| message.get("role").and_then(Value::as_str) != Some("system"))
            .collect();
        let kept_calls = tool_calls(&kept_messages);
        let prefix_calls = tool_calls(&preparation.turn_prefix_messages.iter().map(message_json).collect::<Vec<_>>());
        for message in &kept_messages {
            if message.get("role").and_then(Value::as_str) == Some("toolResult") {
                let id = message.get("toolCallId").and_then(Value::as_str).unwrap_or("");
                prop_assert!(
                    kept_calls.contains(id) || prefix_calls.contains(id),
                    "kept tool result {id} has neither a kept nor turn-prefix call"
                );
            }
        }

        // Summarized, split-turn-prefix, and verbatim-kept messages partition the
        // projected conversation messages in order exactly once. Compaction
        // checkpoint entries and system messages are outside that partition.
        let history_end = if preparation.is_split_turn {
            let first_prefix = preparation.turn_prefix_messages.first().map(message_json);
            projection.entries[..kept_index]
                .iter()
                .position(|entry| context_message_value(entry).first() == first_prefix.as_ref())
                .unwrap_or(0)
        } else {
            kept_index
        };
        let mut expected = Vec::new();
        for entry in &projection.entries[..history_end] {
            if entry.source.entry_type() != Some("compaction") {
                expected.extend(context_message_value(entry).into_iter().filter(|m| m.get("role").and_then(Value::as_str) != Some("system")));
            }
        }
        prop_assert_eq!(
            preparation.messages_to_summarize.iter().map(message_json).collect::<Vec<_>>(),
            expected,
            "summarized messages are not the pre-cut projected context"
        );
        let concatenated: Vec<Value> = preparation.messages_to_summarize.iter().map(message_json)
            .chain(preparation.turn_prefix_messages.iter().map(message_json))
            .chain(kept_messages.iter().cloned())
            .collect();
        let projected: Vec<Value> = projection.entries.iter()
            .filter(|entry| entry.source.entry_type() != Some("compaction"))
            .flat_map(context_message_value)
            .filter(|message| message.get("role").and_then(Value::as_str) != Some("system"))
            .collect();
        prop_assert_eq!(concatenated.len(), projected.len(), "partition count differs");
        prop_assert_eq!(concatenated, projected, "partition order differs");

        // Appending the compaction checkpoint makes an immediate re-preparation empty.
        if !entries.is_empty() {
            let mut compacted = entries.clone();
            compacted.push(compaction_checkpoint(entries.len(), &preparation.first_kept_entry_id));
            let compacted_refs = refs(&compacted);
            prop_assert!(prepare_compaction(&compacted_refs, settings).is_none(), "compaction is not idempotent");
        }
    }
}

impl GeneratedEntry {
    fn matches_visible_append(&self) -> bool {
        !matches!(
            self,
            Self::Metadata | Self::ContextEdit | Self::CompactionSummary(_)
        )
    }
}
