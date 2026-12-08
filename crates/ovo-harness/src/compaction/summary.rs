//! Shared summary serialization, prompts, file tracking, and usage combination.

use ovo_ai::json;
use ovo_ai::text::{content_text_blocks, js_len};
use ovo_ai::types::content::AssistantContentBlock;
use ovo_ai::types::message::{AssistantMessage, Message};
use ovo_ai::types::usage::Usage;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// File-operation sets in insertion order (`Set<string>` in `utils.ts`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FileOperations {
    /// Files passed to `read`.
    pub read: Vec<String>,
    /// Files passed to `write`.
    pub written: Vec<String>,
    /// Files passed to `edit`.
    pub edited: Vec<String>,
}

fn add_unique(values: &mut Vec<String>, path: &str) {
    if !values.iter().any(|existing| existing == path) {
        values.push(path.to_owned());
    }
}

fn add_file_op(tool_name: &str, args: Option<&Map<String, Value>>, file_ops: &mut FileOperations) {
    let Some(path) = args
        .and_then(|arguments| arguments.get("path"))
        .and_then(Value::as_str)
        .filter(|path| !path.is_empty())
    else {
        return;
    };
    match tool_name {
        "read" => add_unique(&mut file_ops.read, path),
        "write" => add_unique(&mut file_ops.written, path),
        "edit" => add_unique(&mut file_ops.edited, path),
        _ => {}
    }
}

fn extract_nested_call_file_ops(message: &Map<String, Value>, file_ops: &mut FileOperations) {
    let Some(calls) = message
        .get("nestedCalls")
        .and_then(|nested| nested.get("calls"))
        .and_then(Value::as_array)
    else {
        return;
    };
    for object in calls.iter().filter_map(Value::as_object) {
        if let Some(name) = object.get("name").and_then(Value::as_str) {
            add_file_op(
                name,
                object.get("arguments").and_then(Value::as_object),
                file_ops,
            );
        }
    }
}

fn extract_assistant_file_ops(message: &Map<String, Value>, file_ops: &mut FileOperations) {
    let Some(blocks) = message.get("content").and_then(Value::as_array) else {
        return;
    };
    for object in blocks.iter().filter_map(Value::as_object) {
        if object.get("type").and_then(Value::as_str) != Some("toolCall") {
            continue;
        }
        if let Some(name) = object.get("name").and_then(Value::as_str) {
            add_file_op(
                name,
                object.get("arguments").and_then(Value::as_object),
                file_ops,
            );
        }
    }
}

/// `extractFileOpsFromMessage`: collect read/write/edit paths from assistant
/// tool calls and the nested calls recorded on a tool result, duck-typed on
/// the raw message object.
pub fn extract_file_ops_from_message(message: &Map<String, Value>, file_ops: &mut FileOperations) {
    match message.get("role").and_then(Value::as_str) {
        Some("toolResult") => extract_nested_call_file_ops(message, file_ops),
        Some("assistant") => extract_assistant_file_ops(message, file_ops),
        _ => {}
    }
}

fn utf16_compare(first: &str, second: &str) -> std::cmp::Ordering {
    first.encode_utf16().cmp(second.encode_utf16())
}

/// `computeFileLists`: modified is written∪edited; read-only excludes every
/// modified path. Both lists sort in JavaScript's UTF-16 code-unit order.
#[must_use]
pub fn compute_file_lists(file_ops: &FileOperations) -> (Vec<String>, Vec<String>) {
    let mut modified = Vec::new();
    for path in file_ops.edited.iter().chain(&file_ops.written) {
        add_unique(&mut modified, path);
    }
    let mut read_only: Vec<String> = file_ops
        .read
        .iter()
        .filter(|path| !modified.iter().any(|modified_path| modified_path == *path))
        .cloned()
        .collect();
    read_only.sort_by(|first, second| utf16_compare(first, second));
    modified.sort_by(|first, second| utf16_compare(first, second));
    (read_only, modified)
}

/// `formatFileOperations`: XML sections appended to a summary.
#[must_use]
pub fn format_file_operations(read_files: &[String], modified_files: &[String]) -> String {
    let mut sections = Vec::new();
    if !read_files.is_empty() {
        sections.push(format!(
            "<read-files>\n{}\n</read-files>",
            read_files.join("\n")
        ));
    }
    if !modified_files.is_empty() {
        sections.push(format!(
            "<modified-files>\n{}\n</modified-files>",
            modified_files.join("\n")
        ));
    }
    if sections.is_empty() {
        String::new()
    } else {
        format!("\n\n{}", sections.join("\n\n"))
    }
}

const TOOL_RESULT_MAX_CHARS: isize = 2000;

fn truncate_for_summary(text: &str, max_chars: isize) -> String {
    if js_len(text).cast_signed() <= max_chars {
        return text.to_owned();
    }
    let truncated_chars = js_len(text).saturating_sub(max_chars.max(0).cast_unsigned());
    format!(
        "{}\n\n[... {truncated_chars} more characters truncated]",
        ovo_tools::slice_head_units(text, max_chars)
    )
}

fn message_user_text(content: &ovo_ai::types::content::TextOrBlocksWithImages) -> String {
    match content {
        ovo_ai::types::content::TextOrBlocksWithImages::Text(text) => text.clone(),
        ovo_ai::types::content::TextOrBlocksWithImages::Blocks(blocks) => {
            content_text_blocks(blocks, "")
        }
        _ => String::new(),
    }
}

fn serialize_tool_call(call: &ovo_ai::types::content::ToolCall) -> String {
    let args = call
        .arguments
        .iter()
        .map(|(key, value)| {
            let encoded = json::to_string(value).unwrap_or_else(|_| "null".to_owned());
            format!("{key}={encoded}")
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("{}({args})", call.name)
}

/// `serializeConversation`: render LLM messages as checkpoint input text.
/// Thinking is deliberately omitted; visible text, calls, and results record
/// what happened.
#[must_use]
pub fn serialize_conversation(messages: &[Message]) -> String {
    let mut parts = Vec::new();
    for message in messages {
        match message {
            Message::User(user) => {
                let content = message_user_text(&user.content);
                if !content.is_empty() {
                    parts.push(format!("[User]: {content}"));
                }
            }
            Message::Assistant(assistant) => {
                let tool_calls = assistant
                    .content
                    .iter()
                    .filter_map(|block| match block {
                        AssistantContentBlock::ToolCall(call) => Some(serialize_tool_call(call)),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                if assistant
                    .content
                    .iter()
                    .any(|block| matches!(block, AssistantContentBlock::Text(_)))
                {
                    parts.push(format!(
                        "[Assistant]: {}",
                        content_text_blocks(&assistant.content, "\n")
                    ));
                }
                if !tool_calls.is_empty() {
                    parts.push(format!("[Assistant tool calls]: {}", tool_calls.join("; ")));
                }
            }
            Message::ToolResult(result) => {
                let content = result
                    .content
                    .iter()
                    .filter_map(|block| match block {
                        ovo_ai::types::content::UserContentBlock::Text(text) => {
                            Some(text.text.as_str())
                        }
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("");
                if !content.is_empty() {
                    parts.push(format!(
                        "[Tool result]: {}",
                        truncate_for_summary(&content, TOOL_RESULT_MAX_CHARS)
                    ));
                }
            }
            Message::System(_) | _ => {}
        }
    }
    parts.join("\n\n")
}

/// System prompt of every summarization request (`utils.ts`).
pub(crate) const SUMMARIZATION_SYSTEM_PROMPT: &str = "You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.\n\nDo NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary.";

pub(crate) const SUMMARIZATION_PROMPT: &str = "The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or \"(none)\" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or \"(none)\" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages.";

pub(crate) const UPDATE_SUMMARIZATION_PROMPT: &str = "The messages above are NEW conversation messages to incorporate into the existing summary provided in <previous-summary> tags.

Update the existing structured summary with new information. RULES:
- PRESERVE all existing information from the previous summary
- ADD new progress, decisions, and context from the new messages
- UPDATE the Progress section: move items from \"In Progress\" to \"Done\" when completed
- UPDATE \"Next Steps\" based on what was accomplished
- PRESERVE exact file paths, function names, and error messages
- If something is no longer relevant, you may remove it

Use this EXACT format:

## Goal
[Preserve existing goals, add new ones if the task expanded]

## Constraints & Preferences
- [Preserve existing, add new ones discovered]

## Progress
### Done
- [x] [Include previously done items AND newly completed items]

### In Progress
- [ ] [Current work - update based on progress]

### Blocked
- [Current blockers - remove if resolved]

## Key Decisions
- **[Decision]**: [Brief rationale] (preserve all previous, add new)

## Next Steps
1. [Update based on current state]

## Critical Context
- [Preserve important context, add new if needed]

Keep each section concise. Preserve exact file paths, function names, and error messages.";

pub(crate) const TURN_PREFIX_SUMMARIZATION_PROMPT: &str = "The messages above are earlier context from an ongoing conversation. Later messages are stored separately and do not need to be reconstructed.

Create a concise checkpoint of the user's request and the progress shown above. This checkpoint will be placed before the later messages so the conversation can continue with the necessary context.

## Original Request
[What did the user ask for?]

## Progress So Far
- [Key decisions and work completed in these messages]

## Context Needed to Continue
- [Information from these messages needed to understand the later work]

Only summarize information explicitly present above. Do not infer or recreate later messages.";

pub(crate) const BRANCH_SUMMARY_PREAMBLE: &str =
    "The user explored a different conversation branch before returning here.
Summary of that exploration:

";

pub(crate) const BRANCH_SUMMARY_PROMPT: &str =
    "Create a structured summary of this conversation branch for context when returning later.

Use this EXACT format:

## Goal
[What was the user trying to accomplish in this branch?]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned]
- [Or \"(none)\" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Work that was started but not finished]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [What should happen next to continue this work]

Keep each section concise. Preserve exact file paths, function names, and error messages.";

pub(crate) fn history_prompt(
    conversation_text: &str,
    previous_summary: Option<&str>,
    custom_instructions: Option<&str>,
) -> String {
    let mut base = if previous_summary.is_some() {
        UPDATE_SUMMARIZATION_PROMPT.to_owned()
    } else {
        SUMMARIZATION_PROMPT.to_owned()
    };
    if let Some(custom) = custom_instructions {
        base = format!("{base}\n\nAdditional focus: {custom}");
    }
    let mut prompt = format!("<conversation>\n{conversation_text}\n</conversation>\n\n");
    if let Some(previous) = previous_summary {
        use std::fmt::Write as _;
        let _never = write!(
            prompt,
            "<previous-summary>\n{previous}\n</previous-summary>\n\n"
        );
    }
    prompt.push_str(&base);
    prompt
}

pub(crate) fn turn_prefix_prompt(
    conversation_text: &str,
    custom_instructions: Option<&str>,
) -> String {
    let mut prompt = format!(
        "# Conversation\n{conversation_text}\n\n# Instructions\n{TURN_PREFIX_SUMMARIZATION_PROMPT}"
    );
    if let Some(custom) = custom_instructions {
        prompt = format!("{prompt}\n\nAdditional focus: {custom}");
    }
    prompt
}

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

/// `getSummarizationFailure`: unsafe summarization responses as upstream's
/// exact error text; `None` for a usable response (including an aborted one,
/// which the caller's cancellation check handles).
#[must_use]
pub fn summarization_failure(response: &AssistantMessage, label: &str) -> Option<String> {
    match response.stop_reason {
        ovo_ai::types::content::StopReason::Error => Some(format!(
            "{label} failed: {}",
            response
                .error_message
                .as_deref()
                .filter(|message| !message.is_empty())
                .unwrap_or("Unknown error")
        )),
        ovo_ai::types::content::StopReason::Length => Some(format!(
            "{label} failed: generation hit the token cap and the summary is incomplete"
        )),
        _ => None,
    }
}

/// `combineUsage`: sum two usage records, keeping optional token splits when
/// either side reports them. Provider-reported cost remains provider-reported
/// only when both sides are.
#[must_use]
pub fn combine_usage(first: &Usage, second: &Usage) -> Usage {
    Usage {
        input: first.input + second.input,
        output: first.output + second.output,
        cache_read: first.cache_read + second.cache_read,
        cache_write: first.cache_write + second.cache_write,
        total_tokens: first.total_tokens + second.total_tokens,
        cost: ovo_ai::types::usage::UsageCost {
            input: first.cost.input + second.cost.input,
            output: first.cost.output + second.cost.output,
            cache_read: first.cost.cache_read + second.cost.cache_read,
            cache_write: first.cost.cache_write + second.cost.cache_write,
            total: first.cost.total + second.cost.total,
            total_from_provider: Some(
                first.cost.total_from_provider == Some(true)
                    && second.cost.total_from_provider == Some(true),
            ),
        },
        cache_write1h: if first.cache_write1h.is_some() || second.cache_write1h.is_some() {
            Some(first.cache_write1h.unwrap_or(0) + second.cache_write1h.unwrap_or(0))
        } else {
            None
        },
        reasoning: if first.reasoning.is_some() || second.reasoning.is_some() {
            Some(first.reasoning.unwrap_or(0) + second.reasoning.unwrap_or(0))
        } else {
            None
        },
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::panic,
        clippy::needless_pass_by_value,
        reason = "unit tests use fixed inputs"
    )]
    use ovo_ai::types::usage::{Usage, UsageCost};
    use serde_json::json;

    use super::*;

    fn message(value: Value) -> Message {
        let text = json::to_string(&value).expect("serialize");
        json::from_str(&text).expect("message")
    }

    fn usage(input: u64, output: u64, provider_total: Option<bool>) -> Usage {
        Usage {
            input,
            output,
            cache_read: input + 1,
            cache_write: output + 1,
            total_tokens: input + output + 2,
            cost: UsageCost {
                input: input as f64,
                output: output as f64,
                cache_read: 0.25,
                cache_write: 0.5,
                total: input as f64 + output as f64 + 0.75,
                total_from_provider: provider_total,
            },
            cache_write1h: None,
            reasoning: None,
        }
    }

    #[test]
    fn serialize_conversation_truncates_only_long_tool_results() {
        // Ports compaction-serialization.test.ts L7-L55.
        let long = "x".repeat(5_000);
        let truncated = serialize_conversation(&[message(json!({
            "role":"toolResult","toolCallId":"tc1","toolName":"read",
            "content":[{"type":"text","text":long}],"isError":false,"timestamp":1
        }))]);
        assert!(truncated.contains("[Tool result]:"));
        assert!(truncated.contains("[... 3000 more characters truncated]"));
        assert!(truncated.contains(&"x".repeat(2_000)));
        assert!(!truncated.contains(&"x".repeat(3_000)));

        let short = "x".repeat(1_500);
        let untruncated = serialize_conversation(&[message(json!({
            "role":"toolResult","toolCallId":"tc1","toolName":"read",
            "content":[{"type":"text","text":short}],"isError":false,"timestamp":1
        }))]);
        assert_eq!(untruncated, format!("[Tool result]: {short}"));
    }

    #[test]
    fn serialize_conversation_keeps_long_user_assistant_and_omits_thinking() {
        // Ports compaction-serialization.test.ts L57-L108.
        let long = "y".repeat(5_000);
        let rendered = serialize_conversation(&[
            message(json!({"role":"user","content":[{"type":"text","text":long}],"timestamp":1})),
            message(json!({
                "role":"assistant",
                "content":[
                    {"type":"thinking","thinking":"private reasoning","thinkingSignature":"sig"},
                    {"type":"text","text":"visible reply"},
                    {"type":"toolCall","id":"tc1","name":"read","arguments":{"path":"a.ts"}}
                ],
                "api":"anthropic","provider":"anthropic","model":"test",
                "usage":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
                "stopReason":"toolUse","timestamp":1
            })),
        ]);
        assert!(!rendered.contains("private reasoning"));
        assert_eq!(
            rendered,
            format!(
                "[User]: {long}\n\n[Assistant]: visible reply\n\n[Assistant tool calls]: read(path=\"a.ts\")"
            )
        );
    }

    #[test]
    fn nested_calls_contribute_file_operations() {
        // Ports compaction-nested-calls.test.ts L6-L25.
        let mut file_ops = FileOperations::default();
        let raw = json!({
            "role":"toolResult","toolCallId":"codemode-1","toolName":"codemode","content":[],
            "isError":false,"timestamp":0,
            "nestedCalls":{"calls":[
                {"id":"codemode-1/1","name":"read","arguments":{"path":"a.ts"},"status":"ok"},
                {"id":"codemode-1/2","name":"edit","arguments":{"path":"b.ts","edits":[]},"status":"ok"},
                {"id":"codemode-1/3","name":"write","argumentsBytes":40000,"status":"ok"}
            ],"complete":false}
        });
        extract_file_ops_from_message(raw.as_object().expect("object"), &mut file_ops);
        assert_eq!(
            compute_file_lists(&file_ops),
            (vec!["a.ts".to_owned()], vec!["b.ts".to_owned()])
        );
    }

    #[test]
    fn compute_file_lists_uses_utf16_sort_order() {
        // Ports utils.ts computeFileLists L68-L73; the astral character sorts by UTF-16 surrogate units.
        let mut file_ops = FileOperations::default();
        file_ops.read.push("\u{1f600}".to_owned());
        file_ops.read.push("z".to_owned());
        file_ops.read.push("a".to_owned());
        file_ops.edited.push("\u{1f600}".to_owned());
        file_ops.written.push("b".to_owned());
        let (read, modified) = compute_file_lists(&file_ops);
        assert_eq!(read, vec!["a".to_owned(), "z".to_owned()]);
        assert_eq!(modified, vec!["b".to_owned(), "\u{1f600}".to_owned()]);
    }

    #[test]
    fn combine_usage_sums_optional_splits_and_provider_cost_bit() {
        // Ports compaction-summary-reasoning.test.ts L299-L319 and usage-totals.ts L22-L53.
        let mut first = usage(10, 3, Some(true));
        first.cache_write1h = Some(2);
        first.reasoning = Some(1);
        let mut second = usage(20, 4, Some(false));
        second.cache_write1h = Some(3);
        second.reasoning = Some(5);
        let combined = combine_usage(&first, &second);
        assert_eq!(combined.input, 30);
        assert_eq!(combined.output, 7);
        assert_eq!(combined.cache_read, 11 + 21);
        assert_eq!(combined.cache_write, 4 + 5);
        assert_eq!(combined.total_tokens, 15 + 26);
        assert_eq!(combined.cache_write1h, Some(5));
        assert_eq!(combined.reasoning, Some(6));
        assert_eq!(combined.cost.total_from_provider, Some(false));
    }

    #[test]
    fn summarization_failure_exact_error_and_length_text() {
        // Ports compaction.ts getSummarizationFailure L197-L214.
        let mut response = match message(json!({
            "role":"assistant","content":[],"api":"a","provider":"p","model":"m",
            "usage":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
            "stopReason":"error","timestamp":0
        })) {
            Message::Assistant(assistant) => *assistant,
            _ => panic!("assistant"),
        };
        assert_eq!(
            summarization_failure(&response, "Summarization"),
            Some("Summarization failed: Unknown error".to_owned())
        );
        response.error_message = Some("boom".to_owned());
        assert_eq!(
            summarization_failure(&response, "Branch summarization"),
            Some("Branch summarization failed: boom".to_owned())
        );
        response.stop_reason = ovo_ai::types::content::StopReason::Length;
        assert_eq!(
            summarization_failure(&response, "Turn prefix summarization"),
            Some("Turn prefix summarization failed: generation hit the token cap and the summary is incomplete".to_owned())
        );
    }
}
