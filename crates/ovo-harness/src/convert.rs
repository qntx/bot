// Ported from earendil-works/pi packages/coding-agent/src/core/messages.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/sdk.ts (MIT).
//! Conversion of session messages to model-facing messages (`core/messages.ts`).

use ovo_agent::AgentMessage;
use ovo_ai::types::content::{TextContent, TextOrBlocksWithImages, UserContentBlock};
use ovo_ai::types::message::{Message, UserMessage};
use ovo_session::SessionMessage;

/// Prefix of a compaction summary user message.
pub const COMPACTION_SUMMARY_PREFIX: &str = "The conversation history before this point was compacted into the following summary:\n\n<summary>\n";
/// Suffix of a compaction summary user message.
pub const COMPACTION_SUMMARY_SUFFIX: &str = "\n</summary>";
/// Prefix of a branch summary user message.
pub const BRANCH_SUMMARY_PREFIX: &str =
    "The following is a summary of a branch that this conversation came back from:\n\n<summary>\n";
/// Suffix of a branch summary user message.
pub const BRANCH_SUMMARY_SUFFIX: &str = "</summary>";

const fn text(text: String) -> UserContentBlock {
    UserContentBlock::Text(TextContent {
        text,
        text_signature: None,
    })
}

const fn user(content: Vec<UserContentBlock>, timestamp: i64) -> Message {
    Message::User(UserMessage {
        content: TextOrBlocksWithImages::Blocks(content),
        timestamp,
    })
}

/// Convert a bash execution to its exact model-facing text.
#[must_use]
pub fn bash_execution_to_text(message: &ovo_session::BashExecutionMessage) -> String {
    let output = if message.output.is_empty() {
        "(no output)".to_owned()
    } else {
        format!("```\n{}\n```", message.output)
    };
    let status = if message.cancelled {
        "\n\n(command cancelled)".to_owned()
    } else if let Some(code) = message.exit_code
        && code != 0
    {
        format!("\n\nCommand exited with code {code}")
    } else {
        String::new()
    };
    let truncation = if message.truncated {
        format!("\n\n[{}]", bash_truncation_note(message))
    } else {
        String::new()
    };
    format!("Ran `{}`\n{output}{status}{truncation}", message.command)
}

/// What a truncated bash execution says about its full output.
#[must_use]
pub fn bash_truncation_note(message: &ovo_session::BashExecutionMessage) -> String {
    if let Some(path) = &message.full_output_path {
        return format!("Output truncated. Full output: {path}");
    }
    if let Some(error) = &message.full_output_error {
        return format!("Output truncated. Could not save the full output: {error}");
    }
    "Output truncated".to_owned()
}

/// Transform agent messages, including pi's coding-agent custom roles, to
/// LLM-compatible messages (`convertToLlm`). Unknown custom roles are omitted.
#[must_use]
pub fn convert_to_llm(messages: &[AgentMessage]) -> Vec<Message> {
    let mut out = Vec::new();
    for message in messages {
        if let Some(llm) = message.to_llm() {
            out.push(llm);
            continue;
        }
        let Some(Ok(session_message)) = SessionMessage::from_agent_message(message) else {
            continue;
        };
        match session_message {
            SessionMessage::BashExecution(bash) => {
                if bash.exclude_from_context.unwrap_or(false) {
                    continue;
                }
                out.push(user(
                    vec![text(bash_execution_to_text(&bash))],
                    bash.timestamp,
                ));
            }
            SessionMessage::Custom(custom) => {
                let content = match custom.content {
                    TextOrBlocksWithImages::Text(text) => vec![self::text(text)],
                    TextOrBlocksWithImages::Blocks(blocks) => blocks,
                    _ => Vec::new(),
                };
                out.push(user(content, custom.timestamp));
            }
            SessionMessage::BranchSummary(summary) => out.push(user(
                vec![text(format!(
                    "{BRANCH_SUMMARY_PREFIX}{}{BRANCH_SUMMARY_SUFFIX}",
                    summary.summary
                ))],
                summary.timestamp,
            )),
            SessionMessage::CompactionSummary(summary) => out.push(user(
                vec![text(format!(
                    "{COMPACTION_SUMMARY_PREFIX}{}{COMPACTION_SUMMARY_SUFFIX}",
                    summary.summary
                ))],
                summary.timestamp,
            )),
            _ => {}
        }
    }
    out
}

fn filter_blocked_image_blocks(blocks: &mut Vec<UserContentBlock>) {
    const PLACEHOLDER: &str = "Image reading is disabled.";
    if !blocks
        .iter()
        .any(|block| matches!(block, UserContentBlock::Image(_)))
    {
        return;
    }
    for block in blocks.iter_mut() {
        if matches!(block, UserContentBlock::Image(_)) {
            *block = UserContentBlock::Text(TextContent {
                text: PLACEHOLDER.to_owned(),
                text_signature: None,
            });
        }
    }
    let mut previous_was_placeholder = false;
    blocks.retain(|block| {
        let is_placeholder = matches!(
            block,
            UserContentBlock::Text(text) if text.text == PLACEHOLDER
        );
        let keep = !(is_placeholder && previous_was_placeholder);
        previous_was_placeholder = is_placeholder;
        keep
    });
}

/// The `images.blockImages` wrapper (sdk.ts L296-L320): image blocks in
/// user and tool-result messages become the `Image reading is disabled.`
/// placeholder, consecutive placeholders deduplicated.
#[must_use]
pub fn filter_blocked_images(mut messages: Vec<Message>) -> Vec<Message> {
    for message in &mut messages {
        match message {
            Message::User(user) => {
                if let TextOrBlocksWithImages::Blocks(blocks) = &mut user.content {
                    filter_blocked_image_blocks(blocks);
                }
            }
            Message::ToolResult(result) => filter_blocked_image_blocks(&mut result.content),
            _ => {}
        }
    }
    messages
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::panic,
        clippy::indexing_slicing,
        reason = "unit tests use fixed inputs"
    )]
    use super::*;

    fn bash() -> ovo_session::BashExecutionMessage {
        ovo_session::BashExecutionMessage {
            command: "printf hi".to_owned(),
            output: "hi".to_owned(),
            exit_code: Some(0),
            cancelled: false,
            truncated: false,
            full_output_path: None,
            full_output_error: None,
            timestamp: 1,
            exclude_from_context: None,
        }
    }

    #[test]
    fn bash_execution_text_formats_output_exit_cancel_and_truncation() {
        assert_eq!(
            bash_execution_to_text(&bash()),
            "Ran `printf hi`\n```\nhi\n```"
        );
        let mut failed = bash();
        failed.exit_code = Some(2);
        assert!(bash_execution_to_text(&failed).ends_with("Command exited with code 2"));
        let mut cancelled = bash();
        cancelled.cancelled = true;
        assert!(bash_execution_to_text(&cancelled).ends_with("(command cancelled)"));
        let mut truncated = bash();
        truncated.truncated = true;
        truncated.full_output_path = Some("/tmp/out".to_owned());
        assert!(
            bash_execution_to_text(&truncated)
                .ends_with("[Output truncated. Full output: /tmp/out]")
        );
        truncated.full_output_path = None;
        truncated.full_output_error = Some("disk full".to_owned());
        assert!(
            bash_execution_to_text(&truncated)
                .ends_with("[Output truncated. Could not save the full output: disk full]")
        );
    }

    #[test]
    fn convert_to_llm_wraps_branch_and_compaction_summaries() {
        for (role, prefix, suffix) in [
            (
                "branchSummary",
                BRANCH_SUMMARY_PREFIX,
                BRANCH_SUMMARY_SUFFIX,
            ),
            (
                "compactionSummary",
                COMPACTION_SUMMARY_PREFIX,
                COMPACTION_SUMMARY_SUFFIX,
            ),
        ] {
            let value = serde_json::json!({
                "role": role,
                "summary": "summary text",
                "timestamp": 7,
                "fromId": null,
                "tokensBefore": 12,
            });
            let message: AgentMessage = serde_json::from_value(value).expect("message");
            let converted = convert_to_llm(&[message]);
            assert_eq!(converted.len(), 1);
            let Message::User(user) = &converted[0] else {
                panic!("user message")
            };
            let TextOrBlocksWithImages::Blocks(blocks) = &user.content else {
                panic!("blocks")
            };
            let UserContentBlock::Text(text) = &blocks[0] else {
                panic!("text")
            };
            assert_eq!(text.text, format!("{prefix}summary text{suffix}"));
        }
    }

    fn text_block(value: &str) -> UserContentBlock {
        UserContentBlock::Text(TextContent {
            text: value.to_owned(),
            text_signature: None,
        })
    }

    fn user_blocks(message: &Message) -> &[UserContentBlock] {
        match message {
            Message::User(user) => match &user.content {
                TextOrBlocksWithImages::Blocks(blocks) => blocks,
                _ => panic!("expected user blocks"),
            },
            Message::ToolResult(result) => &result.content,
            _ => panic!("expected user or toolResult"),
        }
    }

    fn first_text_ptr(message: &Message) -> *const u8 {
        match &user_blocks(message)[0] {
            UserContentBlock::Text(text) => text.text.as_ptr(),
            _ => panic!("expected leading text block"),
        }
    }

    #[test]
    fn filter_blocked_images_replaces_and_deduplicates_without_touching_text_only() {
        use ovo_ai::types::content::ImageContent;
        use ovo_ai::types::message::ToolResultMessage;

        let image = || {
            UserContentBlock::Image(ImageContent {
                data: "AAAA".to_owned(),
                mime_type: "image/png".to_owned(),
            })
        };
        let tool_result = |id: &str, content: Vec<UserContentBlock>| {
            Message::ToolResult(ToolResultMessage {
                tool_call_id: id.to_owned(),
                tool_name: "read".to_owned(),
                content,
                details: None,
                usage: None,
                nested_calls: None,
                is_error: false,
                timestamp: 3,
                duration_ms: None,
            })
        };

        let messages = vec![
            Message::User(UserMessage {
                content: TextOrBlocksWithImages::Text("plain".to_owned()),
                timestamp: 1,
            }),
            Message::User(UserMessage {
                content: TextOrBlocksWithImages::Blocks(vec![text_block("keep")]),
                timestamp: 2,
            }),
            tool_result("t1", vec![text_block("tool text")]),
            Message::User(UserMessage {
                content: TextOrBlocksWithImages::Blocks(vec![
                    text_block("before"),
                    image(),
                    image(),
                    text_block("between"),
                    image(),
                ]),
                timestamp: 4,
            }),
            tool_result(
                "t2",
                vec![
                    image(),
                    text_block("Image reading is disabled."),
                    image(),
                    text_block("after"),
                ],
            ),
        ];

        let keep_ptr = first_text_ptr(&messages[1]);
        let before_ptr = first_text_ptr(&messages[3]);
        let filtered = filter_blocked_images(messages);
        assert_eq!(filtered.len(), 5);

        match &filtered[0] {
            Message::User(u) => {
                assert_eq!(u.content, TextOrBlocksWithImages::Text("plain".to_owned()));
            }
            _ => panic!("user"),
        }
        assert_eq!(user_blocks(&filtered[1]), &[text_block("keep")]);
        assert_eq!(
            first_text_ptr(&filtered[1]),
            keep_ptr,
            "text-only user not cloned"
        );
        assert_eq!(user_blocks(&filtered[2]), &[text_block("tool text")]);
        assert_eq!(
            user_blocks(&filtered[3]),
            &[
                text_block("before"),
                text_block("Image reading is disabled."),
                text_block("between"),
                text_block("Image reading is disabled."),
            ]
        );
        assert_eq!(
            first_text_ptr(&filtered[3]),
            before_ptr,
            "untouched text block in mixed message not cloned"
        );
        assert_eq!(
            user_blocks(&filtered[4]),
            &[
                text_block("Image reading is disabled."),
                text_block("after"),
            ]
        );
    }
}
