//! Conversion of session messages to model-facing messages (`core/messages.ts`).

#![expect(
    clippy::missing_const_for_fn,
    clippy::format_push_string,
    reason = "small direct ports of upstream string construction"
)]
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

fn text(text: String) -> UserContentBlock {
    UserContentBlock::Text(TextContent {
        text,
        text_signature: None,
    })
}

fn user(content: Vec<UserContentBlock>, timestamp: i64) -> Message {
    Message::User(UserMessage {
        content: TextOrBlocksWithImages::Blocks(content),
        timestamp,
    })
}

/// Convert a bash execution to its exact model-facing text.
#[must_use]
pub fn bash_execution_to_text(message: &ovo_session::BashExecutionMessage) -> String {
    let mut text = format!("Ran `{}`\n", message.command);
    if message.output.is_empty() {
        text.push_str("(no output)");
    } else {
        text.push_str("```\n");
        text.push_str(&message.output);
        text.push_str("\n```");
    }
    if message.cancelled {
        text.push_str("\n\n(command cancelled)");
    } else if let Some(code) = message.exit_code
        && code != 0
    {
        text.push_str(&format!("\n\nCommand exited with code {code}"));
    }
    if message.truncated {
        text.push_str(&format!("\n\n[{}]", bash_truncation_note(message)));
    }
    text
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
