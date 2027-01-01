// Ported from earendil-works/pi packages/coding-agent/src/core/messages.ts (MIT).
//! Typed views over `AgentMessage::Other` for the four session message
//! roles of pi's `core/messages.ts`.

#![allow(
    clippy::derive_partial_eq_without_eq,
    reason = "serde_json::Value and f64 fields cannot implement Eq"
)]

use ovo_agent::{AgentMessage, CustomMessage};
use ovo_ai::json::{self, JsonError};
use ovo_ai::types::content::TextOrBlocksWithImages;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Message for bash executions via the `!` command (role `bashExecution`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BashExecutionMessage {
    /// The command line.
    pub command: String,
    /// Captured output.
    pub output: String,
    /// Process exit code; absent when the process never exited.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i64>,
    /// Whether the user cancelled the run.
    pub cancelled: bool,
    /// Whether the output was truncated.
    pub truncated: bool,
    /// Where the full output was saved.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full_output_path: Option<String>,
    /// Why the full output could not be saved.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full_output_error: Option<String>,
    /// Unix timestamp in milliseconds.
    pub timestamp: i64,
    /// Excluded from LLM context (`!!` prefix).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exclude_from_context: Option<bool>,
}

/// Extension-injected message (role `custom`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CustomRoleMessage {
    /// Extension-defined type discriminator.
    pub custom_type: String,
    /// The message content.
    pub content: TextOrBlocksWithImages,
    /// Whether the TUI renders the message.
    pub display: bool,
    /// Extension-specific metadata (not sent to the model).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
    /// Unix timestamp in milliseconds.
    pub timestamp: i64,
}

/// Summary of a branch the conversation returned from (role `branchSummary`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BranchSummaryMessage {
    /// The summary text.
    pub summary: String,
    /// The abandoned leaf entry id, or `null` for the root.
    pub from_id: Option<String>,
    /// Unix timestamp in milliseconds.
    pub timestamp: i64,
}

/// Summary replacing compacted history (role `compactionSummary`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompactionSummaryMessage {
    /// The summary text.
    pub summary: String,
    /// Context tokens before compaction.
    pub tokens_before: f64,
    /// Unix timestamp in milliseconds.
    pub timestamp: i64,
}

/// One of the four session message roles.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum SessionMessage {
    /// A bash execution.
    BashExecution(BashExecutionMessage),
    /// An extension-injected custom message.
    Custom(CustomRoleMessage),
    /// A branch summary.
    BranchSummary(BranchSummaryMessage),
    /// A compaction summary.
    CompactionSummary(CompactionSummaryMessage),
}

/// Why a session message failed to parse or serialize.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SessionMessageError {
    /// JSON conversion failed.
    #[error("session message conversion failed")]
    Serialize(#[source] JsonError),
    /// The produced object is not a valid custom message.
    #[error("session message has no valid custom role")]
    Role,
}

impl SessionMessage {
    /// Parse a custom-role agent message into its session type. `None` when
    /// the role is not one of the four; `Err` when it is but the fields are
    /// malformed.
    ///
    /// # Errors
    /// Returns [`SessionMessageError`] when fields of a matching role are malformed.
    pub fn from_agent_message(message: &AgentMessage) -> Option<Result<Self, SessionMessageError>> {
        let AgentMessage::Other(custom) = message else {
            return None;
        };
        let role = custom.role();
        if !matches!(
            role,
            "bashExecution" | "custom" | "branchSummary" | "compactionSummary"
        ) {
            return None;
        }
        Some(match role {
            "bashExecution" => parse_typed::<BashExecutionMessage>(custom).map(Self::BashExecution),
            "custom" => parse_typed::<CustomRoleMessage>(custom).map(Self::Custom),
            "branchSummary" => parse_typed::<BranchSummaryMessage>(custom).map(Self::BranchSummary),
            _ => parse_typed::<CompactionSummaryMessage>(custom).map(Self::CompactionSummary),
        })
    }

    /// The wire role.
    #[must_use]
    pub const fn role(&self) -> &'static str {
        match self {
            Self::BashExecution(_) => "bashExecution",
            Self::Custom(_) => "custom",
            Self::BranchSummary(_) => "branchSummary",
            Self::CompactionSummary(_) => "compactionSummary",
        }
    }

    /// Convert to the raw custom agent message: `role` first, then the
    /// fields in upstream declaration order.
    ///
    /// # Errors
    /// Returns [`SessionMessageError`] when serialization fails.
    pub fn to_agent_message(&self) -> Result<AgentMessage, SessionMessageError> {
        let value = match self {
            Self::BashExecution(message) => round_trip(message)?,
            Self::Custom(message) => round_trip(message)?,
            Self::BranchSummary(message) => round_trip(message)?,
            Self::CompactionSummary(message) => round_trip(message)?,
        };
        let Value::Object(fields) = value else {
            return Err(SessionMessageError::Role);
        };
        let mut map = Map::with_capacity(fields.len() + 1);
        map.insert("role".to_owned(), Value::String(self.role().to_owned()));
        map.extend(fields);
        let custom = CustomMessage::new(map).map_err(|_| SessionMessageError::Role)?;
        Ok(AgentMessage::Other(custom))
    }
}

fn round_trip<T: Serialize>(message: &T) -> Result<Value, SessionMessageError> {
    let text = json::to_string_exact(message).map_err(SessionMessageError::Serialize)?;
    json::from_str(&text).map_err(SessionMessageError::Serialize)
}

fn parse_typed<T: serde::de::DeserializeOwned>(
    custom: &CustomMessage,
) -> Result<T, SessionMessageError> {
    let text = json::to_string_exact(custom.as_map()).map_err(SessionMessageError::Serialize)?;
    json::from_str(&text).map_err(SessionMessageError::Serialize)
}
