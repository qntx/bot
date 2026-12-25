//! The initial pi RPC command and response shapes.

use std::path::PathBuf;

use ovo_agent::QueueMode;
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use ovo_harness::AgentSession;
use serde::Serialize;
use serde::ser::SerializeMap as _;
use serde_json::Value;

#[non_exhaustive]
pub(crate) enum RpcCommand<'a> {
    GetState(Option<&'a str>),
    ExtensionUiResponse,
    Unknown { id: Option<&'a str>, name: &'a str },
}

impl<'a> RpcCommand<'a> {
    pub(crate) fn parse(value: &'a Value) -> Result<Self, &'static str> {
        const INVALID: &str = "Invalid command envelope";
        let name = value.get("type").and_then(Value::as_str).ok_or(INVALID)?;
        let id = value
            .get("id")
            .map(|id| id.as_str().ok_or(INVALID))
            .transpose()?;
        Ok(match name {
            "get_state" => Self::GetState(id),
            "extension_ui_response" => Self::ExtensionUiResponse,
            _ => Self::Unknown { id, name },
        })
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RpcSessionState {
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<Model>,
    thinking_level: ModelThinkingLevel,
    is_streaming: bool,
    is_compacting: bool,
    steering_mode: QueueMode,
    follow_up_mode: QueueMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_file: Option<PathBuf>,
    session_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_name: Option<String>,
    auto_compaction_enabled: bool,
    message_count: usize,
    pending_message_count: usize,
}

impl RpcSessionState {
    pub(crate) async fn read(session: &AgentSession) -> Self {
        let session_name = session.session_name().await;
        Self {
            model: session.model(),
            thinking_level: session.thinking_level(),
            is_streaming: session.is_streaming(),
            is_compacting: session.is_compacting(),
            steering_mode: session.steering_mode(),
            follow_up_mode: session.follow_up_mode(),
            session_file: session.session_file(),
            session_id: session.session_id(),
            session_name,
            auto_compaction_enabled: session.auto_compaction_enabled(),
            message_count: session.message_count(),
            pending_message_count: session.pending_message_count(),
        }
    }
}

#[non_exhaustive]
pub(crate) enum RpcResponse<'a> {
    State {
        id: Option<&'a str>,
        data: &'a RpcSessionState,
    },
    Failure {
        id: Option<&'a str>,
        command: &'a str,
        error: String,
    },
}

impl Serialize for RpcResponse<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut record = serializer.serialize_map(None)?;
        record.serialize_entry("type", "response")?;
        let (id, command) = match self {
            Self::State { id, .. } => (id, "get_state"),
            Self::Failure { id, command, .. } => (id, *command),
        };
        if let Some(id) = id {
            record.serialize_entry("id", id)?;
        }
        record.serialize_entry("command", command)?;
        record.serialize_entry("success", &matches!(self, Self::State { .. }))?;
        match self {
            Self::State { data, .. } => record.serialize_entry("data", data)?,
            Self::Failure { error, .. } => record.serialize_entry("error", error)?,
        }
        record.end()
    }
}
