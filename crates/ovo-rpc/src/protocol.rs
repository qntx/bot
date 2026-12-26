//! The pi RPC query and response shapes.

use std::collections::HashMap;
use std::path::PathBuf;

use ovo_agent::{AgentMessage, QueueMode};
use ovo_ai::json;
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use ovo_harness::resources::slash::{SlashCommandInfo, assemble_rpc_commands};
use ovo_harness::{AgentSession, ForkMessage, SessionStats, WriteError};
use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

// Deserialize the command as a map so extra keys stay opaque even when
// another workspace crate enables serde_json's raw_value feature.
#[derive(Deserialize)]
#[serde(untagged)]
enum RpcEnvelope {
    Object(HashMap<String, Field>),
    Invalid(IgnoredAny),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Field {
    Text(String),
    Other(IgnoredAny),
}

#[non_exhaustive]
enum RpcCommand<'a> {
    State,
    Messages,
    SessionStats,
    ForkMessages,
    Commands,
    LastAssistantText,
    Entries { since: Option<&'a str> },
    Tree,
}

#[derive(Debug, thiserror::Error)]
enum QueryError {
    #[error("Unknown command: {0}")]
    Unknown(String),
    #[error("Invalid command: {0}")]
    Invalid(String),
    #[error("Entry not found: {0}")]
    Missing(String),
    #[error(transparent)]
    Read(#[from] WriteError),
    #[error(transparent)]
    Encode(#[from] json::JsonError),
    #[error("Invalid session tree")]
    InvalidTree,
}

impl<'a> RpcCommand<'a> {
    fn parse(name: &str, since: Option<&'a Field>) -> Result<Self, QueryError> {
        Ok(match name {
            "get_state" => Self::State,
            "get_messages" => Self::Messages,
            "get_session_stats" => Self::SessionStats,
            "get_fork_messages" => Self::ForkMessages,
            "get_commands" => Self::Commands,
            "get_last_assistant_text" => Self::LastAssistantText,
            "get_entries" => Self::Entries {
                since: match since {
                    Some(Field::Text(id)) => Some(id),
                    Some(Field::Other(_)) => return Err(QueryError::Invalid(name.to_owned())),
                    None => None,
                },
            },
            "get_tree" => Self::Tree,
            _ => return Err(QueryError::Unknown(name.to_owned())),
        })
    }

    async fn read(self, session: &AgentSession) -> Result<EncodedData, QueryError> {
        let data = match self {
            Self::State => RpcData::State(Box::new(RpcSessionState::read(session).await?)),
            Self::Messages => RpcData::Messages {
                messages: session.messages(),
            },
            Self::SessionStats => RpcData::SessionStats(session.session_stats().await?),
            Self::ForkMessages => RpcData::ForkMessages {
                messages: session.user_messages_for_forking().await?,
            },
            Self::Commands => {
                let resources = session.resources();
                let commands = assemble_rpc_commands(&[], &resources.templates, &resources.skills)
                    .iter()
                    .map(SlashCommandInfo::to_json)
                    .collect();
                RpcData::Commands { commands }
            }
            Self::LastAssistantText => RpcData::LastAssistantText {
                text: session.last_assistant_text(),
            },
            Self::Entries { since } => read_entries(session, since.map(str::to_owned)).await?,
            Self::Tree => return read_tree(session).await,
        };
        Ok(EncodedData(json::to_string(&data)?))
    }
}

async fn read_entries(
    session: &AgentSession,
    since: Option<String>,
) -> Result<RpcData, QueryError> {
    session
        .read_session(move |manager| {
            let current = manager.session();
            let mut entries = current.entries();
            if let Some(id) = since
                && !entries.any(|entry| entry.id() == Some(&id))
            {
                return Err(QueryError::Missing(id));
            }
            Ok(RpcData::Entries {
                entries: entries.map(|entry| entry.as_map().clone()).collect(),
                leaf_id: current.leaf_id().map(str::to_owned),
            })
        })
        .await?
}

struct RpcTreeNode<'a> {
    entry: &'a Map<String, Value>,
    children: &'a [usize],
    label: Option<&'a str>,
    label_timestamp: Option<&'a str>,
}

async fn read_tree(session: &AgentSession) -> Result<EncodedData, QueryError> {
    session
        .read_session(|manager| {
            let current = manager.session();
            let tree = current.tree();
            let mut data = String::from(r#"{"tree":"#);
            encode_tree(&mut data, tree.roots(), |index| {
                tree.node(index).map(|node| RpcTreeNode {
                    entry: node.entry.as_map(),
                    children: &node.children,
                    label: node.label,
                    label_timestamp: node.label_timestamp,
                })
            })?;
            data.push_str(r#","leafId":"#);
            data.push_str(&json::to_string(&current.leaf_id())?);
            data.push('}');
            Ok(EncodedData(data))
        })
        .await?
}

// Keep the nesting on a heap stack through encoding and drop. A recursive
// serde value would overflow on a long, unbranched session.
fn encode_tree<'a>(
    out: &mut String,
    roots: &'a [usize],
    node_at: impl Fn(usize) -> Option<RpcTreeNode<'a>>,
) -> Result<(), QueryError> {
    out.push('[');
    let mut stack = vec![roots.iter().enumerate()];
    while let Some(siblings) = stack.last_mut() {
        let Some((position, &index)) = siblings.next() else {
            stack.pop();
            out.push(']');
            if !stack.is_empty() {
                out.push('}');
            }
            continue;
        };
        if position != 0 {
            out.push(',');
        }
        let node = node_at(index).ok_or(QueryError::InvalidTree)?;
        out.push_str(r#"{"entry":"#);
        out.push_str(&json::to_string(node.entry)?);
        if let Some(label) = node.label {
            out.push_str(r#","label":"#);
            out.push_str(&json::to_string(label)?);
        }
        if let Some(timestamp) = node.label_timestamp {
            out.push_str(r#","labelTimestamp":"#);
            out.push_str(&json::to_string(timestamp)?);
        }
        out.push_str(r#","children":["#);
        stack.push(node.children.iter().enumerate());
    }
    Ok(())
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct RpcSessionState {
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
    async fn read(session: &AgentSession) -> Result<Self, WriteError> {
        let session_name = session.session_name().await?;
        Ok(Self {
            model: session.model().map(|mut model| {
                model.headers = None;
                model.extra.clear();
                model
            }),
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
        })
    }
}

#[derive(Serialize)]
#[serde(untagged, rename_all_fields = "camelCase")]
#[non_exhaustive]
enum RpcData {
    State(Box<RpcSessionState>),
    Messages {
        messages: Vec<AgentMessage>,
    },
    SessionStats(SessionStats),
    ForkMessages {
        messages: Vec<ForkMessage>,
    },
    Commands {
        commands: Vec<Map<String, Value>>,
    },
    LastAssistantText {
        text: Option<String>,
    },
    Entries {
        entries: Vec<Map<String, Value>>,
        leaf_id: Option<String>,
    },
}

struct EncodedData(String);

struct RpcResponse<'a> {
    id: Option<&'a str>,
    command: &'a str,
    result: Result<EncodedData, String>,
}

pub(crate) async fn dispatch(
    session: &AgentSession,
    line: &str,
) -> Result<Option<String>, json::JsonError> {
    let envelope = json::from_str(line);
    let response = match &envelope {
        Ok(value) => RpcResponse::query(session, value).await,
        Err(error) => Some(RpcResponse::parse_error(error)),
    };
    response.map(RpcResponse::encode).transpose()
}

impl<'a> RpcResponse<'a> {
    fn parse_error(detail: impl std::fmt::Display) -> Self {
        Self {
            id: None,
            command: "parse",
            result: Err(format!("Failed to parse command: {detail}")),
        }
    }

    async fn query(session: &AgentSession, envelope: &'a RpcEnvelope) -> Option<Self> {
        let invalid = || Some(Self::parse_error("Invalid command envelope"));
        let RpcEnvelope::Object(fields) = envelope else {
            return invalid();
        };
        let Some(Field::Text(command)) = fields.get("type") else {
            return invalid();
        };
        let id = match fields.get("id") {
            Some(Field::Text(id)) => Some(id.as_str()),
            Some(Field::Other(_)) => return invalid(),
            None => None,
        };
        if command == "extension_ui_response" {
            return None;
        }
        let result = match RpcCommand::parse(command, fields.get("since")) {
            Ok(query) => query.read(session).await,
            Err(error) => Err(error),
        };
        Some(Self {
            id,
            command,
            result: result.map_err(|e| e.to_string()),
        })
    }

    fn encode(self) -> Result<String, json::JsonError> {
        let mut line = String::from(r#"{"type":"response","command":"#);
        line.push_str(&json::to_string(self.command)?);
        if let Some(id) = self.id {
            line.push_str(r#","id":"#);
            line.push_str(&json::to_string(id)?);
        }
        match self.result {
            Ok(data) => {
                line.push_str(r#","success":true,"data":"#);
                line.push_str(&data.0);
            }
            Err(error) => {
                line.push_str(r#","success":false,"error":"#);
                line.push_str(&json::to_string(&error)?);
            }
        }
        line.push_str("}\n");
        Ok(line)
    }
}
