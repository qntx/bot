//! The pi RPC command and response shapes.

use std::collections::HashMap;
use std::path::PathBuf;

use futures::StreamExt as _;
use ovo_agent::{AgentMessage, QueueMode};
use ovo_ai::json;
use ovo_ai::types::content::ImageContent;
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use ovo_harness::resources::expand::ExpansionError;
use ovo_harness::resources::slash::{SlashCommandInfo, assemble_rpc_commands};
use ovo_harness::{AgentSession, BashExecutionOptions, ForkMessage, SessionStats, WriteError};
use ovo_harness::{PromptError, PromptOptions, PromptOutcome, StreamingBehavior};
use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::sync::{mpsc, oneshot, watch};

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
    Images(Vec<Attachment>),
    Flag(bool),
    Other(IgnoredAny),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum Attachment {
    Image(ImageContent),
}

struct Input {
    message: String,
    images: Vec<ImageContent>,
}

impl Input {
    fn parse(fields: &mut HashMap<String, Field>) -> Option<Self> {
        let Field::Text(message) = fields.remove("message")? else {
            return None;
        };
        let images = match fields.remove("images") {
            None => Vec::new(),
            Some(Field::Images(images)) => images
                .into_iter()
                .map(|Attachment::Image(image)| image)
                .collect(),
            Some(_) => return None,
        };
        Some(Self { message, images })
    }
}

enum RpcCommand {
    Prompt(Input, Option<StreamingBehavior>),
    Steer(Input),
    FollowUp(Input),
    ClearQueue,
    Abort,
    SetSteeringMode(QueueMode),
    SetFollowUpMode(QueueMode),
    Bash(String, Option<bool>),
    AbortBash,
    Query(Query),
}

impl RpcCommand {
    fn parse(name: &str, fields: &mut HashMap<String, Field>) -> Result<Self, CommandError> {
        let invalid = || CommandError::Invalid(name.to_owned());
        let queue_mode = |field| {
            let Some(Field::Text(mode)) = field else {
                return Err(invalid());
            };
            QueueMode::deserialize(serde::de::value::StringDeserializer::<
                serde::de::value::Error,
            >::new(mode))
            .map_err(|_| invalid())
        };
        Ok(match name {
            "prompt" => {
                let behavior = match fields.remove("streamingBehavior") {
                    None => None,
                    Some(Field::Text(mode)) if mode == "steer" => Some(StreamingBehavior::Steer),
                    Some(Field::Text(mode)) if mode == "followUp" => {
                        Some(StreamingBehavior::FollowUp)
                    }
                    Some(_) => return Err(invalid()),
                };
                Self::Prompt(Input::parse(fields).ok_or_else(invalid)?, behavior)
            }
            "steer" => Self::Steer(Input::parse(fields).ok_or_else(invalid)?),
            "follow_up" => Self::FollowUp(Input::parse(fields).ok_or_else(invalid)?),
            "clear_queue" => Self::ClearQueue,
            "abort" => Self::Abort,
            "set_steering_mode" => Self::SetSteeringMode(queue_mode(fields.remove("mode"))?),
            "set_follow_up_mode" => Self::SetFollowUpMode(queue_mode(fields.remove("mode"))?),
            "bash" => {
                let Some(Field::Text(command)) = fields.remove("command") else {
                    return Err(invalid());
                };
                let exclude = match fields.remove("excludeFromContext") {
                    None => None,
                    Some(Field::Flag(exclude)) => Some(exclude),
                    Some(_) => return Err(invalid()),
                };
                Self::Bash(command, exclude)
            }
            "abort_bash" => Self::AbortBash,
            _ => Self::Query(Query::parse(name, fields.remove("since"))?),
        })
    }
}

#[derive(Serialize)]
#[serde(rename_all = "lowercase")]
enum QueuedInputDisposition {
    Queued,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "reserved by pi for extension interception")
    )]
    Handled,
}

#[derive(Serialize)]
#[serde(rename_all = "lowercase")]
enum PromptDisposition {
    Started,
    #[serde(untagged)]
    Input(QueuedInputDisposition),
}

#[derive(Serialize)]
struct Disposition<T> {
    disposition: T,
}

fn disposition(value: impl Serialize) -> Result<EncodedData, CommandError> {
    Ok(EncodedData(json::to_string(&Disposition {
        disposition: value,
    })?))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Cleared {
    steering: Vec<String>,
    follow_up: Vec<String>,
}

#[non_exhaustive]
enum Query {
    State,
    Messages,
    SessionStats,
    ForkMessages,
    Commands,
    LastAssistantText,
    Entries { since: Option<String> },
    Tree,
}

#[derive(Debug, thiserror::Error)]
enum CommandError {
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
    #[error(transparent)]
    Prompt(PromptError),
    #[error("Authentication check failed")]
    Auth,
    #[error("Shell execution failed")]
    Shell,
}

impl Query {
    fn parse(name: &str, since: Option<Field>) -> Result<Self, CommandError> {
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
                    Some(_) => return Err(CommandError::Invalid(name.to_owned())),
                    None => None,
                },
            },
            "get_tree" => Self::Tree,
            _ => return Err(CommandError::Unknown(name.to_owned())),
        })
    }

    async fn read(self, session: &AgentSession) -> Result<EncodedData, CommandError> {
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
            Self::Entries { since } => read_entries(session, since).await?,
            Self::Tree => return read_tree(session).await,
        };
        Ok(EncodedData(json::to_string(&data)?))
    }
}

async fn read_entries(
    session: &AgentSession,
    since: Option<String>,
) -> Result<RpcData, CommandError> {
    session
        .read_session(move |manager| {
            let current = manager.session();
            let mut entries = current.entries();
            if let Some(id) = since
                && !entries.any(|entry| entry.id() == Some(&id))
            {
                return Err(CommandError::Missing(id));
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

async fn read_tree(session: &AgentSession) -> Result<EncodedData, CommandError> {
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
) -> Result<(), CommandError> {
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
        let node = node_at(index).ok_or(CommandError::InvalidTree)?;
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
    Bash(#[serde(with = "BashResult")] ovo_tools::UserBashResult),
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

#[derive(Serialize)]
#[serde(remote = "ovo_tools::UserBashResult", rename_all = "camelCase")]
struct BashResult {
    output: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    exit_code: Option<i32>,
    cancelled: bool,
    truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    full_output_path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    full_output_error: Option<String>,
}

struct EncodedData(String);

struct RpcResponse<'a> {
    id: Option<&'a str>,
    command: &'a str,
    result: Result<Option<EncodedData>, String>,
}

pub(crate) enum Output {
    Reply(String),
    Start(String, oneshot::Sender<()>),
    Diagnostic(String),
    Eof,
}

#[derive(Clone)]
pub(crate) struct Replies {
    pub output: mpsc::Sender<Output>,
    pub closing: watch::Receiver<()>,
}

impl Replies {
    async fn expansion(&self, error: Option<ExpansionError>) {
        if let Some(error) = error {
            let message = format!(
                "Extension error ({}): {}",
                error.skill_file.display(),
                error.message
            );
            drop(self.output.send(Output::Diagnostic(message)).await);
        }
    }

    async fn bash(
        &self,
        session: &AgentSession,
        id: Option<&str>,
        command: String,
        exclude: Option<bool>,
    ) -> Result<Option<EncodedData>, CommandError> {
        let mut options = BashExecutionOptions::default();
        options.id = id.map(str::to_owned);
        options.exclude_from_context = exclude;
        let mut closing = self.closing.clone();
        let mut run = std::pin::pin!(session.execute_bash(command, options));
        // A task first polled after EOF must never launch a new process.
        if closing.has_changed().is_err() {
            return Ok(None);
        }
        let result = tokio::select! {
            biased;
            result = &mut run => result,
            _ = closing.changed() => {
                session.abort_bash();
                run.await
            }
        }
        .map_err(|_| CommandError::Shell)?;
        Ok(Some(EncodedData(json::to_string(&RpcData::Bash(result))?)))
    }

    async fn prompt(
        &self,
        session: &AgentSession,
        id: Option<&str>,
        input: Input,
        behavior: Option<StreamingBehavior>,
    ) -> Result<Option<EncodedData>, CommandError> {
        let record = RpcResponse {
            command: "prompt",
            id,
            result: Ok(Some(disposition(PromptDisposition::Started)?)),
        }
        .encode()?;
        let output = self.output.clone();
        let (started, mut accepted) = oneshot::channel();
        let mut options = PromptOptions::default();
        options.images = input.images;
        options.streaming_behavior = behavior;
        options.on_started = Some(Box::pin(async move {
            let (ready, written) = oneshot::channel();
            output
                .send(Output::Start(record, ready))
                .await
                .map_err(|_| PromptError::Cancelled)?;
            written.await.map_err(|_| PromptError::Cancelled)?;
            started.send(()).map_err(|()| PromptError::Cancelled)?;
            Ok(())
        }));
        let result = session.prompt(input.message, options).await;
        let outcome = match result {
            Ok(PromptOutcome::Queued { expansion_error }) => {
                self.expansion(expansion_error).await;
                return disposition(PromptDisposition::Input(QueuedInputDisposition::Queued))
                    .map(Some);
            }
            Ok(PromptOutcome::Started(mut run)) => {
                self.expansion(run.expansion_error.take()).await;
                while run.next().await.is_some() {}
                run.outcome().await
            }
            Err(error) if accepted.try_recv().is_err() => {
                return Err(match error {
                    PromptError::AuthProbe(_) => CommandError::Auth,
                    error => CommandError::Prompt(error),
                });
            }
            Err(error) => Err(error),
        };
        if outcome.is_err() {
            drop(
                self.output
                    .send(Output::Diagnostic("Prompt failed after startup".into()))
                    .await,
            );
        }
        Ok(None)
    }
}

pub(crate) async fn dispatch(
    session: &AgentSession,
    line: &str,
    replies: Replies,
) -> Result<(), json::JsonError> {
    let record = match json::from_str(line) {
        Ok(RpcEnvelope::Object(mut fields)) => {
            let command = fields.remove("type");
            let id = fields.remove("id");
            match (command, id) {
                (Some(Field::Text(name)), None) => {
                    execute(session, &name, None, fields, &replies).await?
                }
                (Some(Field::Text(name)), Some(Field::Text(id))) => {
                    execute(session, &name, Some(&id), fields, &replies).await?
                }
                _ => Some(RpcResponse::parse_error("Invalid command envelope").encode()?),
            }
        }
        Ok(RpcEnvelope::Invalid(_)) => {
            Some(RpcResponse::parse_error("Invalid command envelope").encode()?)
        }
        Err(error) => Some(RpcResponse::parse_error(error).encode()?),
    };
    if let Some(record) = record {
        drop(replies.output.send(Output::Reply(record)).await);
    }
    Ok(())
}

async fn execute(
    session: &AgentSession,
    command: &str,
    id: Option<&str>,
    mut fields: HashMap<String, Field>,
    replies: &Replies,
) -> Result<Option<String>, json::JsonError> {
    if command == "extension_ui_response" {
        return Ok(None);
    }
    let result = match RpcCommand::parse(command, &mut fields) {
        Ok(RpcCommand::Query(query)) => query.read(session).await.map(Some),
        Ok(RpcCommand::Prompt(input, behavior)) => {
            let mut closing = replies.closing.clone();
            tokio::select! {
                biased;
                _ = closing.changed() => return Ok(None),
                result = replies.prompt(session, id, input, behavior) => match result {
                    Ok(None) => return Ok(None),
                    other => other,
                },
            }
        }
        Ok(RpcCommand::Steer(input)) => {
            replies
                .expansion(session.steer(input.message, input.images).await)
                .await;
            disposition(QueuedInputDisposition::Queued).map(Some)
        }
        Ok(RpcCommand::FollowUp(input)) => {
            replies
                .expansion(session.follow_up(input.message, input.images).await)
                .await;
            disposition(QueuedInputDisposition::Queued).map(Some)
        }
        Ok(RpcCommand::ClearQueue) => {
            let queues = session.clear_queue().await;
            Ok(Some(EncodedData(json::to_string(&Cleared {
                steering: queues.steering,
                follow_up: queues.follow_up,
            })?)))
        }
        Ok(RpcCommand::SetSteeringMode(mode)) => {
            session.set_steering_mode(mode);
            Ok(None)
        }
        Ok(RpcCommand::SetFollowUpMode(mode)) => {
            session.set_follow_up_mode(mode);
            Ok(None)
        }
        Ok(RpcCommand::Bash(text, exclude)) => match replies.bash(session, id, text, exclude).await
        {
            Ok(None) => return Ok(None),
            result => result,
        },
        Ok(RpcCommand::AbortBash) => {
            session.abort_bash();
            Ok(None)
        }
        Ok(RpcCommand::Abort) => {
            session.abort().await;
            Ok(None)
        }
        Err(error) => Err(error),
    };
    RpcResponse {
        id,
        command,
        result: result.map_err(|e| e.to_string()),
    }
    .encode()
    .map(Some)
}

impl RpcResponse<'_> {
    fn parse_error(detail: impl std::fmt::Display) -> Self {
        Self {
            id: None,
            command: "parse",
            result: Err(format!("Failed to parse command: {detail}")),
        }
    }

    fn encode(self) -> Result<String, json::JsonError> {
        let mut line = String::from(r#"{"type":"response","command":"#);
        line.push_str(&json::to_string(self.command)?);
        if let Some(id) = self.id {
            line.push_str(r#","id":"#);
            line.push_str(&json::to_string(id)?);
        }
        match self.result {
            Ok(None) => line.push_str(r#","success":true"#),
            Ok(Some(data)) => {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intercepted_input_dispositions() {
        let expected = r#"{"disposition":"handled"}"#;
        assert_eq!(
            disposition(QueuedInputDisposition::Handled)
                .expect("queue")
                .0,
            expected
        );
        assert_eq!(
            disposition(PromptDisposition::Input(QueuedInputDisposition::Handled))
                .expect("prompt")
                .0,
            expected
        );
    }
}
