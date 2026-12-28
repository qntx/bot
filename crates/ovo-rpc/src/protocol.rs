//! The pi RPC command and response shapes.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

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
    Control(Control),
    SetSteeringMode(QueueMode),
    SetFollowUpMode(QueueMode),
    Bash(String, Option<bool>),
    Compact(Option<String>),
    SetAutoCompaction(bool),
    SetAutoRetry(bool),
    AbortRetry,
    SetModel { provider: String, model_id: String },
    CycleModel,
    SetThinkingLevel(String),
    CycleThinkingLevel,
    Query(Query),
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub(crate) enum Control {
    Abort,
    AbortBash,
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
            "abort" => Self::Control(Control::Abort),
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
            "abort_bash" => Self::Control(Control::AbortBash),
            "compact" => {
                let instructions = match fields.remove("customInstructions") {
                    None => None,
                    Some(Field::Text(instructions)) => Some(instructions),
                    Some(_) => return Err(invalid()),
                };
                Self::Compact(instructions)
            }
            "set_auto_compaction" => Self::SetAutoCompaction(enabled(name, fields)?),
            "set_auto_retry" => Self::SetAutoRetry(enabled(name, fields)?),
            "abort_retry" => Self::AbortRetry,
            "set_model" => {
                let Some(Field::Text(provider)) = fields.remove("provider") else {
                    return Err(invalid());
                };
                let Some(Field::Text(model_id)) = fields.remove("modelId") else {
                    return Err(invalid());
                };
                Self::SetModel { provider, model_id }
            }
            "cycle_model" => Self::CycleModel,
            "set_thinking_level" => {
                let Some(Field::Text(level)) = fields.remove("level") else {
                    return Err(invalid());
                };
                Self::SetThinkingLevel(level)
            }
            "cycle_thinking_level" => Self::CycleThinkingLevel,
            _ => Self::Query(Query::parse(name, fields.remove("since"))?),
        })
    }
}

fn enabled(name: &str, fields: &mut HashMap<String, Field>) -> Result<bool, CommandError> {
    match fields.remove("enabled") {
        Some(Field::Flag(enabled)) => Ok(enabled),
        _ => Err(CommandError::Invalid(name.to_owned())),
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

fn disposition(value: impl Serialize) -> Result<EncodedData, json::JsonError> {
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
    AvailableModels,
    AvailableThinkingLevels,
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
    #[error("{0}")]
    Prompt(String),
    #[error("Command cancelled")]
    Cancelled,
    #[error("Settings worker failed")]
    SettingsWorker,
    #[error("Failed to save queue mode")]
    SaveMode,
    #[error("Shell execution failed")]
    Shell,
    #[error("Model availability lookup failed")]
    Availability,
    #[error("Failed to save setting")]
    SaveSetting,
}

impl From<PromptError> for CommandError {
    fn from(error: PromptError) -> Self {
        // Only fixed, value-free messages can cross the RPC boundary.
        Self::Prompt(match error {
            PromptError::Cancelled | PromptError::AlreadyRunning | PromptError::Compacting => {
                error.to_string()
            }
            PromptError::AuthProbe(_) => "Authentication check failed".into(),
            PromptError::NoAuth { .. } => "No API key configured for the selected provider".into(),
            PromptError::NoModel { .. } => "No model selected".into(),
            PromptError::Settings(_) => "Invalid compaction settings".into(),
            PromptError::Persist(e) => e.to_string(),
            _ => "Agent prompt failed".into(),
        })
    }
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
            "get_available_models" => Self::AvailableModels,
            "get_available_thinking_levels" => Self::AvailableThinkingLevels,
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
            Self::AvailableModels => {
                // `Models::get_available` per query, registry order: a
                // credential change takes effect immediately, unlike
                // upstream's cached `getAvailableSnapshot`.
                let models = session
                    .available_models()
                    .await
                    .map_err(|_| CommandError::Availability)?
                    .iter()
                    .map(public_model)
                    .collect();
                RpcData::AvailableModels { models }
            }
            Self::AvailableThinkingLevels => RpcData::AvailableThinkingLevels {
                levels: session.available_thinking_levels(),
            },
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
    AvailableModels {
        models: Vec<Model>,
    },
    AvailableThinkingLevels {
        levels: Vec<ModelThinkingLevel>,
    },
    Compaction(Box<ovo_harness::compaction::CompactionResult>),
    CycledModel(Box<CycledModelData>),
    CycledThinkingLevel {
        level: ModelThinkingLevel,
    },
}

/// The wire form of a model: no provider headers or custom extras, exactly
/// the normalization `get_state` applies. pi leaks `headers` in
/// `get_available_models` and `set_model` replies; ovo strips them so
/// credential material never crosses the RPC boundary.
/// `cycleModel`'s reply payload.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CycledModelData {
    model: Model,
    thinking_level: ModelThinkingLevel,
    is_scoped: bool,
}

fn public_model(model: &Model) -> Model {
    let mut public = model.clone();
    public.headers = None;
    public.extra.clear();
    public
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
    Start(Option<String>, oneshot::Sender<()>),
    Diagnostic(String),
}

pub(crate) fn start_response(id: Option<&str>, live: bool) -> Result<String, json::JsonError> {
    let result = if live {
        Ok(Some(disposition(PromptDisposition::Started)?))
    } else {
        Err(PromptError::Cancelled.to_string())
    };
    RpcResponse {
        command: "prompt",
        id,
        result,
    }
    .encode()
}

#[derive(Clone)]
pub(crate) struct Replies {
    pub output: mpsc::Sender<Output>,
    pub closing: watch::Receiver<()>,
}

impl Replies {
    async fn expansion(&self, error: ExpansionError) {
        let message = format!(
            "Extension error ({}): skill expansion failed",
            error.skill_file.display()
        );
        drop(self.output.send(Output::Diagnostic(message)).await);
    }

    async fn bash(
        session: &AgentSession,
        id: Option<&str>,
        command: String,
        exclude: Option<bool>,
    ) -> Result<Option<EncodedData>, CommandError> {
        let mut options = BashExecutionOptions::default();
        options.id = id.map(str::to_owned);
        options.exclude_from_context = exclude;
        // The dispatcher cancels all registered shells on disconnect. Keep
        // polling to record the partial result and unregister this shell.
        let result = session
            .execute_bash(command, options)
            .await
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
        let id = id.map(str::to_owned);
        let output = self.output.clone();
        let (submitted, mut transferred) = oneshot::channel();
        let diagnostics = self.clone();
        let mut options = PromptOptions::default();
        options.images = input.images;
        options.streaming_behavior = behavior;
        options.on_expansion_error = Some(Box::new(move |error| {
            Box::pin(async move { diagnostics.expansion(error).await })
        }));
        options.on_started = Some(Box::pin(async move {
            let (ready, written) = oneshot::channel();
            output
                .send(Output::Start(id, ready))
                .await
                .map_err(|_| PromptError::Cancelled)?;
            // Once enqueued, the forwarder owns the only reply. The agent
            // still cannot enter until the writer acknowledges that record.
            submitted.send(()).map_err(|()| PromptError::Cancelled)?;
            written.await.map_err(|_| PromptError::Cancelled)
        }));
        let mut closing = self.closing.clone();
        let outcome: Result<_, PromptError> = tokio::select! {
            biased;
            _ = closing.changed() => {
                return if transferred.try_recv().is_ok() { Ok(None) } else { Err(PromptError::Cancelled.into()) };
            }
            result = async {
                let outcome = session.prompt(input.message, options).await?;
                match outcome {
                    PromptOutcome::Queued { .. } => Ok(PromptDisposition::Input(QueuedInputDisposition::Queued)),
                    PromptOutcome::Started(mut run) => {
                        while run.next().await.is_some() {}
                        run.outcome().await?;
                        Ok(PromptDisposition::Started)
                    }
                }
            } => result,
        };
        match outcome {
            Ok(PromptDisposition::Started) => {}
            Ok(queued) => return Ok(Some(disposition(queued)?)),
            Err(error) if transferred.try_recv().is_err() => return Err(CommandError::from(error)),
            // Settlement owns history diagnostics even if EOF drops this future.
            Err(PromptError::Persist(_)) => {}
            Err(error) => {
                let message = format!("Prompt failed after startup: {}", CommandError::from(error));
                drop(self.output.send(Output::Diagnostic(message)).await);
            }
        }
        Ok(None)
    }
}

pub(crate) enum Decoded {
    Ignore,
    Reject(String),
    Run(Request),
}

pub(crate) struct Request {
    name: String,
    id: Option<String>,
    command: RpcCommand,
}

impl Request {
    pub(crate) fn decode(
        line: Result<String, std::str::Utf8Error>,
    ) -> Result<Decoded, json::JsonError> {
        let Ok(line) = line else {
            return RpcResponse::parse_error("Invalid UTF-8")
                .encode()
                .map(Decoded::Reject);
        };
        let invalid = || {
            RpcResponse::parse_error("Invalid command envelope")
                .encode()
                .map(Decoded::Reject)
        };
        let mut fields = match json::from_str(&line) {
            Ok(RpcEnvelope::Object(fields)) => fields,
            Ok(RpcEnvelope::Invalid(_)) => return invalid(),
            Err(error) => {
                return RpcResponse::parse_error(error)
                    .encode()
                    .map(Decoded::Reject);
            }
        };
        let Some(Field::Text(name)) = fields.remove("type") else {
            return invalid();
        };
        let id = match fields.remove("id") {
            Some(Field::Text(id)) => Some(id),
            None => None,
            Some(_) => return invalid(),
        };
        if name == "extension_ui_response" {
            return Ok(Decoded::Ignore);
        }
        match RpcCommand::parse(&name, &mut fields) {
            Ok(command) => Ok(Decoded::Run(Self { name, id, command })),
            Err(error) => RpcResponse {
                command: &name,
                id: id.as_deref(),
                result: Err(error.to_string()),
            }
            .encode()
            .map(Decoded::Reject),
        }
    }

    pub(crate) const fn is_query(&self) -> bool {
        matches!(self.command, RpcCommand::Query(_))
    }

    pub(crate) const fn control(&self) -> Option<Control> {
        match self.command {
            RpcCommand::Control(kind) => Some(kind),
            _ => None,
        }
    }

    pub(crate) fn busy(self) -> Result<String, json::JsonError> {
        RpcResponse {
            command: &self.name,
            id: self.id.as_deref(),
            result: Err("Too many in-flight commands".into()),
        }
        .encode()
    }

    pub(crate) async fn dispatch(
        self,
        session: Arc<AgentSession>,
        mut replies: Replies,
    ) -> Result<(), json::JsonError> {
        let id = self.id.as_deref();
        let mut token: Option<ovo_harness::RetryCancellation> = None;
        let result = match self.command {
            RpcCommand::Query(query) => query.read(&session).await.map(Some),
            RpcCommand::Prompt(input, behavior) => {
                match replies.prompt(&session, id, input, behavior).await {
                    Ok(None) => return Ok(()),
                    other => other,
                }
            }
            RpcCommand::Steer(input) => {
                replies
                    .queue(session.steer(input.message, input.images))
                    .await
            }
            RpcCommand::FollowUp(input) => {
                replies
                    .queue(session.follow_up(input.message, input.images))
                    .await
            }
            RpcCommand::ClearQueue
            | RpcCommand::Bash(..)
            | RpcCommand::SetSteeringMode(_)
            | RpcCommand::SetFollowUpMode(_)
                if replies.closing.has_changed().is_err() =>
            {
                Err(CommandError::Cancelled)
            }
            RpcCommand::ClearQueue => {
                let queues = session.clear_queue().await;
                Ok(Some(EncodedData(json::to_string(&Cleared {
                    steering: queues.steering,
                    follow_up: queues.follow_up,
                })?)))
            }
            RpcCommand::SetSteeringMode(mode) => {
                save_mode(session, AgentSession::set_steering_mode, mode).await
            }
            RpcCommand::SetFollowUpMode(mode) => {
                save_mode(session, AgentSession::set_follow_up_mode, mode).await
            }
            RpcCommand::Bash(text, exclude) => Replies::bash(&session, id, text, exclude).await,
            RpcCommand::Compact(_)
            | RpcCommand::SetAutoCompaction(_)
            | RpcCommand::SetAutoRetry(_)
            | RpcCommand::AbortRetry
            | RpcCommand::SetModel { .. }
            | RpcCommand::CycleModel
            | RpcCommand::SetThinkingLevel(_)
            | RpcCommand::CycleThinkingLevel => {
                let (result, cancellation) = control_command(session, self.command).await;
                token = cancellation;
                result
            }
            RpcCommand::Control(kind) => {
                match kind {
                    Control::AbortBash => session.abort_bash(),
                    Control::Abort => session.abort().await,
                }
                Ok(None)
            }
        };
        let record = RpcResponse {
            command: &self.name,
            id,
            result: result.map_err(|e| e.to_string()),
        }
        .encode()?;
        drop(replies.output.send(Output::Reply(record)).await);
        // `abort_retry` holds settlement until its response is in the
        // output channel, reproducing upstream's microtask order
        // (cancellation events, response, then settlement).
        if let Some(cancellation) = token {
            cancellation.finish();
        }
        Ok(())
    }
}

/// Model, thinking-level, compaction and retry commands: the pi 1.10
/// `rpc-types.ts` control surface beyond queueing and shell commands.
async fn control_command(
    session: Arc<AgentSession>,
    command: RpcCommand,
) -> (
    Result<Option<EncodedData>, CommandError>,
    Option<ovo_harness::RetryCancellation>,
) {
    let result = match command {
        RpcCommand::Compact(instructions) => compact_command(&session, instructions).await,
        RpcCommand::SetAutoCompaction(enabled) => {
            save_setting(session, move |session| {
                session.set_auto_compaction_enabled(enabled)
            })
            .await
        }
        RpcCommand::SetAutoRetry(enabled) => {
            save_setting(session, move |session| {
                session.set_auto_retry_enabled(enabled)
            })
            .await
        }
        RpcCommand::AbortRetry => {
            let token = session.abort_retry_settled().await;
            return (Ok(None), token);
        }
        RpcCommand::SetModel { provider, model_id } => {
            set_model_command(&session, &provider, &model_id).await
        }
        RpcCommand::CycleModel => cycle_model_command(&session).await,
        RpcCommand::SetThinkingLevel(level) => {
            // pi clamps unknown levels toward the first available one
            // (`indexOf` misses); a parse failure here maps to `off`
            // and clamping, never a command error.
            let level = match level.as_str() {
                "minimal" => ModelThinkingLevel::Minimal,
                "low" => ModelThinkingLevel::Low,
                "medium" => ModelThinkingLevel::Medium,
                "high" => ModelThinkingLevel::High,
                "xhigh" => ModelThinkingLevel::Xhigh,
                "max" => ModelThinkingLevel::Max,
                _ => ModelThinkingLevel::Off,
            };
            session.set_thinking_level(level).await;
            Ok(None)
        }
        RpcCommand::CycleThinkingLevel => {
            session.cycle_thinking_level().await.map_or_else(
                // pi serializes the null result explicitly: `"data":null`.
                || Ok(Some(EncodedData("null".to_owned()))),
                |level| match json::to_string(&RpcData::CycledThinkingLevel { level }) {
                    Ok(data) => Ok(Some(EncodedData(data))),
                    Err(error) => Err(error.into()),
                },
            )
        }
        _ => Err(CommandError::Unknown(
            "control dispatch mismatch".to_owned(),
        )),
    };
    (result, None)
}

async fn compact_command(
    session: &AgentSession,
    instructions: Option<String>,
) -> Result<Option<EncodedData>, CommandError> {
    use futures::StreamExt as _;
    let mut run = session.compact(instructions).await;
    // Consume the run's own stream before `outcome()`: the forwarder
    // drains session events concurrently, but the run channel backs up
    // when nobody reads it.
    while run.next().await.is_some() {}
    match run.outcome().await {
        Ok(result) => Ok(Some(EncodedData(json::to_string(&RpcData::Compaction(
            Box::new(result),
        ))?))),
        Err(error) => Err(CommandError::Prompt(error.to_string())),
    }
}

async fn set_model_command(
    session: &AgentSession,
    provider: &str,
    model_id: &str,
) -> Result<Option<EncodedData>, CommandError> {
    // Find in the fresh availability query, exactly like upstream's scan
    // of its cached snapshot, then `setModel` re-checks credentials before
    // mutating the session.
    let Ok(models) = session.available_models().await else {
        return Err(CommandError::Availability);
    };
    let Some(model) = models
        .iter()
        .find(|model| model.provider.as_str() == provider && model.id == model_id)
    else {
        return Err(CommandError::Prompt(format!(
            "Model not found: {provider}/{model_id}"
        )));
    };
    match session.set_model(model.clone()).await {
        Ok(()) => Ok(Some(EncodedData(json::to_string(&public_model(model))?))),
        Err(error) => Err(CommandError::Prompt(error.to_string())),
    }
}

async fn cycle_model_command(session: &AgentSession) -> Result<Option<EncodedData>, CommandError> {
    let Ok(cycled) = session.cycle_model().await else {
        return Err(CommandError::Availability);
    };
    match cycled {
        // pi serializes the null result explicitly: `"data":null`.
        None => Ok(Some(EncodedData("null".to_owned()))),
        Some(cycled) => Ok(Some(EncodedData(json::to_string(&RpcData::CycledModel(
            Box::new(CycledModelData {
                model: public_model(&cycled.model),
                thinking_level: cycled.thinking_level,
                is_scoped: cycled.is_scoped,
            }),
        ))?))),
    }
}

async fn save_mode<E: Send + 'static>(
    session: Arc<AgentSession>,
    set: fn(&AgentSession, QueueMode) -> Result<(), E>,
    mode: QueueMode,
) -> Result<Option<EncodedData>, CommandError> {
    tokio::task::spawn_blocking(move || set(&session, mode))
        .await
        .map_err(|_| CommandError::SettingsWorker)?
        .map_err(|_| CommandError::SaveMode)?;
    Ok(None)
}

async fn save_setting<E, F>(
    session: Arc<AgentSession>,
    set: F,
) -> Result<Option<EncodedData>, CommandError>
where
    E: Send + 'static,
    F: FnOnce(&AgentSession) -> Result<(), E> + Send + 'static,
{
    tokio::task::spawn_blocking(move || set(&session))
        .await
        .map_err(|_| CommandError::SettingsWorker)?
        .map_err(|_| CommandError::SaveSetting)?;
    Ok(None)
}

impl Replies {
    async fn queue(
        &mut self,
        enqueue: impl Future<Output = Option<ExpansionError>>,
    ) -> Result<Option<EncodedData>, CommandError> {
        let error = tokio::select! {
            biased;
            _ = self.closing.changed() => return Err(CommandError::Cancelled),
            error = enqueue => error,
        };
        if let Some(error) = error {
            self.expansion(error).await;
        }
        Ok(Some(disposition(QueuedInputDisposition::Queued)?))
    }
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
