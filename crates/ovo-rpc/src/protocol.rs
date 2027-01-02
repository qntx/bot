// Ported from earendil-works/pi packages/coding-agent/src/modes/rpc/rpc-mode.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/modes/rpc/rpc-types.ts (MIT).
//! The pi RPC command and response shapes.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use futures::StreamExt as _;
use ovo_agent::{AgentMessage, QueueMode};
use ovo_ai::json;
use ovo_ai::types::content::ImageContent;
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use ovo_harness::agent_session::select::ModelSelectError;
use ovo_harness::resources::expand::ExpansionError;
use ovo_harness::resources::slash::{SlashCommandInfo, assemble_rpc_commands};
use ovo_harness::{
    AgentSession, AgentSessionRuntime, BashExecutionOptions, ForkMessage, ForkPosition,
    RuntimeError, SessionStats, WriteError,
};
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

fn optional_text(name: &str, field: Option<Field>) -> Result<Option<String>, CommandError> {
    match field {
        None => Ok(None),
        Some(Field::Text(value)) => Ok(Some(value)),
        Some(_) => Err(CommandError::Invalid(name.to_owned())),
    }
}

fn required_text(name: &str, field: Option<Field>) -> Result<String, CommandError> {
    optional_text(name, field)?.ok_or_else(|| CommandError::Invalid(name.to_owned()))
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
    ExportHtml(Option<PathBuf>),
    SetSessionName(String),
    Prompt(Input, Option<StreamingBehavior>),
    Steer(Input),
    FollowUp(Input),
    ClearQueue,
    Control(Control),
    Setting(Setting),
    Bash(String, Option<bool>),
    Command(SessionCommand),
    Query(Query),
}

enum Setting {
    Steering(QueueMode),
    FollowUp(QueueMode),
    AutoCompaction(bool),
    AutoRetry(bool),
}

// These commands can wait for a provider, a credential probe or another run.
enum SessionCommand {
    Compact(Option<String>),
    SetModel { provider: String, model_id: String },
    CycleModel,
    SetThinkingLevel(ModelThinkingLevel),
    CycleThinkingLevel,
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub(crate) enum Control {
    Abort,
    AbortBash,
    AbortRetry,
}

impl RpcCommand {
    fn parse(name: &str, fields: &mut HashMap<String, Field>) -> Result<Self, CommandError> {
        let invalid = || CommandError::Invalid(name.to_owned());
        let text = |field| required_text(name, field);
        let variant = |field| {
            text(field).map(serde::de::value::StringDeserializer::<serde::de::value::Error>::new)
        };
        let queue_mode = |field| QueueMode::deserialize(variant(field)?).map_err(|_| invalid());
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
            "set_session_name" => {
                let value = text(fields.remove("name"))?;
                let trimmed = ovo_ai::text::js_trim(&value);
                if trimmed.is_empty() {
                    return Err(CommandError::EmptyName);
                }
                Self::SetSessionName(trimmed.to_owned())
            }
            "export_html" => {
                let output_path =
                    optional_text(name, fields.remove("outputPath"))?.map(PathBuf::from);
                Self::ExportHtml(output_path)
            }
            "abort" => Self::Control(Control::Abort),
            "set_steering_mode" => {
                Self::Setting(Setting::Steering(queue_mode(fields.remove("mode"))?))
            }
            "set_follow_up_mode" => {
                Self::Setting(Setting::FollowUp(queue_mode(fields.remove("mode"))?))
            }
            "bash" => {
                let command = text(fields.remove("command"))?;
                let exclude = match fields.remove("excludeFromContext") {
                    None => None,
                    Some(Field::Flag(exclude)) => Some(exclude),
                    Some(_) => return Err(invalid()),
                };
                Self::Bash(command, exclude)
            }
            "abort_bash" => Self::Control(Control::AbortBash),
            "compact" => {
                let instructions = optional_text(name, fields.remove("customInstructions"))?;
                Self::Command(SessionCommand::Compact(instructions))
            }
            "set_auto_compaction" => Self::Setting(Setting::AutoCompaction(enabled(name, fields)?)),
            "set_auto_retry" => Self::Setting(Setting::AutoRetry(enabled(name, fields)?)),
            "abort_retry" => Self::Control(Control::AbortRetry),
            "set_model" => Self::Command(SessionCommand::SetModel {
                provider: text(fields.remove("provider"))?,
                model_id: text(fields.remove("modelId"))?,
            }),
            "cycle_model" => Self::Command(SessionCommand::CycleModel),
            "set_thinking_level" => Self::Command(SessionCommand::SetThinkingLevel(
                ModelThinkingLevel::deserialize(variant(fields.remove("level"))?)
                    .map_err(|_| invalid())?,
            )),
            "cycle_thinking_level" => Self::Command(SessionCommand::CycleThinkingLevel),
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
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "lowercase")]
pub(crate) enum PromptDisposition {
    Started,
    Queued,
    Handled,
}

#[derive(Serialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "lowercase")]
pub(crate) enum QueuedInputDisposition {
    Queued,
    Handled,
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
    #[error(transparent)]
    Selection(#[from] ModelSelectError),
    #[error(transparent)]
    Compact(#[from] ovo_harness::CompactError),
    #[error("Failed to save setting")]
    SaveSetting,
    #[error("Cannot clone session: no current entry selected")]
    NoLeaf,
    #[error("Session name cannot be empty")]
    EmptyName,
    #[error(transparent)]
    Export(#[from] ovo_harness::export::ExportError),
    #[error(transparent)]
    Replacement(#[from] RuntimeError),
}

impl From<PromptError> for CommandError {
    fn from(error: PromptError) -> Self {
        // Only fixed, value-free messages can cross the RPC boundary.
        Self::Prompt(match error {
            PromptError::Cancelled | PromptError::AlreadyRunning | PromptError::Compacting => {
                error.to_string()
            }
            PromptError::Extension(message) => message,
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
                since: optional_text(name, since)?,
            },
            "get_tree" => Self::Tree,
            "get_available_models" => Self::AvailableModels,
            "get_available_thinking_levels" => Self::AvailableThinkingLevels,
            _ => return Err(CommandError::Unknown(name.to_owned())),
        })
    }

    async fn read(
        self,
        session: &AgentSession,
        closing: &mut watch::Receiver<()>,
    ) -> Result<EncodedData, CommandError> {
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
                let extension_commands = session.extension_commands();
                let commands = assemble_rpc_commands(
                    &extension_commands,
                    &resources.templates,
                    &resources.skills,
                )
                .iter()
                .map(SlashCommandInfo::to_json)
                .collect();
                RpcData::Commands { commands }
            }
            Self::LastAssistantText => RpcData::LastAssistantText {
                text: session.last_assistant_text(),
            },
            Self::Entries { since } => return read_entries(session, since).await,
            Self::Tree => return read_tree(session).await,
            Self::AvailableModels => {
                // EOF drains queries. Retirement must not wait for a credential
                // probe belonging to the old registry.
                let available = tokio::select! {
                    biased;
                    Ok(()) = closing.changed() => return Err(CommandError::Cancelled),
                    result = session.available_models() => result?,
                };
                RpcData::AvailableModels {
                    models: available.into_iter().map(public_model).collect(),
                }
            }
            Self::AvailableThinkingLevels => RpcData::AvailableThinkingLevels {
                levels: session.available_thinking_levels(),
            },
        };
        Ok(EncodedData(json::to_string(&data)?))
    }
}

// `EntriesRef` encodes the live entry maps by reference inside the writer
// read; cloning every map out of the session first would duplicate the whole
// transcript for each query.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct EntriesRef<'a> {
    entries: Vec<&'a Map<String, Value>>,
    leaf_id: Option<&'a str>,
}

async fn read_entries(
    session: &AgentSession,
    since: Option<String>,
) -> Result<EncodedData, CommandError> {
    session
        .read_session(move |manager| {
            let current = manager.session();
            let mut entries = current.entries();
            if let Some(id) = since
                && !entries.any(|entry| entry.id() == Some(&id))
            {
                return Err(CommandError::Missing(id));
            }
            // `Entry` lives behind the harness layer; this crate cannot name
            // it, so the method cannot be referenced directly.
            #[expect(
                clippy::redundant_closure_for_method_calls,
                reason = "ovo-session is not a permitted ovo-rpc dependency"
            )]
            let entries = entries.map(|entry| entry.as_map()).collect::<Vec<_>>();
            Ok(EncodedData(json::to_string(&EntriesRef {
                entries,
                leaf_id: current.leaf_id(),
            })?))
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
        let (model, thinking_level) = session.model_selection();
        Ok(Self {
            model: model.map(public_model),
            thinking_level,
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
    Replaced {
        cancelled: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        text: Option<String>,
    },
    ExportHtml {
        path: PathBuf,
    },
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
    AvailableModels {
        models: Vec<Model>,
    },
    AvailableThinkingLevels {
        levels: Vec<ModelThinkingLevel>,
    },
    CycledModel {
        model: Box<Model>,
        thinking_level: ModelThinkingLevel,
        is_scoped: bool,
    },
    CycledThinkingLevel {
        level: ModelThinkingLevel,
    },
}

// Project only the response copy; requests still need the configured endpoint.
fn public_model(mut model: Model) -> Model {
    model.base_url = ovo_ai::http::public_endpoint(&model.base_url)
        .unwrap_or_else(|| "[redacted URL]".to_owned());
    model.headers = None;
    model.extra.clear();
    model
}

impl SessionCommand {
    async fn execute(self, session: &AgentSession) -> Result<Option<EncodedData>, CommandError> {
        let data = match self {
            Self::SetModel { provider, model_id } => json::to_string(&public_model(
                session.set_model(&provider, &model_id).await?,
            ))?,
            Self::CycleModel => json::to_string(&session.cycle_model().await?.map(|selection| {
                RpcData::CycledModel {
                    model: Box::new(public_model(selection.model)),
                    thinking_level: selection.thinking_level,
                    is_scoped: selection.is_scoped,
                }
            }))?,
            Self::SetThinkingLevel(level) => {
                session.set_thinking_level(level).await?;
                return Ok(None);
            }
            Self::CycleThinkingLevel => json::to_string(
                &session
                    .cycle_thinking_level()
                    .await?
                    .map(|level| RpcData::CycledThinkingLevel { level }),
            )?,
            Self::Compact(instructions) => {
                let mut run = session.compact(instructions).await;
                while run.next().await.is_some() {}
                json::to_string(&run.outcome().await?)?
            }
        };
        Ok(Some(EncodedData(data)))
    }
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StartPhase {
    Preparing,
    Queued,
    Submitted,
    Written,
    Retired,
}

pub(crate) enum Output {
    Reply(String),
    RetryCancelled(String),
    Start(Option<String>, watch::Sender<StartPhase>),
    Diagnostic(String),
    Bind {
        session: Arc<AgentSession>,
        closing: watch::Receiver<()>,
        diagnostics: Vec<ovo_harness::diagnostics::Diagnostic>,
        ready: oneshot::Sender<()>,
    },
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
        let (progress, mut acknowledgement) = watch::channel(StartPhase::Preparing);
        let start = progress.clone();
        let diagnostics = self.clone();
        let mut options = PromptOptions::default();
        options.images = input.images;
        options.source = ovo_harness::InputSource::Rpc;
        options.streaming_behavior = behavior;
        options.on_expansion_error = Some(Box::new(move |error| {
            Box::pin(async move { diagnostics.expansion(error).await })
        }));
        options.on_started = Some(Box::pin(async move {
            let permit = output.reserve().await.map_err(|_| PromptError::Cancelled)?;
            start.send_replace(StartPhase::Queued);
            permit.send(Output::Start(id, start));
            acknowledgement
                .wait_for(|phase| matches!(phase, StartPhase::Written | StartPhase::Retired))
                .await
                .map(|_| ())
                .map_err(|_| PromptError::Cancelled)
        }));
        let mut closing = self.closing.clone();
        let mut prompt = std::pin::pin!(async {
            let outcome = session.prompt(input.message, options).await?;
            match outcome {
                PromptOutcome::Handled => Ok(PromptDisposition::Handled),
                PromptOutcome::Queued { .. } => Ok(PromptDisposition::Queued),
                PromptOutcome::Started(mut run) => {
                    while run.next().await.is_some() {}
                    run.outcome().await?;
                    Ok(PromptDisposition::Started)
                }
            }
        });
        let outcome: Result<_, PromptError> = tokio::select! {
            biased;
            _ = closing.changed() => {
                let phase = *progress.borrow();
                if phase == StartPhase::Preparing {
                    return Err(PromptError::Cancelled.into());
                }
                if matches!(phase, StartPhase::Submitted | StartPhase::Written) {
                    // A success handed to stdout cannot be retracted. Cancel
                    // before polling through the gate so normal settlement
                    // runs without dispatching, even while stdout is blocked.
                    progress.send_replace(StartPhase::Retired);
                    let ((), _) = tokio::join!(biased; session.abort(), prompt);
                }
                return Ok(None);
            }
            result = &mut prompt => result,
        };
        match outcome {
            Ok(PromptDisposition::Started) => {}
            Ok(queued) => return Ok(Some(disposition(queued)?)),
            Err(error) if *progress.borrow() == StartPhase::Preparing => {
                return Err(CommandError::from(error));
            }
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

enum ReplacementCommand {
    New(Option<String>),
    Switch(PathBuf),
    Fork(String),
    Clone,
    ExtensionCommand { name: String, args: String },
}

pub(crate) struct Replacement {
    name: String,
    id: Option<String>,
    command: ReplacementCommand,
}

impl ReplacementCommand {
    async fn execute(self, runtime: &mut AgentSessionRuntime) -> Result<EncodedData, CommandError> {
        let outcome = match self {
            Self::New(parent) => {
                runtime
                    .new_session(parent.as_deref().filter(|s| !s.is_empty()))
                    .await?
            }
            Self::Switch(path) => runtime.switch_session(&path, None).await?,
            Self::Clone => match runtime.clone_session().await {
                Err(RuntimeError::InvalidForkEntry) => return Err(CommandError::NoLeaf),
                result => result?,
            },
            Self::Fork(entry) => {
                let fork = runtime.fork(&entry, ForkPosition::Before).await?;
                let data = RpcData::Replaced {
                    cancelled: fork.is_cancelled(),
                    text: fork.into_applied().flatten(),
                };
                return Ok(EncodedData(json::to_string(&data)?));
            }
            Self::ExtensionCommand { name, args } => {
                let handled = runtime.execute_command(&name, args).await?;
                if handled {
                    return disposition(PromptDisposition::Handled).map_err(CommandError::from);
                }
                return Err(CommandError::Prompt("Extension command not found".into()));
            }
        };
        let data = RpcData::Replaced {
            cancelled: outcome.is_cancelled(),
            text: None,
        };
        Ok(EncodedData(json::to_string(&data)?))
    }
}

impl Replacement {
    pub(crate) fn busy(self) -> Result<String, json::JsonError> {
        RpcResponse {
            command: &self.name,
            id: self.id.as_deref(),
            result: Err("Too many in-flight commands".into()),
        }
        .encode()
    }

    pub(crate) async fn execute(
        self,
        runtime: &mut AgentSessionRuntime,
    ) -> Result<String, json::JsonError> {
        let result = self.command.execute(runtime).await;
        RpcResponse {
            command: &self.name,
            id: self.id.as_deref(),
            result: match result {
                Ok(data) => Ok(Some(data)),
                Err(error) => Err(error.to_string()),
            },
        }
        .encode()
    }
}

pub(crate) enum Decoded {
    Replace(Replacement),
    UiResponse(crate::ui::RpcExtensionUiResponse),
    Ignore,
    Reject(String),
    Run(Request),
}

fn parse_ui_response(
    fields: &mut HashMap<String, Field>,
) -> Option<crate::ui::RpcExtensionUiResponse> {
    let Field::Text(id) = fields.remove("id")? else {
        return None;
    };
    let answer = match (
        fields.remove("value"),
        fields.remove("confirmed"),
        fields.remove("cancelled"),
    ) {
        (Some(Field::Text(value)), None, None) => crate::ui::RpcExtensionUiAnswer::Value(value),
        (None, Some(Field::Flag(confirmed)), None) => {
            crate::ui::RpcExtensionUiAnswer::Confirmed(confirmed)
        }
        (None, None, Some(Field::Flag(true))) => crate::ui::RpcExtensionUiAnswer::Cancelled,
        _ => return None,
    };
    Some(crate::ui::RpcExtensionUiResponse { id, answer })
}

pub(crate) struct Request {
    name: String,
    id: Option<String>,
    command: RpcCommand,
}

async fn export_html(
    session: &AgentSession,
    output_path: Option<&std::path::Path>,
) -> Result<Option<EncodedData>, CommandError> {
    let path = session.export_html(output_path).await?;
    Ok(Some(EncodedData(json::to_string(&RpcData::ExportHtml {
        path,
    })?)))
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
        if name == "extension_ui_response" {
            return Ok(parse_ui_response(&mut fields).map_or(Decoded::Ignore, Decoded::UiResponse));
        }
        let id = match fields.remove("id") {
            Some(Field::Text(id)) => Some(id),
            None => None,
            Some(_) => return invalid(),
        };
        let replacement = match name.as_str() {
            "new_session" => {
                optional_text(&name, fields.remove("parentSession")).map(ReplacementCommand::New)
            }
            "clone" => Ok(ReplacementCommand::Clone),
            "fork" => required_text(&name, fields.remove("entryId")).map(ReplacementCommand::Fork),
            "switch_session" => required_text(&name, fields.remove("sessionPath"))
                .map(|path| ReplacementCommand::Switch(path.into())),
            _ => match RpcCommand::parse(&name, &mut fields) {
                Ok(command) => return Ok(Decoded::Run(Self { name, id, command })),
                Err(error) => Err(error),
            },
        };
        match replacement {
            Ok(command) => Ok(Decoded::Replace(Replacement { name, id, command })),
            Err(error) => RpcResponse {
                command: &name,
                id: id.as_deref(),
                result: Err(error.to_string()),
            }
            .encode()
            .map(Decoded::Reject),
        }
    }

    pub(crate) fn into_extension_command(
        self,
        session: &AgentSession,
    ) -> Result<Replacement, Self> {
        if let RpcCommand::Prompt(ref input, _) = self.command
            && let Some((name, args)) = session.match_extension_command(&input.message)
        {
            return Ok(Replacement {
                name: self.name,
                id: self.id,
                command: ReplacementCommand::ExtensionCommand { name, args },
            });
        }
        Err(self)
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
        let mut output: fn(String) -> Output = Output::Reply;
        let result = match self.command {
            RpcCommand::Command(command) => tokio::select! {
                biased;
                _ = replies.closing.changed() => Err(CommandError::Cancelled),
                result = command.execute(&session) => result,
            },
            RpcCommand::Query(query) => query.read(&session, &mut replies.closing).await.map(Some),
            RpcCommand::ExportHtml(output_path) => {
                export_html(&session, output_path.as_deref()).await
            }
            RpcCommand::Prompt(input, behavior) => {
                match replies.prompt(&session, id, input, behavior).await {
                    Ok(None) => return Ok(()),
                    other => other,
                }
            }
            RpcCommand::Steer(input) => {
                replies
                    .queue(session.steer(
                        input.message,
                        input.images,
                        ovo_harness::InputSource::Rpc,
                    ))
                    .await
            }
            RpcCommand::FollowUp(input) => {
                replies
                    .queue(session.follow_up(
                        input.message,
                        input.images,
                        ovo_harness::InputSource::Rpc,
                    ))
                    .await
            }
            RpcCommand::ClearQueue
            | RpcCommand::Bash(..)
            | RpcCommand::Setting(_)
            | RpcCommand::SetSessionName(_)
                if !matches!(replies.closing.has_changed(), Ok(false)) =>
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
            RpcCommand::SetSessionName(name) => session
                .set_session_name(&name)
                .await
                .map(|()| None)
                .map_err(CommandError::Read),
            RpcCommand::Setting(setting) => setting.save(session).await,
            RpcCommand::Bash(text, exclude) => Replies::bash(&session, id, text, exclude).await,
            RpcCommand::Control(Control::AbortBash) => {
                session.abort_bash();
                Ok(None)
            }
            RpcCommand::Control(Control::Abort) => {
                session.abort().await;
                Ok(None)
            }
            RpcCommand::Control(Control::AbortRetry) => {
                if session.abort_retry() {
                    output = Output::RetryCancelled;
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
        drop(replies.output.send(output(record)).await);
        Ok(())
    }
}

impl Setting {
    async fn save(self, session: Arc<AgentSession>) -> Result<Option<EncodedData>, CommandError> {
        tokio::task::spawn_blocking(move || match self {
            Self::Steering(mode) => session
                .set_steering_mode(mode)
                .map_err(|_| CommandError::SaveMode),
            Self::FollowUp(mode) => session
                .set_follow_up_mode(mode)
                .map_err(|_| CommandError::SaveMode),
            Self::AutoCompaction(enabled) => session
                .set_auto_compaction_enabled(enabled)
                .map_err(|_| CommandError::SaveSetting),
            Self::AutoRetry(enabled) => session
                .set_auto_retry_enabled(enabled)
                .map_err(|_| CommandError::SaveSetting),
        })
        .await
        .map_err(|_| CommandError::SettingsWorker)??;
        Ok(None)
    }
}

impl Replies {
    async fn queue(
        &mut self,
        enqueue: impl Future<Output = Result<ovo_harness::QueueOutcome, PromptError>>,
    ) -> Result<Option<EncodedData>, CommandError> {
        let outcome = tokio::select! {
            biased;
            _ = self.closing.changed() => return Err(CommandError::Cancelled),
            outcome = enqueue => outcome?,
        };
        match outcome {
            ovo_harness::QueueOutcome::Handled => {
                Ok(Some(disposition(QueuedInputDisposition::Handled)?))
            }
            ovo_harness::QueueOutcome::Queued { expansion_error } => {
                if let Some(error) = expansion_error {
                    self.expansion(error).await;
                }
                Ok(Some(disposition(QueuedInputDisposition::Queued)?))
            }
        }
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
    fn export_success_shape() {
        let data = RpcData::ExportHtml {
            path: "out.html".into(),
        };
        assert_eq!(
            json::to_string(&data).expect("path"),
            r#"{"path":"out.html"}"#
        );
    }
}
