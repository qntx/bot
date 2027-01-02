//! Deterministic TypeScript protocol export for `@qntx/ovo` via `specta`.
//!
//! Exports only the public RPC wire contract (`RpcCommand`, `RpcResponse`,
//! `RpcSessionState`, `RpcSlashCommand`, `RpcTreeNode`, and
//! `JsonSessionEvent`) and the nested wire types they reference. It never
//! registers internal harness `SessionEvent` or credential types.

use std::borrow::Cow;
use std::collections::BTreeSet;

use ovo_agent::{AgentMessage, AgentToolResult, QueueMode};
use ovo_ai::stream::{DoneReason, ErrorReason};
use ovo_ai::types::content::{ImageContent, ToolCall};
use ovo_ai::types::message::{AssistantMessage, ToolResultMessage};
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use ovo_ai::types::usage::Usage;
use ovo_harness::agent_session::events::CompactionReason;
use ovo_harness::compaction::CompactionResult;
use ovo_harness::resources::slash::SlashCommandSource;
use ovo_harness::resources::source_info::SourceInfo;
use ovo_harness::{ForkMessage, SessionStats, StreamingBehavior};
use serde::Serialize;
use serde_json::{Map, Value};
use specta::datatype::{DataType, Fields, NamedReferenceType, Primitive, Reference};
use specta::{Format, FormatError, Type, Types};
use specta_typescript::Typescript;

use crate::protocol::{PromptDisposition, QueuedInputDisposition};
use crate::ui::{RpcNotifyType, RpcWidgetPlacement};

/// Errors returned when rendering the RPC protocol TypeScript bindings.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ProtocolExportError {
    /// Two distinct registered types resolved to the same exported name.
    #[error("duplicate exported protocol type name: {0}")]
    DuplicateTypeName(String),
    /// `specta` failed to validate or render the type graph.
    #[error("protocol type export failed: {0}")]
    Export(String),
}

macro_rules! literal_type {
    ($name:ident, $ts:literal) => {
        struct $name;

        impl Serialize for $name {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_unit()
            }
        }

        impl Type for $name {
            fn definition(_: &mut Types) -> DataType {
                DataType::Reference(specta_typescript::define($ts))
            }
        }
    };
}

literal_type!(LiteralTrue, "true");
literal_type!(LiteralFalse, "false");
literal_type!(LiteralResponse, "\"response\"");
literal_type!(LiteralToolResultRole, "\"toolResult\"");
literal_type!(LiteralToolCallType, "\"toolCall\"");
literal_type!(LiteralAssistantRole, "\"assistant\"");

/// Wire format wrapper that applies `specta-serde` lowering first and then
/// maps 64-bit integer and floating-point primitives to TypeScript `number`
/// (matching JSON wire semantics without `BigInt` or spurious `| null`).
struct JsonWireFormat;

impl Format for JsonWireFormat {
    fn map_types(&self, types: &Types) -> Result<Cow<'_, Types>, FormatError> {
        let mut lowered = specta_serde::Format.map_types(types)?.into_owned();
        lowered.iter_mut(|ndt| {
            if let Some(ty) = ndt.ty.as_mut() {
                rewrite_numbers(ty);
            }
        });
        Ok(Cow::Owned(lowered))
    }

    fn map_type(&self, types: &Types, dt: &DataType) -> Result<Cow<'_, DataType>, FormatError> {
        let mut lowered = specta_serde::Format.map_type(types, dt)?.into_owned();
        rewrite_numbers(&mut lowered);
        Ok(Cow::Owned(lowered))
    }
}

fn rewrite_numbers(dt: &mut DataType) {
    match dt {
        DataType::Primitive(
            Primitive::i64
            | Primitive::u64
            | Primitive::usize
            | Primitive::isize
            | Primitive::f64
            | Primitive::f32,
        ) => {
            *dt = DataType::Reference(specta_typescript::define("number"));
        }
        DataType::Primitive(_)
        | DataType::Generic(_)
        | DataType::Reference(Reference::Opaque(_)) => {}
        DataType::Reference(Reference::Named(named)) => match &mut named.inner {
            NamedReferenceType::Inline { dt: inner, .. } => rewrite_numbers(inner),
            NamedReferenceType::Reference { generics, .. } => {
                for (_, ty) in generics {
                    rewrite_numbers(ty);
                }
            }
            NamedReferenceType::Recursive(_) => {}
        },
        DataType::List(list) => rewrite_numbers(&mut list.ty),
        DataType::Map(map) => {
            rewrite_numbers(map.key_ty_mut());
            rewrite_numbers(map.value_ty_mut());
        }
        DataType::Struct(st) => rewrite_fields(&mut st.fields),
        DataType::Enum(en) => {
            for (_, variant) in &mut en.variants {
                rewrite_fields(&mut variant.fields);
            }
        }
        DataType::Tuple(tuple) => {
            for elem in &mut tuple.elements {
                rewrite_numbers(elem);
            }
        }
        DataType::Nullable(inner) => rewrite_numbers(inner),
        DataType::Intersection(items) => {
            for item in items {
                rewrite_numbers(item);
            }
        }
    }
}

fn rewrite_fields(fields: &mut Fields) {
    match fields {
        Fields::Unit => {}
        Fields::Unnamed(unnamed) => {
            for field in &mut unnamed.fields {
                if let Some(ty) = field.ty.as_mut() {
                    rewrite_numbers(ty);
                }
            }
        }
        Fields::Named(named) => {
            for (_, field) in &mut named.fields {
                if let Some(ty) = field.ty.as_mut() {
                    rewrite_numbers(ty);
                }
            }
        }
    }
}

/// Render an arbitrary `specta::Type` collection using the protocol JSON wire format.
///
/// # Errors
/// Returns [`ProtocolExportError::DuplicateTypeName`] if two distinct types
/// share the same exported name, or [`ProtocolExportError::Export`] when
/// `specta-serde` or `specta-typescript` rejects the type graph.
pub fn render_types(types: &Types) -> Result<String, ProtocolExportError> {
    let mut seen = BTreeSet::new();
    for ndt in types.into_unsorted_iter() {
        let name = ndt.name.as_ref();
        if !seen.insert(name) {
            return Err(ProtocolExportError::DuplicateTypeName(name.to_owned()));
        }
    }
    let rendered = Typescript::new()
        .export(types, JsonWireFormat)
        .map_err(|err| ProtocolExportError::Export(err.to_string()))?;
    Ok(rendered)
}

/// Render the full ovo RPC protocol TypeScript module (`packages/ovo/src/protocol.gen.ts`).
///
/// # Errors
/// Returns [`ProtocolExportError`] if any duplicate type name or invalid serde
/// shape is encountered.
pub fn render_protocol_types() -> Result<String, ProtocolExportError> {
    let types = Types::default()
        .register::<RpcCommand>()
        .register::<RpcResponse>()
        .register::<RpcExtensionUiRequest>()
        .register::<RpcExtensionUiResponse>()
        .register::<RpcSessionState>()
        .register::<RpcSlashCommand>()
        .register::<RpcTreeNode>()
        .register::<JsonSessionEvent>();
    render_types(&types)
}

#[derive(Serialize, Type)]
#[serde(tag = "type", rename_all = "lowercase")]
#[allow(dead_code, reason = "wire schema definition for specta export")]
enum RpcImageAttachment {
    Image(ImageContent),
}

#[derive(Serialize, Type)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct PromptDispositionData {
    disposition: PromptDisposition,
}

#[derive(Serialize, Type)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct QueuedDispositionData {
    disposition: QueuedInputDisposition,
}

#[derive(Serialize, Type)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct ClearedQueueData {
    steering: Vec<String>,
    follow_up: Vec<String>,
}

#[derive(Serialize, Type)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct CancelledData {
    cancelled: bool,
}

#[derive(Serialize, Type)]
#[serde(untagged)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
enum ForkResultData {
    Cancelled {
        #[specta(type = LiteralTrue)]
        cancelled: bool,
    },
    Applied {
        #[specta(type = LiteralFalse)]
        cancelled: bool,
        text: String,
    },
}

#[derive(Serialize, Type)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct CycledModelData {
    model: Model,
    thinking_level: ModelThinkingLevel,
    is_scoped: bool,
}

#[derive(Serialize, Type)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct AvailableModelsData {
    models: Vec<Model>,
}

#[derive(Serialize, Type)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct ThinkingLevelData {
    level: ModelThinkingLevel,
}

#[derive(Serialize, Type)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct AvailableThinkingLevelsData {
    levels: Vec<ModelThinkingLevel>,
}

#[derive(Serialize, Type)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct BashResult {
    output: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    exit_code: Option<i32>,
    cancelled: bool,
    truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    full_output_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    full_output_error: Option<String>,
}

#[derive(Serialize, Type)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct ExportHtmlData {
    path: String,
}

#[derive(Serialize, Type)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct ForkMessagesData {
    messages: Vec<ForkMessage>,
}

#[derive(Serialize, Type)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct EntriesData {
    entries: Vec<Map<String, Value>>,
    leaf_id: Option<String>,
}

#[derive(Serialize, Type)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct TreeData {
    tree: Vec<RpcTreeNode>,
    leaf_id: Option<String>,
}

#[derive(Serialize, Type)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct LastAssistantTextData {
    text: Option<String>,
}

#[derive(Serialize, Type)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct MessagesData {
    messages: Vec<AgentMessage>,
}

#[derive(Serialize, Type)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct CommandsData {
    commands: Vec<RpcSlashCommand>,
}

/// Wire schema for `RpcSessionState`.
#[derive(Serialize, Type)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct RpcSessionState {
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<Model>,
    thinking_level: ModelThinkingLevel,
    is_streaming: bool,
    is_compacting: bool,
    steering_mode: QueueMode,
    follow_up_mode: QueueMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_file: Option<String>,
    session_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_name: Option<String>,
    auto_compaction_enabled: bool,
    message_count: usize,
    pending_message_count: usize,
}

/// Wire schema for `RpcSlashCommand`.
#[derive(Serialize, Type)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct RpcSlashCommand {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    source: SlashCommandSource,
    source_info: SourceInfo,
}

/// Wire schema for `RpcTreeNode`.
#[derive(Serialize, Type)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct RpcTreeNode {
    entry: Map<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    label_timestamp: Option<String>,
    #[expect(
        clippy::use_self,
        reason = "specta derive wraps definitions in an inner scope where Self fails with E0401"
    )]
    children: Vec<RpcTreeNode>,
}

/// All 33 commands accepted on stdin in RPC mode.
#[derive(Serialize, Type)]
#[serde(tag = "type")]
#[allow(dead_code, reason = "wire schema definition for specta export")]
enum RpcCommand {
    #[serde(rename = "prompt", rename_all = "camelCase")]
    Prompt {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        message: String,
        #[specta(optional, type = Vec<RpcImageAttachment>)]
        #[serde(skip_serializing_if = "Option::is_none")]
        images: Option<Vec<RpcImageAttachment>>,
        #[specta(optional, type = StreamingBehavior)]
        #[serde(skip_serializing_if = "Option::is_none")]
        streaming_behavior: Option<StreamingBehavior>,
    },
    #[serde(rename = "steer", rename_all = "camelCase")]
    Steer {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        message: String,
        #[specta(optional, type = Vec<RpcImageAttachment>)]
        #[serde(skip_serializing_if = "Option::is_none")]
        images: Option<Vec<RpcImageAttachment>>,
    },
    #[serde(rename = "follow_up", rename_all = "camelCase")]
    FollowUp {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        message: String,
        #[specta(optional, type = Vec<RpcImageAttachment>)]
        #[serde(skip_serializing_if = "Option::is_none")]
        images: Option<Vec<RpcImageAttachment>>,
    },
    #[serde(rename = "abort")]
    Abort {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    #[serde(rename = "clear_queue")]
    ClearQueue {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    #[serde(rename = "new_session", rename_all = "camelCase")]
    NewSession {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        parent_session: Option<String>,
    },
    #[serde(rename = "get_state")]
    GetState {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    #[serde(rename = "set_model", rename_all = "camelCase")]
    SetModel {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        provider: String,
        model_id: String,
    },
    #[serde(rename = "cycle_model")]
    CycleModel {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    #[serde(rename = "get_available_models")]
    GetAvailableModels {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    #[serde(rename = "set_thinking_level")]
    SetThinkingLevel {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        level: ModelThinkingLevel,
    },
    #[serde(rename = "cycle_thinking_level")]
    CycleThinkingLevel {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    #[serde(rename = "get_available_thinking_levels")]
    GetAvailableThinkingLevels {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    #[serde(rename = "set_steering_mode")]
    SetSteeringMode {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        mode: QueueMode,
    },
    #[serde(rename = "set_follow_up_mode")]
    SetFollowUpMode {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        mode: QueueMode,
    },
    #[serde(rename = "compact", rename_all = "camelCase")]
    Compact {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        custom_instructions: Option<String>,
    },
    #[serde(rename = "set_auto_compaction")]
    SetAutoCompaction {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        enabled: bool,
    },
    #[serde(rename = "set_auto_retry")]
    SetAutoRetry {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        enabled: bool,
    },
    #[serde(rename = "abort_retry")]
    AbortRetry {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    #[serde(rename = "bash", rename_all = "camelCase")]
    Bash {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        command: String,
        #[specta(optional, type = bool)]
        #[serde(skip_serializing_if = "Option::is_none")]
        exclude_from_context: Option<bool>,
    },
    #[serde(rename = "abort_bash")]
    AbortBash {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    #[serde(rename = "get_session_stats")]
    GetSessionStats {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    #[serde(rename = "export_html", rename_all = "camelCase")]
    ExportHtml {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        output_path: Option<String>,
    },
    #[serde(rename = "switch_session", rename_all = "camelCase")]
    SwitchSession {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        session_path: String,
    },
    #[serde(rename = "fork", rename_all = "camelCase")]
    Fork {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        entry_id: String,
    },
    #[serde(rename = "clone")]
    Clone {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    #[serde(rename = "get_fork_messages")]
    GetForkMessages {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    #[serde(rename = "get_entries")]
    GetEntries {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        since: Option<String>,
    },
    #[serde(rename = "get_tree")]
    GetTree {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    #[serde(rename = "get_last_assistant_text")]
    GetLastAssistantText {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    #[serde(rename = "set_session_name")]
    SetSessionName {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        name: String,
    },
    #[serde(rename = "get_messages")]
    GetMessages {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    #[serde(rename = "get_commands")]
    GetCommands {
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
}

/// Wire schema for `RpcResponse` (all 33 success arms plus error).
#[derive(Serialize, Type)]
#[serde(untagged)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
enum RpcResponse {
    Prompt {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandPrompt)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: PromptDispositionData,
    },
    Steer {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandSteer)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: QueuedDispositionData,
    },
    FollowUp {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandFollowUp)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: QueuedDispositionData,
    },
    Abort {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandAbort)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
    },
    ClearQueue {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandClearQueue)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: ClearedQueueData,
    },
    NewSession {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandNewSession)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: CancelledData,
    },
    GetState {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandGetState)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: Box<RpcSessionState>,
    },
    SetModel {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandSetModel)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: Box<Model>,
    },
    CycleModel {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandCycleModel)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: Option<Box<CycledModelData>>,
    },
    GetAvailableModels {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandGetAvailableModels)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: AvailableModelsData,
    },
    SetThinkingLevel {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandSetThinkingLevel)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
    },
    CycleThinkingLevel {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandCycleThinkingLevel)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: Option<ThinkingLevelData>,
    },
    GetAvailableThinkingLevels {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandGetAvailableThinkingLevels)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: AvailableThinkingLevelsData,
    },
    SetSteeringMode {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandSetSteeringMode)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
    },
    SetFollowUpMode {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandSetFollowUpMode)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
    },
    Compact {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandCompact)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: Box<CompactionResult>,
    },
    SetAutoCompaction {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandSetAutoCompaction)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
    },
    SetAutoRetry {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandSetAutoRetry)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
    },
    AbortRetry {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandAbortRetry)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
    },
    Bash {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandBash)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: Box<BashResult>,
    },
    AbortBash {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandAbortBash)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
    },
    GetSessionStats {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandGetSessionStats)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: Box<SessionStats>,
    },
    ExportHtml {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandExportHtml)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: ExportHtmlData,
    },
    SwitchSession {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandSwitchSession)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: CancelledData,
    },
    Fork {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandFork)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: ForkResultData,
    },
    Clone {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandClone)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: CancelledData,
    },
    GetForkMessages {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandGetForkMessages)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: ForkMessagesData,
    },
    GetEntries {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandGetEntries)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: EntriesData,
    },
    GetTree {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandGetTree)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: TreeData,
    },
    GetLastAssistantText {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandGetLastAssistantText)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: LastAssistantTextData,
    },
    SetSessionName {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandSetSessionName)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
    },
    GetMessages {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandGetMessages)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: MessagesData,
    },
    GetCommands {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        #[specta(type = LiteralCommandGetCommands)]
        command: (),
        #[specta(type = LiteralTrue)]
        success: (),
        data: CommandsData,
    },
    Error {
        #[specta(optional)]
        id: String,
        #[specta(type = LiteralResponse)]
        r#type: (),
        command: String,
        #[specta(type = LiteralFalse)]
        success: (),
        error: String,
    },
}

literal_type!(LiteralCommandPrompt, "\"prompt\"");
literal_type!(LiteralCommandSteer, "\"steer\"");
literal_type!(LiteralCommandFollowUp, "\"follow_up\"");
literal_type!(LiteralCommandAbort, "\"abort\"");
literal_type!(LiteralCommandClearQueue, "\"clear_queue\"");
literal_type!(LiteralCommandNewSession, "\"new_session\"");
literal_type!(LiteralCommandGetState, "\"get_state\"");
literal_type!(LiteralCommandSetModel, "\"set_model\"");
literal_type!(LiteralCommandCycleModel, "\"cycle_model\"");
literal_type!(LiteralCommandGetAvailableModels, "\"get_available_models\"");
literal_type!(LiteralCommandSetThinkingLevel, "\"set_thinking_level\"");
literal_type!(LiteralCommandCycleThinkingLevel, "\"cycle_thinking_level\"");
literal_type!(
    LiteralCommandGetAvailableThinkingLevels,
    "\"get_available_thinking_levels\""
);
literal_type!(LiteralCommandSetSteeringMode, "\"set_steering_mode\"");
literal_type!(LiteralCommandSetFollowUpMode, "\"set_follow_up_mode\"");
literal_type!(LiteralCommandCompact, "\"compact\"");
literal_type!(LiteralCommandSetAutoCompaction, "\"set_auto_compaction\"");
literal_type!(LiteralCommandSetAutoRetry, "\"set_auto_retry\"");
literal_type!(LiteralCommandAbortRetry, "\"abort_retry\"");
literal_type!(LiteralCommandBash, "\"bash\"");
literal_type!(LiteralCommandAbortBash, "\"abort_bash\"");
literal_type!(LiteralCommandGetSessionStats, "\"get_session_stats\"");
literal_type!(LiteralCommandExportHtml, "\"export_html\"");
literal_type!(LiteralCommandSwitchSession, "\"switch_session\"");
literal_type!(LiteralCommandFork, "\"fork\"");
literal_type!(LiteralCommandClone, "\"clone\"");
literal_type!(LiteralCommandGetForkMessages, "\"get_fork_messages\"");
literal_type!(LiteralCommandGetEntries, "\"get_entries\"");
literal_type!(LiteralCommandGetTree, "\"get_tree\"");
literal_type!(
    LiteralCommandGetLastAssistantText,
    "\"get_last_assistant_text\""
);
literal_type!(LiteralCommandSetSessionName, "\"set_session_name\"");
literal_type!(LiteralCommandGetMessages, "\"get_messages\"");
literal_type!(LiteralCommandGetCommands, "\"get_commands\"");
literal_type!(LiteralExtensionUiRequest, "\"extension_ui_request\"");
literal_type!(LiteralExtensionUiResponse, "\"extension_ui_response\"");
literal_type!(LiteralUiSelect, "\"select\"");
literal_type!(LiteralUiConfirm, "\"confirm\"");
literal_type!(LiteralUiInput, "\"input\"");
literal_type!(LiteralUiEditor, "\"editor\"");
literal_type!(LiteralUiNotify, "\"notify\"");
literal_type!(LiteralUiSetStatus, "\"setStatus\"");
literal_type!(LiteralUiSetWidget, "\"setWidget\"");
literal_type!(LiteralUiSetTitle, "\"setTitle\"");
literal_type!(LiteralUiSetEditorText, "\"set_editor_text\"");

/// Wire schema for `RpcExtensionUiRequest` (all 9 extension UI methods).
#[derive(Serialize, Type)]
#[serde(untagged)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
enum RpcExtensionUiRequest {
    Select {
        #[specta(type = LiteralExtensionUiRequest)]
        r#type: (),
        id: String,
        #[specta(type = LiteralUiSelect)]
        method: (),
        title: String,
        options: Vec<String>,
        #[specta(optional, type = u64)]
        #[serde(skip_serializing_if = "Option::is_none")]
        timeout: Option<u64>,
    },
    Confirm {
        #[specta(type = LiteralExtensionUiRequest)]
        r#type: (),
        id: String,
        #[specta(type = LiteralUiConfirm)]
        method: (),
        title: String,
        message: String,
        #[specta(optional, type = u64)]
        #[serde(skip_serializing_if = "Option::is_none")]
        timeout: Option<u64>,
    },
    Input {
        #[specta(type = LiteralExtensionUiRequest)]
        r#type: (),
        id: String,
        #[specta(type = LiteralUiInput)]
        method: (),
        title: String,
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        placeholder: Option<String>,
        #[specta(optional, type = u64)]
        #[serde(skip_serializing_if = "Option::is_none")]
        timeout: Option<u64>,
    },
    Editor {
        #[specta(type = LiteralExtensionUiRequest)]
        r#type: (),
        id: String,
        #[specta(type = LiteralUiEditor)]
        method: (),
        title: String,
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        prefill: Option<String>,
    },
    #[serde(rename_all = "camelCase")]
    Notify {
        #[specta(type = LiteralExtensionUiRequest)]
        r#type: (),
        id: String,
        #[specta(type = LiteralUiNotify)]
        method: (),
        message: String,
        #[specta(optional, type = RpcNotifyType)]
        #[serde(skip_serializing_if = "Option::is_none")]
        notify_type: Option<RpcNotifyType>,
    },
    #[serde(rename_all = "camelCase")]
    SetStatus {
        #[specta(type = LiteralExtensionUiRequest)]
        r#type: (),
        id: String,
        #[specta(type = LiteralUiSetStatus)]
        method: (),
        status_key: String,
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        status_text: Option<String>,
    },
    #[serde(rename_all = "camelCase")]
    SetWidget {
        #[specta(type = LiteralExtensionUiRequest)]
        r#type: (),
        id: String,
        #[specta(type = LiteralUiSetWidget)]
        method: (),
        widget_key: String,
        #[specta(optional, type = Vec<String>)]
        #[serde(skip_serializing_if = "Option::is_none")]
        widget_lines: Option<Vec<String>>,
        #[specta(optional, type = RpcWidgetPlacement)]
        #[serde(skip_serializing_if = "Option::is_none")]
        widget_placement: Option<RpcWidgetPlacement>,
    },
    SetTitle {
        #[specta(type = LiteralExtensionUiRequest)]
        r#type: (),
        id: String,
        #[specta(type = LiteralUiSetTitle)]
        method: (),
        title: String,
    },
    SetEditorText {
        #[specta(type = LiteralExtensionUiRequest)]
        r#type: (),
        id: String,
        #[specta(type = LiteralUiSetEditorText)]
        method: (),
        text: String,
    },
}

/// Wire schema for `RpcExtensionUiResponse` (all 3 dialog answer variants).
#[derive(Serialize, Type)]
#[serde(untagged)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
enum RpcExtensionUiResponse {
    Value {
        #[specta(type = LiteralExtensionUiResponse)]
        r#type: (),
        id: String,
        value: String,
    },
    Confirmed {
        #[specta(type = LiteralExtensionUiResponse)]
        r#type: (),
        id: String,
        confirmed: bool,
    },
    Cancelled {
        #[specta(type = LiteralExtensionUiResponse)]
        r#type: (),
        id: String,
        #[specta(type = LiteralTrue)]
        cancelled: (),
    },
}

#[derive(Serialize, Type)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct JsonAssistantSnapshot {
    #[specta(type = LiteralAssistantRole)]
    role: &'static str,
    #[serde(flatten)]
    message: AssistantMessage,
}

#[derive(Serialize, Type)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct JsonToolCallBlock {
    #[specta(type = LiteralToolCallType)]
    r#type: &'static str,
    #[serde(flatten)]
    call: ToolCall,
}

#[derive(Serialize, Type)]
#[allow(dead_code, reason = "wire schema definition for specta export")]
struct JsonToolResultMessage {
    #[specta(type = LiteralToolResultRole)]
    role: &'static str,
    #[serde(flatten)]
    result: ToolResultMessage,
}

#[derive(Serialize, Type)]
#[serde(tag = "type")]
#[allow(dead_code, reason = "wire schema definition for specta export")]
enum JsonAssistantMessageEvent {
    #[serde(rename = "start")]
    Start,
    #[serde(rename = "text_start", rename_all = "camelCase")]
    TextStart { content_index: usize },
    #[serde(rename = "text_delta", rename_all = "camelCase")]
    TextDelta { content_index: usize, delta: String },
    #[serde(rename = "text_end", rename_all = "camelCase")]
    TextEnd {
        content_index: usize,
        content: String,
    },
    #[serde(rename = "thinking_start", rename_all = "camelCase")]
    ThinkingStart { content_index: usize },
    #[serde(rename = "thinking_delta", rename_all = "camelCase")]
    ThinkingDelta { content_index: usize, delta: String },
    #[serde(rename = "thinking_end", rename_all = "camelCase")]
    ThinkingEnd {
        content_index: usize,
        content: String,
    },
    #[serde(rename = "toolcall_start", rename_all = "camelCase")]
    ToolcallStart {
        content_index: usize,
        id: String,
        tool_name: String,
    },
    #[serde(rename = "toolcall_delta", rename_all = "camelCase")]
    ToolcallDelta { content_index: usize, delta: String },
    #[serde(rename = "toolcall_end", rename_all = "camelCase")]
    ToolcallEnd {
        content_index: usize,
        tool_call: Box<JsonToolCallBlock>,
    },
    #[serde(rename = "done")]
    Done {
        reason: DoneReason,
        message: Box<JsonAssistantSnapshot>,
    },
    #[serde(rename = "error")]
    Error {
        reason: ErrorReason,
        error: Box<JsonAssistantSnapshot>,
    },
}

#[derive(Serialize, Type)]
#[serde(tag = "source", rename_all = "camelCase")]
#[allow(dead_code, reason = "wire schema definition for specta export")]
enum SummarizationRetrySource {
    BranchSummary,
    Compaction { reason: CompactionReason },
}

/// Wire schema for `JsonSessionEvent` (all 23 RPC/JSON-mode events).
#[derive(Serialize, Type)]
#[serde(tag = "type")]
#[allow(dead_code, reason = "wire schema definition for specta export")]
enum JsonSessionEvent {
    #[serde(rename = "agent_start")]
    AgentStart,
    #[serde(rename = "agent_end", rename_all = "camelCase")]
    AgentEnd {
        messages: Vec<AgentMessage>,
        will_retry: bool,
    },
    #[serde(rename = "turn_start")]
    TurnStart,
    #[serde(rename = "turn_end", rename_all = "camelCase")]
    TurnEnd {
        message: Box<AgentMessage>,
        tool_results: Vec<JsonToolResultMessage>,
    },
    #[serde(rename = "message_start")]
    MessageStart { message: Box<AgentMessage> },
    #[serde(rename = "message_update", rename_all = "camelCase")]
    MessageUpdate {
        usage: Usage,
        assistant_message_event: Box<JsonAssistantMessageEvent>,
    },
    #[serde(rename = "message_end")]
    MessageEnd { message: Box<AgentMessage> },
    #[serde(rename = "tool_execution_start", rename_all = "camelCase")]
    ToolExecutionStart {
        tool_call_id: String,
        tool_name: String,
        args: Value,
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        parent_tool_call_id: Option<String>,
    },
    #[serde(rename = "tool_execution_update", rename_all = "camelCase")]
    ToolExecutionUpdate {
        tool_call_id: String,
        tool_name: String,
        args: Value,
        partial_result: Box<AgentToolResult>,
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        parent_tool_call_id: Option<String>,
    },
    #[serde(rename = "tool_execution_end", rename_all = "camelCase")]
    ToolExecutionEnd {
        tool_call_id: String,
        tool_name: String,
        result: Box<AgentToolResult>,
        is_error: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        duration_ms: Option<u64>,
        #[specta(optional, type = String)]
        #[serde(skip_serializing_if = "Option::is_none")]
        parent_tool_call_id: Option<String>,
    },
    #[serde(rename = "auto_retry_start", rename_all = "camelCase")]
    AutoRetryStart {
        attempt: u32,
        max_attempts: u32,
        delay_ms: u64,
        error_message: String,
    },
    #[serde(rename = "auto_retry_end", rename_all = "camelCase")]
    AutoRetryEnd {
        success: bool,
        attempt: u32,
        #[serde(skip_serializing_if = "Option::is_none")]
        final_error: Option<String>,
    },
    #[serde(rename = "entry_appended")]
    EntryAppended { entry: Map<String, Value> },
    #[serde(rename = "thinking_level_changed")]
    ThinkingLevelChanged { level: ModelThinkingLevel },
    #[serde(rename = "compaction_start")]
    CompactionStart { reason: CompactionReason },
    #[serde(rename = "compaction_end", rename_all = "camelCase")]
    CompactionEnd {
        reason: CompactionReason,
        #[serde(skip_serializing_if = "Option::is_none")]
        result: Option<Box<CompactionResult>>,
        aborted: bool,
        will_retry: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        error_message: Option<String>,
    },
    #[serde(rename = "summarization_retry_scheduled", rename_all = "camelCase")]
    SummarizationRetryScheduled {
        attempt: u32,
        max_attempts: u32,
        delay_ms: f64,
        error_message: String,
    },
    #[serde(rename = "summarization_retry_attempt_start")]
    SummarizationRetryAttemptStart(SummarizationRetrySource),
    #[serde(rename = "summarization_retry_finished")]
    SummarizationRetryFinished,
    #[serde(rename = "session_info_changed")]
    SessionInfoChanged {
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    #[serde(rename = "queue_update", rename_all = "camelCase")]
    QueueUpdate {
        steering: Vec<String>,
        follow_up: Vec<String>,
    },
    #[serde(rename = "bash_execution_update")]
    BashExecutionUpdate {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        delta: String,
    },
    #[serde(rename = "agent_settled")]
    AgentSettled { aborted: bool },
}
