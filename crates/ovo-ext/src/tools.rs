//! Extension tool definitions, loadout shaping, and call/result hook types.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use ovo_agent::{
    AgentTool, AgentToolCallOutcome, AgentToolResult, ToolCallRequest, ToolExecutionMode, ToolRun,
};
use ovo_ai::provider::BoxFuture;
use ovo_ai::types::content::UserContentBlock;
use ovo_ai::types::tool::Tool;
use ovo_ai::types::usage::Usage;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::{ExtensionContext, ExtensionError};

/// How a registered extension tool is exposed to the model and tool loaders.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ToolExposure {
    /// Declared directly to the model when active.
    #[default]
    Direct,
    /// Callable programmatically from codemode scripts.
    Codemode,
    /// Deferred until explicitly activated or discovered.
    Deferred,
    /// Hidden from model declarations.
    Hidden,
    /// Declared to the model without direct codemode exposure.
    ModelOnly,
}

/// Optional namespace metadata grouping related extension tools.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolNamespace {
    /// Primary namespace identifier.
    pub name: String,
    /// Alternative namespace aliases.
    pub aliases: Vec<String>,
    /// Short namespace description.
    pub description: Option<String>,
    /// Usage instructions for tools in this namespace.
    pub instructions: Option<String>,
}

/// Optional MCP-style safety and idempotency hints on a tool definition.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ToolAnnotations {
    /// Tool does not modify external state.
    pub read_only_hint: Option<bool>,
    /// Tool may perform destructive updates.
    pub destructive_hint: Option<bool>,
    /// Repeated calls with identical arguments have no extra effect.
    pub idempotent_hint: Option<bool>,
    /// Tool interacts with an open/external world.
    pub open_world_hint: Option<bool>,
}

/// Read-only view of a tool presented to `prepare_loadout` hooks.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoadoutTool {
    /// Tool name.
    pub name: String,
    /// Current model-facing description.
    pub description: String,
    /// Declared exposure mode.
    pub exposure: ToolExposure,
}

/// Per-loadout description rewrites and hidden tool declarations.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LoadoutUpdate {
    /// Replacement model-facing descriptions keyed by tool name.
    pub descriptions: BTreeMap<String, String>,
    /// Tool names whose declarations should be omitted from model requests.
    pub hidden_declarations: Vec<String>,
}

/// Hook invoked when assembling a model-facing tool loadout.
pub type PrepareLoadoutFn = Arc<dyn Fn(&[LoadoutTool]) -> LoadoutUpdate + Send + Sync>;

/// Callback receiving partial results from a nested tool call.
pub type ToolUpdateCallback = Arc<dyn Fn(&AgentToolResult) + Send + Sync>;

/// Options passed to [`ExtensionToolContext::execute_tool`].
#[derive(Clone, Default)]
pub struct ExecuteToolOptions {
    /// Optional cancellation signal for this nested call.
    pub signal: Option<CancellationToken>,
    /// Optional callback receiving partial tool updates.
    pub on_update: Option<ToolUpdateCallback>,
}

impl fmt::Debug for ExecuteToolOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExecuteToolOptions")
            .field("has_signal", &self.signal.is_some())
            .field("has_on_update", &self.on_update.is_some())
            .finish()
    }
}

/// Host backing for nested tool execution from inside an [`ExtensionTool`].
pub trait NestedToolHost: Send + Sync {
    /// Callable tool declarations visible to the invoking tool.
    fn tools(&self) -> Vec<Tool>;

    /// Execute `name` on behalf of `caller_id`, allocating `<caller_id>/<n>`.
    fn execute_tool(
        &self,
        caller_id: String,
        parent_signal: CancellationToken,
        name: String,
        args: Value,
        options: ExecuteToolOptions,
    ) -> BoxFuture<'_, Result<AgentToolCallOutcome, ExtensionError>>;
}

/// Per-invocation context passed to [`ExtensionTool::execute`].
#[derive(Clone)]
pub struct ExtensionToolContext {
    extension: ExtensionContext,
    caller_id: String,
    signal: CancellationToken,
    nested: Option<Arc<dyn NestedToolHost>>,
}

impl fmt::Debug for ExtensionToolContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExtensionToolContext")
            .field("extension", &self.extension)
            .field("caller_id", &self.caller_id)
            .field("cancelled", &self.signal.is_cancelled())
            .field("has_nested", &self.nested.is_some())
            .finish()
    }
}

impl ExtensionToolContext {
    /// Bind a live [`ExtensionContext`] to a specific tool call identifier.
    #[must_use]
    pub fn new(extension: ExtensionContext, caller_id: String) -> Self {
        Self {
            extension,
            caller_id,
            signal: CancellationToken::new(),
            nested: None,
        }
    }

    /// Bind the parent tool call's cancellation token to this context.
    #[must_use]
    pub fn with_signal(mut self, signal: CancellationToken) -> Self {
        self.signal = signal;
        self
    }

    /// Cancellation token for the invoking tool call.
    #[must_use]
    pub const fn signal(&self) -> &CancellationToken {
        &self.signal
    }

    /// Attach nested tool execution backing to this context.
    #[must_use]
    pub fn with_nested(mut self, nested: Arc<dyn NestedToolHost>) -> Self {
        self.nested = Some(nested);
        self
    }

    /// The owning extension context.
    #[must_use]
    pub const fn extension(&self) -> &ExtensionContext {
        &self.extension
    }

    /// Provider tool-call identifier for this invocation.
    #[must_use]
    pub fn caller_id(&self) -> &str {
        &self.caller_id
    }

    /// Callable tool declarations available to nested calls.
    #[must_use]
    pub fn tools(&self) -> Vec<Tool> {
        self.nested
            .as_ref()
            .map_or_else(Vec::new, |host| host.tools())
    }

    /// Execute a nested tool call through validation, hooks, and bounded recording.
    ///
    /// # Errors
    /// Returns [`ExtensionError::StaleContext`] once retired, or
    /// [`ExtensionError::Unsupported`] when no nested host is attached.
    pub async fn execute_tool(
        &self,
        name: &str,
        args: Value,
        options: ExecuteToolOptions,
    ) -> Result<AgentToolCallOutcome, ExtensionError> {
        if !self.extension.is_live() {
            return Err(ExtensionError::StaleContext);
        }
        let Some(host) = &self.nested else {
            return Err(ExtensionError::Unsupported);
        };
        host.execute_tool(
            self.caller_id.clone(),
            self.signal.clone(),
            name.to_owned(),
            args,
            options,
        )
        .await
    }
}

/// Executable tool contributed by an extension, receiving [`ExtensionToolContext`].
pub trait ExtensionTool: Send + Sync + 'static {
    /// Model-facing declaration (name, description, parameters).
    fn tool(&self) -> &Tool;

    /// Human-readable label for display.
    fn label(&self) -> &str;

    /// Optional execution-mode override.
    fn execution_mode(&self) -> Option<ToolExecutionMode> {
        None
    }

    /// Optional JSON Schema describing `structured_content`.
    fn output_schema(&self) -> Option<&Map<String, Value>> {
        None
    }

    /// Normalize raw arguments before schema validation.
    fn prepare_arguments(&self, arguments: Map<String, Value>) -> Map<String, Value> {
        arguments
    }

    /// Start executing one validated tool call.
    fn execute(&self, call: ToolCallRequest, ctx: ExtensionToolContext) -> ToolRun;
}

struct AgentToolAdapter(Arc<dyn AgentTool>);

impl ExtensionTool for AgentToolAdapter {
    fn tool(&self) -> &Tool {
        self.0.tool()
    }

    fn label(&self) -> &str {
        self.0.label()
    }

    fn execution_mode(&self) -> Option<ToolExecutionMode> {
        self.0.execution_mode()
    }

    fn output_schema(&self) -> Option<&Map<String, Value>> {
        self.0.output_schema()
    }

    fn prepare_arguments(&self, arguments: Map<String, Value>) -> Map<String, Value> {
        self.0.prepare_arguments(arguments)
    }

    fn execute(&self, call: ToolCallRequest, _ctx: ExtensionToolContext) -> ToolRun {
        self.0.execute(call)
    }
}

/// Full extension tool declaration including prompt metadata and loadout hooks.
#[derive(Clone)]
pub struct ToolDefinition {
    /// Tool implementation.
    pub tool: Arc<dyn ExtensionTool>,
    /// Optional single-line snippet for the system prompt tool list.
    pub prompt_snippet: Option<String>,
    /// Optional guideline bullets added when the tool is active.
    pub prompt_guidelines: Vec<String>,
    /// Exposure mode for model declarations and tool loaders.
    pub exposure: ToolExposure,
    /// Optional namespace grouping metadata.
    pub namespace: Option<ToolNamespace>,
    /// Optional safety/idempotency annotations.
    pub annotations: Option<ToolAnnotations>,
    /// Whether the tool is activated by default.
    pub default_active: bool,
    /// Optional hook that shapes model-facing declarations for a loadout.
    pub prepare_loadout: Option<PrepareLoadoutFn>,
}

impl fmt::Debug for ToolDefinition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolDefinition")
            .field("name", &self.tool.tool().name)
            .field("exposure", &self.exposure)
            .field("default_active", &self.default_active)
            .finish_non_exhaustive()
    }
}

impl ToolDefinition {
    /// Wrap a plain [`AgentTool`] with default extension tool metadata.
    #[must_use]
    pub fn from_agent_tool(tool: Arc<dyn AgentTool>) -> Self {
        Self::new(Arc::new(AgentToolAdapter(tool)))
    }

    /// Construct a definition around an [`ExtensionTool`] with default metadata.
    #[must_use]
    pub fn new(tool: Arc<dyn ExtensionTool>) -> Self {
        Self {
            tool,
            prompt_snippet: None,
            prompt_guidelines: Vec::new(),
            exposure: ToolExposure::Direct,
            namespace: None,
            annotations: None,
            default_active: true,
            prepare_loadout: None,
        }
    }

    /// Model-facing tool name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.tool.tool().name
    }
}

/// Payload passed to `tool_call` handlers before tool execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolCallEvent {
    /// Tool name being invoked.
    pub tool_name: String,
    /// Tool call identifier (`<parent>/<n>` for nested calls).
    pub tool_call_id: String,
    /// Parent tool call identifier when invoked from another tool.
    pub parent_tool_call_id: Option<String>,
    /// Validated arguments (mutable across handlers without revalidation).
    pub input: Value,
}

/// Decision returned by a `tool_call` handler.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ToolCallDecision {
    /// Permit execution with the current arguments.
    Allow,
    /// Replace arguments for downstream handlers and execution.
    Mutate(Value),
    /// Block execution without running the tool or emitting `tool_result`.
    Block {
        /// Optional error reason returned to the model.
        reason: Option<String>,
        /// Optional hint to stop the run after this batch.
        terminate: bool,
    },
}

/// Payload passed to `tool_result` handlers after tool execution.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolResultEvent {
    /// Tool call identifier.
    pub tool_call_id: String,
    /// Parent tool call identifier when invoked from another tool.
    pub parent_tool_call_id: Option<String>,
    /// Tool name.
    pub tool_name: String,
    /// Final arguments passed to the tool.
    pub input: Value,
    /// Result content blocks.
    pub content: Vec<UserContentBlock>,
    /// Optional structured details.
    pub details: Option<Value>,
    /// Optional machine-readable structured content.
    pub structured_content: Option<Value>,
    /// Whether the execution returned an error.
    pub is_error: bool,
    /// Optional tool usage accounting.
    pub usage: Option<Usage>,
    /// Optional terminate hint.
    pub terminate: Option<bool>,
}

/// Field-wise rewrite returned by a `tool_result` handler.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolResultEdit {
    /// Replacement content blocks. Replacing content without `structured_content`
    /// clears stale `structured_content`.
    pub content: Option<Vec<UserContentBlock>>,
    /// Replacement details.
    pub details: Option<Value>,
    /// Replacement structured content.
    pub structured_content: Option<Value>,
    /// Replacement error flag.
    pub is_error: Option<bool>,
    /// Replacement usage accounting.
    pub usage: Option<Usage>,
    /// Replacement terminate hint.
    pub terminate: Option<bool>,
}
