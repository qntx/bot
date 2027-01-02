//! Typed host options.

use std::path::PathBuf;
use std::sync::Arc;

use ovo_ai::types::model::ModelThinkingLevel;
use secrecy::SecretString;

/// Registers one provider in a model registry under construction.
pub type ProviderRegistration =
    Arc<dyn Fn(&ovo_ai::models::Models) -> Result<(), String> + Send + Sync>;

/// How the initial session is selected.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SessionMode {
    /// Create a persisted session.
    #[default]
    Create,
    /// Continue the most recent session of the working directory.
    Continue,
    /// Open a session path or id.
    Open(String),
    /// Open an exact project-local session id or create it when absent.
    ExactId(String),
    /// Fork a local or cross-project session by path or id into the current project.
    Fork(String),
    /// Keep the session in memory only.
    InMemory,
}

/// Session selection options.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct SessionOptions {
    /// Which session to open.
    pub mode: SessionMode,
    /// A custom session directory override.
    pub directory: Option<String>,
    /// Explicit session id for new, forked, or in-memory sessions.
    pub session_id: Option<String>,
    /// Initial session display name normalized before persistence.
    pub name: Option<String>,
}

/// Model selection options.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct ModelSelection {
    /// Provider constraint.
    pub provider: Option<String>,
    /// Model pattern, optionally with a thinking-level suffix.
    pub pattern: Option<String>,
    /// Runtime-only API key override.
    pub api_key: Option<SecretString>,
    /// Explicit thinking level.
    pub thinking: Option<ModelThinkingLevel>,
    /// Model-scope patterns.
    pub scope_patterns: Option<Vec<String>>,
}

impl std::fmt::Debug for ModelSelection {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ModelSelection")
            .field("provider", &self.provider)
            .field("pattern", &self.pattern)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("thinking", &self.thinking)
            .field("scope_patterns", &self.scope_patterns)
            .finish()
    }
}

/// Tool selection options.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct ToolSelection {
    /// Tool names or modifiers; `None` uses the default selection.
    pub entries: Option<Vec<String>>,
    /// Disable all tools.
    pub none: bool,
    /// Disable built-in tools while keeping contributed extension tools active.
    pub no_builtin: bool,
    /// Tools excluded after selection.
    pub exclude: Vec<String>,
}

/// Resource selection options.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct ResourceSelection {
    /// Disable context-file discovery.
    pub no_context_files: bool,
    /// Replacement system prompt input.
    pub system_prompt: Option<String>,
    /// System-prompt additions.
    pub append_system_prompt: Vec<String>,
    /// Additional skill paths.
    pub skill_paths: Vec<String>,
    /// Disable discovered skills.
    pub no_skills: bool,
    /// Additional prompt-template paths.
    pub prompt_template_paths: Vec<String>,
    /// Disable discovered prompt templates.
    pub no_prompt_templates: bool,
}

/// Typed options for starting one host session.
/// Extensions to load and disabled built-ins.
#[derive(Clone)]
#[non_exhaustive]
pub struct HostOptions {
    /// Working directory of the process.
    pub working_dir: PathBuf,
    /// Agent directory.
    pub agent_dir: ovo_config::AgentDir,
    /// Project-trust override.
    pub trust_override: Option<bool>,
    /// Session selection.
    pub session: SessionOptions,
    /// Model selection.
    pub model: ModelSelection,
    /// Tool selection.
    pub tools: ToolSelection,
    /// Resource selection.
    pub resources: ResourceSelection,
    /// Clock and id sources shared with the session store.
    pub sources: Arc<dyn ovo_session::Sources>,
    /// Host-scoped credential command runner. Cloned options share shutdown.
    pub command_runner: Arc<ovo_ai::auth::resolve::ProcessCommandRunner>,
    /// Providers registered after the built-in registry is created.
    pub providers: Vec<ProviderRegistration>,
    /// Override the remote `pi.dev` model catalog service base URL.
    pub catalog_base_url: Option<String>,
    /// Opt-in Google AI Ultra OAuth client credentials. When `None`, the
    /// `google-ai-ultra` provider is omitted from the registry.
    pub google_ai_ultra: Option<ovo_ai::providers::GoogleAiUltraClient>,
    /// In-process extensions to load for the session runtime.
    pub extensions: Vec<Arc<dyn ovo_ext::Extension>>,
    /// Built-in extension identifiers to skip before invoking their factories.
    pub disabled_extensions: Vec<String>,
    /// Pending long CLI flags resolved against winning extension registrations
    /// before `session_start`.
    pub extension_flags: Vec<ovo_ext::PendingFlag>,
    /// Host interaction mode exposed to extension contexts.
    pub mode: ovo_ext::Mode,
    /// Interactive UI bridge (forced to [`ovo_ext::NoopUi`] in `Print`/`Json` modes).
    pub ui: Arc<dyn ovo_ext::ExtensionUi>,
}

impl HostOptions {
    /// Create default options for one working directory and agent directory.
    #[must_use]
    pub fn new(
        working_dir: PathBuf,
        agent_dir: ovo_config::AgentDir,
        sources: Arc<dyn ovo_session::Sources>,
    ) -> Self {
        Self {
            working_dir,
            agent_dir,
            trust_override: None,
            session: SessionOptions::default(),
            model: ModelSelection::default(),
            tools: ToolSelection::default(),
            resources: ResourceSelection::default(),
            sources,
            command_runner: Arc::default(),
            providers: Vec::new(),
            catalog_base_url: None,
            google_ai_ultra: None,
            extensions: Vec::new(),
            disabled_extensions: Vec::new(),
            extension_flags: Vec::new(),
            mode: ovo_ext::Mode::default(),
            ui: Arc::new(ovo_ext::NoopUi),
        }
    }
}

impl std::fmt::Debug for HostOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HostOptions")
            .field("working_dir", &self.working_dir)
            .field("agent_dir", &self.agent_dir)
            .field("trust_override", &self.trust_override)
            .field("session", &self.session)
            .field("model", &self.model)
            .field("tools", &self.tools)
            .field("resources", &self.resources)
            .field("has_google_ai_ultra", &self.google_ai_ultra.is_some())
            .finish_non_exhaustive()
    }
}
