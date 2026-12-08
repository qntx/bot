//! Print-mode session runtime (`sdk.ts` + `AgentSession`).

pub mod compaction;
pub mod events;

use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context as TaskContext, Poll};

pub use compaction::{CompactError, CompactionRun};
pub use events::SessionEvent;
use futures::FutureExt;
use futures::channel::oneshot;
use futures::future::{BoxFuture, Shared as SharedFuture};
use futures::stream::Stream;
use ovo_agent::{Agent, AgentEvent, AgentListener, AgentMessage, AgentOptions, QueueMode, Spawn};
use ovo_ai::cost::clamp_thinking_level;
use ovo_ai::identity::ClientIdentity;
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::overflow::is_context_overflow;
use ovo_ai::retry::is_retryable_assistant_error;
use ovo_ai::transcript::get_current_system_message;
use ovo_ai::types::content::{
    StopReason, TextContent, TextOrBlocks, TextOrBlocksWithImages, UserContentBlock,
};
use ovo_ai::types::message::{AssistantMessage, SystemMessage, UserMessage};
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use ovo_session::{NewEntry, SessionManager, Sources};
use ovo_tools::{Executor, ToolContext};
use serde_json::{Map, Value};
use tokio::sync::mpsc;

use crate::system_prompt::{
    SystemPromptOptions, build_system_prompt, build_system_prompt_sections,
    diff_system_prompt_sections,
};
use crate::tools::{
    ToolRegistry, ToolsOption, default_tool_modifiers, restored_tool_names, selected_tool_names,
    uses_default_tools,
};
use crate::writer::{SessionWriter, message_entry};

/// The active tool set produced by `apply_tool_loadout`.
type ActiveTools = Vec<Arc<dyn ovo_agent::AgentTool>>;

/// Runtime construction inputs.
#[non_exhaustive]
pub struct RuntimeOptions {
    /// Absolute working directory.
    pub cwd: PathBuf,
    /// Model registry.
    pub models: Arc<ovo_ai::models::Models>,
    /// Explicitly selected model.
    pub model: Option<Model>,
    /// Explicitly selected thinking level, `off` included.
    pub thinking_level: Option<ModelThinkingLevel>,
    /// Tool selection.
    pub tools: ToolsOption,
    /// `--exclude-tools` denylist entries (sdk.ts L280-L294).
    pub exclude_tools: Vec<String>,
    /// Scoped models from `--models`/`enabledModels` (main.ts L527-L548).
    pub scoped_models: Vec<crate::model::ScopedModel>,
    /// The session-cwd settings manager — upstream passes it into
    /// createAgentSession and reads the getters where it uses them.
    pub settings: ovo_config::SettingsManager,
    /// Home directory for `shellPath` tilde expansion (environment, not a
    /// setting).
    pub home: PathBuf,
    /// Tool process executor.
    pub executor: Arc<dyn Executor>,
    /// Async task spawner.
    pub spawner: Arc<dyn Spawn>,
    /// Clock/id source shared with the session store.
    pub sources: Arc<dyn Sources>,
    /// Package directory used in prompt documentation paths.
    pub package_dir: PathBuf,
    /// Client identity for provider requests.
    pub identity: Option<ClientIdentity>,
    /// Project context files for the system prompt.
    pub context_files: Vec<crate::resources::context::ContextFile>,
    /// Custom system prompt replacing the preamble (empty-none semantics
    /// resolved by the resource loader already).
    pub custom_prompt: Option<String>,
    /// Append-system-prompt pieces joined with `\n\n`.
    pub append_system_prompt: String,
    /// Loaded skills: model-invocable ones render in the system prompt,
    /// every one expands `/skill:<name>` commands.
    pub skills: Vec<crate::resources::skills::Skill>,
    /// Loaded prompt templates for `/template` expansion.
    pub prompt_templates: Vec<crate::resources::templates::PromptTemplate>,
}

impl std::fmt::Debug for RuntimeOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RuntimeOptions")
            .field("cwd", &self.cwd)
            .field("model", &self.model)
            .field("thinking_level", &self.thinking_level)
            .field("tools", &self.tools)
            .field("package_dir", &self.package_dir)
            .field("identity", &self.identity)
            .finish_non_exhaustive()
    }
}

impl RuntimeOptions {
    /// Construct options with defaults: default tools, no explicit model,
    /// thinking override, inline key, or identity.
    #[must_use]
    pub fn new(
        cwd: PathBuf,
        models: Arc<ovo_ai::models::Models>,
        settings: ovo_config::SettingsManager,
        executor: Arc<dyn Executor>,
        spawner: Arc<dyn Spawn>,
        sources: Arc<dyn Sources>,
        package_dir: PathBuf,
    ) -> Self {
        Self {
            cwd,
            models,
            model: None,
            thinking_level: None,
            tools: ToolsOption::Default,
            exclude_tools: Vec::new(),
            scoped_models: Vec::new(),
            settings,
            home: PathBuf::new(),
            executor,
            spawner,
            sources,
            package_dir,
            identity: None,
            context_files: Vec::new(),
            custom_prompt: None,
            append_system_prompt: String::new(),
            skills: Vec::new(),
            prompt_templates: Vec::new(),
        }
    }
}

/// `SettingsManager` is shared across the runtime's async tasks, so it
/// must be thread-safe; this static assert fails to compile otherwise.
#[cfg(test)]
mod settings_thread_safety {
    #[test]
    fn settings_manager_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ovo_config::SettingsManager>();
    }
}

/// Runtime construction failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CreateError {
    /// The working directory or tool context is invalid.
    #[error("{0}")]
    ToolContext(#[from] ovo_tools::ToolContextError),
    /// Tool selection failed.
    #[error("{0}")]
    Tools(#[from] crate::tools::ToolsError),
    /// Writer thread creation failed.
    #[error("failed to spawn session writer: {0}")]
    WriterSpawn(#[source] std::io::Error),
    /// Initial session persistence failed.
    #[error("{0}")]
    Persist(#[from] crate::writer::WriteError),
    /// Model availability lookup failed.
    #[error("{0}")]
    Model(#[from] crate::model::ModelError),
}

/// Prompt preflight failure.
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PromptError {
    /// No model is selected.
    #[error("{}", crate::model::format_no_model_selected_message(package_dir))]
    NoModel {
        /// Package directory used in the help paths.
        package_dir: PathBuf,
    },
    /// The provider has no configured authentication.
    #[error(
        "{}",
        crate::model::format_no_api_key_found_message(provider, package_dir)
    )]
    NoAuth {
        /// Provider requiring authentication.
        provider: String,
        /// Package directory used in the help paths.
        package_dir: PathBuf,
    },
    /// Another prompt is active.
    #[error(
        "Agent is already processing. Specify streamingBehavior ('steer' or 'followUp') to queue the message."
    )]
    AlreadyRunning,
    /// Manual compaction is active.
    #[error(
        "Cannot submit a prompt while compaction is in progress. Wait for compaction to finish and retry."
    )]
    Compacting,
    /// A prior session write failed and the run cannot safely continue.
    #[error("{0}")]
    Persist(crate::writer::WriteError),
    /// The agent rejected prompt startup.
    #[error("agent prompt failed")]
    Agent,
    /// The auth probe itself failed — upstream surfaces the check error
    /// when the configured-providers snapshot is built rather than reading
    /// it as "no key" (model-runtime.ts hasConfiguredAuth never swallows).
    #[error("{0}")]
    AuthProbe(String),
}

#[derive(Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "active/abort/settled/compaction are independent runtime latches rather than exclusive states"
)]
pub(crate) struct MutableState {
    active_sender: Option<mpsc::Sender<SessionEvent>>,
    active: bool,
    abort_requested: bool,
    retry_attempt: u32,
    retry_cancel: Option<Arc<tokio::sync::Notify>>,
    settled: Option<Settled>,
    persist_error: Option<crate::writer::WriteError>,
    overflow_recovery_attempted: bool,
    run_last_assistant: Option<AssistantMessage>,
    compaction_token: Option<tokio_util::sync::CancellationToken>,
    manual_compaction_active: bool,
    manual_compaction_sender: Option<mpsc::Sender<SessionEvent>>,
    manual_compaction_settled: Option<Settled>,
}

/// Completion of one post-run loop; every waiter is woken.
///
/// Dropping the [`oneshot::Sender`] the loop holds also resolves every
/// waiter, which is deliberate: if the loop task is dropped before it
/// sends, `abort()` must not hang.
#[derive(Clone)]
struct Settled(SharedFuture<oneshot::Receiver<()>>);

impl Settled {
    fn new() -> (oneshot::Sender<()>, Self) {
        let (sender, receiver) = oneshot::channel();
        (sender, Self(receiver.shared()))
    }

    async fn wait(self) {
        self.0.await.unwrap_or_default();
    }
}

/// `retry` settings snapshot (agent-session.ts L1293/L3989): the automatic
/// retry switch, attempt cap, backoff base, and ceiling.
#[derive(Clone, Copy, Debug)]
struct RetryConfig {
    enabled: bool,
    max_retries: u32,
    base_delay_ms: u64,
    max_agent_delay_ms: u64,
}

pub(crate) struct Shared {
    writer: Arc<SessionWriter>,
    state: Mutex<MutableState>,
    agent: Mutex<Option<Arc<Agent>>>,
    context_window: u64,
    retry: RetryConfig,
    compaction: crate::compaction::CompactionOptions,
    current_model: Mutex<Option<Model>>,
    stream_fn: Mutex<Option<Arc<dyn ovo_agent::StreamFn>>>,
    base_stream_options: Mutex<Option<SimpleStreamOptions>>,
    sources: Arc<dyn Sources>,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, MutableState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    async fn emit(&self, event: SessionEvent) {
        let (active_sender, manual_sender) = {
            let state = self.lock();
            (
                state.active_sender.clone(),
                state.manual_compaction_sender.clone(),
            )
        };
        for sender in <[_; 2]>::from((active_sender, manual_sender))
            .into_iter()
            .flatten()
        {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "the event channel may close when its run drops the receiver mid-stream; the runtime must keep emitting"
            )]
            let _ = sender.send(event.clone()).await;
        }
    }

    async fn append(
        &self,
        entry: NewEntry,
    ) -> Result<Vec<Map<String, Value>>, crate::writer::WriteError> {
        let result = self.writer.append(entry).await;
        if let Err(error) = &result {
            self.lock().persist_error = Some(error.clone());
            if let Some(agent) = self
                .agent
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref()
            {
                agent.abort();
            }
        }
        result
    }
}

struct Listener {
    shared: Arc<Shared>,
}

impl Listener {
    fn retryable_assistant(
        messages: &[AgentMessage],
        context_window: u64,
        attempt: u32,
        aborted: bool,
        retry: RetryConfig,
    ) -> bool {
        if aborted || !retry.enabled || attempt >= retry.max_retries {
            return false;
        }
        let Some(assistant) = messages.iter().rev().find_map(|message| match message {
            AgentMessage::Assistant(assistant) => Some(assistant.as_ref()),
            _ => None,
        }) else {
            return false;
        };
        !is_context_overflow(assistant, Some(context_window))
            && is_retryable_assistant_error(assistant)
    }
}

impl Listener {
    fn complete_retry(&self, assistant: &AssistantMessage) -> Option<u32> {
        let mut state = self.shared.lock();
        let retry_success = if assistant.stop_reason != StopReason::Error && state.retry_attempt > 0
        {
            let attempt = state.retry_attempt;
            state.retry_attempt = 0;
            Some(attempt)
        } else {
            None
        };
        drop(state);
        retry_success
    }

    async fn handle_event(&self, event: &AgentEvent) {
        if matches!(event, AgentEvent::MessageStart { message } if matches!(message, AgentMessage::User(_)))
        {
            self.shared.lock().overflow_recovery_attempted = false;
        }
        if let AgentEvent::AgentEnd { messages } = event {
            let (attempt, aborted) = {
                let state = self.shared.lock();
                (state.retry_attempt, state.abort_requested)
            };
            // The retry predicate needs the model context window. The
            // current agent message metadata is enough for ordinary
            // provider errors; when the model differs the post-run loop
            // remains authoritative.
            let will_retry = Self::retryable_assistant(
                messages,
                self.shared.context_window,
                attempt,
                aborted,
                self.shared.retry,
            );
            self.shared
                .emit(SessionEvent::AgentEnd {
                    messages: messages.clone(),
                    will_retry,
                })
                .await;
        } else if let Some(forwarded) = SessionEvent::from_agent(event) {
            self.shared.emit(forwarded).await;
        }

        let AgentEvent::MessageEnd { message } = event else {
            return;
        };
        if matches!(message, AgentMessage::Assistant(assistant) if !matches!(assistant.stop_reason, StopReason::Error | StopReason::Length))
        {
            self.shared.lock().overflow_recovery_attempted = false;
        }
        drop(self.shared.append(message_entry(message)).await);
        if let AgentMessage::Assistant(assistant) = message {
            self.shared.lock().run_last_assistant = Some(assistant.as_ref().clone());
            let retry_success = self.complete_retry(assistant);
            if let Some(attempt) = retry_success {
                self.shared
                    .emit(SessionEvent::AutoRetryEnd {
                        success: true,
                        attempt,
                        final_error: None,
                    })
                    .await;
            }
        }
    }
}

impl AgentListener for Listener {
    fn on_event<'a>(&'a self, event: &'a AgentEvent) -> BoxFuture<'a, ()> {
        Box::pin(self.handle_event(event))
    }
}

/// Event stream of one prompt. It closes after [`SessionEvent::AgentSettled`].
pub struct PromptRun {
    receiver: mpsc::Receiver<SessionEvent>,
    /// Skill expansion failure of this prompt, as `(skill file, message)`;
    /// print mode writes it as `Extension error (<path>): <message>`.
    pub expansion_error: Option<(PathBuf, String)>,
}

impl std::fmt::Debug for PromptRun {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("PromptRun").finish_non_exhaustive()
    }
}

impl Stream for PromptRun {
    type Item = SessionEvent;

    fn poll_next(
        mut self: Pin<&mut Self>,
        context: &mut TaskContext<'_>,
    ) -> Poll<Option<Self::Item>> {
        self.receiver.poll_recv(context)
    }
}

/// Print-mode runtime; share it in an `Arc` when prompting and aborting
/// concurrently.
pub struct SessionRuntime {
    agent: Arc<Agent>,
    shared: Arc<Shared>,
    models: Arc<ovo_ai::models::Models>,
    spawner: Arc<dyn Spawn>,
    sources: Arc<dyn Sources>,
    package_dir: PathBuf,
    active_tools: Mutex<Vec<String>>,
    system_base: Mutex<SystemPromptOptions>,
    skills: Vec<crate::resources::skills::Skill>,
    prompt_templates: Vec<crate::resources::templates::PromptTemplate>,
    session_id: String,
    session_file: Option<PathBuf>,
    model_fallback_message: Option<String>,
    model: Mutex<Option<Model>>,
}

impl std::fmt::Debug for SessionRuntime {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionRuntime")
            .field("session_id", &self.session_id)
            .field("session_file", &self.session_file)
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

fn thinking_from_wire(level: &str) -> ModelThinkingLevel {
    match level {
        "minimal" => ModelThinkingLevel::Minimal,
        "low" => ModelThinkingLevel::Low,
        "medium" => ModelThinkingLevel::Medium,
        "high" => ModelThinkingLevel::High,
        "xhigh" => ModelThinkingLevel::Xhigh,
        "max" => ModelThinkingLevel::Max,
        _ => ModelThinkingLevel::Off,
    }
}

#[expect(
    clippy::match_same_arms,
    reason = "ovo_ai::ModelThinkingLevel is #[non_exhaustive] across the crate boundary, so the wildcard must repeat the Off wire value"
)]
const fn thinking_wire(level: ModelThinkingLevel) -> &'static str {
    match level {
        ModelThinkingLevel::Off => "off",
        ModelThinkingLevel::Minimal => "minimal",
        ModelThinkingLevel::Low => "low",
        ModelThinkingLevel::Medium => "medium",
        ModelThinkingLevel::High => "high",
        ModelThinkingLevel::Xhigh => "xhigh",
        ModelThinkingLevel::Max => "max",
        _ => "off",
    }
}

fn decode_base64_lenient(data: &str) -> Vec<u8> {
    const fn value(byte: u8) -> Option<u8> {
        match byte {
            b'A'..=b'Z' => Some(byte - b'A'),
            b'a'..=b'z' => Some(byte - b'a' + 26),
            b'0'..=b'9' => Some(byte - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let mut out = Vec::with_capacity(data.len() * 3 / 4);
    let mut bits = 0_u32;
    let mut count = 0_u32;
    for byte in data.bytes() {
        let Some(value) = value(byte) else {
            continue;
        };
        bits = (bits << 6) | u32::from(value);
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push(((bits >> count) & 0xff) as u8);
        }
    }
    out
}

fn normalize_prompt_images(
    images: Vec<ovo_ai::types::content::ImageContent>,
    model: &Model,
) -> (Vec<ovo_ai::types::content::ImageContent>, Vec<String>) {
    let resize = model
        .input_limits
        .and_then(|limits| limits.images)
        .and_then(|image_limits| image_limits.resize);
    let mut normalized = Vec::new();
    let mut hints = Vec::new();
    for image in images {
        let bytes = decode_base64_lenient(&image.data);
        match ovo_tools::process_image(&bytes, &image.mime_type, true, resize) {
            ovo_tools::ProcessedImage::Pass { data, mime_type } => {
                normalized.push(ovo_ai::types::content::ImageContent { data, mime_type });
            }
            ovo_tools::ProcessedImage::Failed { message } => hints.push(message),
            _ => {}
        }
    }
    (normalized, hints)
}

/// Snapshot of a session read before the manager moves into the writer
/// thread. The fields mirror what `SessionRuntime::new` consults once, in
/// upstream's `AgentSession` construction order.
struct SessionSnapshot {
    session_id: String,
    session_file: Option<PathBuf>,
    existing_context: ovo_session::SessionContext,
    branch_entries: Vec<Map<String, Value>>,
    has_existing: bool,
    has_thinking_entry: bool,
}

impl SessionSnapshot {
    fn from(session: &SessionManager) -> Self {
        let session_id = session.session().session_id().to_owned();
        let session_file = session.session_file().map(PathBuf::from);
        let existing_context = session.session().build_session_context();
        let branch_entries: Vec<_> = session
            .session()
            .branch_path(None)
            .iter()
            .map(|entry| entry.as_map().clone())
            .collect();
        let has_existing = !existing_context.messages.is_empty();
        let has_thinking_entry = branch_entries.iter().any(|entry| {
            entry.get("type").and_then(Value::as_str) == Some("thinking_level_change")
        });
        Self {
            session_id,
            session_file,
            existing_context,
            branch_entries,
            has_existing,
            has_thinking_entry,
        }
    }
}

/// `SteeringMode` settings value to the agent's queue mode.
fn queue_mode(mode: ovo_config::settings::SteeringMode) -> QueueMode {
    match mode.as_str() {
        "all" => QueueMode::All,
        _ => QueueMode::OneAtATime,
    }
}

/// Convert ovo-config's raw `thinkingBudgets` map to the typed stream
/// option; only numeric level budgets carry over.
fn thinking_budgets_from_raw(
    raw: &Map<String, Value>,
) -> Option<ovo_ai::simple_options::ThinkingBudgets> {
    let number = |key: &str| raw.get(key).and_then(Value::as_u64);
    let budgets = ovo_ai::simple_options::ThinkingBudgets {
        minimal: number("minimal"),
        low: number("low"),
        medium: number("medium"),
        high: number("high"),
    };
    (budgets.minimal.is_some()
        || budgets.low.is_some()
        || budgets.medium.is_some()
        || budgets.high.is_some())
    .then_some(budgets)
}

/// Resolve the initial model (main.ts L536-L560 + sdk.ts `findInitialModel`):
/// an explicit `--model` wins; a non-empty scope with no continued session
/// picks the saved default when it is in scope, else the first scoped model;
/// otherwise the branch entries drive `initial_model_runtime`. The third
/// return value is the scoped pattern's explicit thinking level.
async fn resolve_initial_model(
    options: &RuntimeOptions,
    snapshot: &SessionSnapshot,
) -> Result<(Option<Model>, Option<String>, Option<ModelThinkingLevel>), CreateError> {
    if let Some(model) = options.model.clone() {
        return Ok((Some(model), None, None));
    }
    if !options.scoped_models.is_empty() && !snapshot.has_existing {
        let saved = match (
            &options.settings.default_provider(),
            &options.settings.default_model(),
        ) {
            (Some(provider), Some(model_id)) => options.models.get_model(provider, model_id),
            _ => None,
        };
        let saved_in_scope = saved.as_ref().and_then(|saved| {
            options.scoped_models.iter().find(|scoped| {
                scoped.model.provider == saved.provider && scoped.model.id == saved.id
            })
        });
        let chosen = saved_in_scope.or_else(|| options.scoped_models.first());
        if let Some(chosen) = chosen {
            let thinking = if options.thinking_level.is_none() {
                chosen.thinking_level.map(ModelThinkingLevel::from)
            } else {
                None
            };
            return Ok((Some(chosen.model.clone()), None, thinking));
        }
    }
    let (model, fallback) = crate::model::initial_model_runtime(
        &options.models,
        &snapshot.branch_entries,
        snapshot.has_existing,
        &options.package_dir,
        options.settings.default_provider().as_deref(),
        options.settings.default_model().as_deref(),
    )
    .await?;
    Ok((model, fallback, None))
}

/// Decide the effective thinking level, mirroring upstream's
/// `buildSessionOptions` clamp: an explicit override wins, a resumed session
/// restores its recorded level, a fresh session defaults to `Medium`; a
/// model clamps it, and no model forces `Off`.
fn resolve_thinking_level(
    options: &RuntimeOptions,
    snapshot: &SessionSnapshot,
    model: Option<&Model>,
    scoped_thinking: Option<ModelThinkingLevel>,
) -> ModelThinkingLevel {
    let explicit = options.thinking_level.or(scoped_thinking);
    let fallback = || {
        if snapshot.has_existing {
            if snapshot.has_thinking_entry {
                thinking_from_wire(&snapshot.existing_context.thinking_level)
            } else {
                options
                    .settings
                    .default_thinking_level()
                    .unwrap_or(ModelThinkingLevel::Medium)
            }
        } else {
            let per_model = model.and_then(|model| {
                options
                    .settings
                    .model_thinking_level(model.provider.as_str(), &model.id)
            });
            per_model
                .or_else(|| options.settings.default_thinking_level())
                .unwrap_or(ModelThinkingLevel::Medium)
        }
    };
    let mut thinking = explicit.unwrap_or_else(fallback);
    if let Some(model) = model {
        thinking = clamp_thinking_level(model, thinking);
    } else {
        thinking = ModelThinkingLevel::Off;
    }
    thinking
}

/// Build the tool registry and apply the loadout. Upstream activates the
/// `--tools` selection first and only then restores the transcript loadout
/// (`_restoreToolsFromTranscript` — agent-session.ts): tools the restore
/// keeps retain the initial selection's positions through
/// `_applyToolLoadout`'s `kept`.
fn build_tool_loadout(
    options: &RuntimeOptions,
    snapshot: &SessionSnapshot,
) -> Result<(Arc<ToolRegistry>, ActiveTools, Vec<String>), CreateError> {
    let mut tool_context = ToolContext::new(options.cwd.clone(), Arc::clone(&options.executor))?;
    tool_context.images.auto_resize = options.settings.image_auto_resize();
    let mut bash_options = ovo_tools::BashOptions::default();
    bash_options.command_prefix = options.settings.shell_command_prefix();
    bash_options.shell_path = options
        .settings
        .shell_path(&options.home)
        .map(PathBuf::from);
    let registry = Arc::new(ToolRegistry::new(&tool_context, bash_options));
    let selected =
        selected_tool_names(&options.tools, options.settings.default_tools().as_deref())?;
    let (current, requested) = if uses_default_tools(&options.tools) && snapshot.has_existing {
        match restored_tool_names(
            &snapshot.branch_entries,
            &default_tool_modifiers(&options.tools),
        ) {
            Some(restored) => (selected, restored),
            None => (Vec::new(), selected),
        }
    } else {
        (Vec::new(), selected)
    };
    let mut active_tools_vec = registry.apply_tool_loadout(&current, &requested);
    if !options.exclude_tools.is_empty() {
        let excluded = crate::tools::create_tool_name_matcher(&options.exclude_tools);
        active_tools_vec.retain(|tool| !excluded(&tool.tool().name));
    }
    let active_names = active_tools_vec
        .iter()
        .map(|tool| tool.tool().name.clone())
        .collect::<Vec<_>>();
    Ok((registry, active_tools_vec, active_names))
}

/// Append the initial model-change and thinking-level entries, mirroring
/// upstream's resume-vs-fresh branch in `AgentSession` construction.
async fn persist_initial_state(
    writer: &Arc<SessionWriter>,
    snapshot: &SessionSnapshot,
    model: Option<&Model>,
    thinking: ModelThinkingLevel,
) -> Result<(), CreateError> {
    if snapshot.has_existing {
        if !snapshot.has_thinking_entry {
            writer
                .append(NewEntry::ThinkingLevelChange {
                    thinking_level: thinking_wire(thinking).to_owned(),
                })
                .await
                .map_err(CreateError::Persist)?;
        }
    } else {
        if let Some(model) = model {
            writer
                .append(NewEntry::ModelChange {
                    provider: model.provider.to_string(),
                    model_id: model.id.clone(),
                })
                .await
                .map_err(CreateError::Persist)?;
        }
        writer
            .append(NewEntry::ThinkingLevelChange {
                thinking_level: thinking_wire(thinking).to_owned(),
            })
            .await
            .map_err(CreateError::Persist)?;
    }
    Ok(())
}

/// Construct the agent with the stream function, initial state, hooks, and
/// listener wired to the shared runtime state.
fn build_agent(
    options: &RuntimeOptions,
    snapshot: &SessionSnapshot,
    thinking: ModelThinkingLevel,
    selected_model: Option<Model>,
    shared: &Arc<Shared>,
) -> Arc<Agent> {
    let messages = snapshot
        .existing_context
        .messages
        .iter()
        .filter_map(|message| message.to_agent_message().ok())
        .collect::<Vec<_>>();
    let mut stream_options = SimpleStreamOptions::default();
    stream_options.base.identity.clone_from(&options.identity);
    let provider_retry = options.settings.provider_retry_settings();
    stream_options.base.max_retry_delay_ms = Some(provider_retry.max_retry_delay_ms);
    stream_options.base.max_retries = provider_retry
        .max_retries
        .map(ovo_config::settings::json_number_as_u32);
    // sdk.ts L342-L346: the provider-retry timeout wins; otherwise the HTTP
    // idle timeout applies, `0` meaning upstream's ceiling.
    let idle_ms = ovo_config::settings::json_number_as_u64(
        options.settings.http_idle_timeout_ms().unwrap_or(300_000.0),
    );
    let idle_fallback = if idle_ms == 0 { 2_147_483_647 } else { idle_ms };
    stream_options.base.timeout_ms = Some(
        provider_retry
            .timeout_ms
            .map_or(idle_fallback, ovo_config::settings::json_number_as_u64),
    );
    stream_options.thinking_budgets = options
        .settings
        .thinking_budgets()
        .and_then(|budgets| thinking_budgets_from_raw(&budgets.raw));
    stream_options.base.session_id = Some(snapshot.session_id.clone());
    let models = Arc::clone(&options.models);
    let stream_fn = move |model: &Model,
                          context: ovo_ai::transcript::TranscriptContext,
                          per_call_options: SimpleStreamOptions| {
        models.stream_simple(
            model,
            &ovo_ai::types::context::Context {
                system_prompt: None,
                messages: context.into_messages(),
                tools: None,
            },
            Some(per_call_options),
        )
    };
    let stream_fn: Arc<dyn ovo_agent::StreamFn> = Arc::new(stream_fn);
    *shared
        .stream_fn
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&stream_fn));
    *shared
        .base_stream_options
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(stream_options.clone());
    let mut agent_options = AgentOptions::new(stream_fn);
    agent_options.initial_state.system_prompt = None;
    agent_options.initial_state.model = selected_model;
    agent_options.initial_state.thinking_level = Some(thinking);
    agent_options.initial_state.tools = Vec::new();
    agent_options.initial_state.messages = messages;
    agent_options.hooks = Arc::new(compaction::Hooks::new(
        Arc::clone(shared),
        options.settings.block_images(),
    ));
    agent_options.stream_options = stream_options;
    agent_options.steering_mode = queue_mode(options.settings.steering_mode());
    agent_options.follow_up_mode = queue_mode(options.settings.follow_up_mode());
    agent_options.listener = Some(Arc::new(Listener {
        shared: Arc::clone(shared),
    }));
    Arc::new(Agent::new(agent_options, Arc::clone(&options.spawner)))
}

/// Compaction configuration resolved from the settings manager where
/// upstream's agent-session reads it (`compaction.enabled`,
/// `compaction.reserveTokens`, `compaction.keepRecentTokens`, and the
/// `compaction.modelOverrides` entry of the session model — fixed for the
/// runtime's lifetime, since nothing mutates the selected model).
/// Ill-typed values validate as settings errors upstream; treated as
/// absent here, matching the documented settings-ill-typed behaviour.
fn compaction_options_from_settings(
    options: &RuntimeOptions,
    model: Option<&Model>,
) -> crate::compaction::CompactionOptions {
    let key = model.map(|model| (model.provider.as_str(), model.id.as_str()));
    let reserve = options
        .settings
        .compaction_reserve_tokens(key)
        .unwrap_or(16_384);
    let keep = options
        .settings
        .compaction_keep_recent_tokens(key)
        .unwrap_or(20_000);
    let mut compaction = crate::compaction::CompactionOptions::default();
    compaction.settings.enabled = options.settings.compaction_enabled();
    compaction.settings.reserve_tokens = reserve;
    compaction.settings.keep_recent_tokens = keep;
    compaction
}

/// Build the base `SystemPromptOptions` from the working directory, package
/// directory, and the active tool registry's snippets and guidelines.
fn build_system_prompt_base(
    options: &RuntimeOptions,
    registry: &Arc<ToolRegistry>,
    active_names: Vec<String>,
) -> SystemPromptOptions {
    let mut prompt_options = SystemPromptOptions::new(
        options.cwd.to_string_lossy().into_owned(),
        options.package_dir.clone(),
    );
    prompt_options.selected_tools = active_names;
    prompt_options.tool_snippets = registry.snippets().to_vec();
    prompt_options.tool_guidelines = registry.guidelines().to_vec();
    prompt_options
        .custom_prompt
        .clone_from(&options.custom_prompt);
    prompt_options
        .append_system_prompt
        .clone_from(&options.append_system_prompt);
    prompt_options.context_files = options
        .context_files
        .iter()
        .map(|file| {
            crate::system_prompt::ContextFile::new(
                file.path.to_string_lossy().into_owned(),
                file.content.clone(),
            )
        })
        .collect();
    prompt_options.skills.clone_from(&options.skills);
    prompt_options
}

impl SessionRuntime {
    /// Construct a runtime over a session manager.
    ///
    /// # Errors
    /// Returns [`CreateError`] for invalid tool context/selection, writer
    /// creation, initial persistence, or model availability failures.
    pub async fn new(
        options: RuntimeOptions,
        session: SessionManager,
    ) -> Result<Self, CreateError> {
        let snapshot = SessionSnapshot::from(&session);
        let writer = Arc::new(SessionWriter::spawn(session).map_err(CreateError::WriterSpawn)?);

        let (model, fallback, scoped_thinking) = resolve_initial_model(&options, &snapshot).await?;
        let thinking = resolve_thinking_level(&options, &snapshot, model.as_ref(), scoped_thinking);

        let (registry, active_tools_vec, active_names) = build_tool_loadout(&options, &snapshot)?;
        persist_initial_state(&writer, &snapshot, model.as_ref(), thinking).await?;

        let shared = Arc::new(Shared {
            writer: Arc::clone(&writer),
            state: Mutex::new(MutableState::default()),
            agent: Mutex::new(None),
            context_window: model.as_ref().map_or(0, |model| model.context_window),
            retry: {
                let retry = options.settings.retry_settings();
                RetryConfig {
                    enabled: retry.enabled,
                    max_retries: ovo_config::settings::json_number_as_u32(retry.max_retries),
                    base_delay_ms: ovo_config::settings::json_number_as_u64(retry.base_delay_ms),
                    max_agent_delay_ms: ovo_config::settings::json_number_as_u64(
                        retry.max_agent_delay_ms,
                    ),
                }
            },
            compaction: compaction_options_from_settings(&options, model.as_ref()),
            current_model: Mutex::new(model.clone()),
            stream_fn: Mutex::new(None),
            base_stream_options: Mutex::new(None),
            sources: Arc::clone(&options.sources),
        });
        let agent = build_agent(&options, &snapshot, thinking, model.clone(), &shared);
        *shared
            .agent
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&agent));
        agent.set_tools(active_tools_vec);

        let prompt_options = build_system_prompt_base(&options, &registry, active_names);

        Ok(Self {
            agent,
            shared,
            skills: options.skills.clone(),
            prompt_templates: options.prompt_templates.clone(),
            models: options.models,
            spawner: options.spawner,
            sources: options.sources,
            package_dir: options.package_dir,
            active_tools: Mutex::new(prompt_options.selected_tools.clone()),
            system_base: Mutex::new(prompt_options),
            session_id: snapshot.session_id,
            session_file: snapshot.session_file,
            model_fallback_message: fallback,
            model: Mutex::new(model),
        })
    }

    /// Currently selected model.
    #[must_use]
    pub fn model(&self) -> Option<Model> {
        self.model
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Effective thinking level.
    #[must_use]
    pub fn thinking_level(&self) -> ModelThinkingLevel {
        self.agent.state().thinking_level
    }

    /// Current agent transcript.
    #[must_use]
    pub fn messages(&self) -> Vec<AgentMessage> {
        self.agent.state().messages
    }

    /// Current structured system prompt text.
    #[must_use]
    pub fn system_prompt(&self) -> String {
        build_system_prompt(
            &self
                .system_base
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
        )
    }

    /// Active built-in tool names.
    #[must_use]
    pub fn active_tool_names(&self) -> Vec<String> {
        self.active_tools
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Session id.
    #[must_use]
    pub fn session_id(&self) -> String {
        self.session_id.clone()
    }

    /// Session file when persisted.
    #[must_use]
    pub fn session_file(&self) -> Option<PathBuf> {
        self.session_file.clone()
    }

    /// Model fallback or no-model guidance produced at construction.
    #[must_use]
    pub fn model_fallback_message(&self) -> Option<String> {
        self.model_fallback_message.clone()
    }

    fn prompt_options(&self) -> SystemPromptOptions {
        let mut options = self
            .system_base
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        options.selected_tools = self.active_tool_names();
        options
    }

    fn system_patch(&self, now: i64) -> Option<AgentMessage> {
        let llm_messages = self
            .agent
            .state()
            .messages
            .iter()
            .filter_map(AgentMessage::to_llm)
            .collect::<Vec<_>>();
        let current = get_current_system_message(&llm_messages)
            .and_then(|message| message.sections)
            .unwrap_or_default();
        let desired = build_system_prompt_sections(&self.prompt_options());
        let patch = diff_system_prompt_sections(&current, &desired)?;
        Some(AgentMessage::System(SystemMessage {
            content: TextOrBlocks::Text(String::new()),
            sections: Some(patch),
            tools_added: None,
            tools_removed: None,
            timestamp: now,
        }))
    }

    async fn record_thinking_selection(&self) {
        let Some(model) = self.model() else {
            return;
        };
        let Some(entries) = self.shared.writer.branch_entries().await else {
            return;
        };
        let latest = entries.iter().rev().find_map(|entry| {
            (entry.get("type").and_then(Value::as_str) == Some("thinking_level_change"))
                .then(|| entry.get("thinkingLevel").and_then(Value::as_str))
                .flatten()
        });
        let Some(latest) = latest else {
            return;
        };
        let clamped = clamp_thinking_level(&model, thinking_from_wire(latest));
        if clamped == self.thinking_level() {
            return;
        }
        self.agent.set_thinking_level(clamped);
        #[expect(
            clippy::let_underscore_must_use,
            reason = "Shared::append already records the persist error and aborts the run, so the failure surfaces at the next prompt()"
        )]
        let _ = self
            .shared
            .append(NewEntry::ThinkingLevelChange {
                thinking_level: thinking_wire(clamped).to_owned(),
            })
            .await;
    }

    /// Start one prompt and return its back-pressured event stream.
    ///
    /// # Errors
    /// Returns upstream's validation errors for missing model/auth, an active
    /// run or compaction, or a poisoned session writer.
    pub async fn prompt(
        &self,
        text: String,
        images: Vec<ovo_ai::types::content::ImageContent>,
    ) -> Result<PromptRun, PromptError> {
        if let Some(error) = &self.shared.lock().persist_error {
            return Err(PromptError::Persist(error.clone()));
        }
        if self.shared.lock().manual_compaction_active {
            return Err(PromptError::Compacting);
        }
        if self.shared.lock().active {
            return Err(PromptError::AlreadyRunning);
        }
        let Some(model) = self.model() else {
            return Err(PromptError::NoModel {
                package_dir: self.package_dir.clone(),
            });
        };
        let auth = self
            .models
            .check_auth(model.provider.as_str())
            .await
            .map_err(|error| PromptError::AuthProbe(error.to_string()))?;
        if auth.is_none() {
            return Err(PromptError::NoAuth {
                provider: model.provider.to_string(),
                package_dir: self.package_dir.clone(),
            });
        }

        // agent-session.ts L2279-L2281: the skill command expands first,
        // then the prompt templates; a skill read/parse failure keeps the
        // original text and surfaces as an expansion error the caller
        // prints (print mode writes it like an extension error).
        let (text, expansion_error) =
            crate::resources::expand::expand_skill_command(&text, &self.skills);
        let text =
            crate::resources::templates::expand_prompt_template(&text, &self.prompt_templates);

        // Upstream activates the run before `_prepareRun`, so overflow and
        // threshold compaction events emitted during pre-prompt preparation
        // are part of this prompt stream.
        let (sender, receiver) = mpsc::channel(256);
        let (settled_sender, settled) = Settled::new();
        {
            let mut state = self.shared.lock();
            state.active = true;
            state.abort_requested = false;
            state.retry_attempt = 0;
            state.retry_cancel = None;
            state.run_last_assistant = None;
            state.settled = Some(settled);
            state.active_sender = Some(sender.clone());
        }

        if let Some(assistant) = compaction::run_last_assistant(&self.shared) {
            let _ = compaction::check_compaction(&self.shared, &assistant, false).await;
        }

        let now = self.sources.now_ms();
        let mut starting = Vec::new();
        if let Some(system) = self.system_patch(now) {
            starting.push(system);
        }
        let (images, hints) = normalize_prompt_images(images, &model);
        let text = if hints.is_empty() {
            text
        } else {
            format!("{text}\n\n{}", hints.join("\n"))
        };
        let mut content = vec![UserContentBlock::Text(TextContent {
            text,
            text_signature: None,
        })];
        content.extend(images.into_iter().map(UserContentBlock::Image));
        starting.push(AgentMessage::User(UserMessage {
            content: TextOrBlocksWithImages::Blocks(content),
            timestamp: now,
        }));

        self.record_thinking_selection().await;
        let Ok(handle) = self.agent.prompt(starting) else {
            let mut state = self.shared.lock();
            state.active = false;
            state.active_sender = None;
            state.settled = None;
            drop(state);
            drop(sender);
            return Err(PromptError::Agent);
        };
        let shared = Arc::clone(&self.shared);
        let agent = Arc::clone(&self.agent);
        let model_context_window = model.context_window;
        self.spawner.spawn(Box::pin(async move {
            post_run_loop(
                agent,
                shared,
                sender,
                handle,
                model_context_window,
                settled_sender,
            )
            .await;
        }));
        Ok(PromptRun {
            receiver,
            expansion_error,
        })
    }

    /// Compact the session manually. Any active run is aborted first; the
    /// returned stream carries the compaction lifecycle events.
    #[must_use]
    pub async fn compact(&self, custom_instructions: Option<String>) -> CompactionRun {
        self.abort().await;
        let (run, sender, outcome) = CompactionRun::channel();
        let (settled_sender, settled) = Settled::new();
        {
            let mut state = self.shared.lock();
            state.manual_compaction_active = true;
            state.manual_compaction_sender = Some(sender.clone());
            state.manual_compaction_settled = Some(settled);
        }
        let shared = Arc::clone(&self.shared);
        let package_dir = self.package_dir.clone();
        self.spawner.spawn(Box::pin(async move {
            compaction::run_manual_compaction(
                shared,
                package_dir,
                custom_instructions,
                outcome,
                sender,
                settled_sender,
            )
            .await;
        }));
        run
    }

    /// Abort the active run, cancel retry sleep, and cancel compaction.
    pub async fn abort(&self) {
        let (active, settled, compaction_settled) = {
            let mut state = self.shared.lock();
            if state.active {
                state.abort_requested = true;
            }
            if let Some(cancel) = state.retry_cancel.take() {
                // `notify_one` stores a permit: the wake-up survives the
                // post-run loop not yet polling `notified()`.
                cancel.notify_one();
            }
            if let Some(token) = &state.compaction_token {
                token.cancel();
            }
            (
                state.active,
                state.settled.clone(),
                state.manual_compaction_settled.clone(),
            )
        };
        if active {
            self.agent.abort();
        }
        if let Some(settled) = settled {
            settled.wait().await;
        }
        if let Some(compaction) = compaction_settled {
            compaction.wait().await;
        }
    }

    /// Set the thinking level, clamping to the current model and appending a
    /// session entry only when the effective value changes.
    pub async fn set_thinking_level(&self, level: ModelThinkingLevel) {
        let level = self
            .model()
            .map_or(level, |model| clamp_thinking_level(&model, level));
        if self.thinking_level() == level {
            return;
        }
        self.agent.set_thinking_level(level);
        if self
            .shared
            .append(NewEntry::ThinkingLevelChange {
                thinking_level: thinking_wire(level).to_owned(),
            })
            .await
            .is_ok()
        {
            self.shared
                .emit(SessionEvent::ThinkingLevelChanged {
                    level: thinking_wire(level).to_owned(),
                })
                .await;
        }
    }

    /// Flush and join the session writer. The runtime must not be used after
    /// this call.
    pub async fn close(&self) {
        self.abort().await;
        self.shared.writer.close().await;
    }
}

fn last_assistant(messages: &[AgentMessage]) -> Option<AssistantMessage> {
    messages.iter().rev().find_map(|message| match message {
        AgentMessage::Assistant(assistant) => Some(assistant.as_ref().clone()),
        _ => None,
    })
}

fn retry_delay(attempt: u32, retry: RetryConfig) -> u64 {
    let shift = attempt.saturating_sub(1).min(20);
    retry
        .base_delay_ms
        .saturating_mul(1_u64 << shift)
        .min(retry.max_agent_delay_ms)
}

async fn post_run_loop(
    agent: Arc<Agent>,
    shared: Arc<Shared>,
    sender: mpsc::Sender<SessionEvent>,
    mut handle: ovo_agent::RunHandle,
    context_window: u64,
    settled: oneshot::Sender<()>,
) {
    while let Some(next) = post_run_step(&agent, &shared, &mut handle, context_window).await {
        handle = next;
    }
    finish_post_run(&shared, sender, settled).await;
}

/// Continue the run when compaction succeeded, otherwise stop it.
async fn compaction_continue(
    agent: &Arc<Agent>,
    shared: &Arc<Shared>,
    assistant: Option<&AssistantMessage>,
) -> Option<ovo_agent::RunHandle> {
    if let Some(assistant) = assistant
        && compaction::check_compaction(shared, assistant, true).await
    {
        return agent.continue_run().ok();
    }
    None
}

/// One iteration of the post-run loop. Returns `Some(next_handle)` when the
/// run should continue with `continue_run`, or `None` when the loop should
/// stop (abort, non-retryable error, retry limit reached, cancellation, or
/// `continue_run` rejection).
async fn post_run_step(
    agent: &Arc<Agent>,
    shared: &Arc<Shared>,
    handle: &mut ovo_agent::RunHandle,
    context_window: u64,
) -> Option<ovo_agent::RunHandle> {
    handle.await;
    let aborted = shared.lock().abort_requested;
    if aborted {
        let cancelled_attempt = {
            let mut state = shared.lock();
            let cancelled_attempt = state.retry_attempt;
            state.retry_attempt = 0;
            drop(state);
            cancelled_attempt
        };
        if cancelled_attempt > 0 {
            shared
                .emit(SessionEvent::AutoRetryEnd {
                    success: false,
                    attempt: cancelled_attempt,
                    final_error: Some("Retry cancelled".to_owned()),
                })
                .await;
        }
        return None;
    }

    let assistant = shared.lock().run_last_assistant.take();
    let retryable = shared.retry.enabled
        && assistant.as_ref().is_some_and(|assistant| {
            !is_context_overflow(assistant, Some(context_window))
                && is_retryable_assistant_error(assistant)
        });
    if !retryable {
        let (failed_attempt, final_error) = {
            let mut state = shared.lock();
            let failed_attempt = state.retry_attempt;
            if assistant
                .as_ref()
                .is_some_and(|assistant| assistant.stop_reason == StopReason::Error)
                && failed_attempt > 0
            {
                state.retry_attempt = 0;
                let result = (
                    failed_attempt,
                    assistant
                        .as_ref()
                        .and_then(|assistant| assistant.error_message.clone()),
                );
                drop(state);
                result
            } else {
                (0, None)
            }
        };
        if failed_attempt > 0 {
            shared
                .emit(SessionEvent::AutoRetryEnd {
                    success: false,
                    attempt: failed_attempt,
                    final_error,
                })
                .await;
        }
        return compaction_continue(agent, shared, assistant.as_ref()).await;
    }

    let (retry_attempt, error_message) = {
        let mut state = shared.lock();
        state.retry_attempt += 1;
        let retry_attempt = state.retry_attempt;
        let error = assistant
            .as_ref()
            .and_then(|assistant| assistant.error_message.clone())
            .unwrap_or_else(|| "Unknown error".to_owned());
        let result = (retry_attempt, error);
        drop(state);
        result
    };
    if retry_attempt > shared.retry.max_retries {
        // `_prepareRetry` returns false here and the post-run path emits
        // the final failure with the completed attempt count
        // (agent-session.ts, `message.stopReason === "error" &&
        // this._retryAttempt > 0`).
        let (completed_attempt, final_error) = {
            let mut state = shared.lock();
            state.retry_attempt = state.retry_attempt.saturating_sub(1);
            let result = (
                state.retry_attempt,
                assistant
                    .as_ref()
                    .and_then(|assistant| assistant.error_message.clone()),
            );
            drop(state);
            result
        };
        shared
            .emit(SessionEvent::AutoRetryEnd {
                success: false,
                attempt: completed_attempt,
                final_error,
            })
            .await;
        return compaction_continue(agent, shared, assistant.as_ref()).await;
    }
    let delay_ms = retry_delay(retry_attempt, shared.retry);
    shared
        .emit(SessionEvent::AutoRetryStart {
            attempt: retry_attempt,
            max_attempts: shared.retry.max_retries,
            delay_ms,
            error_message,
        })
        .await;
    if let Some(assistant) = assistant.as_ref() {
        compaction::omit_recovery_attempt(shared, assistant).await;
    }
    if let Some(projected) = shared.writer.projection_messages().await {
        agent.replace_messages(projected);
    }
    if retry_backoff(shared, retry_attempt).await {
        return None;
    }
    agent.continue_run().ok()
}

/// Sleep for the retry backoff, returning `true` if the retry was cancelled
/// (by an abort before, during, or after the sleep). Mirrors upstream's
/// `_prepareRetry` cancellation: an abort landing in any window of the
/// backoff cancels the retry rather than continuing the run.
async fn retry_backoff(shared: &Arc<Shared>, attempt: u32) -> bool {
    let cancel = Arc::new(tokio::sync::Notify::new());
    shared.lock().retry_cancel = Some(Arc::clone(&cancel));
    // An abort that landed before the cancel was stored never reaches
    // the `Notify`; re-check the flag before sleeping.
    let pre_aborted = shared.lock().abort_requested;
    let delay_ms = retry_delay(attempt, shared.retry);
    let sleep = tokio::time::sleep(std::time::Duration::from_millis(delay_ms));
    tokio::pin!(sleep);
    let mut cancelled = pre_aborted
        || tokio::select! {
            () = &mut sleep => false,
            () = cancel.notified() => true,
        };
    shared.lock().retry_cancel = None;
    // An abort that lands after the backoff completes must still cancel
    // the retry rather than continue the run.
    cancelled = cancelled || shared.lock().abort_requested;
    if cancelled {
        {
            let mut state = shared.lock();
            state.retry_attempt = 0;
        }
        shared
            .emit(SessionEvent::AutoRetryEnd {
                success: false,
                attempt,
                final_error: Some("Retry cancelled".to_owned()),
            })
            .await;
    }
    cancelled
}

/// Emit `AgentSettled`, reset the active-run state, and resolve the
/// `Settled` sender so every waiter (including `abort()`) wakes. Dropping
/// the sender would also resolve the waiters, which is why `abort()`
/// cannot hang if the loop task is dropped before reaching here.
async fn finish_post_run(
    shared: &Arc<Shared>,
    sender: mpsc::Sender<SessionEvent>,
    settled: oneshot::Sender<()>,
) {
    let aborted = shared.lock().abort_requested;
    shared.emit(SessionEvent::AgentSettled { aborted }).await;
    {
        let mut state = shared.lock();
        state.active = false;
        state.active_sender = None;
        state.abort_requested = false;
    }
    // Resolving the sender wakes every `Settled` waiter (and dropping it
    // would too, which is why `abort()` cannot hang if this task is dropped).
    #[expect(
        clippy::let_underscore_must_use,
        reason = "the receiver may already be gone on abort; resolving a settled sender is best-effort wakeup"
    )]
    let _ = settled.send(());
    drop(sender);
}
