// Ported from earendil-works/pi packages/coding-agent/src/core/agent-session-runtime.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/agent-session.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/model-runtime.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/sdk.ts (MIT).
//! Print-mode session runtime (`sdk.ts` + `AgentSession`).

pub mod bash;
mod boundary;
pub mod compaction;
pub mod context;
pub mod events;
pub(crate) mod extensions;
mod nested;
pub mod queue;
mod recovery;
mod reload;
mod route;
pub mod select;
pub mod stats;
pub mod tree;

use std::collections::VecDeque;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::task::{Context as TaskContext, Poll};

pub use bash::BashExecutionOptions;
pub use compaction::{CompactError, CompactionRun};
pub use events::SessionEvent;
use futures::channel::oneshot;
use futures::future::{BoxFuture, Shared as SharedFuture};
use futures::stream::Stream;
use futures::{FutureExt, TryFutureExt};
use ovo_agent::{Agent, AgentEvent, AgentListener, AgentMessage, AgentOptions, QueueMode, Spawn};
use ovo_ai::cost::clamp_thinking_level;
use ovo_ai::identity::ClientIdentity;
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::transcript::get_current_system_message;
use ovo_ai::types::content::{
    StopReason, TextContent, TextOrBlocks, TextOrBlocksWithImages, UserContentBlock,
};
use ovo_ai::types::message::{AssistantMessage, SystemMessage, UserMessage};
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use ovo_session::{NewEntry, SessionManager, Sources};
use ovo_tools::{Executor, ToolContext};
pub use queue::{ClearedQueues, StreamingBehavior};
pub use reload::ReloadError;
use route::Route;
pub use route::SessionEvents;
use serde_json::{Map, Value};
pub use stats::{CacheMiss, CacheWaste, CacheWasteError, ContextUsage, SessionStats, TokenTotals};
use tokio_util::sync::CancellationToken;
pub use tree::{
    ForkMessage, NavigateTreeError, NavigateTreeOptions, NavigationRun, TreeNavigation,
};

use crate::system_prompt::{
    SystemPromptModel, SystemPromptOptions, build_system_prompt, build_system_prompt_sections,
    diff_system_prompt_sections,
};
use crate::tools::{
    ToolRegistry, ToolsOption, default_tool_modifiers, restored_tool_names, selected_tool_names,
    uses_default_tools,
};
use crate::writer::{SessionWriter, message_entry};

/// The active tool set produced by `apply_tool_loadout`.
type ActiveTools = Vec<Arc<dyn ovo_agent::AgentTool>>;

/// Configuration reads must neither block the injected executor nor depend on
/// a Tokio blocking pool (which a session factory may itself need).
pub(crate) async fn on_session_thread<T: Send + 'static>(
    name: &str,
    work: impl FnOnce() -> T + Send + 'static,
) -> std::io::Result<T> {
    let (send, result) = oneshot::channel();
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            let _closed = send.send(work());
        })?;
    result.await.map_err(std::io::Error::other)
}

/// Runtime construction inputs.
#[non_exhaustive]
pub struct AgentSessionOptions {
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
    /// Home directory for `shellPath` and extension resource tilde expansion.
    pub home: PathBuf,
    /// Shell-owned temporary directory for output spill files. `None` uses
    /// the process temporary directory, upstream's `os.tmpdir()` behavior;
    /// tests inject the scenario-local directory instead of mutating the
    /// process-wide `TMPDIR` environment.
    pub shell_temp_dir: Option<PathBuf>,
    /// Managed agent-binary directory prepended to shell `PATH`
    /// (`getShellEnv`'s `getBinDir()`). Hosts pass `<agent dir>/bin`; `None`
    /// leaves `PATH` unchanged for embedded use without managed tools.
    pub shell_bin_dir: Option<PathBuf>,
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
    /// The resource loader owning context files, system-prompt additions,
    /// skills, and prompt templates (agent-session.ts `_resourceLoader`).
    pub resource_loader: crate::resources::ResourceLoader,
    /// In-process extension runner shared across the session runtime.
    pub extensions: ovo_ext::RunnerBinding,
    /// Host interaction mode exposed to extension contexts.
    pub mode: ovo_ext::Mode,
    /// Interactive UI bridge (ignored and forced to [`ovo_ext::NoopUi`] in `Print`/`Json` modes).
    pub ui: Arc<dyn ovo_ext::ExtensionUi>,
    /// Whether project-scoped resources are trusted.
    pub project_trusted: bool,
}

impl std::fmt::Debug for AgentSessionOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AgentSessionOptions")
            .field("cwd", &self.cwd)
            .field("model", &self.model)
            .field("thinking_level", &self.thinking_level)
            .field("tools", &self.tools)
            .field("package_dir", &self.package_dir)
            .field("identity", &self.identity)
            .finish_non_exhaustive()
    }
}

impl AgentSessionOptions {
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
            shell_temp_dir: None,
            shell_bin_dir: None,
            executor,
            spawner,
            sources,
            package_dir,
            identity: None,
            resource_loader: crate::resources::ResourceLoader::default(),
            extensions: ovo_ext::Runner::empty().into(),
            mode: ovo_ext::Mode::default(),
            ui: Arc::new(ovo_ext::NoopUi),
            project_trusted: false,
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
    Tools(#[from] crate::tools::ToolListError),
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

/// A rejected request or compaction setting. Keep only the public text:
/// retaining the accessor error as a source would expose the original value.
#[derive(Clone, Debug, thiserror::Error)]
#[error("{0}")]
pub struct SessionSettingsError(String);

impl From<ovo_config::settings::SettingsValueError> for SessionSettingsError {
    fn from(error: ovo_config::settings::SettingsValueError) -> Self {
        Self(error.public_message().to_owned())
    }
}

impl From<SessionSettingsError> for ovo_agent::RunFailure {
    fn from(error: SessionSettingsError) -> Self {
        Self(error.0)
    }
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
    /// Aborted during authentication, before a run was started.
    #[error("Prompt cancelled")]
    Cancelled,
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
    /// A compaction setting is invalid at a compaction decision.
    #[error("{0}")]
    Settings(#[from] SessionSettingsError),
    /// The agent rejected prompt startup or continuation.
    #[error("agent prompt failed")]
    Agent,
    /// The auth probe itself failed — upstream surfaces the check error
    /// when the configured-providers snapshot is built rather than reading
    /// it as "no key" (model-runtime.ts hasConfiguredAuth never swallows).
    #[error("{0}")]
    AuthProbe(String),
    /// An extension input or start hook rejected the prompt.
    #[error("{0}")]
    Extension(String),
}

#[derive(Default)]
enum Admission {
    #[default]
    Open,
    Importing,
    Closed,
}

/// A failed or cancelled live import must not strand its writer or reopen a closed session.
struct ImportPause<'a>(&'a Shared);

impl Drop for ImportPause<'_> {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        if matches!(state.admission, Admission::Importing) {
            state.admission = Admission::Open;
        }
    }
}

#[derive(Default)]
pub(crate) struct MutableState {
    active_sender: Option<Route>,
    active: bool,
    run_token: CancellationToken,
    /// A live level edit supersedes startup's transcript lookup, not the run.
    startup_thinking: CancellationToken,
    retry_attempt: u32,
    retry_cancel: Option<Arc<tokio::sync::Notify>>,
    settled: Option<Settled>,
    prompt_recording_failure: Option<crate::writer::WriteError>,
    overflow_recovery_attempted: bool,
    run_last_assistant: Option<AssistantMessage>,
    turn_index: usize,
    compaction_token: Option<CancellationToken>,
    branch_summary_token: Option<CancellationToken>,
    prompt_preflight: u32,
    preflight_token: CancellationToken,
    /// Direct queue inputs have no model-specific authentication to invalidate.
    queue_token: CancellationToken,
    admission: Admission,
    generation: reload::Generation,
    activities: usize,
    manual_compaction_sender: Option<Route>,
    navigation_sender: Option<Route>,
    subscribers: Vec<Route>,
    /// Undelivered inputs, including any batch claimed before `MessageStart`.
    steering_messages: VecDeque<UserMessage>,
    follow_up_messages: VecDeque<UserMessage>,
    /// Deferred bash records (`_pendingBashMessages`).
    pending_bash_messages: Vec<AgentMessage>,
    /// Deferred extension custom messages sent while streaming (`trigger_turn = false`).
    pending_custom_messages: Vec<AgentMessage>,
    /// Extension custom messages deferred until the next real prompt run starts.
    pending_next_turn_messages: Vec<AgentMessage>,
    bash_recording_failures: u64,
    writer_poison_noted: bool,
    /// Cancellation of each running user shell execution
    /// (`_bashAbortControllers`), keyed by a sequence number because
    /// tokens carry no identity.
    bash_tokens: Vec<(u64, CancellationToken)>,
    /// Next bash execution token id.
    bash_token_seq: u64,
    /// A generation stops observing session events when its shutdown begins.
    extensions: extensions::ExtensionRoute,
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

struct PromptPreflight<'a> {
    shared: &'a Shared,
    token: CancellationToken,
}

impl<'a> PromptPreflight<'a> {
    fn begin(shared: &'a Shared) -> Result<Self, PromptError> {
        let mut state = shared.lock();
        state.check_prompt(&state.preflight_token, &shared.writer)?;
        state.prompt_preflight += 1;
        let token = state.preflight_token.clone();
        drop(state);
        Ok(Self { shared, token })
    }
}

impl Drop for PromptPreflight<'_> {
    fn drop(&mut self) {
        self.shared.lock().prompt_preflight -= 1;
    }
}

// Until the agent takes over, the caller owns the startup future. If it
// disappears, let settlement finish admitted writes and refresh the projection.
struct PromptStartup<'a> {
    session: &'a AgentSession,
    settled: Option<oneshot::Sender<()>>,
    pending: Option<BoxFuture<'static, ()>>,
}

impl PromptStartup<'_> {
    async fn record_thinking_selection(&mut self, token: CancellationToken) {
        let Some(change) = self.session.thinking_selection_change().await else {
            return;
        };
        self.complete(|shared| async move {
            if let Some(reply) =
                shared.dispatch(&token, || shared.append(AppendSource::Prompt, change))
            {
                // The writer publishes failures before we reach dispatch.
                drop(reply.await);
            }
        })
        .await;
    }

    async fn complete<T: Clone + Send + Sync + 'static, F: Future<Output = T> + Send + 'static>(
        &mut self,
        start: impl FnOnce(Arc<Shared>) -> F,
    ) -> T {
        let work = start(Arc::clone(&self.session.shared)).shared();
        self.pending = Some(work.clone().map(drop).boxed());
        let result = work.await;
        self.pending = None;
        result
    }
}

impl Drop for PromptStartup<'_> {
    fn drop(&mut self) {
        let Some(settled) = self.settled.take() else {
            return;
        };
        let shared = Arc::clone(&self.session.shared);
        let agent = Arc::clone(&self.session.agent);
        shared.lock().request_cancel(&agent);
        let pending = self.pending.take();
        self.session.spawner.spawn(Box::pin(async move {
            if let Some(work) = pending {
                work.await;
            }
            release_unstarted_run(&shared).await;
            drop(agent);
            drop(settled);
        }));
    }
}

struct RunGuard {
    shared: Arc<Shared>,
    agent: Arc<Agent>,
    settled: Settled,
}

impl RunGuard {
    fn new(session: &AgentSession, settled: Settled) -> Self {
        Self {
            shared: Arc::clone(&session.shared),
            agent: Arc::clone(&session.agent),
            settled,
        }
    }
}

impl Drop for RunGuard {
    fn drop(&mut self) {
        let mut state = self.shared.lock();
        if state
            .settled
            .as_ref()
            .is_some_and(|active| active.0.ptr_eq(&self.settled.0))
        {
            state.request_cancel(&self.agent);
        }
    }
}

pub(crate) struct Shared {
    writer: Arc<SessionWriter>,
    state: Arc<Mutex<MutableState>>,
    agent: OnceLock<Weak<Agent>>,
    /// Published effective settings. Runtime readers and the stream closure
    /// share this snapshot, not the lock used for storage and reload.
    settings: Arc<Mutex<ovo_config::SettingsManager>>,
    stream_fn: Mutex<Option<Arc<dyn ovo_agent::StreamFn>>>,
    base_stream_options: Mutex<Option<SimpleStreamOptions>>,
    sources: Arc<dyn Sources>,
    extensions: ovo_ext::RunnerBinding,
}

impl MutableState {
    const fn closing(&self) -> bool {
        !matches!(self.admission, Admission::Open)
    }

    fn note_writer_poison(&mut self) {
        if !self.writer_poison_noted {
            self.writer_poison_noted = true;
            let pending = u64::try_from(self.pending_bash_messages.len()).unwrap_or(u64::MAX);
            self.bash_recording_failures = self.bash_recording_failures.saturating_add(pending);
        }
    }

    fn check_input(&self, token: &CancellationToken) -> Result<(), PromptError> {
        if self.closing() {
            return Err(PromptError::Persist(crate::writer::WriteError::Closed));
        }
        if token.is_cancelled() {
            return Err(PromptError::Cancelled);
        }
        Ok(())
    }

    fn check_prompt(
        &self,
        token: &CancellationToken,
        writer: &SessionWriter,
    ) -> Result<(), PromptError> {
        self.check_input(token)?;
        if let Some(error) = writer.persist_error() {
            return Err(PromptError::Persist(error));
        }
        if !self.active && self.settled.is_some() {
            return Err(PromptError::Compacting);
        }
        Ok(())
    }

    fn abort(&mut self, agent: &Agent) -> Option<Settled> {
        std::mem::take(&mut self.preflight_token).cancel();
        self.request_cancel(agent);
        self.settled.clone()
    }

    fn request_cancel(&mut self, agent: &Agent) {
        if self.active {
            // The awakened listener must reacquire this lock before returning to the agent.
            self.run_token.cancel();
            agent.abort();
        }
        if let Some(cancel) = self.retry_cancel.take() {
            cancel.notify_one();
        }
        if let Some(token) = &self.compaction_token {
            token.cancel();
        }
        if let Some(token) = &self.branch_summary_token {
            token.cancel();
        }
    }

    fn emit_queue_update(&mut self) {
        let event = SessionEvent::QueueUpdate {
            steering: self
                .steering_messages
                .iter()
                .map(user_content_text)
                .collect(),
            follow_up: self
                .follow_up_messages
                .iter()
                .map(user_content_text)
                .collect(),
        };
        self.push(&event, std::iter::empty());
    }
}

enum AppendSource {
    Prompt,
    Shell,
    Session,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, MutableState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn agent(&self) -> Option<Arc<Agent>> {
        self.agent.get().and_then(Weak::upgrade)
    }

    fn model_selection(&self, agent: &Agent) -> (Option<Model>, ModelThinkingLevel) {
        // A model change and its clamped level are published under the session lock.
        let _state = self.lock();
        (agent.selected_model(), agent.thinking_level())
    }

    fn context_window(&self) -> u64 {
        compaction::current_model(self).map_or(0, |model| model.context_window)
    }

    pub(crate) fn settings(&self) -> std::sync::MutexGuard<'_, ovo_config::SettingsManager> {
        self.settings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// `settingsManager.getRetrySettings()` converted to the agent-turn
    /// retry shape, read where upstream reads it.
    pub(crate) fn retry_config(&self) -> recovery::RetryConfig {
        let retry = self.settings().retry_settings();
        recovery::RetryConfig {
            enabled: retry.enabled,
            max_retries: ovo_config::settings::json_number_as_u32(retry.max_retries),
            base_delay_ms: ovo_config::settings::json_number_as_u64(retry.base_delay_ms),
            max_agent_delay_ms: ovo_config::settings::json_number_as_u64(retry.max_agent_delay_ms),
        }
    }

    /// `settingsManager.getRetrySettings()` converted to the stream retry
    /// policy summarization calls receive where upstream passes it.
    pub(crate) fn summarization_retry(&self) -> ovo_ai::retry::RetryPolicy {
        let retry = self.settings().retry_settings();
        let mut policy = ovo_ai::retry::RetryPolicy::default();
        policy.enabled = retry.enabled;
        policy.max_retries = ovo_config::settings::json_number_as_u32(retry.max_retries);
        policy.base_delay_ms = retry.base_delay_ms;
        policy.max_agent_delay_ms = Some(retry.max_agent_delay_ms);
        policy
    }

    /// `settingsManager.getCompactionSettings(model)` at one compaction decision.
    pub(crate) fn compaction_settings(
        &self,
        model: Option<&Model>,
    ) -> Result<crate::compaction::CompactionSettings, SessionSettingsError> {
        let key = model.map(|model| (model.provider.as_str(), model.id.as_str()));
        let resolved = self.settings().compaction_settings(key)?;
        Ok(crate::compaction::CompactionSettings {
            enabled: resolved.enabled,
            reserve_tokens: resolved.reserve_tokens,
            keep_recent_tokens: resolved.keep_recent_tokens,
        })
    }

    /// `settingsManager.getBranchSummarySettings().reserveTokens`.
    pub(crate) fn branch_summary_reserve_tokens(&self) -> u64 {
        ovo_config::settings::json_number_as_u64(
            self.settings().branch_summary_settings().reserve_tokens,
        )
    }

    /// `settingsManager.getImageAutoResize()`.
    pub(crate) fn image_auto_resize(&self) -> bool {
        self.settings().image_auto_resize()
    }

    /// `settingsManager.getBlockImages()`.
    pub(crate) fn block_images(&self) -> bool {
        self.settings().block_images()
    }

    // The first mutating send commits the operation. Cancellation takes this
    // same lock, and only the returned reply can wait for the writer.
    fn dispatch<T>(&self, token: &CancellationToken, enqueue: impl FnOnce() -> T) -> Option<T> {
        let state = self.lock();
        let reply = (!token.is_cancelled()).then(enqueue);
        drop(state);
        reply
    }

    fn append<E: crate::writer::AppendEntry>(
        &self,
        source: AppendSource,
        entry: E,
    ) -> impl Future<Output = Result<E::Receipt, crate::writer::WriteError>> {
        self.writer.append(entry).inspect_err(move |error| {
            let mut state = self.lock();
            state.note_writer_poison();
            // A poisoned writer can lose both a turn and every deferred shell.
            // Attribute each failed append before settlement drains the batch.
            match source {
                AppendSource::Prompt => state.prompt_recording_failure = Some(error.clone()),
                AppendSource::Shell => {
                    state.bash_recording_failures = state.bash_recording_failures.saturating_add(1);
                }
                AppendSource::Session => {}
            }
            drop(state);
            if let Some(agent) = self.agent() {
                agent.abort();
            }
        })
    }
}

struct Listener {
    shared: Arc<Shared>,
}

impl Listener {
    fn complete_retry(&self, assistant: &AssistantMessage) -> Option<u32> {
        if matches!(
            assistant.stop_reason,
            StopReason::Error | StopReason::Aborted
        ) || self.shared.writer.persist_error().is_some()
        {
            return None;
        }
        let attempt = std::mem::take(&mut self.shared.lock().retry_attempt);
        (attempt > 0).then_some(attempt)
    }
}

impl Shared {
    /// Normalize the claimed delivery once, before the agent emits its start.
    fn delivery_time_user_message(&self, message: &AgentMessage) -> Option<AgentMessage> {
        let AgentMessage::User(user) = message else {
            return None;
        };
        {
            let mut state = self.lock();
            // Only a prefix already taken by the driver can have started.
            let (steering, follow_up) = self.agent()?.pending_queue_counts();
            if state.steering_messages.len() > steering
                && state.steering_messages.front() == Some(user)
            {
                state.steering_messages.pop_front();
            } else if state.follow_up_messages.len() > follow_up
                && state.follow_up_messages.front() == Some(user)
            {
                state.follow_up_messages.pop_front();
            } else {
                return None;
            }
            state.emit_queue_update();
        }
        if matches!(&user.content, TextOrBlocksWithImages::Blocks(blocks) if blocks.len() == 1) {
            return None;
        }
        Some(normalize_queued_message_images(
            message,
            compaction::current_model(self).as_ref(),
            self.image_auto_resize(),
        ))
    }
}

impl Listener {
    async fn record_message(
        &self,
        message: &AgentMessage,
    ) -> Result<(), crate::writer::WriteError> {
        let entry = message_entry(message);
        let write = {
            // Classify and enqueue under the same lock as model changes.
            // A later corrective append could be lost on a crash.
            let _state = self.shared.lock();
            let entry = match entry {
                NewEntry::Message(AgentMessage::Assistant(answer))
                    if let Some(model) = compaction::current_model(&self.shared)
                        && (&answer.provider, &answer.model) != (&model.provider, &model.id) =>
                {
                    NewEntry::LateAssistant(answer)
                }
                other => other,
            };
            self.shared.append(AppendSource::Prompt, entry)
        };
        write.await?;
        Ok(())
    }

    async fn handle_event(&self, event: &AgentEvent) {
        if matches!(
            event,
            AgentEvent::MessageStart {
                message: AgentMessage::User(_)
            }
        ) {
            self.shared.lock().overflow_recovery_attempted = false;
        }
        let token = self.shared.lock().run_token.clone();
        if let AgentEvent::AgentEnd { messages } = event {
            let (attempt, aborted) = {
                let state = self.shared.lock();
                (
                    state.retry_attempt,
                    state.run_token.is_cancelled() || self.shared.writer.persist_error().is_some(),
                )
            };
            let will_retry = recovery::retryable_assistant(
                messages,
                self.shared.context_window(),
                attempt,
                aborted,
                self.shared.retry_config(),
            );
            let session_event = SessionEvent::AgentEnd {
                messages: messages.clone(),
                will_retry,
            };
            self.shared.emit_output(session_event, &token).await;
        } else if let Some(forwarded) = SessionEvent::from_agent(event) {
            self.shared.emit_output(forwarded, &token).await;
        }

        let AgentEvent::MessageEnd { message } = event else {
            return;
        };
        if matches!(message, AgentMessage::Assistant(assistant) if !matches!(assistant.stop_reason, StopReason::Error | StopReason::Length))
        {
            self.shared.lock().overflow_recovery_attempted = false;
        }
        drop(self.record_message(message).await);
        if let AgentMessage::Assistant(assistant) = message {
            self.shared.lock().run_last_assistant = Some(assistant.as_ref().clone());
            let retry_success = self.complete_retry(assistant);
            if let Some(attempt) = retry_success {
                self.shared.emit(&SessionEvent::AutoRetryEnd {
                    success: true,
                    attempt,
                    final_error: None,
                });
            }
        }
    }
}

impl AgentListener for Listener {
    fn on_event<'a>(&'a self, event: &'a AgentEvent) -> BoxFuture<'a, ()> {
        Box::pin(self.handle_event(event))
    }
}

/// Inputs of one `prompt` call beyond the text (upstream `PromptOptions`,
/// agent-session.ts L2229-L2234).
#[non_exhaustive]
pub struct PromptOptions {
    /// Image attachments.
    pub images: Vec<ovo_ai::types::content::ImageContent>,
    /// Origin passed to extension `input` hooks.
    pub source: ovo_ext::InputSource,
    /// Where the prompt goes when a run is active; without it a mid-run
    /// prompt fails with the upstream already-processing error.
    pub streaming_behavior: Option<StreamingBehavior>,
    /// Whether to dispatch extension commands and expand skill/template commands.
    /// Defaults to `true` for user prompts and `false` for `send_user_message`.
    pub expand_templates: bool,
    /// Receive a skill diagnostic during preparation, even if the prompt
    /// is subsequently rejected. Consumes the error instead of returning it.
    pub on_expansion_error: Option<
        Box<dyn FnOnce(crate::resources::expand::ExpansionError) -> BoxFuture<'static, ()> + Send>,
    >,
    /// Awaited once after preparation and before the first agent request.
    /// A failed acknowledgement cancels startup.
    pub on_started: Option<BoxFuture<'static, Result<(), PromptError>>>,
}

impl Default for PromptOptions {
    fn default() -> Self {
        Self {
            images: Vec::new(),
            source: ovo_ext::InputSource::default(),
            streaming_behavior: None,
            expand_templates: true,
            on_expansion_error: None,
            on_started: None,
        }
    }
}

impl std::fmt::Debug for PromptOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PromptOptions")
            .field("streaming_behavior", &self.streaming_behavior)
            .field("on_started", &self.on_started.is_some())
            .finish_non_exhaustive()
    }
}

/// Disposition of one `steer` or `follow_up` call.
#[derive(Debug)]
pub enum QueueOutcome {
    /// The input entered the queue; carries any skill expansion error.
    Queued {
        /// Skill expansion failure, if any.
        expansion_error: Option<crate::resources::expand::ExpansionError>,
    },
    /// An extension `input` handler intercepted the message without queueing it.
    Handled,
}

/// What became of one `prompt` call (the upstream preflight disposition,
/// agent-session.ts L2224-L2353).
#[must_use]
pub enum PromptOutcome {
    /// A run started; drive its events to completion.
    Started(PromptRun),
    /// The message entered the active run's queue; there is no stream, so
    /// upstream's `prompt()` resolves immediately here too.
    Queued {
        /// Skill expansion failure, carried like the started case.
        expansion_error: Option<crate::resources::expand::ExpansionError>,
    },
    /// An extension handled the prompt without sending a provider request.
    Handled,
}

impl std::fmt::Debug for PromptOutcome {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Started(_) => formatter.write_str("PromptOutcome::Started"),
            Self::Queued { .. } => formatter.write_str("PromptOutcome::Queued"),
            Self::Handled => formatter.write_str("PromptOutcome::Handled"),
        }
    }
}

/// Event stream of one prompt. It closes after [`SessionEvent::AgentSettled`].
///
/// An unread run stops the agent at 256 events. Await [`Self::outcome`] to
/// skip the events. Dropping the run or its pending outcome cancels it.
pub struct PromptRun {
    _guard: RunGuard,
    receiver: SessionEvents,
    outcome: SharedFuture<oneshot::Receiver<Result<(), PromptError>>>,
    /// Skill expansion failure of this prompt; print mode writes it as
    /// `Extension error (<path>): <message>`.
    pub expansion_error: Option<crate::resources::expand::ExpansionError>,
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
        Pin::new(&mut self.receiver).poll_next(context)
    }
}

impl PromptRun {
    /// Wait for the post-run loop and return its outcome.
    ///
    /// The event receiver closes first: a caller that skips the stream must
    /// not apply backpressure while waiting for settlement.
    ///
    /// # Errors
    /// Returns a settings or continuation failure after the run. A failure message in
    /// the transcript is a settled run and therefore `Ok(())`, as upstream's
    /// `prompt` promise resolves there.
    pub async fn outcome(self) -> Result<(), PromptError> {
        drop(self.receiver);
        self.outcome.await.unwrap_or(Err(PromptError::Agent))
    }
}

// Tools may await filesystem work after the agent checks cancellation.
// Serialize the actual backend call with the owning run’s cancellation.
struct ToolExecutor {
    state: Arc<Mutex<MutableState>>,
    backend: Arc<dyn Executor>,
}

impl ToolExecutor {
    fn dispatch<T>(
        &self,
        request: ovo_tools::ExecRequest,
        start: impl FnOnce(ovo_tools::ExecRequest) -> T,
    ) -> Option<T> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.run_token.is_cancelled() || request.signal.is_cancelled() {
            return None;
        }
        let run = start(request);
        drop(state);
        Some(run)
    }
}

impl Executor for ToolExecutor {
    fn open_stdio(
        &self,
        request: ovo_tools::ExecRequest,
    ) -> BoxFuture<'static, Result<ovo_tools::StdioRun, ovo_tools::ExecError>> {
        self.dispatch(request, |req| self.backend.open_stdio(req))
            .unwrap_or_else(|| Box::pin(async { Err(ovo_tools::ExecError::Aborted) }))
    }

    fn exec(&self, request: ovo_tools::ExecRequest) -> ovo_tools::ExecRun {
        self.dispatch(request, |req| self.backend.exec(req))
            .unwrap_or_else(|| {
                Box::pin(futures::stream::once(async {
                    ovo_tools::ExecEvent::Exit(Err(ovo_tools::ExecError::Aborted))
                }))
            })
    }
}

/// Print-mode runtime; share it in an `Arc` when prompting and aborting
/// concurrently.
pub struct AgentSession {
    agent: Arc<Agent>,
    settings_writer: Mutex<ovo_config::SettingsManager>,
    shared: Arc<Shared>,
    models: Arc<ovo_ai::models::Models>,
    pub(crate) spawner: Arc<dyn Spawn>,
    pub(crate) credentials: Option<Arc<ovo_ai::auth::store::RuntimeCredentials>>,
    sources: Arc<dyn Sources>,
    package_dir: PathBuf,
    cwd: PathBuf,
    home: PathBuf,
    executor: Arc<dyn Executor>,
    shell_executor: Arc<dyn Executor>,
    shell_environment: Mutex<ShellEnvironment>,
    registry: Mutex<Arc<ToolRegistry>>,
    exclude_tools: Vec<String>,
    active_tools: Arc<Mutex<Vec<String>>>,
    declared_tools: Mutex<Vec<String>>,
    system_base: Mutex<SystemPromptOptions>,
    run_prompt_override: Mutex<Option<RunPromptOverride>>,
    resource_loader: Mutex<crate::resources::ResourceLoader>,
    resource_reads: tokio_util::task::TaskTracker,
    bash_tasks: tokio_util::task::TaskTracker,
    tools_option: ToolsOption,
    session_id: String,
    session_file: Option<PathBuf>,
    model_fallback_message: Option<String>,
    scoped_models: Vec<crate::model::ScopedModel>,
    mode: ovo_ext::Mode,
    ui: Arc<dyn ovo_ext::ExtensionUi>,
    project_trusted: bool,
    context_gate: ovo_ext::ContextGate,
    self_weak: Arc<OnceLock<Weak<Self>>>,
    dynamic_tools: Mutex<Vec<(String, ovo_ext::ToolDefinition)>>,
    nested: Arc<nested::NestedToolCallRunner>,
}

struct RunPromptOverride {
    full_prompt: Option<String>,
    edits: ovo_ext::PromptEdits,
}

struct UserRunInput {
    text: String,
    images: Vec<ovo_ai::types::content::ImageContent>,
    streaming_behavior: Option<StreamingBehavior>,
    expansion_error: Option<crate::resources::expand::ExpansionError>,
    on_started: Option<BoxFuture<'static, Result<(), PromptError>>>,
}

struct CustomRunInput {
    text: String,
    message: AgentMessage,
    deliver_as: Option<ovo_ext::Delivery>,
}

enum RunInput {
    User(Box<UserRunInput>),
    Custom(Box<CustomRunInput>),
}

impl RunInput {
    fn hook_inputs(&self) -> (&str, &[ovo_ai::types::content::ImageContent]) {
        match self {
            Self::User(user) => (&user.text, &user.images),
            Self::Custom(custom) => (&custom.text, &[]),
        }
    }
}

enum ActiveCheck {
    Queued(PromptOutcome),
    Ready(RunInput),
}

enum Activation {
    Queued(PromptOutcome),
    Started(CancellationToken, RunInput),
}

impl RunPromptOverride {
    fn apply_to(edits: &ovo_ext::PromptEdits, options: &mut SystemPromptOptions) {
        if let Some(custom) = &edits.custom_prompt {
            options.custom_prompt = Some(custom.clone());
        }
        if let Some(append) = &edits.append_system_prompt {
            if !options.append_system_prompt.is_empty() {
                options.append_system_prompt.push_str("\n\n");
            }
            options.append_system_prompt.push_str(append);
        }
        for (name, body) in &edits.sections {
            if let Some(slot) = options.extra_sections.iter_mut().find(|(k, _)| k == name) {
                slot.1.clone_from(body);
            } else {
                options.extra_sections.push((name.clone(), body.clone()));
            }
        }
    }
}

impl std::fmt::Debug for AgentSession {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AgentSession")
            .field("session_id", &self.session_id)
            .field("session_file", &self.session_file)
            .finish_non_exhaustive()
    }
}

fn custom_draft_to_agent_message(
    draft: ovo_ext::CustomMessageDraft,
    timestamp: i64,
) -> Result<AgentMessage, ovo_ext::ExtensionError> {
    if draft.custom_type.is_empty() {
        return Err(ovo_ext::ExtensionError::Failed);
    }
    ovo_session::SessionMessage::Custom(ovo_session::CustomRoleMessage {
        custom_type: draft.custom_type,
        content: TextOrBlocksWithImages::Text(draft.content),
        display: draft.display,
        details: draft.details,
        timestamp,
    })
    .to_agent_message()
    .map_err(|_| ovo_ext::ExtensionError::Failed)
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
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    }
    let mut out = Vec::with_capacity(data.len() * 3 / 4);
    let mut bits = 0_u32;
    let mut count = 0_u32;
    for byte in data.bytes() {
        if byte == b'=' {
            break;
        }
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
    model: Option<&Model>,
    auto_resize: bool,
) -> (Vec<ovo_ai::types::content::ImageContent>, Vec<String>) {
    let resize = model
        .and_then(|model| model.input_limits)
        .and_then(|limits| limits.images)
        .and_then(|image_limits| image_limits.resize);
    let mut normalized = Vec::new();
    let mut hints = Vec::new();
    for image in images {
        let bytes = decode_base64_lenient(&image.data);
        match ovo_tools::process_image(&bytes, &image.mime_type, auto_resize, resize) {
            ovo_tools::ProcessedImage::Pass { data, mime_type } => {
                normalized.push(ovo_ai::types::content::ImageContent { data, mime_type });
            }
            ovo_tools::ProcessedImage::Failed { message } => hints.push(message),
            _ => {}
        }
    }
    (normalized, hints)
}

fn clear_pending(mirror: &mut VecDeque<UserMessage>, removed: &[AgentMessage]) -> Vec<String> {
    // Polling claims a prefix. Only the suffix is still in the agent queue,
    // even when a claimed image and a cleared image share the same text.
    for _ in removed {
        mirror.pop_back();
    }
    removed
        .iter()
        .filter_map(|message| match message {
            AgentMessage::User(user) => Some(user_content_text(user)),
            _ => None,
        })
        .collect()
}

/// `contentText(message.content, "")` over the typed user content: text
/// blocks concatenated without a separator.
fn user_content_text(message: &UserMessage) -> String {
    match &message.content {
        TextOrBlocksWithImages::Text(text) => text.clone(),
        TextOrBlocksWithImages::Blocks(blocks) => blocks
            .iter()
            .filter_map(|block| match block {
                UserContentBlock::Text(text) => Some(text.text.as_str()),
                _ => None,
            })
            .collect(),
        _ => String::new(),
    }
}

/// `_normalizeQueuedMessageImages` (agent-session.ts L2504-L2516): replace
/// the queued message's images with normalized ones and append failure
/// hints to its first text block. String content or a non-text first block
/// passes through, as upstream's early returns do.
fn normalize_queued_message_images(
    message: &AgentMessage,
    model: Option<&Model>,
    auto_resize: bool,
) -> AgentMessage {
    let AgentMessage::User(user) = message else {
        return message.clone();
    };
    let TextOrBlocksWithImages::Blocks(blocks) = &user.content else {
        return message.clone();
    };
    // Upstream reads only text and image blocks; future block kinds pass
    // through the filters untouched.
    let Some((first, rest)) = blocks.split_first() else {
        return message.clone();
    };
    let UserContentBlock::Text(first_text) = first else {
        return message.clone();
    };
    let images = rest
        .iter()
        .filter_map(|block| match block {
            UserContentBlock::Image(image) => Some(image.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    let (normalized_images, hints) = normalize_prompt_images(images, model, auto_resize);
    let text = if hints.is_empty() {
        first_text.text.clone()
    } else {
        format!("{}\n\n{}", first_text.text, hints.join("\n"))
    };
    let mut content = vec![UserContentBlock::Text(TextContent {
        text,
        text_signature: first_text.text_signature.clone(),
    })];
    content.extend(rest.iter().filter_map(|block| match block {
        UserContentBlock::Image(_) => None,
        _ => Some(block.clone()),
    }));
    content.extend(normalized_images.into_iter().map(UserContentBlock::Image));
    AgentMessage::User(UserMessage {
        content: TextOrBlocksWithImages::Blocks(content),
        timestamp: user.timestamp,
    })
}

/// Snapshot of a session read before the manager moves into the writer
/// thread. The fields mirror what `AgentSession::new` consults once, in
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

/// Agent queue mode back to the settings value; future modes upstream does
/// not know yet map onto the default like the forward conversion treats
/// unknown settings values.
const fn settings_queue_mode(mode: QueueMode) -> ovo_config::settings::SteeringMode {
    if matches!(mode, QueueMode::All) {
        ovo_config::settings::SteeringMode::All
    } else {
        ovo_config::settings::SteeringMode::OneAtATime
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
/// otherwise the session projection drives `initial_model_runtime`. The third
/// return value is the scoped pattern's explicit thinking level.
async fn resolve_initial_model(
    options: &AgentSessionOptions,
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
                chosen.thinking_level
            } else {
                None
            };
            return Ok((Some(chosen.model.clone()), None, thinking));
        }
    }
    let (model, fallback) = crate::model::initial_model_runtime(
        &options.models,
        snapshot
            .existing_context
            .model
            .as_ref()
            .filter(|_| snapshot.has_existing),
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
    options: &AgentSessionOptions,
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
struct ExtensionToolBridge {
    tool: Arc<dyn ovo_ext::ExtensionTool>,
    session: Arc<OnceLock<Weak<AgentSession>>>,
    gate: ovo_ext::ContextGate,
    nested: Arc<nested::NestedToolCallRunner>,
}

impl ovo_agent::AgentTool for ExtensionToolBridge {
    fn tool(&self) -> &ovo_ai::types::tool::Tool {
        self.tool.tool()
    }

    fn label(&self) -> &str {
        self.tool.label()
    }

    fn execution_mode(&self) -> Option<ovo_agent::ToolExecutionMode> {
        self.tool.execution_mode()
    }

    fn output_schema(&self) -> Option<&Map<String, Value>> {
        self.tool.output_schema()
    }

    fn prepare_arguments(&self, arguments: Map<String, Value>) -> Map<String, Value> {
        self.tool.prepare_arguments(arguments)
    }

    fn execute(&self, call: ovo_agent::ToolCallRequest) -> ovo_agent::ToolRun {
        let host = Arc::new(context::SessionHostContext::new(
            self.session.get().cloned().unwrap_or_default(),
            self.gate.clone(),
        ));
        let ext_ctx = ovo_ext::ExtensionContext::new(self.gate.clone(), host);
        let nested_host = Arc::new(nested::SessionNestedHost::from_slot(
            &self.session,
            Arc::clone(&self.nested),
        ));
        let root_id = call.tool_call_id.clone();
        let tool_name = self.tool.tool().name.clone();
        let tool_ctx = ovo_ext::ExtensionToolContext::new(ext_ctx, root_id.clone())
            .with_signal(call.signal.clone())
            .with_nested(nested_host);
        let stream = self.tool.execute(call, tool_ctx);
        Box::pin(BridgedToolRun {
            inner: stream,
            nested: Arc::clone(&self.nested),
            root_id,
            tool_name,
            finished: false,
        })
    }
}

struct BridgedToolRun {
    inner: ovo_agent::ToolRun,
    nested: Arc<nested::NestedToolCallRunner>,
    root_id: String,
    tool_name: String,
    finished: bool,
}

impl Stream for BridgedToolRun {
    type Item = ovo_agent::ToolRunEvent;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        if self.finished {
            return Poll::Ready(None);
        }
        match self.inner.as_mut().poll_next(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Some(ovo_agent::ToolRunEvent::Update(update))) => {
                Poll::Ready(Some(ovo_agent::ToolRunEvent::Update(update)))
            }
            Poll::Ready(Some(ovo_agent::ToolRunEvent::Finished(Ok(mut result)))) => {
                self.finished = true;
                self.nested.apply_to_result(&self.root_id, &mut result);
                Poll::Ready(Some(ovo_agent::ToolRunEvent::Finished(Ok(result))))
            }
            Poll::Ready(Some(ovo_agent::ToolRunEvent::Finished(Err(error)))) => {
                self.finished = true;
                let mut result = ovo_agent::AgentToolResult::text(error.to_string());
                result.is_error = Some(true);
                self.nested.apply_to_result(&self.root_id, &mut result);
                Poll::Ready(Some(ovo_agent::ToolRunEvent::Finished(Ok(result))))
            }
            Poll::Ready(None) => {
                self.finished = true;
                let mut result = ovo_agent::AgentToolResult::text(format!(
                    "Tool \"{}\" finished without a result",
                    self.tool_name
                ));
                result.is_error = Some(true);
                self.nested.apply_to_result(&self.root_id, &mut result);
                Poll::Ready(Some(ovo_agent::ToolRunEvent::Finished(Ok(result))))
            }
            Poll::Ready(Some(other)) => Poll::Ready(Some(other)),
        }
    }
}

impl Drop for BridgedToolRun {
    fn drop(&mut self) {
        if !self.finished {
            self.nested.remove_root_scope(&self.root_id);
        }
    }
}

struct RegistryInputs<'a> {
    cwd: &'a std::path::Path,
    executor: &'a Arc<dyn Executor>,
    shell_temp_dir: Option<&'a PathBuf>,
    shell_bin_dir: Option<&'a PathBuf>,
    settings: &'a ovo_config::SettingsManager,
    home: &'a std::path::Path,
    extensions: &'a ovo_ext::Runner,
    dynamic_tools: &'a [(String, ovo_ext::ToolDefinition)],
    self_weak: &'a Arc<OnceLock<Weak<AgentSession>>>,
    context_gate: &'a ovo_ext::ContextGate,
    nested: &'a Arc<nested::NestedToolCallRunner>,
}

struct BuiltToolLoadout {
    registry: Arc<ToolRegistry>,
    declared_tools: ActiveTools,
    active_names: Vec<String>,
    declared_names: Vec<String>,
    shell_environment: ShellEnvironment,
}

fn build_tool_loadout(
    options: &AgentSessionOptions,
    snapshot: &SessionSnapshot,
    self_weak: &Arc<OnceLock<Weak<AgentSession>>>,
    context_gate: &ovo_ext::ContextGate,
    nested: &Arc<nested::NestedToolCallRunner>,
) -> Result<BuiltToolLoadout, CreateError> {
    let extensions = options.extensions.current();
    let (registry, shell_environment) = create_tool_registry(&RegistryInputs {
        cwd: &options.cwd,
        executor: &options.executor,
        shell_temp_dir: options.shell_temp_dir.as_ref(),
        shell_bin_dir: options.shell_bin_dir.as_ref(),
        settings: &options.settings,
        home: &options.home,
        extensions: &extensions,
        dynamic_tools: &[],
        self_weak,
        context_gate,
        nested,
    })
    .map_err(CreateError::ToolContext)?;
    let selected =
        selected_tool_names(&options.tools, options.settings.default_tools().as_deref())?;
    let (current, mut requested) = if uses_default_tools(&options.tools) && snapshot.has_existing {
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
    if matches!(
        options.tools,
        ToolsOption::Default
            | ToolsOption::Modify(_)
            | ToolsOption::NoBuiltin
            | ToolsOption::NoBuiltinModify(_)
    ) {
        for name in registry.extension_names() {
            if registry.is_activated_on_registration(name) && !requested.contains(name) {
                requested.push(name.clone());
            }
        }
    }
    let excluded = crate::tools::create_tool_name_matcher(&options.exclude_tools);
    if let ToolsOption::Allow(entries) = &options.tools {
        requested.extend(registry.allowlist_additions(entries, &requested, &excluded));
    }
    let mut active_tools_vec = registry.apply_tool_loadout(&current, &requested);
    if !options.exclude_tools.is_empty() {
        active_tools_vec.retain(|tool| !excluded(&tool.tool().name));
    }
    let active_names = active_tools_vec
        .iter()
        .map(|tool| tool.tool().name.clone())
        .collect::<Vec<_>>();
    let declared_tools = registry.apply_prepare_loadout(active_tools_vec);
    let declared_names = declared_tools
        .iter()
        .map(|tool| tool.tool().name.clone())
        .collect::<Vec<_>>();
    Ok(BuiltToolLoadout {
        registry,
        declared_tools,
        active_names,
        declared_names,
        shell_environment,
    })
}

/// The registry half of tool construction (`_buildRuntime`'s
/// `createAllToolDefinitions`): a fresh registry over the current
/// settings' shell and image values, plus the shell environment the
/// context carries.
fn create_tool_registry(
    inputs: &RegistryInputs<'_>,
) -> Result<(Arc<ToolRegistry>, ShellEnvironment), ovo_tools::ToolContextError> {
    let mut tool_context = ToolContext::new(inputs.cwd.to_path_buf(), Arc::clone(inputs.executor))?;
    if let Some(temp_dir) = inputs.shell_temp_dir {
        tool_context = tool_context.with_temp_dir(temp_dir.clone());
    }
    if let Some(bin_dir) = inputs.shell_bin_dir {
        tool_context = tool_context.with_bin_dir(Some(bin_dir.clone()));
    }
    tool_context.images.auto_resize = inputs.settings.image_auto_resize();
    let mut bash_options = ovo_tools::BashOptions::default();
    bash_options.command_prefix = inputs.settings.shell_command_prefix();
    // JavaScript's `if (customShellPath)` treats the empty string as absent.
    bash_options.shell_path = inputs
        .settings
        .shell_path(inputs.home)
        .filter(|path| !path.is_empty())
        .map(PathBuf::from);
    let mut registry = ToolRegistry::new(&tool_context, bash_options);
    for entry in inputs.extensions.tools() {
        let bridged = Arc::new(ExtensionToolBridge {
            tool: Arc::clone(&entry.value.tool),
            session: Arc::clone(inputs.self_weak),
            gate: inputs.context_gate.clone(),
            nested: Arc::clone(inputs.nested),
        });
        registry.insert_extension_tool(&entry.value, bridged);
    }
    for (_, definition) in inputs.dynamic_tools {
        let bridged = Arc::new(ExtensionToolBridge {
            tool: Arc::clone(&definition.tool),
            session: Arc::clone(inputs.self_weak),
            gate: inputs.context_gate.clone(),
            nested: Arc::clone(inputs.nested),
        });
        registry.insert_extension_tool(definition, bridged);
    }
    let registry = Arc::new(registry);
    let shell_environment = ShellEnvironment {
        temp_dir: tool_context.temp_dir.clone(),
        bin_dir: tool_context.bin_dir.clone(),
        env_base: tool_context.env_base,
    };
    Ok((registry, shell_environment))
}

/// Shell execution environment pieces shared by the bash tool and user
/// shell executions, captured from the tool context at construction.
#[derive(Clone, Debug)]
struct ShellEnvironment {
    temp_dir: PathBuf,
    bin_dir: Option<PathBuf>,
    env_base: ovo_tools::EnvBase,
}

fn model_entry(model: &Model) -> NewEntry {
    NewEntry::ModelChange {
        provider: model.provider.to_string(),
        model_id: model.id.clone(),
    }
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
                .append(model_entry(model))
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

/// `buildRequestOptions` (sdk.ts L193-L204): the request-time provider-retry
/// and idle-timeout triple — the effective timeout, the retry count when the
/// setting carries one, and the retry-delay ceiling.
fn stream_retry_values(
    settings: &ovo_config::SettingsManager,
) -> Result<(u64, Option<u32>, f64), SessionSettingsError> {
    let provider_retry = settings.provider_retry_settings();
    let idle_ms = ovo_config::settings::json_number_as_u64(settings.http_idle_timeout_ms()?);
    settings.websocket_connect_timeout_ms()?;
    let idle_fallback = if idle_ms == 0 { 2_147_483_647 } else { idle_ms };
    Ok((
        provider_retry
            .timeout_ms
            .map_or(idle_fallback, ovo_config::settings::json_number_as_u64),
        provider_retry
            .max_retries
            .map(ovo_config::settings::json_number_as_u32),
        provider_retry.max_retry_delay_ms,
    ))
}

/// Capture the live settings, writer status and models, never `Shared`:
/// `Shared` stores the closure itself.
fn attach_extension_transforms(
    extensions: &Arc<ovo_ext::Runner>,
    base: &mut ovo_ai::options::StreamOptions,
) {
    if extensions.has_header_transforms() {
        let runner = Arc::clone(extensions);
        base.transform_headers = Some(Arc::new(move |headers| {
            let runner = Arc::clone(&runner);
            Box::pin(async move {
                runner
                    .before_provider_headers(headers)
                    .await
                    .map_err(|_| ovo_ai::options::TransformError)
            })
        }));
    }
    if extensions.has_payload_transforms() {
        let runner = Arc::clone(extensions);
        base.on_payload = Some(Arc::new(move |payload, _| {
            let runner = Arc::clone(&runner);
            let payload = payload.clone();
            Box::pin(async move {
                runner
                    .before_provider_request(&payload)
                    .await
                    .map_err(|_| ovo_ai::options::TransformError)
            })
        }));
    }
}

fn build_stream_fn(
    shared: &Arc<Shared>,
    models: &Arc<ovo_ai::models::Models>,
) -> Arc<dyn ovo_agent::StreamFn> {
    let settings = Arc::clone(&shared.settings);
    let poison = shared.writer.poison.clone();
    let extensions = shared.extensions.clone();
    let models = Arc::clone(models);
    Arc::new(
        move |model: &Model,
              context: ovo_ai::transcript::TranscriptContext,
              mut per_call_options: SimpleStreamOptions| {
            // sdk.ts `buildRequestOptions` runs inside the stream function, so
            // these settings are request-time reads rather than creation-time
            // copies. Explicit per-call values win exactly as upstream's `??`.
            {
                let (timeout_ms, max_retries, max_retry_delay_ms) = stream_retry_values(
                    &settings
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                )?;
                per_call_options.base.timeout_ms.get_or_insert(timeout_ms);
                if per_call_options.base.max_retries.is_none() {
                    per_call_options.base.max_retries = max_retries;
                }
                per_call_options
                    .base
                    .max_retry_delay_ms
                    .get_or_insert(max_retry_delay_ms);
            }
            attach_extension_transforms(&extensions.current(), &mut per_call_options.base);
            let mut messages = context.into_messages();
            crate::system_prompt::bind_request_model(&mut messages, model);
            // Recheck each turn, summary stage and provider retry at dispatch.
            if let Some(error) = poison.borrow().as_ref() {
                return Err(ovo_agent::RunFailure(error.to_string()));
            }
            Ok(models.stream_simple(
                model,
                &ovo_ai::types::context::Context {
                    system_prompt: None,
                    messages,
                    tools: None,
                },
                Some(per_call_options),
            ))
        },
    )
}

/// Construct the agent with the stream function, initial state, hooks, and
/// listener wired to the shared runtime state.
fn build_agent(
    options: &AgentSessionOptions,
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
    {
        let settings = shared.settings();
        stream_options.thinking_budgets = settings
            .thinking_budgets()
            .and_then(|budgets| thinking_budgets_from_raw(&budgets.raw));
    }
    stream_options.base.session_id = Some(snapshot.session_id.clone());
    let stream_fn = build_stream_fn(shared, &options.models);
    *shared
        .stream_fn
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&stream_fn));
    *shared
        .base_stream_options
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(stream_options.clone());
    // sdk.js L287: the agent carries the `maxRetryDelayMs` of its creation on
    // every loop config, so an ordinary request keeps this cap no matter what
    // a reload changes; the `??` fallback inside the stream closure only ever
    // fires for summary requests, which are built off `base_stream_options`
    // stored above and therefore read the current cap.
    stream_options.base.max_retry_delay_ms = Some(
        shared
            .settings()
            .provider_retry_settings()
            .max_retry_delay_ms,
    );
    let mut agent_options = AgentOptions::new(stream_fn);
    agent_options.initial_state.system_prompt = None;
    agent_options.initial_state.model = selected_model;
    agent_options.initial_state.thinking_level = Some(thinking);
    agent_options.initial_state.tools = Vec::new();
    agent_options.initial_state.messages = messages;
    agent_options.hooks = Arc::new(compaction::Hooks::new(Arc::clone(shared)));
    agent_options.stream_options = stream_options;
    agent_options.steering_mode = queue_mode(shared.settings().steering_mode());
    agent_options.follow_up_mode = queue_mode(shared.settings().follow_up_mode());
    agent_options.listener = Some(Arc::new(Listener {
        shared: Arc::clone(shared),
    }));
    Arc::new(Agent::new(agent_options, Arc::clone(&options.spawner)))
}

/// Build the base `SystemPromptOptions` from the working directory, package
/// directory, the active tool registry's snippets and guidelines, and the
/// loaded resources — the one builder shared by construction and reload.
fn build_system_prompt_base(
    cwd: &std::path::Path,
    package_dir: &std::path::Path,
    registry: &ToolRegistry,
    active_names: Vec<String>,
    resources: &crate::resources::Resources,
) -> SystemPromptOptions {
    let mut prompt_options = SystemPromptOptions::new(
        cwd.to_string_lossy().into_owned(),
        package_dir.to_path_buf(),
    );
    prompt_options.selected_tools = active_names;
    prompt_options.tool_snippets = registry.snippets().to_vec();
    prompt_options.tool_guidelines = registry.guidelines().to_vec();
    prompt_options
        .custom_prompt
        .clone_from(&resources.custom_prompt);
    prompt_options
        .append_system_prompt
        .clone_from(&resources.append_system_prompt);
    prompt_options
        .context_files
        .clone_from(&resources.context_files);
    prompt_options.skills.clone_from(&resources.skills);
    prompt_options
}

// Use the typed accessors on a value snapshot, without serializing or
// reloading the document. Only the writer owns the two source scopes.
fn effective_settings(source: &ovo_config::SettingsManager) -> ovo_config::SettingsManager {
    let mut view = ovo_config::SettingsManager::in_memory(Map::new());
    view.apply_overrides(source.settings());
    view
}

impl AgentSession {
    fn edit_settings<T>(&self, edit: impl FnOnce(&mut ovo_config::SettingsManager) -> T) -> T {
        let mut writer = self
            .settings_writer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let result = edit(&mut writer);
        let updated = effective_settings(&writer);
        let previous = std::mem::replace(&mut *self.shared.settings(), updated);
        drop(writer);
        drop(previous);
        result
    }

    /// Construct a runtime over a session manager.
    ///
    /// # Errors
    /// Returns [`CreateError`] for invalid tool context/selection, writer
    /// creation, initial persistence, or model availability failures.
    pub async fn new(
        mut options: AgentSessionOptions,
        session: SessionManager,
    ) -> Result<Self, CreateError> {
        let snapshot = SessionSnapshot::from(&session);
        let writer = Arc::new(SessionWriter::spawn(session).map_err(CreateError::WriterSpawn)?);

        let (model, fallback, scoped_thinking) = resolve_initial_model(&options, &snapshot).await?;
        let thinking = resolve_thinking_level(&options, &snapshot, model.as_ref(), scoped_thinking);

        let state = Arc::new(Mutex::new(MutableState {
            extensions: extensions::ExtensionRoute::Live(options.extensions.clone()),
            ..MutableState::default()
        }));
        let shell_executor = Arc::clone(&options.executor);
        options.executor = Arc::new(ToolExecutor {
            state: Arc::clone(&state),
            backend: Arc::clone(&shell_executor),
        });
        let context_gate = ovo_ext::ContextGate::new();
        let self_weak = Arc::new(OnceLock::new());
        let nested = Arc::new(nested::NestedToolCallRunner::new());
        let BuiltToolLoadout {
            registry,
            declared_tools,
            active_names,
            declared_names,
            shell_environment,
        } = build_tool_loadout(&options, &snapshot, &self_weak, &context_gate, &nested)?;
        persist_initial_state(&writer, &snapshot, model.as_ref(), thinking).await?;
        let shared = Arc::new(Shared {
            writer: Arc::clone(&writer),
            state,
            agent: OnceLock::new(),
            settings: Arc::new(Mutex::new(effective_settings(&options.settings))),
            stream_fn: Mutex::new(None),
            base_stream_options: Mutex::new(None),
            sources: Arc::clone(&options.sources),
            extensions: options.extensions.clone(),
        });
        let agent = build_agent(&options, &snapshot, thinking, model, &shared);
        drop(shared.agent.set(Arc::downgrade(&agent)));
        agent.set_tools(declared_tools);

        let prompt_options = build_system_prompt_base(
            &options.cwd,
            &options.package_dir,
            &registry,
            declared_names.clone(),
            options.resource_loader.resources(),
        );

        Ok(Self {
            agent,
            shared,
            settings_writer: Mutex::new(options.settings),
            registry: Mutex::new(registry),
            exclude_tools: options.exclude_tools.clone(),
            resource_loader: Mutex::new(options.resource_loader),
            resource_reads: tokio_util::task::TaskTracker::new(),
            bash_tasks: tokio_util::task::TaskTracker::new(),
            tools_option: options.tools.clone(),
            models: options.models,
            spawner: options.spawner,
            credentials: None,
            sources: options.sources,
            package_dir: options.package_dir,
            cwd: options.cwd.clone(),
            home: options.home.clone(),
            executor: options.executor,
            shell_executor,
            shell_environment: Mutex::new(shell_environment),
            active_tools: Arc::new(Mutex::new(active_names)),
            declared_tools: Mutex::new(declared_names),
            system_base: Mutex::new(prompt_options),
            run_prompt_override: Mutex::new(None),
            session_id: snapshot.session_id,
            session_file: snapshot.session_file,
            model_fallback_message: fallback,
            scoped_models: options.scoped_models,
            mode: options.mode,
            ui: if matches!(options.mode, ovo_ext::Mode::Print | ovo_ext::Mode::Json) {
                Arc::new(ovo_ext::NoopUi)
            } else {
                Arc::new(ovo_ext::PromptDepthUi::new(
                    options.ui,
                    options.extensions.clone(),
                ))
            },
            project_trusted: options.project_trusted,
            context_gate,
            self_weak,
            dynamic_tools: Mutex::new(Vec::new()),
            nested,
        })
    }

    /// Policy-bound backend for session services independent of a prompt run.
    #[must_use]
    pub const fn session_executor(&self) -> &Arc<dyn Executor> {
        &self.shell_executor
    }

    /// Read the selected model and its effective thinking level together.
    #[must_use]
    pub fn model_selection(&self) -> (Option<Model>, ModelThinkingLevel) {
        self.shared.model_selection(&self.agent)
    }

    /// Currently selected model (`this.model`): the live selection,
    /// which `set_model`/`cycle_model` replace.
    #[must_use]
    pub fn model(&self) -> Option<Model> {
        self.agent.selected_model()
    }

    /// Effective thinking level.
    #[must_use]
    pub fn thinking_level(&self) -> ModelThinkingLevel {
        self.agent.thinking_level()
    }

    /// Whether settings enable automatic context compaction.
    #[must_use]
    pub fn auto_compaction_enabled(&self) -> bool {
        self.shared.settings().compaction_enabled()
    }

    /// Current transcript size without copying the messages.
    #[must_use]
    pub fn message_count(&self) -> usize {
        self.agent.message_count()
    }

    /// Last nonblank assistant reply. A normal stop ends the search even
    /// when the reply contains no text.
    #[must_use]
    pub fn last_assistant_text(&self) -> Option<String> {
        self.agent.last_assistant_text()
    }

    /// The final transcript message without cloning prefix messages.
    #[must_use]
    pub fn last_message(&self) -> Option<AgentMessage> {
        self.agent.last_message()
    }

    /// Current agent transcript.
    #[must_use]
    pub fn messages(&self) -> Vec<AgentMessage> {
        self.agent.messages()
    }

    /// Current structured system prompt text.
    #[must_use]
    pub fn system_prompt(&self) -> String {
        let full = self
            .run_prompt_override
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .and_then(|ov| ov.full_prompt.clone());
        if let Some(full) = full {
            return full;
        }
        build_system_prompt(&self.prompt_options(self.model().as_ref()))
    }

    /// Active built-in and extension tool names.
    #[must_use]
    pub fn active_tool_names(&self) -> Vec<String> {
        self.active_tools
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn declared_tool_names(&self) -> Vec<String> {
        self.declared_tools
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Tools callable from nested `ExtensionToolContext::execute_tool` calls
    /// (upstream `_getCallableTools()`).
    pub(super) fn callable_tools(&self) -> Vec<Arc<dyn ovo_agent::AgentTool>> {
        if matches!(self.tools_option, ToolsOption::None) {
            return Vec::new();
        }
        let excluded = crate::tools::create_tool_name_matcher(&self.exclude_tools);
        let allowed = match &self.tools_option {
            ToolsOption::Allow(entries) => Some(crate::tools::create_tool_name_matcher(entries)),
            _ => None,
        };
        let registry = self.registry();
        let active: std::collections::HashSet<String> =
            self.active_tool_names().into_iter().collect();
        registry
            .names()
            .into_iter()
            .filter(|name| {
                !excluded(name)
                    && allowed.as_ref().is_none_or(|matcher| matcher(name))
                    && match registry.exposure(name) {
                        ovo_ext::ToolExposure::Codemode | ovo_ext::ToolExposure::Deferred => true,
                        ovo_ext::ToolExposure::Direct => active.contains(name),
                        ovo_ext::ToolExposure::Hidden | ovo_ext::ToolExposure::ModelOnly => false,
                    }
            })
            .filter_map(|name| registry.get(&name))
            .collect()
    }

    /// Replace dynamic tools owned by `owner`, withdrawing any tools removed by
    /// the replacement and rebuilding the live tool loadout.
    ///
    /// # Errors
    /// Returns [`ovo_tools::ToolContextError`] if rebuilding the tool context fails.
    pub(crate) fn replace_dynamic_tools(
        &self,
        owner: &str,
        tools: Vec<ovo_ext::ToolDefinition>,
    ) -> Result<(), ovo_tools::ToolContextError> {
        let (removed, added, dynamic_snapshot) = {
            let mut dynamic = self
                .dynamic_tools
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let removed: Vec<String> = dynamic
                .iter()
                .filter(|(existing_owner, _)| existing_owner == owner)
                .map(|(_, def)| def.name().to_owned())
                .collect();
            dynamic.retain(|(existing_owner, _)| existing_owner != owner);
            let added: Vec<String> = tools
                .iter()
                .filter(|def| {
                    def.default_active
                        && matches!(
                            def.exposure,
                            ovo_ext::ToolExposure::Direct | ovo_ext::ToolExposure::ModelOnly
                        )
                })
                .map(|def| def.name().to_owned())
                .collect();
            for tool in tools {
                dynamic.push((owner.to_owned(), tool));
            }
            (removed, added, dynamic.clone())
        };
        let shell = self.shell_environment();
        let settings = self.shared.settings();
        let extensions = self.extensions();
        let (registry, new_shell) = create_tool_registry(&RegistryInputs {
            cwd: &self.cwd,
            executor: &self.executor,
            shell_temp_dir: Some(&shell.temp_dir),
            shell_bin_dir: shell.bin_dir.as_ref(),
            settings: &settings,
            home: &self.home,
            extensions: &extensions,
            dynamic_tools: &dynamic_snapshot,
            self_weak: &self.self_weak,
            context_gate: &self.context_gate,
            nested: &self.nested,
        })?;
        drop(settings);
        *self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Arc::clone(&registry);
        *self
            .shell_environment
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = new_shell;

        let current = self.active_tool_names();
        let mut next: Vec<String> = current
            .iter()
            .filter(|name| !removed.contains(name) || added.contains(name))
            .cloned()
            .collect();
        self.append_allowed_dynamic_tools(&added, &mut next);
        self.apply_registry_loadout(&registry, &current, &next);
        Ok(())
    }

    fn append_allowed_dynamic_tools(&self, added: &[String], next: &mut Vec<String>) {
        if matches!(self.tools_option, ToolsOption::None) {
            return;
        }
        let excluded = crate::tools::create_tool_name_matcher(&self.exclude_tools);
        let allow_matcher = match &self.tools_option {
            ToolsOption::Allow(entries) => Some(crate::tools::create_tool_name_matcher(entries)),
            _ => None,
        };
        for name in added {
            if !next.contains(name)
                && !excluded(name)
                && allow_matcher.as_ref().is_none_or(|allowed| allowed(name))
            {
                next.push(name.clone());
            }
        }
    }

    /// Replace the active tool names (ignoring unknown and non-declarable tools).
    pub(crate) fn set_active_tool_names(&self, names: &[String]) {
        let registry = self.registry();
        let current = self.active_tool_names();
        let filtered: Vec<String> = names
            .iter()
            .filter(|name| registry.is_declarable(name))
            .cloned()
            .collect();
        self.apply_registry_loadout(&registry, &current, &filtered);
    }

    fn apply_registry_loadout(
        &self,
        registry: &ToolRegistry,
        current: &[String],
        requested: &[String],
    ) {
        let loadout = registry.apply_tool_loadout(current, requested);
        let active_names = loadout
            .iter()
            .map(|tool| tool.tool().name.clone())
            .collect::<Vec<_>>();
        let declared = registry.apply_prepare_loadout(loadout);
        let declared_names = declared
            .iter()
            .map(|tool| tool.tool().name.clone())
            .collect::<Vec<_>>();
        self.agent.set_tools(declared);
        self.active_tools
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone_from(&active_names);
        self.declared_tools
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone_from(&declared_names);
        let resources = self
            .resource_loader
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resources()
            .clone();
        let base = build_system_prompt_base(
            &self.cwd,
            &self.package_dir,
            registry,
            declared_names,
            &resources,
        );
        *self
            .system_base
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = base;
    }

    pub(crate) fn registry(&self) -> Arc<ToolRegistry> {
        Arc::clone(
            &self
                .registry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }

    fn shell_environment(&self) -> ShellEnvironment {
        self.shell_environment
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// A snapshot of the currently loaded resources.
    #[must_use]
    pub fn resources(&self) -> crate::resources::Resources {
        self.resource_loader
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resources()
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

    /// Export the live session to a self-contained offline HTML document.
    ///
    /// Live snapshots include `systemPrompt` and active `tools` declarations.
    ///
    /// # Errors
    /// Returns [`crate::export::ExportError`] for in-memory, unstarted,
    /// aliased, non-regular, or unwritable targets.
    pub async fn export_html(
        &self,
        output: Option<&std::path::Path>,
    ) -> Result<PathBuf, crate::export::ExportError> {
        let Some(session_file) = self.session_file.clone() else {
            return Err(crate::export::ExportError::InMemory);
        };
        let (header, entries, leaf_id) = self
            .read_session(|manager| {
                let session = manager.session();
                (
                    session.header().as_map().clone(),
                    session
                        .entries()
                        .map(|entry| entry.as_map().clone())
                        .collect::<Vec<_>>(),
                    session.leaf_id().map(str::to_owned),
                )
            })
            .await
            .map_err(|error| crate::export::ExportError::InvalidSession(error.to_string()))?;
        let system_prompt = self.system_prompt();
        let registry = self.registry();
        let tools = self
            .active_tool_names()
            .into_iter()
            .filter_map(|name| {
                registry.get(&name).map(|tool| {
                    let def = tool.tool();
                    crate::export::ExportToolDefinition {
                        name: def.name.clone(),
                        description: def.description.clone(),
                        parameters: Value::Object(def.parameters.clone()),
                    }
                })
            })
            .collect();
        let snapshot = crate::export::ExportSnapshot {
            header,
            entries,
            leaf_id,
            system_prompt: Some(system_prompt),
            tools: Some(tools),
        };
        crate::export::export_live_snapshot(Some(&session_file), output, &self.cwd, &snapshot)
    }

    /// Model fallback or no-model guidance produced at construction.
    #[must_use]
    pub fn model_fallback_message(&self) -> Option<String> {
        self.model_fallback_message.clone()
    }

    /// `/skill:…` and `/template` expansion over the currently loaded
    /// resources, in upstream order.
    async fn expand_command_text(
        &self,
        text: &str,
    ) -> (String, Option<crate::resources::expand::ExpansionError>) {
        use crate::resources::{expand, templates::expand_prompt_template};

        let (skill, templates) = {
            let loader = self
                .resource_loader
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let resources = loader.resources();
            let Some(skill) = expand::skill_command(text, &resources.skills) else {
                return (expand_prompt_template(text, &resources.templates), None);
            };
            let templates = Arc::clone(&resources.templates);
            drop(loader);
            (skill, templates)
        };
        let (text, error) = skill.expand(text, &self.resource_reads).await;
        // A rendered skill starts with '<'. Only the original slash input
        // returned on failure can still name a prompt template.
        match error {
            None => (text, None),
            Some(error) => (expand_prompt_template(&text, &templates), Some(error)),
        }
    }

    fn prompt_options(&self, model: Option<&Model>) -> SystemPromptOptions {
        let mut options = self
            .system_base
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(ov) = self
            .run_prompt_override
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            RunPromptOverride::apply_to(&ov.edits, &mut options);
        }
        options.selected_tools = self.declared_tool_names();
        options.model = model.map(SystemPromptModel::from);
        options
    }

    fn system_patch(&self, now: i64, model: Option<&Model>) -> Option<AgentMessage> {
        let llm_messages = self
            .agent
            .messages()
            .into_iter()
            .filter_map(|message| match message {
                AgentMessage::System(system) => {
                    Some(ovo_ai::types::message::Message::System(system))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        let current = get_current_system_message(&llm_messages)
            .and_then(|message| message.sections)
            .unwrap_or_default();
        let full = self
            .run_prompt_override
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .and_then(|ov| ov.full_prompt.clone());
        let desired = full.map_or_else(
            || build_system_prompt_sections(&self.prompt_options(model)),
            |text| vec![("preamble".to_owned(), text)],
        );
        let patch = diff_system_prompt_sections(&current, &desired)?;
        Some(AgentMessage::System(SystemMessage {
            content: TextOrBlocks::Text(String::new()),
            sections: Some(patch),
            tools_added: None,
            tools_removed: None,
            timestamp: now,
        }))
    }

    fn starting_messages(
        &self,
        text: String,
        images: Vec<ovo_ai::types::content::ImageContent>,
    ) -> Vec<AgentMessage> {
        let now = self.sources.now_ms();
        let model = self.model();
        let mut starting = Vec::new();
        if let Some(system) = self.system_patch(now, model.as_ref()) {
            starting.push(system);
        }
        let (images, hints) =
            normalize_prompt_images(images, model.as_ref(), self.shared.image_auto_resize());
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

        starting
    }

    async fn thinking_selection_change(&self) -> Option<NewEntry> {
        let (model, thinking) = self.model_selection();
        let model = model?;
        self.shared
            .writer
            // Starting a prompt only reconciles an existing selection; it
            // must not seed an unconfigured branch after tree navigation.
            .read(move |manager| select::thinking_override(manager, &model, thinking, None))
            .await?
    }

    async fn run_before_agent_start(
        &self,
        text: &str,
        images: &[ovo_ai::types::content::ImageContent],
    ) -> Result<Vec<AgentMessage>, PromptError> {
        *self
            .run_prompt_override
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        let base = self.prompt_options(self.model().as_ref());
        let start_edits = self
            .extensions()
            .before_agent_start(
                ovo_ext::BeforeAgentStartEvent {
                    prompt: text.to_owned(),
                    images: images.to_vec(),
                    system_prompt: build_system_prompt(&base),
                },
                |edits| {
                    let mut options = base.clone();
                    RunPromptOverride::apply_to(edits, &mut options);
                    build_system_prompt(&options)
                },
            )
            .await
            .map_err(|error| PromptError::Extension(error.to_string()))?;
        let mut messages = Vec::with_capacity(start_edits.messages.len());
        for draft in start_edits.messages {
            let message = custom_draft_to_agent_message(draft, self.sources.now_ms())
                .map_err(|_| PromptError::Extension("invalid extension message".into()))?;
            messages.push(message);
        }
        let has_override = start_edits.system_prompt.is_some()
            || start_edits.edits != ovo_ext::PromptEdits::default();
        *self
            .run_prompt_override
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            has_override.then_some(RunPromptOverride {
                full_prompt: start_edits.system_prompt,
                edits: start_edits.edits,
            });
        Ok(messages)
    }

    async fn prepare_prompt_text(
        &self,
        text: String,
        options: &mut PromptOptions,
        token: &CancellationToken,
    ) -> Result<Option<(String, Option<crate::resources::expand::ExpansionError>)>, PromptError>
    {
        let images = std::mem::take(&mut options.images);
        let input_event = ovo_ext::InputEvent {
            text: text.clone(),
            images: images.clone(),
            source: options.source,
        };
        let action = self
            .extensions()
            .input(input_event, token.cancelled())
            .await;
        self.shared.lock().check_input(token)?;
        let input_action = action.map_err(|error| PromptError::Extension(error.to_string()))?;
        let (text, next_images) = match input_action {
            ovo_ext::InputAction::Handled => return Ok(None),
            ovo_ext::InputAction::Transform {
                text: next_text,
                images: next_images,
            } => (next_text, next_images),
            ovo_ext::InputAction::Continue => (text, images),
        };
        options.images = next_images;
        if !options.expand_templates {
            return Ok(Some((text, None)));
        }
        let (expanded, mut expansion_error) = self.expand_command_text(&text).await;
        if let Some(report) = options.on_expansion_error.take()
            && let Some(error) = expansion_error.take()
        {
            report(error).await;
        }
        Ok(Some((expanded, expansion_error)))
    }

    async fn try_extension_command(
        &self,
        text: &str,
    ) -> Result<Option<PromptOutcome>, PromptError> {
        // Wait for any in-flight reload publication so command matching sees
        // fresh registrations, then drop `activity` before invoking so the
        // command may reload or navigate the session tree without deadlocking.
        drop(self.activity().await);
        let Some((name, args)) = self.match_extension_command(text) else {
            return Ok(None);
        };
        if self.shared.lock().closing() {
            return Err(PromptError::Persist(crate::writer::WriteError::Closed));
        }
        let Some(session) = self.self_weak.get().and_then(Weak::upgrade) else {
            return Err(PromptError::Extension(
                ovo_ext::ExtensionError::Unsupported.to_string(),
            ));
        };
        let ctx = session.command_context();
        self.extensions()
            .invoke_command(&name, args, ctx)
            .await
            .map_err(|error| PromptError::Extension(error.to_string()))?;
        Ok(Some(PromptOutcome::Handled))
    }

    /// Start one prompt, or queue it into the active run when
    /// `options.streaming_behavior` says where it goes (agent-session.ts
    /// `prompt`, L2224-L2353).
    ///
    /// Cancellation before activation invalidates pending input. Once active,
    /// dropping startup prevents new recovery edits and thinking changes.
    /// Settlement finishes admitted writes, including the rest of an edit
    /// batch, before the session can accept another run.
    ///
    /// # Errors
    /// Returns [`PromptError::Cancelled`] when aborted during auth, or a
    /// validation, settings, agent or persistence error if startup fails.
    pub async fn prompt(
        &self,
        text: String,
        mut options: PromptOptions,
    ) -> Result<PromptOutcome, PromptError> {
        if options.expand_templates {
            let command = self.try_extension_command(&text).await?;
            if let Some(handled) = command {
                return Ok(handled);
            }
        }
        let activity = self.activity().await;
        let preflight = PromptPreflight::begin(&self.shared)?;
        let Some((text, expansion_error)) = self
            .prepare_prompt_text(text, &mut options, &preflight.token)
            .await?
        else {
            return Ok(PromptOutcome::Handled);
        };
        let input = RunInput::User(Box::new(UserRunInput {
            text,
            images: options.images,
            streaming_behavior: options.streaming_behavior,
            expansion_error,
            on_started: options.on_started,
        }));
        self.start_prepared_run(input, activity, preflight).await
    }

    async fn start_prepared_run(
        &self,
        input: RunInput,
        activity: reload::Activity,
        preflight: PromptPreflight<'_>,
    ) -> Result<PromptOutcome, PromptError> {
        let active_check = self.check_active_or_queue(&preflight.token, input)?;
        let ready = match active_check {
            ActiveCheck::Queued(outcome) => return Ok(outcome),
            ActiveCheck::Ready(ready) => ready,
        };
        let Some(model) = self.model() else {
            return Err(PromptError::NoModel {
                package_dir: self.package_dir.clone(),
            });
        };
        let auth = self.models.check_auth(model.provider.as_str()).await;
        let (sender, receiver) = Route::channel();
        let (outcome_sender, outcome_receiver) = oneshot::channel();
        let (settled_sender, settled) = Settled::new();
        let activation =
            self.activate_run(&preflight.token, &model, auth, ready, &settled, sender)?;
        let (startup_thinking, active_input) = match activation {
            Activation::Queued(outcome) => return Ok(outcome),
            Activation::Started(token, active_input) => (token, active_input),
        };
        let mut startup = PromptStartup {
            session: self,
            settled: Some(settled_sender),
            pending: None,
        };
        drop(preflight);
        drop(activity);
        if let Some(assistant) = compaction::run_last_assistant(&self.shared)
            && let Err(error) = startup
                .complete(|shared| async move {
                    recovery::check_compaction(&shared, &assistant, false).await
                })
                .await
        {
            drop(startup);
            settled.wait().await;
            return Err(PromptError::Settings(error));
        }
        let (prompt_text, prompt_images) = active_input.hook_inputs();
        let extra_messages = match self
            .run_before_agent_start(prompt_text, prompt_images)
            .await
        {
            Ok(messages) => messages,
            Err(error) => {
                drop(startup);
                settled.wait().await;
                return Err(error);
            }
        };
        startup.record_thinking_selection(startup_thinking).await;
        drop(
            startup
                .complete(|shared| async move { bash::flush_pending_bash_messages(&shared).await })
                .await,
        );
        let (expansion_error, starting) = self
            .finalize_starting_messages(active_input, extra_messages)
            .await?;
        let handle = self.submit_run(starting, &mut startup, &settled).await?;
        let shared = Arc::clone(&self.shared);
        let agent = Arc::clone(&self.agent);
        let completion = startup.settled.take();
        self.spawner.spawn(Box::pin(async move {
            recovery::post_run_loop(agent, shared, handle, outcome_sender).await;
            drop(completion);
        }));
        Ok(PromptOutcome::Started(PromptRun {
            _guard: RunGuard::new(self, settled),
            receiver,
            outcome: outcome_receiver.shared(),
            expansion_error,
        }))
    }

    fn check_active_or_queue(
        &self,
        token: &CancellationToken,
        input: RunInput,
    ) -> Result<ActiveCheck, PromptError> {
        let mut state = self.shared.lock();
        state.check_prompt(token, &self.shared.writer)?;
        if !state.active {
            return Ok(ActiveCheck::Ready(input));
        }
        let queued = self.queue_run_input(&mut state, input)?;
        drop(state);
        Ok(ActiveCheck::Queued(queued))
    }

    fn queue_run_input(
        &self,
        state: &mut MutableState,
        input: RunInput,
    ) -> Result<PromptOutcome, PromptError> {
        match input {
            RunInput::User(user) => {
                let behavior = user.streaming_behavior.ok_or(PromptError::AlreadyRunning)?;
                self.enqueue(
                    state,
                    behavior,
                    self.queued_user_message(user.text, user.images),
                );
                Ok(PromptOutcome::Queued {
                    expansion_error: user.expansion_error,
                })
            }
            RunInput::Custom(custom) => {
                if custom.deliver_as == Some(ovo_ext::Delivery::FollowUp) {
                    self.agent.follow_up(custom.message);
                } else {
                    self.agent.steer(custom.message);
                }
                Ok(PromptOutcome::Queued {
                    expansion_error: None,
                })
            }
        }
    }

    fn activate_run(
        &self,
        token: &CancellationToken,
        model: &Model,
        auth: Result<Option<ovo_ai::models::AuthCheck>, ovo_ai::models_error::ModelsError>,
        input: RunInput,
        settled: &Settled,
        sender: Route,
    ) -> Result<Activation, PromptError> {
        let mut state = self.shared.lock();
        state.check_prompt(token, &self.shared.writer)?;
        if auth
            .map_err(|error| PromptError::AuthProbe(error.to_string()))?
            .is_none()
        {
            return Err(PromptError::NoAuth {
                provider: model.provider.to_string(),
                package_dir: self.package_dir.clone(),
            });
        }
        if state.active {
            return Ok(Activation::Queued(self.queue_run_input(&mut state, input)?));
        }
        state.active = true;
        state.run_token = CancellationToken::new();
        state.retry_attempt = 0;
        state.retry_cancel = None;
        state.run_last_assistant = None;
        state.turn_index = 0;
        state.settled = Some(settled.clone());
        state.active_sender = Some(sender);
        state.startup_thinking = state.run_token.child_token();
        Ok(Activation::Started(state.startup_thinking.clone(), input))
    }

    async fn finalize_starting_messages(
        &self,
        input: RunInput,
        extra_messages: Vec<AgentMessage>,
    ) -> Result<
        (
            Option<crate::resources::expand::ExpansionError>,
            Vec<AgentMessage>,
        ),
        PromptError,
    > {
        let (expansion_error, mut starting) = match input {
            RunInput::User(user) => {
                if let Some(on_started) = user.on_started {
                    on_started.await?;
                }
                (
                    user.expansion_error,
                    self.starting_messages(user.text, user.images),
                )
            }
            RunInput::Custom(custom) => {
                let now = self.sources.now_ms();
                let model = self.model();
                let mut messages = Vec::new();
                if let Some(system) = self.system_patch(now, model.as_ref()) {
                    messages.push(system);
                }
                messages.push(custom.message);
                (None, messages)
            }
        };
        let next_turn = std::mem::take(&mut self.shared.lock().pending_next_turn_messages);
        starting.extend(next_turn);
        starting.extend(extra_messages);
        Ok((expansion_error, starting))
    }

    async fn submit_run(
        &self,
        starting: Vec<AgentMessage>,
        startup: &mut PromptStartup<'_>,
        settled: &Settled,
    ) -> Result<ovo_agent::RunHandle, PromptError> {
        let admission = {
            let state = self.shared.lock();
            if state.run_token.is_cancelled() || self.shared.writer.persist_error().is_some() {
                Ok(self.agent.wait_for_idle())
            } else {
                self.agent.prompt(starting)
            }
        };
        if let Ok(handle) = admission {
            return Ok(handle);
        }
        startup.settled.take();
        settled.clone().wait().await;
        Err(PromptError::Agent)
    }

    /// Flush deferred extension custom messages (sent while streaming with
    /// `trigger_turn = false`) after tool results finish so tool call/result
    /// pairs are never split.
    pub(super) async fn flush_pending_custom_messages(
        shared: &Arc<Shared>,
    ) -> Result<(), crate::writer::WriteError> {
        let batch = std::mem::take(&mut shared.lock().pending_custom_messages);
        if batch.is_empty() {
            return Ok(());
        }
        for message in batch {
            shared
                .append(AppendSource::Session, message_entry(&message))
                .await?;
            shared.emit(&SessionEvent::MessageStart {
                message: message.clone(),
            });
            shared.emit(&SessionEvent::MessageEnd { message });
        }
        if let Some(projected) = shared.writer.projection_messages().await
            && let Some(agent) = shared.agent()
        {
            agent.replace_messages(projected);
        }
        Ok(())
    }

    /// Deliver a custom extension message following pi's `sendCustomMessage` rules.
    ///
    /// # Errors
    /// Returns [`PromptError`] when validation, persistence, or starting a turn fails.
    pub async fn send_message(
        &self,
        draft: ovo_ext::CustomMessageDraft,
        options: ovo_ext::SendOptions,
    ) -> Result<(), PromptError> {
        let prompt_text = draft.content.clone();
        let message = custom_draft_to_agent_message(draft, self.sources.now_ms())
            .map_err(|_| PromptError::Extension("invalid extension message".into()))?;
        if options.deliver_as == Some(ovo_ext::Delivery::NextTurn) {
            self.shared.lock().pending_next_turn_messages.push(message);
            return Ok(());
        }
        let is_active = self.shared.lock().active;
        if is_active && options.trigger_turn {
            if options.deliver_as == Some(ovo_ext::Delivery::FollowUp) {
                self.agent.follow_up(message);
            } else {
                self.agent.steer(message);
            }
            return Ok(());
        }
        if options.trigger_turn {
            let activity = self.activity().await;
            let preflight = PromptPreflight::begin(&self.shared)?;
            let outcome = self
                .start_prepared_run(
                    RunInput::Custom(Box::new(CustomRunInput {
                        text: prompt_text,
                        message,
                        deliver_as: options.deliver_as,
                    })),
                    activity,
                    preflight,
                )
                .await?;
            if let PromptOutcome::Started(run) = outcome {
                run.outcome().await?;
            }
            return Ok(());
        }
        if is_active {
            self.shared.lock().pending_custom_messages.push(message);
            return Ok(());
        }
        {
            let state = self.shared.lock();
            state.check_input(&state.queue_token)?;
        }
        self.shared
            .append(AppendSource::Session, message_entry(&message))
            .await
            .map_err(PromptError::Persist)?;
        if let Some(projected) = self.shared.writer.projection_messages().await {
            self.agent.replace_messages(projected);
        }
        self.shared.emit(&SessionEvent::MessageStart {
            message: message.clone(),
        });
        self.shared.emit(&SessionEvent::MessageEnd { message });
        Ok(())
    }

    /// Deliver a user message through [`Self::prompt`] with `expand_templates`
    /// defaulting to `false`.
    ///
    /// # Errors
    /// Propagates [`PromptError`] from [`Self::prompt`].
    pub async fn send_user_message(
        &self,
        text: String,
        images: Vec<ovo_ai::types::content::ImageContent>,
        options: ovo_ext::SendUserOptions,
    ) -> Result<PromptOutcome, PromptError> {
        let streaming_behavior = match options.deliver_as {
            Some(ovo_ext::Delivery::FollowUp) => Some(StreamingBehavior::FollowUp),
            Some(ovo_ext::Delivery::Steer) => Some(StreamingBehavior::Steer),
            Some(ovo_ext::Delivery::NextTurn) | None => None,
        };
        self.prompt(
            text,
            PromptOptions {
                images,
                source: ovo_ext::InputSource::Extension,
                streaming_behavior,
                expand_templates: options.expand_templates,
                ..PromptOptions::default()
            },
        )
        .await
    }

    fn enqueue(&self, state: &mut MutableState, behavior: StreamingBehavior, user: UserMessage) {
        match behavior {
            StreamingBehavior::Steer => {
                state.steering_messages.push_back(user.clone());
                self.agent.steer(AgentMessage::User(user));
            }
            StreamingBehavior::FollowUp => {
                state.follow_up_messages.push_back(user.clone());
                self.agent.follow_up(AgentMessage::User(user));
            }
        }
        state.emit_queue_update();
    }

    fn queued_user_message(
        &self,
        text: String,
        images: Vec<ovo_ai::types::content::ImageContent>,
    ) -> UserMessage {
        let mut content = vec![UserContentBlock::Text(TextContent {
            text,
            text_signature: None,
        })];
        content.extend(images.into_iter().map(UserContentBlock::Image));
        UserMessage {
            content: TextOrBlocksWithImages::Blocks(content),
            timestamp: self.sources.now_ms(),
        }
    }
}

impl AgentSession {
    /// Queue a steering message, retaining it when idle until cleared or polled
    /// (`steer`, agent-session.ts L2450-L2462). Delivered after the current
    /// assistant turn finishes executing its tool calls, before the next
    /// model call. Expands skill commands and prompt templates.
    ///
    /// An extension may intercept or reject an input before expansion. An
    /// expansion failure still queues the unexpanded text.
    ///
    /// Skill reads run on a blocking worker. Cancelling during the read
    /// leaves the queue unchanged. RPC reports the returned diagnostic
    /// on stderr, separately from the queue update.
    async fn queue_input(
        &self,
        behavior: StreamingBehavior,
        text: String,
        images: Vec<ovo_ai::types::content::ImageContent>,
        source: ovo_ext::InputSource,
    ) -> Result<QueueOutcome, PromptError> {
        let _activity = self.activity().await;
        let token = {
            let state = self.shared.lock();
            state.check_input(&state.queue_token)?;
            state.queue_token.clone()
        };
        let mut options = PromptOptions {
            images,
            source,
            ..Default::default()
        };
        let Some((expanded, expansion_error)) =
            self.prepare_prompt_text(text, &mut options, &token).await?
        else {
            return Ok(QueueOutcome::Handled);
        };
        let user = self.queued_user_message(expanded, options.images);
        let mut state = self.shared.lock();
        state.check_input(&token)?;
        self.enqueue(&mut state, behavior, user);
        drop(state);
        Ok(QueueOutcome::Queued { expansion_error })
    }

    /// Queue a steering message through extension `input` hooks, skill/template
    /// expansion, and the active steering queue.
    ///
    /// # Errors
    /// Returns [`PromptError::Extension`] when an `input` handler rejects or times out.
    pub async fn steer(
        &self,
        text: String,
        images: Vec<ovo_ai::types::content::ImageContent>,
        source: ovo_ext::InputSource,
    ) -> Result<QueueOutcome, PromptError> {
        self.queue_input(StreamingBehavior::Steer, text, images, source)
            .await
    }

    /// Queue a follow-up message through extension `input` hooks, skill/template
    /// expansion, and the active follow-up queue.
    ///
    /// # Errors
    /// Returns [`PromptError::Extension`] when an `input` handler rejects or times out.
    pub async fn follow_up(
        &self,
        text: String,
        images: Vec<ovo_ai::types::content::ImageContent>,
        source: ovo_ext::InputSource,
    ) -> Result<QueueOutcome, PromptError> {
        self.queue_input(StreamingBehavior::FollowUp, text, images, source)
            .await
    }

    /// Clear and return pending inputs in FIFO order. Inputs already
    /// claimed by the driver stay visible until their message starts.
    #[expect(
        clippy::unused_async,
        clippy::unused_async_trait_impl,
        reason = "clear_queue takes effect on first poll like the other queue operations without skill reads"
    )]
    pub async fn clear_queue(&self) -> ClearedQueues {
        let mut state = self.shared.lock();
        let (steering, follow_up) = self.agent.clear_all_queues();
        let cleared = ClearedQueues {
            steering: clear_pending(&mut state.steering_messages, &steering),
            follow_up: clear_pending(&mut state.follow_up_messages, &follow_up),
        };
        state.emit_queue_update();
        cleared
    }
}

impl AgentSession {
    /// Number of inputs awaiting delivery across both queues, including
    /// claimed inputs until their `MessageStart` (`pendingMessageCount`).
    #[must_use]
    pub fn pending_message_count(&self) -> usize {
        let state = self.shared.lock();
        state.steering_messages.len() + state.follow_up_messages.len()
    }

    /// Queued steering texts in order (`getSteeringMessages`).
    #[must_use]
    pub fn steering_messages(&self) -> Vec<String> {
        self.shared
            .lock()
            .steering_messages
            .iter()
            .map(user_content_text)
            .collect()
    }

    /// Queued follow-up texts in order (`getFollowUpMessages`).
    #[must_use]
    pub fn follow_up_messages(&self) -> Vec<String> {
        self.shared
            .lock()
            .follow_up_messages
            .iter()
            .map(user_content_text)
            .collect()
    }

    /// Current steering queue mode (`steeringMode`).
    #[must_use]
    pub fn steering_mode(&self) -> QueueMode {
        self.agent.steering_mode()
    }

    /// Current follow-up queue mode (`followUpMode`).
    #[must_use]
    pub fn follow_up_mode(&self) -> QueueMode {
        self.agent.follow_up_mode()
    }

    /// `setSteeringMode` (agent-session.ts L2942-L2946): apply to the agent
    /// and save to settings.
    ///
    /// # Errors
    /// Returns the save failure if the live edit could not be persisted.
    pub fn set_steering_mode(
        &self,
        mode: QueueMode,
    ) -> Result<(), ovo_config::settings::SettingsWriteError> {
        self.edit_settings(|settings| {
            self.agent.set_steering_mode(mode);
            settings.set_steering_mode(settings_queue_mode(mode))
        })
    }

    /// `setFollowUpMode` (agent-session.ts L2952-L2956).
    ///
    /// # Errors
    /// Returns the save failure if the live edit could not be persisted.
    pub fn set_follow_up_mode(
        &self,
        mode: QueueMode,
    ) -> Result<(), ovo_config::settings::SettingsWriteError> {
        self.edit_settings(|settings| {
            self.agent.set_follow_up_mode(mode);
            settings.set_follow_up_mode(settings_queue_mode(mode))
        })
    }

    /// Execute one user shell command (`executeBash`, agent-session.ts
    /// L4091-L4125): stream sanitized chunks as `bash_execution_update`
    /// events and record the result as a `bashExecution` message.
    ///
    /// # Errors
    /// Closed sessions and generation changes reject new commands. After
    /// admission cancellation is a result, not an execution error.
    pub async fn execute_bash(
        &self,
        command: String,
        options: BashExecutionOptions,
    ) -> Result<ovo_tools::UserBashResult, ovo_tools::UserBashError> {
        let (mut guard, result_rx) = self.spawn_bash(command, options, None)?;
        let result = result_rx
            .await
            .unwrap_or(Err(ovo_tools::UserBashError::Exec(
                ovo_tools::ExecError::Aborted,
            )));
        guard.disarm();
        result
    }

    /// `executeBash` with its streaming output callback. The callback runs
    /// before the corresponding `bash_execution_update` event, as upstream's
    /// `onChunk?.(delta); this._emit(...)` sequence does.
    ///
    /// # Errors
    /// Returns the execution failure when the command could not run;
    /// cancellation is a result, not an error.
    pub async fn execute_bash_with_callback<OnChunk>(
        &self,
        command: String,
        options: BashExecutionOptions,
        mut on_chunk: OnChunk,
    ) -> Result<ovo_tools::UserBashResult, ovo_tools::UserBashError>
    where
        OnChunk: FnMut(&str),
    {
        let (chunks_tx, mut chunks_rx) = tokio::sync::mpsc::unbounded_channel();
        let (mut guard, mut result_rx) = self.spawn_bash(command, options, Some(chunks_tx))?;
        let result = drain_bash_chunks(&mut chunks_rx, &mut result_rx, &mut on_chunk).await;
        guard.disarm();
        result
    }

    fn spawn_bash(
        &self,
        command: String,
        options: BashExecutionOptions,
        chunks_tx: Option<BashChunkSender>,
    ) -> Result<(BashRegistration, oneshot::Receiver<BashResult>), ovo_tools::UserBashError> {
        let token = CancellationToken::new();
        let (id, track) = {
            let mut state = self.shared.lock();
            if matches!(state.admission, Admission::Closed)
                || !matches!(state.generation, reload::Generation::Ready)
            {
                return Err(ovo_tools::UserBashError::Exec(
                    ovo_tools::ExecError::Aborted,
                ));
            }
            state.bash_token_seq += 1;
            let id = state.bash_token_seq;
            state.bash_tokens.push((id, token.clone()));
            let track = self.bash_tasks.token();
            drop(state);
            (id, track)
        };
        let guard = BashRegistration {
            shared: Arc::clone(&self.shared),
            id,
            token: Some(token.clone()),
        };
        let (prefix, shell_path) = {
            let settings = self.shared.settings();
            (
                settings.shell_command_prefix(),
                settings
                    .shell_path(&self.home)
                    .filter(|path| !path.is_empty())
                    .map(PathBuf::from),
            )
        };
        let resolved = prefix
            .filter(|prefix| !prefix.is_empty())
            .map_or_else(|| command.clone(), |prefix| format!("{prefix}\n{command}"));
        let request = bash::bash_request(
            resolved.clone(),
            shell_path,
            self.cwd.clone(),
            self.bash_exec_env(),
            self.shell_environment().temp_dir,
            token.clone(),
        );
        let task = BashTask {
            shared: Arc::clone(&self.shared),
            extensions: self.extensions(),
            executor: Arc::clone(self.session_executor()),
            request,
            command,
            resolved,
            options,
            token,
            worker_guard: BashWorkerGuard {
                shared: Arc::clone(&self.shared),
                _agent: Arc::clone(&self.agent),
                id,
                _track: track,
            },
        };
        let (result_tx, result_rx) = oneshot::channel();
        self.spawner.spawn(Box::pin(task.run(chunks_tx, result_tx)));
        Ok((guard, result_rx))
    }

    /// Record one externally produced shell result (`recordBashResult`,
    /// agent-session.ts L4129-L4153). Active runs defer it to the next
    /// flush; idle sessions append it and refresh the model context. The
    /// original command text is recorded, not a prefix-resolved one.
    pub async fn record_bash_result(
        &self,
        command: &str,
        result: &ovo_tools::UserBashResult,
        exclude_from_context: Option<bool>,
    ) {
        bash::record_bash_result(&self.shared, command, result, exclude_from_context).await;
    }

    /// Environment for user shell executions: the plain shell environment
    /// (upstream `executeBashWithOperations` passes no `env`, so
    /// `createLocalShellOperations` falls back to `getShellEnv` — process
    /// environment with the agent binary directory prepended, and no PI_*
    /// manipulation; that is bash-tool surface only).
    fn bash_exec_env(&self) -> ovo_tools::ExecEnv {
        let mut environment = ovo_tools::ExecEnv::default();
        let shell = self.shell_environment();
        environment.base = shell.env_base;
        environment.path_prepend.clone_from(&shell.bin_dir);
        environment
    }

    /// Cancel every running user shell execution (`abortBash`).
    pub fn abort_bash(&self) {
        let tokens = self.shared.lock().bash_tokens.clone();
        for (_, token) in tokens {
            token.cancel();
        }
    }

    /// Whether a user shell execution is running (`isBashRunning`).
    #[must_use]
    pub fn is_bash_running(&self) -> bool {
        !self.shared.lock().bash_tokens.is_empty()
    }

    /// Take the settled prompt failure and number of lost shell results once.
    /// The writer remains failed: neither operation should be repeated.
    #[must_use]
    pub fn take_history_failures(&self) -> (Option<crate::writer::WriteError>, u64) {
        let mut state = self.shared.lock();
        if state.active {
            return (None, 0);
        }
        (
            state.prompt_recording_failure.take(),
            std::mem::take(&mut state.bash_recording_failures),
        )
    }

    /// Whether deferred bash records wait for the next flush
    /// (`hasPendingBashMessages`).
    #[must_use]
    pub fn has_pending_bash_messages(&self) -> bool {
        !self.shared.lock().pending_bash_messages.is_empty()
    }

    /// Abort prior work and wait for an idle slot before manual compaction.
    /// Cancellation before checkpoint enqueue leaves the history unchanged.
    /// After enqueue, settlement waits for persistence and projection refresh.
    #[must_use]
    pub async fn compact(&self, custom_instructions: Option<String>) -> CompactionRun {
        let (settled_sender, settled) = Settled::new();
        let (run, sender, outcome) = CompactionRun::channel(RunGuard::new(self, settled.clone()));
        let token = CancellationToken::new();
        if let Err(error) = claim_compaction(self, sender, token.clone(), settled).await {
            drop(outcome.send(Err(error)));
            return run;
        }
        let occupancy = CompactionOccupancy {
            shared: Arc::clone(&self.shared),
            agent: Arc::clone(&self.agent),
            _settled: settled_sender,
            end: None,
        };
        self.spawner
            .spawn(Box::pin(compaction::run_manual_compaction(
                occupancy,
                self.package_dir.clone(),
                custom_instructions,
                token,
                outcome,
            )));
        run
    }

    /// Whether a prompt run is active.
    #[must_use]
    pub fn is_streaming(&self) -> bool {
        self.shared.lock().active
    }

    /// Subscribe to every session event. An unread subscription stops the
    /// agent at 256 events until you read, drop it or abort the operation.
    #[must_use]
    pub fn subscribe(&self) -> SessionEvents {
        let (sender, receiver) = Route::channel();
        self.shared.lock().subscribers.push(sender);
        receiver
    }

    /// Invalidate pending prompt authentication and wait for the active run
    /// to settle, including retry, compaction or [tree navigation](Self::navigate_tree).
    pub async fn abort(&self) {
        let settled = self.shared.lock().abort(&self.agent);
        if let Some(settled) = settled {
            settled.wait().await;
        }
    }

    /// Block new runs between settling the current turn and publishing a live import.
    pub(crate) fn pause_for_import(&self) -> Result<impl Drop + '_, crate::writer::WriteError> {
        let mut state = self.shared.lock();
        if state.closing() {
            return Err(crate::writer::WriteError::Closed);
        }
        state.admission = Admission::Importing;
        std::mem::take(&mut state.queue_token).cancel();
        drop(state);
        Ok(ImportPause(&self.shared))
    }

    /// Reject new prompts, compactions and [tree navigation](Self::navigate_tree).
    /// Cancel active runs and shell commands, then flush and join the writer.
    /// The runtime must not be used after this call.
    pub async fn close(&self) {
        drop(self.close_with_manager(None).await);
    }

    /// Retire synchronously so retained handles cannot admit work while the
    /// owner hands settlement to the session executor.
    pub(crate) fn close_admission(&self) {
        let mut state = self.shared.lock();
        if matches!(state.admission, Admission::Closed) {
            return;
        }
        state.admission = Admission::Closed;
        self.context_gate.retire();
        state.queue_token.cancel();
        if let reload::Generation::Staging(token) = &state.generation {
            token.cancel();
        }
        for (_, token) in &state.bash_tokens {
            token.cancel();
        }
        drop(state.abort(&self.agent));
    }

    /// Abort, flush, and join the writer, handing back the session manager
    /// it owned (`None` when the writer was already closed). The runtime
    /// needs the manager of an in-memory session after teardown: the
    /// aborted turn is persisted to it before the fork's branch drops it
    /// again (agent-session-runtime.ts L357-L363, #8724).
    pub(crate) async fn close_with_manager(
        &self,
        shutdown: Option<(ovo_ext::SessionShutdownReason, Option<PathBuf>)>,
    ) -> Option<SessionManager> {
        let _activity = self.activity().await;
        self.close_admission();
        let settled = self.shared.lock().settled.clone();
        if let Some(settled) = settled {
            settled.wait().await;
        }
        self.bash_tasks.close();
        self.bash_tasks.wait().await;
        self.resource_reads.close();
        self.resource_reads.wait().await;
        let retiring = shutdown.is_some();
        if let Some((reason, target)) = shutdown {
            self.shutdown_extensions(reason, target).await;
        }
        let manager = self.shared.writer.close().await;
        // A replacement factory may reopen the same store. A plain writer
        // close leaves the runtime responsible for draining at retirement.
        if retiring && let Some(credentials) = &self.credentials {
            drop(credentials.settled().await);
        }
        manager
    }
}

struct BashRegistration {
    shared: Arc<Shared>,
    id: u64,
    token: Option<CancellationToken>,
}

impl BashRegistration {
    fn disarm(&mut self) {
        self.token = None;
    }
}

impl Drop for BashRegistration {
    fn drop(&mut self) {
        let Some(token) = self.token.take() else {
            return;
        };
        token.cancel();
        self.shared
            .lock()
            .bash_tokens
            .retain(|(running, _)| *running != self.id);
    }
}

type BashResult = Result<ovo_tools::UserBashResult, ovo_tools::UserBashError>;
type BashChunkSender = tokio::sync::mpsc::UnboundedSender<(String, oneshot::Sender<()>)>;
type BashChunkReceiver = tokio::sync::mpsc::UnboundedReceiver<(String, oneshot::Sender<()>)>;

struct BashTask {
    shared: Arc<Shared>,
    extensions: Arc<ovo_ext::Runner>,
    executor: Arc<dyn Executor>,
    request: ovo_tools::ExecRequest,
    command: String,
    resolved: String,
    options: BashExecutionOptions,
    token: CancellationToken,
    worker_guard: BashWorkerGuard,
}

impl BashTask {
    async fn resolve_user_bash(
        &self,
    ) -> Result<Option<ovo_ext::ShellOutput>, ovo_tools::UserBashError> {
        let event = ovo_ext::UserBashEvent {
            command: self.command.clone(),
            exclude_from_context: self.options.exclude_from_context.unwrap_or(false),
            cwd: self.request.policy.cwd.clone(),
        };
        let cancelled = ovo_ext::ShellOutput {
            output: String::new(),
            exit_code: None,
            cancelled: true,
            truncated: false,
        };
        let decision = tokio::select! {
            biased;
            () = self.token.cancelled() => return Ok(Some(cancelled)),
            decision = self.extensions.user_bash(&event) => decision,
        };
        match decision {
            Err(_) => Err(ovo_tools::UserBashError::Exec(
                ovo_tools::ExecError::Backend("user_bash rejected by extension".to_owned()),
            )),
            Ok(ovo_ext::BashDecision::Result(out)) => Ok(Some(out)),
            Ok(ovo_ext::BashDecision::Operations(ops)) => {
                let exec = ops.exec(ovo_ext::ShellDispatch {
                    command: self.resolved.clone(),
                    cwd: self.request.policy.cwd.clone(),
                });
                let output = tokio::select! {
                    biased;
                    () = self.token.cancelled() => cancelled,
                    res = exec => res.map_err(|_| {
                        ovo_tools::UserBashError::Exec(ovo_tools::ExecError::Backend(
                            "user_bash operations failed".to_owned(),
                        ))
                    })?,
                };
                Ok(Some(output))
            }
            Ok(ovo_ext::BashDecision::Continue) => Ok(None),
        }
    }

    async fn run(self, chunks_tx: Option<BashChunkSender>, result_tx: oneshot::Sender<BashResult>) {
        let result = match self.resolve_user_bash().await {
            Err(error) => Err(error),
            Ok(synthetic) => {
                let shared = &self.shared;
                let token = &self.token;
                let id = &self.options.id;
                let chunks = chunks_tx.as_ref();
                let emit =
                    |chunk: String| forward_bash_chunk(chunks, shared, token, id.clone(), chunk);
                if let Some(out) = synthetic {
                    bash::execute_synthetic_output(out, self.request, emit).await
                } else {
                    ovo_tools::execute_user_bash(self.executor.as_ref(), self.request, emit).await
                }
            }
        };
        if let Ok(result) = &result {
            bash::record_bash_result(
                &self.shared,
                &self.command,
                result,
                self.options.exclude_from_context,
            )
            .await;
        }
        drop(self.worker_guard);
        drop(chunks_tx);
        drop(result_tx.send(result));
    }
}

async fn forward_bash_chunk(
    chunks_tx: Option<&BashChunkSender>,
    shared: &Shared,
    token: &CancellationToken,
    id: Option<String>,
    delta: String,
) {
    if let Some(chunks_tx) = chunks_tx
        && !token.is_cancelled()
    {
        let (ack_tx, ack_rx) = oneshot::channel();
        if chunks_tx.send((delta.clone(), ack_tx)).is_ok() {
            tokio::select! {
                biased;
                _ = ack_rx => {}
                () = token.cancelled() => {}
            }
        }
    }
    shared
        .emit_output(SessionEvent::BashExecutionUpdate { id, delta }, token)
        .await;
}

async fn drain_bash_chunks<OnChunk>(
    chunks_rx: &mut BashChunkReceiver,
    result_rx: &mut oneshot::Receiver<BashResult>,
    on_chunk: &mut OnChunk,
) -> BashResult
where
    OnChunk: FnMut(&str),
{
    loop {
        tokio::select! {
            biased;
            chunk = chunks_rx.recv() => match chunk {
                Some((delta, ack)) => {
                    on_chunk(&delta);
                    ack.send(()).unwrap_or_default();
                }
                None => break,
            },
            result = &mut *result_rx => {
                return result.unwrap_or(Err(ovo_tools::UserBashError::Exec(
                    ovo_tools::ExecError::Aborted,
                )));
            }
        }
    }
    result_rx
        .await
        .unwrap_or(Err(ovo_tools::UserBashError::Exec(
            ovo_tools::ExecError::Aborted,
        )))
}

// Removes the registration and releases the close waiter even if the spawner
// drops the shell task before polling it.
struct BashWorkerGuard {
    shared: Arc<Shared>,
    _agent: Arc<Agent>,
    id: u64,
    _track: tokio_util::task::task_tracker::TaskTrackerToken,
}

impl Drop for BashWorkerGuard {
    fn drop(&mut self) {
        self.shared
            .lock()
            .bash_tokens
            .retain(|(running, _)| *running != self.id);
    }
}

// The slot belongs to the task even before its first poll. Dropping the
// sender wakes abort and competing claims only after the slot is clear.
struct CompactionOccupancy {
    shared: Arc<Shared>,
    agent: Arc<Agent>,
    _settled: oneshot::Sender<()>,
    end: Option<SessionEvent>,
}

impl Drop for CompactionOccupancy {
    fn drop(&mut self) {
        let mut state = self.shared.lock();
        state.compaction_token = None;
        if let Some(end) = &self.end {
            state.push(end, std::iter::empty());
        }
        state.manual_compaction_sender = None;
        state.settled = None;
    }
}

async fn claim_compaction(
    session: &AgentSession,
    sender: Route,
    token: CancellationToken,
    settled: Settled,
) -> Result<(), CompactError> {
    loop {
        let activity = session.activity().await;
        let prior = {
            let mut state = session.shared.lock();
            if state.closing() {
                return Err(CompactError::Persist(crate::writer::WriteError::Closed));
            }
            let Some(prior) = state.abort(&session.agent) else {
                state.compaction_token = Some(token);
                state.manual_compaction_sender = Some(sender);
                state.settled = Some(settled);
                return Ok(());
            };
            drop(state);
            prior
        };
        drop(activity);
        prior.wait().await;
    }
}

fn last_assistant(messages: &[AgentMessage]) -> Option<AssistantMessage> {
    messages.iter().rev().find_map(|message| match message {
        AgentMessage::Assistant(assistant) => Some(assistant.as_ref().clone()),
        _ => None,
    })
}

/// Release the active-run state of a run that never started, as upstream's
/// `_startRun` catch does: pending bash output flushes into the transcript and
/// no `agent_settled` is emitted. The drain loop shares `post_run_loop`'s
/// protocol: `active` clears only inside the guard that observes the pending
/// list empty, so a bash result landing mid-flush either joins the next pass
/// or takes the direct path in `record_bash_result`, never strands in between.
async fn release_unstarted_run(shared: &Arc<Shared>) {
    loop {
        let failed = bash::flush_pending_bash_messages(shared).await.is_err();
        let mut state = shared.lock();
        if failed || state.pending_bash_messages.is_empty() {
            state.active = false;
            state.active_sender = None;
            state.settled = None;
            return;
        }
        drop(state);
    }
}

#[cfg(test)]
#[expect(
    clippy::excessive_nesting,
    reason = "integration-style protocol tests nest a runtime, spawns and guards"
)]
mod release_unstarted_run_tests {
    use std::sync::{Arc, Mutex, OnceLock};

    use ovo_session::{BashExecutionMessage, SessionMessage};

    use super::{Shared, bash, release_unstarted_run};
    use crate::writer::SessionWriter;

    fn test_shared() -> (tempfile::TempDir, Arc<Shared>) {
        let temp = tempfile::tempdir().expect("tempdir");
        let root = temp.path().to_path_buf();
        let sources: Arc<dyn ovo_session::Sources> = Arc::new(ovo_session::SystemSources);
        let store = ovo_session::SessionStore::new(root.join("agent"), Arc::clone(&sources));
        let session = store
            .create(
                &root.join("work").to_string_lossy(),
                ovo_session::CreateOptions::default(),
            )
            .expect("session");
        let writer = Arc::new(SessionWriter::spawn(session).expect("writer"));
        let shared = Arc::new(Shared {
            writer,
            state: Arc::default(),
            agent: OnceLock::new(),
            settings: Arc::new(Mutex::new(ovo_config::SettingsManager::in_memory(
                serde_json::Map::new(),
            ))),
            stream_fn: Mutex::new(None),
            base_stream_options: Mutex::new(None),
            sources,
            extensions: ovo_ext::Runner::empty().into(),
        });
        (temp, shared)
    }

    fn bash_message(command: &str) -> ovo_agent::AgentMessage {
        let message = BashExecutionMessage {
            command: command.to_owned(),
            output: "out\n".to_owned(),
            exit_code: Some(0),
            cancelled: false,
            truncated: false,
            full_output_path: None,
            full_output_error: None,
            timestamp: 0,
            exclude_from_context: Some(false),
        };
        SessionMessage::BashExecution(message)
            .to_agent_message()
            .expect("bash message")
    }

    fn push_if_active(shared: &Arc<Shared>, command: &str) -> bool {
        let mut state = shared.lock();
        if !state.active {
            return false;
        }
        state.pending_bash_messages.push(bash_message(command));
        true
    }

    async fn push_during_flush(shared: &Arc<Shared>, index: usize) {
        let command = format!("cmd-{index}");
        if !push_if_active(shared, &command) {
            bash::flush_bash_messages(shared, vec![bash_message(&command)])
                .await
                .expect("flush");
        }
    }

    fn bash_command(entry: &ovo_session::Entry) -> Option<String> {
        let message = entry.as_map().get("message")?;
        if message.get("role").and_then(serde_json::Value::as_str) != Some("bashExecution") {
            return None;
        }
        Some(
            message
                .get("command")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        )
    }

    /// The drain loop of `release_unstarted_run` must keep flushing while a
    /// concurrent record lands during a flush pass: `active` clears only
    /// inside the guard that observes the pending list empty, so nothing
    /// strands unpersisted (the `post_run_loop` protocol, review C6).
    #[tokio::test(flavor = "current_thread")]
    async fn drains_results_pushed_during_the_flush() {
        let (_temp, shared) = test_shared();
        {
            let mut state = shared.lock();
            state.active = true;
            state.pending_bash_messages.push(bash_message("cmd-seed"));
        }
        let pusher = {
            let shared = Arc::clone(&shared);
            tokio::spawn(async move {
                for index in 0..20 {
                    push_during_flush(&shared, index).await;
                    tokio::task::yield_now().await;
                }
            })
        };
        release_unstarted_run(&shared).await;
        pusher.await.expect("pusher");

        let (active, pending) = {
            let state = shared.lock();
            (state.active, state.pending_bash_messages.len())
        };
        assert!(!active, "the run state is released");
        assert!(pending == 0, "nothing strands in the pending list");
        let persisted = shared
            .writer
            .read(|session| {
                session
                    .session()
                    .entries()
                    .filter_map(bash_command)
                    .collect::<Vec<_>>()
            })
            .await
            .expect("session entries");
        for command in std::iter::once("cmd-seed".to_owned())
            .chain((0..20).map(|index| format!("cmd-{index}")))
        {
            assert!(
                persisted.contains(&command),
                "{command} must be persisted, not stranded: {persisted:?}"
            );
        }
    }
}

#[cfg(test)]
mod graph_release_tests {
    use std::sync::{Arc, Mutex};

    use futures::future::BoxFuture;
    use ovo_agent::{AgentMessage, Spawn};
    use ovo_ai::types::content::TextOrBlocksWithImages;
    use ovo_ai::types::message::UserMessage;
    use ovo_session::{NewEntry, Sources};
    use ovo_testkit::faux::{
        FauxMessageOptions, FauxOptions, FauxResponseStep, faux_assistant_message_with,
        faux_provider, faux_text,
    };
    use serde_json::Map;
    use tokio_util::sync::CancellationToken;

    use super::{AgentSession, AgentSessionOptions};
    use crate::{
        AgentSessionRuntime, CreatedSession, FactoryError, SessionFactory, SessionRequest,
    };

    struct Factory;

    impl Spawn for Factory {
        fn spawn(&self, task: BoxFuture<'static, ()>) {
            tokio::spawn(task);
        }
    }

    impl SessionFactory for Factory {
        fn create(
            &self,
            request: SessionRequest,
        ) -> BoxFuture<'_, Result<CreatedSession, FactoryError>> {
            Box::pin(async move {
                let options = AgentSessionOptions::new(
                    request.cwd.clone(),
                    ovo_ai::models::create_models(ovo_ai::models::CreateModelsOptions::default()),
                    ovo_config::SettingsManager::in_memory(Map::new()),
                    Arc::new(ovo_tools::LocalExecutor::new()),
                    Arc::new(Self),
                    Arc::new(ovo_session::SystemSources),
                    request.cwd,
                );
                let session = AgentSession::new(options, request.manager).await?;
                Ok(CreatedSession::new(session, Vec::new()))
            })
        }
    }

    #[derive(Default)]
    struct TrackedSpawn(Mutex<Vec<tokio::task::JoinHandle<()>>>);

    impl TrackedSpawn {
        async fn join(&self) {
            let handles = std::mem::take(
                &mut *self
                    .0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
            for handle in handles {
                handle.await.expect("worker");
            }
        }
    }

    impl Spawn for TrackedSpawn {
        fn spawn(&self, task: BoxFuture<'static, ()>) {
            let handle = tokio::spawn(task);
            self.0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(handle);
        }
    }

    fn graph_probe(session: &AgentSession) -> impl Fn() -> [usize; 3] + use<> {
        let shared = Arc::downgrade(&session.shared);
        let agent = Arc::downgrade(&session.agent);
        let writer = Arc::downgrade(&session.shared.writer);
        move || {
            [
                shared.strong_count(),
                agent.strong_count(),
                writer.strong_count(),
            ]
        }
    }

    #[tokio::test]
    async fn real_session_releases_graph() {
        let temp = tempfile::tempdir().expect("tempdir");
        let cwd = temp.path();
        runtime_releases_graph(cwd, false).await;
        runtime_releases_graph(cwd, true).await;
        compaction_releases_graph(cwd).await;
    }

    async fn runtime_releases_graph(cwd: &std::path::Path, close: bool) {
        let store =
            ovo_session::SessionStore::new(cwd.join("agent"), Arc::new(ovo_session::SystemSources));
        let manager = store
            .create(
                &cwd.to_string_lossy(),
                ovo_session::CreateOptions::default(),
            )
            .expect("manager");
        let request = SessionRequest::new(cwd.to_path_buf(), manager);
        let mut runtime = AgentSessionRuntime::start(store, Arc::new(Factory), request)
            .await
            .expect("runtime");
        let old = graph_probe(runtime.session());
        runtime.new_session(None).await.expect("replace");
        assert_eq!(old(), [0; 3], "replaced session");
        let idle = graph_probe(runtime.session());
        if close {
            runtime.session().close().await;
        }
        drop(runtime);
        assert_eq!(idle(), [0; 3], "idle session, close={close}");
    }

    async fn compaction_releases_graph(cwd: &std::path::Path) {
        let faux = faux_provider(FauxOptions::default()).expect("faux");
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = CancellationToken::new();
        let ready = Arc::clone(&entered);
        let resume = release.clone();
        faux.set_responses(vec![
            FauxResponseStep::Factory(Box::new(move |_, _, _, _| {
                let ready = Arc::clone(&ready);
                let resume = resume.clone();
                Box::pin(async move {
                    ready.notify_one();
                    resume.cancelled().await;
                    Ok(faux_assistant_message_with(
                        vec![faux_text("summary")],
                        &FauxMessageOptions::default(),
                    ))
                })
            })),
            FauxResponseStep::Message(Box::new(faux_assistant_message_with(
                vec![faux_text("prefix")],
                &FauxMessageOptions::default(),
            ))),
        ]);
        let models = ovo_ai::models::create_models(ovo_ai::models::CreateModelsOptions::default());
        models.set_provider(Arc::clone(&faux.provider));
        let sources: Arc<dyn Sources> = Arc::new(ovo_session::SystemSources);
        let store = ovo_session::SessionStore::new(cwd.join("compact-agent"), Arc::clone(&sources));
        let mut manager = store
            .create(
                &cwd.to_string_lossy(),
                ovo_session::CreateOptions::default(),
            )
            .expect("manager");
        for index in 0..4_i64 {
            let at = 1_700_000_000_000 + index * 20;
            manager
                .append(NewEntry::Message(AgentMessage::User(UserMessage {
                    content: TextOrBlocksWithImages::Text(format!(
                        "user {index} {}",
                        "x".repeat(160)
                    )),
                    timestamp: at,
                })))
                .expect("user");
            manager
                .append(NewEntry::Message(AgentMessage::Assistant(Box::new(
                    faux_assistant_message_with(
                        vec![faux_text(&format!("assistant {index} {}", "y".repeat(160)))],
                        &FauxMessageOptions {
                            timestamp: Some(at + 1),
                            ..FauxMessageOptions::default()
                        },
                    ),
                ))))
                .expect("assistant");
        }
        let spawner = Arc::new(TrackedSpawn::default());
        let settings = serde_json::json!({"compaction":{"keepRecentTokens":1}})
            .as_object()
            .expect("settings")
            .clone();
        let worker_spawner = Arc::clone(&spawner);
        let options = AgentSessionOptions::new(
            cwd.to_path_buf(),
            models,
            ovo_config::SettingsManager::in_memory(settings),
            Arc::new(ovo_tools::LocalExecutor::new()),
            worker_spawner,
            sources,
            cwd.to_path_buf(),
        );
        let session = AgentSession::new(options, manager).await.expect("session");
        let active = graph_probe(&session);
        let run = session.compact(None).await;
        entered.notified().await;
        drop(session);
        release.cancel();
        run.outcome()
            .await
            .expect("compaction completes after AgentSession drop");
        spawner.join().await;
        assert_eq!(active(), [0; 3], "compaction session released after finish");
    }
}

#[cfg(test)]
mod stream_closure_retention {
    use std::sync::{Arc, Mutex, OnceLock};

    use super::{Shared, build_stream_fn};
    use crate::writer::SessionWriter;

    fn test_shared(settings: &Arc<Mutex<ovo_config::SettingsManager>>) -> Arc<Shared> {
        let temp = tempfile::tempdir().expect("tempdir");
        let root = temp.keep();
        let sources: Arc<dyn ovo_session::Sources> = Arc::new(ovo_session::SystemSources);
        let store = ovo_session::SessionStore::new(root.join("agent"), Arc::clone(&sources));
        let session = store
            .create(
                &root.join("work").to_string_lossy(),
                ovo_session::CreateOptions::default(),
            )
            .expect("session");
        let writer = Arc::new(SessionWriter::spawn(session).expect("writer"));
        Arc::new(Shared {
            writer,
            state: Arc::default(),
            agent: OnceLock::new(),
            settings: Arc::clone(settings),
            stream_fn: Mutex::new(None),
            base_stream_options: Mutex::new(None),
            sources,
            extensions: ovo_ext::Runner::empty().into(),
        })
    }

    /// The stream closure must capture the settings handle and nothing of the
    /// enclosing `Shared`: `Shared` stores the closure itself, so a strong
    /// capture would keep both alive forever.
    #[test]
    fn stream_closure_captures_settings_not_shared() {
        let settings = Arc::new(Mutex::new(ovo_config::SettingsManager::in_memory(
            serde_json::Map::new(),
        )));
        let shared = test_shared(&settings);
        let models = ovo_ai::models::create_models(ovo_ai::models::CreateModelsOptions::default());
        let shared_before = Arc::strong_count(&shared);
        let settings_before = Arc::strong_count(&settings);
        let closure = build_stream_fn(&shared, &models);
        assert_eq!(
            Arc::strong_count(&settings),
            settings_before + 1,
            "the closure holds exactly one settings handle"
        );
        assert_eq!(
            Arc::strong_count(&shared),
            shared_before,
            "the closure must not hold a strong reference to Shared"
        );
        drop(closure);
    }
}

#[cfg(test)]
mod tests {
    use super::decode_base64_lenient;

    #[test]
    fn lenient_base64_matches_node_buffer_semantics() {
        assert_eq!(
            decode_base64_lenient("corrupt"),
            vec![0x72, 0x8a, 0xeb, 0xba, 0x9b]
        );
        assert_eq!(
            decode_base64_lenient("c o r r u p t"),
            vec![0x72, 0x8a, 0xeb, 0xba, 0x9b]
        );
        assert_eq!(decode_base64_lenient("AA==AA"), vec![0x00]);
        assert_eq!(decode_base64_lenient("=AQID"), Vec::<u8>::new());
        assert_eq!(decode_base64_lenient("-_"), vec![0xfb]);
        assert_eq!(decode_base64_lenient("AA-AA"), vec![0x00, 0x0f, 0x80]);
        assert_eq!(decode_base64_lenient("AQIDB"), vec![0x01, 0x02, 0x03]);
        assert_eq!(decode_base64_lenient("A!A"), vec![0x00]);
    }
}
