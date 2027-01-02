// Ported from earendil-works/pi packages/coding-agent/src/core/agent-session-runtime.ts (MIT).
//! `AgentSessionRuntime` (core/agent-session-runtime.ts): owns the current
//! session and the factory that builds its replacements.
//!
//! Extension gates run before teardown. Once accepted, the runtime owns the
//! replacement even when the caller stops awaiting the transition.
//! Upstream's "Persisted session is missing a session file" and "Failed to
//! create forked session" errors are unreachable with ovo's types and have
//! no variants here.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use futures::FutureExt as _;
use futures::future::BoxFuture;
use ovo_session::{
    CreateOptions, NewSessionOptions, OpenCwd, OpenOptions, SessionManager, SessionStore,
    assert_session_cwd_exists, paths_equal,
};
use serde_json::Value;
use tempfile::NamedTempFile;
use tokio::sync::oneshot;
use tokio_util::sync::{CancellationToken, DropGuard};

use crate::agent_session::extensions::UnclaimedStart;
use crate::agent_session::tree::content_text;
use crate::diagnostics::Diagnostic;
use crate::{AgentSession, WriteError};

/// Rebinds front-end state to the current session after a successful replacement.
///
/// The runtime awaits the rebind after installing the session. Cancellation
/// during rebind leaves the session installed and does not replay the callback.
/// The next replacement uses the same callback unless it registered a new one.
/// Implementations must not start another replacement inside the callback.
pub trait RebindSession: Send + Sync {
    /// Stop session-bound work after validation but before the writer closes.
    /// The replacement worker waits for acknowledgement unless disposed.
    /// Drain events until `rebind`.
    fn retire(&mut self) -> BoxFuture<'static, ()> {
        Box::pin(std::future::ready(()))
    }

    /// Rebind to `runtime`'s newly applied session.
    fn rebind<'a>(&'a mut self, runtime: &'a mut AgentSessionRuntime) -> BoxFuture<'a, ()>;
}

/// What a factory builds a session for (`CreateAgentSessionRuntimeFactory`
/// options).
#[non_exhaustive]
pub struct SessionRequest {
    /// The working directory the session runs in.
    pub cwd: PathBuf,
    /// The session manager the session persists through.
    pub manager: SessionManager,
}

impl SessionRequest {
    /// Bundle the cwd with the session manager the session persists through.
    #[must_use]
    pub const fn new(cwd: PathBuf, manager: SessionManager) -> Self {
        Self { cwd, manager }
    }
}

impl std::fmt::Debug for SessionRequest {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionRequest")
            .field("cwd", &self.cwd)
            .finish_non_exhaustive()
    }
}

/// A built session and the diagnostics collected while building it.
#[non_exhaustive]
pub struct CreatedSession {
    /// The session.
    pub session: AgentSession,
    /// Diagnostics collected during the build.
    pub diagnostics: Vec<Diagnostic>,
    /// The credential overlay this session writes through, when the
    /// factory backs credentials with a persistent store.
    ///
    /// Session replacement and [`AgentSessionRuntime::dispose`] drain pending mutations
    /// after the session teardown: an OAuth refresh may already have
    /// spent the single-use refresh token, so exiting before the result
    /// is written would leave only the spent token in `auth.json`
    /// (upstream `settleCredentialWrites`).
    pub credentials: Option<Arc<ovo_ai::auth::store::RuntimeCredentials>>,
}

impl CreatedSession {
    /// Bundle a session with its build diagnostics.
    #[must_use]
    pub const fn new(session: AgentSession, diagnostics: Vec<Diagnostic>) -> Self {
        Self {
            session,
            diagnostics,
            credentials: None,
        }
    }

    /// Attach the credential overlay the session writes through.
    #[must_use]
    pub fn with_credentials(
        mut self,
        credentials: Arc<ovo_ai::auth::store::RuntimeCredentials>,
    ) -> Self {
        self.credentials = Some(credentials);
        self
    }

    fn install(mut self, cwd: PathBuf) -> Arc<Installed> {
        // Startup and teardown may outlive the runtime or its replacement waiter.
        self.session.credentials = self.credentials;
        let session = self.session.into_arc();
        Arc::new(Installed {
            session,
            cwd,
            diagnostics: self.diagnostics,
        })
    }
}

impl std::fmt::Debug for CreatedSession {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CreatedSession")
            .field("diagnostics", &self.diagnostics)
            .finish_non_exhaustive()
    }
}

/// A factory failure, shown with its own message.
pub type FactoryError = Box<dyn std::error::Error + Send + Sync>;

/// Builds the session for a cwd; called at start and on every session
/// replacement.
pub trait SessionFactory: Send + Sync {
    /// Build the session for `request`.
    ///
    /// # Errors
    /// Returns the factory failure; it propagates to the caller of the
    /// runtime operation that triggered the replacement.
    fn create(
        &self,
        request: SessionRequest,
    ) -> BoxFuture<'_, Result<CreatedSession, FactoryError>>;
}

/// Where `fork` puts the new leaf.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ForkPosition {
    /// Before the selected user message (the default): the new leaf is the
    /// message's parent and the message text is the selected text.
    #[default]
    Before,
    /// At the selected entry: the new leaf is the entry itself.
    At,
}

/// Why a runtime operation failed (Display = upstream message where one
/// exists).
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RuntimeError {
    /// The session's stored working directory does not exist.
    #[error(transparent)]
    MissingSessionCwd(#[from] ovo_session::MissingSessionCwd),
    /// The import source file does not exist.
    #[error("File not found: {}", .0.display())]
    ImportFileNotFound(PathBuf),
    /// The fork target is missing or not a user message for `Before`.
    #[error("Invalid entry ID for forking")]
    InvalidForkEntry,
    /// A persisted fork target requires a flushed session file.
    #[error("This session has not been saved yet. Send a message before cloning or forking it.")]
    Unsaved,
    /// Importing from an in-memory session: upstream's session dir is the
    /// empty string there, and `mkdirSync('', {recursive:true})` throws
    /// exactly this ENOENT (Node v26).
    #[error("ENOENT: no such file or directory, mkdir ''")]
    InMemoryImport,
    /// Creating a session failed.
    #[error(transparent)]
    Create(#[from] ovo_session::CreateError),
    /// Opening a session failed.
    #[error(transparent)]
    Open(#[from] ovo_session::OpenError),
    /// Starting a new in-place session failed.
    #[error(transparent)]
    NewSession(#[from] ovo_session::NewSessionError),
    /// Writing the branched session failed.
    #[error(transparent)]
    CreateBranchedSession(#[from] ovo_session::CreateBranchedSessionError),
    /// Session file I/O or its blocking task failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Reading the live session failed.
    #[error(transparent)]
    Write(#[from] WriteError),
    /// The factory failed to build the replacement session.
    #[error(transparent)]
    Factory(#[from] FactoryError),
    /// An extension transition gate failed or timed out.
    #[error(transparent)]
    Extension(#[from] ovo_ext::ExtensionError),
}

/// Outcome of a gateable session transition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransitionOutcome<T> {
    /// The transition completed with its value.
    Applied(T),
    /// An extension vetoed the transition before teardown or mutation.
    Cancelled,
}

impl<T> TransitionOutcome<T> {
    /// Whether an extension cancelled the transition.
    #[must_use]
    pub const fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled)
    }

    /// Unwrap the applied value, returning `None` if cancelled.
    #[must_use]
    pub fn into_applied(self) -> Option<T> {
        match self {
            Self::Applied(value) => Some(value),
            Self::Cancelled => None,
        }
    }
}

/// Everything a replacement needs to know about the outgoing session,
/// read on the writer thread in one round trip before teardown.
struct OutgoingSession {
    persisted: bool,
    custom_session_dir: Option<PathBuf>,
}

enum ImportPlan {
    Stored(PathBuf),
    Copy {
        source: PathBuf,
        path: PathBuf,
        live: bool,
    },
}

impl ImportPlan {
    fn prepare(source: PathBuf, manager: &SessionManager) -> Result<Self, RuntimeError> {
        if !source.try_exists()? {
            return Err(RuntimeError::ImportFileNotFound(source));
        }
        let dir = manager.session_dir().ok_or(RuntimeError::InMemoryImport)?;
        let (parent, basename) = source
            .parent()
            .zip(source.file_name())
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
        std::fs::create_dir_all(dir)?;
        let mut path = dir.join(basename);
        if paths_equal(parent, dir) || paths_equal(&parent.canonicalize()?, &dir.canonicalize()?) {
            return Ok(Self::Stored(path));
        }
        let stem = source.file_stem().unwrap_or(basename);
        let mut suffix = 1_u64;
        while path.try_exists()? {
            let mut name = stem.to_owned();
            name.push(format!("-{suffix}"));
            if let Some(extension) = source.extension() {
                name.push(".");
                name.push(extension);
            }
            path = dir.join(name);
            suffix += 1;
        }
        let live = manager.shares_file(&source)?;
        Ok(Self::Copy { source, path, live })
    }
}

/// A file to open, optionally awaiting publication from a validated copy.
struct SessionFile {
    path: PathBuf,
    staged: Option<NamedTempFile>,
}

impl SessionFile {
    const fn stored(path: PathBuf) -> Self {
        Self { path, staged: None }
    }

    fn open(
        self,
        store: &SessionStore,
        options: OpenOptions,
        fallback: &Path,
    ) -> Result<SessionManager, RuntimeError> {
        let Self { path, staged } = self;
        if let Some(staged) = staged {
            staged
                .persist_noclobber(&path)
                .map_err(std::io::Error::from)?;
        }
        let manager = store.open(&path, options)?;
        assert_session_cwd_exists(&manager, &fallback.to_string_lossy())?;
        Ok(manager)
    }

    fn stage(
        source: &Path,
        path: PathBuf,
        store: &SessionStore,
        options: OpenOptions,
        fallback: &Path,
    ) -> Result<Self, RuntimeError> {
        let dir = path
            .parent()
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
        let mut input = ovo_session::open_session_reader(source)?;
        let mut staged = NamedTempFile::new_in(dir)?;
        std::io::copy(&mut input, &mut staged)?;
        let manager = store.open(staged.path(), options)?;
        assert_session_cwd_exists(&manager, &fallback.to_string_lossy()).map_err(|mut error| {
            error.session_file.clone_from(&path);
            error
        })?;
        Ok(Self {
            path,
            staged: Some(staged),
        })
    }
}

struct Installed {
    session: Arc<AgentSession>,
    cwd: PathBuf,
    diagnostics: Vec<Diagnostic>,
}

/// A cancelled waiter leaves the runtime owning both the worker and its
/// installed session. Session admission waits for discovery, not for rebind.
struct Replacement {
    installed: Arc<OnceLock<Arc<Installed>>>,
    owner: Option<DropGuard>,
    worker: oneshot::Receiver<Result<Option<UnclaimedStart>, RuntimeError>>,
}

// Forward the executor's Tokio context for factories using async I/O, without
// requiring one for embedded sessions.
async fn create_replacement(
    factory: Arc<dyn SessionFactory>,
    request: SessionRequest,
) -> Result<CreatedSession, RuntimeError> {
    let context = tokio::runtime::Handle::try_current().ok();
    crate::agent_session::on_session_thread("ovo-session-factory", move || {
        let _entered = context.as_ref().map(tokio::runtime::Handle::enter);
        futures::executor::block_on(factory.create(request))
    })
    .await?
    .map_err(RuntimeError::Factory)
}

/// Owns the current [`AgentSession`] and the factory that builds its
/// replacements (`AgentSessionRuntime`).
///
/// Validation failures leave the current session active. Once a binding
/// receives [`RebindSession::retire`], teardown is irreversible: if the
/// replacement fails, dispose the runtime instead of using the old session.
pub struct AgentSessionRuntime {
    current: Arc<Installed>,
    pending: Option<Replacement>,
    store: SessionStore,
    factory: Arc<dyn SessionFactory>,
    reported: std::collections::HashSet<Diagnostic>,
    rebind_session: Option<Box<dyn RebindSession>>,
}

struct RebindGuard<'a> {
    runtime: &'a mut AgentSessionRuntime,
    callback: Option<Box<dyn RebindSession>>,
}

impl Drop for RebindGuard<'_> {
    fn drop(&mut self) {
        if self.runtime.rebind_session.is_none() {
            self.runtime.rebind_session = self.callback.take();
        }
    }
}

impl std::fmt::Debug for AgentSessionRuntime {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AgentSessionRuntime")
            .field("cwd", &self.cwd())
            .finish_non_exhaustive()
    }
}

fn override_cwd(cwd: &Path) -> OpenCwd {
    OpenCwd::Override(cwd.to_string_lossy().into_owned())
}

fn open_options(custom_dir: Option<PathBuf>, cwd: OpenCwd) -> OpenOptions {
    let mut options = OpenOptions::default();
    options.session_dir = custom_dir;
    options.cwd = cwd;
    options
}

fn session_exists(path: &Path) -> Result<bool, ovo_session::OpenError> {
    path.try_exists()
        .map_err(|source| ovo_session::OpenError::Read {
            path: path.to_path_buf(),
            source,
        })
}

fn create_options(custom_dir: Option<PathBuf>, previous_file: Option<&PathBuf>) -> CreateOptions {
    let mut options = CreateOptions::default();
    options.session_dir = custom_dir;
    options.parent_session = previous_file.map(|file| file.to_string_lossy().into_owned());
    options
}

impl AgentSessionRuntime {
    /// Create the initial runtime from a factory and an initial session
    /// target (`createAgentSessionRuntime`): the cwd assertion runs before
    /// the factory.
    ///
    /// # Errors
    /// Returns [`RuntimeError::MissingSessionCwd`] for a persisted session
    /// whose stored cwd is gone, or the factory failure.
    pub async fn start(
        store: SessionStore,
        factory: Arc<dyn SessionFactory>,
        request: SessionRequest,
    ) -> Result<Self, RuntimeError> {
        assert_session_cwd_exists(&request.manager, &request.cwd.to_string_lossy())?;
        let cwd = request.cwd.clone();
        let created = factory
            .create(request)
            .await
            .map_err(RuntimeError::Factory)?;
        let current = created.install(cwd);
        current
            .session
            .start_extensions(
                ovo_ext::SessionStartReason::Startup,
                ovo_ext::ResourcesDiscoverReason::Startup,
                None,
            )
            .await?
            .claim();
        Ok(Self {
            current,
            pending: None,
            store,
            factory,
            reported: std::collections::HashSet::new(),
            rebind_session: None,
        })
    }

    /// Install the rebind callback used after every successful session
    /// replacement. Installing or replacing the callback does not run it for
    /// the already-current session; the owner performs that initial bind.
    pub fn set_rebind_session<R: RebindSession + 'static>(&mut self, rebind: R) {
        self.rebind_session = Some(Box::new(rebind));
    }

    fn installed(&self) -> &Arc<Installed> {
        self.pending
            .as_ref()
            .and_then(|pending| pending.installed.get())
            .unwrap_or(&self.current)
    }

    /// The current session. During replacement its identity is available
    /// before startup completes, but prompts wait for resource discovery.
    #[must_use]
    pub fn session(&self) -> &Arc<AgentSession> {
        &self.installed().session
    }

    /// The cwd the current session runs in.
    #[must_use]
    pub fn cwd(&self) -> &Path {
        &self.installed().cwd
    }

    /// Diagnostics collected while building the current session.
    #[must_use]
    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.installed().diagnostics
    }

    /// Return the diagnostics not reported yet and mark them reported. A
    /// diagnostic with the same kind and message as one returned before is
    /// left out, so an unchanged settings warning is not repeated on every
    /// replacement (agent-session-runtime.ts L127-L134).
    pub fn take_unreported_diagnostics(&mut self) -> Vec<Diagnostic> {
        let current = Arc::clone(self.installed());
        crate::diagnostics::deduplicate_diagnostics(&current.diagnostics, &mut self.reported)
    }

    async fn outgoing(&self) -> Result<OutgoingSession, RuntimeError> {
        self.session()
            .read_session(|manager| OutgoingSession {
                persisted: manager.is_persisted(),
                custom_session_dir: manager.custom_session_dir().map(Path::to_path_buf),
            })
            .await
            .map_err(RuntimeError::Write)
    }

    async fn apply<F>(
        &mut self,
        shutdown: ovo_ext::SessionShutdownReason,
        target: Option<PathBuf>,
        reason: ovo_ext::SessionStartReason,
        prepare: impl FnOnce(Option<SessionManager>) -> F + Send + 'static,
    ) -> Result<(), RuntimeError>
    where
        F: Future<Output = Result<SessionRequest, RuntimeError>> + Send + 'static,
    {
        let outgoing = Arc::clone(self.session());
        let previous_file = outgoing.session_file();
        let factory = Arc::clone(&self.factory);
        let installed = Arc::new(OnceLock::new());
        let slot = Arc::clone(&installed);
        let activity = outgoing.activity().await;
        let retire = self.rebind_session.as_mut().map(|binding| binding.retire());
        let disposed = CancellationToken::new();
        let owner = disposed.clone().drop_guard();
        let replace = async move {
            if let Some(retire) = retire {
                tokio::select! {
                    biased;
                    () = disposed.cancelled() => {
                        // The result receiver may already be gone. This worker
                        // is the last owner of the outgoing session's cleanup.
                        outgoing.quit().await;
                        return Ok(None);
                    },
                    () = retire => {},
                }
            }
            let manager = outgoing.close_with_manager(Some((shutdown, target))).await;
            drop(activity);
            let request = prepare(manager).await?;
            let cwd = request.cwd.clone();
            let next = create_replacement(factory, request).await?.install(cwd);
            let publication = next
                .session
                .begin_publication()
                .map_err(|error| RuntimeError::Factory(Box::new(error)))?;
            let next = slot.get_or_init(|| next);
            let start = next
                .session
                .start_extensions(
                    reason,
                    ovo_ext::ResourcesDiscoverReason::Startup,
                    previous_file,
                )
                .await?;
            // An abandoned replacement finishes discovery but must not admit
            // waiting inputs before its cleanup worker can run.
            if !disposed.is_cancelled() {
                publication.finish();
            }
            Ok(Some(start))
        };
        let (done, worker) = oneshot::channel();
        self.session().spawner.spawn(Box::pin(async move {
            // Dropping an undelivered result also drops its unclaimed start.
            drop(done.send(replace.await));
        }));
        self.pending = Some(Replacement {
            installed,
            owner: Some(owner),
            worker,
        });
        self.finish_replacement().await
    }

    async fn adopt_replacement(&mut self) -> Result<bool, RuntimeError> {
        let Some(pending) = &mut self.pending else {
            return Ok(false);
        };
        let result = (&mut pending.worker).await;
        // Once installed, the successor owns the writer even if startup is interrupted.
        self.current = Arc::clone(self.installed());
        self.pending = None;
        let Some(start) = result.map_err(std::io::Error::other)?? else {
            return Ok(false);
        };
        start.claim();
        Ok(true)
    }

    async fn finish_replacement(&mut self) -> Result<(), RuntimeError> {
        if !self.adopt_replacement().await? {
            return Ok(());
        }
        let mut guard = RebindGuard {
            callback: self.rebind_session.take(),
            runtime: self,
        };
        if let Some(rebind) = &mut guard.callback {
            rebind.rebind(guard.runtime).await;
        }
        Ok(())
    }

    /// Execute a registered extension slash command with a runtime-backed
    /// [`ovo_ext::CommandContext`] capable of switching, creating, or forking
    /// the owned session.
    ///
    /// # Errors
    /// Returns extension, gate, or pending replacement errors.
    pub async fn execute_command(
        &mut self,
        name: &str,
        args: String,
    ) -> Result<bool, RuntimeError> {
        self.finish_replacement().await?;
        let session = Arc::clone(self.session());
        let runner = session.extensions();
        if !runner.has_command(name) {
            return Ok(false);
        }
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        let ctx = session.command_context_with_transitions(tx);
        let mut command = std::pin::pin!(runner.invoke_command(name, args, ctx));
        let mut rx_open = true;
        loop {
            tokio::select! {
                biased;
                result = &mut command => return result.map_err(RuntimeError::Extension),
                request = rx.recv(), if rx_open => match request {
                    Some(request) => self.handle_context_transition(request).await,
                    None => rx_open = false,
                },
            }
        }
    }

    async fn handle_context_transition(
        &mut self,
        request: crate::agent_session::context::TransitionRequest,
    ) {
        use crate::agent_session::context::TransitionOp;
        if request.generation != self.session().context_generation()
            || !self.session().context_gate().is_live()
        {
            drop(
                request
                    .reply
                    .send(Err(ovo_ext::ExtensionError::StaleContext)),
            );
            return;
        }
        let result = match request.op {
            TransitionOp::NewSession { parent_session } => self
                .new_session(parent_session.as_deref())
                .await
                .map(|outcome| ovo_ext::TransitionResult {
                    cancelled: outcome.is_cancelled(),
                    editor_text: None,
                }),
            TransitionOp::SwitchSession { path } => {
                self.switch_session(&path, None)
                    .await
                    .map(|outcome| ovo_ext::TransitionResult {
                        cancelled: outcome.is_cancelled(),
                        editor_text: None,
                    })
            }
            TransitionOp::Fork { entry_id, position } => {
                let fork_position = match position {
                    ovo_ext::CommandForkPosition::Before => ForkPosition::Before,
                    ovo_ext::CommandForkPosition::At => ForkPosition::At,
                };
                self.fork(&entry_id, fork_position).await.map(|outcome| {
                    let cancelled = outcome.is_cancelled();
                    ovo_ext::TransitionResult {
                        cancelled,
                        editor_text: outcome.into_applied().flatten(),
                    }
                })
            }
        };
        let mapped = result.map_err(|error| match error {
            RuntimeError::Extension(extension) => extension,
            _ => ovo_ext::ExtensionError::Failed,
        });
        drop(request.reply.send(mapped));
    }

    /// Drive a prompt through the owned runtime, routing registered extension
    /// slash commands through [`Self::execute_command`] so handlers may replace
    /// the active session.
    ///
    /// # Errors
    /// Returns [`crate::PromptError`] on command, extension, or prompt failure.
    pub async fn prompt(
        &mut self,
        text: String,
        options: crate::PromptOptions,
    ) -> Result<crate::PromptOutcome, crate::PromptError> {
        if let Some((name, args)) = self.session().match_extension_command(&text) {
            self.execute_command(&name, args)
                .await
                .map_err(|error| crate::PromptError::Extension(error.to_string()))?;
            return Ok(crate::PromptOutcome::Handled);
        }
        self.session().prompt(text, options).await
    }

    /// Start a new session (`newSession`): persisted sessions create a new
    /// file in the current session directory, in-memory sessions start a
    /// new in-memory session; `parent_session` is recorded in the header.
    ///
    /// # Errors
    /// Returns the gate, session creation or factory failure.
    pub async fn new_session(
        &mut self,
        parent_session: Option<&str>,
    ) -> Result<TransitionOutcome<()>, RuntimeError> {
        self.finish_replacement().await?;
        let _activity = self.session().activity().await;
        let gate = self
            .session()
            .extensions()
            .before_switch(&ovo_ext::SessionBeforeSwitchEvent {
                reason: ovo_ext::SwitchReason::New,
                target_session_file: None,
            })
            .await?;
        if gate == ovo_ext::TransitionGate::Cancel {
            return Ok(TransitionOutcome::Cancelled);
        }
        let outgoing = self.outgoing().await?;
        let cwd = self.cwd().to_owned();
        let cwd_string = cwd.to_string_lossy().into_owned();
        let manager = if outgoing.persisted {
            self.store.create(&cwd_string, {
                let mut options = CreateOptions::default();
                options.session_dir = outgoing.custom_session_dir;
                options.parent_session = parent_session.map(str::to_owned);
                options
            })?
        } else {
            let session = ovo_session::Session::new(
                &cwd_string,
                {
                    let mut options = NewSessionOptions::default();
                    options.parent_session = parent_session.map(str::to_owned);
                    options
                },
                Arc::clone(self.store.sources()),
            )?;
            SessionManager::in_memory(session)
        };
        let target_file = manager.session_file().map(Path::to_path_buf);
        self.apply(
            ovo_ext::SessionShutdownReason::New,
            target_file,
            ovo_ext::SessionStartReason::New,
            move |_| async move { Ok(SessionRequest::new(cwd, manager)) },
        )
        .await?;
        Ok(TransitionOutcome::Applied(()))
    }

    /// Switch to a session file (`switchSession`). Switching back to the
    /// current file includes any turn settled while closing the session.
    ///
    /// A path that does not exist opens a new session at that path; without
    /// a cwd override the new session's cwd is the runtime's (upstream's
    /// `SessionManager.open` falls back to the process cwd, which the
    /// runtime cwd stands in for).
    ///
    /// # Errors
    /// Returns the gate, open, missing-cwd, or factory failure.
    pub async fn switch_session(
        &mut self,
        path: &Path,
        cwd_override: Option<&Path>,
    ) -> Result<TransitionOutcome<()>, RuntimeError> {
        self.finish_replacement().await?;
        let _activity = self.session().activity().await;
        let gate = self
            .session()
            .extensions()
            .before_switch(&ovo_ext::SessionBeforeSwitchEvent {
                reason: ovo_ext::SwitchReason::Resume,
                target_session_file: Some(path.to_path_buf()),
            })
            .await?;
        if gate == ovo_ext::TransitionGate::Cancel {
            return Ok(TransitionOutcome::Cancelled);
        }
        let outgoing = self.outgoing().await?;
        let cwd = cwd_override.map_or_else(
            || OpenCwd::IfMissing(self.cwd().to_string_lossy().into_owned()),
            override_cwd,
        );
        let options = open_options(outgoing.custom_session_dir, cwd);
        self.switch_file(SessionFile::stored(path.to_path_buf()), options)
            .await?;
        Ok(TransitionOutcome::Applied(()))
    }

    async fn switch_file(
        &mut self,
        file: SessionFile,
        options: OpenOptions,
    ) -> Result<(), RuntimeError> {
        // Serialize preflight with appends: opening a stored alias can repair a partial line.
        let store = self.store.clone();
        let fallback = self.cwd().to_owned();
        let target_path = file.path.clone();
        let (mut manager, refresh) = self
            .session()
            .read_session(move |current| {
                let stored = file.staged.is_none();
                let manager = file.open(&store, options.clone(), &fallback)?;
                let refresh = if stored
                    && let Some(path) = manager.session_file()
                    && current.shares_file(path)?
                {
                    let target = SessionFile::stored(path.to_owned());
                    Some(move || target.open(&store, options, &fallback))
                } else {
                    None
                };
                Ok::<_, RuntimeError>((manager, refresh))
            })
            .await??;
        self.apply(
            ovo_ext::SessionShutdownReason::Resume,
            Some(target_path),
            ovo_ext::SessionStartReason::Resume,
            move |_| async move {
                if let Some(reopen) = refresh {
                    manager = tokio::task::spawn_blocking(reopen)
                        .await
                        .map_err(std::io::Error::other)??;
                }
                Ok(SessionRequest::new(
                    PathBuf::from(manager.session().cwd()),
                    manager,
                ))
            },
        )
        .await
    }

    /// Clone the current session at its active leaf.
    ///
    /// # Errors
    /// Returns [`RuntimeError::InvalidForkEntry`] when the session has no leaf,
    /// [`RuntimeError::Unsaved`] when a persisted session has no file, or the
    /// gate/session/factory failure.
    pub async fn clone_session(&mut self) -> Result<TransitionOutcome<()>, RuntimeError> {
        self.finish_replacement().await?;
        let leaf = self
            .session()
            .read_session(|manager| manager.session().leaf_id().map(str::to_owned))
            .await
            .map_err(RuntimeError::Write)?
            .ok_or(RuntimeError::InvalidForkEntry)?;
        Ok(match self.fork(&leaf, ForkPosition::At).await? {
            TransitionOutcome::Applied(_) => TransitionOutcome::Applied(()),
            TransitionOutcome::Cancelled => TransitionOutcome::Cancelled,
        })
    }

    async fn read_fork_entry(
        &self,
        entry_id: &str,
        position: ForkPosition,
    ) -> Result<(Option<String>, Option<String>), RuntimeError> {
        let entry_id_owned = entry_id.to_owned();
        let selected = self
            .session()
            .read_session(move |manager| {
                manager.session().entry(&entry_id_owned).map(|entry| {
                    let map = entry.as_map();
                    let role = map
                        .get("message")
                        .and_then(|message| message.get("role"))
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    let text = match entry.entry_type() {
                        Some("message") => content_text(
                            map.get("message")
                                .and_then(|message| message.get("content")),
                            "",
                        ),
                        _ => String::new(),
                    };
                    (
                        entry.entry_type().map(str::to_owned),
                        role,
                        entry.parent_id().map(str::to_owned),
                        text,
                    )
                })
            })
            .await
            .map_err(RuntimeError::Write)?;
        let Some((entry_type, role, parent_id, user_text)) = selected else {
            return Err(RuntimeError::InvalidForkEntry);
        };
        match position {
            ForkPosition::At => Ok((Some(entry_id.to_owned()), None)),
            ForkPosition::Before => {
                if entry_type.as_deref() != Some("message") || role.as_deref() != Some("user") {
                    return Err(RuntimeError::InvalidForkEntry);
                }
                Ok((parent_id, Some(user_text)))
            }
        }
    }

    /// Fork the session (`fork`): `Before` a user message moves the leaf to
    /// its parent and returns the message text; `At` clones the branch at
    /// the entry itself.
    ///
    /// # Errors
    /// Returns [`RuntimeError::InvalidForkEntry`] for a missing entry or a
    /// non-user target of `Before`, [`RuntimeError::Unsaved`] when the
    /// persisted session was never flushed, or the gate/session/factory failure.
    pub async fn fork(
        &mut self,
        entry_id: &str,
        position: ForkPosition,
    ) -> Result<TransitionOutcome<Option<String>>, RuntimeError> {
        self.finish_replacement().await?;
        let _activity = self.session().activity().await;
        let (target, selected_text) = self.read_fork_entry(entry_id, position).await?;

        let gate_position = match position {
            ForkPosition::Before => ovo_ext::ForkGatePosition::Before,
            ForkPosition::At => ovo_ext::ForkGatePosition::At,
        };
        let gate = self
            .session()
            .extensions()
            .before_fork(&ovo_ext::SessionBeforeForkEvent {
                entry_id: entry_id.to_owned(),
                position: gate_position,
            })
            .await?;
        if matches!(gate, ovo_ext::BeforeForkDecision::Cancel) {
            return Ok(TransitionOutcome::Cancelled);
        }

        let outgoing = self.outgoing().await?;
        let previous_file = self.session().session_file();
        if outgoing.persisted {
            let (cwd, manager) = self.build_persisted_fork_manager(
                outgoing.custom_session_dir,
                previous_file.as_ref(),
                target.as_deref(),
            )?;
            let target_file = manager.session_file().map(Path::to_path_buf);
            self.apply(
                ovo_ext::SessionShutdownReason::Fork,
                target_file,
                ovo_ext::SessionStartReason::Fork,
                move |_| async move { Ok(SessionRequest::new(cwd, manager)) },
            )
            .await?;
            return Ok(TransitionOutcome::Applied(selected_text));
        }

        // In-memory: the aborted turn is persisted to the shared manager
        // first; the branch then drops it again because it is not on the
        // forked path (#8724).
        let cwd = self.cwd().to_owned();
        self.apply(
            ovo_ext::SessionShutdownReason::Fork,
            None,
            ovo_ext::SessionStartReason::Fork,
            move |manager| async move {
                let mut manager = manager.ok_or(RuntimeError::Write(WriteError::Closed))?;
                if let Some(target) = target {
                    manager.create_branched_session(&target)?;
                } else {
                    let mut options = NewSessionOptions::default();
                    options.parent_session = previous_file
                        .as_ref()
                        .map(|file| file.to_string_lossy().into_owned());
                    manager.new_session(options)?;
                }
                Ok(SessionRequest::new(cwd, manager))
            },
        )
        .await?;
        Ok(TransitionOutcome::Applied(selected_text))
    }

    fn build_persisted_fork_manager(
        &self,
        custom_dir: Option<PathBuf>,
        previous_file: Option<&PathBuf>,
        target: Option<&str>,
    ) -> Result<(PathBuf, SessionManager), RuntimeError> {
        let Some(target) = target else {
            let manager = self.store.create(
                &self.cwd().to_string_lossy(),
                create_options(custom_dir, previous_file),
            )?;
            return Ok((self.cwd().to_owned(), manager));
        };
        let current_file = previous_file.ok_or(RuntimeError::Unsaved)?;
        if !session_exists(current_file)? {
            return Err(RuntimeError::Unsaved);
        }
        // Keep the cwd the session runs in; it differs from the
        // header's after "continue in current cwd" (23b38e60 L339).
        let mut manager = self.store.open(
            current_file,
            open_options(custom_dir, override_cwd(self.cwd())),
        )?;
        manager.create_branched_session(target)?;
        let factory_cwd = PathBuf::from(manager.session().cwd());
        Ok((factory_cwd, manager))
    }

    async fn plan_import(
        &self,
        input: &Path,
        cwd_override: Option<&Path>,
    ) -> Result<(ImportPlan, OpenOptions), RuntimeError> {
        let input_path = self.cwd().join(input);
        let store = self.store.clone();
        let fallback = self.cwd().to_owned();
        let requested_cwd = cwd_override.map_or(OpenCwd::Header, override_cwd);
        self.session()
            .read_session(move |manager| {
                let options = open_options(
                    manager.custom_session_dir().map(Path::to_path_buf),
                    requested_cwd,
                );
                let plan = ImportPlan::prepare(input_path, manager)?;
                if let ImportPlan::Copy {
                    source, live: true, ..
                } = &plan
                {
                    // Preflight in the writer FIFO so open cannot repair a partially written line.
                    let current = store.open(source, options.clone())?;
                    assert_session_cwd_exists(&current, &fallback.to_string_lossy())?;
                }
                Ok((plan, options))
            })
            .await?
    }

    /// Import a session JSONL file and switch to it (`importFromJsonl`).
    ///
    /// Deviation: a relative `input` is resolved against the runtime cwd;
    /// upstream's `resolvePath` uses `process.cwd()` and expands `~` — the
    /// library takes no process state, so the host expands `~`. External
    /// files are copied and validated privately before publication without
    /// replacement. Cancelling during staging discards the copy; once
    /// publication starts, the validated file can outlive the switch.
    /// Already-stored files are switched to in place. A live file outside
    /// the session directory is copied only after its active run settles;
    /// a failed copy leaves the original writer usable.
    ///
    /// # Errors
    /// Returns [`RuntimeError::ImportFileNotFound`] for a missing source,
    /// [`RuntimeError::InMemoryImport`] for an in-memory current session,
    /// or the copy, open, missing-cwd, publication or factory failure.
    pub async fn import_from_jsonl(
        &mut self,
        input: &Path,
        cwd_override: Option<&Path>,
    ) -> Result<TransitionOutcome<()>, RuntimeError> {
        self.finish_replacement().await?;
        let _activity = self.session().activity().await;
        let (plan, options) = self.plan_import(input, cwd_override).await?;
        let planned_target = match &plan {
            ImportPlan::Stored(path) | ImportPlan::Copy { path, .. } => path.clone(),
        };
        let gate = self
            .session()
            .extensions()
            .before_switch(&ovo_ext::SessionBeforeSwitchEvent {
                reason: ovo_ext::SwitchReason::Resume,
                target_session_file: Some(planned_target),
            })
            .await?;
        if gate == ovo_ext::TransitionGate::Cancel {
            return Ok(TransitionOutcome::Cancelled);
        }
        let (source, path, live) = match plan {
            ImportPlan::Stored(path) => {
                self.switch_file(SessionFile::stored(path), options).await?;
                return Ok(TransitionOutcome::Applied(()));
            }
            ImportPlan::Copy { source, path, live } => (source, path, live),
        };
        let session = Arc::clone(self.session());
        let store = self.store.clone();
        let fallback = self.cwd().to_owned();
        let validation = options.clone();
        let stage = move || SessionFile::stage(&source, path, &store, validation, &fallback);
        let (file, _pause) = if live {
            // Settle first, but keep the writer usable if copying or publication fails.
            let pause = session.pause_for_import()?;
            session.abort().await;
            (session.read_session(move |_| stage()).await??, Some(pause))
        } else {
            let file = tokio::task::spawn_blocking(stage)
                .await
                .map_err(std::io::Error::other)??;
            (file, None)
        };
        self.switch_file(file, options).await?;
        Ok(TransitionOutcome::Applied(()))
    }

    /// parity: AI-AUTH-OAUTH
    ///
    /// Close admission and adopt any committed replacement without rebinding
    /// the frontend. Settle active work, emit `session_shutdown`, join the writer
    /// and drain pending credential mutations.
    /// Dropping the waiter leaves the worker in charge. If the executor drops
    /// the worker, the waiter continues the same teardown without replaying it.
    pub async fn dispose(mut self) {
        if let Some(pending) = &mut self.pending {
            // Only a frontend acknowledgement is interruptible. After it, the
            // worker must finish installing the session we are going to close.
            drop(pending.owner.take());
        }
        let session = self.session();
        session.close_admission();
        let executor = Arc::clone(&session.spawner);
        let cleanup = async move {
            // Only an acknowledged retirement interruption proves the worker
            // finished Quit. A lost worker leaves its session for us to close.
            if self.pending.is_some() && matches!(self.adopt_replacement().await, Ok(false)) {
                return;
            }
            self.session().quit().await;
        }
        .shared();
        let worker = cleanup.clone();
        let (done, wait) = oneshot::channel();
        executor.spawn(Box::pin(async move {
            worker.await;
            let _closed = done.send(());
        }));
        if wait.await.is_err() {
            cleanup.await;
        }
    }
}
