// Ported from earendil-works/pi packages/coding-agent/src/core/agent-session-runtime.ts (MIT).
//! `AgentSessionRuntime` (core/agent-session-runtime.ts): owns the current
//! session and the factory that builds its replacements.
//!
//! Upstream's `{cancelled}` results only become true through extension
//! `session_before_*` handlers; ovo has no extensions, so nothing returns
//! them, and `withSession` plus the
//! `session_start`/`session_shutdown` extension events are not built.
//! Upstream's "Persisted session is missing a session file" and "Failed to
//! create forked session" errors are unreachable with ovo's types and have
//! no variants here.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures::future::BoxFuture;
use ovo_session::{
    CreateOptions, NewSessionOptions, OpenCwd, OpenOptions, SessionManager, SessionStore,
    assert_session_cwd_exists, paths_equal,
};
use serde_json::Value;
use tempfile::NamedTempFile;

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
    /// Keep draining events until `rebind`: teardown can still publish them.
    fn retire(&mut self) -> BoxFuture<'_, ()> {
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

/// Owns the current [`AgentSession`] and the factory that builds its
/// replacements (`AgentSessionRuntime`).
///
/// Validation failures leave the current session active. Once a binding
/// receives [`RebindSession::retire`], teardown is irreversible: if the
/// replacement fails, dispose the runtime instead of using the old session.
pub struct AgentSessionRuntime {
    session: Arc<AgentSession>,
    store: SessionStore,
    factory: Arc<dyn SessionFactory>,
    cwd: PathBuf,
    diagnostics: Vec<Diagnostic>,
    reported: std::collections::HashSet<Diagnostic>,
    /// The current session owns this overlay until replacement or exit.
    credentials: Option<Arc<ovo_ai::auth::store::RuntimeCredentials>>,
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
            .field("cwd", &self.cwd)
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
        Ok(Self {
            session: Arc::new(created.session),
            store,
            factory,
            cwd,
            diagnostics: created.diagnostics,
            reported: std::collections::HashSet::new(),
            credentials: created.credentials,
            rebind_session: None,
        })
    }

    /// Install the rebind callback used after every successful session
    /// replacement. Installing or replacing the callback does not run it for
    /// the already-current session; the owner performs that initial bind.
    pub fn set_rebind_session<R: RebindSession + 'static>(&mut self, rebind: R) {
        self.rebind_session = Some(Box::new(rebind));
    }

    /// The current session.
    #[must_use]
    pub const fn session(&self) -> &Arc<AgentSession> {
        &self.session
    }

    /// The cwd the current session runs in.
    #[must_use]
    pub fn cwd(&self) -> &Path {
        &self.cwd
    }

    /// Diagnostics collected while building the current session.
    #[must_use]
    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.diagnostics
    }

    /// Return the diagnostics not reported yet and mark them reported. A
    /// diagnostic with the same kind and message as one returned before is
    /// left out, so an unchanged settings warning is not repeated on every
    /// replacement (agent-session-runtime.ts L127-L134).
    pub fn take_unreported_diagnostics(&mut self) -> Vec<Diagnostic> {
        crate::diagnostics::deduplicate_diagnostics(&self.diagnostics, &mut self.reported)
    }

    async fn outgoing(&self) -> Result<OutgoingSession, RuntimeError> {
        self.session
            .read_session(|manager| OutgoingSession {
                persisted: manager.is_persisted(),
                custom_session_dir: manager.custom_session_dir().map(Path::to_path_buf),
            })
            .await
            .map_err(RuntimeError::Write)
    }

    /// Abort the active response first so the aborted turn (including tool
    /// results) is persisted to the outgoing session, then flush and join
    /// the writer (upstream abort + dispose). Returns the manager the
    /// writer owned.
    async fn teardown(&mut self) -> Option<SessionManager> {
        if let Some(binding) = &mut self.rebind_session {
            binding.retire().await;
        }
        self.session.close_with_manager().await
    }

    async fn settle_credentials(&self) {
        if let Some(credentials) = &self.credentials {
            drop(credentials.settled().await);
        }
    }

    async fn apply(
        &mut self,
        request_cwd: PathBuf,
        manager: SessionManager,
    ) -> Result<(), RuntimeError> {
        // The new factory may open the same auth file via a different
        // overlay. Drain the outgoing one before losing its owner.
        self.settle_credentials().await;
        let created = self
            .factory
            .create(SessionRequest {
                cwd: request_cwd.clone(),
                manager,
            })
            .await
            .map_err(RuntimeError::Factory)?;
        self.credentials = created.credentials;
        self.session = Arc::new(created.session);
        self.diagnostics = created.diagnostics;
        self.cwd = request_cwd;
        let mut guard = RebindGuard {
            callback: self.rebind_session.take(),
            runtime: self,
        };
        if let Some(rebind) = &mut guard.callback {
            rebind.rebind(guard.runtime).await;
        }
        Ok(())
    }

    /// Start a new session (`newSession`): persisted sessions create a new
    /// file in the current session directory, in-memory sessions start a
    /// new in-memory session; `parent_session` is recorded in the header.
    ///
    /// # Errors
    /// Returns the session creation or factory failure.
    pub async fn new_session(&mut self, parent_session: Option<&str>) -> Result<(), RuntimeError> {
        let outgoing = self.outgoing().await?;
        let cwd_string = self.cwd.to_string_lossy().into_owned();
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
        self.teardown().await;
        let cwd = self.cwd.clone();
        self.apply(cwd, manager).await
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
    /// Returns the open, missing-cwd, or factory failure.
    pub async fn switch_session(
        &mut self,
        path: &Path,
        cwd_override: Option<&Path>,
    ) -> Result<(), RuntimeError> {
        let outgoing = self.outgoing().await?;
        let cwd = cwd_override.map_or_else(
            || OpenCwd::IfMissing(self.cwd.to_string_lossy().into_owned()),
            override_cwd,
        );
        let options = open_options(outgoing.custom_session_dir, cwd);
        self.switch_file(SessionFile::stored(path.to_path_buf()), options)
            .await
    }

    async fn switch_file(
        &mut self,
        file: SessionFile,
        options: OpenOptions,
    ) -> Result<(), RuntimeError> {
        // Serialize preflight with appends: opening a stored alias can repair a partial line.
        let store = self.store.clone();
        let fallback = self.cwd.clone();
        let (mut manager, refresh) = self
            .session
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
        self.teardown().await;
        if let Some(reopen) = refresh {
            manager = tokio::task::spawn_blocking(reopen)
                .await
                .map_err(std::io::Error::other)??;
        }
        let factory_cwd = PathBuf::from(manager.session().cwd());
        self.apply(factory_cwd, manager).await
    }

    /// Fork the session (`fork`): `Before` a user message moves the leaf to
    /// its parent and returns the message text; `At` clones the branch at
    /// the entry itself.
    ///
    /// # Errors
    /// Returns [`RuntimeError::InvalidForkEntry`] for a missing entry or a
    /// non-user target of `Before`, [`RuntimeError::Unsaved`] when the
    /// persisted session was never flushed, or the session/factory failure.
    pub async fn fork(
        &mut self,
        entry_id: &str,
        position: ForkPosition,
    ) -> Result<Option<String>, RuntimeError> {
        let entry_id_owned = entry_id.to_owned();
        let selected = self
            .session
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
        let (target, selected_text) = match position {
            ForkPosition::At => (Some(entry_id.to_owned()), None),
            ForkPosition::Before => {
                if entry_type.as_deref() != Some("message") || role.as_deref() != Some("user") {
                    return Err(RuntimeError::InvalidForkEntry);
                }
                (parent_id, Some(user_text))
            }
        };

        let outgoing = self.outgoing().await?;
        let previous_file = self.session.session_file();
        if outgoing.persisted {
            let custom_dir = outgoing.custom_session_dir;
            let Some(target) = target else {
                let manager = self.store.create(
                    &self.cwd.to_string_lossy(),
                    create_options(custom_dir, previous_file.as_ref()),
                )?;
                self.teardown().await;
                let cwd = self.cwd.clone();
                self.apply(cwd, manager).await?;
                return Ok(selected_text);
            };

            let current_file = previous_file.ok_or(RuntimeError::Unsaved)?;
            if !session_exists(&current_file)? {
                return Err(RuntimeError::Unsaved);
            }
            // Keep the cwd the session runs in; it differs from the
            // header's after "continue in current cwd" (23b38e60 L339).
            let mut manager = self.store.open(
                &current_file,
                open_options(custom_dir, override_cwd(&self.cwd)),
            )?;
            manager.create_branched_session(&target)?;
            self.teardown().await;
            let factory_cwd = PathBuf::from(manager.session().cwd());
            self.apply(factory_cwd, manager).await?;
            return Ok(selected_text);
        }

        // In-memory: the aborted turn is persisted to the shared manager
        // first; the branch then drops it again because it is not on the
        // forked path (#8724).
        let mut manager = self
            .teardown()
            .await
            .ok_or(RuntimeError::Write(WriteError::Closed))?;
        if let Some(target) = target {
            manager.create_branched_session(&target)?;
        } else {
            manager.new_session({
                let mut options = NewSessionOptions::default();
                options.parent_session = previous_file
                    .as_ref()
                    .map(|file| file.to_string_lossy().into_owned());
                options
            })?;
        }
        let cwd = self.cwd.clone();
        self.apply(cwd, manager).await?;
        Ok(selected_text)
    }

    async fn plan_import(
        &self,
        input: &Path,
        cwd_override: Option<&Path>,
    ) -> Result<(ImportPlan, OpenOptions), RuntimeError> {
        let input_path = self.cwd.join(input);
        let store = self.store.clone();
        let fallback = self.cwd.clone();
        let requested_cwd = cwd_override.map_or(OpenCwd::Header, override_cwd);
        self.session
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
    ) -> Result<(), RuntimeError> {
        let (plan, options) = self.plan_import(input, cwd_override).await?;
        let (source, path, live) = match plan {
            ImportPlan::Stored(path) => {
                return self.switch_file(SessionFile::stored(path), options).await;
            }
            ImportPlan::Copy { source, path, live } => (source, path, live),
        };
        let session = Arc::clone(&self.session);
        let store = self.store.clone();
        let fallback = self.cwd.clone();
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
        self.switch_file(file, options).await
    }

    /// parity: AI-AUTH-OAUTH
    ///
    /// Dispose the session for process exit: abort, flush, and join the
    /// writer, then drain pending credential mutations — an OAuth
    /// refresh may already have spent the single-use refresh token, so
    /// exiting before its result is written would leave only the spent
    /// token in `auth.json` (upstream `settleCredentialWrites`).
    pub async fn dispose(self) {
        self.session.close().await;
        self.settle_credentials().await;
    }
}
