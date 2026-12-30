//! `AgentSessionRuntime` (core/agent-session-runtime.ts): owns the current
//! session and the factory that builds its replacements.
//!
//! Upstream's `{cancelled}` results only become true through extension
//! `session_before_*` handlers; ovo has no extensions, so nothing returns
//! them, and `withSession`/`beforeSessionInvalidate` plus the
//! `session_start`/`session_shutdown` extension events are not built.
//! Upstream's "Persisted session is missing a session file" and "Failed to
//! create forked session" errors are unreachable with ovo's types and have
//! no variants here.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures::future::BoxFuture;
use ovo_session::{
    CreateOptions, NewSessionOptions, OpenOptions, SessionManager, SessionStore,
    assert_session_cwd_exists, paths_equal,
};
use serde_json::Value;

use crate::agent_session::tree::content_text;
use crate::diagnostics::Diagnostic;
use crate::{AgentSession, WriteError};

/// Rebinds front-end state to the current session after a successful replacement.
///
/// The runtime awaits the rebind before the replacement method returns.
/// Implementations must not start another session replacement from inside the
/// callback.
pub trait RebindSession: Send + Sync {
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
    /// The import copy failed.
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
    session_dir: Option<PathBuf>,
}

/// Owns the current [`AgentSession`] and the factory that builds its
/// replacements (`AgentSessionRuntime`).
///
/// Session replacement methods tear down the current session first, then
/// create and apply the next one. If creation fails, the error propagates
/// to the caller.
pub struct AgentSessionRuntime {
    session: Arc<AgentSession>,
    store: SessionStore,
    factory: Arc<dyn SessionFactory>,
    cwd: PathBuf,
    diagnostics: Vec<Diagnostic>,
    /// The current session owns this overlay until replacement or exit.
    credentials: Option<Arc<ovo_ai::auth::store::RuntimeCredentials>>,
    /// `kind\0message` of every diagnostic `take_unreported_diagnostics`
    /// returned so far.
    reported_diagnostic_keys: std::collections::HashSet<String>,
    rebind_session: Option<Box<dyn RebindSession>>,
}

impl std::fmt::Debug for AgentSessionRuntime {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AgentSessionRuntime")
            .field("cwd", &self.cwd)
            .finish_non_exhaustive()
    }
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
            credentials: created.credentials,
            reported_diagnostic_keys: std::collections::HashSet::new(),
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
        let mut unreported = Vec::new();
        for diagnostic in &self.diagnostics {
            let key = format!("{}\0{}", diagnostic.kind.as_str(), diagnostic.message);
            if self.reported_diagnostic_keys.insert(key) {
                unreported.push(diagnostic.clone());
            }
        }
        unreported
    }

    async fn outgoing(&self) -> Result<OutgoingSession, RuntimeError> {
        self.session
            .read_session(|manager| OutgoingSession {
                persisted: manager.is_persisted(),
                custom_session_dir: manager.custom_session_dir().map(Path::to_path_buf),
                session_dir: manager.session_dir().map(Path::to_path_buf),
            })
            .await
            .map_err(RuntimeError::Write)
    }

    /// Abort the active response first so the aborted turn (including tool
    /// results) is persisted to the outgoing session, then flush and join
    /// the writer (upstream abort + dispose). Returns the manager the
    /// writer owned.
    async fn teardown(session: &Arc<AgentSession>) -> Option<SessionManager> {
        session.close_with_manager().await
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
        if let Some(mut rebind) = self.rebind_session.take() {
            rebind.rebind(self).await;
            self.rebind_session = Some(rebind);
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
        Self::teardown(&self.session).await;
        let cwd = self.cwd.clone();
        self.apply(cwd, manager).await
    }

    /// Switch to another session file (`switchSession`).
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
        let cwd_string = cwd_override.map_or_else(
            || {
                if path.exists() {
                    None
                } else {
                    Some(self.cwd.to_string_lossy().into_owned())
                }
            },
            |cwd| Some(cwd.to_string_lossy().into_owned()),
        );
        let manager = self.store.open(path, {
            let mut options = OpenOptions::default();
            options.session_dir = outgoing.custom_session_dir;
            options.cwd = cwd_string;
            options
        })?;
        assert_session_cwd_exists(&manager, &self.cwd.to_string_lossy())?;
        Self::teardown(&self.session).await;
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
        let cwd_string = self.cwd.to_string_lossy().into_owned();
        if outgoing.persisted {
            let custom_dir = outgoing.custom_session_dir;
            let Some(target) = target else {
                let manager = self.store.create(
                    &cwd_string,
                    create_options(custom_dir, previous_file.as_ref()),
                )?;
                Self::teardown(&self.session).await;
                let cwd = self.cwd.clone();
                self.apply(cwd, manager).await?;
                return Ok(selected_text);
            };

            let current_file = previous_file
                .as_ref()
                .filter(|file| file.exists())
                .cloned()
                .ok_or(RuntimeError::Unsaved)?;
            // Keep the cwd the session runs in; it differs from the
            // header's after "continue in current cwd" (23b38e60 L339).
            let mut manager = self.store.open(&current_file, {
                let mut options = OpenOptions::default();
                options.session_dir = custom_dir;
                options.cwd = Some(cwd_string);
                options
            })?;
            manager.create_branched_session(&target)?;
            Self::teardown(&self.session).await;
            let factory_cwd = PathBuf::from(manager.session().cwd());
            self.apply(factory_cwd, manager).await?;
            return Ok(selected_text);
        }

        // In-memory: the aborted turn is persisted to the shared manager
        // first; the branch then drops it again because it is not on the
        // forked path (#8724).
        let mut manager = Self::teardown(&self.session)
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

    /// Import a session JSONL file and switch to it (`importFromJsonl`).
    ///
    /// Deviation: a relative `input` is resolved against the runtime cwd;
    /// upstream's `resolvePath` uses `process.cwd()` and expands `~` — the
    /// library takes no process state, so the host expands `~`. Deviation:
    /// a failed open or cwd assertion after the copy removes the copy
    /// again; upstream leaves it behind.
    ///
    /// # Errors
    /// Returns [`RuntimeError::ImportFileNotFound`] for a missing source,
    /// [`RuntimeError::InMemoryImport`] for an in-memory current session,
    /// the missing-cwd error (the copy is removed again), or the copy,
    /// open, or factory failure.
    pub async fn import_from_jsonl(
        &mut self,
        input: &Path,
        cwd_override: Option<&Path>,
    ) -> Result<(), RuntimeError> {
        let resolved = if input.is_absolute() {
            input.to_path_buf()
        } else {
            self.cwd.join(input)
        };
        if !resolved.exists() {
            return Err(RuntimeError::ImportFileNotFound(resolved));
        }

        let outgoing = self.outgoing().await?;
        let Some(session_dir) = outgoing.session_dir else {
            return Err(RuntimeError::InMemoryImport);
        };
        if !session_dir.exists() {
            std::fs::create_dir_all(&session_dir)?;
        }

        let basename = resolved
            .file_name()
            .map_or_default(|name| name.to_string_lossy().into_owned());
        let mut destination = session_dir.join(&basename);
        let source_already_stored = paths_equal(&destination, &resolved);
        if !source_already_stored {
            let stem = Path::new(&basename)
                .file_stem()
                .map_or_default(|name| name.to_string_lossy().into_owned());
            let extension = Path::new(&basename)
                .extension()
                .map_or_default(|name| format!(".{}", name.to_string_lossy()));
            let mut suffix = 1_u32;
            while destination.exists() {
                destination = session_dir.join(format!("{stem}-{suffix}{extension}"));
                suffix += 1;
            }
            // create-new semantics: an existing destination is never
            // overwritten (COPYFILE_EXCL).
            let mut source_file = std::fs::File::open(&resolved)?;
            let mut destination_file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&destination)?;
            std::io::copy(&mut source_file, &mut destination_file)?;
        }

        let manager = self.store.open(&destination, {
            let mut options = OpenOptions::default();
            options.session_dir = outgoing.custom_session_dir;
            options.cwd = cwd_override.map(|cwd| cwd.to_string_lossy().into_owned());
            options
        });
        let manager = match manager {
            Ok(manager) => manager,
            Err(error) => {
                if !source_already_stored {
                    drop(std::fs::remove_file(&destination));
                }
                return Err(RuntimeError::Open(error));
            }
        };
        if let Err(error) = assert_session_cwd_exists(&manager, &self.cwd.to_string_lossy()) {
            // The import did not happen; drop the copy so a retry with a
            // cwd override or a fork leaves no stray file (#11060).
            if !source_already_stored {
                drop(std::fs::remove_file(&destination));
            }
            return Err(RuntimeError::MissingSessionCwd(error));
        }
        Self::teardown(&self.session).await;
        let factory_cwd = PathBuf::from(manager.session().cwd());
        self.apply(factory_cwd, manager).await
    }

    /// parity: AI-AUTH-OAUTH
    ///
    /// Dispose the session for process exit: abort, flush, and join the
    /// writer, then drain pending credential mutations — an OAuth
    /// refresh may already have spent the single-use refresh token, so
    /// exiting before its result is written would leave only the spent
    /// token in `auth.json` (upstream `settleCredentialWrites`).
    pub async fn dispose(self) {
        Self::teardown(&self.session).await;
        self.settle_credentials().await;
    }
}
