//! Blocking filesystem storage for sessions.
//!
//! Every method performs blocking `std::fs` I/O on the calling thread.
//!
//! # Concurrency
//!
//! One process owns a session file. Each append is written as a single
//! `write(2)`-sized buffer through `O_APPEND`: on local POSIX filesystems
//! lines from two processes do not overwrite each other, but neither
//! process sees the other's entries until it reopens the file, both may
//! append children of the same parent, and NFS gives no guarantee. There
//! is no locking.

#![expect(
    clippy::excessive_nesting,
    reason = "the open/fork branches mirror upstream control flow"
)]
#![expect(clippy::collapsible_if, reason = "checks mirror upstream sequencing")]
#![expect(
    clippy::shadow_unrelated,
    reason = "local names mirror upstream variables"
)]
#![expect(
    clippy::redundant_clone,
    reason = "error paths clone the path for the error value while the original stays in use"
)]
#![expect(
    clippy::assigning_clones,
    reason = "clone assignment keeps error-path ownership simple"
)]

use std::ffi::OsStr;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

#[cfg(windows)]
use same_file::is_same_file;
use serde_json::Value;

use crate::entry::Entry;
use crate::lines::{is_header, parse_session_lines};
use crate::list::{ListProgressFn, SessionInfo, read_session_header};
use crate::paths;
use crate::session::{
    AppendError, BranchError, BranchExportError, LoadError, NewEntry, NewSessionError,
    NewSessionOptions, Session,
};
use crate::sources::Sources;

/// Options for [`SessionStore::create`].
#[non_exhaustive]
#[derive(Default, Clone, Debug)]
pub struct CreateOptions {
    /// Custom session directory; the cwd's default when `None` or equal to it.
    pub session_dir: Option<PathBuf>,
    /// Explicit session id.
    pub id: Option<String>,
    /// Parent session path recorded in the header.
    pub parent_session: Option<String>,
}

/// Options for [`SessionStore::open`].
#[non_exhaustive]
#[derive(Default, Clone, Debug)]
pub struct OpenOptions {
    /// Custom session directory for `/new`, `/fork` and `/clone`.
    pub session_dir: Option<PathBuf>,
    /// Working directory override; the header's `cwd` when `None`.
    pub cwd: Option<String>,
}

/// Options for [`SessionStore::fork_from`].
#[non_exhaustive]
#[derive(Default, Clone, Debug)]
pub struct ForkOptions {
    /// Custom session directory; the target cwd's default when `None`.
    pub session_dir: Option<PathBuf>,
    /// Explicit session id.
    pub id: Option<String>,
}

/// Why a path is unusable.
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PathError {
    /// The path is not absolute.
    #[error("path must be absolute: {0}")]
    Relative(String),
}

/// Why [`SessionStore::create`] failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CreateError {
    /// The explicit session id is invalid.
    #[error(
        "Session id must be non-empty, contain only alphanumeric characters, '-', '_', and '.', and start and end with an alphanumeric character"
    )]
    InvalidSessionId,
    /// The working directory is not an absolute path.
    #[error("cwd must be an absolute path: {0}")]
    RelativePath(String),
}

impl From<NewSessionError> for CreateError {
    fn from(error: NewSessionError) -> Self {
        match error {
            NewSessionError::InvalidSessionId => Self::InvalidSessionId,
            NewSessionError::RelativeCwd(cwd) => Self::RelativePath(cwd),
        }
    }
}

/// Why [`SessionStore::open`] failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum OpenError {
    /// The session file path is not absolute.
    #[error("path must be absolute: {0}")]
    RelativePath(String),
    /// The file could not be read.
    #[error("failed to read session file {}", path.display())]
    Read {
        /// The session file.
        path: PathBuf,
        /// The I/O error.
        #[source]
        source: std::io::Error,
    },
    /// The file is not a valid session; its bytes are left untouched.
    #[error("Session file is not a valid ovo session: {}", path.display())]
    NotASession {
        /// The session file.
        path: PathBuf,
    },
    /// Neither the options nor the header provide a working directory.
    ///
    /// Deviation: upstream falls back to `process.cwd()`.
    #[error("session file {} has no cwd and none was given", path.display())]
    MissingCwd {
        /// The session file.
        path: PathBuf,
    },
    /// The header declares an unsupported session version.
    #[error("failed to load session file {}", path.display())]
    UnsupportedVersion {
        /// The session file.
        path: PathBuf,
        /// The load error.
        #[source]
        source: LoadError,
    },
    /// The file could not be written.
    #[error("failed to write session file {}", path.display())]
    Write {
        /// The session file.
        path: PathBuf,
        /// The I/O error.
        #[source]
        source: std::io::Error,
    },
}

/// Why [`SessionStore::fork_from`] failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ForkError {
    /// The source path is not absolute.
    #[error("path must be absolute: {0}")]
    RelativePath(String),
    /// The source file could not be read.
    #[error("failed to read session file {}", path.display())]
    Read {
        /// The source file.
        path: PathBuf,
        /// The I/O error.
        #[source]
        source: std::io::Error,
    },
    /// The source file is empty or invalid.
    #[error("Cannot fork: source session file is empty or invalid: {}", path.display())]
    EmptySource {
        /// The source file.
        path: PathBuf,
    },
    /// The source header declares an unsupported session version.
    ///
    /// Deviation: upstream copies v1/v2 bodies under a v3 header.
    #[error("failed to load session file {}", path.display())]
    UnsupportedVersion {
        /// The source file.
        path: PathBuf,
        /// The load error.
        #[source]
        source: LoadError,
    },
    /// The session directory could not be created.
    #[error("failed to create session directory {}", path.display())]
    CreateDir {
        /// The directory.
        path: PathBuf,
        /// The I/O error.
        #[source]
        source: std::io::Error,
    },
    /// The explicit session id is invalid.
    #[error(
        "Session id must be non-empty, contain only alphanumeric characters, '-', '_', and '.', and start and end with an alphanumeric character"
    )]
    InvalidSessionId,
    /// The forked file could not be written.
    #[error("failed to write session file {}", path.display())]
    Write {
        /// The forked file.
        path: PathBuf,
        /// The I/O error.
        #[source]
        source: std::io::Error,
    },
    /// Opening the forked file failed.
    #[error("failed to open forked session")]
    Open(#[source] OpenError),
}

/// Why [`SessionManager::create_branched_session`] failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CreateBranchedSessionError {
    /// The leaf entry does not exist.
    #[error("Entry {0} not found")]
    EntryNotFound(String),
    /// The branched file could not be written.
    #[error("failed to write session file {}", path.display())]
    Write {
        /// The session file.
        path: PathBuf,
        /// The I/O error.
        #[source]
        source: std::io::Error,
    },
}

impl From<BranchError> for CreateBranchedSessionError {
    fn from(error: BranchError) -> Self {
        match error {
            BranchError::EntryNotFound(id) => Self::EntryNotFound(id),
        }
    }
}

/// Why a session listing ended early.
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ListError {
    /// The progress callback broke out (upstream `AbortError`).
    #[error("session listing cancelled")]
    Cancelled,
    /// The cwd is not an absolute, resolvable path.
    #[error("cwd must be an absolute path: {0}")]
    RelativePath(String),
}

/// The on-disk state of a persisted session.
#[derive(Debug)]
struct FileState {
    file: PathBuf,
    session_dir: PathBuf,
    custom_session_dir: Option<PathBuf>,
    flushed: bool,
}

/// Factory and discovery entry point for persisted sessions.
#[derive(Clone)]
pub struct SessionStore {
    agent_dir: PathBuf,
    sources: Arc<dyn Sources>,
}

impl std::fmt::Debug for SessionStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionStore")
            .field("agent_dir", &self.agent_dir)
            .finish_non_exhaustive()
    }
}

impl SessionStore {
    /// A store rooted at `agent_dir` (the upstream `~/.pi/agent` equivalent).
    pub fn new(agent_dir: impl Into<PathBuf>, sources: Arc<dyn Sources>) -> Self {
        Self {
            agent_dir: agent_dir.into(),
            sources,
        }
    }

    /// The agent directory.
    #[must_use]
    pub fn agent_dir(&self) -> &Path {
        &self.agent_dir
    }

    /// The clock/id source sessions of this store are built with.
    #[must_use]
    pub fn sources(&self) -> &Arc<dyn Sources> {
        &self.sources
    }

    /// `agent_dir/sessions` — does not create the directory.
    #[must_use]
    pub fn sessions_dir(&self) -> PathBuf {
        self.agent_dir.join("sessions")
    }

    /// The default session directory of a cwd. Blocking; does not create it.
    ///
    /// # Errors
    /// Returns [`PathError::Relative`] when `cwd` is not absolute.
    pub fn default_session_dir(&self, cwd: &str) -> Result<PathBuf, PathError> {
        let resolved = paths::resolve(cwd).map_err(|_| PathError::Relative(cwd.to_owned()))?;
        Ok(paths::default_session_dir(
            &self.agent_dir,
            &resolved.to_string_lossy(),
        ))
    }

    fn dirs(&self, cwd: &str, session_dir: Option<&Path>) -> (Option<PathBuf>, PathBuf) {
        let default = paths::default_session_dir(&self.agent_dir, cwd);
        let custom = session_dir.and_then(|dir| {
            if paths::paths_equal(dir, &default) {
                None
            } else {
                Some(dir.to_path_buf())
            }
        });
        let effective = custom.clone().unwrap_or(default);
        (custom, effective)
    }

    /// Create a new persisted session. The file is not written until the
    /// session holds a user or assistant message. Blocking.
    ///
    /// # Errors
    /// Returns [`CreateError`] when the cwd is relative or the id invalid.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "options are owned by the call per the public API"
    )]
    pub fn create(&self, cwd: &str, options: CreateOptions) -> Result<SessionManager, CreateError> {
        let session_options = NewSessionOptions {
            id: options.id.clone(),
            parent_session: options.parent_session.clone(),
        };
        let session = Session::new(cwd, session_options, Arc::clone(&self.sources))?;
        let (custom, dir) = self.dirs(session.cwd(), options.session_dir.as_deref());
        let timestamp = session.header().timestamp().unwrap_or_default();
        let file = dir.join(paths::file_name(timestamp, session.session_id()));
        Ok(SessionManager {
            session,
            file: Some(FileState {
                file,
                session_dir: dir,
                custom_session_dir: custom,
                flushed: false,
            }),
        })
    }

    /// Open a specific session file. Blocking.
    ///
    /// An unterminated final line is repaired by appending `"\n"`. An empty
    /// file is initialized with a fresh header; a non-empty file that is not
    /// a session fails with its bytes untouched.
    ///
    /// # Errors
    /// Returns [`OpenError`] for relative paths, read/write failures,
    /// non-session files, missing cwds, and unsupported versions.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "options are owned by the call per the public API"
    )]
    pub fn open(&self, path: &Path, options: OpenOptions) -> Result<SessionManager, OpenError> {
        if !path.is_absolute() {
            return Err(OpenError::RelativePath(path.to_string_lossy().into_owned()));
        }
        if let Some(cwd) = &options.cwd {
            if paths::resolve(cwd).is_err() {
                return Err(OpenError::RelativePath(cwd.clone()));
            }
        }
        let path = paths::resolve(&path.to_string_lossy())
            .map_err(|_| OpenError::RelativePath(path.to_string_lossy().into_owned()))?;
        if path.exists() {
            let bytes = fs::read(&path).map_err(|source| OpenError::Read {
                path: path.clone(),
                source,
            })?;
            let text = String::from_utf8_lossy(&bytes);
            let records = parse_session_lines(&text);
            let valid = records.first().is_some_and(is_header);
            if !valid {
                if bytes.is_empty() {
                    // Empty file: initialize with a fresh header, flushed.
                    let cwd = options
                        .cwd
                        .clone()
                        .ok_or_else(|| OpenError::MissingCwd { path: path.clone() })?;
                    let session = Session::new(
                        &cwd,
                        NewSessionOptions::default(),
                        Arc::clone(&self.sources),
                    )
                    .map_err(|error| match error {
                        NewSessionError::RelativeCwd(cwd) => OpenError::RelativePath(cwd),
                        NewSessionError::InvalidSessionId => {
                            OpenError::MissingCwd { path: path.clone() }
                        }
                    })?;
                    let jsonl = session.to_jsonl().map_err(|source| OpenError::Write {
                        path: path.clone(),
                        source: std::io::Error::new(std::io::ErrorKind::InvalidData, source),
                    })?;
                    write_truncated(&path, jsonl.as_bytes()).map_err(|source| {
                        OpenError::Write {
                            path: path.clone(),
                            source,
                        }
                    })?;
                    return Ok(self.persisted(session, &path, &options, true));
                }
                return Err(OpenError::NotASession { path: path.clone() });
            }
            // Repair an unterminated final line.
            if !text.is_empty() && !text.ends_with('\n') {
                append_bytes(&path, b"\n").map_err(|source| OpenError::Write {
                    path: path.clone(),
                    source,
                })?;
            }
            let cwd = match options.cwd.clone() {
                Some(cwd) => cwd,
                None => records
                    .first()
                    .and_then(|header| header.get("cwd"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .ok_or_else(|| OpenError::MissingCwd { path: path.clone() })?,
            };
            let session = Session::from_records(
                &cwd,
                NewSessionOptions::default(),
                records,
                Arc::clone(&self.sources),
            )
            .map_err(|source| OpenError::UnsupportedVersion {
                path: path.clone(),
                source,
            })?;
            return Ok(self.persisted(session, &path, &options, true));
        }
        // Missing file: new session, not flushed.
        let cwd = options
            .cwd
            .clone()
            .ok_or_else(|| OpenError::MissingCwd { path: path.clone() })?;
        let session = Session::new(
            &cwd,
            NewSessionOptions::default(),
            Arc::clone(&self.sources),
        )
        .map_err(|error| match error {
            NewSessionError::RelativeCwd(cwd) => OpenError::RelativePath(cwd),
            NewSessionError::InvalidSessionId => OpenError::MissingCwd { path: path.clone() },
        })?;
        Ok(self.persisted(session, &path, &options, false))
    }

    fn persisted(
        &self,
        session: Session,
        file: &Path,
        options: &OpenOptions,
        flushed: bool,
    ) -> SessionManager {
        let (custom, dir) = self.dirs(session.cwd(), options.session_dir.as_deref());
        SessionManager {
            session,
            file: Some(FileState {
                file: file.to_path_buf(),
                session_dir: dir,
                custom_session_dir: custom,
                flushed,
            }),
        }
    }

    /// Continue the most recent session of the directory, or create a new
    /// one. Blocking.
    ///
    /// # Errors
    /// Returns [`OpenError`] when opening the found file or initializing the
    /// new session fails.
    pub fn continue_recent(
        &self,
        cwd: &str,
        session_dir: Option<&Path>,
    ) -> Result<SessionManager, OpenError> {
        let default_dir = self
            .default_session_dir(cwd)
            .map_err(|_| OpenError::RelativePath(cwd.to_owned()))?;
        let (dir, filter_cwd) = if let Some(dir) = session_dir {
            (dir.to_path_buf(), !paths::paths_equal(dir, &default_dir))
        } else {
            if let Err(error) = fs::create_dir_all(&default_dir) {
                return Err(OpenError::Write {
                    path: default_dir.clone(),
                    source: error,
                });
            }
            (default_dir.clone(), false)
        };
        let resolved_cwd =
            paths::resolve(cwd).map_err(|_| OpenError::RelativePath(cwd.to_owned()))?;
        let mut candidates: Vec<(PathBuf, std::time::SystemTime)> = Vec::new();
        if let Ok(read_dir) = fs::read_dir(&dir) {
            for entry in read_dir {
                let Ok(entry) = entry else {
                    candidates.clear();
                    break;
                };
                let name = entry.file_name();
                if !name.to_string_lossy().ends_with(".jsonl") {
                    continue;
                }
                // `statSync` follows symlinks: stat the path, not the dirent.
                let Ok(metadata) = fs::metadata(entry.path()) else {
                    candidates.clear();
                    break;
                };
                let Ok(mtime) = metadata.modified() else {
                    candidates.clear();
                    break;
                };
                candidates.push((entry.path(), mtime));
            }
        }
        candidates.sort_by_key(|entry| std::cmp::Reverse(entry.1));
        for (candidate, _) in candidates {
            let Some(header) = read_session_header(&candidate) else {
                continue;
            };
            if filter_cwd {
                let header_cwd = header.as_map().get("cwd").and_then(Value::as_str);
                let matches = header_cwd
                    .filter(|cwd| !cwd.is_empty())
                    .and_then(|cwd| paths::resolve(cwd).ok())
                    .is_some_and(|resolved| paths::paths_equal(&resolved, &resolved_cwd));
                if !matches {
                    continue;
                }
            }
            return self.open(
                &candidate,
                OpenOptions {
                    session_dir: session_dir.map(Path::to_path_buf),
                    cwd: Some(cwd.to_owned()),
                },
            );
        }
        self.create(
            cwd,
            CreateOptions {
                session_dir: session_dir.map(Path::to_path_buf),
                id: None,
                parent_session: None,
            },
        )
        .map_err(|error| match error {
            CreateError::InvalidSessionId => OpenError::MissingCwd { path: dir },
            CreateError::RelativePath(cwd) => OpenError::RelativePath(cwd),
        })
    }

    /// Fork a session from another project into `target_cwd`: a new file
    /// with the full history under a new id, `parentSession` pointing at the
    /// source. Blocking.
    ///
    /// # Errors
    /// Returns [`ForkError`] for unreadable or invalid sources, unsupported
    /// versions, and write failures.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "options are owned by the call per the public API"
    )]
    pub fn fork_from(
        &self,
        source: &Path,
        target_cwd: &str,
        options: ForkOptions,
    ) -> Result<SessionManager, ForkError> {
        if !source.is_absolute() {
            return Err(ForkError::RelativePath(
                source.to_string_lossy().into_owned(),
            ));
        }
        let source = paths::resolve(&source.to_string_lossy())
            .map_err(|_| ForkError::RelativePath(source.to_string_lossy().into_owned()))?;
        let resolved_target = paths::resolve(target_cwd)
            .map_err(|_| ForkError::RelativePath(target_cwd.to_owned()))?;
        // A missing source file reads as empty upstream (`loadEntriesFromFile`
        // returns []), so it is the empty-source error, not a read error.
        let bytes = match fs::read(&source) {
            Ok(bytes) => bytes,
            Err(source_error) if source_error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(source_error) => {
                return Err(ForkError::Read {
                    path: source.clone(),
                    source: source_error,
                });
            }
        };
        let text = String::from_utf8_lossy(&bytes);
        let records = parse_session_lines(&text);
        if records.is_empty() || !records.first().is_some_and(is_header) {
            return Err(ForkError::EmptySource {
                path: source.clone(),
            });
        }
        if !text.is_empty() && !text.ends_with('\n') {
            append_bytes(&source, b"\n").map_err(|source_error| ForkError::Write {
                path: source.clone(),
                source: source_error,
            })?;
        }
        let header = records.first().cloned().unwrap_or(Value::Null);
        check_records_version(&header).map_err(|load_error| ForkError::UnsupportedVersion {
            path: source.clone(),
            source: load_error,
        })?;

        let default_dir =
            paths::default_session_dir(&self.agent_dir, &resolved_target.to_string_lossy());
        let dir = options.session_dir.clone().unwrap_or(default_dir);
        fs::create_dir_all(&dir).map_err(|source_error| ForkError::CreateDir {
            path: dir.clone(),
            source: source_error,
        })?;

        if let Some(id) = &options.id {
            if !crate::session::is_valid_session_id(id) {
                return Err(ForkError::InvalidSessionId);
            }
        }
        let id = options.id.clone().unwrap_or_else(|| self.sources.uuid_v7());
        let timestamp = crate::js::to_iso_string(self.sources.now_ms());
        let file = dir.join(paths::file_name(&timestamp, &id));

        let mut new_header = serde_json::Map::new();
        new_header.insert("type".to_owned(), Value::String("session".to_owned()));
        new_header.insert("version".to_owned(), Value::Number(3.into()));
        new_header.insert("id".to_owned(), Value::String(id));
        new_header.insert("timestamp".to_owned(), Value::String(timestamp));
        new_header.insert(
            "cwd".to_owned(),
            Value::String(resolved_target.to_string_lossy().into_owned()),
        );
        new_header.insert(
            "parentSession".to_owned(),
            Value::String(source.to_string_lossy().into_owned()),
        );

        let mut buffer = Vec::new();
        let header_line =
            ovo_ai::json::to_string(&new_header).map_err(|error| ForkError::Write {
                path: file.clone(),
                source: std::io::Error::new(std::io::ErrorKind::InvalidData, error),
            })?;
        buffer.extend_from_slice(header_line.as_bytes());
        buffer.push(b'\n');
        for record in &records {
            if record.get("type").and_then(Value::as_str) == Some("session") {
                continue;
            }
            if let Value::Object(_) = record {
                let line = ovo_ai::json::to_string(record).map_err(|error| ForkError::Write {
                    path: file.clone(),
                    source: std::io::Error::new(std::io::ErrorKind::InvalidData, error),
                })?;
                buffer.extend_from_slice(line.as_bytes());
                buffer.push(b'\n');
            }
        }
        write_new_file(&file, &buffer).map_err(|source_error| ForkError::Write {
            path: file.clone(),
            source: source_error,
        })?;

        self.open(
            &file,
            OpenOptions {
                session_dir: options.session_dir.clone(),
                cwd: Some(resolved_target.to_string_lossy().into_owned()),
            },
        )
        .map_err(ForkError::Open)
    }

    /// Find an exact session id without loading transcript bodies. Blocking;
    /// best effort, any error yields `None`.
    #[must_use]
    pub fn find_by_id(&self, cwd: &str, id: &str, session_dir: Option<&Path>) -> Option<PathBuf> {
        let default_dir = self.default_session_dir(cwd).ok()?;
        let (dir, filter_cwd) = if let Some(dir) = session_dir {
            (dir.to_path_buf(), !paths::paths_equal(dir, &default_dir))
        } else {
            fs::create_dir_all(&default_dir).ok()?;
            (default_dir.clone(), false)
        };
        let resolved_cwd = paths::resolve(cwd).ok()?;
        let read_dir = fs::read_dir(&dir).ok()?;
        for entry in read_dir {
            let Ok(entry) = entry else {
                return None;
            };
            if !entry.file_name().to_string_lossy().ends_with(".jsonl") {
                continue;
            }
            let Some(header) = read_session_header(&entry.path()) else {
                continue;
            };
            if header.id() != id {
                continue;
            }
            if filter_cwd {
                let matches = header
                    .as_map()
                    .get("cwd")
                    .and_then(Value::as_str)
                    .filter(|cwd| !cwd.is_empty())
                    .and_then(|cwd| paths::resolve(cwd).ok())
                    .is_some_and(|resolved| paths::paths_equal(&resolved, &resolved_cwd));
                if !matches {
                    continue;
                }
            }
            return Some(entry.path());
        }
        None
    }

    /// List the sessions of a directory, best effort. Blocking.
    ///
    /// # Errors
    /// Returns [`ListError::Cancelled`] when the progress callback breaks.
    pub fn list(
        &self,
        cwd: &str,
        session_dir: Option<&Path>,
        progress: Option<&mut ListProgressFn<'_>>,
    ) -> Result<Vec<SessionInfo>, ListError> {
        let default_dir = self
            .default_session_dir(cwd)
            .map_err(|_| ListError::RelativePath(cwd.to_owned()))?;
        let (dir, filter_cwd) = if let Some(dir) = session_dir {
            (dir.to_path_buf(), !paths::paths_equal(dir, &default_dir))
        } else {
            if fs::create_dir_all(&default_dir).is_err() {
                return Ok(Vec::new());
            }
            (default_dir.clone(), false)
        };
        let resolved_cwd =
            paths::resolve(cwd).map_err(|_| ListError::RelativePath(cwd.to_owned()))?;
        crate::list::list_sessions(&dir, filter_cwd.then_some(resolved_cwd), progress)
    }

    /// List all sessions across every project directory. Blocking.
    ///
    /// # Errors
    /// Returns [`ListError::Cancelled`] when the progress callback breaks.
    pub fn list_all(
        &self,
        session_dir: Option<&Path>,
        progress: Option<&mut ListProgressFn<'_>>,
    ) -> Result<Vec<SessionInfo>, ListError> {
        crate::list::list_all_sessions(&self.sessions_dir(), session_dir, progress)
    }
}

fn check_records_version(header: &Value) -> Result<(), LoadError> {
    let version = header.get("version");
    let ok =
        matches!(version, Some(Value::Number(number)) if number.as_f64().is_some_and(|v| v >= 3.0));
    if ok {
        return Ok(());
    }
    let version_text = match version {
        None | Some(Value::Null) => "1 (no version field)".to_owned(),
        Some(value) => ovo_ai::json::to_string(value).unwrap_or_else(|_| "unknown".to_owned()),
    };
    Err(LoadError::UnsupportedVersion {
        version: version_text,
    })
}

fn append_bytes(path: &Path, bytes: &[u8]) -> Result<(), std::io::Error> {
    let mut file = fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)?;
    file.write_all(bytes)
}

fn write_truncated(path: &Path, bytes: &[u8]) -> Result<(), std::io::Error> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = fs::OpenOptions::new()
        .write(true)
        .truncate(true)
        .create(true)
        .open(path)?;
    file.write_all(bytes)
}

fn write_new_file(path: &Path, bytes: &[u8]) -> Result<(), std::io::Error> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(bytes)
}

fn export_io(path: &Path, source: std::io::Error) -> BranchExportError {
    BranchExportError::Io {
        path: path.to_path_buf(),
        source,
    }
}

#[cfg(unix)]
fn is_same_file(left: &Path, right: &Path) -> std::io::Result<bool> {
    use std::os::unix::fs::MetadataExt;

    let left = fs::metadata(left)?;
    let right = fs::metadata(right)?;
    Ok(left.dev() == right.dev() && left.ino() == right.ino())
}

#[cfg(not(any(unix, windows)))]
fn is_same_file(_left: &Path, _right: &Path) -> std::io::Result<bool> {
    Err(std::io::ErrorKind::Unsupported.into())
}

// Probe the actual directory's name semantics without occupying either
// reserved name. On Unix the extra path component can exceed PATH_MAX even
// when both original names fit, so look them up relative to the probe handle.
#[cfg(unix)]
fn names_alias(parent: &Path, left: &OsStr, right: &OsStr) -> std::io::Result<bool> {
    use std::os::unix::fs::PermissionsExt;

    use rustix::fs::{AtFlags, Mode, OFlags, openat, statat, unlinkat};
    use rustix::io::Errno;

    let probe = tempfile::Builder::new()
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir_in(parent)?;
    let dir = fs::File::open(probe.path())?;
    openat(
        &dir,
        left,
        OFlags::CREATE | OFlags::EXCL | OFlags::WRONLY | OFlags::CLOEXEC,
        Mode::RUSR | Mode::WUSR,
    )?;
    let result = statat(&dir, right, AtFlags::SYMLINK_NOFOLLOW);
    unlinkat(&dir, left, AtFlags::empty())?;
    probe.close()?;
    match result {
        Ok(_) => Ok(true),
        Err(Errno::NOENT) => Ok(false),
        Err(error) => Err(error.into()),
    }
}

#[cfg(not(unix))]
fn names_alias(parent: &Path, left: &OsStr, right: &OsStr) -> std::io::Result<bool> {
    let probe = tempfile::tempdir_in(parent)?;
    fs::File::create_new(probe.path().join(left))?;
    let equal = probe.path().join(right).try_exists()?;
    probe.close()?;
    Ok(equal)
}

#[derive(Default)]
struct ExportLocation {
    existing: PathBuf,
    missing: PathBuf,
}

#[derive(Clone, Copy)]
enum SourceRole {
    File,
    Directory,
}

impl ExportLocation {
    // Leave links unresolved so the source walk can visit their targets
    // from the containing directory, not just see the final location.
    fn push(&mut self, component: Component<'_>) -> std::io::Result<Option<PathBuf>> {
        match component {
            Component::Prefix(_) | Component::RootDir => self.existing.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !self.missing.pop() {
                    self.existing.pop();
                }
            }
            Component::Normal(name) if self.missing.as_os_str().is_empty() => {
                let next = self.existing.join(name);
                match fs::symlink_metadata(&next) {
                    Ok(metadata) if metadata.is_symlink() => return Ok(Some(next)),
                    Ok(_) => self.existing = fs::canonicalize(next)?,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                        self.missing.push(name);
                    }
                    Err(error) => return Err(error),
                }
            }
            Component::Normal(name) => self.missing.push(name),
        }
        Ok(None)
    }

    fn conflicts_with(&self, source: &Self, role: SourceRole) -> std::io::Result<bool> {
        if matches!(role, SourceRole::Directory)
            && self.missing.iter().count() > source.missing.iter().count()
        {
            return Ok(false);
        }
        if self.existing != source.existing && !is_same_file(&self.existing, &source.existing)? {
            return Ok(false);
        }
        for (left, right) in self.missing.iter().zip(&source.missing) {
            if left != right && !names_alias(&self.existing, left, right)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn conflicts_with_source(&self, source: &Path) -> std::io::Result<bool> {
        let mut reserved = Self::default();
        let mut remaining = std::path::absolute(source)?;
        let mut components = remaining.components();
        while let Some(component) = components.next() {
            if let Some(link) = reserved.push(component)? {
                // A missing link target isn't an uncreated session directory.
                fs::metadata(&link)?;
                remaining = fs::read_link(link)?.join(components.as_path());
                components = remaining.components();
            } else if matches!(component, Component::Normal(_))
                && !components.as_path().as_os_str().is_empty()
                && self.conflicts_with(&reserved, SourceRole::Directory)?
            {
                return Ok(true);
            }
        }
        self.conflicts_with(&reserved, SourceRole::File)
    }
}

fn export_destination(output: &Path) -> std::io::Result<ExportLocation> {
    let mut destination = ExportLocation::default();
    for component in output.components() {
        match destination.push(component) {
            Ok(Some(link)) => destination.existing = fs::canonicalize(link)?,
            Ok(None) => {}
            // An existing source file may itself be the blocking parent.
            Err(error)
                if error.kind() == std::io::ErrorKind::NotADirectory
                    && fs::metadata(&destination.existing)?.is_file() =>
            {
                break;
            }
            Err(error) => return Err(error),
        }
    }

    Ok(destination)
}

fn source_conflict(output: &Path, source: &Path) -> std::io::Result<bool> {
    // Only the native lookup enforces the whole path's link budget and
    // traversal through a non-directory followed by `..`.
    source.try_exists()?;
    for _ in 0..2 {
        let destination = export_destination(output)?;
        if destination.conflicts_with_source(source)? {
            return Ok(true);
        }
        // A sibling may have created the first missing directory between
        // walks. Never accept a comparison made from inconsistent anchors.
        if let Some(first) = destination.missing.iter().next()
            && destination.existing.join(first).try_exists()?
        {
            continue;
        }
        return Ok(false);
    }
    Err(std::io::Error::other(
        "export directory changed during preflight",
    ))
}

fn check_export_destination(output: &Path, source: Option<&Path>) -> Result<(), BranchExportError> {
    if let Some(source) = source {
        if source_conflict(output, source).map_err(|error| export_io(output, error))? {
            return Err(BranchExportError::SourceConflict {
                output: output.to_path_buf(),
                source_file: source.to_path_buf(),
            });
        }
    }

    match fs::symlink_metadata(output) {
        Ok(_) => {
            let metadata = fs::metadata(output).map_err(|error| export_io(output, error))?;
            if !metadata.is_file() {
                return Err(export_io(
                    output,
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "export destination is not a file",
                    ),
                ));
            }
            fs::File::open(output).map_err(|error| export_io(output, error))?;
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(export_io(output, error)),
    }
    Ok(())
}

fn publish_export(path: &Path, parent: &Path, bytes: &[u8]) -> Result<(), BranchExportError> {
    fs::create_dir_all(parent).map_err(|error| export_io(path, error))?;
    #[cfg(windows)]
    let temporary = tempfile::Builder::new().make_in(parent, clack_private_fs::create_new_file);
    #[cfg(not(windows))]
    let temporary = tempfile::NamedTempFile::new_in(parent);
    let mut temporary = temporary.map_err(|error| export_io(path, error))?;
    temporary
        .write_all(bytes)
        .map_err(|error| export_io(path, error))?;
    temporary
        .as_file()
        .sync_all()
        .map_err(|error| export_io(path, error))?;
    temporary
        .persist(path)
        .map(|_| ())
        .map_err(|error| export_io(path, error.error))
}

fn default_export_file_name(timestamp: &str) -> String {
    format!("session-{}.jsonl", paths::encode_timestamp(timestamp))
}

/// A session plus, when persisted, its file (upstream `SessionManager`).
///
/// Blocking: every method performing I/O uses blocking `std::fs` calls on
/// the calling thread.
#[derive(Debug)]
pub struct SessionManager {
    session: Session,
    file: Option<FileState>,
}

impl SessionManager {
    /// Wrap an in-memory session (no file persistence).
    #[must_use]
    pub const fn in_memory(session: Session) -> Self {
        Self {
            session,
            file: None,
        }
    }

    /// The session.
    #[must_use]
    pub const fn session(&self) -> &Session {
        &self.session
    }

    /// True when the session persists to a file.
    #[must_use]
    pub const fn is_persisted(&self) -> bool {
        self.file.is_some()
    }

    /// The session file, when persisted.
    #[must_use]
    pub fn session_file(&self) -> Option<&Path> {
        self.file.as_ref().map(|file| file.file.as_path())
    }

    /// The directory new session files go into.
    #[must_use]
    pub fn session_dir(&self) -> Option<&Path> {
        self.file.as_ref().map(|file| file.session_dir.as_path())
    }

    /// The custom session directory, when not using the cwd's default.
    #[must_use]
    pub fn custom_session_dir(&self) -> Option<&Path> {
        self.file
            .as_ref()
            .and_then(|file| file.custom_session_dir.as_deref())
    }

    /// True when sessions use the cwd's default directory.
    #[must_use]
    pub fn uses_default_session_dir(&self) -> bool {
        self.custom_session_dir().is_none()
    }

    /// Export the active branch of a file-backed or in-memory session and
    /// return the absolute path to the published file.
    ///
    /// Exported sessions can contain personal history. Choose a destination
    /// with appropriate access controls.
    ///
    /// Relative paths resolve against `cwd` and a leading `~` expands to
    /// `home`. On Windows the supplied base must be absolute. Drive-relative
    /// names require the same drive as `cwd` (ignoring letter case) or return
    /// [`BranchExportError::Io`] before destination I/O. Absolute paths can
    /// name any drive. Ordinary Windows names use Win32 normalization; an
    /// explicitly verbatim path keeps its literal spelling.
    /// With no `output`, the file is `session-<timestamp>.jsonl` in
    /// `cwd`, using the ISO UTC export timestamp with `:` and `.` replaced by
    /// `-`. After checking the destination, the exporter creates missing
    /// parents recursively and atomically replaces the destination with a
    /// private temporary sibling.
    ///
    /// # Errors
    /// Propagates [`Session::serialize_branch`] errors. Before creating parents,
    /// the exporter returns [`BranchExportError::SourceConflict`] if the paths
    /// alias or either file would occupy a directory required by the other.
    /// This protection starts at session creation, even before the first flush.
    ///
    /// Existing destinations must be readable files. Lookup, read and
    /// publication failures return [`BranchExportError::Io`], including when
    /// Windows cannot establish an owner-only ACL on the temporary file.
    /// Any error leaves the previous destination unchanged.
    pub fn export_jsonl(
        &self,
        cwd: &Path,
        home: &Path,
        output: Option<&Path>,
        trailing: impl FnOnce(Option<&str>, &str) -> Vec<Entry>,
    ) -> Result<PathBuf, BranchExportError> {
        let serialization = self.session.serialize_branch_with_timestamp(trailing)?;
        let requested = output.map_or_else(
            || PathBuf::from(default_export_file_name(&serialization.timestamp)),
            Path::to_path_buf,
        );
        let output = paths::resolve_host_path(&requested, cwd, home)
            .map_err(|error| export_io(&requested, error))?;
        let Some(parent) = output.parent() else {
            return Err(export_io(
                &output,
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "export destination has no parent directory",
                ),
            ));
        };
        check_export_destination(&output, self.session_file())?;
        publish_export(&output, parent, serialization.jsonl.as_bytes())?;
        Ok(output)
    }

    /// Append an entry and persist it. Blocking.
    ///
    /// The file is created only once the session holds a user or assistant
    /// message (`_persist`); on a write failure the in-memory append —
    /// including label map changes — is rolled back (issue #10166).
    ///
    /// # Errors
    /// Returns [`AppendError`] for validation and write failures.
    pub fn append(&mut self, entry: NewEntry) -> Result<String, AppendError> {
        let previous_leaf = self.session.leaf_id().map(str::to_owned);
        let labels = self.session.labels_snapshot();
        let id = self.session.append(entry)?;
        let Some(file) = &mut self.file else {
            return Ok(id);
        };
        let write_result = if file.flushed {
            let line = self
                .session
                .raw_lines()
                .last()
                .and_then(|map| ovo_ai::json::to_string(map).ok())
                .map(|mut line| {
                    line.push('\n');
                    line.into_bytes()
                });
            match line {
                Some(bytes) => append_bytes(&file.file, &bytes),
                None => Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "entry serialization failed",
                )),
            }
        } else if self.session.has_conversation() {
            let jsonl = self
                .session
                .to_jsonl()
                .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error));
            match jsonl {
                Ok(jsonl) => {
                    if let Some(parent) = file.file.parent() {
                        if let Err(error) = fs::create_dir_all(parent) {
                            Err(error)
                        } else {
                            write_new_file(&file.file, jsonl.as_bytes())
                        }
                    } else {
                        write_new_file(&file.file, jsonl.as_bytes())
                    }
                }
                Err(error) => Err(error),
            }
        } else {
            Ok(())
        };
        if let Err(source) = write_result {
            let path = self.file.as_ref().map_or_default(|file| file.file.clone());
            self.session.rollback_append(&id, previous_leaf, labels);
            return Err(AppendError::Write { path, source });
        }
        if let Some(file) = &mut self.file {
            if !file.flushed && self.session.has_conversation() {
                file.flushed = true;
            }
        }
        Ok(id)
    }

    /// Move the leaf pointer; memory only.
    ///
    /// # Errors
    /// Returns [`BranchError::EntryNotFound`] for unknown ids.
    pub fn branch(&mut self, id: &str) -> Result<(), BranchError> {
        self.session.branch(id)
    }

    /// Reset the leaf pointer; memory only.
    pub fn reset_leaf(&mut self) {
        self.session.reset_leaf();
    }

    /// Start a new session; persisted sessions switch to a new unwritten
    /// file in the session directory.
    ///
    /// # Errors
    /// Returns [`NewSessionError::InvalidSessionId`] for an invalid id.
    pub fn new_session(
        &mut self,
        options: NewSessionOptions,
    ) -> Result<Option<PathBuf>, NewSessionError> {
        self.session.new_session(options)?;
        if let Some(file) = &mut self.file {
            let timestamp = self.session.header().timestamp().unwrap_or_default();
            let path = file
                .session_dir
                .join(paths::file_name(timestamp, self.session.session_id()));
            file.file = path.clone();
            file.flushed = false;
            return Ok(Some(path));
        }
        Ok(None)
    }

    /// Create a new session file containing only the path from the root to
    /// `leaf_id`. Blocking; returns the new file path when persisted.
    ///
    /// # Errors
    /// Returns [`CreateBranchedSessionError`] when the leaf is unknown or
    /// the rewrite fails.
    pub fn create_branched_session(
        &mut self,
        leaf_id: &str,
    ) -> Result<Option<PathBuf>, CreateBranchedSessionError> {
        let Some(file) = &self.file else {
            self.session
                .create_branched_session(leaf_id)
                .map_err(CreateBranchedSessionError::from)?;
            return Ok(None);
        };
        let parent = file.file.to_string_lossy().into_owned();
        self.session
            .create_branched_session_with_parent(leaf_id, Some(&parent))
            .map_err(CreateBranchedSessionError::from)?;
        let timestamp = self.session.header().timestamp().unwrap_or_default();
        let session_dir = file.session_dir.clone();
        let path = session_dir.join(paths::file_name(timestamp, self.session.session_id()));
        if self.session.has_conversation() {
            let jsonl =
                self.session
                    .to_jsonl()
                    .map_err(|error| CreateBranchedSessionError::Write {
                        path: path.clone(),
                        source: std::io::Error::new(std::io::ErrorKind::InvalidData, error),
                    })?;
            write_truncated(&path, jsonl.as_bytes()).map_err(|source| {
                CreateBranchedSessionError::Write {
                    path: path.clone(),
                    source,
                }
            })?;
        }
        if let Some(file) = &mut self.file {
            file.file = path.clone();
            file.flushed = self.session.has_conversation();
        }
        Ok(Some(path))
    }
}
