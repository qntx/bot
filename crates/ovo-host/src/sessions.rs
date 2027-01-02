// Ported from earendil-works/pi packages/coding-agent/src/core/sdk.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/main.ts (MIT).
//! Session path/id resolution and initial session selection.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ovo_harness::diagnostics::Diagnostic;
use ovo_session::{CreateOptions, ForkOptions, OpenOptions, SessionManager, SessionStore};

use crate::{HostError, SessionMode, SessionOptions, home_dir};

#[expect(
    clippy::case_sensitive_file_extension_comparisons,
    reason = "upstream resolveSessionPath compares the literal lowercase suffix"
)]
fn looks_like_path(arg: &str) -> bool {
    arg.contains('/') || arg.contains('\\') || arg.ends_with(".jsonl")
}

/// A resolved session argument: the session file and the other project's
/// cwd when the session belongs to one.
#[derive(Debug)]
#[non_exhaustive]
pub struct ResolvedSession {
    /// The session file path.
    pub path: PathBuf,
    /// `None` for a direct path argument or a session of the current
    /// working directory's project; the other project's verbatim header cwd
    /// when the session was only found among another project's sessions
    /// (empty for old sessions without one).
    pub other_cwd: Option<String>,
    selected_id: Option<String>,
}

impl ResolvedSession {
    /// A direct path selects the file itself. An ID or prefix selects the
    /// full ID observed during discovery, not another match for that prefix.
    ///
    /// # Errors
    /// Returns a selection error when the actual header disagrees with discovery.
    pub fn verify_id(&self, id: &str) -> Result<(), HostError> {
        if self
            .selected_id
            .as_deref()
            .is_some_and(|selected| selected != id)
        {
            return Err(HostError::SessionSelection(
                "Session ID does not match the selected session".to_owned(),
            ));
        }
        Ok(())
    }
}

/// `<path|id>` resolution shared by session opening and deletion: a path
/// when it looks like one, else exact id, id prefix among this cwd's
/// sessions, then exact id or prefix among all sessions.
///
/// # Errors
/// Returns upstream's operator-facing no-match text.
pub fn resolve_session_arg(
    store: &SessionStore,
    cwd: &str,
    session_dir: Option<&Path>,
    session_arg: &str,
) -> Result<ResolvedSession, String> {
    if looks_like_path(session_arg) {
        return Ok(ResolvedSession {
            path: ovo_config::paths::resolve(session_arg, Path::new(cwd), &home_dir()),
            other_cwd: None,
            selected_id: None,
        });
    }
    if let Some(path) = store.find_by_id(cwd, session_arg, session_dir) {
        return Ok(ResolvedSession {
            path,
            other_cwd: None,
            selected_id: Some(session_arg.to_owned()),
        });
    }
    let prefix_match = store
        .list(cwd, session_dir, None)
        .unwrap_or_default()
        .into_iter()
        .find(|entry| entry.id.starts_with(session_arg));
    if let Some(entry) = prefix_match {
        return Ok(ResolvedSession {
            path: entry.path,
            other_cwd: None,
            selected_id: Some(entry.id),
        });
    }
    let all = store.list_all(session_dir, None).unwrap_or_default();
    if let Some(entry) = all
        .iter()
        .find(|entry| entry.id == session_arg)
        .or_else(|| all.iter().find(|entry| entry.id.starts_with(session_arg)))
    {
        return Ok(ResolvedSession {
            path: entry.path.clone(),
            other_cwd: Some(entry.cwd.clone()),
            selected_id: Some(entry.id.clone()),
        });
    }
    Err(format!("No session found matching '{session_arg}'"))
}

fn open_session_arg(
    store: &SessionStore,
    cwd: &str,
    session_dir: Option<&Path>,
    session_arg: &str,
) -> Result<SessionManager, HostError> {
    let resolved = resolve_session_arg(store, cwd, session_dir, session_arg)
        .map_err(HostError::SessionSelection)?;
    if let Some(other_cwd) = resolved.other_cwd {
        return Err(HostError::SessionSelection(format!(
            "Session found in different project: {other_cwd}. Forking a session into this directory is not available in ovo yet."
        )));
    }
    let mut options = OpenOptions::default();
    options.session_dir = session_dir.map(Path::to_path_buf);
    let manager = store.open(&resolved.path, options)?;
    resolved.verify_id(manager.session().session_id())?;
    Ok(manager)
}

pub(crate) fn select_session(
    options: &SessionOptions,
    store: &SessionStore,
    cwd: &str,
    session_dir: Option<&Path>,
    sources: &Arc<dyn ovo_session::Sources>,
) -> Result<(SessionManager, Vec<Diagnostic>), HostError> {
    if let Some(id) = &options.session_id
        && !ovo_session::is_valid_session_id(id)
    {
        return Err(HostError::SessionCreate(
            ovo_session::CreateError::InvalidSessionId,
        ));
    }
    let mut diagnostics = Vec::new();
    let manager = match &options.mode {
        SessionMode::InMemory => {
            let mut new_options = ovo_session::NewSessionOptions::default();
            new_options.id.clone_from(&options.session_id);
            let session = ovo_session::Session::new(cwd, new_options, Arc::clone(sources))?;
            SessionManager::in_memory(session)
        }
        SessionMode::Fork(session_arg) => {
            if let Some(target_id) = &options.session_id
                && store.find_by_id(cwd, target_id, session_dir).is_some()
            {
                return Err(HostError::SessionSelection(format!(
                    "Session already exists with id '{target_id}'"
                )));
            }
            let resolved = resolve_session_arg(store, cwd, session_dir, session_arg)
                .map_err(HostError::SessionSelection)?;
            let mut fork_options = ForkOptions::default();
            fork_options.session_dir = session_dir.map(Path::to_path_buf);
            fork_options.id.clone_from(&options.session_id);
            store.fork_from(&resolved.path, cwd, fork_options)?
        }
        SessionMode::Open(session_arg) => open_session_arg(store, cwd, session_dir, session_arg)?,
        SessionMode::Continue => store.continue_recent(cwd, session_dir)?,
        SessionMode::ExactId(id) => {
            if !ovo_session::is_valid_session_id(id) {
                return Err(HostError::SessionCreate(
                    ovo_session::CreateError::InvalidSessionId,
                ));
            }
            if let Some(path) = store.find_by_id(cwd, id, session_dir) {
                let mut open_options = OpenOptions::default();
                open_options.session_dir = session_dir.map(Path::to_path_buf);
                let manager = store.open(&path, open_options)?;
                if manager.session().session_id() != id {
                    return Err(HostError::SessionSelection(
                        "Session ID does not match the selected session".to_owned(),
                    ));
                }
                manager
            } else {
                diagnostics.push(Diagnostic::warning(format!(
                    "No project session found with id '{id}'; creating a new session with that id."
                )));
                let mut create_options = CreateOptions::default();
                create_options.session_dir = session_dir.map(Path::to_path_buf);
                create_options.id = Some(id.clone());
                store.create(cwd, create_options)?
            }
        }
        SessionMode::Create => {
            let mut create_options = CreateOptions::default();
            create_options.session_dir = session_dir.map(Path::to_path_buf);
            create_options.id.clone_from(&options.session_id);
            store.create(cwd, create_options)?
        }
    };
    Ok((manager, diagnostics))
}
