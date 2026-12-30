// Ported from earendil-works/pi packages/coding-agent/src/core/sdk.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/main.ts (MIT).
//! Session path/id resolution and initial session selection.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ovo_session::{CreateOptions, OpenOptions, SessionManager, SessionStore};

use crate::{HostError, SessionMode, SessionOptions, home_dir};

#[expect(
    clippy::case_sensitive_file_extension_comparisons,
    reason = "upstream resolveSessionPath compares the literal lowercase suffix"
)]
fn looks_like_path(arg: &str) -> bool {
    arg.contains('/') || arg.contains('\\') || arg.ends_with(".jsonl")
}

/// A resolved session argument: the session file and whether it belongs
/// to the current working directory's project.
#[derive(Debug)]
#[non_exhaustive]
pub struct ResolvedSession {
    /// The session file path.
    pub path: PathBuf,
    /// False when the session was only found among another project's
    /// sessions.
    pub in_project: bool,
    /// The other project's cwd when `in_project` is false.
    pub other_cwd: Option<String>,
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
            in_project: true,
            other_cwd: None,
        });
    }
    if let Some(path) = store.find_by_id(cwd, session_arg, session_dir) {
        return Ok(ResolvedSession {
            path,
            in_project: true,
            other_cwd: None,
        });
    }
    let prefix_match = store
        .list(cwd, session_dir, None)
        .unwrap_or_default()
        .into_iter()
        .find(|entry| entry.id.starts_with(session_arg))
        .map(|entry| entry.path);
    if let Some(path) = prefix_match {
        return Ok(ResolvedSession {
            path,
            in_project: true,
            other_cwd: None,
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
            in_project: false,
            other_cwd: Some(entry.cwd.clone()),
        });
    }
    Err(format!("No session found matching '{session_arg}'"))
}

pub(crate) struct SelectedSession {
    pub(crate) manager: SessionManager,
}

fn open_session_arg(
    store: &SessionStore,
    cwd: &str,
    session_dir: Option<&Path>,
    session_arg: &str,
) -> Result<SelectedSession, HostError> {
    let resolved = resolve_session_arg(store, cwd, session_dir, session_arg)
        .map_err(HostError::SessionSelection)?;
    if !resolved.in_project {
        return Err(HostError::SessionSelection(format!(
            "Session found in different project: {}. Forking a session into this directory is not available in ovo yet.",
            resolved.other_cwd.unwrap_or_default()
        )));
    }
    let mut options = OpenOptions::default();
    options.session_dir = session_dir.map(Path::to_path_buf);
    let manager = store.open(&resolved.path, options)?;
    Ok(SelectedSession { manager })
}

pub(crate) fn select_session(
    options: &SessionOptions,
    store: &SessionStore,
    cwd: &str,
    session_dir: Option<&Path>,
    sources: &Arc<dyn ovo_session::Sources>,
) -> Result<SelectedSession, HostError> {
    if matches!(options.mode, SessionMode::InMemory) {
        let session = ovo_session::Session::new(
            cwd,
            ovo_session::NewSessionOptions::default(),
            Arc::clone(sources),
        )?;
        return Ok(SelectedSession {
            manager: SessionManager::in_memory(session),
        });
    }
    if let SessionMode::Open(session_arg) = &options.mode {
        return open_session_arg(store, cwd, session_dir, session_arg);
    }
    if matches!(options.mode, SessionMode::Continue) {
        let manager = store.continue_recent(cwd, session_dir)?;
        return Ok(SelectedSession { manager });
    }
    let manager = store.create(cwd, {
        let mut create_options = CreateOptions::default();
        create_options.session_dir = session_dir.map(Path::to_path_buf);
        create_options
    })?;
    Ok(SelectedSession { manager })
}
