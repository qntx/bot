// Ported from earendil-works/pi packages/coding-agent/src/core/session-cwd.ts (MIT).
//! `core/session-cwd.ts`: the missing-session-cwd check.

use std::path::PathBuf;

use crate::SessionManager;

/// A persisted session whose stored working directory does not exist
/// (`MissingSessionCwdError`).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "Stored session working directory does not exist: {session_cwd}\nSession file: {}\nCurrent working directory: {fallback_cwd}",
    session_file.display()
)]
#[non_exhaustive]
pub struct MissingSessionCwd {
    /// The session file holding the missing cwd.
    pub session_file: PathBuf,
    /// The stored working directory.
    pub session_cwd: String,
    /// The cwd the caller would fall back to.
    pub fallback_cwd: String,
}

/// `assertSessionCwdExists`: only a persisted session with a non-empty
/// stored cwd that does not exist fails.
///
/// # Errors
/// Returns [`MissingSessionCwd`] for a persisted session whose stored
/// working directory is gone.
pub fn assert_session_cwd_exists(
    manager: &SessionManager,
    fallback_cwd: &str,
) -> Result<(), MissingSessionCwd> {
    let Some(session_file) = manager.session_file() else {
        return Ok(());
    };
    let session_cwd = manager.session().cwd();
    if session_cwd.is_empty() || std::path::Path::new(session_cwd).exists() {
        return Ok(());
    }
    Err(MissingSessionCwd {
        session_file: session_file.to_path_buf(),
        session_cwd: session_cwd.to_owned(),
        fallback_cwd: fallback_cwd.to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::{CreateOptions, SessionStore, SystemSources};

    #[test]
    fn missing_cwd_error_display_matches_upstream() {
        let temp = tempfile::tempdir().expect("tempdir");
        let sources: Arc<dyn crate::Sources> = Arc::new(SystemSources);
        let store = SessionStore::new(temp.path().join("agent"), sources);
        let gone = temp.path().join("gone");
        std::fs::create_dir(&gone).expect("gone dir");
        let manager = store
            .create(&gone.to_string_lossy(), CreateOptions::default())
            .expect("session");
        std::fs::remove_dir(&gone).expect("remove gone");
        // The file is not written until the session holds a message; write
        // one through the manager so the check sees a persisted session.
        let mut manager = manager;
        manager
            .append(crate::NewEntry::Message(ovo_agent::AgentMessage::User(
                ovo_ai::types::message::UserMessage {
                    content: ovo_ai::types::content::TextOrBlocksWithImages::Text("hi".to_owned()),
                    timestamp: 0,
                },
            )))
            .expect("append");
        let error = super::assert_session_cwd_exists(&manager, "/fallback").expect_err("missing");
        let message = error.to_string();
        assert!(
            message.starts_with("Stored session working directory does not exist: "),
            "{message}"
        );
        assert!(message.contains("\nSession file: "), "{message}");
        assert!(
            message.ends_with("\nCurrent working directory: /fallback"),
            "{message}"
        );

        // An in-memory session never fails, and neither does an existing cwd.
        let memory = crate::SessionManager::in_memory(
            crate::Session::new(
                &gone.to_string_lossy(),
                crate::NewSessionOptions::default(),
                Arc::new(SystemSources),
            )
            .expect("memory session"),
        );
        assert!(super::assert_session_cwd_exists(&memory, "/fallback").is_ok());
        let existing = store
            .create(&temp.path().to_string_lossy(), CreateOptions::default())
            .expect("existing");
        assert!(super::assert_session_cwd_exists(&existing, "/fallback").is_ok());
    }
}
