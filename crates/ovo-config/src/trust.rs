// Ported from earendil-works/pi packages/coding-agent/src/core/project-trust.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/trust-manager.ts (MIT).
//! Blocking project-trust storage and decision resolution.

use std::path::{Path, PathBuf};

use ovo_ai::json::{from_str, to_string_pretty};
use serde_json::{Map, Value};

use crate::dir::{AgentDir, project_config_dir};
use crate::paths;
use crate::settings::DefaultProjectTrust;
use crate::storage::{
    Create, DirMode, FileLock, LockError, ensure_dir, read_text, settings_lock_options,
    write_atomic,
};

const TRUST_REQUIRING_PROJECT_CONFIG_RESOURCES: &[&str] = &[
    "settings.json",
    "mcp.json",
    "extensions",
    "skills",
    "prompts",
    "themes",
    "SYSTEM.md",
    "APPEND_SYSTEM.md",
];

/// One stored trust decision.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TrustEntry {
    /// The stored key that matched.
    pub path: PathBuf,
    /// The stored decision.
    pub decision: bool,
}

/// One trust update to save.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TrustUpdate {
    /// The path receiving the update.
    pub path: PathBuf,
    /// `Some` saves a decision; `None` removes matching entries.
    pub decision: Option<bool>,
}

impl TrustUpdate {
    /// Creates one update.
    #[must_use]
    pub const fn new(path: PathBuf, decision: Option<bool>) -> Self {
        Self { path, decision }
    }
}

/// One prompt choice for project trust.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TrustOption {
    /// The upstream label.
    pub label: String,
    /// Whether choosing this option trusts the project.
    pub trusted: bool,
    /// Updates to save when chosen; empty for session-only choices.
    pub updates: Vec<TrustUpdate>,
    /// The path whose decision is persisted, when one is saved.
    pub saved_path: Option<PathBuf>,
}

/// Project-trust resolution input.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TrustInput {
    /// The project working directory, already resolved by the caller.
    pub cwd: PathBuf,
    /// The user home directory.
    pub home: PathBuf,
    /// An explicit command-line trust override.
    pub trust_override: Option<bool>,
    /// The configured default policy.
    pub default_project_trust: DefaultProjectTrust,
}

impl TrustInput {
    /// Creates input for `cwd` and `home` with no override and upstream's ask default.
    #[must_use]
    pub const fn new(cwd: PathBuf, home: PathBuf) -> Self {
        Self {
            cwd,
            home,
            trust_override: None,
            default_project_trust: DefaultProjectTrust::Ask,
        }
    }
}

/// The result of project-trust resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TrustOutcome {
    /// A decision is available without prompting.
    Decided(bool),
    /// The caller must ask. Show [`project_trust_options`] with session-only
    /// choices included and save the chosen updates with [`TrustStore::set_many`].
    /// Without a UI, upstream treats this state as untrusted.
    Ask,
}

fn json_string(text: &str) -> String {
    ovo_ai::json::to_string(&Value::String(text.to_owned())).unwrap_or_else(|_| text.to_owned())
}

/// A trust store failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TrustError {
    /// JSON parsing failed.
    #[error("Failed to read trust store {}: {source}", path.display())]
    Read {
        /// The trust file.
        path: PathBuf,
        /// Parse error.
        #[source]
        source: ovo_ai::json::JsonError,
    },
    /// The document is not an object.
    #[error("Invalid trust store {}: expected an object", path.display())]
    NotAnObject {
        /// The trust file.
        path: PathBuf,
    },
    /// One value is not true, false, or null.
    #[error(
        "Invalid trust store {}: value for {quoted_key} must be true, false, or null",
        path.display()
    )]
    InvalidValue {
        /// The trust file.
        path: PathBuf,
        /// The offending key, JSON-quoted.
        quoted_key: String,
    },
    /// Locking failed.
    #[error("failed to lock trust store {}: {source}", path.display())]
    Lock {
        /// The trust file.
        path: PathBuf,
        /// Lock error.
        #[source]
        source: LockError,
    },
    /// File I/O failed.
    #[error("failed to access trust store {}: {source}", path.display())]
    Io {
        /// The trust file.
        path: PathBuf,
        /// I/O error.
        #[source]
        source: std::io::Error,
    },
}

fn normalize_cwd(cwd: &Path) -> PathBuf {
    paths::canonicalize(&paths::lexical(cwd))
}

fn find_keys<'a>(data: &'a Map<String, Value>, path: &Path) -> Vec<&'a str> {
    data.keys()
        .filter(|key| paths::paths_equal(Path::new(key), path))
        .map(String::as_str)
        .collect()
}

pub(crate) fn nearest_entry_lexical(data: &Map<String, Value>, cwd: &Path) -> Option<TrustEntry> {
    let mut current = paths::lexical(cwd);
    loop {
        for key in find_keys(data, &current) {
            if let Some(Value::Bool(decision)) = data.get(key) {
                return Some(TrustEntry {
                    path: PathBuf::from(key),
                    decision: *decision,
                });
            }
        }
        if !current.pop() {
            return None;
        }
    }
}

fn nearest_entry(data: &Map<String, Value>, cwd: &Path) -> Option<TrustEntry> {
    nearest_entry_lexical(data, &normalize_cwd(cwd))
}

pub(crate) fn parse_document(path: &Path, text: &str) -> Result<Map<String, Value>, TrustError> {
    let parsed = from_str::<Value>(text).map_err(|source| TrustError::Read {
        path: path.to_path_buf(),
        source,
    })?;
    let Value::Object(object) = parsed else {
        return Err(TrustError::NotAnObject {
            path: path.to_path_buf(),
        });
    };
    for (key, value) in &object {
        if !matches!(value, Value::Bool(_) | Value::Null) {
            return Err(TrustError::InvalidValue {
                path: path.to_path_buf(),
                quoted_key: json_string(key),
            });
        }
    }
    Ok(object)
}

fn read_document(path: &Path) -> Result<Map<String, Value>, TrustError> {
    let Some(text) = read_text(path).map_err(|source| TrustError::Io {
        path: path.to_path_buf(),
        source,
    })?
    else {
        return Ok(Map::new());
    };
    parse_document(path, &text)
}

pub(crate) fn serialize_document(
    data: &Map<String, Value>,
) -> Result<String, ovo_ai::json::JsonError> {
    let mut keys = data.keys().cloned().collect::<Vec<_>>();
    keys.sort_by(|left, right| left.encode_utf16().cmp(right.encode_utf16()));
    let mut sorted = Map::new();
    for key in keys {
        if let Some(value) = data.get(&key)
            && matches!(value, Value::Bool(_) | Value::Null)
        {
            sorted.insert(key, value.clone());
        }
    }
    let mut text = to_string_pretty(&Value::Object(sorted))?;
    text.push('\n');
    Ok(text)
}

fn write_document(
    path: &Path,
    data: &Map<String, Value>,
    lock: &FileLock,
) -> Result<(), TrustError> {
    let text = serialize_document(data).map_err(|error| TrustError::Io {
        path: path.to_path_buf(),
        source: std::io::Error::new(std::io::ErrorKind::InvalidData, error),
    })?;
    lock.verify().map_err(|source| TrustError::Lock {
        path: path.to_path_buf(),
        source,
    })?;
    write_atomic(path, &text, Create::Default).map_err(|source| TrustError::Io {
        path: path.to_path_buf(),
        source,
    })
}

pub(crate) fn apply_update_lexical(
    data: &mut Map<String, Value>,
    path: &Path,
    decision: Option<bool>,
) {
    let key = paths::lexical(path);
    let existing = find_keys(data, &key)
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    for existing_key in existing {
        data.shift_remove(&existing_key);
    }
    if let Some(decision) = decision {
        data.insert(key.to_string_lossy().into_owned(), Value::Bool(decision));
    }
}

fn apply_update(data: &mut Map<String, Value>, update: &TrustUpdate) {
    let key = normalize_cwd(&update.path);
    apply_update_lexical(data, &key, update.decision);
}

/// Blocking `trust.json` store.
pub struct TrustStore {
    agent: PathBuf,
    path: PathBuf,
}

impl std::fmt::Debug for TrustStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrustStore")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl TrustStore {
    /// Creates the store for an agent directory.
    #[must_use]
    pub fn new(agent_dir: &AgentDir) -> Self {
        Self {
            agent: agent_dir.path().to_path_buf(),
            path: agent_dir.trust_path(),
        }
    }

    fn io(&self, source: std::io::Error) -> TrustError {
        TrustError::Io {
            path: self.path.clone(),
            source,
        }
    }

    fn locked<T>(
        &self,
        f: impl FnOnce(&FileLock) -> Result<T, TrustError>,
    ) -> Result<T, TrustError> {
        ensure_dir(&self.agent, DirMode::Default).map_err(|source| self.io(source))?;
        let lock = FileLock::acquire(&self.path, &settings_lock_options()).map_err(|source| {
            TrustError::Lock {
                path: self.path.clone(),
                source,
            }
        })?;
        let result = f(&lock);
        drop(lock);
        result
    }

    /// Returns the nearest stored decision for `cwd`, if any.
    ///
    /// `cwd` must already be the caller's working directory; relative paths
    /// are compared lexically rather than resolved against process state.
    ///
    /// # Errors
    ///
    /// Returns lock, I/O, or malformed store errors.
    pub fn get(&self, cwd: &Path) -> Result<Option<bool>, TrustError> {
        Ok(self.entry(cwd)?.map(|entry| entry.decision))
    }

    /// Returns the nearest stored entry for `cwd`, walking to the filesystem root.
    ///
    /// # Errors
    ///
    /// Returns lock, I/O, or malformed store errors.
    pub fn entry(&self, cwd: &Path) -> Result<Option<TrustEntry>, TrustError> {
        self.locked(|_| {
            let data = read_document(&self.path)?;
            Ok(nearest_entry(&data, cwd))
        })
    }

    /// Saves or removes one decision.
    ///
    /// # Errors
    ///
    /// Returns lock, I/O, or malformed store errors.
    pub fn set(&self, cwd: &Path, decision: Option<bool>) -> Result<(), TrustError> {
        self.set_many(&[TrustUpdate {
            path: cwd.to_path_buf(),
            decision,
        }])
    }

    /// Saves several decisions under one lock.
    ///
    /// # Errors
    ///
    /// Returns lock, I/O, or malformed store errors.
    pub fn set_many(&self, updates: &[TrustUpdate]) -> Result<(), TrustError> {
        self.locked(|lock| {
            let mut data = read_document(&self.path)?;
            for update in updates {
                apply_update(&mut data, update);
            }
            write_document(&self.path, &data, lock)
        })
    }

    /// Saves `decision` for `cwd` only if no ancestor or exact decision exists yet.
    /// Returns `Ok(true)` when saved, `Ok(false)` when an existing decision was kept.
    ///
    /// # Errors
    ///
    /// Returns lock, I/O, or malformed store errors.
    pub fn set_if_undecided(&self, cwd: &Path, decision: bool) -> Result<bool, TrustError> {
        self.locked(|lock| {
            let mut data = read_document(&self.path)?;
            if nearest_entry(&data, cwd).is_some() {
                return Ok(false);
            }
            apply_update(
                &mut data,
                &TrustUpdate {
                    path: cwd.to_path_buf(),
                    decision: Some(decision),
                },
            );
            write_document(&self.path, &data, lock)?;
            Ok(true)
        })
    }
}

/// Whether `cwd` has project-local resources that require a trust decision.
#[must_use]
pub fn has_trust_requiring_project_resources(cwd: &Path, home: &Path) -> bool {
    let current = normalize_cwd(cwd);
    let home = normalize_cwd(home);
    let user_agents_skills = home.join(".agents").join("skills");
    let config = project_config_dir(&current);
    if TRUST_REQUIRING_PROJECT_CONFIG_RESOURCES
        .iter()
        .any(|entry| config.join(entry).exists())
    {
        return true;
    }
    let mut cursor = current;
    loop {
        let agents_skills = cursor.join(".agents").join("skills");
        if !paths::paths_equal(&agents_skills, &user_agents_skills) && agents_skills.exists() {
            return true;
        }
        if !cursor.pop() {
            return false;
        }
    }
}

fn parent_of_normalized(normalized: &Path) -> Option<PathBuf> {
    let mut parent = normalized.to_path_buf();
    parent.pop().then_some(parent)
}

/// The parent path offered by the trust prompt, except at the filesystem root.
#[must_use]
pub fn project_trust_parent(cwd: &Path) -> Option<PathBuf> {
    parent_of_normalized(&normalize_cwd(cwd))
}

/// The upstream trust prompt choices in display order.
#[must_use]
pub fn project_trust_options(cwd: &Path, include_session_only: bool) -> Vec<TrustOption> {
    let trust_path = normalize_cwd(cwd);
    let update = |path: &Path, decision| TrustUpdate {
        path: path.to_path_buf(),
        decision,
    };
    let mut options = vec![TrustOption {
        label: String::from("Trust"),
        trusted: true,
        updates: vec![update(&trust_path, Some(true))],
        saved_path: Some(trust_path.clone()),
    }];
    if let Some(parent) = parent_of_normalized(&trust_path) {
        options.push(TrustOption {
            label: format!("Trust parent folder ({})", parent.display()),
            trusted: true,
            updates: vec![update(&parent, Some(true)), update(&trust_path, None)],
            saved_path: Some(parent),
        });
    }
    if include_session_only {
        options.push(TrustOption {
            label: String::from("Trust (this session only)"),
            trusted: true,
            updates: Vec::new(),
            saved_path: None,
        });
    }
    options.push(TrustOption {
        label: String::from("Do not trust"),
        trusted: false,
        updates: vec![update(&trust_path, Some(false))],
        saved_path: Some(trust_path),
    });
    if include_session_only {
        options.push(TrustOption {
            label: String::from("Do not trust (this session only)"),
            trusted: false,
            updates: Vec::new(),
            saved_path: None,
        });
    }
    options
}

/// The exact project-trust prompt text.
#[must_use]
pub fn project_trust_prompt(cwd: &Path) -> String {
    format!(
        "Trust project folder?\n{}\n\nThis allows ovo to load .ovo settings and resources, install missing project packages, and execute project extensions.",
        cwd.display()
    )
}

/// Resolves project trust without extension hooks or UI.
///
/// # Errors
///
/// Returns lock, I/O, or malformed store errors from the trust store.
pub fn resolve_project_trust(
    input: &TrustInput,
    store: &TrustStore,
) -> Result<TrustOutcome, TrustError> {
    if let Some(trusted) = input.trust_override {
        return Ok(TrustOutcome::Decided(trusted));
    }
    if !has_trust_requiring_project_resources(&input.cwd, &input.home) {
        return Ok(TrustOutcome::Decided(
            store.get(&input.cwd)?.unwrap_or(true),
        ));
    }
    if let Some(decision) = store.get(&input.cwd)? {
        return Ok(TrustOutcome::Decided(decision));
    }
    match input.default_project_trust {
        DefaultProjectTrust::Always => Ok(TrustOutcome::Decided(true)),
        DefaultProjectTrust::Never => Ok(TrustOutcome::Decided(false)),
        _ => Ok(TrustOutcome::Ask),
    }
}

#[cfg(test)]
#[allow(clippy::panic, reason = "test assertions fail by panicking")]
#[allow(clippy::unwrap_used, reason = "tests unwrap fixture setup")]
mod tests {
    use std::fs;

    use super::*;

    fn fixture() -> (tempfile::TempDir, AgentDir) {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        fs::create_dir_all(&home).unwrap();
        let agent = AgentDir::resolve(None, &home);
        (temp, agent)
    }

    #[test]
    fn case_insensitive_filesystem_keeps_the_input_key_spelling() {
        let (temp, agent) = fixture();
        let upper = temp.path().join("Proj");
        fs::create_dir_all(&upper).unwrap();
        let lower = temp.path().join("proj");
        if !lower.exists() {
            return;
        }
        let store = TrustStore::new(&agent);
        store.set(&lower, Some(true)).unwrap();
        let text = fs::read_to_string(agent.trust_path()).unwrap();
        assert!(text.contains("proj"), "{text}");
        assert!(!text.contains("Proj"), "{text}");
    }

    #[test]
    fn symlinked_cwd_uses_the_canonical_key() {
        let (temp, agent) = fixture();
        let real = temp.path().join("real").join("project");
        fs::create_dir_all(&real).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("real/project", temp.path().join("link")).unwrap();
        #[cfg(not(unix))]
        return;
        let store = TrustStore::new(&agent);
        store.set(&temp.path().join("link"), Some(true)).unwrap();
        assert_eq!(store.get(&real).unwrap(), Some(true));
        let entry = store.entry(&temp.path().join("link")).unwrap().unwrap();
        assert_eq!(entry.path, paths::canonicalize(&real));
    }

    #[cfg(windows)]
    #[test]
    fn windows_comparison_key_folds_case() {
        assert!(paths::paths_equal(Path::new("C:/X"), Path::new("c:/x")));
        assert_eq!(
            paths::comparison_key(Path::new("C:/X")),
            paths::comparison_key(Path::new("c:/x"))
        );
    }

    #[test]
    fn held_lock_fails_fixed_retries_then_release_succeeds() {
        let (_temp, agent) = fixture();
        fs::create_dir_all(agent.path()).unwrap();
        let store = TrustStore::new(&agent);
        let guard = FileLock::acquire(&agent.trust_path(), &settings_lock_options()).unwrap();
        let cwd = PathBuf::from("/tmp/project");
        let error = store.set(&cwd, Some(true)).unwrap_err();
        assert!(
            matches!(
                error,
                TrustError::Lock {
                    source: LockError::Held { .. },
                    ..
                }
            ),
            "{error}"
        );
        drop(guard);
        store.set(&cwd, Some(true)).unwrap();
        assert_eq!(store.get(&cwd).unwrap(), Some(true));
    }

    #[test]
    fn set_if_undecided_writes_once_and_preserves_existing() {
        let (_temp, agent) = fixture();
        let store = TrustStore::new(&agent);
        let cwd = PathBuf::from("/tmp/project-once");
        assert!(store.set_if_undecided(&cwd, false).unwrap());
        assert_eq!(store.get(&cwd).unwrap(), Some(false));
        assert!(!store.set_if_undecided(&cwd, true).unwrap());
        assert_eq!(store.get(&cwd).unwrap(), Some(false));
    }
}
