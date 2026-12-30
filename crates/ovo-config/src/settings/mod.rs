// Ported from earendil-works/pi packages/coding-agent/src/core/settings-manager.ts (MIT).
//! Settings manager and persistence state machine.
//!
//! Values whose JSON type does not match the typed accessor are treated as
//! absent (upstream returns the raw value). Legacy keys are reported but never
//! migrated or interpreted.

pub(crate) mod accessors;
mod accessors_ui;
mod document;
mod types;

use std::path::{Path, PathBuf};

use document::deep_merge;
pub(crate) use document::persist_merge;
pub use document::{
    SettingsError, SettingsErrorKind, SettingsScope, SettingsValueError, SettingsWriteError,
};
use ovo_ai::json::{from_str, to_string_pretty_exact};
use serde_json::{Map, Value};
pub use types::*;

use crate::dir::{AgentDir, CONFIG_DIR_NAME};
use crate::storage::{
    Create, DirMode, FileLock, ensure_dir, read_text_strict, settings_lock_options, write_atomic,
};

/// Tools enabled at startup when `defaultTools` does not change them.
pub const DEFAULT_TOOL_NAMES: &[&str] = &["read", "bash", "edit", "write"];

/// JSON number to `u64` for millisecond timeouts and counts.
///
/// Settings values are `f64` because JSON numbers are `f64` upstream.
/// Rust's float-to-int cast truncates toward zero and saturates: negative
/// and NaN become `0` — matching `setTimeout`'s negative clamping — and
/// out-of-range magnitudes pin at `u64::MAX`. The cast lives here alone
/// so call sites never re-derive the rule.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the documented conversion rule is exactly the saturating cast semantics"
)]
#[must_use]
pub const fn json_number_as_u64(value: f64) -> u64 {
    value as u64
}

/// JSON number to `u32` for retry counts; same rule as
/// [`json_number_as_u64`], saturating at `u32::MAX`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the documented conversion rule is exactly the saturating cast semantics"
)]
#[must_use]
pub const fn json_number_as_u32(value: f64) -> u32 {
    value as u32
}

/// Whether a tool selection entry is a `+name` or `-name` modifier.
#[must_use]
pub fn is_tool_modifier(entry: &str) -> bool {
    entry.starts_with('+') || entry.starts_with('-')
}

/// Validates a tool list from `--tools` or the SDK `tools` option.
#[must_use]
pub fn tool_list_error(entries: &[String]) -> Option<String> {
    let modifiers = entries
        .iter()
        .filter(|entry| is_tool_modifier(entry))
        .count();
    if modifiers == 0 {
        return None;
    }
    if modifiers < entries.len() {
        return Some("tool names cannot be mixed with +name or -name entries".to_owned());
    }
    entries
        .iter()
        .find(|entry| entry.contains('*'))
        .map(|pattern| {
            format!("+name and -name entries take exact tool names, not patterns: {pattern}")
        })
}

/// Applies ordered `+name` and `-name` entries to `base`.
#[must_use]
pub fn apply_tool_modifiers(base: &[String], entries: &[String]) -> Vec<String> {
    let mut tools = base.to_vec();
    for entry in entries {
        if !is_tool_modifier(entry) {
            continue;
        }
        let name = &entry[1..];
        let index = tools.iter().position(|tool| tool == name);
        if entry.starts_with('+') && index.is_none() && !name.is_empty() {
            tools.push(name.to_owned());
        } else if let Some(index) = index.filter(|_| entry.starts_with('-')) {
            tools.remove(index);
        }
    }
    tools
}

#[derive(Debug)]
enum Backend {
    Files {
        global: PathBuf,
        project: PathBuf,
    },
    Memory {
        global: Map<String, Value>,
        project: Map<String, Value>,
    },
}

/// Settings manager holding global, project, and effective documents.
/// A failed save leaves its edit live, but later saves persist only their own keys.
///
/// A JSON value of the wrong type is treated as absent by typed accessors,
/// matching the documented `settings-ill-typed` behavior. Legacy settings
/// forms are reported through [`SettingsManager::drain_errors`] and are never
/// migrated or interpreted.
#[derive(Debug)]
#[non_exhaustive]
pub struct SettingsManager {
    backend: Backend,
    global: Map<String, Value>,
    project: Map<String, Value>,
    effective: Map<String, Value>,
    trusted: bool,
    global_load_error: bool,
    project_load_error: bool,
    errors: Vec<SettingsError>,
}

struct LoadOutcome {
    document: Map<String, Value>,
    failed: bool,
    errors: Vec<SettingsError>,
}

impl SettingsManager {
    /// Loads settings from `<agentDir>/settings.json` and
    /// `<cwd>/.ovo/settings.json`.
    #[must_use]
    pub fn load(agent_dir: &AgentDir, cwd: &Path, trusted: bool) -> Self {
        let global = agent_dir.settings_path();
        let project = crate::paths::lexical(cwd)
            .join(CONFIG_DIR_NAME)
            .join("settings.json");
        let backend = Backend::Files {
            global: global.clone(),
            project: project.clone(),
        };
        let global_load = load_scope(&backend, SettingsScope::Global, Some(&global), true);
        let project_load = load_scope(&backend, SettingsScope::Project, Some(&project), trusted);
        Self::new(backend, global_load, project_load, trusted)
    }

    /// Creates an in-memory manager that keeps decoded values across edits
    /// and reloads without passing them through a file encoding.
    #[must_use]
    pub fn in_memory(settings: Map<String, Value>) -> Self {
        let backend = Backend::Memory {
            global: settings,
            project: Map::new(),
        };
        let global_load = load_scope(&backend, SettingsScope::Global, None, true);
        let project_load = load_scope(&backend, SettingsScope::Project, None, true);
        Self::new(backend, global_load, project_load, true)
    }

    fn new(
        backend: Backend,
        global_load: LoadOutcome,
        project_load: LoadOutcome,
        trusted: bool,
    ) -> Self {
        let effective = deep_merge(&global_load.document, &project_load.document);
        let mut errors = global_load.errors;
        errors.extend(project_load.errors);
        Self {
            backend,
            global: global_load.document,
            project: project_load.document,
            effective,
            trusted,
            global_load_error: global_load.failed,
            project_load_error: project_load.failed,
            errors,
        }
    }

    /// The effective settings document.
    #[must_use]
    pub const fn settings(&self) -> &Map<String, Value> {
        &self.effective
    }

    /// The global settings document.
    #[must_use]
    pub const fn global_settings(&self) -> &Map<String, Value> {
        &self.global
    }

    /// The project settings document.
    #[must_use]
    pub const fn project_settings(&self) -> &Map<String, Value> {
        &self.project
    }

    /// Whether project settings are trusted.
    #[must_use]
    pub const fn is_project_trusted(&self) -> bool {
        self.trusted
    }

    /// Changes project trust and reloads or drops the project document.
    pub fn set_project_trusted(&mut self, trusted: bool) {
        if self.trusted == trusted {
            return;
        }
        self.trusted = trusted;
        if !trusted {
            self.project = Map::new();
            self.project_load_error = false;
            self.recompute();
            return;
        }
        let path = self.path(SettingsScope::Project);
        let loaded = load_scope(&self.backend, SettingsScope::Project, path.as_deref(), true);
        self.project = loaded.document;
        self.project_load_error = loaded.failed;
        self.errors.extend(loaded.errors);
        self.recompute();
    }

    /// Reloads both scopes. A scope that fails to load keeps its old document.
    pub fn reload(&mut self) {
        let global_path = self.path(SettingsScope::Global);
        let loaded = load_scope(
            &self.backend,
            SettingsScope::Global,
            global_path.as_deref(),
            true,
        );
        if loaded.failed {
            self.global_load_error = true;
        } else {
            self.global = loaded.document;
            self.global_load_error = false;
        }
        self.errors.extend(loaded.errors);
        let project_path = self.path(SettingsScope::Project);
        let project_load = load_scope(
            &self.backend,
            SettingsScope::Project,
            project_path.as_deref(),
            self.trusted,
        );
        if project_load.failed {
            self.project_load_error = true;
        } else {
            self.project = project_load.document;
            self.project_load_error = false;
        }
        self.errors.extend(project_load.errors);
        self.recompute();
    }

    /// Applies overrides on top of the current effective document.
    pub fn apply_overrides(&mut self, overrides: &Map<String, Value>) {
        self.effective = deep_merge(&self.effective, overrides);
    }

    /// Drains load and write diagnostics recorded since the last drain.
    pub fn drain_errors(&mut self) -> Vec<SettingsError> {
        std::mem::take(&mut self.errors)
    }

    fn path(&self, scope: SettingsScope) -> Option<PathBuf> {
        match (&self.backend, scope) {
            (Backend::Files { global, .. }, SettingsScope::Global) => Some(global.clone()),
            (Backend::Files { project, .. }, SettingsScope::Project) => Some(project.clone()),
            (Backend::Memory { .. }, _) => None,
        }
    }

    fn recompute(&mut self) {
        self.effective = deep_merge(&self.global, &self.project);
    }

    pub(crate) fn set_global_value(
        &mut self,
        key: &str,
        value: Option<Value>,
    ) -> Result<(), SettingsWriteError> {
        let removing = value.is_none();
        if let Some(value) = value {
            self.global.insert(key.to_owned(), value);
        } else {
            self.global.shift_remove(key);
        }
        let key = key.to_owned();
        self.save(SettingsScope::Global, move |current, snapshot| {
            if removing && !current.contains_key(&key) {
                return None;
            }
            let fields = [key];
            Some(persist_merge(current, snapshot, &fields, &[]))
        })
    }

    pub(crate) fn set_global_nested(
        &mut self,
        key: &str,
        nested: &str,
        value: Value,
    ) -> Result<(), SettingsWriteError> {
        if !matches!(self.global.get(key), Some(Value::Object(_))) {
            self.global
                .insert(key.to_owned(), Value::Object(Map::new()));
        }
        if let Some(Value::Object(object)) = self.global.get_mut(key) {
            object.insert(nested.to_owned(), value);
        }
        self.persist(
            SettingsScope::Global,
            &[key.to_owned()],
            &[(key.to_owned(), vec![nested.to_owned()])],
        )
    }

    pub(crate) fn set_project_value(
        &mut self,
        key: &str,
        value: Value,
    ) -> Result<(), SettingsWriteError> {
        if !self.trusted {
            return Err(SettingsWriteError::Untrusted);
        }
        self.project.insert(key.to_owned(), value);
        self.persist(SettingsScope::Project, &[key.to_owned()], &[])
    }

    fn persist(
        &mut self,
        scope: SettingsScope,
        fields: &[String],
        nested: &[(String, Vec<String>)],
    ) -> Result<(), SettingsWriteError> {
        self.save(scope, |current, snapshot| {
            Some(persist_merge(current, snapshot, fields, nested))
        })
    }

    fn save(
        &mut self,
        scope: SettingsScope,
        merge: impl FnOnce(&Map<String, Value>, &Map<String, Value>) -> Option<Map<String, Value>>,
    ) -> Result<(), SettingsWriteError> {
        self.recompute();
        let (snapshot, load_error) = match scope {
            SettingsScope::Global => (&self.global, self.global_load_error),
            SettingsScope::Project => (&self.project, self.project_load_error),
        };
        if load_error {
            return Err(SettingsWriteError::NotLoaded {
                scope,
                path: self.path(scope),
            });
        }
        match &mut self.backend {
            Backend::Memory { global, project } => {
                let slot = match scope {
                    SettingsScope::Global => global,
                    SettingsScope::Project => project,
                };
                if let Some(merged) = merge(slot, snapshot) {
                    *slot = merged;
                }
                Ok(())
            }
            Backend::Files { global, project } => {
                let path = match scope {
                    SettingsScope::Global => &*global,
                    SettingsScope::Project => &*project,
                };
                persist_file(path, |current| merge(current, snapshot))
            }
        }
    }
}

pub(crate) fn parse_object_text(text: &str) -> Result<Map<String, Value>, SettingsErrorKind> {
    let value = from_str::<Value>(text).map_err(SettingsErrorKind::Parse)?;
    match value {
        Value::Object(object) => Ok(object),
        _ => Err(SettingsErrorKind::NotAnObject),
    }
}

fn legacy_keys(document: &Map<String, Value>) -> Vec<String> {
    let mut keys = Vec::new();
    if document.contains_key("queueMode") && !document.contains_key("steeringMode") {
        keys.push("queueMode".to_owned());
    }
    if document.get("websockets").is_some_and(Value::is_boolean)
        && !document.contains_key("transport")
    {
        keys.push("websockets".to_owned());
    }
    if document
        .get("showCacheMissNotices")
        .is_some_and(Value::is_boolean)
    {
        keys.push("showCacheMissNotices".to_owned());
    }
    if matches!(document.get("skills"), Some(Value::Object(_))) {
        keys.push("skills".to_owned());
    }
    if let Some(Value::Object(retry)) = document.get("retry")
        && retry.get("maxDelayMs").is_some_and(Value::is_number)
    {
        keys.push("retry.maxDelayMs".to_owned());
    }
    keys
}

/// `SettingsManager.migrateSettings` (settings-manager.ts L399-L472).
///
/// All five migrations in upstream order, with JavaScript object key
/// order: assigning an existing key keeps its position, a new key is
/// appended, `delete` removes the key and keeps the others in order. The
/// settings manager itself never migrates; the caller is `ovo import-pi`,
/// which rewrites a legacy pi settings file once at import time.
pub fn migrate_legacy_settings(document: &mut Map<String, Value>) {
    // queueMode -> steeringMode
    if document.contains_key("queueMode")
        && !document.contains_key("steeringMode")
        && let Some(value) = document.shift_remove("queueMode")
    {
        document.insert("steeringMode".to_owned(), value);
    }

    // legacy websockets boolean -> transport enum
    if !document.contains_key("transport")
        && let Some(websockets) = document.get("websockets").and_then(Value::as_bool)
    {
        document.shift_remove("websockets");
        document.insert(
            "transport".to_owned(),
            Value::from(if websockets { "websocket" } else { "sse" }),
        );
    }

    // showCacheMissNotices -> notices.*; keys already set in notices win
    if let Some(shown) = document
        .get("showCacheMissNotices")
        .and_then(Value::as_bool)
    {
        let mut migrated = Map::new();
        for key in [
            "cacheMisses",
            "cacheWarming",
            "compactionCosts",
            "reasoningDrops",
        ] {
            migrated.insert(key.to_owned(), Value::from(shown));
        }
        // An existing notices object spreads over the defaults; upstream's
        // typeof check also accepts arrays, which spread as indexed keys.
        match document.get("notices") {
            Some(Value::Object(existing)) => {
                for (key, value) in existing {
                    insert_js(&mut migrated, key, value.clone());
                }
            }
            Some(Value::Array(items)) => {
                for (index, value) in items.iter().enumerate() {
                    insert_js(&mut migrated, &index.to_string(), value.clone());
                }
            }
            _ => {}
        }
        insert_js(document, "notices", Value::Object(migrated));
    }
    document.shift_remove("showCacheMissNotices");

    // old skills object format -> new array format
    if let Some(Value::Object(skills)) = document.get("skills").cloned() {
        if let Some(enable) = skills.get("enableSkillCommands")
            && !document.contains_key("enableSkillCommands")
        {
            document.insert("enableSkillCommands".to_owned(), enable.clone());
        }
        match skills.get("customDirectories") {
            Some(Value::Array(directories)) if !directories.is_empty() => {
                insert_js(document, "skills", Value::Array(directories.clone()));
            }
            _ => {
                document.shift_remove("skills");
            }
        }
    }

    // retry.maxDelayMs -> retry.provider.maxRetryDelayMs
    if let Some(Value::Object(retry)) = document.get_mut("retry") {
        let provider_unset = match retry.get("provider") {
            Some(Value::Object(provider)) => {
                provider.get("maxRetryDelayMs").is_none_or(Value::is_null)
            }
            _ => true,
        };
        let migrating = retry.get("maxDelayMs").is_some_and(Value::is_number) && provider_unset;
        let delay = retry.shift_remove("maxDelayMs");
        if migrating && let Some(delay) = delay {
            // Upstream spreads the existing provider object first and
            // appends maxRetryDelayMs; its typeof check also accepts
            // arrays, which spread as indexed keys, while null and
            // non-objects spread as nothing.
            if let Some(Value::Object(provider)) = retry.get_mut("provider") {
                provider.insert("maxRetryDelayMs".to_owned(), delay);
            } else {
                let mut provider = spread_array_keys(retry.get("provider"));
                provider.insert("maxRetryDelayMs".to_owned(), delay);
                insert_js(retry, "provider", Value::Object(provider));
            }
        }
    }
}

/// JavaScript array spread into an object literal: indexed keys in order;
/// anything else spreads as nothing.
fn spread_array_keys(value: Option<&Value>) -> Map<String, Value> {
    let mut object = Map::new();
    if let Some(Value::Array(items)) = value {
        for (index, item) in items.iter().enumerate() {
            object.insert(index.to_string(), item.clone());
        }
    }
    object
}

/// JavaScript assignment key order: an existing key keeps its position, a
/// new key is appended (`serde_json`'s `insert` already replaces in place
/// and appends when new — this names the rule once).
fn insert_js(document: &mut Map<String, Value>, key: &str, value: Value) {
    document.insert(key.to_owned(), value);
}

fn load_scope(
    backend: &Backend,
    scope: SettingsScope,
    path: Option<&Path>,
    trusted: bool,
) -> LoadOutcome {
    if scope == SettingsScope::Project && !trusted {
        return LoadOutcome {
            document: Map::new(),
            failed: false,
            errors: Vec::new(),
        };
    }
    let loaded = match backend {
        Backend::Memory { global, project } => Ok(match scope {
            SettingsScope::Global => global.clone(),
            SettingsScope::Project => project.clone(),
        }),
        Backend::Files { global, project } => {
            let file = match scope {
                SettingsScope::Global => global,
                SettingsScope::Project => project,
            };
            read_text_strict(file)
                .map_err(|source| SettingsErrorKind::Read { source })
                .and_then(|text| match text.as_deref() {
                    Some(text) if !text.is_empty() => parse_object_text(text),
                    _ => Ok(Map::new()),
                })
        }
    };
    match loaded {
        Ok(document) => {
            let errors = legacy_keys(&document)
                .into_iter()
                .map(|key| SettingsError {
                    scope,
                    path: path.map(Path::to_path_buf),
                    kind: SettingsErrorKind::LegacyKey { key },
                })
                .collect();
            LoadOutcome {
                document,
                failed: false,
                errors,
            }
        }
        Err(kind) => LoadOutcome {
            document: Map::new(),
            failed: true,
            errors: vec![SettingsError {
                scope,
                path: path.map(Path::to_path_buf),
                kind,
            }],
        },
    }
}

// Loading follows pi's JSON.parse semantics. A rewrite must not replace a
// lone surrogate or persist an integer that overflowed i64/u64 as a float.
fn parse_for_write(
    path: &Path,
    text: Option<&str>,
) -> Result<Map<String, Value>, SettingsWriteError> {
    let Some(text) = text.filter(|text| !text.is_empty()) else {
        return Ok(Map::new());
    };
    let value = serde_json::from_str(text).map_err(|source| SettingsWriteError::Parse {
        path: path.to_path_buf(),
        source,
    })?;
    let Value::Object(document) = value else {
        return Err(SettingsWriteError::NotAnObject {
            path: path.to_path_buf(),
        });
    };
    if document.values().any(unsafe_number) {
        return Err(SettingsWriteError::UnsafeNumber {
            path: path.to_path_buf(),
        });
    }
    Ok(document)
}

fn unsafe_number(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().any(unsafe_number),
        Value::Object(fields) => fields.values().any(unsafe_number),
        Value::Number(n) if n.is_f64() => n
            .as_f64()
            .is_some_and(|v| v.abs() > 9_007_199_254_740_991.0),
        _ => false,
    }
}

fn persist_file(
    path: &Path,
    merge: impl FnOnce(&Map<String, Value>) -> Option<Map<String, Value>>,
) -> Result<(), SettingsWriteError> {
    if let Some(parent) = path.parent() {
        ensure_dir(parent, DirMode::Private).map_err(|source| SettingsWriteError::Write {
            path: path.to_path_buf(),
            source,
        })?;
    }
    let lock =
        FileLock::acquire(path, &settings_lock_options()).map_err(SettingsWriteError::Lock)?;
    let existing = read_text_strict(path).map_err(|source| SettingsWriteError::Read {
        path: path.to_path_buf(),
        source,
    })?;
    let current = parse_for_write(path, existing.as_deref())?;
    let Some(merged) = merge(&current) else {
        return Ok(());
    };
    let text = to_string_pretty_exact(&Value::Object(merged)).map_err(|error| {
        SettingsWriteError::Write {
            path: path.to_path_buf(),
            source: std::io::Error::new(std::io::ErrorKind::InvalidData, error),
        }
    })?;
    lock.verify().map_err(SettingsWriteError::Lock)?;
    write_atomic(path, &text, Create::OwnerOnly).map_err(|source| SettingsWriteError::Write {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

pub(crate) fn nested<'a>(
    document: &'a Map<String, Value>,
    key: &str,
    nested: &str,
) -> Option<&'a Value> {
    match document.get(key) {
        Some(Value::Object(object)) => object.get(nested),
        _ => None,
    }
}

pub(crate) fn object<'a>(
    document: &'a Map<String, Value>,
    key: &str,
) -> Option<&'a Map<String, Value>> {
    document.get(key).and_then(Value::as_object)
}

/// The string entries of a settings array key (`skills`/`prompts`):
/// non-strings drop out like upstream's typed settings validation.
#[must_use]
pub fn string_array_entries(document: &Map<String, Value>, key: &str) -> Vec<String> {
    strings(document.get(key)).unwrap_or_default()
}

pub(crate) fn strings(value: Option<&Value>) -> Option<Vec<String>> {
    value.and_then(Value::as_array).map(|items| {
        items
            .iter()
            .filter_map(|item| item.as_str().map(str::to_owned))
            .collect()
    })
}

pub(crate) fn bool_value(value: Option<&Value>) -> Option<bool> {
    value.and_then(Value::as_bool)
}

pub(crate) fn number_value(value: Option<&Value>) -> Option<f64> {
    value.and_then(Value::as_f64)
}

pub(crate) fn js_string(value: &Value) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(value) => value.to_string(),
        Value::Number(number) => {
            ovo_ai::text::js_number_to_string(number.as_f64().unwrap_or(f64::NAN))
        }
        Value::String(text) => text.clone(),
        Value::Array(items) => items
            .iter()
            .map(|item| match item {
                Value::Null => String::new(),
                _ => js_string(item),
            })
            .collect::<Vec<_>>()
            .join(","),
        Value::Object(_) => "[object Object]".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use proptest::prelude::*;

    use super::*;
    use crate::dir::AgentDir;

    fn manager(root: &Path) -> SettingsManager {
        let agent = AgentDir::new(root.join("agent"));
        SettingsManager::load(&agent, &root.join("project"), true)
    }

    #[test]
    fn new_modified_keys_append_in_insertion_order() {
        let temp = tempfile::tempdir().unwrap();
        fs::create_dir_all(temp.path().join("agent")).unwrap();
        fs::write(temp.path().join("agent/settings.json"), "{\n  \"z\": 1\n}").unwrap();
        let mut manager = manager(temp.path());
        manager.set_theme("dark").unwrap();
        manager.set_collapse_changelog(true).unwrap();
        let text = fs::read_to_string(temp.path().join("agent/settings.json")).unwrap();
        assert!(text.find("theme").unwrap() < text.find("collapseChangelog").unwrap());
        assert!(text.find('z').unwrap() < text.find("theme").unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn write_error_keeps_only_the_live_edit() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        fs::create_dir_all(temp.path().join("agent")).unwrap();
        let file = temp.path().join("agent/settings.json");
        fs::write(&file, "{}").unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o400)).unwrap();
        let mut manager = manager(temp.path());
        assert!(manager.set_theme("dark").is_err());
        fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
        manager.set_collapse_changelog(true).unwrap();
        let written: Value = from_str(&fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(manager.theme().as_deref(), Some("dark"));
        assert!(written.get("theme").is_none());
        assert_eq!(written.get("collapseChangelog"), Some(&Value::Bool(true)));
        manager.set_theme("dark").unwrap();
        let resaved: Value = from_str(&fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(resaved.get("theme").and_then(Value::as_str), Some("dark"));
    }

    #[cfg(unix)]
    #[test]
    fn explicit_opt_in_retry_commits_the_first_tracking_id() {
        use std::os::unix::fs::PermissionsExt as _;

        for competing in [false, true] {
            let temp = tempfile::tempdir().unwrap();
            let file = temp.path().join("agent/settings.json");
            fs::create_dir_all(temp.path().join("agent")).unwrap();
            let original = r#"{"keep":18446744073709551615}"#;
            fs::write(&file, original).unwrap();
            let mut first = manager(temp.path());
            fs::set_permissions(&file, fs::Permissions::from_mode(0o400)).unwrap();
            assert!(first.set_enable_analytics(true, || "first".into()).is_err());
            assert_eq!(first.tracking_id().as_deref(), Some("first"));
            assert_eq!(fs::read_to_string(&file).unwrap(), original);
            assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o400);
            fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
            first.set_theme("dark").unwrap();
            let unrelated = manager(temp.path());
            assert!(!unrelated.enable_analytics());
            assert_eq!(unrelated.tracking_id(), None);
            let expected = if competing {
                manager(temp.path())
                    .set_enable_analytics(true, || "other".into())
                    .unwrap();
                "other"
            } else {
                "first"
            };
            first
                .set_enable_analytics(true, || "replacement".into())
                .unwrap();
            assert_eq!(first.tracking_id().as_deref(), Some(expected));
            first.reload();
            assert!(first.enable_analytics());
            assert_eq!(first.tracking_id().as_deref(), Some(expected));
            assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
            let saved: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
            assert_eq!(saved.get("keep").and_then(Value::as_u64), Some(u64::MAX));
        }
    }

    #[test]
    fn stale_managers_adopt_the_first_persisted_ids() {
        let temp = tempfile::tempdir().unwrap();
        let mut first = manager(temp.path());
        let mut other = manager(temp.path());
        first
            .set_enable_analytics(true, || "tracking".into())
            .unwrap();
        first.device_id_or_create(|| "device".into()).unwrap();
        other.set_enable_analytics(true, || "late".into()).unwrap();
        assert_eq!(other.tracking_id().as_deref(), Some("tracking"));
        assert_eq!(
            other.device_id_or_create(|| "late".into()).unwrap(),
            "device"
        );
        first.reload();
        assert_eq!(first.tracking_id().as_deref(), Some("tracking"));
        assert_eq!(
            first.device_id_or_create(|| "late".into()).unwrap(),
            "device"
        );
    }

    #[test]
    fn explicit_retry_persists_device_creation() {
        let temp = tempfile::tempdir().unwrap();
        let mut first = manager(temp.path());
        let file = first.path(SettingsScope::Global).unwrap();
        fs::create_dir_all(temp.path().join("agent")).unwrap();
        fs::write(&file, "{").unwrap();
        assert!(first.device_id_or_create(|| "first".into()).is_err());
        fs::write(&file, "{}").unwrap();
        let device = first.device_id_or_create(|| "retry".into()).unwrap();
        first.reload();
        assert_eq!(
            first
                .global_settings()
                .get("deviceId")
                .and_then(Value::as_str),
            Some(device.as_str())
        );
    }

    #[cfg(unix)]
    #[test]
    fn ill_typed_thinking_levels_survive_absent_removal_verbatim() {
        use std::os::unix::fs::PermissionsExt as _;

        let temp = tempfile::tempdir().unwrap();
        fs::create_dir_all(temp.path().join("agent")).unwrap();
        let file = temp.path().join("agent/settings.json");
        let original = r#"{"modelThinkingLevels":[{"p/b":"high"}],"theme":"light"}"#;
        fs::write(&file, original).unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o640)).unwrap();
        let mut manager = manager(temp.path());
        manager.remove_model_thinking_level("p", "a").unwrap();
        manager.reload();
        assert_eq!(fs::read_to_string(&file).unwrap(), original);
        assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o640);
        let saved: Value = from_str(&fs::read_to_string(&file).unwrap()).unwrap();
        assert!(saved.get("modelThinkingLevels").is_some());
        assert_eq!(saved.get("theme").and_then(Value::as_str), Some("light"));
    }

    #[cfg(unix)]
    #[test]
    fn absent_model_thinking_level_leaves_real_maps_verbatim() {
        use std::os::unix::fs::PermissionsExt as _;

        for original in [
            r#"{"modelThinkingLevels":{"p/b":"high"},"theme":"light"}"#,
            r#"{"modelThinkingLevels":{},"theme":"light"}"#,
        ] {
            let temp = tempfile::tempdir().unwrap();
            fs::create_dir_all(temp.path().join("agent")).unwrap();
            let file = temp.path().join("agent/settings.json");
            fs::write(&file, original).unwrap();
            fs::set_permissions(&file, fs::Permissions::from_mode(0o640)).unwrap();
            let mut manager = manager(temp.path());
            manager.remove_model_thinking_level("p", "a").unwrap();
            manager.reload();
            assert_eq!(fs::read_to_string(&file).unwrap(), original);
            assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o640);
        }
    }

    #[test]
    fn removing_last_model_thinking_level_deletes_only_the_container() {
        use ovo_ai::types::model::ModelThinkingLevel;

        let temp = tempfile::tempdir().unwrap();
        fs::create_dir_all(temp.path().join("agent")).unwrap();
        let file = temp.path().join("agent/settings.json");
        fs::write(
            &file,
            r#"{"modelThinkingLevels":{"p/a":"low"},"theme":"light"}"#,
        )
        .unwrap();
        let mut manager = manager(temp.path());
        assert_eq!(
            manager.model_thinking_level("p", "a"),
            Some(ModelThinkingLevel::Low)
        );
        manager.remove_model_thinking_level("p", "a").unwrap();
        let saved: Value = from_str(&fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(saved, serde_json::json!({"theme":"light"}));
    }

    #[cfg(unix)]
    #[test]
    fn absent_top_level_removal_leaves_file_verbatim() {
        use std::os::unix::fs::PermissionsExt as _;

        let temp = tempfile::tempdir().unwrap();
        fs::create_dir_all(temp.path().join("agent")).unwrap();
        let file = temp.path().join("agent/settings.json");
        let original = r#"{"theme":"light"}"#;
        fs::write(&file, original).unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o640)).unwrap();
        let mut manager = manager(temp.path());
        manager.set_shell_path(None).unwrap();
        manager.reload();
        assert_eq!(fs::read_to_string(&file).unwrap(), original);
        assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o640);
    }

    #[test]
    fn explicit_retry_persists_top_level_removal() {
        let temp = tempfile::tempdir().unwrap();
        let mut first = manager(temp.path());
        first.set_shell_path(Some("/bin/sh")).unwrap();
        let file = first.path(SettingsScope::Global).unwrap();
        let original = fs::read(&file).unwrap();
        fs::write(&file, "{").unwrap();
        assert!(first.set_shell_path(None).is_err());
        fs::write(&file, original).unwrap();
        first.set_shell_path(None).unwrap();
        first.reload();
        assert_eq!(first.shell_path(temp.path()), None);
        let saved: Value = from_str(&fs::read_to_string(&file).unwrap()).unwrap();
        assert!(saved.get("shellPath").is_none());
    }

    #[test]
    fn explicit_retry_persists_last_key_removal() {
        use ovo_ai::types::model::ModelThinkingLevel;

        let temp = tempfile::tempdir().unwrap();
        let mut first = manager(temp.path());
        first
            .set_model_thinking_level("p", "a", ModelThinkingLevel::Low)
            .unwrap();
        let file = first.path(SettingsScope::Global).unwrap();
        let original = fs::read(&file).unwrap();
        fs::write(&file, "{").unwrap();
        assert!(first.remove_model_thinking_level("p", "a").is_err());
        fs::write(&file, original).unwrap();
        first.remove_model_thinking_level("p", "a").unwrap();
        first.reload();
        assert_eq!(first.model_thinking_level("p", "a"), None);
    }

    #[test]
    fn project_save_never_replays_a_refused_edit() {
        let temp = tempfile::tempdir().unwrap();
        let mut manager = manager(temp.path());
        let file = manager.path(SettingsScope::Project).unwrap();
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(&file, "{").unwrap();
        assert!(
            manager
                .set_project_skill_paths(vec!["local".into()])
                .is_err()
        );
        fs::write(&file, r#"{"skills":["other"]}"#).unwrap();
        manager
            .set_project_extension_paths(vec!["ext".into()])
            .unwrap();
        assert_eq!(manager.skill_paths(), ["local"]);
        let written: Value = from_str(&fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(
            written,
            serde_json::json!({"skills":["other"],"extensions":["ext"]})
        );
    }

    #[test]
    fn removing_the_last_local_preference_preserves_other_writers() {
        use ovo_ai::types::model::ModelThinkingLevel;

        let temp = tempfile::tempdir().unwrap();
        let mut first = manager(temp.path());
        first
            .set_model_thinking_level("p", "a", ModelThinkingLevel::Low)
            .unwrap();
        let mut second = manager(temp.path());
        second
            .set_model_thinking_level("p", "b", ModelThinkingLevel::High)
            .unwrap();
        first.remove_model_thinking_level("p", "a").unwrap();
        let reopened = manager(temp.path());
        assert_eq!(reopened.model_thinking_level("p", "a"), None);
        assert_eq!(
            reopened.model_thinking_level("p", "b"),
            Some(ModelThinkingLevel::High)
        );
    }

    #[test]
    fn retry_delay_default_matches_ovo_ai() {
        assert_eq!(60_000.0, ovo_ai::retry::DEFAULT_MAX_AGENT_RETRY_DELAY_MS);
    }

    #[test]
    fn js_string_uses_javascript_array_conversion() {
        assert_eq!(
            js_string(&serde_json::json!([null, {}, [1]])),
            ",[object Object],1"
        );
    }

    #[test]
    fn memory_edits_preserve_decoded_numbers_through_reload() {
        for exponent in 21..=308 {
            let mut document =
                parse_object_text(&format!(r#"{{"other":[{{"large":1e{exponent}}},2]}}"#)).unwrap();
            document.insert("bounds".into(), serde_json::json!([u64::MAX, i64::MIN]));
            let mut manager = SettingsManager::in_memory(document.clone());
            manager.set_theme("dark").unwrap();
            manager.set_retry_enabled(false).unwrap();
            manager
                .set_project_skill_paths(vec!["local".into()])
                .unwrap();
            manager.set_project_trusted(false);
            manager.set_project_trusted(true);
            manager.reload();
            document.insert("theme".into(), Value::String("dark".into()));
            document.insert("retry".into(), serde_json::json!({"enabled":false}));
            assert_eq!(manager.global_settings(), &document);
            assert_eq!(manager.skill_paths(), ["local"]);
        }
    }

    #[test]
    fn legacy_keys_are_reported_and_not_migrated() {
        let mut manager = SettingsManager::in_memory(
            serde_json::json!({"queueMode":"all","websockets":true,"showCacheMissNotices":false,"skills":{},"retry":{"maxDelayMs":1}})
                .as_object()
                .unwrap()
                .clone(),
        );
        let keys = manager
            .drain_errors()
            .into_iter()
            .filter_map(|error| match error.kind {
                SettingsErrorKind::LegacyKey { key } => Some(key),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            keys,
            [
                "queueMode",
                "websockets",
                "showCacheMissNotices",
                "skills",
                "retry.maxDelayMs"
            ]
        );
        assert!(manager.global_settings().contains_key("queueMode"));
        assert!(manager.global_settings().contains_key("websockets"));
    }

    fn json_object() -> impl Strategy<Value = Map<String, Value>> {
        proptest::collection::btree_map(
            "[a-z]{1,8}",
            prop_oneof![
                any::<bool>().prop_map(Value::Bool),
                (0i64..1000).prop_map(Value::from),
                any::<u64>().prop_map(Value::from),
                any::<i64>().prop_map(Value::from),
                "[a-z]{0,10}".prop_map(Value::String),
            ],
            0..8,
        )
        .prop_map(|items| items.into_iter().collect::<Map<String, Value>>())
    }

    proptest! {
        #[test]
        fn theme_write_preserves_document_order(document in json_object()) {
            let temp = tempfile::tempdir().unwrap();
            fs::create_dir_all(temp.path().join("agent")).unwrap();
            let input = Value::Object(document.clone());
            fs::write(
                temp.path().join("agent/settings.json"),
                to_string_pretty_exact(&input).unwrap(),
            )
            .unwrap();
            let mut manager = manager(temp.path());
            manager.set_theme("dark").unwrap();
            let written: Value = from_str(
                &fs::read_to_string(temp.path().join("agent/settings.json")).unwrap(),
            )
            .unwrap();
            let mut expected = document;
            expected.insert("theme".to_owned(), Value::String("dark".to_owned()));
            prop_assert_eq!(&written, &Value::Object(expected.clone()));
            prop_assert_eq!(
                written.as_object().unwrap().keys().collect::<Vec<_>>(),
                expected.keys().collect::<Vec<_>>()
            );
        }
    }
}

#[cfg(test)]
mod json_number_tests {
    #[test]
    fn json_number_as_u64_saturates_like_upstream_clamping() {
        assert_eq!(super::json_number_as_u64(42_000.0), 42_000);
        assert_eq!(super::json_number_as_u64(1.9), 1);
        assert_eq!(super::json_number_as_u64(-5.0), 0);
        assert_eq!(super::json_number_as_u64(f64::NAN), 0);
        assert_eq!(super::json_number_as_u64(f64::INFINITY), u64::MAX);
    }

    #[test]
    fn json_number_as_u32_saturates_like_upstream_clamping() {
        assert_eq!(super::json_number_as_u32(3.0), 3);
        assert_eq!(super::json_number_as_u32(-1.0), 0);
        assert_eq!(super::json_number_as_u32(f64::NAN), 0);
        assert_eq!(super::json_number_as_u32(1e20), u32::MAX);
    }
}
