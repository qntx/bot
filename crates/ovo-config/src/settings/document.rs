//! Settings document merge and diagnostic types.

use std::io;
use std::path::PathBuf;

use ovo_ai::json::JsonError;
use serde_json::{Map, Value};

use crate::storage::LockError;

/// A settings scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SettingsScope {
    /// User-global settings.
    Global,
    /// Project settings.
    Project,
}

impl SettingsScope {
    /// The upstream scope name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Project => "project",
        }
    }
}

/// A non-fatal settings load diagnostic.
#[derive(Debug)]
#[non_exhaustive]
pub struct SettingsError {
    /// Scope that produced the diagnostic.
    pub scope: SettingsScope,
    /// Backing file when one exists.
    pub path: Option<PathBuf>,
    /// Diagnostic kind.
    pub kind: SettingsErrorKind,
}

impl std::fmt::Display for SettingsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(path) = &self.path {
            write!(f, "Invalid settings file {}: {}", path.display(), self.kind)
        } else {
            write!(f, "Invalid {} settings: {}", self.scope.as_str(), self.kind)
        }
    }
}

impl std::error::Error for SettingsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.kind.source()
    }
}

/// The kind of a settings load diagnostic.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SettingsErrorKind {
    /// Reading the settings file failed.
    #[error("{source}")]
    Read {
        /// I/O error.
        #[source]
        source: io::Error,
    },
    /// Parsing the settings file failed.
    #[error("{0}")]
    Parse(#[source] JsonError),
    /// The top-level JSON value is not an object.
    #[error("settings document is not an object")]
    NotAnObject,
    /// A legacy key was found and intentionally not migrated.
    #[error("legacy setting `{key}` is not migrated")]
    LegacyKey {
        /// The legacy key.
        key: String,
    },
}

/// A synchronous settings write failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SettingsWriteError {
    /// Project settings may not be written while the project is untrusted.
    #[error("Project is not trusted; refusing to write project settings")]
    Untrusted,
    /// A value failed validation before persistence.
    #[error("{0}")]
    InvalidValue(#[source] SettingsValueError),
    /// The scope failed to load and is not writable.
    #[error("settings scope was not loaded")]
    NotLoaded {
        /// Scope that failed to load.
        scope: SettingsScope,
        /// Backing file when one exists.
        path: Option<PathBuf>,
    },
    /// Locking failed.
    #[error(transparent)]
    Lock(#[from] LockError),
    /// Reading the current file failed.
    #[error("failed to read settings file {path}: {source}")]
    Read {
        /// Settings file.
        path: PathBuf,
        /// I/O error.
        #[source]
        source: io::Error,
    },
    /// Parsing the current file failed.
    #[error("failed to parse settings file {path}: {source}")]
    Parse {
        /// Settings file.
        path: PathBuf,
        /// Parse error.
        #[source]
        source: serde_json::Error,
    },
    /// A number parsed as a float may have lost integer precision.
    #[error("cannot safely rewrite a large floating-point number in settings file {path}")]
    UnsafeNumber {
        /// Settings file.
        path: PathBuf,
    },
    /// The current file is not a JSON object.
    #[error("settings file {path} is not an object")]
    NotAnObject {
        /// Settings file.
        path: PathBuf,
    },
    /// Writing the file failed.
    #[error("failed to write settings file {path}: {source}")]
    Write {
        /// Settings file.
        path: PathBuf,
        /// I/O error.
        #[source]
        source: io::Error,
    },
}

/// An invalid value passed to or read through a settings accessor.
/// `Display` preserves the upstream text, which can include private input.
#[derive(Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub struct SettingsValueError {
    message: String,
    public: Option<String>,
}

impl SettingsValueError {
    pub(super) fn fixed(message: &'static str) -> Self {
        Self {
            message: message.into(),
            public: None,
        }
    }

    pub(super) fn invalid(name: &str, value: &Value, suffix: &str) -> Self {
        let prefix = format!("Invalid {name} setting");
        let message = format!("{prefix}: {}{suffix}", super::js_string(value));
        // Only fixed literals are public. Print mode requires the exact -1
        // diagnostic; other numbers can carry credentials just like strings.
        let public = match value {
            Value::Null | Value::Bool(_) => None,
            Value::Number(number) if number.as_f64() == Some(-1.0) => None,
            _ => Some(prefix),
        };
        Self { message, public }
    }

    /// Text for session messages, diagnostics and persisted records.
    /// Rejected values are omitted except for null, booleans and numeric -1.
    #[must_use]
    pub fn public_message(&self) -> &str {
        self.public.as_deref().unwrap_or(&self.message)
    }
}

impl std::fmt::Debug for SettingsValueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("SettingsValueError")
            .field(&self.public_message())
            .finish()
    }
}

impl std::fmt::Display for SettingsValueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// Deeply merges two settings objects.
pub(crate) fn deep_merge(
    base: &Map<String, Value>,
    overrides: &Map<String, Value>,
) -> Map<String, Value> {
    let mut merged = deep_merge_objects(base, overrides);
    if let Some(tools) =
        merge_default_tools(base.get("defaultTools"), overrides.get("defaultTools"))
    {
        merged.insert("defaultTools".to_owned(), tools);
    }
    merged
}

fn deep_merge_objects(
    base: &Map<String, Value>,
    overrides: &Map<String, Value>,
) -> Map<String, Value> {
    let mut result = base.clone();
    for (key, override_value) in overrides {
        let value = match (result.get(key), override_value) {
            (Some(Value::Object(base_object)), Value::Object(override_object)) => {
                Value::Object(deep_merge_objects(base_object, override_object))
            }
            _ => override_value.clone(),
        };
        result.insert(key.clone(), value);
    }
    result
}

fn merge_default_tools(base: Option<&Value>, overrides: Option<&Value>) -> Option<Value> {
    let overrides = overrides?;
    let (Some(Value::Array(base)), Value::Array(override_entries)) = (base, overrides) else {
        return Some(overrides.clone());
    };
    if !override_entries.iter().all(is_modifier_value) {
        return Some(overrides.clone());
    }
    let mut merged = base.clone();
    merged.extend(override_entries.iter().cloned());
    Some(Value::Array(merged))
}

fn is_modifier_value(value: &Value) -> bool {
    value
        .as_str()
        .is_some_and(|entry| entry.starts_with('+') || entry.starts_with('-'))
}

/// Adds a key to an insertion-ordered modified set.
pub(crate) fn mark(set: &mut Vec<String>, key: &str) {
    if !set.iter().any(|item| item == key) {
        set.push(key.to_owned());
    }
}

/// Adds a nested key to an insertion-ordered modified map.
pub(crate) fn mark_nested(set: &mut Vec<(String, Vec<String>)>, key: &str, nested: &str) {
    if let Some((_, keys)) = set.iter_mut().find(|(item, _)| item == key) {
        if !keys.iter().any(|item| item == nested) {
            keys.push(nested.to_owned());
        }
    } else {
        set.push((key.to_owned(), vec![nested.to_owned()]));
    }
}

/// Merges insertion-ordered modified fields into the object read from disk.
pub(crate) fn persist_merge(
    current: &Map<String, Value>,
    snapshot: &Map<String, Value>,
    fields: &[String],
    nested_fields: &[(String, Vec<String>)],
) -> Map<String, Value> {
    let mut merged = current.clone();
    for field in fields {
        let value = snapshot.get(field);
        let nested = nested_fields
            .iter()
            .find(|(key, _)| key == field)
            .map(|(_, keys)| keys);
        if let (Some(keys), Some(Value::Object(in_memory))) = (nested, value) {
            let mut merged_nested = match current.get(field) {
                Some(Value::Object(object)) => object.clone(),
                _ => Map::new(),
            };
            merge_nested_keys(&mut merged_nested, in_memory, keys);
            merged.insert(field.clone(), Value::Object(merged_nested));
        } else if let Some(value) = value {
            merged.insert(field.clone(), value.clone());
        } else {
            merged.shift_remove(field);
        }
    }
    merged
}

fn merge_nested_keys(
    merged: &mut Map<String, Value>,
    in_memory: &Map<String, Value>,
    keys: &[String],
) {
    for key in keys {
        match in_memory.get(key) {
            Some(value) => {
                merged.insert(key.clone(), value.clone());
            }
            None => {
                merged.shift_remove(key);
            }
        }
    }
}
