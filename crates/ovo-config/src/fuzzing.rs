//! Thin internal wrappers exposed only for the fuzz crate.
//!
//! This module is not a supported public API surface. It exists so the fuzz
//! targets can exercise configuration parsing and in-memory update internals
//! without making those internals normal crate API.

use ovo_ai::json::JsonError;
use serde_json::{Map, Value};

fn serialize_object(document: &Map<String, Value>) -> Result<String, JsonError> {
    ovo_ai::json::to_string_pretty(&Value::Object(document.clone()))
}

/// In-memory settings operations.
pub mod settings {
    use serde_json::{Map, Value};

    use super::JsonError;
    use crate::settings::SettingsErrorKind;

    /// Parses one settings object exactly like the store loader.
    ///
    /// # Errors
    /// Returns the JSON parse or top-level-shape error produced by the loader.
    pub fn parse(text: &str) -> Result<Map<String, Value>, SettingsErrorKind> {
        crate::settings::parse_object_text(text)
    }

    /// Serializes a settings object with the store's JSON writer.
    ///
    /// # Errors
    /// Returns the JSON writer error.
    pub fn serialize(document: &Map<String, Value>) -> Result<String, JsonError> {
        ovo_ai::json::to_string_pretty_exact(document)
    }

    /// Applies the store's pure modified-fields merge.
    #[must_use]
    pub fn merge_write(
        current: &Map<String, Value>,
        snapshot: &Map<String, Value>,
        fields: &[String],
        nested_fields: &[(String, Vec<String>)],
    ) -> Map<String, Value> {
        crate::settings::persist_merge(current, snapshot, fields, nested_fields)
    }
}

/// In-memory auth document operations.
pub mod auth {
    use std::path::Path;

    use ovo_ai::auth::{Credential, CredentialInfo};
    use serde_json::{Map, Value};

    use super::JsonError;
    use crate::auth::AuthStoreError;

    /// Parses one auth document exactly like the store loader.
    ///
    /// # Errors
    /// Returns the JSON parse or top-level-shape error produced by the loader.
    pub fn parse(text: &str) -> Result<Map<String, Value>, AuthStoreError> {
        crate::auth::parse_document(Path::new("fuzz-auth.json"), text)
    }

    /// Serializes an auth document with the store's JSON writer.
    ///
    /// # Errors
    /// Returns the JSON writer error.
    pub fn serialize(document: &Map<String, Value>) -> Result<String, JsonError> {
        crate::auth::serialize_document(document)
    }

    /// Reads and validates one credential from an in-memory document.
    ///
    /// # Errors
    /// Returns the credential validation error produced by the store.
    pub fn read(
        document: &Map<String, Value>,
        provider: &str,
    ) -> Result<Option<Credential>, AuthStoreError> {
        crate::auth::read_credential(document, provider)
    }

    /// Lists valid credential metadata from an in-memory document.
    ///
    /// # Errors
    /// Returns the first credential validation error produced by the store.
    pub fn list(document: &Map<String, Value>) -> Result<Vec<CredentialInfo>, AuthStoreError> {
        crate::auth::list_credentials(document)
    }

    /// Returns a copy with one credential inserted through the store update path.
    ///
    /// # Errors
    /// Returns the credential serialization error.
    pub fn insert(
        document: &Map<String, Value>,
        provider: &str,
        credential: &Credential,
    ) -> Result<Map<String, Value>, serde_json::Error> {
        let mut updated = document.clone();
        crate::auth::insert_credential(&mut updated, provider, credential)?;
        Ok(updated)
    }
}

/// In-memory trust document operations.
pub mod trust {
    use std::path::Path;

    use serde_json::{Map, Value};

    use super::JsonError;
    use crate::trust::{TrustEntry, TrustError};

    /// Parses and validates one trust document exactly like the store loader.
    ///
    /// # Errors
    /// Returns the JSON parse, top-level-shape, or value-validation error.
    pub fn parse(text: &str) -> Result<Map<String, Value>, TrustError> {
        crate::trust::parse_document(Path::new("fuzz-trust.json"), text)
    }

    /// Serializes a trust document with the store's sort order and JSON writer.
    ///
    /// # Errors
    /// Returns the JSON writer error.
    pub fn serialize(document: &Map<String, Value>) -> Result<String, JsonError> {
        crate::trust::serialize_document(document)
    }

    /// Looks up the nearest entry from an already lexical path without filesystem
    /// canonicalization.
    #[must_use]
    pub fn nearest_entry(document: &Map<String, Value>, cwd: &Path) -> Option<TrustEntry> {
        crate::trust::nearest_entry_lexical(document, cwd)
    }

    /// Returns a copy with one decision applied without filesystem canonicalization.
    #[must_use]
    pub fn apply_update(
        document: &Map<String, Value>,
        path: &Path,
        decision: Option<bool>,
    ) -> Map<String, Value> {
        let mut updated = document.clone();
        crate::trust::apply_update_lexical(&mut updated, path, decision);
        updated
    }

    /// Compares two keys with the trust store's lexical path comparison.
    #[must_use]
    pub fn paths_equal(left: &Path, right: &Path) -> bool {
        crate::paths::paths_equal(left, right)
    }
}

/// In-memory keybindings document operations.
pub mod keybindings {
    use std::path::Path;

    use serde_json::{Map, Value};

    use super::JsonError;
    use crate::keybindings::KeybindingsLoad;

    /// Parses one keybindings document exactly like the file loader.
    #[must_use]
    pub fn parse(text: &str) -> KeybindingsLoad {
        crate::keybindings::parse_document(text, Path::new("fuzz-keybindings.json"))
    }

    /// Serializes the valid binding map as a JSON object.
    ///
    /// # Errors
    /// Returns the JSON writer error.
    pub fn serialize(document: &Map<String, Value>) -> Result<String, JsonError> {
        super::serialize_object(document)
    }
}

/// In-memory models document operations.
pub mod models {
    use serde_json::Value;

    use super::JsonError;
    use crate::models::ModelsConfig;

    /// Serializes the preserved providers object as a complete models document.
    ///
    /// # Errors
    /// Returns the JSON writer error.
    pub fn serialize(config: &ModelsConfig) -> Result<String, JsonError> {
        let mut document = serde_json::Map::new();
        document.insert(
            String::from("providers"),
            Value::Object(config.raw_providers().clone()),
        );
        super::serialize_object(&document)
    }

    /// Applies one model override through the composition layer's pure merge.
    #[must_use]
    pub fn apply_model_override(model: &Value, overlay: &Value) -> Value {
        crate::models::apply_model_override(model, overlay)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "tests unwrap fixture setup")]
mod tests {
    use std::fs;

    use serde_json::Value;

    use super::settings;
    use crate::{AgentDir, SettingsManager};

    #[test]
    fn settings_fuzz_serializer_preserves_u64_max() {
        let raw = format!(r#"{{"max":{},"theme":"dark"}}"#, u64::MAX);
        let document = settings::parse(&raw).unwrap();
        let encoded = settings::serialize(&document).unwrap();

        let temp = tempfile::tempdir().unwrap();
        let agent = AgentDir::new(temp.path().join("agent"));
        fs::create_dir_all(agent.path()).unwrap();
        fs::write(agent.settings_path(), &raw).unwrap();
        let mut manager = SettingsManager::load(&agent, &temp.path().join("project"), true);
        manager.set_theme("dark").unwrap();
        let on_disk = fs::read_to_string(agent.settings_path()).unwrap();

        assert_eq!(encoded, on_disk);
        let reparsed = settings::parse(&encoded).unwrap();
        assert_eq!(reparsed.get("max").and_then(Value::as_u64), Some(u64::MAX));
        let reencoded = settings::serialize(&reparsed).unwrap();
        assert_eq!(encoded, reencoded);
    }
}
