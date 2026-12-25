//! Blocking `models-store.json` provider-catalog storage.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use ovo_ai::json::{from_str, to_string_pretty_exact};
use ovo_ai::types::model::ModelsStoreEntry;
use serde_json::{Map, Value};

use crate::storage::{
    Create, DirMode, FileLock, LockError, LockOptions, auth_lock_options, create_file_if_missing,
    ensure_dir, write_atomic,
};

/// A JSON or schema failure in a models-store document.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CatalogJsonError {
    /// The file is not valid UTF-8.
    #[error("models-store.json is not valid UTF-8")]
    InvalidUtf8,
    /// The document is not a JSON object.
    #[error("Invalid models-store.json: expected an object")]
    NotAnObject,
    /// The document cannot be parsed.
    #[error("Failed to read models-store.json: {source}")]
    Parse {
        /// Parse error.
        #[source]
        source: ovo_ai::json::JsonError,
    },
    /// One provider entry does not match the catalog-entry schema.
    #[error("Invalid models-store.json catalog for provider \"{provider}\": {source}")]
    Schema {
        /// Provider id.
        provider: String,
        /// Schema decode error.
        #[source]
        source: serde_json::Error,
    },
    /// One provider entry is not a JSON object.
    #[error("Invalid models-store.json catalog for provider \"{provider}\": expected an object")]
    EntryNotObject {
        /// Provider id.
        provider: String,
    },
    /// One persisted model carries a credential-bearing HTTP header.
    #[error(
        "Invalid models-store.json catalog for provider \"{provider}\": model \"{model}\" carries credential header \"{header}\""
    )]
    CredentialHeader {
        /// Provider id.
        provider: String,
        /// Model id.
        model: String,
        /// Credential-bearing header name; values are never reported.
        header: String,
    },
    /// A typed catalog entry cannot be represented as JSON.
    #[error("Failed to serialize models-store.json catalog: {source}")]
    Serialize {
        /// Serialization error.
        #[source]
        source: serde_json::Error,
    },
}

/// A models-store failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CatalogStoreError {
    /// File I/O failed.
    #[error("failed to access models-store file {path}: {source}")]
    Io {
        /// The catalog file.
        path: PathBuf,
        /// I/O error.
        #[source]
        source: std::io::Error,
    },
    /// Locking failed.
    #[error("failed to lock models-store file {path}: {source}")]
    Lock {
        /// The catalog file.
        path: PathBuf,
        /// Lock error.
        #[source]
        source: LockError,
    },
    /// The document is invalid JSON or does not match the schema.
    #[error("{source}")]
    Json {
        /// The catalog file.
        path: PathBuf,
        /// JSON or schema error.
        #[source]
        source: CatalogJsonError,
    },
}

/// Blocking `models-store.json` store keyed by provider id.
///
/// Every operation takes the file lock and rereads the document it acts on.
/// There is deliberately no process-wide snapshot cache: independent writers
/// see one another's complete entries after the lock handoff.
#[derive(Clone, Debug)]
pub struct CatalogStore {
    path: PathBuf,
    lock_options: LockOptions,
}

fn read_bytes(path: &Path) -> std::io::Result<Option<Vec<u8>>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

fn credential_header(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with("authorization")
        || lower.ends_with("cookie")
        || lower.ends_with("api-key")
        || lower.ends_with("apikey")
        || lower.contains("token")
        || lower.contains("secret")
}

fn reject_credential_headers(provider: &str, entry: &Value) -> Result<(), CatalogJsonError> {
    let Some(models) = entry.get("models").and_then(Value::as_array) else {
        return Ok(());
    };
    for (index, model) in models.iter().enumerate() {
        let Some(headers) = model.get("headers").and_then(Value::as_object) else {
            continue;
        };
        if let Some(header) = headers.keys().find(|name| credential_header(name)).cloned() {
            let id = model
                .get("id")
                .and_then(Value::as_str)
                .map_or_else(|| format!("#{index}"), str::to_owned);
            return Err(CatalogJsonError::CredentialHeader {
                provider: provider.to_owned(),
                model: id,
                header,
            });
        }
    }
    Ok(())
}

fn decode_entry(provider: &str, value: &Value) -> Result<ModelsStoreEntry, CatalogJsonError> {
    if !value.is_object() {
        return Err(CatalogJsonError::EntryNotObject {
            provider: provider.to_owned(),
        });
    }
    reject_credential_headers(provider, value)?;
    serde_json::from_value(value.clone()).map_err(|source| CatalogJsonError::Schema {
        provider: provider.to_owned(),
        source,
    })
}

struct Document {
    raw: Map<String, Value>,
    entries: HashMap<String, ModelsStoreEntry>,
}

fn parse_document(path: &Path, bytes: &[u8]) -> Result<Document, CatalogStoreError> {
    let json = |source| CatalogStoreError::Json {
        path: path.to_path_buf(),
        source,
    };
    if bytes.is_empty() {
        return Ok(Document {
            raw: Map::new(),
            entries: HashMap::new(),
        });
    }
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    let text =
        String::from_utf8(bytes.to_vec()).map_err(|_| json(CatalogJsonError::InvalidUtf8))?;
    let value =
        from_str::<Value>(&text).map_err(|source| json(CatalogJsonError::Parse { source }))?;
    let Value::Object(raw) = value else {
        return Err(json(CatalogJsonError::NotAnObject));
    };
    let mut entries = HashMap::with_capacity(raw.len());
    for (provider, entry) in &raw {
        entries.insert(
            provider.clone(),
            decode_entry(provider, entry).map_err(json)?,
        );
    }
    Ok(Document { raw, entries })
}

impl CatalogStore {
    /// Creates a store for `path`.
    #[must_use]
    pub fn new(path: &Path) -> Self {
        Self {
            path: path.to_path_buf(),
            lock_options: auth_lock_options(),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_lock_options(path: &Path, lock_options: LockOptions) -> Self {
        Self {
            path: path.to_path_buf(),
            lock_options,
        }
    }

    fn io(&self, source: std::io::Error) -> CatalogStoreError {
        CatalogStoreError::Io {
            path: self.path.clone(),
            source,
        }
    }

    fn json(&self, source: CatalogJsonError) -> CatalogStoreError {
        CatalogStoreError::Json {
            path: self.path.clone(),
            source,
        }
    }

    fn ensure_file(&self) -> Result<(), CatalogStoreError> {
        if let Some(parent) = self.path.parent() {
            ensure_dir(parent, DirMode::Private).map_err(|source| self.io(source))?;
        }
        if !self.path.exists() {
            create_file_if_missing(&self.path, "{}", Create::Private)
                .map_err(|source| self.io(source))?;
        }
        Ok(())
    }

    fn cancelled(&self) -> CatalogStoreError {
        CatalogStoreError::Lock {
            path: self.path.clone(),
            source: LockError::Cancelled,
        }
    }

    fn load_locked_cancellable(
        &self,
        cancelled: Option<&dyn Fn() -> bool>,
    ) -> Result<(Document, FileLock), CatalogStoreError> {
        if cancelled.is_some_and(|cancelled| cancelled()) {
            return Err(self.cancelled());
        }
        self.ensure_file()?;
        let lock = FileLock::acquire_cancellable(&self.path, &self.lock_options, cancelled)
            .map_err(|source| CatalogStoreError::Lock {
                path: self.path.clone(),
                source,
            })?;
        let bytes = read_bytes(&self.path)
            .map_err(|source| self.io(source))?
            .unwrap_or_default();
        let document = parse_document(&self.path, &bytes)?;
        Ok((document, lock))
    }

    fn mutate(
        &self,
        cancelled: Option<&dyn Fn() -> bool>,
        edit: impl FnOnce(&mut Map<String, Value>),
    ) -> Result<(), CatalogStoreError> {
        let (mut document, lock) = self.load_locked_cancellable(cancelled)?;
        edit(&mut document.raw);
        let text = to_string_pretty_exact(&document.raw).map_err(|error| {
            self.io(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
        })?;
        if cancelled.is_some_and(|cancelled| cancelled()) {
            return Err(self.cancelled());
        }
        lock.verify().map_err(|source| CatalogStoreError::Lock {
            path: self.path.clone(),
            source,
        })?;
        write_atomic(&self.path, &text, Create::Private).map_err(|source| self.io(source))
    }

    /// Reads one provider catalog. Missing and zero-length files are empty.
    ///
    /// # Errors
    /// Returns [`CatalogStoreError`] when the file cannot be accessed or
    /// locked, is not valid UTF-8/JSON, or any provider entry is malformed.
    pub fn read(&self, id: &str) -> Result<Option<ModelsStoreEntry>, CatalogStoreError> {
        self.read_inner(id, None)
    }

    /// [`Self::read`] with cooperative cancellation before and during lock
    /// acquisition.
    ///
    /// # Errors
    /// Returns [`CatalogStoreError::Lock`] with lock cancellation when
    /// cancellation arrives before or during lock acquisition.
    pub fn read_cancellable(
        &self,
        id: &str,
        cancelled: impl Fn() -> bool,
    ) -> Result<Option<ModelsStoreEntry>, CatalogStoreError> {
        self.read_inner(id, Some(&cancelled))
    }

    fn read_inner(
        &self,
        id: &str,
        cancelled: Option<&dyn Fn() -> bool>,
    ) -> Result<Option<ModelsStoreEntry>, CatalogStoreError> {
        let (mut document, _lock) = self.load_locked_cancellable(cancelled)?;
        Ok(document.entries.remove(id))
    }

    /// Writes one provider catalog, preserving every other provider entry in
    /// the document reloaded under the lock.
    ///
    /// # Errors
    /// Returns [`CatalogStoreError`] when the current document cannot be
    /// accessed, locked or validated, or when the replacement cannot be
    /// serialized or written. A failure never rewrites corrupt existing data.
    pub fn write(&self, id: &str, entry: &ModelsStoreEntry) -> Result<(), CatalogStoreError> {
        self.write_inner(id, entry, None)
    }

    /// [`Self::write`] with cooperative cancellation before and during lock
    /// acquisition. Once the atomic replacement starts it always finishes, so
    /// publication ordering is never broken by a truncated write.
    ///
    /// # Errors
    /// Returns [`CatalogStoreError::Lock`] with lock cancellation when
    /// cancellation arrives before the atomic replacement starts.
    pub fn write_cancellable(
        &self,
        id: &str,
        entry: &ModelsStoreEntry,
        cancelled: impl Fn() -> bool,
    ) -> Result<(), CatalogStoreError> {
        self.write_inner(id, entry, Some(&cancelled))
    }

    fn write_inner(
        &self,
        id: &str,
        entry: &ModelsStoreEntry,
        cancelled: Option<&dyn Fn() -> bool>,
    ) -> Result<(), CatalogStoreError> {
        let value = serde_json::to_value(entry)
            .map_err(|source| self.json(CatalogJsonError::Serialize { source }))?;
        let validation_document = std::collections::BTreeMap::from([(id, &value)]);
        let text = to_string_pretty_exact(&validation_document).map_err(|error| {
            self.io(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
        })?;
        parse_document(&self.path, text.as_bytes())?;
        self.mutate(cancelled, |document| {
            document.insert(id.to_owned(), value);
        })
    }

    /// Deletes one provider catalog. Deleting an absent provider succeeds.
    ///
    /// # Errors
    /// Returns [`CatalogStoreError`] when the current document cannot be
    /// accessed, locked or validated, or when the replacement cannot be
    /// written.
    pub fn delete(&self, id: &str) -> Result<(), CatalogStoreError> {
        self.delete_inner(id, None)
    }

    /// [`Self::delete`] with cooperative cancellation before and during lock
    /// acquisition. Once the atomic replacement starts it always finishes.
    ///
    /// # Errors
    /// Returns [`CatalogStoreError::Lock`] with lock cancellation when
    /// cancellation arrives before the atomic replacement starts.
    pub fn delete_cancellable(
        &self,
        id: &str,
        cancelled: impl Fn() -> bool,
    ) -> Result<(), CatalogStoreError> {
        self.delete_inner(id, Some(&cancelled))
    }

    fn delete_inner(
        &self,
        id: &str,
        cancelled: Option<&dyn Fn() -> bool>,
    ) -> Result<(), CatalogStoreError> {
        self.mutate(cancelled, |document| {
            document.shift_remove(id);
        })
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "catalog storage tests use unwrap for fixture setup"
)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::storage::{RetryPolicy, auth_lock_options};

    fn empty_entry() -> ModelsStoreEntry {
        serde_json::from_value(serde_json::json!({
            "models": [],
            "checkedAt": 1
        }))
        .unwrap()
    }

    fn lock_path(path: &Path) -> PathBuf {
        let real = std::fs::canonicalize(path).unwrap();
        let mut lock = real.as_os_str().to_os_string();
        lock.push(".lock");
        PathBuf::from(lock)
    }

    #[test]
    fn invalid_utf8_is_rejected_without_mutation() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        std::fs::write(&path, [0xef, 0xbf]).unwrap();
        let before = std::fs::read(&path).unwrap();
        let store = CatalogStore::new(&path);

        let error = store.read("alpha").unwrap_err();
        assert!(
            matches!(
                error,
                CatalogStoreError::Json {
                    source: CatalogJsonError::InvalidUtf8,
                    ..
                }
            ),
            "{error}"
        );
        let write_error = store.write("alpha", &empty_entry()).unwrap_err();
        assert!(
            matches!(
                write_error,
                CatalogStoreError::Json {
                    source: CatalogJsonError::InvalidUtf8,
                    ..
                }
            ),
            "{write_error}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    #[test]
    fn lock_timeout_errors_without_mutation() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        std::fs::write(&path, "{}").unwrap();
        let lock = lock_path(&path);
        std::fs::create_dir(&lock).unwrap();
        let before = std::fs::read(&path).unwrap();
        let mut options = auth_lock_options();
        options.retry = RetryPolicy::Backoff {
            deadline: Duration::from_millis(50),
        };
        let store = CatalogStore::with_lock_options(&path, options);

        let error = store.write("alpha", &empty_entry()).unwrap_err();
        std::fs::remove_dir(&lock).unwrap();
        assert!(
            matches!(
                error,
                CatalogStoreError::Lock {
                    source: LockError::Held { .. },
                    ..
                }
            ),
            "{error}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    #[test]
    fn initialization_never_replaces_an_existing_document() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        std::fs::write(&path, "{\"alpha\":{\"models\":[]}}").unwrap();
        let before = std::fs::read(&path).unwrap();

        create_file_if_missing(&path, "{}", Create::Private).unwrap();

        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    fn chat_model_json(id: &str) -> Value {
        serde_json::json!({
            "id": id,
            "name": id,
            "api": "synthetic-api",
            "provider": "alpha",
            "baseUrl": "https://catalog.test/v1",
            "input": ["text"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "reasoning": false,
            "contextWindow": 128_000,
            "maxTokens": 16_384
        })
    }

    #[test]
    fn positional_entry_array_is_rejected_without_mutation() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        std::fs::write(&path, r#"{"alpha":[[],1,2,"tag"]}"#).unwrap();
        let before = std::fs::read(&path).unwrap();
        let store = CatalogStore::new(&path);

        assert!(store.read("alpha").is_err());
        assert!(store.write("beta", &empty_entry()).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    #[test]
    fn bom_only_is_rejected_without_mutation() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        std::fs::write(&path, [0xef, 0xbb, 0xbf]).unwrap();
        let before = std::fs::read(&path).unwrap();
        let store = CatalogStore::new(&path);

        assert!(store.read("alpha").is_err());
        assert!(store.write("alpha", &empty_entry()).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    #[test]
    fn signed_integer_boundaries_survive_an_unrelated_edit() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        let store = CatalogStore::new(&path);
        let entry = ModelsStoreEntry {
            models: Vec::new(),
            checked_at: Some(i64::MAX),
            last_modified: Some(i64::MIN),
            etag: None,
        };

        store.write("alpha", &entry).unwrap();
        store.write("beta", &empty_entry()).unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains(&i64::MAX.to_string()), "{text}");
        assert!(text.contains(&i64::MIN.to_string()), "{text}");
        assert_eq!(store.read("alpha").unwrap(), Some(entry));
    }

    static CWD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn with_working_directory(path: &Path, test: impl FnOnce()) {
        let _guard = CWD_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(path).unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(test));
        std::env::set_current_dir(original).unwrap();
        if let Err(payload) = result {
            std::panic::resume_unwind(payload);
        }
    }

    #[test]
    fn bare_filename_uses_the_current_directory() {
        let temp = tempfile::tempdir().unwrap();
        with_working_directory(temp.path(), || {
            std::fs::write("models-store.json", "{}").unwrap();
            let store = CatalogStore::new(Path::new("models-store.json"));
            store.write("alpha", &empty_entry()).unwrap();
            assert_eq!(store.read("alpha").unwrap(), Some(empty_entry()));
        });
    }

    #[test]
    fn missing_relative_parent_is_created() {
        let temp = tempfile::tempdir().unwrap();
        with_working_directory(temp.path(), || {
            let store = CatalogStore::new(Path::new("agent/models-store.json"));
            assert_eq!(store.read("alpha").unwrap(), None);
            store.write("alpha", &empty_entry()).unwrap();
            assert_eq!(store.read("alpha").unwrap(), Some(empty_entry()));
        });
    }

    fn entry_with_headers(headers: Value) -> ModelsStoreEntry {
        let mut model = chat_model_json("header-carrier");
        model
            .as_object_mut()
            .unwrap()
            .insert(String::from("headers"), headers);
        serde_json::from_value(serde_json::json!({
            "models": [model],
            "checkedAt": 1
        }))
        .unwrap()
    }

    fn entry_with_input_cost(input: f64) -> ModelsStoreEntry {
        let mut entry: ModelsStoreEntry = serde_json::from_value(serde_json::json!({
            "models": [chat_model_json("unloadable-cost")],
            "checkedAt": 1
        }))
        .unwrap();
        let model = entry.models.first_mut().expect("model");
        assert!(
            matches!(model, ovo_ai::types::model::AnyModel::Chat(_)),
            "chat model"
        );
        if let ovo_ai::types::model::AnyModel::Chat(chat) = model {
            chat.cost.input = input;
        }
        entry
    }

    #[test]
    fn unloadable_entry_is_rejected_on_write() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        let store = CatalogStore::new(&path);
        store.write("neighbor", &empty_entry()).unwrap();
        let before = std::fs::read(&path).unwrap();

        for cost in [f64::NAN, f64::INFINITY] {
            let entry = entry_with_input_cost(cost);
            let error = store.write("alpha", &entry).unwrap_err();
            let schema = matches!(
                &error,
                CatalogStoreError::Json {
                    source: CatalogJsonError::Schema { provider, .. },
                    ..
                } if provider == "alpha"
            );
            assert!(schema, "cost {cost}: not a schema error: {error}");
            assert_eq!(std::fs::read(&path).unwrap(), before, "cost {cost}");
            assert_eq!(store.read("neighbor").unwrap(), Some(empty_entry()));
        }
    }

    fn entry_with_nested_arrays(depth: usize) -> ModelsStoreEntry {
        let model = to_string_pretty_exact(&chat_model_json("deep-model")).unwrap();
        let model = model.strip_suffix('}').unwrap();
        let nested = format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
        let model = format!("{model},\"extension\":{nested}}}");
        let text = format!("{{\"models\":[{model}],\"checkedAt\":1}}");
        from_str(&text).unwrap()
    }

    #[test]
    fn entry_too_deep_for_the_document_is_rejected_on_write() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        let store = CatalogStore::new(&path);
        store.write("neighbor", &empty_entry()).unwrap();
        let before = std::fs::read(&path).unwrap();

        let too_deep = entry_with_nested_arrays(124);
        let error = store.write("alpha", &too_deep).unwrap_err();
        assert!(
            matches!(
                error,
                CatalogStoreError::Json {
                    source: CatalogJsonError::Parse { .. },
                    ..
                }
            ),
            "not a parse error: {error}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert_eq!(store.read("neighbor").unwrap(), Some(empty_entry()));

        let deepest_loadable = entry_with_nested_arrays(123);
        store.write("alpha", &deepest_loadable).unwrap();
        assert_eq!(store.read("neighbor").unwrap(), Some(empty_entry()));
        assert_eq!(store.read("alpha").unwrap(), Some(deepest_loadable));
    }

    #[test]
    fn credential_headers_are_rejected_for_every_model_type() {
        let image = serde_json::json!({
            "type": "image",
            "id": "image-header-carrier",
            "name": "image-header-carrier",
            "api": "test-images",
            "provider": "alpha",
            "baseUrl": "https://catalog.test/v1",
            "input": ["text"],
            "output": ["image"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
        });
        let classifier = serde_json::json!({
            "type": "classifier",
            "id": "classifier-header-carrier",
            "name": "classifier-header-carrier",
            "api": "test-classifier",
            "provider": "alpha",
            "baseUrl": "https://catalog.test/v1",
            "input": ["text"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": 1_000
        });
        for mut model in [chat_model_json("chat-header-carrier"), image, classifier] {
            model.as_object_mut().unwrap().insert(
                String::from("headers"),
                serde_json::json!({"Cookie": "marker"}),
            );
            let entry: ModelsStoreEntry = serde_json::from_value(serde_json::json!({
                "models": [model],
                "checkedAt": 1
            }))
            .unwrap();
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("models-store.json");
            std::fs::write(&path, "{}").unwrap();
            let store = CatalogStore::new(&path);

            assert!(store.write("alpha", &entry).is_err());
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "{}");

            let mut document = Map::new();
            document.insert(String::from("alpha"), serde_json::to_value(&entry).unwrap());
            std::fs::write(
                &path,
                to_string_pretty_exact(&Value::Object(document)).unwrap(),
            )
            .unwrap();
            assert!(store.read("alpha").is_err());
        }
    }

    #[test]
    fn credential_headers_are_rejected_on_write_and_load() {
        for header in [
            "Cookie",
            "Set-Cookie",
            "Authorization",
            "cf-aig-authorization",
            "X-Goog-Api-Key",
            "X-ApiKey",
            "X-Auth-Token",
            "X-Client-Secret",
        ] {
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("models-store.json");
            std::fs::write(&path, "{}").unwrap();
            let store = CatalogStore::new(&path);
            let entry = entry_with_headers(serde_json::json!({
                header: "marker",
                "x-ordinary": "kept"
            }));

            assert!(store.write("alpha", &entry).is_err(), "{header}");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "{}", "{header}");

            let mut document = Map::new();
            document.insert(String::from("alpha"), serde_json::to_value(&entry).unwrap());
            std::fs::write(
                &path,
                to_string_pretty_exact(&Value::Object(document)).unwrap(),
            )
            .unwrap();
            let before = std::fs::read(&path).unwrap();
            assert!(store.read("alpha").is_err(), "{header}");
            assert!(store.write("beta", &empty_entry()).is_err(), "{header}");
            assert_eq!(std::fs::read(&path).unwrap(), before, "{header}");
        }

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        let store = CatalogStore::new(&path);
        let entry = entry_with_headers(serde_json::json!({
            "User-Agent": "catalog-test",
            "X-Title": "kept"
        }));
        store.write("alpha", &entry).unwrap();
        let restored = store.read("alpha").unwrap().unwrap();
        assert!(restored.models.first().is_some_and(|model| {
            let ovo_ai::types::model::AnyModel::Chat(chat) = model else {
                return false;
            };
            chat.headers.as_ref().is_some_and(|headers| {
                headers.get("User-Agent").and_then(Value::as_str) == Some("catalog-test")
                    && headers.get("X-Title").and_then(Value::as_str) == Some("kept")
            })
        }));
    }

    #[test]
    fn unknown_type_credential_headers_fail_the_whole_document() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        let document = serde_json::json!({
            "alpha": {
                "models": [{
                    "type": "video",
                    "id": "video-model",
                    "headers": {"Cookie": "cached-cookie-marker"}
                }],
                "checkedAt": 1
            }
        });
        std::fs::write(&path, to_string_pretty_exact(&document).unwrap()).unwrap();
        let before = std::fs::read(&path).unwrap();
        let store = CatalogStore::new(&path);
        let operations = [
            store.read("alpha").map(|_| ()),
            store.read("beta").map(|_| ()),
            store.write("beta", &empty_entry()),
            store.delete("beta"),
        ];
        for error in operations {
            let error = error.unwrap_err();
            assert!(
                matches!(
                    error,
                    CatalogStoreError::Json {
                        source: CatalogJsonError::CredentialHeader { .. },
                        ..
                    }
                ),
                "not a credential-header error: {error}"
            );
            let error = error.to_string();
            assert!(
                error.contains("provider \"alpha\""),
                "provider missing: {error}"
            );
            assert!(
                error.contains("model \"video-model\""),
                "model missing: {error}"
            );
            assert!(
                error.contains("header \"Cookie\""),
                "header missing: {error}"
            );
            assert!(
                !error.contains("cached-cookie-marker"),
                "credential value leaked: {error}"
            );
        }
        assert_eq!(std::fs::read(&path).unwrap(), before);

        let anonymous = serde_json::json!({
            "alpha": {
                "models": [{
                    "type": "video",
                    "headers": {"Cookie": "cached-cookie-marker"}
                }],
                "checkedAt": 1
            }
        });
        std::fs::write(&path, to_string_pretty_exact(&anonymous).unwrap()).unwrap();
        let error = store.read("alpha").unwrap_err().to_string();
        assert!(
            error.contains("model \"#0\""),
            "array-index model name missing: {error}"
        );
    }

    #[test]
    fn unknown_type_ordinary_headers_survive_an_unrelated_write() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        let document = serde_json::json!({
            "alpha": {
                "models": [{
                    "type": "video",
                    "id": "video-model",
                    "headers": {"x-ordinary": "kept"}
                }],
                "checkedAt": 1
            }
        });
        std::fs::write(&path, to_string_pretty_exact(&document).unwrap()).unwrap();
        let store = CatalogStore::new(&path);

        store.write("beta", &empty_entry()).unwrap();

        let after: Value = from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let original_alpha = document.get("alpha").unwrap();
        assert_eq!(after.get("alpha"), Some(original_alpha));
        assert!(after.get("beta").is_some());
    }

    fn replacement_entry() -> ModelsStoreEntry {
        let mut entry = empty_entry();
        entry.checked_at = Some(2);
        entry
    }

    #[cfg(unix)]
    #[test]
    fn writer_that_lost_its_lock_keeps_the_new_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        let store_a = CatalogStore::new(&path);
        let store_b = CatalogStore::new(&path);
        store_a.write("alpha", &empty_entry()).unwrap();
        let before = std::fs::read(&path).unwrap();

        let calls = std::cell::Cell::new(0_usize);
        store_a
            .write_cancellable("alpha", &replacement_entry(), || {
                calls.set(calls.get() + 1);
                false
            })
            .unwrap();
        let final_call = calls.get();
        assert!(final_call >= 3, "cancellation gates missing");
        std::fs::write(&path, &before).unwrap();

        let b_bytes = std::cell::RefCell::new(Vec::new());
        let gate_calls = std::cell::Cell::new(0_usize);
        let result = store_a.write_cancellable("alpha", &replacement_entry(), || {
            let call = gate_calls.get() + 1;
            gate_calls.set(call);
            if call == final_call {
                crate::storage::set_epoch_time(&lock_path(&path)).unwrap();
                store_b.write("beta", &empty_entry()).unwrap();
                *b_bytes.borrow_mut() = std::fs::read(&path).unwrap();
            }
            false
        });

        let error = match result {
            Err(error) => error,
            Ok(()) => panic!("writer that lost its lock unexpectedly succeeded"),
        };
        assert!(
            matches!(
                error,
                CatalogStoreError::Lock {
                    source: LockError::Lost { .. },
                    ..
                }
            ),
            "not a lost-lock error: {error:?}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), b_bytes.borrow().as_slice());
    }

    #[test]
    fn cancellation_at_the_final_gate_keeps_the_bytes() {
        #[derive(Clone, Copy)]
        enum Operation {
            Write,
            Delete,
        }

        impl Operation {
            fn run(
                self,
                store: &CatalogStore,
                cancelled: impl Fn() -> bool,
            ) -> Result<(), CatalogStoreError> {
                let write_entry = replacement_entry();
                match self {
                    Self::Write => store.write_cancellable("alpha", &write_entry, cancelled),
                    Self::Delete => store.delete_cancellable("alpha", cancelled),
                }
            }
        }

        for operation in [Operation::Write, Operation::Delete] {
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("models-store.json");
            let store = CatalogStore::new(&path);
            store.write("alpha", &empty_entry()).unwrap();
            let before = std::fs::read(&path).unwrap();

            let calls = std::cell::Cell::new(0_usize);
            let result = operation.run(&store, || {
                calls.set(calls.get() + 1);
                false
            });
            assert!(result.is_ok(), "counting run failed: {result:?}");
            let final_call = calls.get();
            assert!(
                final_call >= 3,
                "cancellation gates missing: {final_call} calls"
            );
            std::fs::write(&path, &before).unwrap();

            let gate_calls = std::cell::Cell::new(0_usize);
            let gated = operation.run(&store, || {
                assert_eq!(
                    std::fs::read(&path).unwrap(),
                    before,
                    "atomic write started before the final cancellation gate"
                );
                let call = gate_calls.get() + 1;
                gate_calls.set(call);
                call == final_call
            });
            let error = gated.unwrap_err();
            assert!(
                matches!(
                    error,
                    CatalogStoreError::Lock {
                        source: LockError::Cancelled,
                        ..
                    }
                ),
                "not a cancellation error: {error}"
            );
            assert_eq!(std::fs::read(&path).unwrap(), before);
        }
    }

    #[test]
    fn pre_cancelled_operations_leave_a_missing_path_missing() {
        let temp = tempfile::tempdir().unwrap();
        let parent = temp.path().join("missing-parent");
        let path = parent.join("models-store.json");
        let store = CatalogStore::new(&path);
        let cancelled = || true;

        for result in [
            store
                .read_cancellable("alpha", cancelled)
                .map(|_| ())
                .map_err(|error| {
                    matches!(
                        error,
                        CatalogStoreError::Lock {
                            source: LockError::Cancelled,
                            ..
                        }
                    )
                }),
            store
                .write_cancellable("alpha", &empty_entry(), cancelled)
                .map_err(|error| {
                    matches!(
                        error,
                        CatalogStoreError::Lock {
                            source: LockError::Cancelled,
                            ..
                        }
                    )
                }),
            store
                .delete_cancellable("alpha", cancelled)
                .map_err(|error| {
                    matches!(
                        error,
                        CatalogStoreError::Lock {
                            source: LockError::Cancelled,
                            ..
                        }
                    )
                }),
        ] {
            assert!(result.unwrap_err());
        }
        assert!(!parent.exists());
        assert!(!path.exists());
    }

    #[cfg(unix)]
    #[test]
    fn refused_lock_errors_without_mutation() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        std::fs::write(&path, "{}").unwrap();
        let before = std::fs::read(&path).unwrap();
        std::fs::set_permissions(temp.path(), std::fs::Permissions::from_mode(0o500)).unwrap();
        let result = CatalogStore::new(&path).write("alpha", &empty_entry());
        std::fs::set_permissions(temp.path(), std::fs::Permissions::from_mode(0o700)).unwrap();

        let error = result.unwrap_err();
        assert!(matches!(error, CatalogStoreError::Lock { .. }), "{error}");
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }
}
