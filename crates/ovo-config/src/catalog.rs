// Ported from earendil-works/pi packages/coding-agent/src/core/models-store.ts (MIT).
//! Blocking `models-store.json` provider-catalog storage.

use std::path::{Path, PathBuf};

use ovo_ai::auth::is_credential_header;
use ovo_ai::json::{from_str, to_string_pretty_exact};
use ovo_ai::types::model::ModelsStoreEntry;
use serde_json::{Map, Value};

use crate::storage::{
    Create, FileLock, LockError, LockOptions, auth_lock_options, create_file_if_missing,
    write_atomic,
};

/// Maximum accepted size for a `models-store.json` document (512 MiB).
pub const MAX_CATALOG_BYTES: u64 = 512 * 1024 * 1024;

/// A JSON or schema failure in a models-store document.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CatalogJsonError {
    /// The file exceeded [`MAX_CATALOG_BYTES`].
    #[error("models-store.json exceeded {limit} bytes")]
    TooLarge {
        /// Enforced ceiling in bytes.
        limit: u64,
    },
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

fn read_bytes_limited(path: &Path, limit: u64) -> Result<Option<Vec<u8>>, CatalogStoreError> {
    use std::io::Read as _;

    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(CatalogStoreError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    let mut bytes = Vec::new();
    let read = file
        .take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|source| CatalogStoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    if u64::try_from(read).unwrap_or(u64::MAX) > limit {
        return Err(CatalogStoreError::Json {
            path: path.to_path_buf(),
            source: CatalogJsonError::TooLarge { limit },
        });
    }
    Ok(Some(bytes))
}

fn read_bytes(path: &Path) -> Result<Option<Vec<u8>>, CatalogStoreError> {
    read_bytes_limited(path, MAX_CATALOG_BYTES)
}

fn reject_credential_headers(provider: &str, entry: &Value) -> Result<(), CatalogJsonError> {
    let Some(models) = entry.get("models").and_then(Value::as_array) else {
        return Ok(());
    };
    for (index, model) in models.iter().enumerate() {
        let Some(headers) = model.get("headers").and_then(Value::as_object) else {
            continue;
        };
        if let Some(header) = headers
            .keys()
            .find(|name| is_credential_header(name))
            .cloned()
        {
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

fn parse_document(path: &Path, bytes: &[u8]) -> Result<Map<String, Value>, CatalogStoreError> {
    let json = |source| CatalogStoreError::Json {
        path: path.to_path_buf(),
        source,
    };
    if bytes.is_empty() {
        return Ok(Map::new());
    }
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    let text = std::str::from_utf8(bytes).map_err(|_| json(CatalogJsonError::InvalidUtf8))?;
    let value =
        from_str::<Value>(text).map_err(|source| json(CatalogJsonError::Parse { source }))?;
    let Value::Object(raw) = value else {
        return Err(json(CatalogJsonError::NotAnObject));
    };
    for (provider, entry) in &raw {
        decode_entry(provider, entry).map_err(json)?;
    }
    Ok(raw)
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

    fn lock_error(&self, source: LockError) -> CatalogStoreError {
        CatalogStoreError::Lock {
            path: self.path.clone(),
            source,
        }
    }

    fn load_locked(
        &self,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(Map<String, Value>, FileLock), CatalogStoreError> {
        if cancelled() {
            return Err(self.lock_error(LockError::Cancelled));
        }
        create_file_if_missing(&self.path, "{}", Create::Private)
            .map_err(|source| self.io(source))?;
        let lock = FileLock::acquire_cancellable(&self.path, &self.lock_options, Some(cancelled))
            .map_err(|source| self.lock_error(source))?;
        let bytes = read_bytes(&self.path)?.unwrap_or_default();
        let raw = parse_document(&self.path, &bytes)?;
        Ok((raw, lock))
    }

    fn mutate(
        &self,
        cancelled: &dyn Fn() -> bool,
        edit: impl FnOnce(&mut Map<String, Value>),
    ) -> Result<(), CatalogStoreError> {
        let (mut raw, lock) = self.load_locked(cancelled)?;
        edit(&mut raw);
        let text = to_string_pretty_exact(&raw).map_err(|error| {
            self.io(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
        })?;
        if cancelled() {
            return Err(self.lock_error(LockError::Cancelled));
        }
        lock.verify().map_err(|source| self.lock_error(source))?;
        write_atomic(&self.path, &text, Create::Private).map_err(|source| self.io(source))
    }

    /// Reads one provider catalog. Missing and zero-length files are empty.
    ///
    /// # Errors
    /// Returns [`CatalogStoreError`] when the file cannot be accessed or
    /// locked, exceeds [`MAX_CATALOG_BYTES`], is not valid UTF-8/JSON, or any
    /// provider entry is malformed.
    /// Returns [`CatalogStoreError::Lock`] with [`LockError::Cancelled`]
    /// on cancellation before or during lock acquisition.
    pub fn read(
        &self,
        id: &str,
        cancelled: impl Fn() -> bool,
    ) -> Result<Option<ModelsStoreEntry>, CatalogStoreError> {
        let (raw, _lock) = self.load_locked(&cancelled)?;
        raw.get(id)
            .map(|entry| decode_entry(id, entry).map_err(|source| self.json(source)))
            .transpose()
    }

    /// Reads every provider entry in a single locked snapshot without creating
    /// a missing `models-store.json` file.
    ///
    /// # Errors
    /// Returns [`CatalogStoreError`] when the file cannot be accessed or
    /// locked, exceeds [`MAX_CATALOG_BYTES`], is not valid UTF-8/JSON, or any
    /// provider entry is malformed.
    /// Returns [`CatalogStoreError::Lock`] with [`LockError::Cancelled`]
    /// on cancellation before or during lock acquisition.
    pub fn read_all(
        &self,
        cancelled: impl Fn() -> bool,
    ) -> Result<std::collections::BTreeMap<String, ModelsStoreEntry>, CatalogStoreError> {
        if cancelled() {
            return Err(self.lock_error(LockError::Cancelled));
        }
        match std::fs::metadata(&self.path) {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(std::collections::BTreeMap::new());
            }
            Err(source) => return Err(self.io(source)),
        }
        let lock = FileLock::acquire_cancellable(&self.path, &self.lock_options, Some(&cancelled))
            .map_err(|source| self.lock_error(source))?;
        let bytes = read_bytes(&self.path)?.unwrap_or_default();
        drop(lock);
        let raw = parse_document(&self.path, &bytes)?;
        let mut out = std::collections::BTreeMap::new();
        for (provider, entry) in raw {
            let decoded = decode_entry(&provider, &entry).map_err(|source| self.json(source))?;
            out.insert(provider, decoded);
        }
        Ok(out)
    }

    /// Conditionally writes `next` for `id` only if the current persisted entry
    /// matches `expected` canonically. Returns `Ok(false)` without rewriting
    /// the file when a rival writer changed `id` since `expected` was observed.
    ///
    /// # Errors
    /// Returns [`CatalogStoreError`] when `next` is invalid, or when the
    /// document cannot be accessed, locked, validated, serialized, or written.
    pub fn revalidate(
        &self,
        id: &str,
        expected: Option<&ModelsStoreEntry>,
        next: &ModelsStoreEntry,
        cancelled: impl Fn() -> bool,
    ) -> Result<bool, CatalogStoreError> {
        let next_value = self.validate_entry(id, next)?;
        let expected_value = expected
            .map(|entry| {
                serde_json::to_value(entry)
                    .map_err(|source| self.json(CatalogJsonError::Serialize { source }))
            })
            .transpose()?;
        let (mut raw, lock) = self.load_locked(&cancelled)?;
        let current_value = raw
            .get(id)
            .map(|entry| {
                let decoded = decode_entry(id, entry).map_err(|source| self.json(source))?;
                serde_json::to_value(decoded)
                    .map_err(|source| self.json(CatalogJsonError::Serialize { source }))
            })
            .transpose()?;
        if current_value != expected_value {
            return Ok(false);
        }
        raw.insert(id.to_owned(), next_value);
        let text = to_string_pretty_exact(&raw).map_err(|error| {
            self.io(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
        })?;
        if cancelled() {
            return Err(self.lock_error(LockError::Cancelled));
        }
        lock.verify().map_err(|source| self.lock_error(source))?;
        write_atomic(&self.path, &text, Create::Private).map_err(|source| self.io(source))?;
        Ok(true)
    }

    fn validate_entry(
        &self,
        id: &str,
        entry: &ModelsStoreEntry,
    ) -> Result<Value, CatalogStoreError> {
        let value = serde_json::to_value(entry)
            .map_err(|source| self.json(CatalogJsonError::Serialize { source }))?;
        // The provider key adds a nesting level that only the text reader checks.
        let validation_document = std::collections::BTreeMap::from([(id, &value)]);
        let text = to_string_pretty_exact(&validation_document).map_err(|error| {
            self.io(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
        })?;
        parse_document(&self.path, text.as_bytes())?;
        Ok(value)
    }

    /// Writes one provider catalog, preserving every other provider entry in
    /// the document reloaded under the lock. The entry must be readable
    /// under its provider key before cancellation or file access is checked.
    ///
    /// # Errors
    /// Returns [`CatalogStoreError`] when the current document cannot be
    /// accessed, locked or validated, or when the replacement cannot be
    /// serialized or written. A failure never rewrites corrupt existing data.
    /// Returns [`CatalogStoreError::Lock`] with [`LockError::Cancelled`]
    /// on cancellation before atomic replacement. Once started, replacement finishes.
    pub fn write(
        &self,
        id: &str,
        entry: &ModelsStoreEntry,
        cancelled: impl Fn() -> bool,
    ) -> Result<(), CatalogStoreError> {
        let value = self.validate_entry(id, entry)?;
        self.mutate(&cancelled, |document| {
            document.insert(id.to_owned(), value);
        })
    }

    /// Deletes one provider catalog. Deleting an absent provider succeeds.
    ///
    /// # Errors
    /// Returns [`CatalogStoreError`] when the current document cannot be
    /// accessed, locked or validated, or when the replacement cannot be
    /// written.
    /// Returns [`CatalogStoreError::Lock`] with [`LockError::Cancelled`]
    /// on cancellation before atomic replacement. Once started, replacement finishes.
    pub fn delete(&self, id: &str, cancelled: impl Fn() -> bool) -> Result<(), CatalogStoreError> {
        self.mutate(&cancelled, |document| {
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

    #[cfg(unix)]
    fn mode(path: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt;

        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    fn empty_entry() -> ModelsStoreEntry {
        serde_json::from_value(serde_json::json!({
            "models": [],
            "checkedAt": 1
        }))
        .unwrap()
    }

    #[test]
    fn invalid_utf8_is_rejected_without_mutation() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        std::fs::write(&path, [0xef, 0xbf]).unwrap();
        let before = std::fs::read(&path).unwrap();
        let store = CatalogStore::new(&path);

        #[cfg(unix)]
        let original_mode = mode(&path);
        let error = store.read("alpha", || false).unwrap_err();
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
        let write_error = store.write("alpha", &empty_entry(), || false).unwrap_err();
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
        #[cfg(unix)]
        assert_eq!(mode(&path), original_mode);
    }

    #[test]
    fn lock_timeout_errors_without_mutation() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        std::fs::write(&path, "{}").unwrap();
        let real = std::fs::canonicalize(&path).unwrap();
        let lock = crate::storage::lock_path(&real);
        std::fs::create_dir(&lock).unwrap();
        let before = std::fs::read(&path).unwrap();
        let mut options = auth_lock_options();
        options.retry = RetryPolicy::Backoff {
            deadline: Duration::from_millis(50),
        };
        let store = CatalogStore::with_lock_options(&path, options);

        let error = store.write("alpha", &empty_entry(), || false).unwrap_err();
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
        assert!(lock.is_dir());

        // Cancel after the store preflight and the first acquisition attempt.
        let checks = std::cell::Cell::new(0);
        let cancelled = store
            .write("alpha", &empty_entry(), || {
                checks.set(checks.get() + 1);
                checks.get() > 2
            })
            .unwrap_err();
        assert!(
            matches!(
                cancelled,
                CatalogStoreError::Lock {
                    source: LockError::Cancelled,
                    ..
                }
            ),
            "{cancelled}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert!(lock.is_dir());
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

        assert!(store.read("alpha", || false).is_err());
        assert!(store.write("beta", &empty_entry(), || false).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    #[test]
    fn bom_only_is_rejected_without_mutation() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        std::fs::write(&path, [0xef, 0xbb, 0xbf]).unwrap();
        let before = std::fs::read(&path).unwrap();
        let store = CatalogStore::new(&path);

        assert!(store.read("alpha", || false).is_err());
        assert!(store.write("alpha", &empty_entry(), || false).is_err());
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

        store.write("alpha", &entry, || false).unwrap();
        store.write("beta", &empty_entry(), || false).unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains(&i64::MAX.to_string()), "{text}");
        assert!(text.contains(&i64::MIN.to_string()), "{text}");
        assert_eq!(store.read("alpha", || false).unwrap(), Some(entry));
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
            store.write("alpha", &empty_entry(), || false).unwrap();
            assert_eq!(store.read("alpha", || false).unwrap(), Some(empty_entry()));
        });
    }

    #[test]
    fn missing_relative_parent_is_created() {
        let temp = tempfile::tempdir().unwrap();
        with_working_directory(temp.path(), || {
            let path = Path::new("agent/models-store.json");
            let store = CatalogStore::new(path);
            assert_eq!(store.read("alpha", || false).unwrap(), None);
            #[cfg(unix)]
            assert_eq!(mode(path), 0o600);
            store.write("alpha", &empty_entry(), || false).unwrap();
            #[cfg(unix)]
            assert_eq!(mode(path), 0o600);
            assert_eq!(store.read("alpha", || false).unwrap(), Some(empty_entry()));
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
        store.write("neighbor", &empty_entry(), || false).unwrap();
        let before = std::fs::read(&path).unwrap();

        #[cfg(unix)]
        let original_mode = mode(&path);
        for cost in [f64::NAN, f64::INFINITY] {
            let entry = entry_with_input_cost(cost);
            let error = store.write("alpha", &entry, || false).unwrap_err();
            let schema = matches!(
                &error,
                CatalogStoreError::Json {
                    source: CatalogJsonError::Schema { provider, .. },
                    ..
                } if provider == "alpha"
            );
            assert!(schema, "cost {cost}: not a schema error: {error}");
            assert_eq!(std::fs::read(&path).unwrap(), before, "cost {cost}");
            #[cfg(unix)]
            assert_eq!(mode(&path), original_mode);
            assert_eq!(
                store.read("neighbor", || false).unwrap(),
                Some(empty_entry())
            );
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
        let too_deep = entry_with_nested_arrays(124);
        let pre_cancelled = store.write("alpha", &too_deep, || true).unwrap_err();
        assert!(
            matches!(
                pre_cancelled,
                CatalogStoreError::Json {
                    source: CatalogJsonError::Parse { .. },
                    ..
                }
            ),
            "expected a parse error before cancellation: {pre_cancelled}"
        );
        assert!(!path.exists());

        store.write("neighbor", &empty_entry(), || false).unwrap();
        let before = std::fs::read(&path).unwrap();
        let error = store.write("alpha", &too_deep, || false).unwrap_err();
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
        assert_eq!(
            store.read("neighbor", || false).unwrap(),
            Some(empty_entry())
        );

        let deepest_loadable = entry_with_nested_arrays(123);
        store.write("alpha", &deepest_loadable, || false).unwrap();
        assert_eq!(
            store.read("neighbor", || false).unwrap(),
            Some(empty_entry())
        );
        assert_eq!(
            store.read("alpha", || false).unwrap(),
            Some(deepest_loadable)
        );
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

            assert!(store.write("alpha", &entry, || false).is_err());
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "{}");

            let mut document = Map::new();
            document.insert(String::from("alpha"), serde_json::to_value(&entry).unwrap());
            std::fs::write(
                &path,
                to_string_pretty_exact(&Value::Object(document)).unwrap(),
            )
            .unwrap();
            assert!(store.read("alpha", || false).is_err());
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

            assert!(
                matches!(
                    store.write("alpha", &entry, || false),
                    Err(CatalogStoreError::Json {
                        source: CatalogJsonError::CredentialHeader { provider, header: rejected, .. },
                        ..
                    }) if provider == "alpha" && rejected == header
                ),
                "{header}"
            );
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "{}", "{header}");

            let mut document = Map::new();
            document.insert(String::from("alpha"), serde_json::to_value(&entry).unwrap());
            std::fs::write(
                &path,
                to_string_pretty_exact(&Value::Object(document)).unwrap(),
            )
            .unwrap();
            let before = std::fs::read(&path).unwrap();
            assert!(store.read("alpha", || false).is_err(), "{header}");
            assert!(
                store.write("beta", &empty_entry(), || false).is_err(),
                "{header}"
            );
            assert_eq!(std::fs::read(&path).unwrap(), before, "{header}");
        }

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        let store = CatalogStore::new(&path);
        let entry = entry_with_headers(serde_json::json!({
            "User-Agent": "catalog-test",
            "X-Title": "kept"
        }));
        store.write("alpha", &entry, || false).unwrap();
        let restored = store.read("alpha", || false).unwrap().unwrap();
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
            store.read("alpha", || false).map(|_| ()),
            store.read("beta", || false).map(|_| ()),
            store.write("beta", &empty_entry(), || false),
            store.delete("beta", || false),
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
        let error = store.read("alpha", || false).unwrap_err().to_string();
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

        store.write("beta", &empty_entry(), || false).unwrap();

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
        store_a.write("alpha", &empty_entry(), || false).unwrap();
        let before = std::fs::read(&path).unwrap();

        let calls = std::cell::Cell::new(0_usize);
        store_a
            .write("alpha", &replacement_entry(), || {
                calls.set(calls.get() + 1);
                false
            })
            .unwrap();
        let final_call = calls.get();
        assert!(final_call >= 3, "cancellation gates missing");
        std::fs::write(&path, &before).unwrap();

        let b_bytes = std::cell::RefCell::new(Vec::new());
        let gate_calls = std::cell::Cell::new(0_usize);
        let result = store_a.write("alpha", &replacement_entry(), || {
            let call = gate_calls.get() + 1;
            gate_calls.set(call);
            if call == final_call {
                let real = std::fs::canonicalize(&path).unwrap();
                crate::storage::set_epoch_time(&crate::storage::lock_path(&real)).unwrap();
                store_b.write("beta", &empty_entry(), || false).unwrap();
                *b_bytes.borrow_mut() = std::fs::read(&path).unwrap();
            }
            false
        });

        let error = result.unwrap_err();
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
                    Self::Write => store.write("alpha", &write_entry, cancelled),
                    Self::Delete => store.delete("alpha", cancelled),
                }
            }
        }

        for operation in [Operation::Write, Operation::Delete] {
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("models-store.json");
            let store = CatalogStore::new(&path);
            store.write("alpha", &empty_entry(), || false).unwrap();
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
            store.read("alpha", cancelled).map(|_| ()),
            store.write("alpha", &empty_entry(), cancelled),
            store.delete("alpha", cancelled),
        ] {
            assert!(matches!(
                result,
                Err(CatalogStoreError::Lock {
                    source: LockError::Cancelled,
                    ..
                })
            ));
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
        let result = CatalogStore::new(&path).write("alpha", &empty_entry(), || false);
        std::fs::set_permissions(temp.path(), std::fs::Permissions::from_mode(0o700)).unwrap();

        let error = result.unwrap_err();
        assert!(matches!(error, CatalogStoreError::Lock { .. }), "{error}");
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    #[test]
    fn read_all_missing_does_not_create_and_reads_multiple_providers() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        let store = CatalogStore::new(&path);
        assert!(store.read_all(|| false).unwrap().is_empty());
        assert!(!path.exists(), "read_all must not create a missing file");

        store.write("alpha", &empty_entry(), || false).unwrap();
        store.write("beta", &empty_entry(), || false).unwrap();
        let all = store.read_all(|| false).unwrap();
        assert_eq!(
            all.keys().map(String::as_str).collect::<Vec<_>>(),
            ["alpha", "beta"]
        );
    }

    #[test]
    fn read_bytes_limited_rejects_oversized_document() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        std::fs::write(&path, vec![b' '; 33]).unwrap();
        assert!(read_bytes_limited(&path, 33).unwrap().is_some());
        let error = read_bytes_limited(&path, 32).unwrap_err();
        assert!(matches!(
            error,
            CatalogStoreError::Json {
                source: CatalogJsonError::TooLarge { limit: 32 },
                ..
            }
        ));
    }

    #[test]
    fn revalidate_writes_on_match_and_preserves_bytes_on_rival_write() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models-store.json");
        let store = CatalogStore::new(&path);
        let initial = ModelsStoreEntry {
            checked_at: Some(1),
            ..empty_entry()
        };
        let next = ModelsStoreEntry {
            checked_at: Some(2),
            ..empty_entry()
        };
        let rival = ModelsStoreEntry {
            checked_at: Some(99),
            ..empty_entry()
        };
        assert!(store.revalidate("alpha", None, &initial, || false).unwrap());
        assert!(
            store
                .revalidate("alpha", Some(&initial), &next, || false)
                .unwrap()
        );
        assert_eq!(
            store.read("alpha", || false).unwrap().unwrap().checked_at,
            Some(2)
        );
        // Rival updates alpha; stale revalidate must return false and preserve bytes verbatim.
        store.write("alpha", &rival, || false).unwrap();
        let bytes_after_rival = std::fs::read(&path).unwrap();
        assert!(
            !store
                .revalidate("alpha", Some(&next), &initial, || false)
                .unwrap()
        );
        assert_eq!(std::fs::read(&path).unwrap(), bytes_after_rival);
    }
}
