//! Blocking `models-store.json` provider-catalog storage.

use std::path::{Path, PathBuf};

use ovo_ai::json::{from_str, to_string_pretty};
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

fn decode_entry(provider: &str, value: &Value) -> Result<ModelsStoreEntry, CatalogJsonError> {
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
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    if bytes.is_empty() {
        return Ok(Map::new());
    }
    let text =
        String::from_utf8(bytes.to_vec()).map_err(|_| json(CatalogJsonError::InvalidUtf8))?;
    let value =
        from_str::<Value>(&text).map_err(|source| json(CatalogJsonError::Parse { source }))?;
    let Value::Object(document) = value else {
        return Err(json(CatalogJsonError::NotAnObject));
    };
    for (provider, entry) in &document {
        decode_entry(provider, entry).map_err(json)?;
    }
    Ok(document)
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

    fn load_locked(&self) -> Result<(Map<String, Value>, FileLock), CatalogStoreError> {
        self.ensure_file()?;
        let lock = FileLock::acquire(&self.path, &self.lock_options).map_err(|source| {
            CatalogStoreError::Lock {
                path: self.path.clone(),
                source,
            }
        })?;
        let bytes = read_bytes(&self.path)
            .map_err(|source| self.io(source))?
            .unwrap_or_default();
        let document = parse_document(&self.path, &bytes)?;
        Ok((document, lock))
    }

    fn write_document(&self, document: &Map<String, Value>) -> Result<(), CatalogStoreError> {
        let text = to_string_pretty(&Value::Object(document.clone())).map_err(|error| {
            self.io(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
        })?;
        write_atomic(&self.path, &text, Create::Private).map_err(|source| self.io(source))
    }

    /// Reads one provider catalog. Missing and zero-length files are empty.
    ///
    /// # Errors
    /// Returns [`CatalogStoreError`] when the file cannot be accessed or
    /// locked, is not valid UTF-8/JSON, or any provider entry is malformed.
    pub fn read(&self, id: &str) -> Result<Option<ModelsStoreEntry>, CatalogStoreError> {
        let (document, _lock) = self.load_locked()?;
        document
            .get(id)
            .map(|value| decode_entry(id, value).map_err(|source| self.json(source)))
            .transpose()
    }

    /// Writes one provider catalog, preserving every other provider entry in
    /// the document reloaded under the lock.
    ///
    /// # Errors
    /// Returns [`CatalogStoreError`] when the current document cannot be
    /// accessed, locked or validated, or when the replacement cannot be
    /// serialized or written. A failure never rewrites corrupt existing data.
    pub fn write(&self, id: &str, entry: &ModelsStoreEntry) -> Result<(), CatalogStoreError> {
        let (mut document, _lock) = self.load_locked()?;
        let value = serde_json::to_value(entry)
            .map_err(|source| self.json(CatalogJsonError::Serialize { source }))?;
        document.insert(id.to_owned(), value);
        self.write_document(&document)
    }

    /// Deletes one provider catalog. Deleting an absent provider succeeds.
    ///
    /// # Errors
    /// Returns [`CatalogStoreError`] when the current document cannot be
    /// accessed, locked or validated, or when the replacement cannot be
    /// written.
    pub fn delete(&self, id: &str) -> Result<(), CatalogStoreError> {
        let (mut document, _lock) = self.load_locked()?;
        document.shift_remove(id);
        self.write_document(&document)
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
