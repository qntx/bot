//! Blocking `models-store.json` provider-catalog storage.

use std::path::{Path, PathBuf};

use ovo_ai::json::{from_str, to_string_pretty};
use ovo_ai::types::model::ModelsStoreEntry;
use serde_json::{Map, Value};

use crate::storage::{
    Create, DirMode, FileLock, LockError, LockOptions, auth_lock_options, ensure_dir, write_atomic,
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
            write_atomic(&self.path, "{}", Create::Private).map_err(|source| self.io(source))?;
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
