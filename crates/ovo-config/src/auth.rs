//! Blocking auth.json storage and API-key resolution.

use std::path::{Path, PathBuf};

use ovo_ai::auth::{
    ApiKeyCredential, Credential, CredentialInfo, Env, GrantChange, OAuthCredential, OverlayEnv,
    get_missing_config_value_env_var_names, is_command_config_value, parse_config_value_template,
    resolve_template,
};
use ovo_ai::json::{from_str, to_string_pretty_exact};
use secrecy::{ExposeSecret, SecretString};
use serde_json::{Map, Value};

use crate::storage::{
    Create, FileLock, LockError, LockOptions, auth_lock_options, create_file_if_missing,
    publish_atomic, read_text_strict,
};

mod pending;

/// OAuth usability for a point in time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum OAuthStatus {
    /// The token is outside the refresh window.
    Valid,
    /// The token is within five minutes of expiry.
    RefreshDue,
    /// The token is expired.
    Expired,
}

/// Computes upstream's five-minute OAuth refresh threshold.
#[must_use]
pub fn oauth_status(credential: &OAuthCredential, now_ms: f64) -> OAuthStatus {
    if now_ms >= credential.expires {
        OAuthStatus::Expired
    } else if now_ms + 300_000.0 >= credential.expires {
        OAuthStatus::RefreshDue
    } else {
        OAuthStatus::Valid
    }
}

fn io_error_text(source: &std::io::Error, path: &Path) -> String {
    if source.kind() == std::io::ErrorKind::PermissionDenied {
        return format!("EACCES: permission denied, open '{}'", path.display());
    }
    format!("failed to access auth file {}: {source}", path.display())
}

/// An auth store failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AuthStoreError {
    /// The lock-held change was rejected before writing.
    #[error("credential change rejected")]
    Rejected(#[from] ovo_ai::auth::AuthError),
    /// The document is not a JSON object.
    #[error("Invalid auth.json: expected an object")]
    NotAnObject {
        /// The auth file.
        path: PathBuf,
    },
    /// The document cannot be parsed.
    #[error("Failed to read auth.json: {source}")]
    Parse {
        /// The auth file.
        path: PathBuf,
        /// Parse error.
        #[source]
        source: ovo_ai::json::JsonError,
    },
    /// One entry is not a valid credential.
    #[error("Invalid auth.json credential for provider \"{provider}\"")]
    InvalidCredential {
        /// Provider id.
        provider: String,
    },
    /// Locking failed.
    #[error("failed to lock auth file {path}: {source}")]
    Lock {
        /// The auth file.
        path: PathBuf,
        /// Lock error.
        #[source]
        source: LockError,
    },
    /// File I/O failed.
    #[error("{}", io_error_text(.source, .path))]
    Io {
        /// The auth file.
        path: PathBuf,
        /// I/O error.
        #[source]
        source: std::io::Error,
    },
}

/// Blocking `auth.json` store. Values are returned unresolved.
pub struct AuthStore {
    path: PathBuf,
    lock_options: LockOptions,
    write_mode: Create,
}

impl std::fmt::Debug for AuthStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthStore")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

fn validate_credential(provider: &str, value: &Value) -> Result<(), AuthStoreError> {
    let invalid = || AuthStoreError::InvalidCredential {
        provider: provider.to_owned(),
    };
    let Some(object) = value.as_object() else {
        return Err(invalid());
    };
    let valid = match object.get("type").and_then(Value::as_str) {
        Some("api_key") => {
            object.get("key").is_none_or(Value::is_string)
                && object.get("env").is_none_or(|env| {
                    env.as_object()
                        .is_some_and(|env| env.values().all(Value::is_string))
                })
        }
        Some("oauth") => {
            object.get("access").is_some_and(Value::is_string)
                && object.get("refresh").is_some_and(Value::is_string)
                && object
                    .get("expires")
                    .and_then(Value::as_f64)
                    .is_some_and(f64::is_finite)
        }
        _ => false,
    };
    if valid { Ok(()) } else { Err(invalid()) }
}

fn credential(provider: &str, value: &Value) -> Result<Credential, AuthStoreError> {
    validate_credential(provider, value)?;
    serde_json::from_value(value.clone()).map_err(|_| AuthStoreError::InvalidCredential {
        provider: provider.to_owned(),
    })
}

fn replacement_preserving_existing_order(previous: Option<&Value>, serialized: Value) -> Value {
    match (previous, serialized) {
        (Some(Value::Object(previous)), Value::Object(mut serialized)) => {
            let mut ordered = Map::new();
            for key in previous.keys() {
                if let Some(entry) = serialized.shift_remove(key) {
                    ordered.insert(key.clone(), entry);
                }
            }
            for (key, entry) in serialized {
                ordered.insert(key, entry);
            }
            Value::Object(ordered)
        }
        (_, value) => value,
    }
}

pub(crate) fn parse_document(
    path: &Path,
    text: &str,
) -> Result<Map<String, Value>, AuthStoreError> {
    if text.is_empty() {
        return Ok(Map::new());
    }
    let value = from_str::<Value>(text).map_err(|source| AuthStoreError::Parse {
        path: path.to_path_buf(),
        source,
    })?;
    let Value::Object(document) = value else {
        return Err(AuthStoreError::NotAnObject {
            path: path.to_path_buf(),
        });
    };
    Ok(document)
}

pub(crate) fn read_credential(
    document: &Map<String, Value>,
    provider: &str,
) -> Result<Option<Credential>, AuthStoreError> {
    document
        .get(provider)
        .map(|value| credential(provider, value))
        .transpose()
}

pub(crate) fn list_credentials(
    document: &Map<String, Value>,
) -> Result<Vec<CredentialInfo>, AuthStoreError> {
    let mut out = Vec::new();
    for (provider, value) in document {
        let credential = credential(provider, value)?;
        out.push(CredentialInfo {
            provider_id: provider.clone(),
            type_: credential.type_tag(),
        });
    }
    Ok(out)
}

pub(crate) fn insert_credential(
    document: &mut Map<String, Value>,
    provider: &str,
    next: &Credential,
) -> Result<(), serde_json::Error> {
    let value = serde_json::to_value(next)?;
    let value = replacement_preserving_existing_order(document.get(provider), value);
    document.insert(provider.to_owned(), value);
    Ok(())
}

pub(crate) fn serialize_document(
    document: &Map<String, Value>,
) -> Result<String, ovo_ai::json::JsonError> {
    to_string_pretty_exact(document)
}

impl AuthStore {
    /// Creates a store for `path`.
    #[must_use]
    pub fn new(path: &Path) -> Self {
        Self {
            path: path.to_path_buf(),
            lock_options: auth_lock_options(),
            write_mode: Create::Private,
        }
    }

    /// Restrict replacement files to their owner, as required for runtime
    /// credential writes. Direct pi configuration edits retain the existing
    /// file mode. Both create new files privately.
    #[must_use]
    pub const fn owner_only(mut self) -> Self {
        self.write_mode = Create::OwnerOnly;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_lock_options(path: &Path, lock_options: LockOptions) -> Self {
        Self {
            lock_options,
            ..Self::new(path)
        }
    }

    fn io(&self, source: std::io::Error) -> AuthStoreError {
        AuthStoreError::Io {
            path: self.path.clone(),
            source,
        }
    }

    fn load_locked(&self) -> Result<(Map<String, Value>, FileLock), AuthStoreError> {
        // Creating the lock target must never replace another process's first write.
        create_file_if_missing(&self.path, "{}", Create::Private)
            .map_err(|source| self.io(source))?;
        let lock = FileLock::acquire(&self.path, &self.lock_options).map_err(|source| {
            AuthStoreError::Lock {
                path: self.path.clone(),
                source,
            }
        })?;
        let text = read_text_strict(&self.path)
            .map_err(|source| self.io(source))?
            .unwrap_or_default();
        let document = parse_document(&self.path, &text)?;
        Ok((document, lock))
    }

    fn verify(&self, lock: &FileLock) -> Result<(), AuthStoreError> {
        lock.verify().map_err(|source| AuthStoreError::Lock {
            path: self.path.clone(),
            source,
        })
    }

    fn write_document(
        &self,
        release: Option<&str>,
        document: &Map<String, Value>,
        lock: &FileLock,
    ) -> Result<(), AuthStoreError> {
        let text = serialize_document(document).map_err(|error| {
            self.io(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
        })?;
        let cleanup = release
            .map(|id| self.pending_cleanup(lock, id))
            .transpose()?
            .flatten();
        self.verify(lock)?;
        let published =
            publish_atomic(&self.path, &text, self.write_mode).map_err(|source| self.io(source))?;
        // The rename committed. Never report a rejected mutation after that
        // point. Retain the marker on uncertain durability or lock loss; a
        // later reservation reconciles stale markers by grant fingerprint.
        if let Some(path) = cleanup
            && published.directory_sync.is_ok()
            && lock.verify().is_ok()
        {
            drop(std::fs::remove_file(path));
        }
        Ok(())
    }

    /// Reads one unresolved credential.
    ///
    /// # Errors
    /// Returns an error when the file or credential is invalid or cannot be accessed.
    pub fn read(&self, provider: &str) -> Result<Option<Credential>, AuthStoreError> {
        let (document, _lock) = self.load_locked()?;
        read_credential(&document, provider)
    }

    /// Lists credential metadata in file order.
    ///
    /// # Errors
    /// Returns an error when the file or any credential is invalid or cannot be accessed.
    pub fn list(&self) -> Result<Vec<CredentialInfo>, AuthStoreError> {
        let (document, _lock) = self.load_locked()?;
        list_credentials(&document)
    }

    /// Whether a credential exists and is valid.
    ///
    /// # Errors
    /// Returns an error when the file or credential is invalid or cannot be accessed.
    pub fn has(&self, provider: &str) -> Result<bool, AuthStoreError> {
        Ok(self.read(provider)?.is_some())
    }

    /// Modifies one credential under the file lock. `f` runs with the
    /// lock held, so it is the only write serialization point shared
    /// with every process using this file. `None` writes nothing and
    /// resolves with the unchanged credential. An error from `f`
    /// propagates and nothing is written.
    ///
    /// # Errors
    /// Returns an error when the file or credential is invalid or
    /// cannot be accessed, or when `f` rejects.
    pub fn modify(
        &self,
        provider: &str,
        f: impl FnOnce(Option<Credential>) -> Result<Option<Credential>, AuthStoreError>,
    ) -> Result<Option<Credential>, AuthStoreError> {
        self.transact(provider, |current, _| f(current))
    }

    /// Run a locked change with a reservation for single-use grants. Call
    /// `reserve` after rechecking the credential, before dispatching. A failed
    /// exchange with an uncertain outcome leaves the reservation in place
    /// until grant replacement or removal, even across metadata edits.
    ///
    /// # Errors
    /// Returns a storage or callback error, including a pending reservation
    /// when the same generation might already have been consumed.
    pub fn transact(
        &self,
        provider: &str,
        f: impl FnOnce(
            Option<Credential>,
            &mut dyn FnMut() -> Result<(), AuthStoreError>,
        ) -> Result<Option<Credential>, AuthStoreError>,
    ) -> Result<Option<Credential>, AuthStoreError> {
        let (mut document, lock) = self.load_locked()?;
        let current = read_credential(&document, provider)?;
        let mut change = GrantChange::Edit;
        let mut reserve = || {
            self.reserve(&lock, provider, current.as_ref())?;
            change = GrantChange::Exchange;
            Ok(())
        };
        let result = f(current.clone(), &mut reserve);
        if let Err(AuthStoreError::Rejected(cause)) = &result
            && change.release_on_failure(cause)
        {
            self.release_unsent(&lock, provider)?;
        }
        let Some(next) = result? else {
            return Ok(current);
        };
        insert_credential(&mut document, provider, &next).map_err(|error| {
            self.io(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
        })?;
        let release = (!change.preserves_reservation(current.as_ref(), &next)).then_some(provider);
        self.write_document(release, &document, &lock)?;
        Ok(Some(next))
    }

    /// Stores one credential.
    ///
    /// # Errors
    /// Returns an error when the file cannot be written.
    pub fn set(&self, provider: &str, credential: Credential) -> Result<(), AuthStoreError> {
        self.modify(provider, |_| Ok(Some(credential)))?;
        Ok(())
    }

    /// Removes one credential, writing even when it was absent.
    ///
    /// # Errors
    /// Returns an error when the file cannot be written.
    pub fn remove(&self, provider: &str) -> Result<(), AuthStoreError> {
        let (mut document, lock) = self.load_locked()?;
        document.shift_remove(provider);
        self.write_document(Some(provider), &document, &lock)
    }
}

/// Where an API key came from.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KeySource {
    /// Runtime override.
    Runtime,
    /// Stored credential.
    Stored,
    /// models.json provider configuration.
    ModelsJson,
    /// A process environment variable.
    Environment(String),
}

/// API-key resolution input.
#[non_exhaustive]
pub struct KeyResolutionInput<'a> {
    /// Provider id used in diagnostics.
    pub provider_id: &'a str,
    /// Runtime key override.
    pub runtime_key: Option<&'a SecretString>,
    /// Stored credential.
    pub stored: Option<&'a Credential>,
    /// models.json apiKey template.
    pub models_json_key: Option<&'a str>,
    /// Provider environment variables in priority order.
    pub env_vars: &'a [&'a str],
    /// Current time in epoch milliseconds.
    pub now_ms: f64,
}

impl<'a> KeyResolutionInput<'a> {
    /// Creates input for a provider.
    #[must_use]
    pub const fn new(provider_id: &'a str) -> Self {
        Self {
            provider_id,
            runtime_key: None,
            stored: None,
            models_json_key: None,
            env_vars: &[],
            now_ms: 0.0,
        }
    }
    /// Sets the runtime key.
    #[must_use]
    pub const fn runtime_key(mut self, value: Option<&'a SecretString>) -> Self {
        self.runtime_key = value;
        self
    }
    /// Sets the stored credential.
    #[must_use]
    pub const fn stored(mut self, value: Option<&'a Credential>) -> Self {
        self.stored = value;
        self
    }
    /// Sets the models.json key template.
    #[must_use]
    pub const fn models_json_key(mut self, value: Option<&'a str>) -> Self {
        self.models_json_key = value;
        self
    }
    /// Sets provider environment variables.
    #[must_use]
    pub const fn env_vars(mut self, value: &'a [&'a str]) -> Self {
        self.env_vars = value;
        self
    }
    /// Sets the current time.
    #[must_use]
    pub const fn now_ms(mut self, value: f64) -> Self {
        self.now_ms = value;
        self
    }
}

impl std::fmt::Debug for KeyResolutionInput<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeyResolutionInput")
            .field("provider_id", &self.provider_id)
            .field("runtime_key", &self.runtime_key.map(|_| "<redacted>"))
            .field("stored", &self.stored)
            .field(
                "models_json_key",
                &self.models_json_key.map(|_| "<redacted>"),
            )
            .field("env_vars", &self.env_vars)
            .field("now_ms", &self.now_ms)
            .finish()
    }
}

/// Result of API-key resolution.
#[derive(Clone)]
#[non_exhaustive]
pub enum KeyResolution {
    /// A resolved key.
    Resolved {
        /// Secret key.
        key: SecretString,
        /// Key source.
        source: KeySource,
    },
    /// A command the caller may execute.
    Command {
        /// Secret command text.
        command: SecretString,
        /// Key source.
        source: KeySource,
    },
    /// A stored OAuth credential.
    OAuth {
        /// Secret access token.
        access: SecretString,
        /// Expiry in epoch milliseconds.
        expires_ms: f64,
        /// OAuth freshness state.
        status: OAuthStatus,
    },
    /// A template could not be resolved.
    Unresolved {
        /// Template source.
        source: KeySource,
        /// Missing variable names.
        missing: Vec<String>,
    },
    /// No credential or environment key exists.
    Missing,
}

impl PartialEq for KeyResolution {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Resolved { key: a, source: sa }, Self::Resolved { key: b, source: sb }) => {
                a.expose_secret() == b.expose_secret() && sa == sb
            }
            (
                Self::Command {
                    command: a,
                    source: sa,
                },
                Self::Command {
                    command: b,
                    source: sb,
                },
            ) => a.expose_secret() == b.expose_secret() && sa == sb,
            (
                Self::OAuth {
                    access: a,
                    expires_ms: ea,
                    status: ta,
                },
                Self::OAuth {
                    access: b,
                    expires_ms: eb,
                    status: tb,
                },
            ) => a.expose_secret() == b.expose_secret() && ea == eb && ta == tb,
            (
                Self::Unresolved {
                    source: sa,
                    missing: ma,
                },
                Self::Unresolved {
                    source: sb,
                    missing: mb,
                },
            ) => sa == sb && ma == mb,
            (Self::Missing, Self::Missing) => true,
            _ => false,
        }
    }
}

impl std::fmt::Debug for KeyResolution {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Resolved { source, .. } => f
                .debug_struct("Resolved")
                .field("key", &"<redacted>")
                .field("source", source)
                .finish(),
            Self::Command { source, .. } => f
                .debug_struct("Command")
                .field("command", &"<redacted>")
                .field("source", source)
                .finish(),
            Self::OAuth {
                expires_ms, status, ..
            } => f
                .debug_struct("OAuth")
                .field("access", &"<redacted>")
                .field("expires_ms", expires_ms)
                .field("status", status)
                .finish(),
            Self::Unresolved { source, missing } => f
                .debug_struct("Unresolved")
                .field("source", source)
                .field("missing", missing)
                .finish(),
            Self::Missing => f.write_str("Missing"),
        }
    }
}

fn resolve_value(raw: &str, env: &dyn Env, source: KeySource) -> KeyResolution {
    if is_command_config_value(raw) {
        return KeyResolution::Command {
            command: SecretString::from(raw[1..].to_owned()),
            source,
        };
    }
    let missing = get_missing_config_value_env_var_names(raw, env);
    if !missing.is_empty() {
        return KeyResolution::Unresolved { source, missing };
    }
    match resolve_template(&parse_config_value_template(raw), env) {
        Some(key) => KeyResolution::Resolved {
            key: SecretString::from(key),
            source,
        },
        None => KeyResolution::Unresolved {
            source,
            missing: Vec::new(),
        },
    }
}

fn environment_key<'a>(
    env: &dyn Env,
    names: impl IntoIterator<Item = &'a str>,
    source: KeySource,
) -> KeyResolution {
    for name in names {
        if let Some(key) = ovo_ai::auth::env_get(env, name) {
            return KeyResolution::Resolved {
                key: SecretString::from(key),
                source,
            };
        }
    }
    KeyResolution::Missing
}

/// Resolves API-key input in upstream runtime/stored/models/env order.
#[must_use]
#[expect(
    clippy::excessive_nesting,
    reason = "the upstream resolution order is a single decision chain"
)]
pub fn resolve_api_key(input: &KeyResolutionInput<'_>, env: &dyn Env) -> KeyResolution {
    if let Some(key) = input.runtime_key {
        return KeyResolution::Resolved {
            key: key.clone(),
            source: KeySource::Runtime,
        };
    }
    if let Some(stored) = input.stored {
        match stored {
            Credential::OAuth(oauth) => {
                return KeyResolution::OAuth {
                    access: oauth.access.clone(),
                    expires_ms: oauth.expires,
                    status: oauth_status(oauth, input.now_ms),
                };
            }
            Credential::ApiKey(ApiKeyCredential { key, env: overlay }) => {
                if let Some(key) = key.as_ref().filter(|key| !key.expose_secret().is_empty()) {
                    let raw = key.expose_secret();
                    if let Some(overlay) = overlay {
                        let overlay_env = OverlayEnv::new(overlay, env);
                        return resolve_value(raw, &overlay_env, KeySource::Stored);
                    }
                    return resolve_value(raw, env, KeySource::Stored);
                }
                return environment_key(env, input.env_vars.iter().copied(), KeySource::Stored);
            }
            _ => return KeyResolution::Missing,
        }
    }
    if let Some(raw) = input.models_json_key {
        return resolve_value(raw, env, KeySource::ModelsJson);
    }
    for name in input.env_vars {
        if let Some(key) = ovo_ai::auth::env_get(env, name) {
            return KeyResolution::Resolved {
                key: SecretString::from(key),
                source: KeySource::Environment((*name).to_owned()),
            };
        }
    }
    KeyResolution::Missing
}

/// Display of an unresolved models.json template as upstream request auth.
#[must_use]
pub fn models_key_error(provider_id: &str, missing: &[String]) -> String {
    let noun = if missing.len() == 1 {
        "variable"
    } else {
        "variables"
    };
    format!(
        "Failed to resolve API key for provider \"{provider_id}\" from environment {noun}: {}",
        missing.join(", ")
    )
}

#[cfg(test)]
#[expect(clippy::panic, reason = "test assertions fail by panicking")]
#[allow(
    clippy::unwrap_used,
    clippy::disallowed_methods,
    reason = "blocking lock tests use unwrap and synchronous sleeps"
)]
mod tests {
    use std::time::Duration;

    use ovo_ai::auth::MapEnv;

    use super::*;
    use crate::storage::{RetryPolicy, auth_lock_options};

    fn oauth(expires: f64) -> OAuthCredential {
        OAuthCredential {
            access: SecretString::from("access-secret"),
            refresh: SecretString::from("refresh-secret"),
            expires,
            extra: Map::new(),
            key_order: Vec::new(),
        }
    }

    #[test]
    fn oauth_modify_refuses_undecodable_files() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("auth.json");
        let marker = format!("marker-{}", std::process::id());
        let mut bytes =
            format!(r#"{{"other":{{"type":"api_key","key":"{marker}"}}}}"#).into_bytes();
        bytes.push(0xff);
        std::fs::write(&path, &bytes).unwrap();
        let permissions = std::fs::metadata(&path).unwrap().permissions();
        let store = AuthStore::new(&path);
        for error in [
            store.read("other").unwrap_err(),
            store.set("p", Credential::OAuth(oauth(1.0))).unwrap_err(),
        ] {
            let mut cause: Option<&dyn std::error::Error> = Some(&error);
            while let Some(err) = cause {
                let text = format!("{err:?} {err}");
                assert!(
                    !text.contains(&marker) && !text.contains(&format!("{bytes:?}")),
                    "credential bytes retained"
                );
                cause = err.source();
            }
        }
        assert_eq!(std::fs::metadata(&path).unwrap().permissions(), permissions);
        assert_eq!(std::fs::read(path).unwrap(), bytes);
    }

    #[test]
    fn oauth_invalid_marker_refuses_edits_before_commit() {
        use sha2::{Digest as _, Sha256};
        for remove in [true, false] {
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("auth.json");
            let store = AuthStore::new(&path).owner_only();
            store.set("p", Credential::OAuth(oauth(0.0))).unwrap();
            let before = std::fs::read(&path).unwrap();
            let permissions = std::fs::metadata(&path).unwrap().permissions();
            let marker = temp.path().join(format!(
                "auth.json.oauth-{:x}.pending",
                Sha256::digest(b"p")
            ));
            std::fs::create_dir(&marker).unwrap();
            let result = if remove {
                store.remove("p")
            } else {
                let mut replacement = oauth(1.0);
                replacement.refresh = "new-grant".into();
                store.set("p", Credential::OAuth(replacement))
            };
            assert!(result.is_err(), "invalid marker accepted");
            assert!(
                std::fs::read(&path).unwrap() == before,
                "failed edit committed"
            );
            assert_eq!(std::fs::metadata(&path).unwrap().permissions(), permissions);
            assert!(marker.is_dir(), "invalid marker removed");
        }
    }

    #[test]
    fn oauth_failed_commit_keeps_the_reservation() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("auth.json");
        let store = AuthStore::new(&path).owner_only();
        store.set("p", Credential::OAuth(oauth(0.0))).unwrap();
        let before = std::fs::read(&path).unwrap();
        let result = store.transact("p", |_, reserve| {
            reserve()?;
            Ok(Some(Credential::OAuth(oauth(f64::NAN))))
        });
        assert!(result.is_err(), "serialized an unusable credential");
        assert_eq!(std::fs::read(&path).unwrap(), before);
        let marker = std::fs::read_dir(temp.path())
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|file| file.extension().is_some_and(|ext| ext == "pending"))
            .expect("pending generation");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            assert_eq!(
                std::fs::metadata(&marker).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        let reopened = AuthStore::new(&path);
        let retry = || {
            reopened.transact("p", |_, reserve| {
                reserve()?;
                Ok(None)
            })
        };
        assert!(matches!(
            retry(),
            Err(AuthStoreError::Rejected(
                ovo_ai::auth::AuthError::RefreshPending
            ))
        ));
        std::fs::write(&marker, "truncated").unwrap();
        assert!(matches!(retry(), Err(AuthStoreError::Io { .. })));
        assert_eq!(std::fs::read(&path).unwrap(), before);
        reopened.remove("p").unwrap();
        assert!(!marker.exists(), "logout must clear the pending grant");
    }

    #[test]
    fn oauth_replacement_is_private_and_preserves_integers() {
        #[cfg(unix)]
        use std::os::unix::fs::PermissionsExt;
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("auth.json");
        let original = serde_json::json!({"other": {"type":"oauth", "access":"a", "refresh":"r", "expires":1, "ids":[i64::MIN, u64::MAX, 9_007_199_254_740_993_u64]}});
        std::fs::write(&path, to_string_pretty_exact(&original).unwrap()).unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let store = AuthStore::new(&path).owner_only();
        store.set("p", Credential::OAuth(oauth(1.0))).unwrap();
        let updated: Value = from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(updated.get("other"), original.get("other"));
        #[cfg(unix)]
        assert_eq!(
            std::fs::metadata(path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[test]
    fn oauth_status_table() {
        let credential = oauth(400_000.0);
        for (now, expected) in [
            (0.0, OAuthStatus::Valid),
            (99_999.999, OAuthStatus::Valid),
            (100_000.0, OAuthStatus::RefreshDue),
            (399_999.999, OAuthStatus::RefreshDue),
            (400_000.0, OAuthStatus::Expired),
        ] {
            assert_eq!(oauth_status(&credential, now), expected, "now {now}");
        }
    }

    #[test]
    fn keyless_credential_uses_process_env_not_credential_env_or_models() {
        let mut overlay = Map::new();
        overlay.insert(String::from("P_KEY"), Value::from("overlay-secret"));
        let credential = Credential::ApiKey(ApiKeyCredential {
            key: None,
            env: Some(overlay),
        });
        let env = MapEnv::new([(String::from("P_KEY"), String::from("process-secret"))]);
        let input = KeyResolutionInput::new("p")
            .stored(Some(&credential))
            .models_json_key(Some("models-secret"))
            .env_vars(&["P_KEY"]);
        let KeyResolution::Resolved { key, source } = resolve_api_key(&input, &env) else {
            panic!("expected resolved key");
        };
        assert_eq!(key.expose_secret(), "process-secret");
        assert_eq!(source, KeySource::Stored);

        let empty_key = Credential::ApiKey(ApiKeyCredential {
            key: Some(SecretString::from("")),
            env: None,
        });
        let empty_input = KeyResolutionInput::new("p")
            .stored(Some(&empty_key))
            .env_vars(&["P_KEY"]);
        let KeyResolution::Resolved {
            key: empty_env_key,
            source: empty_source,
        } = resolve_api_key(&empty_input, &env)
        else {
            panic!("expected resolved key");
        };
        assert_eq!(empty_env_key.expose_secret(), "process-secret");
        assert_eq!(empty_source, KeySource::Stored);
    }

    #[test]
    fn command_resolution_strips_the_shell_marker_and_error_pluralizes() {
        let input = KeyResolutionInput::new("p").models_json_key(Some("!printf key"));
        let env = MapEnv::new([]);
        let KeyResolution::Command { command, .. } = resolve_api_key(&input, &env) else {
            panic!("expected command");
        };
        assert_eq!(command.expose_secret(), "printf key");
        assert_eq!(
            models_key_error("p", &[String::from("A"), String::from("B")]),
            "Failed to resolve API key for provider \"p\" from environment variables: A, B"
        );
    }

    #[test]
    fn debug_and_display_redact_secrets() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("auth.json");
        std::fs::write(
            &path,
            r#"{"api":{"type":"api_key","key":"api-secret"},"oauth":{"type":"oauth","access":"access-secret","refresh":"refresh-secret","expires":1}}"#,
        )
        .unwrap();
        let store = AuthStore::new(&path);
        let api = store.read("api").unwrap().unwrap();
        let oauth_credential = store.read("oauth").unwrap().unwrap();
        let input = KeyResolutionInput::new("provider").stored(Some(&api));
        let resolutions = [
            KeyResolution::Resolved {
                key: SecretString::from("resolved-secret"),
                source: KeySource::Runtime,
            },
            KeyResolution::Command {
                command: SecretString::from("command-secret"),
                source: KeySource::Stored,
            },
            KeyResolution::OAuth {
                access: SecretString::from("oauth-secret"),
                expires_ms: 1.0,
                status: OAuthStatus::Valid,
            },
            KeyResolution::Unresolved {
                source: KeySource::ModelsJson,
                missing: vec![String::from("MISSING")],
            },
            KeyResolution::Missing,
        ];
        let parse = from_str::<Value>("{").unwrap_err();
        let errors = [
            AuthStoreError::NotAnObject { path: path.clone() },
            AuthStoreError::Parse {
                path: path.clone(),
                source: parse,
            },
            AuthStoreError::InvalidCredential {
                provider: String::from("provider"),
            },
            AuthStoreError::Lock {
                path: path.clone(),
                source: LockError::Held {
                    lock: path.with_extension("lock"),
                },
            },
            AuthStoreError::Io {
                path: path.clone(),
                source: std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied"),
            },
        ];
        let mut formatted = format!("{store:?} {api:?} {oauth_credential:?} {input:?}");
        for resolution in &resolutions {
            use std::fmt::Write as _;
            write!(formatted, " {resolution:?}").unwrap();
        }
        for error in &errors {
            use std::fmt::Write as _;
            write!(formatted, " {error:?} {error}").unwrap();
        }
        for secret in [
            "api-secret",
            "access-secret",
            "refresh-secret",
            "resolved-secret",
            "command-secret",
            "oauth-secret",
        ] {
            assert!(!formatted.contains(secret), "leaked {secret}: {formatted}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn creates_private_file_and_directory() {
        use std::os::unix::fs::PermissionsExt;
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join("agent");
        let path = dir.join("auth.json");
        let store = AuthStore::new(&path);
        assert_eq!(store.list().unwrap().len(), 0);
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
    }

    #[cfg(unix)]
    #[test]
    fn read_only_file_is_refused_and_unchanged() {
        use std::os::unix::fs::PermissionsExt;
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("auth.json");
        std::fs::write(&path, "{}").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o400)).unwrap();
        let store = AuthStore::new(&path);
        assert!(
            store
                .set(
                    "p",
                    Credential::ApiKey(ApiKeyCredential {
                        key: None,
                        env: None
                    })
                )
                .is_err()
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{}");
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o400
        );
    }

    #[cfg(unix)]
    #[derive(Clone, Copy, Debug)]
    enum ResumeOrder {
        AfterBRelease,
        BeforeBRelease,
    }

    #[cfg(unix)]
    fn takeover<'scope>(order: ResumeOrder, scope: &'scope std::thread::Scope<'scope, '_>) {
        use std::sync::mpsc;

        const WAIT: Duration = Duration::from_secs(5);

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("auth.json");
        let store_a = AuthStore::new(&path);
        let store_b = AuthStore::new(&path);
        let key = |name: &str| {
            Credential::ApiKey(ApiKeyCredential {
                key: Some(SecretString::from(name)),
                env: None,
            })
        };
        let expected = ovo_ai::json::to_string_pretty(&serde_json::json!({
            "second": {"type": "api_key", "key": "$SECOND"}
        }))
        .unwrap();

        let pause_b = |store: AuthStore, lock| {
            let (ready_tx, ready_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            let publish = move |_| {
                ready_tx.send(()).unwrap();
                release_rx.recv_timeout(WAIT).unwrap();
                Ok(Some(key("$SECOND")))
            };
            let writer = scope.spawn(move || store.modify("second", publish));
            if let Err(error) = ready_rx.recv_timeout(WAIT) {
                drop(release_tx);
                writer.join().unwrap().unwrap();
                panic!("B never signalled readiness: {error}");
            }
            (writer, release_tx, lock)
        };

        let mut paused = None;
        let mut snapshot = Vec::new();
        let result = store_a.modify("first", |_| {
            let lock = crate::storage::lock_path(&std::fs::canonicalize(&path).unwrap());
            crate::storage::set_epoch_time(&lock).unwrap();
            match order {
                ResumeOrder::AfterBRelease => store_b.set("second", key("$SECOND")).unwrap(),
                ResumeOrder::BeforeBRelease => paused = Some(pause_b(store_b, lock)),
            }
            snapshot = std::fs::read(&path).unwrap();
            Ok(Some(key("$FIRST")))
        });

        assert_eq!(
            std::fs::read(&path).unwrap(),
            snapshot,
            "A wrote in {order:?}"
        );
        if let Some((writer, release, lock)) = paused {
            assert!(lock.is_dir(), "A removed B's lock");
            let released = release.send(());
            writer.join().unwrap().unwrap();
            released.unwrap();
        }

        let error = result.unwrap_err();
        assert!(
            matches!(
                error,
                AuthStoreError::Lock {
                    source: LockError::Lost { .. },
                    ..
                }
            ),
            "not a lost-lock error in {order:?}: {error:?}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), expected.as_bytes());
        store_a.set("next", key("$NEXT")).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn writer_that_lost_its_lock_keeps_the_new_bytes() {
        for order in [ResumeOrder::AfterBRelease, ResumeOrder::BeforeBRelease] {
            std::thread::scope(|scope| takeover(order, scope));
        }
    }

    #[test]
    fn threads_wait_for_the_lock() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("auth.json");
        std::fs::write(&path, "{}").unwrap();
        let lock_path = path.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let holder = std::thread::spawn(move || {
            let lock = FileLock::acquire(&lock_path, &auth_lock_options()).unwrap();
            tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(300));
            drop(lock);
        });
        rx.recv().unwrap();
        let store = AuthStore::new(&path);
        store
            .set(
                "p",
                Credential::ApiKey(ApiKeyCredential {
                    key: None,
                    env: None,
                }),
            )
            .unwrap();
        holder.join().unwrap();
        assert!(store.has("p").unwrap());
    }

    #[test]
    fn processes_wait_for_the_lock() {
        if std::env::var_os("OVO_AUTH_LOCK_CHILD").is_some() {
            let path = PathBuf::from(std::env::var("OVO_AUTH_LOCK_PATH").unwrap());
            std::fs::write(&path, "{}").unwrap();
            let _lock = FileLock::acquire(&path, &auth_lock_options()).unwrap();
            std::fs::write(std::env::var("OVO_AUTH_LOCK_READY").unwrap(), "").unwrap();
            std::thread::sleep(Duration::from_millis(
                std::env::var("OVO_AUTH_LOCK_HOLD_MS")
                    .unwrap()
                    .parse()
                    .unwrap(),
            ));
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("auth.json");
        let ready = temp.path().join("ready");
        let exe = std::env::current_exe().unwrap();
        let mut child = std::process::Command::new(exe)
            .arg("auth::tests::processes_wait_for_the_lock")
            .arg("--exact")
            .arg("--test-threads=1")
            .env("OVO_AUTH_LOCK_CHILD", "1")
            .env("OVO_AUTH_LOCK_PATH", &path)
            .env("OVO_AUTH_LOCK_READY", &ready)
            .env("OVO_AUTH_LOCK_HOLD_MS", "400")
            .spawn()
            .unwrap();
        for _ in 0..100 {
            if ready.exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(ready.exists(), "child did not acquire the lock");
        let store = AuthStore::new(&path);
        store
            .set(
                "p",
                Credential::ApiKey(ApiKeyCredential {
                    key: None,
                    env: None,
                }),
            )
            .unwrap();
        assert!(child.wait().unwrap().success());
        assert!(store.has("p").unwrap());
    }

    #[test]
    fn process_lock_past_deadline_errors() {
        if std::env::var_os("OVO_AUTH_LOCK_DEADLINE_CHILD").is_some() {
            let path = PathBuf::from(std::env::var("OVO_AUTH_LOCK_PATH").unwrap());
            std::fs::write(&path, "{}").unwrap();
            let _lock = FileLock::acquire(&path, &auth_lock_options()).unwrap();
            std::fs::write(std::env::var("OVO_AUTH_LOCK_READY").unwrap(), "").unwrap();
            std::thread::sleep(Duration::from_millis(500));
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("auth.json");
        let ready = temp.path().join("ready");
        let exe = std::env::current_exe().unwrap();
        let mut child = std::process::Command::new(exe)
            .arg("auth::tests::process_lock_past_deadline_errors")
            .arg("--exact")
            .arg("--test-threads=1")
            .env("OVO_AUTH_LOCK_DEADLINE_CHILD", "1")
            .env("OVO_AUTH_LOCK_PATH", &path)
            .env("OVO_AUTH_LOCK_READY", &ready)
            .spawn()
            .unwrap();
        for _ in 0..100 {
            if ready.exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(ready.exists(), "child did not acquire the lock");
        let mut options = auth_lock_options();
        options.retry = RetryPolicy::Backoff {
            deadline: Duration::from_millis(100),
        };
        let store = AuthStore::with_lock_options(&path, options);
        assert!(
            store
                .set(
                    "p",
                    Credential::ApiKey(ApiKeyCredential {
                        key: None,
                        env: None
                    })
                )
                .is_err()
        );
        assert!(child.wait().unwrap().success());
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_auth_path_waits_for_the_real_file_lock() {
        let temp = tempfile::tempdir().unwrap();
        let real = temp.path().join("auth.json");
        let alias = temp.path().join("alias.json");
        std::fs::write(&real, "{}").unwrap();
        std::os::unix::fs::symlink(&real, &alias).unwrap();
        let lock = FileLock::acquire(&real, &auth_lock_options()).unwrap();
        let store = AuthStore::new(&alias);
        let worker = std::thread::spawn(move || {
            store.set(
                "p",
                Credential::ApiKey(ApiKeyCredential {
                    key: None,
                    env: None,
                }),
            )
        });
        std::thread::sleep(Duration::from_millis(150));
        assert!(
            !worker.is_finished(),
            "alias write did not wait for the real lock"
        );
        drop(lock);
        worker.join().unwrap().unwrap();
        assert!(AuthStore::new(&real).has("p").unwrap());
    }
}
