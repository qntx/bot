// Ported from earendil-works/pi packages/coding-agent/src/core/auth-storage.ts (MIT).
//! Blocking auth.json storage and API-key resolution.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::Range;
use std::path::{Path, PathBuf};

use ovo_ai::auth::{
    ApiKeyCredential, Credential, CredentialInfo, Env, GrantReservation, OAuthCredential,
    OverlayEnv, TemplatePart, env_get, is_command_config_value, parse_config_value_template,
};
use ovo_ai::json::to_string_pretty_exact;
use secrecy::{ExposeSecret, SecretString};
use serde_json::{Map, Value};
use sha2::{Digest as _, Sha256};

use crate::storage::{
    Create, FileLock, LockError, LockOptions, auth_lock_options, check_writable,
    create_file_if_missing, read_text_strict, write_atomic,
};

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
        source: serde_json::Error,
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
/// First access creates a private file without replacing an existing entry.
/// Invalid UTF-8 is rejected before any credential is read or rewritten.
#[derive(Clone)]
pub struct AuthStore {
    path: PathBuf,
    lock_options: LockOptions,
    writes: Create,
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
    // Repairing lone surrogates could merge distinct provider keys on rewrite.
    let value = serde_json::from_str::<Value>(text).map_err(|source| AuthStoreError::Parse {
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

/// Maximum size accepted by [`AuthStore::read_only_snapshot`] (4 MiB).
pub const MAX_READ_ONLY_AUTH_BYTES: usize = 4 * 1024 * 1024;

/// Validated, in-memory snapshot of `auth.json` loaded without creating files,
/// acquiring locks, or executing configured commands.
#[derive(Clone, Debug)]
pub struct AuthSnapshot {
    entries: Vec<(String, Credential)>,
}

impl AuthSnapshot {
    /// An empty snapshot representing a missing `auth.json`.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Look up one provider credential by exact id.
    #[must_use]
    pub fn get(&self, provider: &str) -> Option<&Credential> {
        self.entries
            .iter()
            .find(|(id, _)| id == provider)
            .map(|(_, value)| value)
    }

    /// List credential metadata in file order.
    #[must_use]
    pub fn list(&self) -> Vec<CredentialInfo> {
        self.entries
            .iter()
            .map(|(provider_id, value)| CredentialInfo {
                provider_id: provider_id.clone(),
                type_: value.type_tag(),
            })
            .collect()
    }

    /// Whether the snapshot contains no credentials.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl AuthStore {
    /// Creates a store for `path`.
    #[must_use]
    pub fn new(path: &Path) -> Self {
        Self {
            path: path.to_path_buf(),
            lock_options: auth_lock_options(),
            writes: Create::Private,
        }
    }

    /// Restrict replacements to the owner before writing runtime secrets.
    /// The default config editor preserves existing file modes like pi.
    pub const fn restrict_writes_to_owner(&mut self) {
        self.writes = Create::OwnerOnly;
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

    fn verify_lock(&self, lock: &FileLock) -> Result<(), AuthStoreError> {
        lock.verify().map_err(|source| AuthStoreError::Lock {
            path: self.path.clone(),
            source,
        })
    }

    fn write_document(
        &self,
        document: &Map<String, Value>,
        lock: &FileLock,
    ) -> Result<(), AuthStoreError> {
        let text = serialize_document(document).map_err(|error| {
            self.io(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
        })?;
        self.verify_lock(lock)?;
        write_atomic(&self.path, &text, self.writes).map_err(|source| self.io(source))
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
        self.transaction(provider, |current, _| f(current))
    }

    fn reserve_grant(
        &self,
        lock: &FileLock,
        path: &Path,
        grant: &OAuthCredential,
    ) -> Result<GrantReservation, AuthStoreError> {
        use std::io::Read as _;

        self.verify_lock(lock)?;
        let generation = Sha256::digest(grant.refresh.expose_secret());
        match std::fs::File::open(path) {
            Ok(file) => {
                let mut record = Vec::new();
                // Read one byte past the hex digest so trailing data fails closed.
                file.take(65)
                    .read_to_end(&mut record)
                    .map_err(|source| self.io(source))?;
                let mut previous = [0; 32];
                hex::decode_to_slice(record, &mut previous)
                    .map_err(|_| self.io(std::io::ErrorKind::InvalidData.into()))?;
                if previous == generation.as_slice() {
                    return Ok(GrantReservation::Pending);
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(self.io(error)),
        }
        write_atomic(path, &hex::encode(generation), Create::OwnerOnly)
            .map_err(|source| self.io(source))?;
        self.verify_lock(lock)?;
        Ok(GrantReservation::Acquired)
    }

    /// Run a modification with a durable dispatch barrier.
    ///
    /// Reserve a single-use grant immediately before spending it. Until the
    /// replacement commits, failure or interruption leaves `auth.json`
    /// unchanged and the reserved grant blocked. A new login with a different
    /// grant can proceed without replaying the previous attempt.
    ///
    /// # Errors
    /// Returns a store error on refusal to read, reserve or commit, or callback rejection.
    pub fn transaction(
        &self,
        provider: &str,
        f: impl FnOnce(
            Option<Credential>,
            &mut dyn FnMut(&OAuthCredential) -> Result<GrantReservation, AuthStoreError>,
        ) -> Result<Option<Credential>, AuthStoreError>,
    ) -> Result<Option<Credential>, AuthStoreError> {
        let (mut document, lock) = self.load_locked()?;
        let current = read_credential(&document, provider)?;
        // A runtime callback may spend the only refresh grant.
        if self.writes == Create::OwnerOnly {
            check_writable(&self.path).map_err(|source| self.io(source))?;
        }
        let mut pending = None;
        let mut reserve = |grant: &OAuthCredential| {
            // The canonical lock path also unifies symlink aliases. Keep one
            // private fingerprint per provider, never the raw grant or ID.
            let path = lock
                .path()
                .with_extension(format!("pending-{}", hex::encode(Sha256::digest(provider))));
            let reservation = self.reserve_grant(&lock, &path, grant)?;
            if reservation == GrantReservation::Acquired {
                pending = Some(path);
            }
            Ok(reservation)
        };
        let Some(next) = f(current.clone(), &mut reserve)? else {
            return Ok(current);
        };
        insert_credential(&mut document, provider, &next).map_err(|error| {
            self.io(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
        })?;
        self.write_document(&document, &lock)?;
        if let Some(path) = pending {
            self.verify_lock(&lock)?;
            std::fs::remove_file(path).map_err(|source| self.io(source))?;
        }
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

    /// Reads and validates `auth.json` without creating directories, files,
    /// or lockfiles. A missing file yields an empty snapshot. Enforces strict
    /// UTF-8 and [`MAX_READ_ONLY_AUTH_BYTES`].
    ///
    /// # Errors
    /// Returns an error when the file exceeds the size cap, contains invalid
    /// UTF-8, cannot be parsed, has an invalid credential entry, or fails I/O.
    pub fn read_only_snapshot(&self) -> Result<AuthSnapshot, AuthStoreError> {
        use std::io::Read as _;

        let file = match std::fs::File::open(&self.path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(AuthSnapshot::empty());
            }
            Err(error) => return Err(self.io(error)),
        };
        let mut bytes = Vec::new();
        let cap = (MAX_READ_ONLY_AUTH_BYTES as u64).saturating_add(1);
        file.take(cap)
            .read_to_end(&mut bytes)
            .map_err(|source| self.io(source))?;
        if bytes.len() > MAX_READ_ONLY_AUTH_BYTES {
            return Err(self.io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("auth.json exceeds {MAX_READ_ONLY_AUTH_BYTES} byte read-only limit"),
            )));
        }
        let mut text = String::from_utf8(bytes).map_err(|error| {
            self.io(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
        })?;
        if text.starts_with('\u{feff}') {
            text.remove(0);
        }
        let document = parse_document(&self.path, &text)?;
        let mut entries = Vec::with_capacity(document.len());
        for (provider, value) in &document {
            entries.push((provider.clone(), credential(provider, value)?));
        }
        Ok(AuthSnapshot { entries })
    }

    /// Removes one credential, writing even when it was absent.
    ///
    /// # Errors
    /// Returns an error when the file cannot be written.
    pub fn remove(&self, provider: &str) -> Result<(), AuthStoreError> {
        let (mut document, lock) = self.load_locked()?;
        document.shift_remove(provider);
        self.write_document(&document, &lock)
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
    let mut key = String::new();
    let mut missing = Vec::new();
    // Reuse spans of the result rather than keeping another copy of each secret.
    let mut spans = HashMap::<_, Range<usize>>::new();
    for part in parse_config_value_template(raw) {
        match part {
            TemplatePart::Literal(text) => key.push_str(&text),
            TemplatePart::Env(name) => match spans.entry(name) {
                Entry::Occupied(entry) => key.extend_from_within(entry.get().clone()),
                Entry::Vacant(entry) => {
                    let start = key.len();
                    match env_get(env, entry.key()) {
                        Some(value) => key.push_str(&value),
                        None => missing.push(entry.key().clone()),
                    }
                    entry.insert(start..key.len());
                }
            },
        }
    }
    if missing.is_empty() {
        KeyResolution::Resolved {
            key: SecretString::from(key),
            source,
        }
    } else {
        KeyResolution::Unresolved { source, missing }
    }
}

fn environment_key<'a>(
    env: &dyn Env,
    names: impl IntoIterator<Item = &'a str>,
    source: KeySource,
) -> KeyResolution {
    for name in names {
        if let Some(key) = env_get(env, name) {
            return KeyResolution::Resolved {
                key: SecretString::from(key),
                source,
            };
        }
    }
    KeyResolution::Missing
}

/// Resolves API-key input in upstream runtime/stored/models/env order.
/// Each distinct template variable is read once per resolution.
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
        if let Some(key) = env_get(env, name) {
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
    fn templates_observe_each_variable_once_in_first_use_order() {
        #[derive(Debug, Default)]
        struct ChangingEnv(std::sync::Mutex<Vec<String>>);

        impl Env for ChangingEnv {
            fn get(&self, name: &str) -> Option<String> {
                let mut calls = self.0.lock().unwrap();
                calls.push(name.to_owned());
                match name {
                    "A" if calls.len() == 1 => Some("π".to_owned()),
                    "B" => Some("b".to_owned()),
                    "EMPTY" => Some(String::new()),
                    _ => None,
                }
            }
        }

        for repetitions in 1..=4 {
            let env = ChangingEnv::default();
            let raw = format!("$!$A/$B{}$$", "-${A}".repeat(repetitions));
            let input = KeyResolutionInput::new("p").models_json_key(Some(&raw));
            assert_eq!(
                resolve_api_key(&input, &env),
                KeyResolution::Resolved {
                    key: SecretString::from(format!("!π/b{}$", "-π".repeat(repetitions))),
                    source: KeySource::ModelsJson,
                }
            );
            assert_eq!(env.0.into_inner().unwrap(), ["A", "B"]);

            let stored_env = ChangingEnv::default();
            let stored = api_key(&"$A:$Z:${EMPTY}:$Z:$A".repeat(repetitions));
            let stored_input = KeyResolutionInput::new("p").stored(Some(&stored));
            assert_eq!(
                resolve_api_key(&stored_input, &stored_env),
                KeyResolution::Unresolved {
                    source: KeySource::Stored,
                    missing: vec![String::from("Z"), String::from("EMPTY")],
                }
            );
            assert_eq!(stored_env.0.into_inner().unwrap(), ["A", "Z", "EMPTY"]);
        }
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
        let parse = serde_json::from_str::<Value>("{").unwrap_err();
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

    fn api_key(template: &str) -> Credential {
        Credential::ApiKey(ApiKeyCredential {
            key: Some(SecretString::from(template)),
            env: None,
        })
    }

    #[test]
    fn concurrent_first_init_never_clobbers_credentials() {
        use crate::storage::BEFORE_WRITE_TARGET;

        fn save(path: &Path) {
            AuthStore::new(path).set("p", api_key("$SAVED")).unwrap();
        }

        fn read(path: &Path) {
            AuthStore::new(path).read("p").unwrap();
        }

        // Suspend each first caller at the storage boundary while the other finishes.
        type Operation = fn(&Path);
        let orders: [(Operation, Operation); 2] = [(read, save), (save, read)];
        for (first, second) in orders {
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("auth.json");
            BEFORE_WRITE_TARGET.set(Some(second));
            first(&path);
            assert!(BEFORE_WRITE_TARGET.take().is_none());
            assert_eq!(
                AuthStore::new(&path).read("p").unwrap(),
                Some(api_key("$SAVED"))
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn dangling_symlink_is_not_replaced_by_ensure_file() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("auth.json");
        let missing = temp.path().join("missing.json");
        std::os::unix::fs::symlink(&missing, &path).unwrap();

        let result = AuthStore::new(&path).read("p");
        assert_eq!(std::fs::read_link(&path).unwrap(), missing);
        assert!(!missing.exists());
        assert!(matches!(
            result,
            Err(AuthStoreError::Lock {
                source: LockError::Io { .. },
                ..
            })
        ));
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

    #[test]
    fn oauth_write_preserves_unrelated_data_and_rejects_invalid_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("auth.json");
        let store = AuthStore::new(&path);
        let marker = format!("private-{}", std::process::id());
        let mut invalid = format!(r#"{{"other":{{"type":"api_key","key":"{marker}"#).into_bytes();
        invalid.extend_from_slice(b"\xff\"}}");
        let invalid = invalid.as_slice();
        std::fs::write(&path, invalid).unwrap();
        let before = std::fs::metadata(&path).unwrap().permissions();
        for error in [
            store.read("other").unwrap_err(),
            store.set("p", Credential::OAuth(oauth(42.0))).unwrap_err(),
        ] {
            let bytes = format!("{:?}", marker.as_bytes());
            let mut cause: Option<&dyn std::error::Error> = Some(&error);
            while let Some(source) = cause {
                let diagnostic = format!("{source} {source:?}");
                assert!(!diagnostic.contains(&marker));
                assert!(!diagnostic.contains(&bytes[1..bytes.len() - 1]));
                cause = source.source();
            }
        }
        assert_eq!(std::fs::read(&path).unwrap(), invalid);
        assert_eq!(std::fs::metadata(&path).unwrap().permissions(), before);

        let other = serde_json::json!({
            "type": "oauth", "access": "a", "refresh": "r", "expires": 42,
            "fields": [i64::MIN, 9_007_199_254_740_993_u64, u64::MAX],
        });
        std::fs::write(&path, format!(r#"{{"other":{other}}}"#)).unwrap();
        store.set("p", Credential::OAuth(oauth(42.0))).unwrap();
        let updated: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(updated.get("other"), Some(&other));
    }

    #[cfg(unix)]
    #[test]
    fn oauth_replacement_is_private() {
        use std::os::unix::fs::PermissionsExt;
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("auth.json");
        std::fs::write(&path, "{}").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let mut store = AuthStore::new(&path);
        store.restrict_writes_to_owner();
        store.set("p", Credential::OAuth(oauth(42.0))).unwrap();
        assert_eq!(
            std::fs::metadata(path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[cfg(unix)]
    #[test]
    fn restrictive_umask_keeps_private_auth_writable() {
        use std::os::unix::fs::PermissionsExt;

        const CHILD: &str = "OVO_AUTH_UMASK_PATH";
        if let Some(path) = std::env::var_os(CHILD) {
            AuthStore::new(Path::new(&path)).list().unwrap();
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("agent/auth.json");
        let status = std::process::Command::new("sh")
            .args(["-c", "umask 0200; exec \"$@\"", "sh"])
            .arg(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "auth::tests::restrictive_umask_keeps_private_auth_writable",
            ])
            .env(CHILD, &path)
            .status()
            .unwrap();
        assert!(status.success());
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[test]
    fn undecodable_auth_is_refused_and_unchanged() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("auth.json");
        let store = AuthStore::new(&path);
        store.list().unwrap();
        let bytes = b"{\"other\":{\"type\":\"api_key\",\"key\":\"\xff\"}}";
        std::fs::write(&path, bytes).unwrap();
        let permissions = std::fs::metadata(&path).unwrap().permissions();
        assert!(matches!(
            store.remove("p"),
            Err(AuthStoreError::Io { source, .. }) if source.kind() == std::io::ErrorKind::InvalidData
        ));
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        assert_eq!(std::fs::metadata(&path).unwrap().permissions(), permissions);
    }

    #[cfg(unix)]
    #[test]
    fn private_replacement_preserves_unrelated_js_integer_bounds() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("auth.json");
        let store = AuthStore::new(&path);
        store.list().unwrap();
        let bounds = [-9_007_199_254_740_991_i64, 9_007_199_254_740_991];
        let other = serde_json::json!({"type": "api_key", "bounds": bounds});
        let input = serde_json::json!({"other": other, "p": {"type": "api_key"}});
        std::fs::write(&path, format!("\u{feff}{input}")).unwrap();
        store.remove("p").unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let saved = serde_json::from_str::<Value>(&text).unwrap();
        assert_eq!(saved, serde_json::json!({"other": other}));
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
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
                Ok(Some(api_key("$SECOND")))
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
                ResumeOrder::AfterBRelease => store_b.set("second", api_key("$SECOND")).unwrap(),
                ResumeOrder::BeforeBRelease => paused = Some(pause_b(store_b, lock)),
            }
            snapshot = std::fs::read(&path).unwrap();
            Ok(Some(api_key("$FIRST")))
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
        store_a.set("next", api_key("$NEXT")).unwrap();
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

    #[test]
    fn read_only_snapshot_validates_bounds_utf8_and_order_without_creating_files() {
        let temp = tempfile::tempdir().unwrap();
        let missing_dir = temp.path().join("absent");
        let missing_path = missing_dir.join("auth.json");
        let snapshot = AuthStore::new(&missing_path).read_only_snapshot().unwrap();
        assert!(snapshot.is_empty());
        assert!(!missing_dir.exists());

        // Exact 4 MiB valid JSON object succeeds.
        let exact_path = temp.path().join("exact.json");
        let mut exact = String::from("{}");
        exact.push_str(&" ".repeat(MAX_READ_ONLY_AUTH_BYTES - exact.len()));
        std::fs::write(&exact_path, &exact).unwrap();
        assert!(
            AuthStore::new(&exact_path)
                .read_only_snapshot()
                .unwrap()
                .is_empty()
        );

        // 4 MiB + 1 byte is rejected.
        let over_path = temp.path().join("over.json");
        exact.push(' ');
        std::fs::write(&over_path, &exact).unwrap();
        assert!(AuthStore::new(&over_path).read_only_snapshot().is_err());

        // Invalid UTF-8 is rejected without modifying bytes.
        let utf8_path = temp.path().join("bad-utf8.json");
        std::fs::write(&utf8_path, [b'{', 0xff, b'}']).unwrap();
        assert!(AuthStore::new(&utf8_path).read_only_snapshot().is_err());
        assert_eq!(std::fs::read(&utf8_path).unwrap(), [b'{', 0xff, b'}']);

        // Malformed JSON and invalid entry are rejected.
        let bad_json = temp.path().join("bad.json");
        std::fs::write(&bad_json, "{").unwrap();
        assert!(AuthStore::new(&bad_json).read_only_snapshot().is_err());

        let bad_entry = temp.path().join("bad-entry.json");
        std::fs::write(&bad_entry, r#"{"p":{"type":"oauth","access":"a"}}"#).unwrap();
        assert!(AuthStore::new(&bad_entry).read_only_snapshot().is_err());

        // Preserves file order and strips optional BOM.
        let ordered = temp.path().join("ordered.json");
        std::fs::write(
            &ordered,
            "\u{feff}{\"b\":{\"type\":\"api_key\",\"key\":\"!nope\"},\"a\":{\"type\":\"api_key\",\"key\":\"k\"}}",
        )
        .unwrap();
        let ordered_snapshot = AuthStore::new(&ordered).read_only_snapshot().unwrap();
        let list = ordered_snapshot.list();
        let ids: Vec<&str> = list.iter().map(|info| info.provider_id.as_str()).collect();
        assert_eq!(ids, ["b", "a"]);
        assert!(ordered_snapshot.get("b").is_some());
        assert!(ordered_snapshot.get("missing").is_none());
    }
}
