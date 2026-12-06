//! `FileCredentialStore` — `auth-storage.ts` port over auth.json.
//!
//! Format: flat `{providerId: Credential}` JSON, `{}` initialized on
//! first write when the file is missing, UTF-8 BOM stripped on read.
//! Writes go through a 0600 temp file + atomic rename under an
//! exclusive sidecar lock (upstream uses proper-lockfile + in-place
//! write; the atomic form is unobservable hardening). The parent dir
//! is created 0700 on unix.
//!
//! The file is kept as a raw `serde_json` map so unknown fields and
//! key order survive a round trip, and serialized with
//! [`crate::json::to_string_pretty`] so the bytes match upstream's
//! `JSON.stringify(data, null, 2)`. Every file operation runs on the
//! blocking pool (`tokio::task::spawn_blocking`) — async methods never
//! block the executor; the sidecar is taken with `try_lock` and an
//! asynchronous retry loop inside a 30 s deadline (upstream
//! auth-storage.ts uses `staleMs = 30_000`).

use std::fs::{self, File};
use std::future::Future;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::time::Duration;

use serde_json::{Map, Value};
use tokio::sync::Mutex;

use crate::auth::config_value::{
    CommandCache, CommandRunner, is_command_config_value, resolve_config_value,
};
use crate::auth::env::Env;
use crate::auth::store::CredentialStore;
use crate::auth::types::{AuthError, Credential, CredentialInfo};

/// Sidecar-lock acquisition deadline — upstream's `staleMs = 30_000`.
const LOCK_DEADLINE: Duration = Duration::from_secs(30);
/// Retry interval while the sidecar is held by another process.
const LOCK_RETRY: Duration = Duration::from_millis(100);

/// `FileCredentialStore`: `auth.json`-backed `CredentialStore` with
/// atomic writes, an exclusive sidecar lock, and a per-store
/// `!command` result cache.
pub struct FileCredentialStore {
    path: PathBuf,
    env: Box<dyn Env>,
    runner: Box<dyn CommandRunner>,
    cache: CommandCache,
    modify_lock: Mutex<()>,
}

impl std::fmt::Debug for FileCredentialStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileCredentialStore")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

/// Run `f` on the blocking pool; the store's file IO must never run on
/// an executor thread.
/// Spawn `f` on the blocking pool of the current runtime; the closure is
/// always written inline at the call site so blocking calls stay visible
/// inside `spawn_blocking(`.
async fn spawn_blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, AuthError> + Send + 'static,
) -> Result<T, AuthError> {
    let handle = tokio::runtime::Handle::try_current().map_err(|_| AuthError::NoRuntime)?;
    match handle.spawn_blocking(f).await {
        Ok(result) => result,
        Err(join) => Err(AuthError::Io(std::io::Error::other(format!(
            "auth storage blocking task failed: {join}"
        )))),
    }
}

/// Read + parse auth.json — missing file is `{}`, BOM stripped,
/// credentials validated like `parseStorageData`. Blocking: call only
/// through [`blocking`].
fn load_sync(path: &Path) -> Result<Map<String, Value>, AuthError> {
    let content = match fs::read_to_string(path) {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Map::new()),
        Err(e) => return Err(AuthError::Io(e)),
    };
    let content = content.strip_prefix('\u{feff}').unwrap_or(&content);
    let value: Value =
        crate::json::from_str(content).map_err(|e| AuthError::InvalidData(format!("{e}")))?;
    let Value::Object(map) = value else {
        return Err(AuthError::InvalidData(String::from("expected an object")));
    };
    for (provider_id, credential) in &map {
        validate_credential(provider_id, credential)?;
    }
    Ok(map)
}

/// Atomic write: random temp file in the same dir (0600 on unix),
/// fsync, rename over `path`; a failed write cleans the temp file up.
/// Blocking: call only through [`blocking`].
fn write_all_sync(path: &Path, data: &Map<String, Value>) -> Result<(), AuthError> {
    let dir = path
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)?;
    }
    #[cfg(not(unix))]
    fs::create_dir_all(&dir)?;
    let mut temp = tempfile::NamedTempFile::new_in(&dir)?;
    let body =
        crate::json::to_string_pretty(data).map_err(|e| AuthError::InvalidData(format!("{e}")))?;
    temp.write_all(body.as_bytes())?;
    temp.as_file().sync_all()?;
    temp.persist(path).map_err(|e| e.error)?;
    Ok(())
}

/// Convert a validated raw entry into a `Credential` for the store's
/// return values; the file itself keeps the raw value.
fn to_credential(provider_id: &str, value: &Value) -> Result<Credential, AuthError> {
    serde_json::from_value(value.clone()).map_err(|e| {
        AuthError::InvalidData(format!(
            "invalid auth.json credential for provider \"{provider_id}\": {e}"
        ))
    })
}

impl FileCredentialStore {
    /// `path` is the auth.json location; `env`/`runner` feed
    /// `resolve_config_value` for stored `$NAME`/`!command` keys.
    #[must_use]
    pub fn new(path: PathBuf, env: Box<dyn Env>, runner: Box<dyn CommandRunner>) -> Self {
        Self {
            path,
            env,
            runner,
            cache: CommandCache::default(),
            modify_lock: Mutex::new(()),
        }
    }

    /// The sidecar lock path (`auth.json.lock`).
    fn lock_path(&self) -> PathBuf {
        self.path.with_extension(self.path.extension().map_or_else(
            || String::from("lock"),
            |e| format!("{}.lock", e.to_string_lossy()),
        ))
    }

    /// The validated raw entries of auth.json.
    async fn load(&self) -> Result<Map<String, Value>, AuthError> {
        let path = self.path.clone();
        spawn_blocking(move || load_sync(&path)).await
    }

    /// The serialized write of every entry.
    async fn write_all(&self, data: &Map<String, Value>) -> Result<(), AuthError> {
        let path = self.path.clone();
        let data = data.clone();
        spawn_blocking(move || write_all_sync(&path, &data)).await
    }

    /// Take the exclusive sidecar lock: `try_lock` inside the blocking
    /// pool, an asynchronous sleep between attempts, and an error after
    /// the 30 s deadline (upstream `staleMs`).
    async fn take_lock(&self) -> Result<File, AuthError> {
        let deadline = tokio::time::Instant::now() + LOCK_DEADLINE;
        loop {
            let lock_path = self.lock_path();
            let attempt = spawn_blocking(move || {
                let lock = fs::OpenOptions::new()
                    .create(true)
                    .truncate(false)
                    .write(true)
                    .open(lock_path)?;
                match lock.try_lock() {
                    Ok(()) => Ok(Some(lock)),
                    Err(fs::TryLockError::WouldBlock) => Ok(None),
                    Err(fs::TryLockError::Error(error)) => Err(AuthError::Io(error)),
                }
            })
            .await?;
            if let Some(lock) = attempt {
                return Ok(lock);
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(AuthError::Io(std::io::Error::other(
                    "auth.json lock held beyond the 30s deadline",
                )));
            }
            tokio::time::sleep(LOCK_RETRY).await;
        }
    }
}

/// `auth-storage.ts` per-credential validation.
fn validate_credential(provider_id: &str, credential: &Value) -> Result<(), AuthError> {
    let invalid = || {
        AuthError::InvalidData(format!(
            "Invalid auth.json credential for provider \"{provider_id}\""
        ))
    };
    let Value::Object(map) = credential else {
        return Err(invalid());
    };
    match map.get("type").and_then(Value::as_str) {
        Some("api_key") => {
            let valid_key = map.get("key").is_none_or(Value::is_string);
            let valid_env = map.get("env").is_none_or(|e| {
                e.as_object()
                    .is_some_and(|o| o.values().all(Value::is_string))
            });
            if valid_key && valid_env {
                return Ok(());
            }
        }
        Some("oauth") => {
            let valid = map.get("access").is_some_and(Value::is_string)
                && map.get("refresh").is_some_and(Value::is_string)
                && map
                    .get("expires")
                    .and_then(Value::as_f64)
                    .is_some_and(f64::is_finite);
            if valid {
                return Ok(());
            }
        }
        _ => {}
    }
    Err(invalid())
}

impl CredentialStore for FileCredentialStore {
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let data = self.load().await?;
            let credential = match data.get(provider_id) {
                Some(value) => Some(to_credential(provider_id, value)?),
                None => None,
            };
            let inner = match &credential {
                Some(Credential::ApiKey(inner)) => inner.clone(),
                _ => return Ok(credential),
            };
            let Some(key) = &inner.key else {
                return Ok(credential);
            };
            // Command values are NOT executed by read (upstream leaves
            // them raw — executing is a resolve-time side effect).
            let raw = secrecy::ExposeSecret::expose_secret(key);
            if is_command_config_value(raw) {
                return Ok(credential);
            }
            let resolved = resolve_config_value(raw, self.env.as_ref(), &*self.runner, &self.cache)
                .await
                .map(secrecy::SecretString::from);
            Ok(Some(Credential::ApiKey(
                crate::auth::types::ApiKeyCredential {
                    key: resolved,
                    env: inner.env,
                },
            )))
        })
    }

    fn list(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>> {
        Box::pin(async move {
            let data = self.load().await?;
            let mut out = Vec::with_capacity(data.len());
            for (provider_id, value) in &data {
                let credential = to_credential(provider_id, value)?;
                out.push(CredentialInfo {
                    provider_id: provider_id.clone(),
                    type_: credential.type_tag(),
                });
            }
            Ok(out)
        })
    }

    fn modify<'a>(
        &'a self,
        provider_id: &'a str,
        f: Box<
            dyn FnOnce(
                    Option<Credential>,
                ) -> Pin<Box<dyn Future<Output = Option<Credential>> + Send>>
                + Send
                + 'a,
        >,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let _serialize = self.modify_lock.lock().await;
            let _file_lock = self.take_lock().await?;
            let mut data = self.load().await?;
            let current = match data.get(provider_id) {
                Some(value) => Some(to_credential(provider_id, value)?),
                None => None,
            };
            let next = f(current.clone()).await;
            match next {
                Some(credential) => {
                    let value = serde_json::to_value(&credential)
                        .map_err(|e| AuthError::InvalidData(format!("{e}")))?;
                    // `insert` replaces in place for an existing key
                    // (position kept) and appends a new key, matching
                    // upstream object assignment order.
                    data.insert(provider_id.to_owned(), value);
                    self.write_all(&data).await?;
                    Ok(Some(credential))
                }
                None => Ok(current),
            }
        })
    }

    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let _serialize = self.modify_lock.lock().await;
            let _file_lock = self.take_lock().await?;
            let mut data = self.load().await?;
            data.shift_remove(provider_id);
            self.write_all(&data).await?;
            Ok(())
        })
    }
}

#[cfg(test)]
#[expect(clippy::panic, reason = "test code asserts freely")]
mod tests {
    use super::*;

    #[test]
    fn failed_write_cleans_up_the_temp_file() {
        let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
        // A directory at the target path makes `persist` fail.
        let path = dir.path().join("auth.json");
        fs::create_dir(&path).unwrap_or_else(|e| panic!("mkdir: {e}"));
        let mut data = Map::new();
        data.insert(
            "anthropic".to_owned(),
            serde_json::json!({"type": "api_key", "key": "sk"}),
        );
        assert!(write_all_sync(&path, &data).is_err());
        let temps: Vec<_> = fs::read_dir(dir.path())
            .unwrap_or_else(|e| panic!("read_dir: {e}"))
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains("tmp"))
            .collect();
        assert!(temps.is_empty(), "temp files remain: {temps:?}");
    }

    #[test]
    fn write_keeps_key_order_and_js_numbers() {
        let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
        let path = dir.path().join("auth.json");
        let mut data = Map::new();
        data.insert(
            "zeta".to_owned(),
            serde_json::json!({"type": "oauth", "access": "a", "refresh": "r", "expires": 1_700_000_000_000.0}),
        );
        data.insert(
            "alpha".to_owned(),
            serde_json::json!({"type": "api_key", "key": "sk"}),
        );
        write_all_sync(&path, &data).unwrap_or_else(|e| panic!("write: {e}"));
        let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read: {e}"));
        assert!(
            text.find("zeta")
                .is_some_and(|z| text.find("alpha").is_some_and(|a| z < a)),
            "key order not preserved: {text}"
        );
        assert!(
            text.contains("\"expires\": 1700000000000"),
            "expires must print without .0: {text}"
        );
    }
}
