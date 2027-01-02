// Ported from earendil-works/pi packages/coding-agent/src/core/auth-storage.ts (MIT).
//! `AuthStoreCredentials` — the async credential store over `ovo_config::AuthStore`.
//!
//! Upstream `AuthStorage.read`'s lazy key resolution (auth-storage.ts
//! L443-L449): a stored api-key value is a config value resolved at read
//! time through the credential's own `env` overlay — `$NAME`/`${NAME}`
//! templates and cached `!command` execution — and a value that does not
//! resolve reads as keyless.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use ovo_ai::auth::config_value::{
    CommandCache, CommandRunner, is_command_config_value, parse_config_value_template,
    resolve_config_value, resolve_template,
};
use ovo_ai::auth::env::{Env, OverlayEnv};
use ovo_ai::auth::store::{CredentialMutation, CredentialStore};
use ovo_ai::auth::types::{AuthError, Credential, CredentialInfo};
use ovo_ai::models_error::ModelsErrorCode;
use secrecy::{ExposeSecret as _, SecretString};

/// Async credential store over the blocking auth.json store.
///
/// Every store call runs in `tokio::task::spawn_blocking`; the store
/// itself stays synchronous. `read` resolves stored key templates and
/// commands like upstream's async `AuthStorage.read`; `list`,
/// `modify`, and `delete` never resolve keys.
pub struct AuthStoreCredentials {
    store: Arc<ovo_config::AuthStore>,
    readers: Arc<tokio::sync::Mutex<()>>,
    env: Arc<dyn Env>,
    runner: Arc<dyn CommandRunner>,
    cache: Arc<CommandCache>,
}

impl std::fmt::Debug for AuthStoreCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthStoreCredentials")
            .finish_non_exhaustive()
    }
}

impl AuthStoreCredentials {
    /// Wrap `store` with the resolution environment, command runner, and
    /// process-lifetime command cache.
    #[must_use]
    pub fn new(
        mut store: Arc<ovo_config::AuthStore>,
        env: Arc<dyn Env>,
        runner: Arc<dyn CommandRunner>,
        cache: Arc<CommandCache>,
    ) -> Self {
        Arc::make_mut(&mut store).restrict_writes_to_owner();
        Self {
            store,
            readers: Arc::default(),
            env,
            runner,
            cache,
        }
    }

    fn auth_error(provider_id: &str, error: &ovo_config::auth::AuthStoreError) -> AuthError {
        AuthError::models(
            ModelsErrorCode::Auth,
            format!("Credential store operation failed for {provider_id}: {error}"),
        )
    }

    fn join_error(error: &tokio::task::JoinError) -> AuthError {
        AuthError::models(
            ModelsErrorCode::Auth,
            format!("blocking credential store task failed: {error}"),
        )
    }

    async fn read_blocking<T: Send + 'static>(
        &self,
        provider_id: &str,
        read: impl FnOnce(&ovo_config::AuthStore) -> Result<T, ovo_config::auth::AuthStoreError>
        + Send
        + 'static,
    ) -> Result<T, AuthError> {
        // Provider probes run concurrently, but every read takes the same exclusive
        // file lock. Queue before dispatch so only one worker backs off on that lock,
        // even if the caller drops its future while the worker is still running.
        let turn = Arc::clone(&self.readers).lock_owned().await;
        let store = Arc::clone(&self.store);
        tokio::task::spawn_blocking(move || {
            let _turn = turn;
            read(&store)
        })
        .await
        .map_err(|error| Self::join_error(&error))?
        .map_err(|error| Self::auth_error(provider_id, &error))
    }

    /// `AuthStorage.read`'s resolution: templates through the credential
    /// `env` overlay over the ambient environment, commands through the
    /// cache. An unresolvable value reads as keyless, so resolution falls
    /// through to the environment exactly like upstream.
    async fn resolve_stored(&self, mut credential: Credential) -> Credential {
        let Credential::ApiKey(api_key) = &mut credential else {
            return credential;
        };
        let Some(key) = api_key.key.as_ref() else {
            return credential;
        };
        let empty = serde_json::Map::new();
        let scoped = OverlayEnv::new(api_key.env.as_ref().unwrap_or(&empty), self.env.as_ref());
        let resolved = resolve_config_value(
            key.expose_secret(),
            &scoped,
            self.runner.as_ref(),
            self.cache.as_ref(),
        )
        .await;
        api_key.key = resolved.map(SecretString::from);
        credential
    }
}

fn modify_locked(
    store: &ovo_config::AuthStore,
    provider: &str,
    change: CredentialMutation,
) -> Result<Option<Credential>, AuthError> {
    let mut rejection = None;
    let result = store.transaction(provider, |current, reserve| {
        let runtime = tokio::runtime::Handle::current();
        let decision = runtime.block_on(change.run(current, |grant| {
            reserve(grant).map_err(|error| AuthStoreCredentials::auth_error(provider, &error))
        }));
        match decision {
            Ok(next) => Ok(next),
            Err(error) => {
                rejection = Some(error);
                Ok(None)
            }
        }
    });
    rejection.map_or_else(
        || result.map_err(|error| AuthStoreCredentials::auth_error(provider, &error)),
        Err,
    )
}

/// Read-only async credential store backed by one validated
/// [`ovo_config::auth::AuthSnapshot`]. Never creates files, acquires locks,
/// executes `!command` values, or mutates `auth.json`.
pub struct ReadOnlyAuthStoreCredentials {
    store: Arc<ovo_config::AuthStore>,
    env: Arc<dyn Env>,
    snapshot: tokio::sync::OnceCell<ovo_config::auth::AuthSnapshot>,
}

impl std::fmt::Debug for ReadOnlyAuthStoreCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReadOnlyAuthStoreCredentials")
            .finish_non_exhaustive()
    }
}

impl ReadOnlyAuthStoreCredentials {
    /// Wrap `store` with the environment used to expand `$VAR` templates.
    #[must_use]
    pub fn new(store: Arc<ovo_config::AuthStore>, env: Arc<dyn Env>) -> Self {
        Self {
            store,
            env,
            snapshot: tokio::sync::OnceCell::new(),
        }
    }

    async fn load(&self, provider_id: &str) -> Result<&ovo_config::auth::AuthSnapshot, AuthError> {
        self.snapshot
            .get_or_try_init(|| async {
                let store = Arc::clone(&self.store);
                tokio::task::spawn_blocking(move || store.read_only_snapshot())
                    .await
                    .map_err(|error| AuthStoreCredentials::join_error(&error))?
                    .map_err(|error| AuthStoreCredentials::auth_error(provider_id, &error))
            })
            .await
    }

    fn resolve_template_only(&self, mut credential: Credential) -> Credential {
        let Credential::ApiKey(api_key) = &mut credential else {
            return credential;
        };
        let Some(key) = api_key.key.as_ref() else {
            return credential;
        };
        let raw = key.expose_secret();
        if is_command_config_value(raw) {
            return credential;
        }
        let empty = serde_json::Map::new();
        let scoped = OverlayEnv::new(api_key.env.as_ref().unwrap_or(&empty), self.env.as_ref());
        let resolved = resolve_template(&parse_config_value_template(raw), &scoped);
        api_key.key = resolved.map(SecretString::from);
        credential
    }
}

impl CredentialStore for ReadOnlyAuthStoreCredentials {
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let snapshot = self.load(provider_id).await?;
            Ok(snapshot
                .get(provider_id)
                .cloned()
                .map(|credential| self.resolve_template_only(credential)))
        })
    }

    fn list(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>> {
        Box::pin(async move { Ok(self.load("").await?.list()) })
    }

    fn mutate<'a>(
        &'a self,
        _provider_id: &'a str,
        _mutation: CredentialMutation,
    ) -> ovo_ai::provider::BoxFuture<'a, Result<Option<Credential>, AuthError>> {
        Box::pin(async {
            Err(AuthError::models(
                ModelsErrorCode::Auth,
                "Read-only credential storage cannot modify auth.json",
            ))
        })
    }

    fn delete<'a>(
        &'a self,
        _provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        Box::pin(async {
            Err(AuthError::models(
                ModelsErrorCode::Auth,
                "Read-only credential storage cannot modify auth.json",
            ))
        })
    }
}

impl CredentialStore for AuthStoreCredentials {
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let provider = provider_id.to_owned();
            let credential = self
                .read_blocking(provider_id, move |store| store.read(&provider))
                .await?;
            Ok(match credential {
                Some(credential) => Some(self.resolve_stored(credential).await),
                None => None,
            })
        })
    }

    fn list(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>> {
        Box::pin(self.read_blocking("", ovo_config::AuthStore::list))
    }

    fn mutate<'a>(
        &'a self,
        provider_id: &'a str,
        mutation: CredentialMutation,
    ) -> ovo_ai::provider::BoxFuture<'a, Result<Option<Credential>, AuthError>> {
        let store = Arc::clone(&self.store);
        let provider = provider_id.to_owned();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || modify_locked(&store, &provider, mutation))
                .await
                .map_err(|error| Self::join_error(&error))?
        })
    }

    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let store = Arc::clone(&self.store);
            let provider = provider_id.to_owned();
            tokio::task::spawn_blocking(move || store.remove(&provider))
                .await
                .map_err(|error| Self::join_error(&error))?
                .map_err(|error| Self::auth_error(provider_id, &error))
        })
    }
}

#[cfg(test)]
#[expect(clippy::panic, reason = "test assertions fail by panicking")]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ovo_ai::auth::env::MapEnv;
    use ovo_ai::auth::types::ApiKeyCredential;

    use super::*;

    #[derive(Debug)]
    struct CountingRunner {
        calls: Arc<AtomicUsize>,
    }

    impl CommandRunner for CountingRunner {
        fn run(&self, _command: &str) -> Pin<Box<dyn Future<Output = Option<String>> + Send + '_>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Some(String::from("command-key")) })
        }
    }

    struct Fixture {
        _dir: tempfile::TempDir,
        auth_path: std::path::PathBuf,
        store: Arc<ovo_config::AuthStore>,
        credentials: AuthStoreCredentials,
        calls: Arc<AtomicUsize>,
    }

    fn fixture(ambient: &[(&str, &str)]) -> Fixture {
        let dir = tempfile::tempdir().expect("tempdir");
        let auth_path = dir.path().join("auth.json");
        let store = Arc::new(ovo_config::AuthStore::new(&auth_path));
        let env: Arc<dyn Env> = Arc::new(MapEnv::new(
            ambient
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned())),
        ));
        let calls = Arc::new(AtomicUsize::new(0));
        let runner: Arc<dyn CommandRunner> = Arc::new(CountingRunner {
            calls: Arc::clone(&calls),
        });
        let credentials = AuthStoreCredentials::new(
            Arc::clone(&store),
            env,
            runner,
            Arc::new(CommandCache::default()),
        );
        Fixture {
            _dir: dir,
            auth_path,
            store,
            credentials,
            calls,
        }
    }

    fn api_key(key: &str, env: Option<serde_json::Map<String, serde_json::Value>>) -> Credential {
        Credential::ApiKey(ApiKeyCredential {
            key: Some(SecretString::from(key)),
            env,
        })
    }

    fn read_key(credential: &Credential) -> Option<String> {
        let Credential::ApiKey(api_key) = credential else {
            panic!("expected api key");
        };
        api_key
            .key
            .as_ref()
            .map(|key| key.expose_secret().to_owned())
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stored_env_template_resolves_through_the_credential_overlay_first() {
        let fixture = fixture(&[("MY_KEY", "ambient-value")]);
        let mut overlay = serde_json::Map::new();
        overlay.insert(
            String::from("MY_KEY"),
            serde_json::Value::from("overlay-value"),
        );
        fixture
            .store
            .set("overlaid", api_key("$MY_KEY", Some(overlay)))
            .expect("set");
        let read = fixture
            .credentials
            .read("overlaid")
            .await
            .expect("read")
            .expect("credential");
        assert_eq!(read_key(&read).as_deref(), Some("overlay-value"));

        // Without the overlay entry the ambient environment resolves.
        fixture
            .store
            .set("ambient", api_key("$MY_KEY", None))
            .expect("set");
        let ambient_read = fixture
            .credentials
            .read("ambient")
            .await
            .expect("read")
            .expect("credential");
        assert_eq!(read_key(&ambient_read).as_deref(), Some("ambient-value"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stored_command_resolves_once_through_the_cache() {
        let fixture = fixture(&[]);
        fixture
            .store
            .set("prov", api_key("!give-key", None))
            .expect("set");
        for _ in 0..2 {
            let read = fixture
                .credentials
                .read("prov")
                .await
                .expect("read")
                .expect("credential");
            assert_eq!(read_key(&read).as_deref(), Some("command-key"));
        }
        assert_eq!(fixture.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn unresolvable_template_reads_as_keyless() {
        let fixture = fixture(&[]);
        fixture
            .store
            .set("prov", api_key("$MISSING", None))
            .expect("set");
        let read = fixture
            .credentials
            .read("prov")
            .await
            .expect("read")
            .expect("credential");
        assert_eq!(read_key(&read), None);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn modify_writes_through_to_auth_json_and_list_reflects_it() {
        let fixture = fixture(&[]);
        let written = api_key("literal-key", None);
        let result = fixture
            .credentials
            .modify(
                "newprov",
                Box::new(move |_current| Box::pin(async move { Ok(Some(written)) })),
            )
            .await
            .expect("modify");
        assert!(result.is_some());
        let on_disk = std::fs::read_to_string(&fixture.auth_path).expect("auth.json");
        assert!(on_disk.contains("newprov"));
        let listed = fixture.credentials.list().await.expect("list");
        assert!(
            listed
                .iter()
                .any(|info| info.provider_id == "newprov" && info.type_ == "api_key")
        );
    }
}
