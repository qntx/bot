//! `AuthStoreCredentials` — the async `ovo_ai::auth::CredentialStore`
//! over the blocking `ovo_config::AuthStore`, with upstream
//! `AuthStorage.read`'s lazy key resolution (auth-storage.ts L443-L449):
//! a stored api-key value is a config value resolved at read time through
//! the credential's own `env` overlay — `$NAME`/`${NAME}` templates and
//! cached `!command` execution — and a value that does not resolve reads
//! as keyless.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use ovo_ai::auth::config_value::{CommandCache, CommandRunner, resolve_config_value};
use ovo_ai::auth::env::{Env, OverlayEnv};
use ovo_ai::auth::store::{CredentialStore, ModifyFn};
use ovo_ai::auth::types::{AuthError, Credential, CredentialInfo};
use ovo_ai::models_error::ModelsErrorCode;
use secrecy::SecretString;

/// Async credential store over the blocking auth.json store.
///
/// Every store call runs in `tokio::task::spawn_blocking`; the store
/// itself stays synchronous. `read` resolves stored key templates and
/// commands like upstream's async `AuthStorage.read`; `list`,
/// `modify`, and `delete` never resolve keys.
pub struct AuthStoreCredentials {
    store: Arc<ovo_config::AuthStore>,
    env: Arc<dyn Env>,
    runner: Arc<dyn CommandRunner>,
    cache: Arc<CommandCache>,
    locks: tokio::sync::Mutex<std::collections::HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}

impl std::fmt::Debug for AuthStoreCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthStoreCredentials").finish_non_exhaustive()
    }
}

impl AuthStoreCredentials {
    /// Wrap `store` with the resolution environment, command runner, and
    /// process-lifetime command cache.
    #[must_use]
    pub fn new(
        store: Arc<ovo_config::AuthStore>,
        env: Arc<dyn Env>,
        runner: Arc<dyn CommandRunner>,
        cache: Arc<CommandCache>,
    ) -> Self {
        Self {
            store,
            env,
            runner,
            cache,
            locks: tokio::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    fn auth_error(provider_id: &str, error: ovo_config::auth::AuthStoreError) -> AuthError {
        AuthError::models(
            ModelsErrorCode::Auth,
            format!("Credential store operation failed for {provider_id}: {error}"),
        )
    }

    fn join_error(error: tokio::task::JoinError) -> AuthError {
        AuthError::models(
            ModelsErrorCode::Auth,
            format!("blocking credential store task failed: {error}"),
        )
    }

    async fn read_blocking(
        &self,
        provider_id: &str,
    ) -> Result<Option<Credential>, AuthError> {
        let store = Arc::clone(&self.store);
        let provider = provider_id.to_owned();
        tokio::task::spawn_blocking(move || store.read(&provider))
            .await
            .map_err(Self::join_error)?
            .map_err(|error| Self::auth_error(provider_id, error))
    }

    /// `AuthStorage.read`'s resolution: templates through the credential
    /// `env` overlay over the ambient environment, commands through the
    /// cache. An unresolvable value reads as keyless, so resolution falls
    /// through to the environment exactly like upstream.
    async fn resolve_stored(&self, credential: Credential) -> Credential {
        let Credential::ApiKey(api_key) = &credential else {
            return credential;
        };
        let Some(key) = api_key.key.as_ref() else {
            return credential;
        };
        use secrecy::ExposeSecret as _;
        let raw = key.expose_secret().to_owned();
        let overlay = api_key.env.clone().unwrap_or_default();
        let scoped = OverlayEnv::new(&overlay, self.env.as_ref());
        let resolved = resolve_config_value(
            &raw,
            &scoped,
            self.runner.as_ref(),
            self.cache.as_ref(),
        )
        .await;
        let mut out = credential.clone();
        if let Credential::ApiKey(api_key) = &mut out {
            api_key.key = resolved.map(SecretString::from);
        }
        out
    }
}

impl CredentialStore for AuthStoreCredentials {
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let credential = self.read_blocking(provider_id).await?;
            Ok(match credential {
                Some(credential) => Some(self.resolve_stored(credential).await),
                None => None,
            })
        })
    }

    fn list(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>> {
        Box::pin(async move {
            let store = Arc::clone(&self.store);
            tokio::task::spawn_blocking(move || store.list())
                .await
                .map_err(Self::join_error)?
                .map_err(|error| Self::auth_error("", error))
        })
    }

    fn modify<'a>(
        &'a self,
        provider_id: &'a str,
        f: ModifyFn<'a>,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async move {
            // `AuthStore.modify` is synchronous and cannot run the async
            // write callback, so the adapter serializes per provider
            // itself (the `InMemoryCredentialStore` pattern): blocking
            // read, async callback, blocking write.
            let lock = Arc::clone(
                self.locks
                    .lock()
                    .await
                    .entry(provider_id.to_owned())
                    .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
            );
            let _guard = lock.lock().await;
            let current = self.read_blocking(provider_id).await?;
            let Some(next) = f(current).await else {
                return self.read_blocking(provider_id).await;
            };
            let store = Arc::clone(&self.store);
            let provider = provider_id.to_owned();
            let write = next.clone();
            tokio::task::spawn_blocking(move || store.set(&provider, write))
                .await
                .map_err(Self::join_error)?
                .map_err(|error| Self::auth_error(provider_id, error))?;
            Ok(Some(next))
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
                .map_err(Self::join_error)?
                .map_err(|error| Self::auth_error(provider_id, error))
        })
    }
}
