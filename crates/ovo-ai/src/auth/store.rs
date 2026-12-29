//! `CredentialStore` + `InMemoryCredentialStore` + `RuntimeCredentials`.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use tokio::sync::{Mutex, OwnedSemaphorePermit, Semaphore};
use tokio_util::task::TaskTracker;

use crate::auth::types::{AuthError, Credential, CredentialInfo};
use crate::provider::BoxFuture;

/// `ModifyFn`: the `modify` callback.
///
/// Sees the current credential, returns the next (`None` leaves it
/// unchanged). A rejection propagates out of `modify` without writing,
/// so a failed OAuth rotation or a cancelled caller never replaces
/// the stored entry.
pub type ModifyFn<'a> = Box<
    dyn FnOnce(Option<Credential>) -> BoxFuture<'static, Result<Option<Credential>, AuthError>>
        + Send
        + 'a,
>;

/// `CredentialStore` (`auth/types.ts`): app-owned credential storage.
///
/// Keyed by `Provider.id`, one credential per provider. `modify` is
/// the only write path — a serialized read-modify-write per provider
/// so OAuth refresh cannot double-rotate a token.
pub trait CredentialStore: Send + Sync {
    /// `read`: the stored credential (possibly expired), `None` for
    /// missing entries; errors only on storage failure.
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>>;

    /// `list`: non-secret metadata; must not execute configured
    /// API-key commands.
    fn list(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>>;

    /// `modify`: serialized write — `fn` sees the current credential,
    /// returns the new one or `None` to leave it unchanged; resolves
    /// with the post-write credential. A rejection from `fn`
    /// propagates and nothing is written.
    fn modify<'a>(
        &'a self,
        provider_id: &'a str,
        f: ModifyFn<'a>,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>>;

    /// `delete`: remove a credential; serialized against `modify`.
    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>>;
}

/// `InMemoryCredentialStore`: upstream default — a map with a
/// per-provider write permit serializing `modify`/`delete`. Readers
/// see the last committed credential while an exchange is in flight.
#[derive(Default)]
pub struct InMemoryCredentialStore {
    credentials: Mutex<HashMap<String, Credential>>,
    writers: Mutex<HashMap<String, std::sync::Weak<Semaphore>>>,
}

impl std::fmt::Debug for InMemoryCredentialStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InMemoryCredentialStore")
            .finish_non_exhaustive()
    }
}

impl InMemoryCredentialStore {
    /// Empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    async fn writer(&self, provider_id: &str) -> Result<OwnedSemaphorePermit, AuthError> {
        let queue = {
            let mut writers = self.writers.lock().await;
            writers.retain(|_, writer| writer.strong_count() != 0);
            let writer = writers.entry(provider_id.to_owned()).or_default();
            writer.upgrade().unwrap_or_else(|| {
                let queue = Arc::new(Semaphore::new(1));
                *writer = Arc::downgrade(&queue);
                queue
            })
        };
        queue.acquire_owned().await.map_err(|_| {
            AuthError::models(
                crate::models_error::ModelsErrorCode::Auth,
                "Credential store closed",
            )
        })
    }
}

impl CredentialStore for InMemoryCredentialStore {
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async move { Ok(self.credentials.lock().await.get(provider_id).cloned()) })
    }

    fn list(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>> {
        Box::pin(async move {
            Ok(self
                .credentials
                .lock()
                .await
                .iter()
                .map(|(provider_id, credential)| CredentialInfo {
                    provider_id: provider_id.clone(),
                    type_: credential.type_tag(),
                })
                .collect())
        })
    }

    fn modify<'a>(
        &'a self,
        provider_id: &'a str,
        f: ModifyFn<'a>,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let _writer = self.writer(provider_id).await?;
            let current = self.credentials.lock().await.get(provider_id).cloned();
            let next = f(current.clone()).await?;
            match next {
                Some(credential) => {
                    self.credentials
                        .lock()
                        .await
                        .insert(provider_id.to_owned(), credential.clone());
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
            let _writer = self.writer(provider_id).await?;
            self.credentials.lock().await.remove(provider_id);
            Ok(())
        })
    }
}

/// `RuntimeCredentials` (`runtime-credentials.ts`): non-persistent
/// per-run api-key overlay over any store.
pub struct RuntimeCredentials {
    store: Box<dyn CredentialStore>,
    overrides: Mutex<HashMap<String, String>>,
    pending: TaskTracker,
}

impl std::fmt::Debug for RuntimeCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimeCredentials").finish_non_exhaustive()
    }
}

impl RuntimeCredentials {
    /// Wrap `store` with a runtime-key overlay.
    #[must_use]
    pub fn new(store: Box<dyn CredentialStore>) -> Self {
        Self {
            store,
            overrides: Mutex::new(HashMap::new()),
            pending: TaskTracker::new(),
        }
    }

    /// `setRuntimeApiKey` — non-persistent override.
    pub async fn set_runtime_api_key(&self, provider_id: &str, api_key: &str) {
        self.overrides
            .lock()
            .await
            .insert(provider_id.to_owned(), api_key.to_owned());
    }

    /// `removeRuntimeApiKey`.
    pub async fn remove_runtime_api_key(&self, provider_id: &str) {
        self.overrides.lock().await.remove(provider_id);
    }

    /// `hasRuntimeApiKey`.
    pub async fn has_runtime_api_key(&self, provider_id: &str) -> bool {
        self.overrides.lock().await.contains_key(provider_id)
    }

    /// Resolves when every modification started so far is written or
    /// failed. An OAuth refresh may already have spent the single-use
    /// refresh token, so exiting before its result is written would
    /// leave only the spent token in auth.json (upstream `settled`,
    /// #11692).
    ///
    /// The modification must be driven to completion for this to
    /// observe it: the OAuth rotation dispatch owns its `modify`
    /// future inside a spawned task, exactly so a cancelled requester
    /// cannot end the write early.
    ///
    /// # Errors
    /// Never fails; the `Result` reserves the failure channel for
    /// callers that must distinguish drain errors.
    pub async fn settled(&self) -> Result<(), AuthError> {
        // Closing enables wait-at-zero; it does not prevent future tracking.
        self.pending.close();
        self.pending.wait().await;
        Ok(())
    }
}

impl CredentialStore for RuntimeCredentials {
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let key = self.overrides.lock().await.get(provider_id).cloned();
            match key {
                Some(key) => Ok(Some(Credential::ApiKey(
                    crate::auth::types::ApiKeyCredential {
                        key: Some(secrecy::SecretString::from(key)),
                        env: None,
                    },
                ))),
                None => self.store.read(provider_id).await,
            }
        })
    }

    fn list(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>> {
        Box::pin(async move {
            let mut entries: HashMap<String, CredentialInfo> = self
                .store
                .list()
                .await?
                .into_iter()
                .map(|e| (e.provider_id.clone(), e))
                .collect();
            for provider_id in self.overrides.lock().await.keys() {
                entries.insert(
                    provider_id.clone(),
                    CredentialInfo {
                        provider_id: provider_id.clone(),
                        type_: "api_key",
                    },
                );
            }
            Ok(entries.into_values().collect())
        })
    }

    fn modify<'a>(
        &'a self,
        provider_id: &'a str,
        f: ModifyFn<'a>,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let _pending = self.pending.token();
            self.store.modify(provider_id, f).await
        })
    }

    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let _pending = self.pending.token();
            self.store.delete(provider_id).await?;
            self.overrides.lock().await.remove(provider_id);
            Ok(())
        })
    }
}
