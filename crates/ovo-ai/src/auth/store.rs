//! `CredentialStore` + `InMemoryCredentialStore` + `RuntimeCredentials`.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use tokio::sync::{Mutex, OwnedSemaphorePermit, Semaphore, oneshot};
use tokio_util::task::TaskTracker;

use crate::auth::types::{AuthError, Credential, CredentialInfo, GrantChange};
use crate::provider::BoxFuture;

/// `ModifyFn`: the `modify` callback.
///
/// Sees the current credential, returns the next (`None` leaves it
/// unchanged). A rejection propagates out of `modify` without writing,
/// so a failed OAuth rotation or a cancelled caller never replaces
/// the stored entry.
pub type ModifyFn<'a> = Box<dyn FnOnce(Option<Credential>) -> WriteFuture + Send + 'a>;

/// The owned part of a change, driven to completion by the transaction.
pub type WriteFuture = BoxFuture<'static, Result<Option<Credential>, AuthError>>;

/// Decision made against the locked credential, before any exchange begins.
pub enum Change {
    /// No longer due, deleted, or replaced by another kind.
    Unchanged,
    /// An ordinary edit that does not spend the stored grant. Keep any
    /// reservation if the refresh token itself does not change.
    Update(WriteFuture),
    /// Reserve the generation before polling this future. Keep it reserved
    /// on uncertain failure, including failure to persist a successful exchange.
    Exchange(WriteFuture),
}

impl std::fmt::Debug for Change {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Unchanged => "Unchanged",
            Self::Update(_) => "Update",
            Self::Exchange(_) => "Exchange",
        })
    }
}

/// Synchronous locked recheck returning an owned operation.
pub type Transaction = Box<dyn FnOnce(Option<Credential>) -> Result<Change, AuthError> + Send>;

/// `CredentialStore` (`auth/types.ts`): app-owned credential storage.
///
/// Keyed by `Provider.id`, one credential per provider. All mutations are
/// serialized per provider, including login, renewal and deletion.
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
    ) -> BoxFuture<'a, Result<Option<Credential>, AuthError>> {
        // Only the caller can invoke a borrowing callback. Once it hands
        // over the owned future the transaction no longer needs the caller.
        let (current_tx, current_rx) = oneshot::channel();
        let (change_tx, change_rx) = oneshot::channel::<WriteFuture>();
        let dispatch = async move {
            if let Ok(current) = current_rx.await {
                drop(change_tx.send(f(current)));
            }
        };
        let write = async move {
            match change_rx.await {
                Ok(change) => change.await,
                Err(_) => Ok(None),
            }
        };
        let transaction = self.transact(
            provider_id,
            Box::new(move |current| {
                drop(current_tx.send(current));
                Ok(Change::Update(Box::pin(write)))
            }),
        );
        Box::pin(async move {
            let (result, ()) = tokio::join!(transaction, dispatch);
            result
        })
    }

    /// Run the recheck under the write lock, reserve any single-use exchange
    /// before dispatch, and hold the lock through the commit. A repeated
    /// reservation must fail with [`AuthError::RefreshPending`].
    fn transact<'a>(
        &'a self,
        provider_id: &'a str,
        f: Transaction,
    ) -> BoxFuture<'a, Result<Option<Credential>, AuthError>>;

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
    credentials: Mutex<HashMap<String, Stored>>,
    writers: Mutex<HashMap<String, std::sync::Weak<Semaphore>>>,
}

struct Stored {
    credential: Credential,
    pending: bool,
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

    fn reserve(entry: Option<&mut Stored>) -> Result<(), AuthError> {
        let Some(
            entry @ Stored {
                credential: Credential::OAuth(_),
                ..
            },
        ) = entry
        else {
            return Err(AuthError::InvalidData("missing OAuth credential".into()));
        };
        if std::mem::replace(&mut entry.pending, true) {
            return Err(AuthError::RefreshPending);
        }
        Ok(())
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
        Box::pin(async move {
            Ok(self
                .credentials
                .lock()
                .await
                .get(provider_id)
                .map(|entry| entry.credential.clone()))
        })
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
                .map(|(provider_id, entry)| CredentialInfo {
                    provider_id: provider_id.clone(),
                    type_: entry.credential.type_tag(),
                })
                .collect())
        })
    }

    fn transact<'a>(
        &'a self,
        provider_id: &'a str,
        f: Transaction,
    ) -> BoxFuture<'a, Result<Option<Credential>, AuthError>> {
        Box::pin(async move {
            let _writer = self.writer(provider_id).await?;
            let current = self.read(provider_id).await?;
            let (change, write) = match f(current.clone())? {
                Change::Unchanged => return Ok(current),
                Change::Update(write) => (GrantChange::Edit, write),
                Change::Exchange(write) => {
                    Self::reserve(self.credentials.lock().await.get_mut(provider_id))?;
                    (GrantChange::Exchange, write)
                }
            };
            let result = write.await;
            if let Err(error) = &result
                && change.release_on_failure(error)
                && let Some(entry) = self.credentials.lock().await.get_mut(provider_id)
            {
                entry.pending = false;
            }
            let Some(credential) = result? else {
                return Ok(current);
            };
            let mut entries = self.credentials.lock().await;
            let pending = change.preserves_reservation(current.as_ref(), &credential)
                && entries.get(provider_id).is_some_and(|entry| entry.pending);
            entries.insert(
                provider_id.to_owned(),
                Stored {
                    credential: credential.clone(),
                    pending,
                },
            );
            drop(entries);
            Ok(Some(credential))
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
    store: Arc<dyn CredentialStore>,
    overrides: Arc<Mutex<HashMap<String, String>>>,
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
            store: Arc::from(store),
            overrides: Arc::default(),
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

    async fn run<T: Send + 'static>(
        &self,
        operation: impl Future<Output = Result<T, AuthError>> + Send + 'static,
    ) -> Result<T, AuthError> {
        let failed = || {
            AuthError::models(
                crate::models_error::ModelsErrorCode::Auth,
                "Credential transaction task failed",
            )
        };
        let handle = tokio::runtime::Handle::try_current().map_err(|_| failed())?;
        self.pending
            .spawn_on(operation, &handle)
            .await
            .map_err(|_| failed())?
    }

    /// Resolves when every modification started so far is written or
    /// failed. An OAuth refresh may already have spent the single-use
    /// refresh token, so exiting before its result is written would
    /// leave only the spent token in auth.json (upstream `settled`,
    /// #11692).
    ///
    /// Dropping a waiter does not detach the operation from this drain.
    /// Before dispatch a dropped `modify` waiter cancels its callback.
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

    fn transact<'a>(
        &'a self,
        provider_id: &'a str,
        f: Transaction,
    ) -> BoxFuture<'a, Result<Option<Credential>, AuthError>> {
        Box::pin(async move {
            let store = Arc::clone(&self.store);
            let id = provider_id.to_owned();
            self.run(async move { store.transact(&id, f).await }).await
        })
    }

    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let store = Arc::clone(&self.store);
            let overrides = Arc::clone(&self.overrides);
            let id = provider_id.to_owned();
            self.run(async move {
                store.delete(&id).await?;
                overrides.lock().await.remove(&id);
                Ok(())
            })
            .await
        })
    }
}
