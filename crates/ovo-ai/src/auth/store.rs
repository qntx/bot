// Ported from earendil-works/pi packages/ai/src/auth/credential-store.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/auth/types.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/runtime-credentials.ts (MIT).
//! `CredentialStore` + `InMemoryCredentialStore` + `RuntimeCredentials`.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::sync::{Mutex, OwnedSemaphorePermit, Semaphore, oneshot};
use tokio_util::task::TaskTracker;

use crate::auth::resolve::OAuthRotation;
use crate::auth::types::{
    AuthError, Credential, CredentialInfo, GrantReservation, OAuthCredential,
};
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

type Decision = BoxFuture<'static, Result<Option<Credential>, AuthError>>;

/// Owned work handed to a store for the full duration of its transaction.
///
/// Forward this value intact through overlays so a rotation cannot lose its
/// dispatch barrier or the worker outlive its drain registration.
pub struct CredentialMutation(Change);

enum Change {
    Modify(
        oneshot::Sender<Option<Credential>>,
        oneshot::Receiver<Decision>,
    ),
    Rotate(OAuthRotation),
}

impl std::fmt::Debug for CredentialMutation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CredentialMutation").finish_non_exhaustive()
    }
}

impl CredentialMutation {
    pub(super) const fn rotation(rotation: OAuthRotation) -> Self {
        Self(Change::Rotate(rotation))
    }

    /// Run under the writer lock. `reserve` must mark the current grant
    /// pending before dispatch and refuse a pending grant. Keep that record
    /// until a replacement commits, including across crashes for disk stores.
    ///
    /// # Errors
    /// Propagate a rejection without replacing the stored credential.
    pub async fn run(
        self,
        current: Option<Credential>,
        reserve: impl FnOnce(&OAuthCredential) -> Result<GrantReservation, AuthError>,
    ) -> Result<Option<Credential>, AuthError> {
        match self.0 {
            Change::Modify(send, work) => {
                if send.send(current).is_err() {
                    return Ok(None);
                }
                match work.await {
                    Ok(change) => change.await,
                    Err(_) => Ok(None),
                }
            }
            Change::Rotate(rotation) => rotation.run(current, reserve).await,
        }
    }
}

/// `CredentialStore` (`auth/types.ts`): app-owned credential storage.
/// Keyed by `Provider.id`, one credential per provider.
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
        Box::pin(async move {
            // Only the callback borrows the caller. The worker owns its
            // returned future, or skips it if the caller has already left.
            let (send, receive) = oneshot::channel();
            let (submit, work) = oneshot::channel();
            let mutation = CredentialMutation(Change::Modify(send, work));
            let (result, ()) = tokio::join!(self.mutate(provider_id, mutation), async move {
                if let Ok(current) = receive.await {
                    drop(submit.send(f(current)));
                }
            });
            result
        })
    }

    /// Serialize a modification or rotation with all other writes to this
    /// provider. Run [`CredentialMutation::run`] on the locked snapshot and
    /// return the credential after commit or the unchanged value on a no-op.
    fn mutate<'a>(
        &'a self,
        provider_id: &'a str,
        mutation: CredentialMutation,
    ) -> BoxFuture<'a, Result<Option<Credential>, AuthError>>;

    /// `delete`: remove a credential; serialized against `modify`.
    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>>;
}

/// `InMemoryCredentialStore`: one FIFO mutation queue per provider.
/// Reads see the last committed value even during a refresh.
#[derive(Default)]
pub struct InMemoryCredentialStore {
    credentials: Mutex<HashMap<String, Arc<MemoryEntry>>>,
    writers: Mutex<HashMap<String, Arc<Semaphore>>>,
}

struct MemoryEntry {
    credential: Credential,
    pending: AtomicBool,
}

impl MemoryEntry {
    fn reserve(entry: Option<&Self>) -> GrantReservation {
        if entry.is_some_and(|value| value.pending.swap(true, Ordering::Relaxed)) {
            GrantReservation::Pending
        } else {
            GrantReservation::Acquired
        }
    }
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

    async fn write_turn(&self, provider_id: &str) -> Result<OwnedSemaphorePermit, AuthError> {
        let queue = Arc::clone(
            self.writers
                .lock()
                .await
                .entry(provider_id.to_owned())
                .or_insert_with(|| Arc::new(Semaphore::new(1))),
        );
        queue
            .acquire_owned()
            .await
            .map_err(|_| AuthError::Io(std::io::Error::other("credential queue closed")))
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

    fn mutate<'a>(
        &'a self,
        provider_id: &'a str,
        mutation: CredentialMutation,
    ) -> BoxFuture<'a, Result<Option<Credential>, AuthError>> {
        Box::pin(async move {
            let _turn = self.write_turn(provider_id).await?;
            let entry = self.credentials.lock().await.get(provider_id).cloned();
            let current = entry.as_ref().map(|entry| entry.credential.clone());
            let next = mutation
                .run(current, |_| Ok(MemoryEntry::reserve(entry.as_deref())))
                .await?;
            match next {
                Some(credential) => {
                    self.credentials.lock().await.insert(
                        provider_id.to_owned(),
                        Arc::new(MemoryEntry {
                            credential: credential.clone(),
                            pending: AtomicBool::new(false),
                        }),
                    );
                    Ok(Some(credential))
                }
                None => Ok(entry.map(|entry| entry.credential.clone())),
            }
        })
    }

    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let _turn = self.write_turn(provider_id).await?;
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

    /// Resolves when every modification started so far is written or
    /// failed. An OAuth refresh may already have spent the single-use
    /// refresh token, so exiting before its result is written would
    /// leave only the spent token in auth.json (upstream `settled`,
    /// #11692).
    ///
    /// The tracker owns each mutation through commit, independently
    /// of the future waiting for its result.
    ///
    /// # Errors
    /// Never fails; the `Result` reserves the failure channel for
    /// callers that must distinguish drain errors.
    pub async fn settled(&self) -> Result<(), AuthError> {
        // Closing enables wait without preventing later registrations.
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

    fn mutate<'a>(
        &'a self,
        provider_id: &'a str,
        mutation: CredentialMutation,
    ) -> BoxFuture<'a, Result<Option<Credential>, AuthError>> {
        Box::pin(async move {
            let store = Arc::clone(&self.store);
            let provider = provider_id.to_owned();
            self.pending
                .spawn(async move { store.mutate(&provider, mutation).await })
                .await
                .map_err(mutation_failed)?
        })
    }

    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let store = Arc::clone(&self.store);
            let overrides = Arc::clone(&self.overrides);
            let provider = provider_id.to_owned();
            self.pending
                .spawn(async move {
                    store.delete(&provider).await?;
                    overrides.lock().await.remove(&provider);
                    Ok(())
                })
                .await
                .map_err(mutation_failed)?
        })
    }
}

fn mutation_failed(_: tokio::task::JoinError) -> AuthError {
    AuthError::Io(std::io::Error::other("credential mutation task failed"))
}
