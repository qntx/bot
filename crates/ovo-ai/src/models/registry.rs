//! `Models` registry core — providers, stores, queries.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use tokio_util::sync::CancellationToken;

use crate::auth::env::Env;
#[cfg(feature = "http")]
use crate::auth::file_read::FileRead;
use crate::auth::store::CredentialStore;
use crate::http::headers::ProviderHeaders;
use crate::identity::{ClientIdentity, merge_client_identity};
use crate::models_error::{ModelsError, ModelsErrorCode};
use crate::provider::{BoxFuture, Provider, is_model_type, model_ids};
use crate::types::model::ModelsStoreEntry;
use crate::types::model::{AnyModel, Model};

/// `ModelsStoreEntry` persistence (`models-store.ts`): keyed by
/// provider id; `write`/`delete` mutate, `read` returns the last
/// entry or `None`.
pub trait ModelsStore: Send + Sync {
    /// Store operations receive upstream's cancellation signal. An operation
    /// that has not started its mutation must not perform it after
    /// cancellation; an atomic commit already in progress finishes so the
    /// publication order remains intact.
    ///
    /// `read(providerId, { signal })`.
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
        signal: Option<&'a CancellationToken>,
    ) -> BoxFuture<'a, Result<Option<ModelsStoreEntry>, ModelsError>>;
    /// `write(providerId, entry, { signal })`.
    fn write<'a>(
        &'a self,
        provider_id: &'a str,
        entry: &'a ModelsStoreEntry,
        signal: Option<&'a CancellationToken>,
    ) -> BoxFuture<'a, Result<(), ModelsError>>;
    /// `delete(providerId, { signal })`.
    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
        signal: Option<&'a CancellationToken>,
    ) -> BoxFuture<'a, Result<(), ModelsError>>;
}
/// `InMemoryModelsStore` — the upstream default.
#[derive(Debug, Default)]
pub struct InMemoryModelsStore {
    entries: Mutex<HashMap<String, ModelsStoreEntry>>,
}
impl InMemoryModelsStore {
    /// Empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}
impl ModelsStore for InMemoryModelsStore {
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
        signal: Option<&'a CancellationToken>,
    ) -> BoxFuture<'a, Result<Option<ModelsStoreEntry>, ModelsError>> {
        Box::pin(async move {
            let entries = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if signal.is_some_and(CancellationToken::is_cancelled) {
                return Err(ModelsError::new(
                    ModelsErrorCode::ModelSource,
                    "Model store read cancelled",
                ));
            }
            Ok(entries.get(provider_id).cloned())
        })
    }

    fn write<'a>(
        &'a self,
        provider_id: &'a str,
        entry: &'a ModelsStoreEntry,
        signal: Option<&'a CancellationToken>,
    ) -> BoxFuture<'a, Result<(), ModelsError>> {
        Box::pin(async move {
            let mut entries = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if signal.is_some_and(CancellationToken::is_cancelled) {
                return Err(ModelsError::new(
                    ModelsErrorCode::ModelSource,
                    "Model store write cancelled",
                ));
            }
            entries.insert(provider_id.to_owned(), entry.clone());
            drop(entries);
            Ok(())
        })
    }

    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
        signal: Option<&'a CancellationToken>,
    ) -> BoxFuture<'a, Result<(), ModelsError>> {
        Box::pin(async move {
            let mut entries = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if signal.is_some_and(CancellationToken::is_cancelled) {
                return Err(ModelsError::new(
                    ModelsErrorCode::ModelSource,
                    "Model store delete cancelled",
                ));
            }
            entries.remove(provider_id);
            drop(entries);
            Ok(())
        })
    }
}
/// `mergeHeaders` — case-insensitive: `override` keys replace any
/// `base` key with the same lowercase name, then append.
#[must_use]
pub fn merge_headers(
    base: Option<&ProviderHeaders>,
    override_headers: Option<&ProviderHeaders>,
) -> Option<ProviderHeaders> {
    if base.is_none() && override_headers.is_none() {
        return None;
    }
    let mut merged = base.cloned().unwrap_or_default();
    for (name, value) in override_headers.cloned().unwrap_or_default() {
        let lower = name.to_lowercase();
        let existing: Vec<String> = merged
            .keys()
            .filter(|k| k.to_lowercase() == lower)
            .cloned()
            .collect();
        for key in existing {
            merged.shift_remove(&key);
        }
        merged.insert(name, value);
    }
    Some(merged)
}
/// `hasApi(model, api)` — chat + api-family check.
#[must_use]
pub fn has_api(model: &AnyModel, api: &str) -> bool {
    match model {
        AnyModel::Chat(m) => m.api.as_str() == api,
        _ => false,
    }
}
/// `modelsAreEqual(a, b)` — type + id + provider.
#[must_use]
pub fn models_are_equal(a: &AnyModel, b: &AnyModel) -> bool {
    crate::provider::model_type(a) == crate::provider::model_type(b)
        && model_ids(a).1 == model_ids(b).1
        && model_ids(a).0 == model_ids(b).0
}
/// `CreateModelsOptions` — `credentials`, `modelsStore`, `env`,
/// `identity`.
#[derive(Default)]
#[non_exhaustive]
pub struct CreateModelsOptions {
    /// `credentials` — `InMemoryCredentialStore` when omitted.
    pub credentials: Option<Arc<dyn CredentialStore>>,
    /// `modelsStore` — `InMemoryModelsStore` when omitted.
    pub models_store: Option<Arc<dyn ModelsStore>>,
    /// `env` — ambient env for auth resolution (host injects
    /// `ProcessEnv` or a snapshot).
    pub env: Option<Arc<dyn Env>>,
    /// `fileExists` — host-injected filesystem probe for auth
    /// resolution (Vertex ADC); defaults to nothing exists.
    pub file_exists: Option<Arc<dyn crate::auth::file_exists::FileExists>>,
    /// Host-injected file-content access for auth credential files
    /// (Vertex ADC); defaults to no readable files.
    #[cfg(feature = "http")]
    pub file_read: Option<Arc<dyn FileRead>>,
    /// `identity` — the default identity for every request.
    pub identity: Option<ClientIdentity>,
}
impl std::fmt::Debug for CreateModelsOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CreateModelsOptions")
            .finish_non_exhaustive()
    }
}
#[derive(Default)]
struct Providers {
    entries: Vec<Registration>,
    generation: u64,
}

struct Registration {
    id: String,
    provider: Arc<dyn Provider>,
    generation: u64,
    controller: Option<tokio_util::sync::DropGuard>,
}

/// `Registry` — the shared state every `Models` handle reads and
/// mutates; `withClientIdentity` wrappers alias it.
pub(super) struct Registry {
    /// `providers` — insertion-ordered like upstream's `Map`.
    providers: RwLock<Providers>,
    /// `credentials`.
    pub(super) credentials: Arc<dyn CredentialStore>,
    /// `modelsStore`.
    pub(super) store: Arc<dyn ModelsStore>,
    /// `env`.
    pub(super) env: Arc<dyn Env>,
    /// `fileExists`.
    pub(super) file_exists: Arc<dyn crate::auth::file_exists::FileExists>,
    /// Credential-file reads.
    #[cfg(feature = "http")]
    pub(super) file_read: Arc<dyn FileRead>,
    /// Per-provider publication serialization chain.
    pub(super) publication_chains: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}
/// `Models` — a handle over a shared `Registry` plus this handle's
/// default `identity`. Mutations through any handle are visible to
/// the others, like upstream's shared `ModelsRegistry`.
pub struct Models {
    /// The shared registry.
    pub(super) registry: Arc<Registry>,
    /// This handle's default request identity.
    pub(super) identity: Option<ClientIdentity>,
}
impl std::fmt::Debug for Registry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Registry").finish_non_exhaustive()
    }
}
impl std::fmt::Debug for Models {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Models").finish_non_exhaustive()
    }
}
/// `createModels(options)`.
#[must_use]
pub fn create_models(options: CreateModelsOptions) -> Arc<Models> {
    Arc::new(Models {
        registry: Arc::new(Registry {
            providers: RwLock::default(),
            credentials: options
                .credentials
                .map_or_else(default_credentials, Arc::from),
            store: options
                .models_store
                .map_or_else(default_models_store, Arc::from),
            env: options.env.map_or_else(default_env, Arc::from),
            file_exists: options
                .file_exists
                .map_or_else(default_file_exists, Arc::from),
            #[cfg(feature = "http")]
            file_read: options.file_read.map_or_else(default_file_read, Arc::from),
            publication_chains: Mutex::new(HashMap::new()),
        }),
        identity: options.identity,
    })
}
fn default_credentials() -> Arc<dyn CredentialStore> {
    Arc::new(crate::auth::store::InMemoryCredentialStore::new())
}
fn default_models_store() -> Arc<dyn ModelsStore> {
    Arc::new(InMemoryModelsStore::new())
}
fn default_env() -> Arc<dyn Env> {
    Arc::new(crate::auth::env::MapEnv::new([]))
}

/// Without a host probe no file exists — the conservative default,
/// mirroring the empty `MapEnv`.
fn default_file_exists() -> Arc<dyn crate::auth::file_exists::FileExists> {
    Arc::new(crate::auth::file_exists::MapFileExists::new([]))
}

/// Without a host reader no file can be read — the conservative default,
/// mirroring the empty `MapEnv`.
#[cfg(feature = "http")]
fn default_file_read() -> Arc<dyn FileRead> {
    Arc::new(crate::auth::file_read::NoFileRead)
}
/// `withClientIdentity(models, identity)` — a wrapper sharing the
/// same `Registry`.
///
/// Its `identity` merges over the base handle's for every request,
/// field by field (base → wrapper → options); mutators on either
/// handle are visible to the other.
#[must_use]
#[expect(
    clippy::needless_pass_by_value,
    reason = "the upstream  signature takes ownership"
)]
pub fn with_client_identity(models: &Models, identity: ClientIdentity) -> Arc<Models> {
    Arc::new(Models {
        registry: Arc::clone(&models.registry),
        identity: merge_client_identity(&[models.identity.as_ref(), Some(&identity)]),
    })
}

impl Registry {
    fn providers(&self) -> std::sync::RwLockWriteGuard<'_, Providers> {
        self.providers
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    // Hook discovery runs outside the lock and can itself replace the provider.
    pub(super) fn claim_refresh(
        &self,
        provider: &Arc<dyn Provider>,
        signal: &CancellationToken,
    ) -> Option<u64> {
        let mut providers = self.providers();
        let Providers {
            entries,
            generation,
        } = &mut *providers;
        let slot = entries
            .iter_mut()
            .find(|slot| Arc::ptr_eq(&slot.provider, provider))?;
        *generation += 1;
        slot.generation = *generation;
        let old = slot.controller.replace(signal.clone().drop_guard());
        let claimed = slot.generation;
        drop(providers);
        drop(old);
        Some(claimed)
    }

    pub(super) fn is_current(&self, id: &str, generation: u64) -> bool {
        self.providers
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .iter()
            .any(|slot| slot.id == id && slot.generation == generation)
    }

    pub(super) fn finish_refresh(&self, id: &str, generation: u64) {
        let mut providers = self.providers();
        if let Some(slot) = providers
            .entries
            .iter_mut()
            .find(|slot| slot.id == id && slot.generation == generation)
            && let Some(controller) = slot.controller.take()
        {
            drop(controller.disarm());
        }
    }
}

impl Models {
    /// The registry's ambient auth environment, for built-in providers
    /// whose adapters continue auth resolution after dispatch.
    #[cfg(feature = "http")]
    pub(crate) fn auth_env(&self) -> &Arc<dyn Env> {
        &self.registry.env
    }

    /// The registry's credential-file reader, for built-in providers whose
    /// adapters load host credentials after dispatch.
    #[cfg(feature = "http")]
    pub(crate) fn file_read(&self) -> &Arc<dyn FileRead> {
        &self.registry.file_read
    }

    /// `setProvider` — upsert/replace by `provider.id`.
    pub fn set_provider(&self, provider: Arc<dyn Provider>) {
        let next = Registration {
            id: provider.id().to_owned(),
            provider,
            generation: 0,
            controller: None,
        };
        let mut providers = self.registry.providers();
        // Keep insertion order and retire the old provider outside the lock.
        if let Some(slot) = providers.entries.iter_mut().find(|slot| slot.id == next.id) {
            let old = std::mem::replace(slot, next);
            drop(providers);
            drop(old);
        } else {
            providers.entries.push(next);
        }
    }
    /// `deleteProvider`.
    pub fn delete_provider(&self, id: &str) {
        let mut providers = self.registry.providers();
        if let Some(index) = providers.entries.iter().position(|slot| slot.id == id) {
            let old = providers.entries.remove(index);
            drop(providers);
            drop(old);
        }
    }
    /// `clearProviders`.
    pub fn clear_providers(&self) {
        let retired = std::mem::take(&mut self.registry.providers().entries);
        drop(retired);
    }
    /// `getProviders()`.
    #[must_use]
    pub fn get_providers(&self) -> Vec<Arc<dyn Provider>> {
        self.registry
            .providers
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .iter()
            .map(|slot| Arc::clone(&slot.provider))
            .collect()
    }
    /// `getProvider(id)`.
    #[must_use]
    pub fn get_provider(&self, id: &str) -> Option<Arc<dyn Provider>> {
        self.registry
            .providers
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .iter()
            .find(|slot| slot.id == id)
            .map(|slot| Arc::clone(&slot.provider))
    }
    /// `getModels(provider?)` — best-effort (upstream swallows
    /// throwing providers; ours can't throw, matching that).
    #[must_use]
    pub fn get_models(&self, provider: Option<&str>) -> Vec<Model> {
        // Upstream swallows provider `getModels` failures at listing —
        // the throwing analogue of a sync method is a panic.
        provider.map_or_else(
            || {
                self.get_providers()
                    .into_iter()
                    .flat_map(|p| p.get_models().iter().cloned().collect::<Vec<_>>())
                    .collect()
            },
            |id| {
                self.get_provider(id)
                    .map_or_else(Vec::new, |p| p.get_models().to_vec())
            },
        )
    }
    /// `getAllModels(provider?)`.
    #[must_use]
    pub fn get_all_models(&self, provider: Option<&str>) -> Vec<AnyModel> {
        provider.map_or_else(
            || {
                self.get_providers()
                    .into_iter()
                    .flat_map(|p| p.get_all_models().iter().cloned().collect::<Vec<_>>())
                    .collect()
            },
            |id| {
                self.get_provider(id)
                    .map_or_else(Vec::new, |p| p.get_all_models().to_vec())
            },
        )
    }
    /// `getModelsOfType(type, provider?)`.
    #[must_use]
    pub fn get_models_of_type(
        &self,
        kind: crate::provider::ModelType,
        provider: Option<&str>,
    ) -> Vec<AnyModel> {
        self.get_all_models(provider)
            .into_iter()
            .filter(|m| is_model_type(m, kind))
            .collect()
    }
    /// `getModel(provider, id)` — chat lookup.
    #[must_use]
    pub fn get_model(&self, provider: &str, id: &str) -> Option<Model> {
        self.get_provider(provider)
            .and_then(|p| p.get_models().iter().find(|m| m.id == id).cloned())
    }
    /// `getModelOfType(type, provider, id)`.
    #[must_use]
    pub fn get_model_of_type(
        &self,
        kind: crate::provider::ModelType,
        provider: &str,
        id: &str,
    ) -> Option<AnyModel> {
        self.get_provider(provider).and_then(|p| {
            p.get_all_models()
                .iter()
                .find(|m| is_model_type(m, kind) && model_ids(m).1 == id)
                .cloned()
        })
    }
    /// `requireProvider` — `ModelsError("provider")` on miss.
    pub(super) fn require_provider(
        &self,
        model: &AnyModel,
    ) -> Result<Arc<dyn Provider>, ModelsError> {
        self.get_provider(model_ids(model).0).ok_or_else(|| {
            ModelsError::new(
                ModelsErrorCode::Provider,
                format!("Unknown provider: {}", model_ids(model).0),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(checked_at: i64) -> ModelsStoreEntry {
        ModelsStoreEntry {
            models: Vec::new(),
            checked_at: Some(checked_at),
            last_modified: None,
            etag: None,
        }
    }

    #[tokio::test]
    async fn cancelled_mutations_preserve_the_previous_entry() {
        let store = InMemoryModelsStore::new();
        assert!(store.write("alpha", &entry(1), None).await.is_ok());
        let cancelled = CancellationToken::new();
        cancelled.cancel();

        let write = store.write("alpha", &entry(2), Some(&cancelled)).await;
        assert!(
            matches!(
                write,
                Err(ref error) if error.code == ModelsErrorCode::ModelSource
            ),
            "cancelled write: {write:?}"
        );
        let delete = store.delete("alpha", Some(&cancelled)).await;
        assert!(
            matches!(
                delete,
                Err(ref error) if error.code == ModelsErrorCode::ModelSource
            ),
            "cancelled delete: {delete:?}"
        );
        let read = store.read("alpha", Some(&cancelled)).await;
        assert!(
            matches!(
                read,
                Err(ref error) if error.code == ModelsErrorCode::ModelSource
            ),
            "cancelled read: {read:?}"
        );
        let stored = store.read("alpha", None).await;
        assert!(
            matches!(stored, Ok(Some(ref entry)) if entry.checked_at == Some(1)),
            "stored entry: {stored:?}"
        );
    }
}
