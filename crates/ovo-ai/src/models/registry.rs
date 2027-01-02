// Ported from earendil-works/pi packages/ai/src/models-store.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/models.ts (MIT).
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
    /// Optional single-snapshot read of all stored provider entries.
    ///
    /// Returning `Ok(None)` instructs [`crate::models::Models::refresh`] to
    /// fall back to per-provider [`Self::read`] calls.
    fn read_all<'a>(
        &'a self,
        signal: Option<&'a CancellationToken>,
    ) -> BoxFuture<'a, Result<Option<HashMap<String, ModelsStoreEntry>>, ModelsError>> {
        let _ = signal;
        Box::pin(async { Ok(None) })
    }
    /// Conditionally write `entry` for `provider_id` only when the persisted
    /// entry still matches `expected`. Returns `Ok(false)` on rival mismatch.
    fn revalidate<'a>(
        &'a self,
        provider_id: &'a str,
        expected: Option<&'a ModelsStoreEntry>,
        entry: &'a ModelsStoreEntry,
        signal: Option<&'a CancellationToken>,
    ) -> BoxFuture<'a, Result<bool, ModelsError>> {
        let _ = expected;
        Box::pin(async move {
            self.write(provider_id, entry, signal).await?;
            Ok(true)
        })
    }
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

    fn read_all<'a>(
        &'a self,
        signal: Option<&'a CancellationToken>,
    ) -> BoxFuture<'a, Result<Option<HashMap<String, ModelsStoreEntry>>, ModelsError>> {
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
            Ok(Some(entries.clone()))
        })
    }

    fn revalidate<'a>(
        &'a self,
        provider_id: &'a str,
        expected: Option<&'a ModelsStoreEntry>,
        entry: &'a ModelsStoreEntry,
        signal: Option<&'a CancellationToken>,
    ) -> BoxFuture<'a, Result<bool, ModelsError>> {
        Box::pin(async move {
            let expected_value = encode_optional_entry(expected)?;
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
            let current_value = encode_optional_entry(entries.get(provider_id))?;
            if current_value != expected_value {
                return Ok(false);
            }
            entries.insert(provider_id.to_owned(), entry.clone());
            drop(entries);
            Ok(true)
        })
    }
}

fn encode_optional_entry(
    entry: Option<&ModelsStoreEntry>,
) -> Result<Option<serde_json::Value>, ModelsError> {
    entry
        .map(serde_json::to_value)
        .transpose()
        .map_err(|error| ModelsError::new(ModelsErrorCode::ModelSource, error.to_string()))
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
    if let Some(overrides) = override_headers {
        for (name, value) in overrides {
            // `serde_json` uses `preserve_order` (`IndexMap::retain`), keeping
            // relative insertion order for the remaining headers.
            merged.retain(|key, _| !key.eq_ignore_ascii_case(name));
            merged.insert(name.clone(), value.clone());
        }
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
    /// `Date.now()` for OAuth expiry decisions: milliseconds since the
    /// Unix epoch. Defaults to the wall clock; tests inject exact
    /// instants so the five-minute refresh-window boundary is
    /// reproducible.
    pub clock: Option<crate::auth::resolve::AuthClock>,
}
impl std::fmt::Debug for CreateModelsOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CreateModelsOptions")
            .finish_non_exhaustive()
    }
}
/// `Registry` — the shared state every `Models` handle reads and
/// mutates; `withClientIdentity` wrappers alias it.
pub(super) struct Registry {
    /// `providers` — insertion-ordered like upstream's `Map`.
    pub(super) providers: RwLock<Vec<Arc<dyn Provider>>>,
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
    /// Per-provider refresh generation — a supersede bumps it.
    pub(super) refresh_generations: Mutex<HashMap<String, u64>>,
    /// Per-provider linked `AbortSignal.any` tokens.
    pub(super) refresh_controllers: Mutex<HashMap<String, CancellationToken>>,
    /// Per-provider publication serialization chain.
    pub(super) publication_chains: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    /// `Date.now()` for OAuth expiry decisions.
    pub(super) clock: crate::auth::resolve::AuthClock,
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
            providers: RwLock::new(Vec::new()),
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
            refresh_generations: Mutex::new(HashMap::new()),
            refresh_controllers: Mutex::new(HashMap::new()),
            publication_chains: Mutex::new(HashMap::new()),
            clock: options
                .clock
                .unwrap_or_else(crate::auth::resolve::system_clock),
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

impl Models {
    /// The registry's ambient auth environment, for built-in providers
    /// whose adapters continue auth resolution after dispatch.
    #[cfg(feature = "http")]
    pub(crate) fn auth_env(&self) -> &Arc<dyn Env> {
        &self.registry.env
    }

    /// Built-in exchanges timestamp replies with the same clock used to check expiry.
    #[cfg(feature = "http")]
    pub(crate) fn auth_clock(&self) -> &crate::auth::resolve::AuthClock {
        &self.registry.clock
    }

    /// The registry's credential-file reader, for built-in providers whose
    /// adapters load host credentials after dispatch.
    #[cfg(feature = "http")]
    pub(crate) fn file_read(&self) -> &Arc<dyn FileRead> {
        &self.registry.file_read
    }

    /// `setProvider` — upsert/replace by `provider.id`.
    pub fn set_provider(&self, provider: Arc<dyn Provider>) {
        self.supersede_provider_refresh(provider.id());
        // JS `Map.set` keeps the entry's position on replace.
        let mut providers = self
            .registry
            .providers
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match providers.iter().position(|p| p.id() == provider.id()) {
            Some(index) => {
                if let Some(slot) = providers.get_mut(index) {
                    *slot = provider;
                }
            }
            None => providers.push(provider),
        }
    }
    /// `deleteProvider`.
    pub fn delete_provider(&self, id: &str) {
        self.supersede_provider_refresh(id);
        self.registry
            .providers
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|p| p.id() != id);
    }
    /// `clearProviders`.
    pub fn clear_providers(&self) {
        let ids: Vec<String> = {
            let providers = self
                .registry
                .providers
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let controllers = self
                .registry
                .refresh_controllers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            providers
                .iter()
                .map(|p| p.id().to_owned())
                .chain(controllers.keys().cloned())
                .collect::<std::collections::HashSet<_>>()
                .into_iter()
                .collect()
        };
        for id in ids {
            self.supersede_provider_refresh(&id);
        }
        self.registry
            .providers
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
    /// `getProviders()`.
    #[must_use]
    pub fn get_providers(&self) -> Vec<Arc<dyn Provider>> {
        self.registry
            .providers
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
    /// `getProvider(id)`.
    #[must_use]
    pub fn get_provider(&self, id: &str) -> Option<Arc<dyn Provider>> {
        self.registry
            .providers
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .find(|p| p.id() == id)
            .cloned()
    }
    /// `getModels(provider?)` — best-effort (upstream swallows
    /// throwing providers; ours can't throw, matching that).
    #[must_use]
    pub fn get_models(&self, provider: Option<&str>) -> Vec<Model> {
        // Upstream swallows provider `getModels` failures at listing —
        // the throwing analogue of a sync method is a panic.
        provider.map_or_else(
            || {
                let mut models = Vec::new();
                for entry in self.get_providers() {
                    models.extend_from_slice(&entry.get_models());
                }
                models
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
                let mut models = Vec::new();
                for entry in self.get_providers() {
                    models.extend_from_slice(&entry.get_all_models());
                }
                models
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
        provider_id: &str,
    ) -> Result<Arc<dyn Provider>, ModelsError> {
        self.get_provider(provider_id).ok_or_else(|| {
            ModelsError::new(
                ModelsErrorCode::Provider,
                format!("Unknown provider: {provider_id}"),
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
