// Ported from earendil-works/pi packages/ai/src/models.ts (MIT).
//! `Models` refresh — publication chains and scheduling.

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use tokio_util::sync::CancellationToken;

use super::registry::{Models, Registry};
use crate::auth::types::{ApiKeyCredential, Credential};
use crate::models_error::{ModelsError, ModelsErrorCode};
use crate::provider::{
    BoxFuture, ModelsPublication, PersistAction, Provider, RefreshModelsAuth, RefreshModelsContext,
};
use crate::types::model::ModelsStoreEntry;

/// `ModelsRefreshOptions` — `allowNetwork`, `providers`, `force`,
/// `signal`.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct ModelsRefreshOptions {
    /// `allowNetwork` (default true).
    pub allow_network: Option<bool>,
    /// Restrict to these provider ids.
    pub providers: Option<Vec<String>>,
    /// `force` — bypass freshness checks.
    pub force: Option<bool>,
    /// `signal` — upstream `AbortSignal`.
    pub signal: Option<CancellationToken>,
}
/// `ModelsRefreshResult` — `aborted` + per-provider errors.
#[derive(Debug)]
pub struct ModelsRefreshResult {
    /// The refresh was cancelled.
    pub aborted: bool,
    /// Errors by provider id.
    pub errors: HashMap<String, ModelsError>,
}
pub(super) enum StoredSnapshot {
    Unread,
    Read(Option<ModelsStoreEntry>),
}

/// The pieces `refresh_phase` threads into
/// `runProviderRefreshPhase`.
pub(super) struct RefreshPhase<'a> {
    credential: Option<Credential>,
    stored: Option<ModelsStoreEntry>,
    allow_network: bool,
    force: Option<bool>,
    generation: u64,
    signal: &'a CancellationToken,
}
fn record_snapshot_error(
    refreshable: &[Arc<dyn Provider>],
    caller: &CancellationToken,
    error: &ModelsError,
    errors: &mut HashMap<String, ModelsError>,
) {
    if caller.is_cancelled() {
        return;
    }
    let detail = error.to_string();
    for provider in refreshable {
        errors.insert(
            provider.id().to_owned(),
            ModelsError::with_cause(
                error.code,
                format!("Model catalog store read failed for {}", provider.id()),
                &detail,
            ),
        );
    }
}

/// One `publishProviderModels` execution — serialized per provider,
/// persistence before `update`, superseded/cancelled → `false`.
/// One `publish` call — serialized per provider through the chain
/// mutex fetched at publish time, persistence before `update`. The
/// generation and signal are checked live against the registry
/// before persisting and again before `update` (upstream L525/L533):
/// a superseded or cancelled publication returns `false` without
/// writing.
async fn publish_one(
    provider_id: String,
    generation: u64,
    publication: ModelsPublication,
    registry: Weak<Registry>,
    signal: CancellationToken,
) -> Result<bool, ModelsError> {
    let Some(registry) = registry.upgrade() else {
        return Ok(false);
    };
    // Fetch (or create) this provider's chain at publish time — the
    // map entry is the single ordering point for all publications.
    let chain = Arc::clone(
        registry
            .publication_chains
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(provider_id.clone())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
    );
    let body = async {
        let _guard = chain.lock().await;
        let live = || {
            !signal.is_cancelled()
                && registry
                    .refresh_generations
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(provider_id.as_str())
                    .copied()
                    == Some(generation)
        };
        if !live() {
            return Ok(false);
        }
        // Store failures reject the publish — the provider's refresh
        // fails with the store's `model_source` error.
        match publication.persist {
            PersistAction::Delete => registry.store.delete(&provider_id, Some(&signal)).await?,
            PersistAction::Write(entry) => {
                registry
                    .store
                    .write(&provider_id, &entry, Some(&signal))
                    .await?;
            }
            PersistAction::Revalidate { expected, entry } => {
                if !registry
                    .store
                    .revalidate(&provider_id, expected.as_ref(), &entry, Some(&signal))
                    .await?
                {
                    return Ok(false);
                }
            }
            PersistAction::Unchanged => {}
        }
        if !live() {
            return Ok(false);
        }
        if let Some(update) = publication.update {
            update();
        }
        Ok(true)
    };
    let result = body.await;
    // Settled tail cleanup — remove the entry only when it is still
    // ours and nobody else holds a clone (map + ours = refcount 2).
    let mut chains = registry
        .publication_chains
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if chains
        .get(provider_id.as_str())
        .is_some_and(|c| Arc::ptr_eq(c, &chain) && Arc::strong_count(c) == 2)
    {
        chains.remove(provider_id.as_str());
    }
    drop(chains);
    result
}
impl Models {
    pub(super) fn supersede_provider_refresh(&self, provider_id: &str) -> u64 {
        let generation = {
            let mut generations = self
                .registry
                .refresh_generations
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let generation = generations.get(provider_id).map_or(0, |g| *g) + 1;
            generations.insert(provider_id.to_owned(), generation);
            generation
        };
        {
            let mut controllers = self
                .registry
                .refresh_controllers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(previous) = controllers.remove(provider_id) {
                previous.cancel();
            }
        }
        generation
    }
    /// `refresh(options)` — offline restore then network refresh for
    /// dynamic providers; errors collect per-provider.
    ///
    /// # Errors
    /// Individual provider failures land in
    /// [`ModelsRefreshResult::errors`]; this method itself does not
    /// reject.
    pub async fn refresh(&self, options: ModelsRefreshOptions) -> ModelsRefreshResult {
        // Upstream `refresh` — `raceWithAbortSignal` per provider op,
        // `{aborted: callerSignal.aborted, errors}` (models.ts:567-624).
        let allow_network = options.allow_network.unwrap_or(true);
        let mut errors = HashMap::new();
        let caller = options.signal.clone().unwrap_or_default();
        if caller.is_cancelled() {
            return ModelsRefreshResult {
                aborted: true,
                errors,
            };
        }
        let selected: Option<std::collections::HashSet<String>> =
            options.providers.map(|p| p.into_iter().collect());
        // Only providers with a `refreshModels` hook run — static
        // providers get no generation bump, controller, or store
        // read (upstream `fetchModels ? … : undefined`).
        let refreshable: Vec<Arc<dyn Provider>> = self
            .get_providers()
            .into_iter()
            .filter(|p| selected.as_ref().is_none_or(|s| s.contains(p.id())))
            .filter(|p| p.refresh_models().is_some())
            .collect();
        let snapshot = if refreshable.is_empty() {
            None
        } else {
            let outcome = tokio::select! {
                outcome = self.registry.store.read_all(Some(&caller)) => outcome,
                () = caller.cancelled() => {
                    return ModelsRefreshResult {
                        aborted: true,
                        errors,
                    };
                }
            };
            match outcome {
                Ok(snapshot) => snapshot,
                Err(error) => {
                    record_snapshot_error(&refreshable, &caller, &error, &mut errors);
                    return ModelsRefreshResult {
                        aborted: caller.is_cancelled(),
                        errors,
                    };
                }
            }
        };
        // `AbortSignal.any([callerSignal, controller.signal])` — a
        // child token is cancelled by either. Generations and
        // controllers are set up before the concurrent run.
        let mut signals = Vec::with_capacity(refreshable.len());
        for provider in &refreshable {
            let signal = caller.child_token();
            let generation = self.supersede_provider_refresh(provider.id());
            self.registry
                .refresh_controllers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(provider.id().to_owned(), signal.clone());
            signals.push((generation, signal));
        }
        let operations =
            refreshable
                .iter()
                .zip(&signals)
                .map(|(provider, (generation, signal))| {
                    let stored_snapshot =
                        snapshot.as_ref().map_or(StoredSnapshot::Unread, |entries| {
                            StoredSnapshot::Read(entries.get(provider.id()).cloned())
                        });
                    self.refresh_operation(
                        provider,
                        stored_snapshot,
                        allow_network,
                        options.force,
                        *generation,
                        signal,
                    )
                });
        // Upstream races the whole join against the caller signal.
        let join = futures::future::join_all(operations);
        tokio::select! {
            outcomes = join => {
                for ((provider, (generation, signal)), outcome) in
                    refreshable.iter().zip(&signals).zip(outcomes)
                {
                    // Cleanup is generation-checked — a supersede
                    // bumps it and owns the new controller slot.
                    let still_mine = self
                        .registry
                        .refresh_generations
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .get(provider.id())
                        .copied()
                        == Some(*generation);
                    if still_mine {
                        self.registry
                            .refresh_controllers
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .remove(provider.id());
                    }
                    // A cancellation is not a provider error.
                    if let Err(error) = outcome
                        && !signal.is_cancelled()
                    {
                        errors.insert(provider.id().to_owned(), error);
                    }
                }
            }
            () = caller.cancelled() => {}
        }
        ModelsRefreshResult {
            aborted: caller.is_cancelled(),
            errors,
        }
    }
    /// One provider's refresh operation (models.ts:577-601): stored
    /// credential → offline restore phase → `resolveRefreshCredential`
    /// → network phase. `raceWithAbortSignal` is a `tokio::select!` on
    /// the linked signal — a stuck provider does not block refresh.
    pub(super) async fn refresh_operation(
        &self,
        provider: &Arc<dyn Provider>,
        stored_snapshot: StoredSnapshot,
        allow_network: bool,
        force: Option<bool>,
        generation: u64,
        signal: &CancellationToken,
    ) -> Result<(), ModelsError> {
        // Upstream races the *whole* operation against the linked
        // signal — a cancel resolves `Ok(())` and cleanup always runs.
        let body = self.refresh_operation_body(
            provider,
            stored_snapshot,
            allow_network,
            force,
            generation,
            signal,
        );
        tokio::select! {
            result = body => result,
            () = signal.cancelled() => Ok(()),
        }
    }
    /// The refresh body — credential read, offline phase, credential
    /// resolution, network phase.
    pub(super) async fn refresh_operation_body(
        &self,
        provider: &Arc<dyn Provider>,
        stored_snapshot: StoredSnapshot,
        allow_network: bool,
        force: Option<bool>,
        generation: u64,
        signal: &CancellationToken,
    ) -> Result<(), ModelsError> {
        let auth_mode = provider.refresh_models_auth();
        let stored_credential = if !allow_network && auth_mode == RefreshModelsAuth::Configured {
            Ok(None)
        } else {
            self.read_credential(provider.as_ref()).await
        };
        // Store failures propagate unchanged into `errors` — the
        // provider's whole refresh operation fails.
        let stored = match stored_snapshot {
            StoredSnapshot::Read(entry) => entry,
            StoredSnapshot::Unread => {
                self.registry
                    .store
                    .read(provider.id(), Some(signal))
                    .await?
            }
        };
        self.refresh_phase(
            provider,
            RefreshPhase {
                credential: stored_credential.as_ref().ok().cloned().flatten(),
                stored: stored.clone(),
                allow_network: false,
                force: None,
                generation,
                signal,
            },
        )
        .await?;
        // Upstream reports the credential-read failure only after
        // the offline phase ran (models.ts:582-591).
        let stored_credential = stored_credential?;
        if !allow_network || signal.is_cancelled() {
            return Ok(());
        }
        let credential = if auth_mode == RefreshModelsAuth::Configured {
            if self
                .check_provider_auth(provider.as_ref(), stored_credential.as_ref(), signal)
                .await?
                .is_none()
            {
                return Ok(());
            }
            None
        } else {
            let Some(credential) = self
                .resolve_refresh_credential(provider.as_ref(), stored_credential.as_ref(), signal)
                .await?
            else {
                return Ok(());
            };
            Some(credential)
        };
        self.refresh_phase(
            provider,
            RefreshPhase {
                credential,
                stored,
                allow_network: true,
                force,
                generation,
                signal,
            },
        )
        .await
    }
    /// `runProviderRefreshPhase`. Cancellation is owned by
    /// `refresh_operation`'s outer `tokio::select!`.
    pub(super) async fn refresh_phase(
        &self,
        provider: &Arc<dyn Provider>,
        phase: RefreshPhase<'_>,
    ) -> Result<(), ModelsError> {
        let RefreshPhase {
            credential,
            stored,
            allow_network,
            force,
            generation,
            signal,
        } = phase;
        let publish = self.publish_for(provider.id(), generation, signal.clone());
        let Some(hook) = provider.refresh_models() else {
            return Ok(());
        };
        hook.refresh(RefreshModelsContext {
            credential,
            stored,
            publish,
            allow_network,
            force: if allow_network { force } else { None },
            signal: signal.clone(),
            base_url: provider.base_url().map(str::to_owned),
        })
        .await
    }
    /// `resolveRefreshCredential` (models.ts:626-652): an unexpired
    /// stored OAuth credential is used as-is; a truly expired one
    /// refreshes under the store lock — the catalog path's window is
    /// expiry itself, not the request path's five minutes. Otherwise
    /// the apiKey handler resolves the effective credential.
    pub(super) async fn resolve_refresh_credential(
        &self,
        provider: &dyn Provider,
        stored: Option<&Credential>,
        signal: &CancellationToken,
    ) -> Result<Option<Credential>, ModelsError> {
        if let Some(Credential::OAuth(credential)) = stored {
            let Some(oauth) = provider.auth().oauth.as_ref() else {
                return Ok(None);
            };
            if (self.registry.clock)() < credential.expires {
                return Ok(stored.cloned());
            }
            if signal.is_cancelled() {
                return Ok(None);
            }
            let clock = Arc::clone(&self.registry.clock);
            let needs_refresh: Arc<
                dyn Fn(&crate::auth::types::OAuthCredential) -> bool + Send + Sync,
            > = Arc::new(move |current: &crate::auth::types::OAuthCredential| {
                clock() >= current.expires
            });
            // A refresh that has started survives cancellation or a
            // superseding model refresh, so a rotated refresh token is
            // always persisted. A newer refresh then sees the fresh
            // credential.
            let post = crate::auth::resolve::refresh_stored_oauth_credential(
                Arc::clone(&self.registry.credentials),
                provider.id(),
                oauth,
                needs_refresh,
                signal,
            )
            .await
            .map_err(Self::auth_wrap)?;
            return Ok(post.map(Credential::OAuth));
        }
        let Some(api_key) = &provider.auth().api_key else {
            return Ok(None);
        };
        let credential = match stored {
            Some(Credential::ApiKey(c)) => Some(c.clone()),
            _ => None,
        };
        let result = (api_key.resolve)(crate::auth::resolve::ApiKeyResolveInput {
            credential: credential.as_ref(),
            env: self.registry.env.as_ref(),
            file_exists: self.registry.file_exists.as_ref(),
            signal,
        })
        .await
        .map_err(|e| ModelsError::new(ModelsErrorCode::Auth, e))?;
        Ok(result.map(|r| {
            Credential::ApiKey(ApiKeyCredential {
                key: r.auth.api_key,
                env: r.env,
            })
        }))
    }
    /// The generation-checked `publish` for `refresh` — serialized
    /// per provider, persistence before `update`, and superseded or
    /// cancelled publications return `false` (upstream
    /// `publishProviderModels`).
    pub(super) fn publish_for(
        &self,
        provider_id: &str,
        generation: u64,
        signal: CancellationToken,
    ) -> Arc<dyn Fn(ModelsPublication) -> BoxFuture<'static, Result<bool, ModelsError>> + Send + Sync>
    {
        let provider_id = provider_id.to_owned();
        let registry = Arc::downgrade(&self.registry);
        Arc::new(move |publication| {
            let provider_id = provider_id.clone();
            let registry = Weak::clone(&registry);
            let signal = signal.clone();
            Box::pin(publish_one(
                provider_id,
                generation,
                publication,
                registry,
                signal,
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::models::dispatch::lazy_stream_error;
    use crate::models::{CreateModelsOptions, ModelsStore, create_models};
    use crate::options::{SimpleStreamOptions, StreamOptions};
    use crate::provider::{Provider, ProviderAuth, RefreshModels, RefreshModelsContext};
    use crate::stream::AssistantStream;
    use crate::transcript::TranscriptContext;
    use crate::types::model::{AnyModel, Model};

    /// B3 — a publication from a superseded generation returns
    /// `false` and does not write, even when its token was not
    /// cancelled. `publish_for` is exercised directly — through
    /// `refresh` a supersede drops the in-flight hook future in the
    /// `select`, so the publish never executes.
    #[tokio::test]
    async fn superseded_publication_returns_false_without_writing() {
        let models = create_models(CreateModelsOptions::default());
        let signal = CancellationToken::new();
        let publish = models.publish_for("p", 1, signal);
        // Bump the generation without touching the publish's token.
        models
            .registry
            .refresh_generations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(String::from("p"), 2);
        let result = publish(ModelsPublication {
            persist: PersistAction::Write(ModelsStoreEntry {
                models: Vec::new(),
                checked_at: Some(0),
                last_modified: None,
                etag: None,
            }),
            update: None,
        })
        .await;
        assert!(result.is_ok(), "{result:?}");
        assert!(
            !result.unwrap_or(true),
            "superseded publish must return false"
        );
        let entry = models.registry.store.read("p", None).await;
        assert!(entry.is_ok(), "{entry:?}");
        assert!(
            entry.ok().flatten().is_none(),
            "superseded publish must not write"
        );
    }

    /// A provider with a `refreshModels` hook that publishes once.
    struct Refreshing {
        auth: ProviderAuth,
        models: Arc<[Model]>,
        all_models: Arc<[AnyModel]>,
    }

    impl Provider for Refreshing {
        fn id(&self) -> &'static str {
            "static"
        }
        fn name(&self) -> &'static str {
            "Static"
        }
        fn auth(&self) -> &ProviderAuth {
            &self.auth
        }
        fn get_models(&self) -> Arc<[Model]> {
            Arc::clone(&self.models)
        }
        fn get_all_models(&self) -> Arc<[AnyModel]> {
            Arc::clone(&self.all_models)
        }
        fn stream(
            &self,
            model: &Model,
            _context: TranscriptContext,
            _options: StreamOptions,
        ) -> AssistantStream {
            lazy_stream_error(model, String::from("no streams in this test"))
        }
        fn stream_simple(
            &self,
            model: &Model,
            _context: TranscriptContext,
            _options: SimpleStreamOptions,
        ) -> AssistantStream {
            lazy_stream_error(model, String::from("no streams in this test"))
        }
        fn refresh_models(&self) -> Option<&dyn RefreshModels> {
            Some(self)
        }
    }

    impl RefreshModels for Refreshing {
        fn refresh(&self, context: RefreshModelsContext) -> BoxFuture<'_, Result<(), ModelsError>> {
            Box::pin(async move {
                (context.publish)(ModelsPublication {
                    persist: PersistAction::Unchanged,
                    update: None,
                })
                .await?;
                Ok(())
            })
        }
    }

    fn fail_once(failed: &Mutex<bool>) -> Result<(), ModelsError> {
        let mut failed = failed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if std::mem::replace(&mut *failed, false) {
            Err(ModelsError::new(
                ModelsErrorCode::ModelSource,
                "write failed",
            ))
        } else {
            Ok(())
        }
    }

    /// A store that fails `write` once — exercises the error path's
    /// chain cleanup.
    struct FailOnce {
        failed: Mutex<bool>,
    }

    impl ModelsStore for FailOnce {
        fn read<'a>(
            &'a self,
            _provider_id: &'a str,
            _signal: Option<&'a CancellationToken>,
        ) -> BoxFuture<'a, Result<Option<ModelsStoreEntry>, ModelsError>> {
            Box::pin(async { Ok(None) })
        }
        fn write<'a>(
            &'a self,
            _provider_id: &'a str,
            _entry: &'a ModelsStoreEntry,
            _signal: Option<&'a CancellationToken>,
        ) -> BoxFuture<'a, Result<(), ModelsError>> {
            Box::pin(async move { fail_once(&self.failed) })
        }
        fn delete<'a>(
            &'a self,
            _provider_id: &'a str,
            _signal: Option<&'a CancellationToken>,
        ) -> BoxFuture<'a, Result<(), ModelsError>> {
            Box::pin(async { Ok(()) })
        }
    }

    fn push_tag(order: Arc<Mutex<Vec<u8>>>, tag: u8) -> impl Fn() + Send + 'static {
        move || {
            order
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(tag);
        }
    }

    /// B3 — queued publications run strictly in order and the map
    /// empties afterwards, including after a store-error publish.
    #[tokio::test]
    async fn publication_chains_serialize_and_clear() {
        let order = Arc::new(Mutex::new(Vec::<u8>::new()));
        let models = create_models(CreateModelsOptions {
            models_store: Some(Arc::new(FailOnce {
                failed: Mutex::new(true),
            })),
            ..CreateModelsOptions::default()
        });
        models
            .registry
            .refresh_generations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(String::from("p"), 1);
        let publish = |tag: u8| {
            models.publish_for("p", 1, CancellationToken::new())(ModelsPublication {
                persist: PersistAction::Unchanged,
                update: Some(Box::new(push_tag(Arc::clone(&order), tag))),
            })
        };
        // A runs, B and C wait on the same chain — updates must be
        // strictly ordered.
        let (a, b, c) = futures::future::join3(publish(1), publish(2), publish(3)).await;
        assert!(a.is_ok(), "{a:?}");
        assert!(b.is_ok(), "{b:?}");
        assert!(c.is_ok(), "{c:?}");
        assert_eq!(
            *order
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            vec![1, 2, 3]
        );
        // A store-error publication also clears its tail.
        let failing = models.publish_for("p", 1, CancellationToken::new())(ModelsPublication {
            persist: PersistAction::Write(ModelsStoreEntry {
                models: Vec::new(),
                checked_at: Some(0),
                last_modified: None,
                etag: None,
            }),
            update: None,
        });
        let result = failing.await;
        assert!(result.is_err(), "{result:?}");
        assert!(
            models
                .registry
                .publication_chains
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty(),
            "chains must be empty after all publications settle"
        );
    }

    /// B3 — `publication_chains` empties once the last tail settles.
    #[tokio::test]
    async fn publication_chains_clear_after_refresh_settles() {
        let models = create_models(CreateModelsOptions::default());
        models.set_provider(Arc::new(Refreshing {
            auth: ProviderAuth {
                api_key: None,
                oauth: None,
            },
            models: Vec::<Model>::new().into(),
            all_models: Vec::<AnyModel>::new().into(),
        }));
        let result = models.refresh(ModelsRefreshOptions::default()).await;
        assert!(result.errors.is_empty(), "{:?}", result.errors);
        assert!(
            models
                .registry
                .publication_chains
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty(),
            "publication_chains must be empty after refresh settles"
        );
    }
}
