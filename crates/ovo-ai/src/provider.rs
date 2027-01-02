// Ported from earendil-works/pi packages/ai/src/models.ts (MIT).
//! `Provider`/`ChatApi`/`ProviderSpec`/`create_provider` — `models.ts`.
//!
//! A provider is the runtime unit: metadata, auth, model lists, and
//! request behavior. `create_provider` assembles the declarative kind
//! every built-in provider uses; extension providers implement
//! [`Provider`] directly.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::auth::resolve::{ApiKeyAuth, OAuthAuth};
use crate::auth::types::Credential;
use crate::models_error::ModelsError;
use crate::options::{
    ClassifierOptions, DeferredCancelOptions, DeferredFetchOptions, ImagesOptions,
    SimpleStreamOptions, StreamOptions,
};
use crate::stream::{AssistantStream, StreamTimingChain};
use crate::transcript::TranscriptContext;
use crate::types::classifier::{ClassifierContext, ClassifierResult};
use crate::types::deferred::DeferredHandle;
use crate::types::images::{AssistantImages, ImagesContext};
use crate::types::model::{AnyModel, Model, ModelsStoreEntry};

/// `BoxFuture` for object-safe async APIs.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// `ModelType`: `"chat"` | `"image"` | `"classifier"` — the `type` tag
/// upstream reads via `getModelType` (absent means chat).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ModelType {
    /// Chat model.
    Chat,
    /// Image-generation model.
    Image,
    /// Structured classifier model.
    Classifier,
}

/// `getModelType(model)` — absent `type` means chat.
#[must_use]
pub const fn model_type(model: &AnyModel) -> ModelType {
    match model {
        AnyModel::Chat(_) => ModelType::Chat,
        AnyModel::Image(_) => ModelType::Image,
        AnyModel::Classifier(_) => ModelType::Classifier,
    }
}

/// `isModelType`.
#[must_use]
pub fn is_model_type(model: &AnyModel, kind: ModelType) -> bool {
    model_type(model) == kind
}

/// `assertChatModel`: chat models only.
///
/// # Errors
/// [`crate::models_error::ModelsErrorCode::Provider`].
pub fn assert_chat_model(model: &AnyModel) -> Result<(), ModelsError> {
    if is_model_type(model, ModelType::Chat) {
        return Ok(());
    }
    let (provider, id) = model_ids(model);
    Err(ModelsError::new(
        crate::models_error::ModelsErrorCode::Provider,
        format!("Model {provider}/{id} is not a chat model"),
    ))
}

/// `assertImageModel`.
///
/// # Errors
/// [`crate::models_error::ModelsErrorCode::Provider`].
pub fn assert_image_model(model: &AnyModel) -> Result<(), ModelsError> {
    if is_model_type(model, ModelType::Image) {
        return Ok(());
    }
    let (provider, id) = model_ids(model);
    Err(ModelsError::new(
        crate::models_error::ModelsErrorCode::Provider,
        format!("Model {provider}/{id} is not an image model"),
    ))
}

/// `assertClassifierModel`.
///
/// # Errors
/// [`crate::models_error::ModelsErrorCode::Provider`].
pub fn assert_classifier_model(model: &AnyModel) -> Result<(), ModelsError> {
    if is_model_type(model, ModelType::Classifier) {
        return Ok(());
    }
    let (provider, id) = model_ids(model);
    Err(ModelsError::new(
        crate::models_error::ModelsErrorCode::Provider,
        format!("Model {provider}/{id} is not a classifier model"),
    ))
}

/// The `provider`/`id` pair shared by every model variant.
#[must_use]
pub fn model_ids(model: &AnyModel) -> (&str, &str) {
    match model {
        AnyModel::Chat(m) => (m.provider.as_str(), m.id.as_str()),
        AnyModel::Image(m) => (m.provider.as_str(), m.id.as_str()),
        AnyModel::Classifier(m) => (m.provider.as_str(), m.id.as_str()),
    }
}

/// `ProviderAuth`: `{apiKey?: ApiKeyAuth, oauth?: OAuthAuth}` — at
/// least one must be present.
#[derive(Clone)]
pub struct ProviderAuth {
    /// API-key auth (`envApiKeyAuth` or a custom resolver).
    pub api_key: Option<ApiKeyAuth>,
    /// OAuth auth — stubbed flows are M5; the shape is fixed.
    pub oauth: Option<OAuthAuth>,
}

impl std::fmt::Debug for ProviderAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderAuth")
            .field("api_key", &self.api_key.as_ref().map(|a| &a.name))
            .field("oauth", &self.oauth.as_ref().map(|o| &o.name))
            .finish()
    }
}

/// Authentication mode required before a dynamic provider's network catalog refresh.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RefreshModelsAuth {
    /// Resolve or refresh a usable credential before calling the refresh hook.
    #[default]
    Resolved,
    /// Only check whether auth is configured; do not refresh stale logins or pass a credential.
    Configured,
}

/// `refreshModels(context)` — restores `context.stored`, optionally
/// fetches a newer list, and publishes through `context.publish`.
pub trait RefreshModels: Send + Sync {
    /// Run one refresh phase.
    fn refresh(&self, context: RefreshModelsContext) -> BoxFuture<'_, Result<(), ModelsError>>;
}

/// `Provider` — the concrete runtime unit (pi `Provider` interface).
///
/// Sync accessors mirror `getModels`/`getAllModels` (never fail).
/// Optional upstream methods have defaults that surface the same
/// "not supported" errors the dispatch would produce.
pub trait Provider: Send + Sync + 'static {
    /// `id`.
    fn id(&self) -> &str;
    /// `name`.
    fn name(&self) -> &str;
    /// `baseUrl` (optional upstream).
    fn base_url(&self) -> Option<&str> {
        None
    }
    /// `headers` (optional upstream provider-level headers).
    fn headers(&self) -> Option<&serde_json::Map<String, serde_json::Value>> {
        None
    }
    /// `auth` (required upstream).
    fn auth(&self) -> &ProviderAuth;
    /// `getModels()` — current chat catalog; never fails. A shared
    /// snapshot: repeated calls without a publication return the same
    /// `Arc` instead of re-merging the catalog.
    fn get_models(&self) -> Arc<[Model]>;
    /// `getAllModels()` — every type. Like [`Self::get_models`], this is a
    /// shared snapshot that changes only when the provider publishes a new
    /// catalog.
    fn get_all_models(&self) -> Arc<[AnyModel]>;
    /// `refreshModels` — dynamic providers only; `None` for static
    /// lists (upstream `fetchModels ? fn : undefined`).
    fn refresh_models(&self) -> Option<&dyn RefreshModels> {
        None
    }
    /// `refreshModelsAuth` — whether network refresh resolves a credential
    /// or only checks that the provider is configured.
    fn refresh_models_auth(&self) -> RefreshModelsAuth {
        RefreshModelsAuth::Resolved
    }
    /// `filterModels` — credential-specific chat availability.
    fn filter_models(&self, models: &[Model], _credential: Option<&Credential>) -> Vec<Model> {
        models.to_vec()
    }
    /// `filterAllModels` — credential-specific availability across
    /// types; defaults match `Models.getAllAvailable`'s fallback.
    fn filter_all_models(
        &self,
        models: &[AnyModel],
        credential: Option<&Credential>,
    ) -> Vec<AnyModel> {
        let chat_ids: std::collections::HashSet<String> = self
            .filter_models(&self.get_models(), credential)
            .into_iter()
            .map(|m| m.id)
            .collect();
        models
            .iter()
            .filter(|m| !is_model_type(m, ModelType::Chat) || chat_ids.contains(model_ids(m).1))
            .cloned()
            .collect()
    }
    /// `stream` — normalized transcript → event stream (lazy; auth
    /// and dispatch errors surface as stream errors).
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream;
    /// `streamSimple` — simple-options variant.
    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream;
    /// Whether deferred fetch is present on at least one API of this provider.
    fn supports_fetch_deferred(&self) -> bool {
        false
    }
    /// Whether deferred cancellation is present on at least one API of this provider.
    fn supports_cancel_deferred(&self) -> bool {
        false
    }
    /// `fetchDeferred` — `None` = not supported by this provider.
    /// `timing` belongs to the caller-visible stream: forward it unchanged
    /// when delegating, and add one `nested()` layer when this implementation
    /// wraps the delegated stream in another lazy stream.
    fn fetch_deferred(
        &self,
        model: &Model,
        handle: &DeferredHandle,
        options: DeferredFetchOptions,
        timing: StreamTimingChain,
    ) -> Option<AssistantStream> {
        let _ = (model, handle, options, timing);
        None
    }
    /// `cancelDeferred` — `None` = not supported by this provider.
    fn cancel_deferred(
        &self,
        model: &Model,
        handle: &DeferredHandle,
        options: DeferredCancelOptions,
    ) -> Option<BoxFuture<'static, Result<(), ModelsError>>> {
        let _ = (model, handle, options);
        None
    }
    /// `generateImages`.
    fn generate_images(
        &self,
        model: &crate::types::model::ImageModel,
        context: ImagesContext,
        options: ImagesOptions,
    ) -> Option<BoxFuture<'static, AssistantImages>> {
        let _ = (model, context, options);
        None
    }
    /// `classify`.
    fn classify(
        &self,
        model: &crate::types::model::ClassifierModel,
        context: ClassifierContext,
        options: ClassifierOptions,
    ) -> Option<BoxFuture<'static, ClassifierResult>> {
        let _ = (model, context, options);
        None
    }
}

/// Static model overlay applied over a base provider.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct ModelOverlay {
    /// Replacement display name; absent keeps the base provider name.
    pub name: Option<String>,
    /// Replacement provider base URL; absent keeps the base provider URL.
    pub base_url: Option<String>,
    /// Complete replacement catalog, in catalog order.
    pub models: Vec<AnyModel>,
}

impl ModelOverlay {
    /// An overlay with only its replacement catalog set.
    #[must_use]
    pub const fn new(models: Vec<AnyModel>) -> Self {
        Self {
            name: None,
            base_url: None,
            models,
        }
    }
}

struct OverlayProvider {
    base: Arc<dyn Provider>,
    name: Option<String>,
    base_url: Option<String>,
    models: Arc<[Model]>,
    all_models: Arc<[AnyModel]>,
}

/// Wrap `base` with a static replacement model catalog.
///
/// Metadata falls back to the base provider when the overlay leaves it
/// absent. Request behavior, authentication, filtering, deferred
/// operations, image generation, and classification remain the base
/// provider's.
#[must_use]
pub fn overlay_models(base: Arc<dyn Provider>, overlay: ModelOverlay) -> Arc<dyn Provider> {
    let models: Arc<[Model]> = overlay
        .models
        .iter()
        .filter_map(|model| match model {
            AnyModel::Chat(model) => Some((**model).clone()),
            AnyModel::Image(_) | AnyModel::Classifier(_) => None,
        })
        .collect();
    let all_models: Arc<[AnyModel]> = overlay.models.into();
    Arc::new(OverlayProvider {
        base,
        name: overlay.name,
        base_url: overlay.base_url,
        models,
        all_models,
    })
}

impl Provider for OverlayProvider {
    fn id(&self) -> &str {
        self.base.id()
    }

    fn name(&self) -> &str {
        self.name.as_deref().unwrap_or_else(|| self.base.name())
    }

    fn base_url(&self) -> Option<&str> {
        self.base_url.as_deref().or_else(|| self.base.base_url())
    }

    fn headers(&self) -> Option<&serde_json::Map<String, serde_json::Value>> {
        self.base.headers()
    }

    fn auth(&self) -> &ProviderAuth {
        self.base.auth()
    }

    fn get_models(&self) -> Arc<[Model]> {
        Arc::clone(&self.models)
    }

    fn get_all_models(&self) -> Arc<[AnyModel]> {
        Arc::clone(&self.all_models)
    }

    fn filter_models(&self, models: &[Model], credential: Option<&Credential>) -> Vec<Model> {
        self.base.filter_models(models, credential)
    }

    fn filter_all_models(
        &self,
        models: &[AnyModel],
        credential: Option<&Credential>,
    ) -> Vec<AnyModel> {
        self.base.filter_all_models(models, credential)
    }

    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.base.stream(model, context, options)
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        self.base.stream_simple(model, context, options)
    }

    fn supports_fetch_deferred(&self) -> bool {
        self.base.supports_fetch_deferred()
    }

    fn supports_cancel_deferred(&self) -> bool {
        self.base.supports_cancel_deferred()
    }

    fn fetch_deferred(
        &self,
        model: &Model,
        handle: &DeferredHandle,
        options: DeferredFetchOptions,
        timing: StreamTimingChain,
    ) -> Option<AssistantStream> {
        self.base.fetch_deferred(model, handle, options, timing)
    }

    fn cancel_deferred(
        &self,
        model: &Model,
        handle: &DeferredHandle,
        options: DeferredCancelOptions,
    ) -> Option<BoxFuture<'static, Result<(), ModelsError>>> {
        self.base.cancel_deferred(model, handle, options)
    }

    fn generate_images(
        &self,
        model: &crate::types::model::ImageModel,
        context: ImagesContext,
        options: ImagesOptions,
    ) -> Option<BoxFuture<'static, AssistantImages>> {
        self.base.generate_images(model, context, options)
    }

    fn classify(
        &self,
        model: &crate::types::model::ClassifierModel,
        context: ClassifierContext,
        options: ClassifierOptions,
    ) -> Option<BoxFuture<'static, ClassifierResult>> {
        self.base.classify(model, context, options)
    }
}

/// `ChatApi` (`ProviderStreams`): one wire-protocol implementation.
pub trait ChatApi: Send + Sync + 'static {
    /// `stream(model, context, options)`.
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream;
    /// `streamSimple(model, context, options)` — defaults to
    /// [`Self::stream`] with the base options (upstream adapters override).
    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        self.stream(model, context, options.base)
    }
    /// Whether this API implements deferred fetch.
    fn supports_fetch_deferred(&self) -> bool {
        false
    }
    /// Whether this API implements deferred cancellation.
    fn supports_cancel_deferred(&self) -> bool {
        false
    }
    /// `fetchDeferred` — `None` = not supported. Add one timing layer for
    /// the stream this API creates so a shared cached terminal is timed at
    /// the same layer as its first observable terminal.
    fn fetch_deferred(
        &self,
        model: &Model,
        handle: &DeferredHandle,
        options: DeferredFetchOptions,
        timing: StreamTimingChain,
    ) -> Option<AssistantStream> {
        let _ = (model, handle, options, timing);
        None
    }
    /// `cancelDeferred` — `None` = not supported.
    fn cancel_deferred(
        &self,
        model: &Model,
        handle: &DeferredHandle,
        options: DeferredCancelOptions,
    ) -> Option<BoxFuture<'static, Result<(), ModelsError>>> {
        let _ = (model, handle, options);
        None
    }
}

/// `ProviderImages`: image-generation implementation.
pub trait ImageApiImpl: Send + Sync + 'static {
    /// `generateImages(model, context, options)`.
    fn generate_images(
        &self,
        model: &crate::types::model::ImageModel,
        context: ImagesContext,
        options: ImagesOptions,
    ) -> BoxFuture<'static, AssistantImages>;
}

/// `ProviderClassifier`: classifier implementation.
pub trait ClassifierApiImpl: Send + Sync + 'static {
    /// `classify(model, context, options)`.
    fn classify(
        &self,
        model: &crate::types::model::ClassifierModel,
        context: ClassifierContext,
        options: ClassifierOptions,
    ) -> BoxFuture<'static, ClassifierResult>;
}

/// `api` dispatch: one implementation for every chat model, or a
/// map keyed by `model.api` (upstream `api | Partial<Record<Api>>`).
#[derive(Clone)]
#[non_exhaustive]
pub enum ApiDispatch {
    /// `api` as a single `ProviderStreams`.
    Single(Arc<dyn ChatApi>),
    /// `api` as a `Partial<Record<Api, ProviderStreams>>` map.
    ByApi(BTreeMap<String, Arc<dyn ChatApi>>),
}

impl std::fmt::Debug for ApiDispatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Single(_) => f.debug_tuple("Single").finish_non_exhaustive(),
            Self::ByApi(map) => f
                .debug_tuple("ByApi")
                .field(&map.keys().collect::<Vec<_>>())
                .finish(),
        }
    }
}

impl ApiDispatch {
    /// `apiFor(model)` — `None` when the map lacks the api entry.
    fn for_model(&self, model: &Model) -> Option<&Arc<dyn ChatApi>> {
        match self {
            Self::Single(api) => Some(api),
            Self::ByApi(map) => map.get(model.api.as_str()),
        }
    }
}

/// `fetchModels` callback (`RefreshModelsContext → fetched list`).
pub type FetchModels =
    Arc<dyn for<'a> Fn(&'a RefreshModelsContext) -> BoxFuture<'a, Vec<AnyModel>> + Send + Sync>;

/// `filterModels` callback — credential-specific chat availability.
pub type FilterModels = Arc<dyn Fn(&[Model], Option<&Credential>) -> Vec<Model> + Send + Sync>;

/// `filterAllModels` callback — credential-specific availability across types.
pub type FilterAllModels =
    Arc<dyn Fn(&[AnyModel], Option<&Credential>) -> Vec<AnyModel> + Send + Sync>;

/// `ProviderSpec` (`CreateProviderOptions`).
pub struct ProviderSpec {
    /// `id`.
    pub id: String,
    /// `name` (default `id`).
    pub name: Option<String>,
    /// `baseUrl`.
    pub base_url: Option<String>,
    /// `headers`.
    pub headers: Option<serde_json::Map<String, serde_json::Value>>,
    /// `auth` (required).
    pub auth: ProviderAuth,
    /// `models` — static baseline of every type (empty for dynamic).
    pub models: Vec<AnyModel>,
    /// `api` — single or per-api chat implementations.
    pub api: Option<ApiDispatch>,
    /// `images` — image-generation implementations keyed by api.
    pub images: BTreeMap<String, Arc<dyn ImageApiImpl>>,
    /// `classifiers` — classifier implementations keyed by api.
    pub classifiers: BTreeMap<String, Arc<dyn ClassifierApiImpl>>,
    /// `fetchModels` — dynamic overlay fetch.
    pub fetch_models: Option<FetchModels>,
    /// `filterModels` — credential-specific chat availability.
    pub filter_models: Option<FilterModels>,
    /// `filterAllModels` — credential-specific availability across types.
    pub filter_all_models: Option<FilterAllModels>,
}

impl std::fmt::Debug for ProviderSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderSpec")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

/// `ModelsPublication.persist` tri-state.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum PersistAction {
    /// Leave the stored entry unchanged.
    Unchanged,
    /// Delete the entry.
    Delete,
    /// Write `entry`.
    Write(ModelsStoreEntry),
    /// Conditionally write `entry` only if the stored entry still matches
    /// `expected` canonically; a rival write skips both persist and `update`.
    Revalidate {
        /// Snapshot observed before the refresh.
        expected: Option<ModelsStoreEntry>,
        /// Replacement entry to persist.
        entry: ModelsStoreEntry,
    },
}

/// `ModelsPublication`: `persist` + `update`.
pub struct ModelsPublication {
    /// `persist` (default `Unchanged`).
    pub persist: PersistAction,
    /// `update` — synchronous in-memory change after persistence.
    pub update: Option<Box<dyn FnOnce() + Send>>,
}

impl std::fmt::Debug for ModelsPublication {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelsPublication")
            .field("persist", &self.persist)
            .finish_non_exhaustive()
    }
}

/// `RefreshModelsContext` (pi) — credential, stored snapshot,
/// `publish`, `allowNetwork`, `force`, `signal`, `baseUrl`.
pub struct RefreshModelsContext {
    /// Effective configured credential (OAuth refreshed first).
    pub credential: Option<Credential>,
    /// Immutable stored catalog snapshot.
    pub stored: Option<ModelsStoreEntry>,
    /// `publish(publication)` — generation-checked.
    /// `false` when superseded/cancelled; store failures reject.
    pub publish: Arc<
        dyn Fn(ModelsPublication) -> BoxFuture<'static, Result<bool, ModelsError>> + Send + Sync,
    >,
    /// `allowNetwork` — `false` during offline init.
    pub allow_network: bool,
    /// `force` — bypass freshness checks.
    pub force: Option<bool>,
    /// `signal` — upstream `AbortSignal`.
    pub signal: CancellationToken,
    /// `baseUrl` of the registered provider.
    pub base_url: Option<String>,
}

impl std::fmt::Debug for RefreshModelsContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RefreshModelsContext")
            .field("allow_network", &self.allow_network)
            .finish_non_exhaustive()
    }
}

/// `SpecProvider`: the declarative provider `create_provider` builds.
pub struct SpecProvider {
    spec: ProviderSpec,
    /// Overlay plus its cached snapshots — one mutex so a
    /// publication replaces the overlay and invalidates the
    /// snapshots atomically.
    state: Arc<Mutex<SpecState>>,
}

/// The `dynamic` overlay and the merged `get_models`/
/// `get_all_models` snapshots built from it; snapshots are `None`
/// until built or after the overlay is replaced.
#[derive(Default)]
struct SpecState {
    dynamic: Vec<AnyModel>,
    all: Option<Arc<[AnyModel]>>,
    chat: Option<Arc<[Model]>>,
}

impl std::fmt::Debug for SpecProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpecProvider")
            .field("id", &self.spec.id)
            .finish_non_exhaustive()
    }
}

/// `createProvider` — `Err` verbatim when no implementation exists.
///
/// # Errors
/// `"Provider {id}: at least one of \"api\", \"images\", or
/// \"classifiers\" is required."`
pub fn create_provider(spec: ProviderSpec) -> Result<SpecProvider, ModelsError> {
    let has_streams = match &spec.api {
        Some(ApiDispatch::Single(_)) => true,
        Some(ApiDispatch::ByApi(map)) => !map.is_empty(),
        None => false,
    };
    if !has_streams && spec.images.is_empty() && spec.classifiers.is_empty() {
        return Err(ModelsError::new(
            crate::models_error::ModelsErrorCode::Provider,
            format!(
                "Provider {}: at least one of \"api\", \"images\", or \"classifiers\" is required.",
                spec.id
            ),
        ));
    }
    Ok(SpecProvider {
        spec,
        state: Arc::new(Mutex::new(SpecState::default())),
    })
}

impl SpecProvider {
    /// `currentModels()` — baseline plus the dynamic overlay merged
    /// by `(type, id)` (upstream `currentModels`). The merge runs
    /// once per publication; reads return the cached `Arc`.
    fn current_models(&self) -> Arc<[AnyModel]> {
        self.merged_all(
            &mut self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }

    /// The merged `all` snapshot, built while `state` is held.
    fn merged_all(&self, state: &mut SpecState) -> Arc<[AnyModel]> {
        if let Some(snapshot) = &state.all {
            return Arc::clone(snapshot);
        }
        let mut merged = self.spec.models.clone();
        for model in &state.dynamic {
            merge_one(&mut merged, model.clone());
        }
        let snapshot: Arc<[AnyModel]> = merged.into();
        state.all = Some(Arc::clone(&snapshot));
        snapshot
    }

    /// `get_models` snapshot — derived from `current_models`, cached.
    fn chat_snapshot(&self) -> Arc<[Model]> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(snapshot) = &state.chat {
            return Arc::clone(snapshot);
        }
        let all = self.merged_all(&mut state);
        let snapshot: Arc<[Model]> = all
            .iter()
            .filter_map(|m| match m {
                AnyModel::Chat(c) => Some(c.as_ref().clone()),
                _ => None,
            })
            .collect();
        state.chat = Some(Arc::clone(&snapshot));
        snapshot
    }

    /// `apiFor(model)` — `None` when no implementation covers the api.
    fn api_for(&self, model: &Model) -> Option<Arc<dyn ChatApi>> {
        self.spec
            .api
            .as_ref()
            .and_then(|d| d.for_model(model).cloned())
    }

    /// `dispatch` — a missing api surfaces an in-stream error (pi's
    /// `lazyStream` throwing `ModelsError("stream", ...)`).
    fn dispatch(
        &self,
        model: &Model,
        run: impl FnOnce(&dyn ChatApi) -> AssistantStream,
    ) -> AssistantStream {
        self.spec
            .api
            .as_ref()
            .and_then(|dispatch| dispatch.for_model(model))
            .map_or_else(
                || {
                    let id = self.spec.id.clone();
                    let api = model.api.as_str().to_owned();
                    crate::models::lazy_stream_error(
                        model,
                        format!("Provider {id} has no API implementation for \"{api}\""),
                    )
                },
                |api| run(api.as_ref()),
            )
    }
}

impl SpecProvider {
    /// `refreshModels`'s offline-restore `publish` — `update` applies
    /// the restored list.
    async fn publish_restore(
        &self,
        context: &RefreshModelsContext,
        restored: Vec<AnyModel>,
    ) -> Result<bool, ModelsError> {
        let state = Arc::clone(&self.state);
        (context.publish)(ModelsPublication {
            persist: PersistAction::Unchanged,
            update: Some(Box::new(move || {
                let mut state = state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                state.dynamic = restored;
                state.all = None;
                state.chat = None;
            })),
        })
        .await
    }

    /// `refreshModels`'s network `publish` — persists the fetched
    /// entry and applies `update`.
    async fn publish_refresh(
        &self,
        context: &RefreshModelsContext,
        refreshed: Vec<AnyModel>,
    ) -> Result<(), ModelsError> {
        let state = Arc::clone(&self.state);
        let for_store = refreshed.clone();
        (context.publish)(ModelsPublication {
            persist: PersistAction::Write(ModelsStoreEntry {
                models: refreshed,
                checked_at: Some(
                    i64::try_from(
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_or(0, |d| d.as_millis()),
                    )
                    .unwrap_or(i64::MAX),
                ),
                last_modified: None,
                etag: None,
            }),
            update: Some(Box::new(move || {
                let mut state = state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                state.dynamic = for_store;
                state.all = None;
                state.chat = None;
            })),
        })
        .await?;
        Ok(())
    }
}

impl Provider for SpecProvider {
    fn id(&self) -> &str {
        &self.spec.id
    }

    fn name(&self) -> &str {
        self.spec.name.as_deref().unwrap_or(&self.spec.id)
    }

    fn base_url(&self) -> Option<&str> {
        self.spec.base_url.as_deref()
    }

    fn headers(&self) -> Option<&serde_json::Map<String, serde_json::Value>> {
        self.spec.headers.as_ref()
    }

    fn auth(&self) -> &ProviderAuth {
        &self.spec.auth
    }

    fn get_models(&self) -> Arc<[Model]> {
        self.chat_snapshot()
    }

    fn get_all_models(&self) -> Arc<[AnyModel]> {
        self.current_models()
    }

    fn refresh_models(&self) -> Option<&dyn RefreshModels> {
        if self.spec.fetch_models.is_some() {
            Some(self)
        } else {
            None
        }
    }

    fn filter_models(&self, models: &[Model], credential: Option<&Credential>) -> Vec<Model> {
        self.spec
            .filter_models
            .as_ref()
            .map_or_else(|| models.to_vec(), |filter| filter(models, credential))
    }

    fn filter_all_models(
        &self,
        models: &[AnyModel],
        credential: Option<&Credential>,
    ) -> Vec<AnyModel> {
        if let Some(filter) = &self.spec.filter_all_models {
            return filter(models, credential);
        }
        let chat_ids: std::collections::HashSet<String> = self
            .filter_models(&self.get_models(), credential)
            .into_iter()
            .map(|m| m.id)
            .collect();
        models
            .iter()
            .filter(|m| !is_model_type(m, ModelType::Chat) || chat_ids.contains(model_ids(m).1))
            .cloned()
            .collect()
    }

    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.dispatch(model, |api| api.stream(model, context, options))
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        self.dispatch(model, |api| api.stream_simple(model, context, options))
    }

    fn supports_fetch_deferred(&self) -> bool {
        self.spec
            .api
            .as_ref()
            .is_some_and(|dispatch| match dispatch {
                ApiDispatch::Single(api) => api.supports_fetch_deferred(),
                ApiDispatch::ByApi(apis) => apis.values().any(|api| api.supports_fetch_deferred()),
            })
    }

    fn supports_cancel_deferred(&self) -> bool {
        self.spec
            .api
            .as_ref()
            .is_some_and(|dispatch| match dispatch {
                ApiDispatch::Single(api) => api.supports_cancel_deferred(),
                ApiDispatch::ByApi(apis) => apis.values().any(|api| api.supports_cancel_deferred()),
            })
    }

    fn fetch_deferred(
        &self,
        model: &Model,
        handle: &DeferredHandle,
        options: DeferredFetchOptions,
        timing: StreamTimingChain,
    ) -> Option<AssistantStream> {
        if !self.supports_fetch_deferred() {
            return None;
        }
        let api = self.api_for(model);
        let provider_id = self.spec.id.clone();
        let api_name = model.api.as_str().to_owned();
        let request_model = model.clone();
        let handle = handle.clone();
        let signal = options.base.signal.clone();
        let timing = timing.nested();
        Some(crate::models::lazy_stream(
            model,
            async move {
                let Some(api) = api else {
                    return Err(deferred_fetch_unsupported(&provider_id, &api_name));
                };
                if !api.supports_fetch_deferred() {
                    return Err(deferred_fetch_unsupported(&provider_id, &api_name));
                }
                api.fetch_deferred(&request_model, &handle, options, timing)
                    .ok_or_else(|| deferred_fetch_unsupported(&provider_id, &api_name))
            },
            signal,
        ))
    }

    fn cancel_deferred(
        &self,
        model: &Model,
        handle: &DeferredHandle,
        options: DeferredCancelOptions,
    ) -> Option<BoxFuture<'static, Result<(), ModelsError>>> {
        if !self.supports_cancel_deferred() {
            return None;
        }
        let api = self.api_for(model);
        let provider_id = self.spec.id.clone();
        let api_name = model.api.as_str().to_owned();
        let request_model = model.clone();
        let handle = handle.clone();
        Some(Box::pin(async move {
            let Some(api) = api else {
                return Err(deferred_cancel_unsupported(&provider_id, &api_name));
            };
            if !api.supports_cancel_deferred() {
                return Err(deferred_cancel_unsupported(&provider_id, &api_name));
            }
            api.cancel_deferred(&request_model, &handle, options)
                .ok_or_else(|| deferred_cancel_unsupported(&provider_id, &api_name))?
                .await
        }))
    }

    fn generate_images(
        &self,
        model: &crate::types::model::ImageModel,
        context: ImagesContext,
        options: ImagesOptions,
    ) -> Option<BoxFuture<'static, AssistantImages>> {
        let implementation = self.spec.images.get(model.api.as_str())?;
        Some(implementation.generate_images(model, context, options))
    }

    fn classify(
        &self,
        model: &crate::types::model::ClassifierModel,
        context: ClassifierContext,
        options: ClassifierOptions,
    ) -> Option<BoxFuture<'static, ClassifierResult>> {
        let implementation = self.spec.classifiers.get(model.api.as_str())?;
        Some(implementation.classify(model, context, options))
    }
}

impl RefreshModels for SpecProvider {
    #[expect(
        clippy::excessive_nesting,
        reason = "mirrors upstream `refreshModels`'s restore/publish phases"
    )]
    fn refresh(&self, context: RefreshModelsContext) -> BoxFuture<'_, Result<(), ModelsError>> {
        Box::pin(async move {
            let Some(fetch) = &self.spec.fetch_models else {
                return Ok(());
            };
            if let Some(stored) = &context.stored {
                let restored: Vec<AnyModel> = stored
                    .models
                    .iter()
                    .filter(|m| model_ids(m).0 == self.spec.id)
                    .cloned()
                    .collect();
                if !self.publish_restore(&context, restored).await? {
                    return Ok(());
                }
            }
            if !context.allow_network || context.signal.is_cancelled() {
                return Ok(());
            }
            let fetched = fetch(&context).await;
            if context.signal.is_cancelled() {
                return Ok(());
            }
            self.publish_refresh(&context, fetched).await
        })
    }
}

fn deferred_fetch_unsupported(provider: &str, api: &str) -> ModelsError {
    ModelsError::new(
        crate::models_error::ModelsErrorCode::Provider,
        format!("Provider {provider} does not support deferred responses for \"{api}\""),
    )
}

fn deferred_cancel_unsupported(provider: &str, api: &str) -> ModelsError {
    ModelsError::new(
        crate::models_error::ModelsErrorCode::Provider,
        format!("Provider {provider} cannot cancel deferred responses for \"{api}\""),
    )
}

/// `currentModels`'s one merge step — `(type, id)` replace-or-append.
fn merge_one(merged: &mut Vec<AnyModel>, model: AnyModel) {
    let kind = model_type(&model);
    let (_, id) = model_ids(&model);
    let index = merged
        .iter()
        .position(|entry| model_type(entry) == kind && model_ids(entry).1 == id);
    match index {
        Some(i) => {
            if let Some(slot) = merged.get_mut(i) {
                *slot = model;
            }
        }
        None => merged.push(model),
    }
}
