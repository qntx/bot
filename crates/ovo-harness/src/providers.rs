// Ported from earendil-works/pi packages/coding-agent/src/core/model-runtime.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/provider-composer.ts (MIT).
//! models.json provider composition.
//!
//! `provider-composer.ts` `composeApiKeyAuth`/`composeModelProvider` and
//! model-runtime.ts `composeProvider`: the models.json overlay over a
//! builtin provider catalog, and the one resolution chain runtime →
//! auth.json → models.json → environment shared by auth checks,
//! availability, and requests.

use std::collections::BTreeMap;
use std::sync::Arc;

use ovo_ai::auth::config_value::{
    CommandCache, CommandRunner, is_command_config_value, is_config_value_configured,
    resolve_config_value,
};
use ovo_ai::auth::env::{Env, OverlayEnv};
use ovo_ai::auth::resolve::{ApiKeyAuth, ApiKeyResolveInput};
use ovo_ai::auth::types::{ApiKeyCredential, AuthResult, ModelAuth};
use ovo_ai::provider::{
    ApiDispatch, ChatApi, Provider, ProviderAuth, ProviderSpec, RefreshModels, RefreshModelsAuth,
    RefreshModelsContext, create_provider,
};
use ovo_config::models::ProviderConfig;
use secrecy::SecretString;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::diagnostics::Diagnostic;

/// Async [`ovo_ai::models::ModelsStore`] over the blocking
/// [`ovo_config::CatalogStore`].
///
/// Every filesystem operation runs in `tokio::task::spawn_blocking`; the
/// store itself remains synchronous and lock preserving. Failures are
/// `model_source` errors because the persisted catalog is one model source.
pub struct FileModelsStore {
    store: Arc<ovo_config::CatalogStore>,
}

impl std::fmt::Debug for FileModelsStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileModelsStore").finish_non_exhaustive()
    }
}

impl FileModelsStore {
    /// Wrap `store`.
    #[must_use]
    pub fn new(store: ovo_config::CatalogStore) -> Self {
        Self {
            store: Arc::new(store),
        }
    }

    fn store_error(
        provider_id: &str,
        operation: &str,
        error: &ovo_config::catalog::CatalogStoreError,
    ) -> ovo_ai::models_error::ModelsError {
        ovo_ai::models_error::ModelsError::with_cause(
            ovo_ai::models_error::ModelsErrorCode::ModelSource,
            format!("Model catalog store {operation} failed for {provider_id}"),
            &error.to_string(),
        )
    }

    fn join_error(error: &tokio::task::JoinError) -> ovo_ai::models_error::ModelsError {
        ovo_ai::models_error::ModelsError::with_cause(
            ovo_ai::models_error::ModelsErrorCode::ModelSource,
            "Model catalog store task failed",
            &error.to_string(),
        )
    }
}

fn cancellation_check(signal: Option<CancellationToken>) -> impl Fn() -> bool {
    move || signal.as_ref().is_some_and(CancellationToken::is_cancelled)
}

impl ovo_ai::models::ModelsStore for FileModelsStore {
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
        signal: Option<&'a CancellationToken>,
    ) -> ovo_ai::provider::BoxFuture<
        'a,
        Result<Option<ovo_ai::types::model::ModelsStoreEntry>, ovo_ai::models_error::ModelsError>,
    > {
        Box::pin(async move {
            let store = Arc::clone(&self.store);
            let provider = provider_id.to_owned();
            let cancelled = cancellation_check(signal.cloned());
            tokio::task::spawn_blocking(move || store.read(&provider, cancelled))
                .await
                .map_err(|error| Self::join_error(&error))?
                .map_err(|error| Self::store_error(provider_id, "read", &error))
        })
    }

    fn write<'a>(
        &'a self,
        provider_id: &'a str,
        entry: &'a ovo_ai::types::model::ModelsStoreEntry,
        signal: Option<&'a CancellationToken>,
    ) -> ovo_ai::provider::BoxFuture<'a, Result<(), ovo_ai::models_error::ModelsError>> {
        Box::pin(async move {
            let store = Arc::clone(&self.store);
            let provider = provider_id.to_owned();
            let entry = entry.clone();
            let cancelled = cancellation_check(signal.cloned());
            tokio::task::spawn_blocking(move || store.write(&provider, &entry, cancelled))
                .await
                .map_err(|error| Self::join_error(&error))?
                .map_err(|error| Self::store_error(provider_id, "write", &error))
        })
    }

    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
        signal: Option<&'a CancellationToken>,
    ) -> ovo_ai::provider::BoxFuture<'a, Result<(), ovo_ai::models_error::ModelsError>> {
        Box::pin(async move {
            let store = Arc::clone(&self.store);
            let provider = provider_id.to_owned();
            let cancelled = cancellation_check(signal.cloned());
            tokio::task::spawn_blocking(move || store.delete(&provider, cancelled))
                .await
                .map_err(|error| Self::join_error(&error))?
                .map_err(|error| Self::store_error(provider_id, "delete", &error))
        })
    }

    fn read_all<'a>(
        &'a self,
        signal: Option<&'a CancellationToken>,
    ) -> ovo_ai::provider::BoxFuture<
        'a,
        Result<
            Option<std::collections::HashMap<String, ovo_ai::types::model::ModelsStoreEntry>>,
            ovo_ai::models_error::ModelsError,
        >,
    > {
        Box::pin(async move {
            let store = Arc::clone(&self.store);
            let cancelled = cancellation_check(signal.cloned());
            let entries = tokio::task::spawn_blocking(move || store.read_all(cancelled))
                .await
                .map_err(|error| Self::join_error(&error))?
                .map_err(|error| {
                    ovo_ai::models_error::ModelsError::new(
                        ovo_ai::models_error::ModelsErrorCode::ModelSource,
                        error.to_string(),
                    )
                })?;
            Ok(Some(entries.into_iter().collect()))
        })
    }

    fn revalidate<'a>(
        &'a self,
        provider_id: &'a str,
        expected: Option<&'a ovo_ai::types::model::ModelsStoreEntry>,
        entry: &'a ovo_ai::types::model::ModelsStoreEntry,
        signal: Option<&'a CancellationToken>,
    ) -> ovo_ai::provider::BoxFuture<'a, Result<bool, ovo_ai::models_error::ModelsError>> {
        Box::pin(async move {
            let store = Arc::clone(&self.store);
            let provider = provider_id.to_owned();
            let expected = expected.cloned();
            let entry = entry.clone();
            let cancelled = cancellation_check(signal.cloned());
            tokio::task::spawn_blocking(move || {
                store.revalidate(&provider, expected.as_ref(), &entry, cancelled)
            })
            .await
            .map_err(|error| Self::join_error(&error))?
            .map_err(|error| Self::store_error(provider_id, "write", &error))
        })
    }
}

enum CredentialField {
    ApiKey,
    Header,
}

impl CompositionEnv {
    // Failures become persisted assistant messages. Even lookup names can contain the key.
    async fn resolve(
        &self,
        field: CredentialField,
        config: &str,
        env: &dyn Env,
    ) -> Result<String, String> {
        resolve_config_value(config, env, self.runner.as_ref(), self.cache.as_ref())
            .await
            .ok_or_else(|| {
                let field = match field {
                    CredentialField::ApiKey => "API key",
                    CredentialField::Header => "header",
                };
                let source = if is_command_config_value(config) {
                    "shell command"
                } else {
                    "environment variable"
                };
                format!("Failed to resolve {field} from {source}")
            })
    }
}

/// `withConfiguredAuth` — merge resolved headers over the auth headers and
/// apply the `authHeader` bearer projection.
fn with_configured_auth(
    auth: &ModelAuth,
    headers: Option<Map<String, Value>>,
    auth_header: bool,
) -> Result<ModelAuth, String> {
    let mut merged = auth.headers.clone();
    if let Some(headers) = headers {
        merged.get_or_insert_with(Map::new).extend(headers);
    }
    if auth_header {
        use secrecy::ExposeSecret as _;
        let Some(key) = auth.api_key.as_ref() else {
            return Err(String::from("authHeader requires a resolved API key"));
        };
        merged.get_or_insert_with(Map::new).insert(
            String::from("Authorization"),
            Value::from(format!("Bearer {}", key.expose_secret())),
        );
    }
    let mut out = auth.clone();
    if merged.as_ref().is_some_and(|m| !m.is_empty()) || auth_header {
        out.headers = merged;
    }
    Ok(out)
}

/// Header values are string config values; anything else is ignored like
/// upstream's `Record<string, string>` type coercion at runtime.
fn string_headers(raw: &Map<String, Value>) -> Vec<(String, String)> {
    raw.iter()
        .filter_map(|(key, value)| value.as_str().map(|text| (key.clone(), text.to_owned())))
        .collect()
}

/// The composed `check` probe (provider-composer.ts composeApiKeyAuth
/// L445-L465): never executes a `!command` and never resolves values — a
/// configured command reads as configured, a missing `$VAR` reads as
/// unconfigured, everything else defers to `inherited.check ??
/// inherited.resolve`.
async fn probe_api_key_configured(
    input: ApiKeyResolveInput<'_>,
    inherited: Option<&ApiKeyAuth>,
    raw_key: Option<&str>,
) -> Result<Option<String>, String> {
    async fn inherited_probe(
        input: ApiKeyResolveInput<'_>,
        inherited: Option<&ApiKeyAuth>,
    ) -> Result<Option<String>, String> {
        match inherited {
            Some(inherited) => {
                if let Some(check) = &inherited.check {
                    return (check)(input).await;
                }
                Ok((inherited.resolve)(input).await?.and_then(|r| r.source))
            }
            None => Ok(None),
        }
    }

    if input.credential.is_some() {
        if let Some(inherited) = inherited
            && let Some(check) = &inherited.check
        {
            return (check)(input).await;
        }
        if input.credential.and_then(|c| c.key.as_ref()).is_some() {
            return Ok(Some(String::from("stored credential")));
        }
        return inherited_probe(input, inherited).await;
    }
    if let Some(raw_key) = raw_key {
        return Ok(is_config_value_configured(raw_key, input.env)
            .then(|| String::from("configured API key")));
    }
    inherited_probe(input, inherited).await
}

/// `composeApiKeyAuth` (provider-composer.ts L420-L490), without the extension layer.
///
/// `inherited` is the base provider's api-key auth.
/// `raw_key`/`raw_headers`/`auth_header` come from the models.json
/// provider entry.
/// See module docs; public because the test-faux feature of the CLI composes the extension key through it.
#[must_use]
pub fn compose_api_key_auth(
    inherited: Option<&ApiKeyAuth>,
    raw_key: Option<&str>,
    raw_headers: Vec<(String, String)>,
    auth_header: bool,
    options: &Arc<CompositionEnv>,
) -> ApiKeyAuth {
    // Upstream composes the auth even with neither inherited nor configured
    // key — the stored-credential branch of `resolve`/`check` still applies;
    // only OAuth-only providers get no fabricated API-key login.
    let inherited = inherited.cloned();
    let raw_key = raw_key.map(str::to_owned);
    let options = Arc::clone(options);
    // `check` (provider-composer.ts composeApiKeyAuth L445-L465): a probe
    // that never executes a `!command` and never resolves values — a
    // configured command is configured, a missing `$VAR` is unconfigured,
    // everything else defers to `inherited.check ?? inherited.resolve`.
    let check: ovo_ai::auth::resolve::ApiKeyCheck = {
        let inherited = inherited.clone();
        let raw_key = raw_key.clone();
        Arc::new(move |input: ApiKeyResolveInput<'_>| {
            let inherited = inherited.clone();
            let raw_key = raw_key.clone();
            Box::pin(async move {
                probe_api_key_configured(input, inherited.as_ref(), raw_key.as_deref()).await
            })
        })
    };
    ApiKeyAuth {
        check: Some(check),
        login: Some(
            inherited
                .as_ref()
                .and_then(|auth| auth.login.clone())
                .unwrap_or_else(|| ApiKeyAuth::secret_key_login("API key")),
        ),
        name: inherited
            .as_ref()
            .map_or_else(|| String::from("API key"), |auth| auth.name.clone()),
        resolve: Arc::new(move |input| {
            let inherited = inherited.clone();
            let raw_key = raw_key.clone();
            let raw_headers = raw_headers.clone();
            let options = Arc::clone(&options);
            Box::pin(async move {
                resolve_composed_api_key(
                    input,
                    inherited.as_ref(),
                    raw_key.as_deref(),
                    &raw_headers,
                    auth_header,
                    &options,
                )
                .await
            })
        }),
    }
}

/// The composed `resolve` (provider-composer.ts L466-L490): credential
/// first, then the configured key resolved through the inherited auth so
/// its env overlay applies, then headers over the merged explicit env.
async fn resolve_composed_api_key(
    input: ApiKeyResolveInput<'_>,
    inherited: Option<&ApiKeyAuth>,
    raw_key: Option<&str>,
    raw_headers: &[(String, String)],
    auth_header: bool,
    options: &CompositionEnv,
) -> Result<Option<AuthResult>, String> {
    let mut result: Option<AuthResult> = if input.credential.is_some() {
        match inherited {
            Some(inherited) => (inherited.resolve)(input).await?,
            None => input
                .credential
                .and_then(|c| c.key.as_ref())
                .map(|key| AuthResult {
                    auth: ModelAuth {
                        api_key: Some(key.clone()),
                        ..ModelAuth::default()
                    },
                    env: input.credential.and_then(|c| c.env.clone()),
                    source: Some(String::from("stored credential")),
                }),
        }
    } else if let Some(raw_key) = raw_key {
        resolve_configured_key(input, inherited, raw_key, options).await?
    } else {
        match inherited {
            Some(inherited) => (inherited.resolve)(input).await?,
            None => None,
        }
    };
    if let Some(result) = result.as_mut() {
        let headers = resolve_headers(raw_headers, input, result, options).await?;
        result.auth = with_configured_auth(&result.auth, headers, auth_header)?;
    }
    Ok(result)
}

/// The configured-key branch of `resolve`: the key resolves through the
/// inherited auth when one exists, else stands alone.
async fn resolve_configured_key(
    input: ApiKeyResolveInput<'_>,
    inherited: Option<&ApiKeyAuth>,
    raw_key: &str,
    options: &CompositionEnv,
) -> Result<Option<AuthResult>, String> {
    let key = options
        .resolve(CredentialField::ApiKey, raw_key, input.env)
        .await?;
    match inherited {
        Some(inherited) => {
            let credential = ApiKeyCredential {
                key: Some(SecretString::from(key)),
                env: None,
            };
            (inherited.resolve)(ApiKeyResolveInput {
                credential: Some(&credential),
                env: input.env,
                file_exists: input.file_exists,
                signal: input.signal,
            })
            .await
        }
        None => Ok(Some(AuthResult {
            auth: ModelAuth {
                api_key: Some(SecretString::from(key)),
                ..ModelAuth::default()
            },
            env: None,
            source: Some(String::from("configured API key")),
        })),
    }
}

/// `resolveHeadersOrThrow` over the merged explicit env (credential env,
/// then resolution env) overlaid on the ambient environment.
async fn resolve_headers(
    raw_headers: &[(String, String)],
    input: ApiKeyResolveInput<'_>,
    result: &AuthResult,
    options: &CompositionEnv,
) -> Result<Option<Map<String, Value>>, String> {
    if raw_headers.is_empty() {
        return Ok(None);
    }
    let mut explicit = input
        .credential
        .and_then(|c| c.env.clone())
        .unwrap_or_default();
    if let Some(env) = result.env.as_ref() {
        explicit.extend(env.clone());
    }
    let scoped = OverlayEnv::new(&explicit, input.env);
    let mut resolved = Map::new();
    for (key, raw) in raw_headers {
        let value = options
            .resolve(CredentialField::Header, raw, &scoped)
            .await?;
        resolved.insert(key.clone(), Value::from(value));
    }
    Ok(Some(resolved))
}

/// Shared resolution environment the composed auth closures capture.
pub struct CompositionEnv {
    /// `!command` runner for config values.
    pub runner: Arc<dyn CommandRunner>,
    /// Process-lifetime command cache.
    pub cache: Arc<CommandCache>,
}

impl std::fmt::Debug for CompositionEnv {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompositionEnv").finish_non_exhaustive()
    }
}

/// A provider wrapper replacing the auth composition, delegating
/// everything else (upstream's composed provider object).
///
/// Public for hosts that register extension-style providers through the
/// same composition (upstream `registerProvider` composes with no base).
pub struct AuthComposedProvider {
    /// The wrapped provider — every member but auth delegates to it.
    pub base: Arc<dyn Provider>,
    /// The composed auth.
    pub auth: ProviderAuth,
}

impl std::fmt::Debug for AuthComposedProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthComposedProvider")
            .finish_non_exhaustive()
    }
}

impl Provider for AuthComposedProvider {
    fn id(&self) -> &str {
        self.base.id()
    }

    fn name(&self) -> &str {
        self.base.name()
    }

    fn base_url(&self) -> Option<&str> {
        self.base.base_url()
    }

    fn headers(&self) -> Option<&Map<String, Value>> {
        self.base.headers()
    }

    fn auth(&self) -> &ProviderAuth {
        &self.auth
    }

    fn get_models(&self) -> Arc<[ovo_ai::types::model::Model]> {
        self.base.get_models()
    }

    fn get_all_models(&self) -> Arc<[ovo_ai::types::model::AnyModel]> {
        self.base.get_all_models()
    }

    fn refresh_models(&self) -> Option<&dyn RefreshModels> {
        self.base.refresh_models()
    }

    fn refresh_models_auth(&self) -> RefreshModelsAuth {
        self.base.refresh_models_auth()
    }

    fn filter_models(
        &self,
        models: &[ovo_ai::types::model::Model],
        credential: Option<&ovo_ai::auth::types::Credential>,
    ) -> Vec<ovo_ai::types::model::Model> {
        self.base.filter_models(models, credential)
    }

    fn filter_all_models(
        &self,
        models: &[ovo_ai::types::model::AnyModel],
        credential: Option<&ovo_ai::auth::types::Credential>,
    ) -> Vec<ovo_ai::types::model::AnyModel> {
        self.base.filter_all_models(models, credential)
    }

    fn stream(
        &self,
        model: &ovo_ai::types::model::Model,
        context: ovo_ai::transcript::TranscriptContext,
        options: ovo_ai::options::StreamOptions,
    ) -> ovo_ai::stream::AssistantStream {
        self.base.stream(model, context, options)
    }

    fn stream_simple(
        &self,
        model: &ovo_ai::types::model::Model,
        context: ovo_ai::transcript::TranscriptContext,
        options: ovo_ai::options::SimpleStreamOptions,
    ) -> ovo_ai::stream::AssistantStream {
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
        model: &ovo_ai::types::model::Model,
        handle: &ovo_ai::types::deferred::DeferredHandle,
        options: ovo_ai::options::DeferredFetchOptions,
        timing: ovo_ai::stream::StreamTimingChain,
    ) -> Option<ovo_ai::stream::AssistantStream> {
        self.base.fetch_deferred(model, handle, options, timing)
    }

    fn cancel_deferred(
        &self,
        model: &ovo_ai::types::model::Model,
        handle: &ovo_ai::types::deferred::DeferredHandle,
        options: ovo_ai::options::DeferredCancelOptions,
    ) -> Option<ovo_ai::provider::BoxFuture<'static, Result<(), ovo_ai::models_error::ModelsError>>>
    {
        self.base.cancel_deferred(model, handle, options)
    }

    fn generate_images(
        &self,
        model: &ovo_ai::types::model::ImageModel,
        context: ovo_ai::types::images::ImagesContext,
        options: ovo_ai::options::ImagesOptions,
    ) -> Option<ovo_ai::provider::BoxFuture<'static, ovo_ai::types::images::AssistantImages>> {
        self.base.generate_images(model, context, options)
    }

    fn classify(
        &self,
        model: &ovo_ai::types::model::ClassifierModel,
        context: ovo_ai::types::classifier::ClassifierContext,
        options: ovo_ai::options::ClassifierOptions,
    ) -> Option<ovo_ai::provider::BoxFuture<'static, ovo_ai::types::classifier::ClassifierResult>>
    {
        self.base.classify(model, context, options)
    }
}

struct ComposedCatalog {
    base_snapshot: Arc<[ovo_ai::types::model::AnyModel]>,
    all: Arc<[ovo_ai::types::model::AnyModel]>,
    chat: Arc<[ovo_ai::types::model::Model]>,
}

type CatalogSnapshots = (
    Arc<[ovo_ai::types::model::AnyModel]>,
    Arc<[ovo_ai::types::model::Model]>,
);

/// A models.json composition over a base provider. The catalog is recomputed
/// when the base provider publishes a replacement snapshot, so model overrides
/// apply to restored and refreshed catalogs instead of freezing startup's list.
struct ModelsConfigProvider {
    base: Arc<dyn Provider>,
    config: Arc<ovo_config::models::ModelsConfig>,
    provider_id: String,
    name: Option<String>,
    base_url: Option<String>,
    catalog: std::sync::Mutex<ComposedCatalog>,
}

impl std::fmt::Debug for ModelsConfigProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelsConfigProvider")
            .field("provider_id", &self.provider_id)
            .finish_non_exhaustive()
    }
}

impl ModelsConfigProvider {
    fn compose_snapshot(
        base_snapshot: Arc<[ovo_ai::types::model::AnyModel]>,
        config: &Arc<ovo_config::models::ModelsConfig>,
        provider_id: &str,
    ) -> Result<ComposedCatalog, String> {
        let provider_config = config
            .provider(provider_id)
            .ok_or_else(|| format!("Provider {provider_id}: missing models.json entry"))?;
        let composed = ovo_config::models::compose_models(
            provider_id,
            base_snapshot.as_ref(),
            Some(&provider_config),
        )
        .map_err(|error| error.message().to_owned())?;
        let chat = composed
            .iter()
            .filter_map(|model| match model {
                ovo_ai::types::model::AnyModel::Chat(model) => Some((**model).clone()),
                _ => None,
            })
            .collect::<Vec<_>>();
        Ok(ComposedCatalog {
            base_snapshot,
            all: composed.into(),
            chat: chat.into(),
        })
    }

    fn new(
        base: Arc<dyn Provider>,
        config: Arc<ovo_config::models::ModelsConfig>,
        provider_id: &str,
        name: Option<String>,
        base_url: Option<String>,
    ) -> Result<Self, String> {
        let catalog = Self::compose_snapshot(base.get_all_models(), &config, provider_id)?;
        Ok(Self {
            base,
            config,
            provider_id: provider_id.to_owned(),
            name,
            base_url,
            catalog: std::sync::Mutex::new(catalog),
        })
    }

    fn update_catalog(&self) -> Result<CatalogSnapshots, String> {
        let mut catalog = self
            .catalog
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let base_snapshot = self.base.get_all_models();
        if Arc::ptr_eq(&catalog.base_snapshot, &base_snapshot) {
            return Ok((Arc::clone(&catalog.all), Arc::clone(&catalog.chat)));
        }
        let next = Self::compose_snapshot(base_snapshot, &self.config, &self.provider_id)?;
        let pair = (Arc::clone(&next.all), Arc::clone(&next.chat));
        *catalog = next;
        drop(catalog);
        Ok(pair)
    }

    fn catalog(&self) -> CatalogSnapshots {
        self.update_catalog().unwrap_or_else(|_| {
            // Provider accessors are infallible. Composition is validated
            // at registration; a programmatic provider can still emit a
            // value JSON cannot represent later, so keep the last valid
            // snapshot here while `refresh` surfaces the failure.
            let catalog = self
                .catalog
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (Arc::clone(&catalog.all), Arc::clone(&catalog.chat))
        })
    }
}

impl RefreshModels for ModelsConfigProvider {
    fn refresh(
        &self,
        context: RefreshModelsContext,
    ) -> ovo_ai::provider::BoxFuture<'_, Result<(), ovo_ai::models_error::ModelsError>> {
        Box::pin(async move {
            if let Some(refresh) = self.base.refresh_models() {
                refresh.refresh(context).await?;
            }
            self.update_catalog().map(|_| ()).map_err(|error| {
                ovo_ai::models_error::ModelsError::new(
                    ovo_ai::models_error::ModelsErrorCode::ModelValidation,
                    error,
                )
            })
        })
    }
}

impl Provider for ModelsConfigProvider {
    fn id(&self) -> &str {
        self.base.id()
    }

    fn name(&self) -> &str {
        self.name.as_deref().unwrap_or_else(|| self.base.name())
    }

    fn base_url(&self) -> Option<&str> {
        self.base_url.as_deref().or_else(|| self.base.base_url())
    }

    fn headers(&self) -> Option<&Map<String, Value>> {
        self.base.headers()
    }

    fn auth(&self) -> &ProviderAuth {
        self.base.auth()
    }

    fn get_models(&self) -> Arc<[ovo_ai::types::model::Model]> {
        self.catalog().1
    }

    fn get_all_models(&self) -> Arc<[ovo_ai::types::model::AnyModel]> {
        self.catalog().0
    }

    fn refresh_models(&self) -> Option<&dyn RefreshModels> {
        if self.base.refresh_models().is_some() {
            Some(self)
        } else {
            None
        }
    }

    fn refresh_models_auth(&self) -> RefreshModelsAuth {
        self.base.refresh_models_auth()
    }

    fn filter_models(
        &self,
        models: &[ovo_ai::types::model::Model],
        credential: Option<&ovo_ai::auth::types::Credential>,
    ) -> Vec<ovo_ai::types::model::Model> {
        self.base.filter_models(models, credential)
    }

    fn filter_all_models(
        &self,
        models: &[ovo_ai::types::model::AnyModel],
        credential: Option<&ovo_ai::auth::types::Credential>,
    ) -> Vec<ovo_ai::types::model::AnyModel> {
        self.base.filter_all_models(models, credential)
    }

    fn stream(
        &self,
        model: &ovo_ai::types::model::Model,
        context: ovo_ai::transcript::TranscriptContext,
        options: ovo_ai::options::StreamOptions,
    ) -> ovo_ai::stream::AssistantStream {
        self.base.stream(model, context, options)
    }

    fn stream_simple(
        &self,
        model: &ovo_ai::types::model::Model,
        context: ovo_ai::transcript::TranscriptContext,
        options: ovo_ai::options::SimpleStreamOptions,
    ) -> ovo_ai::stream::AssistantStream {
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
        model: &ovo_ai::types::model::Model,
        handle: &ovo_ai::types::deferred::DeferredHandle,
        options: ovo_ai::options::DeferredFetchOptions,
        timing: ovo_ai::stream::StreamTimingChain,
    ) -> Option<ovo_ai::stream::AssistantStream> {
        self.base.fetch_deferred(model, handle, options, timing)
    }

    fn cancel_deferred(
        &self,
        model: &ovo_ai::types::model::Model,
        handle: &ovo_ai::types::deferred::DeferredHandle,
        options: ovo_ai::options::DeferredCancelOptions,
    ) -> Option<ovo_ai::provider::BoxFuture<'static, Result<(), ovo_ai::models_error::ModelsError>>>
    {
        self.base.cancel_deferred(model, handle, options)
    }

    fn generate_images(
        &self,
        model: &ovo_ai::types::model::ImageModel,
        context: ovo_ai::types::images::ImagesContext,
        options: ovo_ai::options::ImagesOptions,
    ) -> Option<ovo_ai::provider::BoxFuture<'static, ovo_ai::types::images::AssistantImages>> {
        self.base.generate_images(model, context, options)
    }

    fn classify(
        &self,
        model: &ovo_ai::types::model::ClassifierModel,
        context: ovo_ai::types::classifier::ClassifierContext,
        options: ovo_ai::options::ClassifierOptions,
    ) -> Option<ovo_ai::provider::BoxFuture<'static, ovo_ai::types::classifier::ClassifierResult>>
    {
        self.base.classify(model, context, options)
    }
}

/// Compose one provider: the models.json catalog overlay plus the composed
/// auth.
fn compose_provider(
    provider_id: &str,
    base: Option<Arc<dyn Provider>>,
    models_config: &Arc<ovo_config::models::ModelsConfig>,
    config: ProviderConfig<'_>,
    env: &Arc<CompositionEnv>,
    apis: &BTreeMap<String, Arc<dyn ChatApi>>,
) -> Result<Arc<dyn Provider>, String> {
    let inherited = base
        .as_ref()
        .and_then(|provider| provider.auth().api_key.clone());
    // composeOAuthAuth: the base provider's OAuth auth carries over.
    let oauth = base
        .as_ref()
        .and_then(|provider| provider.auth().oauth.clone());
    // OAuth-only providers get no fabricated API-key login method.
    let api_key = if inherited.is_none() && config.api_key().is_none() && oauth.is_some() {
        None
    } else {
        let raw_headers = config.headers().map_or_default(string_headers);
        Some(compose_api_key_auth(
            inherited.as_ref(),
            config.api_key(),
            raw_headers,
            config.auth_header().unwrap_or(false),
            env,
        ))
    };
    let auth = ProviderAuth { api_key, oauth };

    if let Some(base) = base {
        let wrapped: Arc<dyn Provider> = Arc::new(AuthComposedProvider { base, auth });
        Ok(Arc::new(ModelsConfigProvider::new(
            wrapped,
            Arc::clone(models_config),
            provider_id,
            config.name().map(str::to_owned),
            config.base_url().map(str::to_owned),
        )?))
    } else {
        let composed = ovo_config::models::compose_models(provider_id, &[], Some(&config))
            .map_err(|error| error.message().to_owned())?;
        let mut spec = ProviderSpec {
            id: provider_id.to_owned(),
            name: config.name().map(str::to_owned),
            base_url: config.base_url().map(str::to_owned),
            headers: None,
            auth,
            models: composed,
            api: Some(ApiDispatch::ByApi(apis.clone())),
            images: BTreeMap::new(),
            classifiers: BTreeMap::new(),
            fetch_models: None,
            filter_models: None,
            filter_all_models: None,
        };
        if spec.name.is_none() {
            spec.name = Some(provider_id.to_owned());
        }
        let provider = create_provider(spec).map_err(|error| error.to_string())?;
        Ok(Arc::new(provider))
    }
}

/// `ModelConfig.load` + `rebuildProviders`: register every models.json provider composition.
///
/// Returns the upstream diagnostics: one warning carrying the
/// `models.json error: …` text — the load error and every per-provider
/// composition error joined by blank lines (model-runtime.ts `getError`).
#[must_use]
pub fn compose_providers(
    models: &ovo_ai::models::Models,
    load: &ovo_config::models::ModelsLoad,
    runner: &Arc<dyn CommandRunner>,
    cache: &Arc<CommandCache>,
    apis: &BTreeMap<String, Arc<dyn ChatApi>>,
) -> Vec<Diagnostic> {
    let composition_env = Arc::new(CompositionEnv {
        runner: Arc::clone(runner),
        cache: Arc::clone(cache),
    });
    let mut errors: Vec<String> = Vec::new();
    if let Some(error) = load.error.as_ref() {
        errors.push(error.to_string());
    }
    if load.error.is_none() {
        let models_config = Arc::new(load.config.clone());
        for provider_id in load.config.providers() {
            let Some(config) = load.config.provider(provider_id) else {
                continue;
            };
            let base = models.get_provider(provider_id);
            match compose_provider(
                provider_id,
                base,
                &models_config,
                config,
                &composition_env,
                apis,
            ) {
                Ok(provider) => models.set_provider(provider),
                Err(error) => errors.push(format!("Provider \"{provider_id}\": {error}")),
            }
        }
    }
    if errors.is_empty() {
        Vec::new()
    } else {
        vec![Diagnostic::warning(format!(
            "models.json error: {}",
            errors.join("\n\n")
        ))]
    }
}
