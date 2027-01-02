// Ported from earendil-works/pi packages/ai/src/providers/openrouter-api.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/openrouter.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/remote-catalog-provider.ts (MIT).
//! `OpenRouter` pricing conversion and `/models/user` personalized catalog
//! wrapper.

use serde_json::{Map, Value};

use crate::types::model::{AnyModel, ModelCost, ModelCostTier};

fn per_million(value: Option<&Value>, fallback: f64) -> f64 {
    let parsed = value
        .and_then(Value::as_str)
        .and_then(|text| text.trim().parse::<f64>().ok())
        .or_else(|| value.and_then(Value::as_f64));
    match parsed {
        Some(per_token) if per_token.is_finite() && per_token >= 0.0 => {
            (per_token * 1_000_000.0 * 1_000_000.0).round() / 1_000_000.0
        }
        _ => fallback,
    }
}

/// Convert `OpenRouter`'s `$/token` pricing object into `$/1M` tokens.
///
/// Negative, missing, and invalid base prices map to `0`; missing override
/// fields inherit the base price; time-of-day overrides are skipped because
/// [`ModelCostTier`] cannot express UTC windows.
#[must_use]
pub fn openrouter_cost(pricing: &Value) -> ModelCost {
    let obj = pricing.as_object();
    let field = |name: &str| obj.and_then(|map| map.get(name));
    let input = per_million(field("prompt"), 0.0);
    let output = per_million(field("completion"), 0.0);
    let cache_read = per_million(field("input_cache_read"), 0.0);
    let cache_write = per_million(field("input_cache_write"), 0.0);
    let tiers: Vec<ModelCostTier> = field("overrides")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let map = entry.as_object()?;
            let min_tokens = map.get("min_prompt_tokens")?.as_f64()?;
            if map.contains_key("utc_start")
                || map.contains_key("utc_end")
                || map.contains_key("utc_days")
            {
                return None;
            }
            Some(ModelCostTier {
                input_tokens_above: min_tokens,
                input: per_million(map.get("prompt"), input),
                output: per_million(map.get("completion"), output),
                cache_read: per_million(map.get("input_cache_read"), cache_read),
                cache_write: per_million(map.get("input_cache_write"), cache_write),
            })
        })
        .collect();
    ModelCost {
        input,
        output,
        cache_read,
        cache_write,
        image_output: None,
        tiers: (!tiers.is_empty()).then_some(tiers),
        extra: Map::new(),
    }
}

/// Rewrite legacy `openrouter-images` entries saved before the API rename to
/// `openrouter-chat-images` when no `openrouter-chat-images` entry is present.
#[must_use]
pub fn migrate_openrouter_chat_image_api(models: Vec<AnyModel>) -> Vec<AnyModel> {
    let has_old = models.iter().any(
        |model| matches!(model, AnyModel::Image(image) if image.api.as_str() == "openrouter-images"),
    );
    let has_new = models.iter().any(|model| {
        matches!(model, AnyModel::Image(image) if image.api.as_str() == "openrouter-chat-images")
    });
    if !has_old || has_new {
        return models;
    }
    models
        .into_iter()
        .map(|model| match model {
            AnyModel::Image(mut image) if image.api.as_str() == "openrouter-images" => {
                image.api = "openrouter-chat-images".into();
                AnyModel::Image(image)
            }
            other => other,
        })
        .collect()
}

#[cfg(feature = "http")]
mod runtime {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use secrecy::ExposeSecret;
    use serde_json::{Map, Value};
    use tokio_util::sync::CancellationToken;

    use super::{migrate_openrouter_chat_image_api, openrouter_cost};
    use crate::auth::redact::CredentialRedactor;
    use crate::auth::resolve::AuthClock;
    use crate::auth::types::Credential;
    use crate::catalog::remote::{
        DEFAULT_CATALOG_BASE_URL, RemoteCatalogOptions, RoutingAllowlist, decode_catalog_response,
        default_user_agent, extract_chat, fetch_remote_catalog, is_newer, is_secure_or_loopback,
        merge_models, now_epoch_ms,
    };
    use crate::http::client::{BoundedGetError, BoundedGetPolicy, HttpClient};
    use crate::models_error::{ModelsError, ModelsErrorCode};
    use crate::options::{
        ClassifierOptions, DeferredCancelOptions, DeferredFetchOptions, ImagesOptions,
        SimpleStreamOptions, StreamOptions,
    };
    use crate::provider::{
        BoxFuture, ModelsPublication, PersistAction, Provider, ProviderAuth, RefreshModels,
        RefreshModelsAuth, RefreshModelsContext, model_ids,
    };
    use crate::stream::{AssistantStream, StreamTimingChain};
    use crate::transcript::TranscriptContext;
    use crate::types::classifier::{ClassifierContext, ClassifierResult};
    use crate::types::deferred::DeferredHandle;
    use crate::types::images::{AssistantImages, ImagesContext};
    use crate::types::model::{AnyModel, Model, ModelsStoreEntry};

    const OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api/v1";
    const OPENROUTER_USER_MODELS_TIMEOUT: Duration = Duration::from_secs(15);

    fn positive_u64(value: Option<&Value>) -> Option<u64> {
        value.and_then(Value::as_u64).filter(|number| *number > 0)
    }

    fn apply_user_models(
        catalog: Vec<AnyModel>,
        body: &Value,
    ) -> Result<Vec<AnyModel>, ModelsError> {
        let Some(entries) = body.get("data").and_then(Value::as_array) else {
            return Err(ModelsError::new(
                ModelsErrorCode::ModelSource,
                "Invalid OpenRouter model list response",
            ));
        };
        let mut allowed: HashMap<&str, &Map<String, Value>> = HashMap::new();
        for entry in entries {
            if let Some(obj) = entry.as_object()
                && let Some(id) = obj.get("id").and_then(Value::as_str)
            {
                allowed.insert(id, obj);
            }
        }
        let mut out = Vec::new();
        for model in catalog {
            if let Some(updated) = personalize_model(model, &allowed) {
                out.push(updated);
            }
        }
        Ok(out)
    }

    fn personalize_model(
        model: AnyModel,
        allowed: &HashMap<&str, &Map<String, Value>>,
    ) -> Option<AnyModel> {
        let AnyModel::Chat(mut chat) = model else {
            return Some(model);
        };
        let entry = allowed.get(chat.id.as_str())?;
        let top = entry.get("top_provider").and_then(Value::as_object);
        if let Some(context_window) = positive_u64(top.and_then(|map| map.get("context_length")))
            .or_else(|| positive_u64(entry.get("context_length")))
        {
            chat.context_window = context_window;
        }
        if let Some(max_tokens) = positive_u64(top.and_then(|map| map.get("max_completion_tokens")))
        {
            chat.max_tokens = max_tokens;
        }
        if let Some(pricing) = entry.get("pricing").filter(|value| value.is_object()) {
            chat.cost = openrouter_cost(pricing);
        }
        Some(AnyModel::Chat(chat))
    }

    /// Filter an `OpenRouter` catalog to chat models allowed by the caller's
    /// credential via `GET <baseUrl>/models/user`, updating limits and prices
    /// while leaving image and classifier models untouched.
    ///
    /// Returns the catalog unchanged when no credential is present or when the
    /// endpoint answers `401`, `403`, or `404`.
    ///
    /// # Errors
    /// Returns a `model_source` error for unsafe non-https URLs, transport
    /// failures, non-2xx statuses other than 401/403/404, or malformed bodies.
    pub async fn personalize_openrouter_catalog(
        http: &HttpClient,
        catalog: Vec<AnyModel>,
        credential: Option<&Credential>,
        base_url: Option<&str>,
        signal: &CancellationToken,
    ) -> Result<Vec<AnyModel>, ModelsError> {
        personalize_openrouter_catalog_inner(http, catalog, credential, base_url, signal)
            .await
            .map(|(models, _)| models)
    }

    async fn personalize_openrouter_catalog_inner(
        http: &HttpClient,
        catalog: Vec<AnyModel>,
        credential: Option<&Credential>,
        base_url: Option<&str>,
        signal: &CancellationToken,
    ) -> Result<(Vec<AnyModel>, bool), ModelsError> {
        let key = match credential {
            Some(Credential::OAuth(oauth)) => Some(oauth.access.expose_secret()),
            Some(Credential::ApiKey(api_key)) => {
                api_key.key.as_ref().map(ExposeSecret::expose_secret)
            }
            None => None,
        }
        .filter(|value| !value.is_empty());
        let Some(key) = key else {
            return Ok((catalog, false));
        };
        let base = base_url
            .unwrap_or(OPENROUTER_BASE_URL)
            .trim_end_matches('/');
        let url = url::Url::parse(&format!("{base}/models/user")).map_err(|_| {
            ModelsError::new(ModelsErrorCode::ModelSource, "Invalid OpenRouter base URL")
        })?;
        if !url.username().is_empty() || url.password().is_some() || !is_secure_or_loopback(&url) {
            return Err(ModelsError::new(
                ModelsErrorCode::ModelSource,
                "Refusing to send OpenRouter credential over non-https URL",
            ));
        }
        let auth_header = format!("Bearer {key}");
        let headers = [
            ("accept", "application/json"),
            ("authorization", auth_header.as_str()),
        ];
        let redactor = CredentialRedactor::from_headers(headers);
        let policy = BoundedGetPolicy {
            timeout: OPENROUTER_USER_MODELS_TIMEOUT,
            ..BoundedGetPolicy::default()
        };
        let response = match http
            .get_bounded(url.as_str(), &headers, policy, signal)
            .await
        {
            Ok(response) => response,
            Err(BoundedGetError::Aborted) => return Ok((catalog, false)),
            Err(error) => {
                let mut msg = format!("OpenRouter model list request failed: {error}");
                redactor.redact_field(&mut msg);
                return Err(ModelsError::new(ModelsErrorCode::ModelSource, msg));
            }
        };
        if matches!(response.status, 401 | 403 | 404) {
            return Ok((catalog, false));
        }
        if !(200..300).contains(&response.status) {
            return Err(ModelsError::new(
                ModelsErrorCode::ModelSource,
                format!("OpenRouter model list request failed: {}", response.status),
            ));
        }
        let text = std::str::from_utf8(&response.body).map_err(|_| {
            ModelsError::new(
                ModelsErrorCode::ModelSource,
                "Invalid OpenRouter model list response",
            )
        })?;
        let body: Value = crate::json::from_str(text).map_err(|_| {
            ModelsError::new(
                ModelsErrorCode::ModelSource,
                "Invalid OpenRouter model list response",
            )
        })?;
        apply_user_models(catalog, &body).map(|models| (models, true))
    }

    struct PersonalCache {
        base_snapshot: Arc<[AnyModel]>,
        all: Arc<[AnyModel]>,
        chat: Arc<[Model]>,
        personal: Vec<AnyModel>,
    }

    struct PersonalizedCatalogProvider {
        base: Arc<dyn Provider>,
        http: Arc<HttpClient>,
        catalog_base_url: String,
        local_generated_at: Option<i64>,
        clock: Option<AuthClock>,
        user_agent: String,
        allowlist: RoutingAllowlist,
        cache: Arc<Mutex<PersonalCache>>,
    }

    impl std::fmt::Debug for PersonalizedCatalogProvider {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            let safe_base = crate::http::url::redact_url_for_diagnostics(&self.catalog_base_url);
            f.debug_struct("PersonalizedCatalogProvider")
                .field("id", &self.base.id())
                .field("catalog_base_url", &safe_base)
                .finish_non_exhaustive()
        }
    }

    /// Wrap the `OpenRouter` built-in provider so each network refresh merges
    /// newer `pi.dev` models and personalizes them via `GET /models/user`.
    pub fn with_personalized_catalog(
        base: Arc<dyn Provider>,
        http: &Arc<HttpClient>,
        options: RemoteCatalogOptions,
    ) -> Arc<dyn Provider> {
        let base_snapshot = base.get_all_models();
        let all: Arc<[AnyModel]> = base_snapshot.as_ref().to_vec().into();
        let chat = extract_chat(&all);
        let allowlist = RoutingAllowlist::from_provider(base.as_ref());
        let catalog_base_url = options
            .base_url
            .unwrap_or_else(|| String::from(DEFAULT_CATALOG_BASE_URL));
        let user_agent = default_user_agent(options.user_agent.as_deref());
        Arc::new(PersonalizedCatalogProvider {
            base,
            http: Arc::clone(http),
            catalog_base_url,
            local_generated_at: options.local_generated_at,
            clock: options.clock,
            user_agent,
            allowlist,
            cache: Arc::new(Mutex::new(PersonalCache {
                base_snapshot,
                all,
                chat,
                personal: Vec::new(),
            })),
        })
    }

    impl PersonalizedCatalogProvider {
        fn snapshots(&self) -> (Arc<[AnyModel]>, Arc<[Model]>) {
            let mut cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let base_snapshot = self.base.get_all_models();
            if cache.personal.is_empty() && !Arc::ptr_eq(&cache.base_snapshot, &base_snapshot) {
                cache.chat = extract_chat(&base_snapshot);
                cache.all = Arc::clone(&base_snapshot);
                cache.base_snapshot = base_snapshot;
            }
            (Arc::clone(&cache.all), Arc::clone(&cache.chat))
        }

        fn update_fn(&self, personal: Vec<AnyModel>) -> Box<dyn FnOnce() + Send> {
            let cache = Arc::clone(&self.cache);
            let base = Arc::clone(&self.base);
            Box::new(move || apply_personal_update(&cache, &base, personal))
        }

        fn restore_models(&self, stored: Option<&ModelsStoreEntry>) -> Vec<AnyModel> {
            let Some(entry) = stored else {
                return Vec::new();
            };
            let migrated = migrate_openrouter_chat_image_api(
                entry
                    .models
                    .iter()
                    .filter(|model| model_ids(model).0 == self.base.id())
                    .cloned()
                    .collect(),
            );
            migrated
                .into_iter()
                .filter(|model| self.allowlist.validate_model(model).is_ok())
                .collect()
        }
    }

    fn apply_personal_update(
        cache: &Mutex<PersonalCache>,
        base: &Arc<dyn Provider>,
        personal: Vec<AnyModel>,
    ) {
        let base_snapshot = base.get_all_models();
        let all: Arc<[AnyModel]> = if personal.is_empty() {
            Arc::clone(&base_snapshot)
        } else {
            personal.clone().into()
        };
        let chat = extract_chat(&all);
        let mut guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.base_snapshot = base_snapshot;
        guard.all = all;
        guard.chat = chat;
        guard.personal = personal;
    }

    impl PersonalizedCatalogProvider {
        async fn run_refresh(&self, context: RefreshModelsContext) -> Result<(), ModelsError> {
            let restored = self.restore_models(context.stored.as_ref());
            if !(context.publish)(ModelsPublication {
                persist: PersistAction::Unchanged,
                update: Some(self.update_fn(restored)),
            })
            .await?
            {
                return Ok(());
            }
            if !context.allow_network || context.signal.is_cancelled() {
                return Ok(());
            }
            let Some(response) = fetch_remote_catalog(
                &self.http,
                self.base.id(),
                &self.catalog_base_url,
                &self.user_agent,
                None,
                &context.signal,
            )
            .await?
            else {
                return Ok(());
            };
            if context.signal.is_cancelled() {
                return Ok(());
            }
            let remote = self.decode_remote_overlay(&response)?;
            let merged = merge_models(&self.base.get_all_models(), &remote);
            let has_remote = !remote.is_empty();
            let (personalized, applied) = personalize_openrouter_catalog_inner(
                &self.http,
                merged,
                context.credential.as_ref(),
                context.base_url.as_deref().or_else(|| self.base.base_url()),
                &context.signal,
            )
            .await?;
            if context.signal.is_cancelled() || (!applied && !has_remote) {
                return Ok(());
            }
            let entry = ModelsStoreEntry {
                models: personalized.clone(),
                checked_at: Some(now_epoch_ms(self.clock.as_ref())),
                last_modified: None,
                etag: None,
            };
            let _ = (context.publish)(ModelsPublication {
                persist: PersistAction::Revalidate {
                    expected: context.stored,
                    entry,
                },
                update: Some(self.update_fn(personalized)),
            })
            .await?;
            Ok(())
        }

        fn decode_remote_overlay(
            &self,
            response: &crate::http::client::BoundedResponse,
        ) -> Result<Vec<AnyModel>, ModelsError> {
            if matches!(response.status, 404 | 501) {
                return Ok(Vec::new());
            }
            if !(200..300).contains(&response.status) {
                return Err(ModelsError::new(
                    ModelsErrorCode::ModelSource,
                    format!(
                        "Model catalog request failed for {}: {}",
                        self.base.id(),
                        response.status
                    ),
                ));
            }
            let catalog = decode_catalog_response(self.base.id(), response, &self.allowlist)?;
            if is_newer(Some(catalog.last_modified), self.local_generated_at) {
                Ok(migrate_openrouter_chat_image_api(catalog.models))
            } else {
                Ok(Vec::new())
            }
        }
    }

    impl RefreshModels for PersonalizedCatalogProvider {
        fn refresh(&self, context: RefreshModelsContext) -> BoxFuture<'_, Result<(), ModelsError>> {
            Box::pin(self.run_refresh(context))
        }
    }

    impl Provider for PersonalizedCatalogProvider {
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
            self.base.auth()
        }

        fn get_models(&self) -> Arc<[Model]> {
            self.snapshots().1
        }

        fn get_all_models(&self) -> Arc<[AnyModel]> {
            self.snapshots().0
        }

        fn refresh_models(&self) -> Option<&dyn RefreshModels> {
            Some(self)
        }

        fn refresh_models_auth(&self) -> RefreshModelsAuth {
            RefreshModelsAuth::Resolved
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
    #[cfg(test)]
    pub(super) fn debug_provider(base_url: &str) -> Result<String, ModelsError> {
        let http = Arc::new(HttpClient::new(
            crate::http::client::HttpClientConfig::default(),
        ));
        let base: Arc<dyn Provider> = Arc::new(crate::providers::openrouter(&http)?);
        let base_snapshot = base.get_all_models();
        let all: Arc<[AnyModel]> = base_snapshot.as_ref().to_vec().into();
        let chat = extract_chat(&all);
        let allowlist = RoutingAllowlist::from_provider(base.as_ref());
        let provider = PersonalizedCatalogProvider {
            base,
            http,
            catalog_base_url: base_url.to_owned(),
            local_generated_at: None,
            clock: None,
            user_agent: default_user_agent(None),
            allowlist,
            cache: Arc::new(Mutex::new(PersonalCache {
                base_snapshot,
                all,
                chat,
                personal: Vec::new(),
            })),
        };
        Ok(format!("{provider:?}"))
    }
}

#[cfg(feature = "http")]
pub use runtime::{personalize_openrouter_catalog, with_personalized_catalog};

#[cfg(test)]
#[cfg(feature = "http")]
mod tests {
    #[test]
    fn personalized_provider_debug_redacts_url() {
        let debug = super::runtime::debug_provider("https://acct:cat-url-marker@pi.dev:99999");
        assert!(
            matches!(debug, Ok(ref text) if !text.contains("cat-url-marker")),
            "PersonalizedCatalogProvider Debug leaked URL credential: {debug:?}"
        );
    }
}
