// Ported from earendil-works/pi packages/coding-agent/src/core/remote-catalog-provider.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/utils/management-http.ts (MIT).
//! Remote `pi.dev` provider catalog overlays with routing allowlist
//! validation, 4-hour throttling, conditional ETag/304 revalidation, and
//! CAS persistence.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::auth::is_credential_header;
use crate::auth::resolve::AuthClock;
use crate::http::client::{BoundedGetError, BoundedGetPolicy, BoundedResponse, HttpClient};
use crate::http::retry::parse_http_date_ms;
use crate::http::url::redact_url_for_diagnostics;
use crate::identity::{ClientIdentity, OVO_PRODUCT, OVO_VERSION, format_user_agent};
use crate::models_error::{ModelsError, ModelsErrorCode};
use crate::options::{
    ClassifierOptions, DeferredCancelOptions, DeferredFetchOptions, ImagesOptions,
    SimpleStreamOptions, StreamOptions,
};
use crate::provider::{
    BoxFuture, ModelType, ModelsPublication, PersistAction, Provider, ProviderAuth, RefreshModels,
    RefreshModelsAuth, RefreshModelsContext, model_ids, model_type,
};
use crate::stream::{AssistantStream, StreamTimingChain};
use crate::text::{ParsedJsIsoDate, parse_js_iso_date};
use crate::transcript::TranscriptContext;
use crate::types::classifier::{ClassifierContext, ClassifierResult};
use crate::types::deferred::DeferredHandle;
use crate::types::images::{AssistantImages, ImagesContext};
use crate::types::model::{AnyModel, Model, ModelsStoreEntry};

/// Default remote catalog service base URL.
pub const DEFAULT_CATALOG_BASE_URL: &str = "https://pi.dev";

/// Revalidation throttle interval (4 hours in milliseconds).
pub const REMOTE_CATALOG_REFRESH_INTERVAL_MS: i64 = 4 * 60 * 60 * 1000;

/// Per-attempt timeout for remote catalog fetches.
pub const REMOTE_CATALOG_ATTEMPT_TIMEOUT: Duration = Duration::from_secs(4);

const REMOTE_CATALOG_MAX_RETRIES: usize = 2;
const REMOTE_CATALOG_MODEL_TYPES: [&str; 3] = ["chat", "image", "classifier"];

/// Configuration for [`with_remote_catalog`] and
/// [`crate::catalog::with_personalized_catalog`].
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct RemoteCatalogOptions {
    /// Catalog service origin (default: [`DEFAULT_CATALOG_BASE_URL`]).
    pub base_url: Option<String>,
    /// Embedded catalog generation timestamp in epoch ms (`None` accepts any remote entry).
    pub local_generated_at: Option<i64>,
    /// Clock returning current epoch milliseconds (default: system wall clock).
    pub clock: Option<AuthClock>,
    /// Explicit `User-Agent` header (default: detailed ovo user agent).
    pub user_agent: Option<String>,
}

impl std::fmt::Debug for RemoteCatalogOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let safe_base = self.base_url.as_deref().map(redact_url_for_diagnostics);
        f.debug_struct("RemoteCatalogOptions")
            .field("base_url", &safe_base)
            .field("local_generated_at", &self.local_generated_at)
            .field("user_agent", &self.user_agent)
            .finish_non_exhaustive()
    }
}

pub(crate) fn now_epoch_ms(clock: Option<&AuthClock>) -> i64 {
    if let Some(clock) = clock {
        let value = clock();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "epoch milliseconds fit safely in i64"
        )]
        if value.is_finite() {
            return value as i64;
        }
    }
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .and_then(|elapsed| i64::try_from(elapsed.as_millis()).ok())
        .unwrap_or(0)
}

pub(crate) fn is_secure_or_loopback(url: &url::Url) -> bool {
    if url.scheme() == "https" {
        return true;
    }
    if url.scheme() != "http" {
        return false;
    }
    match url.host() {
        Some(url::Host::Domain(host)) => host.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(addr)) => addr.is_loopback(),
        Some(url::Host::Ipv6(addr)) => addr.is_loopback(),
        None => false,
    }
}

pub(crate) fn default_user_agent(explicit: Option<&str>) -> String {
    if let Some(ua) = explicit {
        return ua.to_owned();
    }
    format_user_agent(Some(&ClientIdentity::default()), OVO_PRODUCT, OVO_VERSION)
}

pub(crate) fn is_newer(last_modified: Option<i64>, local_generated_at: Option<i64>) -> bool {
    local_generated_at.is_none_or(|local| last_modified.is_some_and(|remote| remote > local))
}

pub(crate) fn merge_models(baseline: &[AnyModel], dynamic: &[AnyModel]) -> Vec<AnyModel> {
    let mut positions: HashMap<(ModelType, String), usize> = HashMap::new();
    let mut merged: Vec<AnyModel> = Vec::new();
    for model in baseline.iter().chain(dynamic) {
        let key = (model_type(model), model_ids(model).1.to_owned());
        if let Some(&idx) = positions.get(&key) {
            if let Some(slot) = merged.get_mut(idx) {
                *slot = model.clone();
            }
        } else {
            let idx = merged.len();
            merged.push(model.clone());
            positions.insert(key, idx);
        }
    }
    merged
}

pub(crate) fn extract_chat(models: &[AnyModel]) -> Arc<[Model]> {
    models
        .iter()
        .filter_map(|model| match model {
            AnyModel::Chat(chat) => Some((**chat).clone()),
            AnyModel::Image(_) | AnyModel::Classifier(_) => None,
        })
        .collect()
}

fn model_api(model: &AnyModel) -> &str {
    match model {
        AnyModel::Chat(m) => m.api.as_str(),
        AnyModel::Image(m) => m.api.as_str(),
        AnyModel::Classifier(m) => m.api.as_str(),
    }
}

fn model_base_url(model: &AnyModel) -> &str {
    match model {
        AnyModel::Chat(m) => m.base_url.as_str(),
        AnyModel::Image(m) => m.base_url.as_str(),
        AnyModel::Classifier(m) => m.base_url.as_str(),
    }
}

fn model_headers(model: &AnyModel) -> Option<&Map<String, Value>> {
    match model {
        AnyModel::Chat(m) => m.headers.as_ref(),
        AnyModel::Image(m) => m.headers.as_ref(),
        AnyModel::Classifier(m) => m.headers.as_ref(),
    }
}

/// Allowlist derived from a provider's shipped baseline catalog so remote
/// updates cannot reroute requests to foreign origins, unsupported APIs, or
/// inject credential/arbitrary headers.
pub(crate) struct RoutingAllowlist {
    provider_id: String,
    allowed_origins: HashSet<url::Origin>,
    allows_empty_base_url: bool,
    allowed_apis: HashSet<String>,
    allowed_headers: HashSet<String>,
}

impl RoutingAllowlist {
    pub(crate) fn from_provider(provider: &dyn Provider) -> Self {
        let mut allowed_origins = HashSet::new();
        let mut allows_empty_base_url = provider.base_url().is_none();
        let mut allowed_apis = HashSet::new();
        let mut allowed_headers = HashSet::new();
        if let Some(base_url) = provider.base_url()
            && let Ok(parsed) = url::Url::parse(base_url)
            && matches!(parsed.scheme(), "http" | "https")
        {
            allowed_origins.insert(parsed.origin());
        }
        insert_allowed_headers(&mut allowed_headers, provider.headers());
        for model in provider.get_all_models().iter() {
            allowed_apis.insert(model_api(model).to_owned());
            let base = model_base_url(model);
            if base.is_empty() {
                allows_empty_base_url = true;
            } else if let Ok(parsed) = url::Url::parse(base)
                && matches!(parsed.scheme(), "http" | "https")
            {
                allowed_origins.insert(parsed.origin());
            }
            insert_allowed_headers(&mut allowed_headers, model_headers(model));
        }
        if provider.id() == "openrouter" {
            allowed_apis.insert(String::from("openrouter-chat-images"));
            allowed_apis.insert(String::from("openrouter-images"));
        }
        Self {
            provider_id: provider.id().to_owned(),
            allowed_origins,
            allows_empty_base_url,
            allowed_apis,
            allowed_headers,
        }
    }

    pub(crate) fn validate_model(&self, model: &AnyModel) -> Result<(), String> {
        let (provider, id) = model_ids(model);
        if provider != self.provider_id {
            return Err(format!(
                "model \"{id}\" targets unexpected provider \"{provider}\""
            ));
        }
        let api = model_api(model);
        if !self.allowed_apis.contains(api) {
            return Err(format!("model \"{id}\" uses disallowed api \"{api}\""));
        }
        let base_url = model_base_url(model);
        if base_url.is_empty() {
            if !self.allows_empty_base_url {
                return Err(format!("model \"{id}\" is missing baseUrl"));
            }
        } else {
            let parsed = url::Url::parse(base_url)
                .map_err(|_| format!("model \"{id}\" has invalid baseUrl"))?;
            if !matches!(parsed.scheme(), "http" | "https") {
                return Err(format!("model \"{id}\" uses non-http baseUrl scheme"));
            }
            if !parsed.username().is_empty() || parsed.password().is_some() {
                return Err(format!("model \"{id}\" baseUrl contains userinfo"));
            }
            if !self.allowed_origins.contains(&parsed.origin()) {
                return Err(format!("model \"{id}\" targets disallowed origin"));
            }
        }
        self.validate_headers(id, model_headers(model))?;
        Ok(())
    }

    fn validate_headers(
        &self,
        id: &str,
        headers: Option<&Map<String, Value>>,
    ) -> Result<(), String> {
        let Some(headers) = headers else {
            return Ok(());
        };
        for name in headers.keys() {
            if is_credential_header(name) {
                return Err(format!(
                    "model \"{id}\" carries credential header \"{name}\""
                ));
            }
            if !self.allowed_headers.contains(&name.to_ascii_lowercase()) {
                return Err(format!(
                    "model \"{id}\" carries disallowed header \"{name}\""
                ));
            }
        }
        Ok(())
    }
}

fn insert_allowed_headers(target: &mut HashSet<String>, headers: Option<&Map<String, Value>>) {
    let Some(headers) = headers else {
        return;
    };
    for name in headers.keys() {
        if !is_credential_header(name) {
            target.insert(name.to_ascii_lowercase());
        }
    }
}

fn is_supported_type_tag(entry: &Map<String, Value>) -> bool {
    match entry.get("type") {
        None => true,
        Some(Value::String(tag)) => REMOTE_CATALOG_MODEL_TYPES.contains(&tag.as_str()),
        Some(_) => false,
    }
}

fn parse_catalog(
    provider_id: &str,
    value: &Value,
    allowlist: &RoutingAllowlist,
) -> Result<Vec<AnyModel>, ModelsError> {
    let invalid = |detail: &str| {
        ModelsError::new(
            ModelsErrorCode::ModelSource,
            format!("Invalid model catalog for provider \"{provider_id}\": {detail}"),
        )
    };
    let entries: Vec<&Value> = match value {
        Value::Array(items) => items.iter().collect(),
        Value::Object(map) => match map.get("models") {
            Some(Value::Array(items)) => items.iter().collect(),
            _ => map.values().collect(),
        },
        _ => return Err(invalid("expected array or object")),
    };
    let mut models = Vec::new();
    for entry in entries {
        let Some(mut obj) = entry.as_object().cloned() else {
            continue;
        };
        if !obj.contains_key("id") || !is_supported_type_tag(&obj) {
            continue;
        }
        obj.insert(String::from("provider"), Value::from(provider_id));
        let model: AnyModel = serde_json::from_value(Value::Object(obj))
            .map_err(|_| invalid("model entry failed validation"))?;
        allowlist
            .validate_model(&model)
            .map_err(|reason| invalid(&reason))?;
        models.push(model);
    }
    Ok(models)
}

fn parse_last_modified(headers: &crate::http::headers::HeaderRecord) -> i64 {
    let Some(raw) = headers.get("last-modified") else {
        return 0;
    };
    if let Some(ms) = parse_http_date_ms(raw) {
        return ms;
    }
    match parse_js_iso_date(raw) {
        Some(ParsedJsIsoDate::UtcMs(ms)) => ms,
        _ => 0,
    }
}

const fn is_retryable_status(status: u16) -> bool {
    matches!(status, 408 | 425 | 429 | 500 | 502 | 503 | 504)
}

fn build_catalog_url(catalog_base_url: &str, provider_id: &str) -> Result<url::Url, ModelsError> {
    let base = url::Url::parse(catalog_base_url).map_err(|_| {
        let safe_base = redact_url_for_diagnostics(catalog_base_url);
        ModelsError::new(
            ModelsErrorCode::ModelSource,
            format!("Invalid model catalog base URL: {safe_base}"),
        )
    })?;
    if !base.username().is_empty() || base.password().is_some() || !is_secure_or_loopback(&base) {
        return Err(ModelsError::new(
            ModelsErrorCode::ModelSource,
            "Refusing unsafe model catalog base URL",
        ));
    }
    let encoded_id = utf8_percent_encode(provider_id, NON_ALPHANUMERIC);
    let mut url = base
        .join(&format!("/api/models/providers/{encoded_id}"))
        .map_err(|_| {
            ModelsError::new(
                ModelsErrorCode::ModelSource,
                format!("Invalid model catalog URL for provider {provider_id}"),
            )
        })?;
    url.query_pairs_mut()
        .append_pair("types", &REMOTE_CATALOG_MODEL_TYPES.join(","));
    Ok(url)
}

pub(crate) async fn fetch_remote_catalog(
    http: &HttpClient,
    provider_id: &str,
    catalog_base_url: &str,
    user_agent: &str,
    validator: Option<&str>,
    signal: &CancellationToken,
) -> Result<Option<BoundedResponse>, ModelsError> {
    let url = build_catalog_url(catalog_base_url, provider_id)?;
    let mut headers = vec![("accept", "application/json"), ("user-agent", user_agent)];
    if let Some(etag) = validator {
        headers.push(("if-none-match", etag));
    }
    let policy = BoundedGetPolicy {
        timeout: REMOTE_CATALOG_ATTEMPT_TIMEOUT,
        ..BoundedGetPolicy::default()
    };
    for attempt in 0..=REMOTE_CATALOG_MAX_RETRIES {
        if signal.is_cancelled() {
            return Ok(None);
        }
        match http
            .get_bounded(url.as_str(), &headers, policy, signal)
            .await
        {
            Ok(response) => {
                if is_retryable_status(response.status) && attempt < REMOTE_CATALOG_MAX_RETRIES {
                    continue;
                }
                return Ok(Some(response));
            }
            Err(BoundedGetError::Aborted) => return Ok(None),
            Err(BoundedGetError::Timeout | BoundedGetError::Transport(_))
                if attempt < REMOTE_CATALOG_MAX_RETRIES && !signal.is_cancelled() => {}
            Err(error) => {
                return Err(ModelsError::new(
                    ModelsErrorCode::ModelSource,
                    format!("Model catalog request failed for {provider_id}: {error}"),
                ));
            }
        }
    }
    Ok(None)
}

pub(crate) struct ParsedCatalogResponse {
    pub(crate) models: Vec<AnyModel>,
    pub(crate) last_modified: i64,
    pub(crate) etag: Option<String>,
}

pub(crate) fn decode_catalog_response(
    provider_id: &str,
    response: &BoundedResponse,
    allowlist: &RoutingAllowlist,
) -> Result<ParsedCatalogResponse, ModelsError> {
    let text = std::str::from_utf8(&response.body).map_err(|_| {
        ModelsError::new(
            ModelsErrorCode::ModelSource,
            format!("Invalid model catalog for provider \"{provider_id}\": invalid UTF-8"),
        )
    })?;
    let raw: Value = crate::json::from_str(text).map_err(|_| {
        ModelsError::new(
            ModelsErrorCode::ModelSource,
            format!("Invalid model catalog for provider \"{provider_id}\": invalid JSON"),
        )
    })?;
    let models = parse_catalog(provider_id, &raw, allowlist)?;
    let last_modified = parse_last_modified(&response.headers);
    let etag = response.headers.get("etag").map(str::to_owned);
    Ok(ParsedCatalogResponse {
        models,
        last_modified,
        etag,
    })
}

struct MergedCache {
    base_snapshot: Arc<[AnyModel]>,
    all: Arc<[AnyModel]>,
    chat: Arc<[Model]>,
    dynamic: Vec<AnyModel>,
}

struct RemoteCatalogProvider {
    base: Arc<dyn Provider>,
    http: Arc<HttpClient>,
    catalog_base_url: String,
    local_generated_at: Option<i64>,
    clock: Option<AuthClock>,
    user_agent: String,
    allowlist: RoutingAllowlist,
    cache: Arc<Mutex<MergedCache>>,
}

impl std::fmt::Debug for RemoteCatalogProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let safe_base = redact_url_for_diagnostics(&self.catalog_base_url);
        f.debug_struct("RemoteCatalogProvider")
            .field("id", &self.base.id())
            .field("catalog_base_url", &safe_base)
            .finish_non_exhaustive()
    }
}

/// Wrap a static built-in provider with persisted `pi.dev` catalog overlays.
pub fn with_remote_catalog(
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
    Arc::new(RemoteCatalogProvider {
        base,
        http: Arc::clone(http),
        catalog_base_url,
        local_generated_at: options.local_generated_at,
        clock: options.clock,
        user_agent,
        allowlist,
        cache: Arc::new(Mutex::new(MergedCache {
            base_snapshot,
            all,
            chat,
            dynamic: Vec::new(),
        })),
    })
}

impl RemoteCatalogProvider {
    fn snapshots(&self) -> (Arc<[AnyModel]>, Arc<[Model]>) {
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let base_snapshot = self.base.get_all_models();
        if !Arc::ptr_eq(&cache.base_snapshot, &base_snapshot) {
            let merged: Arc<[AnyModel]> = merge_models(&base_snapshot, &cache.dynamic).into();
            cache.chat = extract_chat(&merged);
            cache.all = merged;
            cache.base_snapshot = base_snapshot;
        }
        (Arc::clone(&cache.all), Arc::clone(&cache.chat))
    }

    fn update_fn(&self, dynamic: Vec<AnyModel>) -> Box<dyn FnOnce() + Send> {
        let cache = Arc::clone(&self.cache);
        let base = Arc::clone(&self.base);
        Box::new(move || {
            let base_snapshot = base.get_all_models();
            let merged: Arc<[AnyModel]> = merge_models(&base_snapshot, &dynamic).into();
            let chat = extract_chat(&merged);
            let mut guard = cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.base_snapshot = base_snapshot;
            guard.all = merged;
            guard.chat = chat;
            guard.dynamic = dynamic;
        })
    }

    fn filter_restorable(&self, stored: Option<&ModelsStoreEntry>) -> Vec<AnyModel> {
        let Some(entry) = stored else {
            return Vec::new();
        };
        if !is_newer(entry.last_modified, self.local_generated_at) {
            return Vec::new();
        }
        entry
            .models
            .iter()
            .filter(|model| self.allowlist.validate_model(model).is_ok())
            .cloned()
            .collect()
    }

    fn should_skip_network(&self, context: &RefreshModelsContext) -> bool {
        if context.force == Some(true) {
            return false;
        }
        let Some(stored) = &context.stored else {
            return false;
        };
        let (Some(checked_at), Some(_)) = (stored.checked_at, stored.last_modified) else {
            return false;
        };
        now_epoch_ms(self.clock.as_ref()).saturating_sub(checked_at)
            < REMOTE_CATALOG_REFRESH_INTERVAL_MS
    }
}

impl RefreshModels for RemoteCatalogProvider {
    fn refresh(&self, context: RefreshModelsContext) -> BoxFuture<'_, Result<(), ModelsError>> {
        Box::pin(async move {
            let restored = self.filter_restorable(context.stored.as_ref());
            if !(context.publish)(ModelsPublication {
                persist: PersistAction::Unchanged,
                update: Some(self.update_fn(restored)),
            })
            .await?
            {
                return Ok(());
            }
            if !context.allow_network
                || context.signal.is_cancelled()
                || self.should_skip_network(&context)
            {
                return Ok(());
            }
            let validator = context
                .stored
                .as_ref()
                .filter(|entry| !entry.models.is_empty())
                .and_then(|entry| entry.etag.as_deref());
            let Some(response) = fetch_remote_catalog(
                &self.http,
                self.base.id(),
                &self.catalog_base_url,
                &self.user_agent,
                validator,
                &context.signal,
            )
            .await?
            else {
                return Ok(());
            };
            if context.signal.is_cancelled() {
                return Ok(());
            }
            let checked_at = now_epoch_ms(self.clock.as_ref());
            if response.status == 304
                && let Some(stored) = &context.stored
                && !stored.models.is_empty()
            {
                let mut refreshed = stored.clone();
                refreshed.checked_at = Some(checked_at);
                let _ = (context.publish)(ModelsPublication {
                    persist: PersistAction::Revalidate {
                        expected: Some(stored.clone()),
                        entry: refreshed,
                    },
                    update: None,
                })
                .await?;
                return Ok(());
            }
            if matches!(response.status, 404 | 501) {
                return Ok(());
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
            let catalog = decode_catalog_response(self.base.id(), &response, &self.allowlist)?;
            if context.signal.is_cancelled() {
                return Ok(());
            }
            if !is_newer(Some(catalog.last_modified), self.local_generated_at) {
                return Ok(());
            }
            if let Some(stored) = &context.stored
                && !stored.models.is_empty()
                && stored
                    .last_modified
                    .is_some_and(|prev| catalog.last_modified <= prev)
            {
                return Ok(());
            }
            let entry = ModelsStoreEntry {
                models: catalog.models.clone(),
                checked_at: Some(checked_at),
                last_modified: Some(catalog.last_modified),
                etag: catalog.etag,
            };
            let _ = (context.publish)(ModelsPublication {
                persist: PersistAction::Revalidate {
                    expected: context.stored,
                    entry,
                },
                update: Some(self.update_fn(catalog.models)),
            })
            .await?;
            Ok(())
        })
    }
}

impl Provider for RemoteCatalogProvider {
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
        RefreshModelsAuth::Configured
    }

    fn filter_models(
        &self,
        models: &[Model],
        credential: Option<&crate::auth::types::Credential>,
    ) -> Vec<Model> {
        self.base.filter_models(models, credential)
    }

    fn filter_all_models(
        &self,
        models: &[AnyModel],
        credential: Option<&crate::auth::types::Credential>,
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
mod tests {
    use super::*;
    use crate::http::client::HttpClientConfig;

    fn debug_provider(base_url: &str) -> Result<String, ModelsError> {
        let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let base: Arc<dyn Provider> = Arc::new(crate::providers::openai(&http)?);
        let base_snapshot = base.get_all_models();
        let all: Arc<[AnyModel]> = base_snapshot.as_ref().to_vec().into();
        let chat = extract_chat(&all);
        let allowlist = RoutingAllowlist::from_provider(base.as_ref());
        let provider = RemoteCatalogProvider {
            base,
            http,
            catalog_base_url: base_url.to_owned(),
            local_generated_at: None,
            clock: None,
            user_agent: default_user_agent(None),
            allowlist,
            cache: Arc::new(Mutex::new(MergedCache {
                base_snapshot,
                all,
                chat,
                dynamic: Vec::new(),
            })),
        };
        Ok(format!("{provider:?}"))
    }

    #[test]
    fn remote_provider_debug_redacts_url() {
        let debug = debug_provider("https://acct:cat-url-marker@pi.dev:99999");
        assert!(
            matches!(debug, Ok(ref text) if !text.contains("cat-url-marker")),
            "RemoteCatalogProvider Debug leaked URL credential: {debug:?}"
        );
    }
}
