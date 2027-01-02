// Ported from earendil-works/pi packages/ai/src/providers/radius-config.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/radius.ts (MIT).
//! Radius gateway provider with a persisted, dynamically refreshed catalog.

use std::sync::{Arc, Mutex};

use secrecy::ExposeSecret;
use serde_json::{Map, Value};

use crate::api::pi_messages::PiMessagesApi;
use crate::auth::env::Env;
use crate::auth::is_credential_header;
use crate::auth::redact::CredentialRedactor;
use crate::auth::resolve::{ApiKeyAuth, AuthClock, system_clock};
use crate::auth::types::Credential;
use crate::http::client::{BoundedGetError, BoundedGetPolicy, HttpClient};
use crate::http::url::redact_url_for_diagnostics;
use crate::models_error::{ModelsError, ModelsErrorCode};
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::provider::{
    BoxFuture, ChatApi as _, ModelType, ModelsPublication, PersistAction, Provider, ProviderAuth,
    RefreshModels, RefreshModelsContext, model_ids, model_type,
};
use crate::stream::AssistantStream;
use crate::transcript::TranscriptContext;
use crate::types::model::{AnyModel, Model, ModelsStoreEntry};

/// Default Radius gateway endpoint when [`RadiusOptions::gateway`] is unset.
pub const DEFAULT_RADIUS_GATEWAY: &str = "https://radius.pi.dev";

const MAX_ERROR_PREVIEW_CHARS: usize = 512;

/// Construction options for [`radius`].
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct RadiusOptions {
    /// Registered provider id (default: `"radius"`).
    pub id: Option<String>,
    /// Display name (default: `"Radius"`).
    pub name: Option<String>,
    /// Gateway origin URL (default: [`DEFAULT_RADIUS_GATEWAY`]).
    pub gateway: Option<String>,
    /// Optional clock for OAuth token expiry calculations.
    pub clock: Option<AuthClock>,
}

impl std::fmt::Debug for RadiusOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let safe_gateway = self.gateway.as_deref().map(redact_url_for_diagnostics);
        f.debug_struct("RadiusOptions")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("gateway", &safe_gateway)
            .finish_non_exhaustive()
    }
}

/// Normalize a Radius gateway URL: prepend `https://` if no `http(s)://`
/// scheme is present and strip trailing slashes.
#[must_use]
pub fn normalize_radius_gateway_url(value: &str) -> String {
    let lower = value.to_ascii_lowercase();
    let with_scheme = if lower.starts_with("http://") || lower.starts_with("https://") {
        value.to_owned()
    } else {
        format!("https://{value}")
    };
    with_scheme.trim_end_matches('/').to_owned()
}

struct RadiusCatalog {
    all_cache: Arc<[AnyModel]>,
    chat_cache: Arc<[Model]>,
}

impl RadiusCatalog {
    fn new(baseline: Vec<AnyModel>) -> Self {
        let all_cache: Arc<[AnyModel]> = baseline.into();
        let chat_cache = extract_chat(&all_cache);
        Self {
            all_cache,
            chat_cache,
        }
    }

    fn replace(&mut self, models: Vec<AnyModel>) {
        let snapshot: Arc<[AnyModel]> = models.into();
        self.chat_cache = extract_chat(&snapshot);
        self.all_cache = snapshot;
    }

    fn snapshots(&self) -> (Arc<[AnyModel]>, Arc<[Model]>) {
        (Arc::clone(&self.all_cache), Arc::clone(&self.chat_cache))
    }
}

fn extract_chat(models: &[AnyModel]) -> Arc<[Model]> {
    models
        .iter()
        .filter_map(|model| match model {
            AnyModel::Chat(chat) => Some((**chat).clone()),
            AnyModel::Image(_) | AnyModel::Classifier(_) => None,
        })
        .collect()
}

fn rewrite_provider(model: AnyModel, provider_id: &str) -> AnyModel {
    match model {
        AnyModel::Chat(mut chat) => {
            chat.provider = provider_id.to_owned().into();
            AnyModel::Chat(chat)
        }
        AnyModel::Image(mut image) => {
            image.provider = provider_id.to_owned().into();
            AnyModel::Image(image)
        }
        AnyModel::Classifier(mut classifier) => {
            classifier.provider = provider_id.to_owned().into();
            AnyModel::Classifier(classifier)
        }
    }
}

fn default_baseline(provider_id: &str, gateway: &str) -> Result<Vec<AnyModel>, ModelsError> {
    if gateway != normalize_radius_gateway_url(DEFAULT_RADIUS_GATEWAY) {
        return Ok(Vec::new());
    }
    let mut models = Vec::new();
    for kind in [ModelType::Chat, ModelType::Classifier, ModelType::Image] {
        for model in crate::catalog::models("radius", kind)? {
            models.push(rewrite_provider(model, provider_id));
        }
    }
    Ok(models)
}

/// Radius gateway provider backed by `pi-messages` with dynamic `/v1/config`
/// catalog refresh and offline `models-store.json` restore.
struct RadiusProvider {
    id: String,
    name: String,
    gateway: String,
    auth: ProviderAuth,
    http: Arc<HttpClient>,
    streams: PiMessagesApi,
    catalog: Arc<Mutex<RadiusCatalog>>,
}

impl std::fmt::Debug for RadiusProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let safe_gateway = redact_url_for_diagnostics(&self.gateway);
        f.debug_struct("RadiusProvider")
            .field("id", &self.id)
            .field("gateway", &safe_gateway)
            .finish_non_exhaustive()
    }
}

/// Build the Radius dynamic gateway provider (`radiusProvider` in upstream).
///
/// # Errors
/// Returns a `model_source` error if the embedded default Radius catalog fails
/// to parse.
pub fn radius(
    http: &Arc<HttpClient>,
    env: &Arc<dyn Env>,
    options: RadiusOptions,
) -> Result<Arc<dyn Provider>, ModelsError> {
    let id = options.id.unwrap_or_else(|| String::from("radius"));
    let name = options.name.unwrap_or_else(|| String::from("Radius"));
    let gateway =
        normalize_radius_gateway_url(options.gateway.as_deref().unwrap_or(DEFAULT_RADIUS_GATEWAY));
    let baseline = default_baseline(&id, &gateway)?;
    let clock = options.clock.unwrap_or_else(system_clock);
    let auth = ProviderAuth {
        api_key: Some(ApiKeyAuth::env_api_key(
            "Radius API key",
            &["RADIUS_API_KEY"],
        )),
        oauth: Some(crate::auth::oauth::radius_oauth(
            http, &clock, &name, &gateway,
        )),
    };
    Ok(Arc::new(RadiusProvider {
        id,
        name,
        gateway,
        auth,
        http: Arc::clone(http),
        streams: PiMessagesApi::new(Arc::clone(http), Arc::clone(env)),
        catalog: Arc::new(Mutex::new(RadiusCatalog::new(baseline))),
    }))
}

impl Provider for RadiusProvider {
    fn id(&self) -> &str {
        &self.id
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn auth(&self) -> &ProviderAuth {
        &self.auth
    }

    fn get_models(&self) -> Arc<[Model]> {
        self.catalog
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .snapshots()
            .1
    }

    fn get_all_models(&self) -> Arc<[AnyModel]> {
        self.catalog
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .snapshots()
            .0
    }

    fn refresh_models(&self) -> Option<&dyn RefreshModels> {
        Some(self)
    }

    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.streams.stream(model, context, options)
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        self.streams.stream_simple(model, context, options)
    }
}

impl RadiusProvider {
    fn model_source_error(message: impl Into<String>) -> ModelsError {
        ModelsError::new(ModelsErrorCode::ModelSource, message)
    }

    fn update_fn(&self, models: Vec<AnyModel>) -> Box<dyn FnOnce() + Send> {
        let catalog = Arc::clone(&self.catalog);
        Box::new(move || {
            catalog
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .replace(models);
        })
    }

    async fn fetch_config(
        &self,
        api_key: Option<&str>,
        signal: &tokio_util::sync::CancellationToken,
    ) -> Result<Option<Vec<AnyModel>>, ModelsError> {
        let safe_gateway = redact_url_for_diagnostics(&self.gateway);
        let base = url::Url::parse(&self.gateway).map_err(|_| {
            Self::model_source_error(format!("Invalid Radius gateway URL: {safe_gateway}"))
        })?;
        if !base.username().is_empty() || base.password().is_some() {
            return Err(Self::model_source_error(format!(
                "Refusing unsafe Radius gateway URL: {safe_gateway}"
            )));
        }
        let url = base.join("/v1/config").map_err(|_| {
            Self::model_source_error(format!("Invalid Radius gateway URL: {safe_gateway}"))
        })?;
        if api_key.is_some() && !is_secure_or_loopback(&url) {
            return Err(Self::model_source_error(format!(
                "Refusing to send Radius credential over non-https gateway: {safe_gateway}"
            )));
        }
        let mut headers = vec![("accept", "application/json")];
        let auth_value = api_key.map(|key| format!("Bearer {key}"));
        if let Some(value) = auth_value.as_deref() {
            headers.push(("authorization", value));
        }
        let redactor = CredentialRedactor::from_headers(headers.iter().copied());
        let response = match self
            .http
            .get_bounded(url.as_str(), &headers, BoundedGetPolicy::default(), signal)
            .await
        {
            Ok(response) => response,
            Err(BoundedGetError::Aborted) => return Ok(None),
            Err(error) => {
                return Err(Self::model_source_error(format!(
                    "Could not load Radius config from {safe_gateway}: {error}"
                )));
            }
        };
        if !(200..300).contains(&response.status) {
            let mut text = String::from_utf8_lossy(&response.body).into_owned();
            redactor.redact_field(&mut text);
            let preview = truncate_preview(&text);
            return Err(Self::model_source_error(format!(
                "Could not load Radius config from {safe_gateway}: {}: {preview}",
                response.status
            )));
        }
        let text = std::str::from_utf8(&response.body).map_err(|_| {
            Self::model_source_error(format!("Invalid Radius config from {safe_gateway}"))
        })?;
        let raw: Value = crate::json::from_str(text).map_err(|_| {
            Self::model_source_error(format!("Invalid Radius config from {safe_gateway}"))
        })?;
        let models = parse_gateway_config(&self.id, &safe_gateway, &raw).map_err(|error| {
            let mut message = error.to_string();
            redactor.redact_field(&mut message);
            Self::model_source_error(message)
        })?;
        Ok(Some(models))
    }
}

fn checked_at_ms() -> Option<i64> {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .and_then(|elapsed| i64::try_from(elapsed.as_millis()).ok())
}

fn store_entry(models: Vec<AnyModel>) -> ModelsStoreEntry {
    ModelsStoreEntry {
        models,
        checked_at: checked_at_ms(),
        last_modified: None,
        etag: None,
    }
}

fn model_base_url(model: &AnyModel) -> &str {
    match model {
        AnyModel::Chat(m) => m.base_url.as_str(),
        AnyModel::Image(m) => m.base_url.as_str(),
        AnyModel::Classifier(m) => m.base_url.as_str(),
    }
}

fn is_restorable_model(model: &AnyModel, provider_id: &str) -> bool {
    model_ids(model).0 == provider_id
        && matches!(
            model_type(model),
            ModelType::Chat | ModelType::Classifier | ModelType::Image
        )
        && is_safe_http_base_url(model_base_url(model))
}

impl RadiusProvider {
    async fn restore_or_import(&self, context: &RefreshModelsContext) -> Result<bool, ModelsError> {
        if let Some(stored) = &context.stored {
            let restored = stored
                .models
                .iter()
                .filter(|model| is_restorable_model(model, &self.id))
                .cloned()
                .collect();
            return (context.publish)(ModelsPublication {
                persist: PersistAction::Unchanged,
                update: Some(self.update_fn(restored)),
            })
            .await;
        }
        let Some(Credential::OAuth(oauth)) = &context.credential else {
            return Ok(true);
        };
        let Some(raw_config) = oauth.extra.get("gatewayConfig") else {
            return Ok(true);
        };
        let Ok(legacy) = parse_gateway_chat_only(&self.id, raw_config) else {
            return Ok(true);
        };
        if legacy.is_empty() {
            return Ok(true);
        }
        (context.publish)(ModelsPublication {
            persist: PersistAction::Write(store_entry(legacy.clone())),
            update: Some(self.update_fn(legacy)),
        })
        .await
    }
}

impl RefreshModels for RadiusProvider {
    fn refresh(&self, context: RefreshModelsContext) -> BoxFuture<'_, Result<(), ModelsError>> {
        Box::pin(async move {
            if !self.restore_or_import(&context).await? {
                return Ok(());
            }
            if !context.allow_network || context.signal.is_cancelled() {
                return Ok(());
            }
            let api_key = match &context.credential {
                Some(Credential::OAuth(oauth)) => Some(oauth.access.expose_secret()),
                Some(Credential::ApiKey(key)) => key.key.as_ref().map(ExposeSecret::expose_secret),
                None => None,
            }
            .filter(|key| !key.is_empty());
            let Some(refreshed) = self.fetch_config(api_key, &context.signal).await? else {
                return Ok(());
            };
            if context.signal.is_cancelled() {
                return Ok(());
            }
            let _ = (context.publish)(ModelsPublication {
                persist: PersistAction::Write(store_entry(refreshed.clone())),
                update: Some(self.update_fn(refreshed)),
            })
            .await?;
            Ok(())
        })
    }
}

fn is_secure_or_loopback(url: &url::Url) -> bool {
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

fn truncate_preview(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.chars().count() <= MAX_ERROR_PREVIEW_CHARS {
        return trimmed.to_owned();
    }
    let mut out: String = trimmed.chars().take(MAX_ERROR_PREVIEW_CHARS).collect();
    out.push('…');
    out
}

fn has_classifier_fields(obj: &Map<String, Value>) -> bool {
    obj.get("id").is_some_and(Value::is_string)
        && obj.get("name").is_some_and(Value::is_string)
        && obj.get("input").is_some_and(Value::is_array)
        && obj.get("cost").is_some_and(Value::is_object)
        && obj.get("contextWindow").is_some_and(Value::is_number)
}

fn is_valid_chat(value: &Value) -> bool {
    value.as_object().is_some_and(|obj| {
        has_classifier_fields(obj)
            && obj.get("reasoning").is_some_and(Value::is_boolean)
            && obj.get("maxTokens").is_some_and(Value::is_number)
    })
}

fn is_valid_classifier(value: &Value) -> bool {
    value.as_object().is_some_and(has_classifier_fields)
}

fn is_valid_image(value: &Value) -> bool {
    value.as_object().is_some_and(|obj| {
        obj.get("id").is_some_and(Value::is_string)
            && obj.get("name").is_some_and(Value::is_string)
            && obj.get("input").is_some_and(Value::is_array)
            && obj
                .get("output")
                .and_then(Value::as_array)
                .is_some_and(|out| out.iter().any(|item| item.as_str() == Some("image")))
            && obj.get("cost").is_some_and(Value::is_object)
    })
}

fn sanitize_modalities(values: Option<&Value>) -> Value {
    let items = values
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|value| matches!(value.as_str(), Some("text" | "image")))
        .cloned()
        .collect();
    Value::Array(items)
}

fn check_no_credential_headers(
    provider_id: &str,
    model_id: &str,
    obj: &Map<String, Value>,
) -> Result<(), ModelsError> {
    let Some(headers) = obj.get("headers").and_then(Value::as_object) else {
        return Ok(());
    };
    for name in headers.keys() {
        if is_credential_header(name) {
            return Err(RadiusProvider::model_source_error(format!(
                "Invalid Radius config for provider \"{provider_id}\": model \"{model_id}\" carries credential header \"{name}\""
            )));
        }
    }
    Ok(())
}

fn decode_entry(
    provider_id: &str,
    base_url: &str,
    api: &str,
    model_type_tag: Option<&str>,
    raw: &Value,
    sanitize_image_modalities: bool,
) -> Result<AnyModel, ModelsError> {
    let Some(mut obj) = raw.as_object().cloned() else {
        return Err(RadiusProvider::model_source_error(
            "Invalid Radius config model entry",
        ));
    };
    let model_id = obj.get("id").and_then(Value::as_str).unwrap_or_default();
    check_no_credential_headers(provider_id, model_id, &obj)?;
    obj.insert(String::from("api"), Value::from(api));
    obj.insert(String::from("provider"), Value::from(provider_id));
    obj.insert(String::from("baseUrl"), Value::from(base_url));
    if let Some(tag) = model_type_tag {
        obj.insert(String::from("type"), Value::from(tag));
    } else {
        obj.shift_remove("type");
    }
    if sanitize_image_modalities {
        let input = sanitize_modalities(obj.get("input"));
        let output = sanitize_modalities(obj.get("output"));
        obj.insert(String::from("input"), input);
        obj.insert(String::from("output"), output);
    }
    serde_json::from_value(Value::Object(obj)).map_err(|_| {
        RadiusProvider::model_source_error(format!(
            "Invalid Radius config model for provider \"{provider_id}\""
        ))
    })
}

fn is_safe_http_base_url(value: &str) -> bool {
    !value.is_empty()
        && url::Url::parse(value).is_ok_and(|parsed| {
            is_secure_or_loopback(&parsed)
                && parsed.username().is_empty()
                && parsed.password().is_none()
        })
}

fn valid_http_base_url(obj: &Map<String, Value>) -> Option<&str> {
    obj.get("baseUrl")
        .and_then(Value::as_str)
        .filter(|value| is_safe_http_base_url(value))
}

fn parse_gateway_chat_only(provider_id: &str, raw: &Value) -> Result<Vec<AnyModel>, ModelsError> {
    let Some(obj) = raw.as_object() else {
        return Err(RadiusProvider::model_source_error("Invalid Radius config"));
    };
    let Some(base_url) = valid_http_base_url(obj) else {
        return Err(RadiusProvider::model_source_error("Invalid Radius config"));
    };
    let Some(models) = obj.get("models").and_then(Value::as_array) else {
        return Err(RadiusProvider::model_source_error("Invalid Radius config"));
    };
    let mut out = Vec::new();
    for entry in models.iter().filter(|entry| is_valid_chat(entry)) {
        out.push(decode_entry(
            provider_id,
            base_url,
            "pi-messages",
            None,
            entry,
            false,
        )?);
    }
    Ok(out)
}

fn parse_gateway_config(
    provider_id: &str,
    gateway: &str,
    raw: &Value,
) -> Result<Vec<AnyModel>, ModelsError> {
    let invalid =
        || RadiusProvider::model_source_error(format!("Invalid Radius config from {gateway}"));
    let Some(obj) = raw.as_object() else {
        return Err(invalid());
    };
    let Some(base_url) = valid_http_base_url(obj) else {
        return Err(invalid());
    };
    let Some(chat_entries) = obj.get("models").and_then(Value::as_array) else {
        return Err(invalid());
    };
    let mut out = Vec::new();
    for entry in chat_entries.iter().filter(|entry| is_valid_chat(entry)) {
        out.push(decode_entry(
            provider_id,
            base_url,
            "pi-messages",
            None,
            entry,
            false,
        )?);
    }
    for entry in obj
        .get("decision")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|entry| is_valid_classifier(entry))
    {
        out.push(decode_entry(
            provider_id,
            base_url,
            "pi-decision",
            Some("classifier"),
            entry,
            false,
        )?);
    }
    for entry in obj
        .get("images")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|entry| is_valid_image(entry))
    {
        out.push(decode_entry(
            provider_id,
            base_url,
            "pi-image",
            Some("image"),
            entry,
            true,
        )?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::env::MapEnv;
    use crate::http::client::HttpClientConfig;

    #[test]
    fn radius_provider_debug_redacts_url() {
        let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let env: Arc<dyn Env> = Arc::new(MapEnv::new([]));
        let provider = RadiusProvider {
            id: String::from("radius"),
            name: String::from("Radius"),
            gateway: String::from("https://acct:rad-url-marker@127.0.0.1:1/v1?token=rad-q"),
            auth: ProviderAuth {
                api_key: None,
                oauth: None,
            },
            http: Arc::clone(&http),
            streams: PiMessagesApi::new(http, env),
            catalog: Arc::new(Mutex::new(RadiusCatalog::new(Vec::new()))),
        };
        let debug = format!("{provider:?}");
        assert!(
            !debug.contains("rad-url-marker") && !debug.contains("rad-q"),
            "RadiusProvider Debug leaked URL credential: {debug}"
        );
    }
}
