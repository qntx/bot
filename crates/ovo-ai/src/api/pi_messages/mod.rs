// Ported from earendil-works/pi packages/ai/src/api/pi-messages.ts (MIT).
//! `pi-messages`, pi's own message protocol.
//!
//! The Radius gateway takes one POST of `{ model, context, options }` to
//! `<baseUrl>/messages` and answers with an SSE stream of serialized
//! assistant-message events.

mod stream;

use std::sync::Arc;

use serde_json::{Map, Value};

use crate::auth::env::{Env, env_value};
use crate::http::client::HttpClient;
use crate::http::headers::{
    byte_string_error, normalized_header_value, provider_headers_to_record, validate_header_name,
};
use crate::identity::{ClientIdentityTarget, OVO_PRODUCT, OVO_VERSION, get_identity_headers};
use crate::options::{CacheRetention, SimpleStreamOptions, StreamOptions};
use crate::transcript::TranscriptContext;
use crate::types::model::{Model, ThinkingLevel};

/// `PiMessagesOptions`: `StreamOptions` plus the pi-messages request
/// controls. Unlike other adapters, `streamSimple` forwards these values
/// directly without `buildBaseOptions`.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct PiMessagesOptions {
    /// Shared stream options.
    pub base: StreamOptions,
    /// `reasoning`, forwarded without clamping or mapping.
    pub reasoning: Option<ThinkingLevel>,
    /// `toolChoice`, forwarded as JSON.
    pub tool_choice: Option<Value>,
    /// Ask the backend for debug metadata (`?debug=1`).
    pub debug: bool,
}

impl PiMessagesOptions {
    /// `streamSimple`: copy the supplied base options, reasoning and tool
    /// choice directly. `debug` is not part of the shared simple-options
    /// type, so the simple entrypoint uses its default (`false`).
    #[must_use]
    pub fn from_simple(options: &SimpleStreamOptions) -> Self {
        Self {
            base: options.base.clone(),
            reasoning: options.reasoning,
            tool_choice: options.tool_choice.map(|choice| {
                Value::from(match choice {
                    crate::types::tool::ToolChoice::Auto => "auto",
                    crate::types::tool::ToolChoice::None => "none",
                })
            }),
            debug: false,
        }
    }
}

/// One prepared pi-messages POST.
pub struct PiMessagesRequest {
    /// The full streaming URL.
    pub url: String,
    /// Request headers after pi's merge and fetch normalization.
    pub headers: Map<String, Value>,
    /// The exact wire body bytes.
    pub body: Vec<u8>,
}

impl std::fmt::Debug for PiMessagesRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PiMessagesRequest")
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("body_len", &self.body.len())
            .finish_non_exhaustive()
    }
}

/// Radius/pi-messages request preparation and streaming. Register it on a
/// custom provider through [`crate::provider::ApiDispatch::Single`].
///
/// The adapter sends one POST; request headers are serialized as fetch
/// `ByteString`s — one byte per UTF-16 code unit, with units above 255
/// rejected during preparation — so non-ASCII values are not UTF-8 on the
/// wire. HTTP errors prefer the provider's original `error.message` and
/// `error.code`.
/// Server-controlled failure text and diagnostics are redacted for
/// credential-bearing request-header values before they become terminal output.
/// Nested JSON spellings that decode to a credential, and text still changing
/// after eight JSON-unescape levels even without credential headers, are
/// withheld as `<redacted>`. Incomplete error bodies are transport failures and
/// request-preparation `Debug` output redacts credential values too. Error
/// response bodies are capped at 64 KiB; overflow reports
/// `response body exceeded 65536 bytes`. The SSE stream validates content
/// indexes and uses final tool calls rather than argument fragments. The first
/// terminal record must fit within 16 MiB of response body bytes, including
/// framing and heartbeats.
#[derive(Clone)]
pub struct PiMessagesApi {
    http: Arc<HttpClient>,
    env: Arc<dyn Env>,
}

impl std::fmt::Debug for PiMessagesApi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PiMessagesApi")
            .field("http", &self.http)
            .field("env", &self.env)
            .finish()
    }
}

impl PiMessagesApi {
    /// An adapter sending requests through the shared `http` pool. `env`
    /// is the host-injected ambient environment used after request-scoped
    /// `StreamOptions.env`.
    #[must_use]
    pub fn new(http: Arc<HttpClient>, env: Arc<dyn Env>) -> Self {
        Self { http, env }
    }

    /// Prepare the single pi-messages request. `onPayload` is awaited at
    /// upstream's call site and a defined value replaces the whole payload.
    ///
    /// # Errors
    /// Upstream's exact missing-key and malformed-base-url error text, a
    /// header validation failure, or JSON serialization failure.
    pub async fn prepare(
        &self,
        model: &Model,
        context: &TranscriptContext,
        options: &PiMessagesOptions,
    ) -> Result<PiMessagesRequest, String> {
        let api_key = options
            .base
            .api_key
            .as_ref()
            .map(secrecy::ExposeSecret::expose_secret)
            .filter(|key| !key.is_empty())
            .ok_or_else(|| {
                format!(
                    "No API key provided for provider \"{}\"",
                    model.provider.as_str()
                )
            })?;
        let url = messages_url(&model.base_url, options.debug)?;
        let params = build_payload(model, context, options, self.env.as_ref())?;
        let initial_body = crate::json::to_vec(&params).map_err(|error| error.to_string())?;
        let body = crate::api::stream_support::on_payload_body(
            &options.base,
            &params,
            &initial_body,
            model,
            crate::api::stream_support::PayloadMerge::Replace,
            None,
        )
        .await?;
        let headers = build_headers(model, &options.base, api_key)?;
        Ok(PiMessagesRequest { url, headers, body })
    }
}

fn messages_url(base_url: &str, debug: bool) -> Result<String, String> {
    let mut url = url::Url::parse(&format!("{}/messages", base_url.trim_end_matches('/')))
        .map_err(|_| String::from("Invalid URL"))?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err(String::from(
            "pi-messages base URL must not contain credentials",
        ));
    }
    if debug {
        set_query_parameter(&mut url, "debug", "1");
    }
    Ok(url.into())
}

/// `URLSearchParams.set`: replace the first occurrence, remove later
/// duplicates and append when the key is absent.
fn set_query_parameter(url: &mut url::Url, key: &str, value: &str) {
    let mut pairs = Vec::new();
    let mut replaced = false;
    for (name, existing) in url.query_pairs() {
        if name == key {
            if !replaced {
                pairs.push((name.into_owned(), value.to_owned()));
                replaced = true;
            }
        } else {
            pairs.push((name.into_owned(), existing.into_owned()));
        }
    }
    if !replaced {
        pairs.push((key.to_owned(), value.to_owned()));
    }
    url.set_query(None);
    url.query_pairs_mut().extend_pairs(pairs);
}

/// The pre-hook payload: keys in upstream insertion order, with only
/// defined option fields present in their upstream order.
fn build_payload(
    model: &Model,
    context: &TranscriptContext,
    options: &PiMessagesOptions,
    ambient_env: &dyn Env,
) -> Result<Value, String> {
    let mut wire_options = Map::new();
    if let Some(temperature) = options.base.temperature {
        wire_options.insert("temperature".into(), Value::from(temperature));
    }
    if let Some(max_tokens) = options.base.max_tokens {
        wire_options.insert("maxTokens".into(), Value::from(max_tokens));
    }
    if let Some(reasoning) = options.reasoning {
        wire_options.insert("reasoning".into(), Value::from(reasoning.as_str()));
    }
    if let Some(cache_retention) = resolve_cache_retention(options, ambient_env) {
        wire_options.insert(
            "cacheRetention".into(),
            Value::from(match cache_retention {
                CacheRetention::None => "none",
                CacheRetention::Short => "short",
                CacheRetention::Long => "long",
            }),
        );
    }
    if let Some(session_id) = &options.base.session_id {
        wire_options.insert("sessionId".into(), Value::from(session_id.clone()));
    }
    if let Some(tool_choice) = &options.tool_choice {
        wire_options.insert("toolChoice".into(), tool_choice.clone());
    }

    let mut transcript = Map::new();
    let messages = serde_json::to_value(context.messages()).map_err(|error| error.to_string())?;
    transcript.insert("messages".into(), messages);

    let mut payload = Map::new();
    payload.insert("model".into(), Value::from(model.id.clone()));
    payload.insert("context".into(), Value::Object(transcript));
    payload.insert("options".into(), Value::Object(wire_options));
    Ok(Value::Object(payload))
}

/// Explicit `cacheRetention`, else the scoped or injected
/// `PI_CACHE_RETENTION=long` opt-in. Backend defaults apply when unset.
fn resolve_cache_retention(
    options: &PiMessagesOptions,
    ambient_env: &dyn Env,
) -> Option<CacheRetention> {
    options.base.cache_retention.or_else(|| {
        let value = env_value("PI_CACHE_RETENTION", options.base.env.as_ref(), ambient_env)?;
        (value == "long").then_some(CacheRetention::Long)
    })
}

/// pi's `providerHeadersToRecord` merge: identity first, then the protocol
/// defaults, then request overrides with `null` deletion. Fetch lowercases
/// names, trims edge HTTP whitespace and validates the surviving pairs.
fn build_headers(
    model: &Model,
    base: &StreamOptions,
    api_key: &str,
) -> Result<Map<String, Value>, String> {
    let target = ClientIdentityTarget {
        provider: model.provider.as_str().to_owned(),
        base_url: model.base_url.clone(),
    };
    let mut identity = Map::new();
    for (name, value) in
        get_identity_headers(&target, base.identity.as_ref(), OVO_PRODUCT, OVO_VERSION)
    {
        identity.insert(name, Value::from(value));
    }
    let mut defaults = Map::new();
    defaults.insert(
        "authorization".into(),
        Value::from(format!("Bearer {api_key}")),
    );
    defaults.insert("accept".into(), Value::from("text/event-stream"));
    defaults.insert("content-type".into(), Value::from("application/json"));

    let merged =
        provider_headers_to_record(&[Some(&identity), Some(&defaults), base.headers.as_ref()])
            .unwrap_or_default();
    let mut normalized = Vec::with_capacity(merged.len());
    for (name, value) in crate::api::stream_support::header_pairs(&merged) {
        if let Some(error) = byte_string_error(name).or_else(|| byte_string_error(value)) {
            return Err(error);
        }
        validate_header_name("append", name)?;
        let value = normalized_header_value("append", value)?;
        normalized.push((name.to_ascii_lowercase(), value));
    }
    if !normalized.iter().any(|(name, _)| name == "content-type") {
        // Fetch supplies this value for a string body when the merged
        // headers have no content type (notably after `null` deletion).
        normalized.push((
            String::from("content-type"),
            String::from("text/plain;charset=UTF-8"),
        ));
    }
    normalized.sort_by(|(left, _), (right, _)| left.cmp(right));
    let mut headers = Map::new();
    for (name, value) in normalized {
        headers.insert(name, Value::from(value));
    }
    Ok(headers)
}
