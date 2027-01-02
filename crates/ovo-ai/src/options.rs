// Ported from earendil-works/pi packages/ai/src/api/simple-options.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/types.ts (MIT).
//! `SimpleStreamOptions`/`StreamOptions` and `buildBaseOptions`
//! (`api/simple-options.ts`).
//!
//! `onPayload` and `onProviderStreamEvent` arrive with the adapters.

use std::sync::Arc;

use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::http::headers::ProviderHeaders;
use crate::identity::ClientIdentity;
use crate::simple_options::{clamp_max_tokens_to_context, resolve_sampling_params};
use crate::transcript::TranscriptContext;
use crate::types::model::{Model, ModelThinkingLevel, ThinkingLevel};
use crate::types::tool::ToolChoice;

/// Fixed, value-free failure returned when a header or payload transform rejects a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("extension transform failed")]
pub struct TransformError;

impl crate::types::message::ErrorClassification {
    /// A local hook failed. Its diagnostic is not a provider recovery signal.
    pub const LOCAL: Self = Self {
        retryable: false,
        #[cfg(feature = "runtime")]
        overflow: crate::types::message::OverflowMatch::Never,
    };
}

/// The future a `transformHeaders` callback returns.
pub type TransformHeadersFuture =
    std::pin::Pin<Box<dyn Future<Output = Result<ProviderHeaders, TransformError>> + Send>>;
/// The future `onResponse` returns.
pub type OnResponseFuture = std::pin::Pin<Box<dyn Future<Output = ()> + Send>>;

/// `onResponse`: request-side callback invoked after each provider response.
///
/// It receives `{status, headers}` and the request model. The HTTP adapters
/// call it on every response; faux calls it on stream, fetch and cancel like
/// upstream.
pub type OnResponse = Arc<dyn Fn(&ResponseMetadata, &Model) -> OnResponseFuture + Send + Sync>;

/// The future `onPayload` returns — `Ok(None)` keeps the params.
pub type OnPayloadFuture =
    std::pin::Pin<Box<dyn Future<Output = Result<Option<Value>, TransformError>> + Send>>;

/// `onPayload`: request-side callback that may replace the request
/// params (`undefined` keeps them).
pub type OnPayload = Arc<dyn Fn(&Value, &Model) -> OnPayloadFuture + Send + Sync>;

/// `onProviderStreamEvent` — raw provider events before the adapter
/// folds them.
pub type OnProviderStreamEvent = Arc<dyn Fn(&Value, &Model) -> OnResponseFuture + Send + Sync>;

/// `{status, headers}` — the response metadata `onResponse` sees.
#[derive(Clone, Default)]
pub struct ResponseMetadata {
    /// HTTP status.
    pub status: u16,
    /// Raw response headers. Debug formatting omits them to protect echoed credentials.
    pub headers: ProviderHeaders,
}

impl std::fmt::Debug for ResponseMetadata {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResponseMetadata")
            .field("status", &self.status)
            .finish_non_exhaustive()
    }
}

/// `transformHeaders` — a Models-layer header transform.
///
/// Runs last over the merged request headers. `Arc`-wrapped so
/// options stay `Clone`; `Debug` is opaque.
pub type TransformHeaders = Arc<dyn Fn(ProviderHeaders) -> TransformHeadersFuture + Send + Sync>;

/// `ProviderEnv = Record<string, string>`.
pub type ProviderEnv = Map<String, Value>;

/// `StreamOptions` — every data field upstream carries.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct StreamOptions {
    /// `temperature`.
    pub temperature: Option<f64>,
    /// `samplingParams` — provider-specific keys merged into the body.
    pub sampling_params: Option<Map<String, Value>>,
    /// `maxTokens`.
    pub max_tokens: Option<u64>,
    /// `apiKey` — `Debug` redacts it.
    pub api_key: Option<secrecy::SecretString>,
    /// `env` — provider-scoped environment overrides.
    pub env: Option<ProviderEnv>,
    /// `headers` — `null` suppresses a default header.
    pub headers: Option<ProviderHeaders>,
    /// `identity` — `User-Agent` / attribution.
    pub identity: Option<ClientIdentity>,
    /// `timeoutMs`. For WebSocket message idleness, zero disables the timer
    /// and values above `i32::MAX` milliseconds become 1 ms, as in Node.
    pub timeout_ms: Option<u64>,
    /// `transport` — omitted tries WebSocket first like [`Transport::Auto`],
    /// but Codex sends full input instead of requesting continuation.
    pub transport: Option<Transport>,
    /// `websocketConnectTimeoutMs` — bounds the WebSocket connect/open
    /// handshake only; stream idleness uses `timeoutMs`. `Some(0)` disables
    /// the connect timer. Values above `i32::MAX` milliseconds become 1 ms.
    pub websocket_connect_timeout_ms: Option<u64>,
    /// `maxRetries` — SDK retry budget (default 2 upstream).
    pub max_retries: Option<u32>,
    /// `maxRetryDelayMs` — cap on server-requested delay (0 disables).
    pub max_retry_delay_ms: Option<f64>,
    /// `metadata` — provider-interpreted request metadata.
    pub metadata: Option<Map<String, Value>>,
    /// `cacheRetention`.
    pub cache_retention: Option<CacheRetention>,
    /// `sessionId`.
    pub session_id: Option<String>,
    /// `disableContinuation` — suppress provider-side conversation continuation.
    pub disable_continuation: Option<bool>,
    /// `signal` — upstream `AbortSignal` (request cancellation).
    pub signal: Option<CancellationToken>,
    /// `transformHeaders` (Models-layer `ModelsRequestTransforms`) —
    /// runs last over the merged request headers.
    pub transform_headers: Option<TransformHeaders>,
    /// `onResponse` — response-side callback (`stream`/fetch/cancel).
    pub on_response: Option<OnResponse>,
    /// `onPayload` — may replace the request params per attempt.
    pub on_payload: Option<OnPayload>,
    /// `onProviderStreamEvent` — raw provider events, pre-fold.
    pub on_provider_stream_event: Option<OnProviderStreamEvent>,
}

/// `resolveCacheRetention`: the option, else `PI_CACHE_RETENTION=long`,
/// else short.
#[must_use]
pub fn resolve_cache_retention(
    cache_retention: Option<CacheRetention>,
    env: Option<&ProviderEnv>,
) -> CacheRetention {
    cache_retention.unwrap_or_else(|| {
        let long = env
            .and_then(|env| env.get("PI_CACHE_RETENTION"))
            .and_then(Value::as_str)
            == Some("long");
        if long {
            CacheRetention::Long
        } else {
            CacheRetention::Short
        }
    })
}

pub use crate::types::model::CacheRetention;

/// `Transport` — the preferred transport for providers that support
/// several. Providers that do not support it ignore the option.
///
/// Runtime-only: it is never persisted in catalogs or configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Transport {
    /// Force the HTTP SSE transport.
    Sse,
    /// Force the WebSocket transport. A failure before the first mapped
    /// event still falls back to SSE, like upstream.
    Websocket,
    /// Request connection-scoped Codex continuation on matching session turns.
    WebsocketCached,
    /// Try WebSocket with continuation first, falling back to SSE on a
    /// transport failure before the first mapped event.
    #[default]
    Auto,
}

impl Transport {
    /// The wire value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sse => "sse",
            Self::Websocket => "websocket",
            Self::WebsocketCached => "websocket-cached",
            Self::Auto => "auto",
        }
    }
}

/// `SimpleStreamOptions`: `StreamOptions` plus the simple-request
/// fields.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct SimpleStreamOptions {
    /// The underlying `StreamOptions`.
    pub base: StreamOptions,
    /// `toolChoice`.
    pub tool_choice: Option<ToolChoice>,
    /// `reasoning`.
    pub reasoning: Option<ThinkingLevel>,
    /// Ask a capable provider to return a durable handle and continue the
    /// request asynchronously. No built-in network provider currently
    /// implements deferred responses; an unsupported fetch surfaces as a
    /// provider error in the stream or final message, and unsupported cancel
    /// returns a typed provider error.
    pub deferred: Option<DeferredRequest>,
    /// `thinkingBudgets`.
    pub thinking_budgets: Option<crate::simple_options::ThinkingBudgets>,
}

/// `SimpleStreamOptions.deferred` — `true`/`false` or an options object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeferredRequest {
    /// The boolean form; `false` does not request deferred dispatch.
    Enabled(bool),
    /// The object form, which requests deferred dispatch even when every
    /// field is absent.
    Options {
        /// Requested server-side lifetime window.
        window: Option<DeferredWindow>,
    },
}

/// The closed set of deferred-response lifetime windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeferredWindow {
    /// Fifteen minutes.
    Minutes15,
    /// One hour.
    Hour1,
    /// Twenty-four hours.
    Hours24,
}

/// `buildBaseOptions(model, context, options?, apiKey?)`.
///
/// Merges simple options into `StreamOptions`, resolving sampling
/// params and clamping `maxTokens` to context.
#[must_use]
pub fn build_base_options(
    model: &Model,
    context: &TranscriptContext,
    options: Option<&SimpleStreamOptions>,
    api_key: Option<&str>,
) -> StreamOptions {
    let reasoning = options
        .and_then(|o| o.reasoning)
        .map_or(ModelThinkingLevel::Off, ModelThinkingLevel::from);
    let sampling_params = resolve_sampling_params(
        model,
        reasoning,
        options.and_then(|o| o.base.sampling_params.as_ref()),
    );
    let max_tokens = clamp_max_tokens_to_context(
        model,
        context,
        options
            .and_then(|o| o.base.max_tokens)
            .unwrap_or(model.max_tokens),
    );
    let base = options.map_or_default(|o| o.base.clone());
    StreamOptions {
        api_key: api_key
            .filter(|key| !key.is_empty())
            .map(|key| secrecy::SecretString::from(key.to_owned()))
            .or(base.api_key),
        temperature: base.temperature,
        sampling_params,
        max_tokens: Some(max_tokens),
        env: base.env,
        headers: base.headers,
        identity: base.identity,
        timeout_ms: base.timeout_ms,
        transport: base.transport,
        websocket_connect_timeout_ms: base.websocket_connect_timeout_ms,
        max_retries: base.max_retries,
        max_retry_delay_ms: base.max_retry_delay_ms,
        metadata: base.metadata,
        cache_retention: base.cache_retention,
        session_id: base.session_id,
        disable_continuation: base.disable_continuation,
        signal: base.signal,
        transform_headers: base.transform_headers,
        on_response: base.on_response,
        on_payload: base.on_payload,
        on_provider_stream_event: base.on_provider_stream_event,
    }
}

/// `ProviderRequestOptions`-shaped fields shared by the deferred,
/// images, and classifier request paths.
///
/// Upstream carries the same base
/// (`apiKey`/`headers`/`env`/`identity`/`sessionId`/`signal`);
/// type aliases keep the API surface distinct without duplicating
/// the struct.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct RequestOptions {
    /// `apiKey` — explicit per-request key; `Debug` redacts it.
    pub api_key: Option<secrecy::SecretString>,
    /// `env` — provider-scoped environment overrides.
    pub env: Option<ProviderEnv>,
    /// `headers` — request header overlay (`null` suppresses).
    pub headers: Option<ProviderHeaders>,
    /// `identity` — `User-Agent` / attribution.
    pub identity: Option<ClientIdentity>,
    /// `sessionId`.
    pub session_id: Option<String>,
    /// `signal` — upstream `AbortSignal`.
    pub signal: Option<CancellationToken>,
    /// `transformHeaders` — Models-layer transform.
    pub transform_headers: Option<TransformHeaders>,
    /// `onResponse` — response-side callback (`stream`/fetch/cancel).
    pub on_response: Option<OnResponse>,
}

/// `DeferredFetchOptions` — request auth/transport fields plus the
/// provider long-poll duration.
#[derive(Clone, Debug, Default)]
pub struct DeferredFetchOptions {
    /// The shared request fields.
    pub base: RequestOptions,
    /// Maximum provider long-poll duration in milliseconds; `None` is
    /// upstream's default zero (one status check).
    pub wait: Option<u64>,
}

/// `DeferredCancelOptions`.
pub type DeferredCancelOptions = RequestOptions;
/// `ImagesOptions`.
pub type ImagesOptions = RequestOptions;
/// `ClassifierOptions`.
pub type ClassifierOptions = RequestOptions;

impl std::fmt::Debug for StreamOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamOptions")
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field(
                "headers",
                &self.headers.as_ref().map(|h| h.keys().collect::<Vec<_>>()),
            )
            .field(
                "session_id",
                &self.session_id.as_ref().map(|_| "<redacted>"),
            )
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for RequestOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestOptions")
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field(
                "headers",
                &self.headers.as_ref().map(|h| h.keys().collect::<Vec<_>>()),
            )
            .field(
                "session_id",
                &self.session_id.as_ref().map(|_| "<redacted>"),
            )
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    fn assert_same_type<T>(_: T, _: T) {}

    #[test]
    fn canonical_wire_types_are_shared() {
        assert_same_type(
            crate::types::model::CacheRetention::Short,
            crate::options::CacheRetention::Short,
        );
        assert_same_type(
            crate::types::tool::ThinkingBudgets::default(),
            crate::simple_options::ThinkingBudgets::default(),
        );
    }
}
