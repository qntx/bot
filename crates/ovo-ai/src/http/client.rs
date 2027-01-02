// Ported from earendil-works/pi packages/ai/src/utils/provider-retry.ts (MIT).
//! `HttpClient`: pooled `reqwest` clients (rustls with platform roots,
//! HTTP/1.1 — pi's host dispatcher sets `allowH2: false`) shared by every
//! adapter.
//!
//! `post_json` sends `ovo_ai::json` bytes, applies the provider retry
//! decisions, and aborts the in-flight request and the backoff sleep on the
//! `CancellationToken`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use secrecy::SecretString;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::auth::redact::CredentialRedactor;
use crate::http::error_body::{format_provider_error, normalize_provider_error, with_cause_detail};
use crate::http::headers::{FetchResponseHeaders, HeaderRecord, response_status_text};
use crate::http::proxy::resolve_http_proxy_url_for_target;
use crate::http::retry::{
    RetryDecision, fetch_server_delay_ms, provider_retry_decision, provider_retry_with_delay,
};
use crate::options::ResponseMetadata;
use crate::stream::publication::CredentialPublication;

/// Transport settings shared by every request.
#[derive(Clone)]
#[non_exhaustive]
pub struct HttpClientConfig {
    /// Merged `ProviderEnv` snapshot used for proxy selection.
    pub env: Option<Map<String, Value>>,
    /// `bodyTimeout`/`headersTimeout` — idle-read cap on the whole
    /// response. `Some(300 s)` matches pi's host default; `None`
    /// disables it (pi's `0`).
    pub idle_timeout: Option<Duration>,
}

impl std::fmt::Debug for HttpClientConfig {
    /// Env values can be API keys or credentialed proxy URLs; print only the
    /// variable names, mirroring `MapEnv`'s redaction.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = f.debug_struct("HttpClientConfig");
        if let Some(env) = &self.env {
            debug.field("env", &env.keys().collect::<Vec<_>>());
        } else {
            debug.field("env", &self.env);
        }
        debug.field("idle_timeout", &self.idle_timeout).finish()
    }
}

impl Default for HttpClientConfig {
    fn default() -> Self {
        Self {
            env: None,
            idle_timeout: Some(Duration::from_secs(300)),
        }
    }
}

/// Per-request policy: upstream's `timeoutMs`, `maxRetries` and
/// `maxRetryDelayMs`.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct RequestPolicy {
    /// Time allowed until the response headers arrive (SDK default 10 minutes).
    /// The streamed body is not limited by it.
    pub timeout: Duration,
    /// Retries after the first attempt (`retryProviderRequest` default 0).
    pub max_retries: u32,
    /// Cap on server-requested retry delays; `0` disables the cap.
    pub max_retry_delay_ms: Option<f64>,
}

impl Default for RequestPolicy {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(600),
            max_retries: 0,
            max_retry_delay_ms: None,
        }
    }
}

/// Observes every response that arrived with an error status, before the
/// retry decision consumes or drops it. The owned status and headers match
/// the metadata shape of `onResponse`.
pub type ErrorResponseObserver = Arc<
    dyn Fn(u16, HeaderRecord) -> std::pin::Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync,
>;

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum Redirects {
    Manual,
    Sdk,
    Fetch,
}

/// Pooled HTTP clients, one per proxy decision, so connections are reused
/// across requests.
#[derive(Default)]
pub struct HttpClient {
    config: HttpClientConfig,
    strict_limits: Mutex<StrictLimits>,
    clients: Mutex<HashMap<(Option<url::Url>, Redirects), reqwest::Client>>,
}

// Anthropic and Bedrock share the same insertion-ordered session memory.
#[derive(Default)]
struct StrictLimits {
    members: std::collections::HashSet<Arc<str>>,
    order: std::collections::VecDeque<Arc<str>>,
}

struct Route {
    client: reqwest::Client,
    proxy: Option<url::Url>,
}

/// A fetch request replayed with the same route, body and effective headers.
pub(crate) struct FetchPost {
    client: reqwest::Client,
    url: String,
    body: Bytes,
    headers: HeaderMap,
}

impl FetchPost {
    pub(crate) async fn send(
        &self,
        timeout: Option<Duration>,
        token: &CancellationToken,
    ) -> Result<reqwest::Response, SendError> {
        send_once(
            &self.client,
            &self.url,
            &self.body,
            self.headers.clone(),
            timeout,
            token,
        )
        .await
    }
}

/// Adapter requests also bind the selected proxy to their stream snapshot.
pub(crate) struct PostHeaders<'a> {
    pub pairs: &'a [(&'a str, &'a str)],
    pub redactor: Option<&'a mut CredentialRedactor>,
}

pub(crate) struct PreparedPost {
    route: Route,
    headers: HeaderMap,
    // Signing material and signatures from earlier attempts are not
    // recoverable from this attempt's final header map.
    signing: CredentialRedactor,
}

impl PreparedPost {
    /// Use the actual last-write-wins map and only the selected proxy.
    pub(crate) fn credentials(&self) -> CredentialRedactor {
        let mut matcher = self.signing.clone();
        matcher.extend_headers(
            self.headers
                .iter()
                .map(|(name, value)| (name.as_str(), String::from_utf8_lossy(value.as_bytes()))),
        );
        matcher.add_proxy(self.route.proxy.as_ref());
        matcher
    }

    #[cfg(feature = "bedrock")]
    pub(crate) async fn send_signed(
        self,
        url: &str,
        body: &Bytes,
        timeout: Duration,
        signal: &CancellationToken,
    ) -> Result<reqwest::Response, SendError> {
        send_once(
            &self.route.client,
            url,
            body,
            self.headers,
            Some(timeout),
            signal,
        )
        .await
    }
}

/// Callback invoked for provider response metadata within the scoped retry loop.
pub(crate) type ResponseCallback =
    dyn Fn(ResponseMetadata) -> std::pin::Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync;

/// Scoped provider protocol semantics for typed attempt construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProviderProtocol {
    Anthropic,
    Google,
}

/// JSON value whose `Debug` output never reveals raw wire bytes.
pub(crate) struct SecretJsonValue(Value);

impl SecretJsonValue {
    pub(crate) const fn new(value: Value) -> Self {
        Self(value)
    }

    pub(crate) fn into_inner(self) -> Value {
        self.0
    }
}

impl std::fmt::Debug for SecretJsonValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<redacted>")
    }
}

/// Raw SDK error payload carried on `ProviderAttemptOutcome::SdkError`.
pub(crate) enum ProviderSdkBody {
    AnthropicText(SecretString),
    AnthropicTransport(String),
    GoogleJson(SecretJsonValue),
    GoogleText {
        body: SecretString,
        status_text: SecretString,
    },
}

impl std::fmt::Debug for ProviderSdkBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AnthropicText(_) => f.write_str("AnthropicText(<redacted>)"),
            Self::AnthropicTransport(_) => f.write_str("AnthropicTransport(<redacted>)"),
            Self::GoogleJson(_) => f.write_str("GoogleJson(<redacted>)"),
            Self::GoogleText { .. } => f.write_str("GoogleText(<redacted>)"),
        }
    }
}

/// SDK-equivalent error constructed before the error callback or retry decision.
pub(crate) struct ProviderSdkError {
    pub(crate) status: Option<u16>,
    retry_headers: Option<FetchResponseHeaders>,
    callback_response: Option<ResponseMetadata>,
    pub(crate) body: ProviderSdkBody,
    pub(crate) retry_delay_cap: Option<RetryDelayCap>,
}

impl std::fmt::Debug for ProviderSdkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderSdkError")
            .field("status", &self.status)
            .field("retry_headers", &self.retry_headers)
            .field("has_callback_response", &self.callback_response.is_some())
            .field("body", &self.body)
            .field("retry_delay_cap", &self.retry_delay_cap)
            .finish()
    }
}

/// Classification of a non-SDK failure that must never trigger a retry.
#[derive(Debug)]
pub(crate) enum StatuslessKind {
    Parse(String),
    Transport(String),
    Unconfirmed(&'static str),
}

/// Statusless failure with optional HTTP status for transport observation only.
#[derive(Debug)]
pub(crate) struct ProviderStatuslessFailure {
    pub(crate) transport_status: Option<u16>,
    pub(crate) kind: StatuslessKind,
}

/// Single typed outcome produced per HTTP attempt for Anthropic and Google.
enum ProviderAttemptOutcome {
    Success(reqwest::Response),
    SdkError(Box<ProviderSdkError>),
    StatuslessFailure(ProviderStatuslessFailure),
    LocalBodyLimit { status: u16, notice: &'static str },
    Cancelled,
}

/// Failure while refreshing or preparing a renewable provider attempt.
pub(crate) enum RenewablePostError {
    Cancelled,
    Setup(String),
}

/// Credential lifecycle hook for adapters whose bearer token may renew across
/// retries (e.g. Anthropic workload identity federation).
pub(crate) trait RenewableProviderPost: Send + Sync {
    /// Prepare the request headers/route immediately before dispatch (after any backoff).
    fn prepare<'a>(
        &'a mut self,
        token: &'a CancellationToken,
    ) -> futures::future::BoxFuture<'a, Result<PreparedPost, RenewablePostError>>;

    /// Current accumulated credential publication for error settlement and `onResponse`.
    fn publication(&self) -> &CredentialPublication;

    /// Retire the rejected credential immediately on HTTP 401 before settlement or retry.
    fn unauthorized(&mut self);
}

/// Either a fixed prepared POST or a renewable per-attempt credential source.
pub(crate) enum ProviderAttemptPost<'a> {
    Fixed {
        post: Box<PreparedPost>,
        publication: &'a CredentialPublication,
    },
    Renewable(&'a mut dyn RenewableProviderPost),
}

/// Terminal outcome returned from `HttpClient::post_provider_json`.
pub(crate) enum ProviderPostOutcome {
    Success(reqwest::Response),
    SdkError(Box<ProviderSdkError>),
    StatuslessFailure(ProviderStatuslessFailure),
    LocalBodyLimit { status: u16, notice: &'static str },
    SetupError(String),
    Cancelled,
}

/// Inputs for one scoped provider POST with typed retry outcomes.
pub(crate) struct ProviderPostRequest<'a, 'b> {
    pub url: &'a str,
    pub body: &'a Bytes,
    pub attempt: ProviderAttemptPost<'b>,
    pub protocol: ProviderProtocol,
    pub policy: RequestPolicy,
    pub token: &'a CancellationToken,
    pub rand: &'a (dyn Fn() -> f64 + Send + Sync),
    pub on_response: Option<&'a ResponseCallback>,
}

impl ProviderPostRequest<'_, '_> {
    fn publication(&self) -> &CredentialPublication {
        match &self.attempt {
            ProviderAttemptPost::Fixed { publication, .. } => publication,
            ProviderAttemptPost::Renewable(renewable) => renewable.publication(),
        }
    }
}

/// A server-requested retry delay rejected by `maxRetryDelayMs`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RetryDelayCap {
    /// The delay the server requested.
    pub requested_ms: f64,
    /// The configured limit it exceeded.
    pub max_ms: f64,
}

/// A normalized provider HTTP error (default-policy callers).
pub struct HttpError {
    /// The model-facing message (`formatProviderError` output).
    pub message: String,
    /// HTTP status when a response arrived.
    pub status: Option<u16>,
    /// The credential-redacted response body, for display only.
    pub body: Option<String>,
    /// The credential-redacted response content type.
    pub content_type: Option<String>,
    /// Protocol selection must not depend on the redacted display text.
    pub(crate) protocol: Box<ProtocolError>,
    /// Set when this response failed because its requested retry delay
    /// exceeded the cap; adapters render the plain upstream failover error.
    pub retry_delay_cap: Option<RetryDelayCap>,
}

/// Raw protocol inputs never participate in `HttpError`'s Debug rendering.
pub(crate) enum ProtocolError {
    Text { body: SecretString },
    Notice(&'static str),
}

impl HttpError {
    /// Bounded wire data for adapter classification only, never for display.
    pub(crate) fn protocol_body(&self) -> &str {
        match self.protocol.as_ref() {
            ProtocolError::Text { body } => secrecy::ExposeSecret::expose_secret(body),
            ProtocolError::Notice(notice) => notice,
        }
    }
}

impl std::fmt::Debug for HttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpError")
            .field("status", &self.status)
            .field("message", &self.message)
            .field("retry_delay_cap", &self.retry_delay_cap)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Display for HttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for HttpError {}

/// The upstream failover message for a rejected server retry delay, using
/// the SDK error message that carried the response.
pub(crate) fn retry_delay_cap_error_message(
    error: &HttpError,
    provider_error_message: &str,
) -> Option<String> {
    let cap = error.retry_delay_cap?;
    Some(crate::http::retry::retry_delay_cap_message(
        cap.requested_ms,
        cap.max_ms,
        provider_error_message,
    ))
}

/// The error `post_json` surfaces.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SendError {
    /// Normalized provider error (status and body rendered).
    #[error("{0}")]
    Provider(HttpError),
    /// No response headers within the request timeout — the openai SDK's
    /// `APIConnectionTimeoutError` text, which the retry classifier
    /// matches.
    #[error("Request timed out.")]
    Timeout {
        /// The reqwest timeout, when it was the transport's.
        #[source]
        source: Option<reqwest::Error>,
    },
    /// The connection could not be established — the openai SDK's
    /// `APIConnectionError` text.
    #[error("Connection error.")]
    Connect(#[source] reqwest::Error),
    /// A reqwest failure that is neither a timeout nor a connect failure.
    #[error("HTTP request failed")]
    Request(#[source] reqwest::Error),
    /// Invalid request header name. Neither part of a rejected header is public.
    #[error("invalid request header name")]
    InvalidHeaderName,
    /// Invalid request header value.
    #[error("invalid request header value")]
    InvalidHeaderValue,
    /// The HTTP client rejected the resolved proxy URL.
    #[error("invalid proxy URL")]
    InvalidProxy {},
    /// The selected proxy URL is malformed or uses an unsupported scheme.
    #[error("proxy resolution failed")]
    ProxyResolution,
    /// The pooled reqwest client failed to build.
    #[error("failed to build the HTTP client")]
    ClientBuild,
    /// The `CancellationToken` fired (in flight or during backoff).
    #[error("aborted")]
    Aborted,
}

impl std::fmt::Debug for HttpClient {
    /// The pooled-client map keys are proxy URLs and can carry credentials;
    /// keep the transport debug output opaque beyond the redacted config.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpClient")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// Default timeout for bounded GET requests (15 s).
pub const DEFAULT_GET_TIMEOUT: Duration = Duration::from_secs(15);

/// Default response-body ceiling for bounded GET requests (8 MiB).
pub const DEFAULT_GET_MAX_BYTES: usize = 8 * 1024 * 1024;

/// Timeout and body-size policy for [`HttpClient::get_bounded`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BoundedGetPolicy {
    /// Deadline covering both connection setup and reading the full body.
    pub timeout: Duration,
    /// Maximum allowed response body size in bytes.
    pub max_bytes: usize,
}

impl Default for BoundedGetPolicy {
    fn default() -> Self {
        Self {
            timeout: DEFAULT_GET_TIMEOUT,
            max_bytes: DEFAULT_GET_MAX_BYTES,
        }
    }
}

/// Complete response buffered by [`HttpClient::get_bounded`].
#[derive(Clone, Debug)]
pub struct BoundedResponse {
    /// HTTP status code (including non-2xx and 3xx; redirects are never followed).
    pub status: u16,
    /// Response headers (last value per name, case-insensitive lookup).
    pub headers: HeaderRecord,
    /// Complete response body bytes (at most `policy.max_bytes`).
    pub body: Bytes,
}

/// Failure returned by [`HttpClient::get_bounded`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum BoundedGetError {
    /// Request header name or value was rejected before dispatch.
    #[error("invalid request header: {0}")]
    InvalidHeader(String),
    /// The HTTP client or proxy could not be constructed for the target URL.
    #[error("failed to prepare HTTP GET request: {0}")]
    Client(String),
    /// Transport or body-read failure (credential-redacted, URL stripped).
    #[error("HTTP GET request failed: {0}")]
    Transport(String),
    /// The response body exceeded `policy.max_bytes`.
    #[error("response body exceeded {limit} bytes")]
    BodyTooLarge {
        /// Enforced ceiling in bytes.
        limit: usize,
    },
    /// The deadline elapsed before the full response body arrived.
    #[error("HTTP GET request timed out")]
    Timeout,
    /// The cancellation token fired before completion.
    #[error("aborted")]
    Aborted,
}

impl HttpClient {
    /// A client pool using `config` for every request.
    #[must_use]
    pub fn new(config: HttpClientConfig) -> Self {
        Self {
            config,
            ..Self::default()
        }
    }

    pub(crate) fn exceeded_strict_limit(&self, session: Option<&str>) -> bool {
        session.is_some_and(|id| {
            self.strict_limits
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .members
                .contains(id)
        })
    }

    pub(crate) fn mark_strict_limit(&self, session: Option<&str>) {
        let Some(id) = session else { return };
        let mut sessions = self
            .strict_limits
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let key: Arc<str> = id.into();
        if sessions.members.insert(Arc::clone(&key)) {
            sessions.order.push_back(key);
            if sessions.order.len() > 10_000
                && let Some(oldest) = sessions.order.pop_front()
            {
                sessions.members.remove(&oldest);
            }
        }
    }

    /// Execute a single GET without redirects or retries, enforcing `policy`
    /// across connection setup and full body read while racing `token`.
    ///
    /// Every HTTP status (including 3xx) is returned to the caller so
    /// credentialed callers never follow redirects.
    ///
    /// # Errors
    /// Returns [`BoundedGetError`] on invalid headers, client/proxy setup
    /// errors, transport failures, body overflow, timeout, or cancellation.
    pub async fn get_bounded(
        &self,
        url: &str,
        headers: &[(&str, &str)],
        policy: BoundedGetPolicy,
        token: &CancellationToken,
    ) -> Result<BoundedResponse, BoundedGetError> {
        if token.is_cancelled() {
            return Err(BoundedGetError::Aborted);
        }
        let route = self
            .client_for(url, Redirects::Manual)
            .map_err(|error| BoundedGetError::Client(error.to_string()))?;
        let mut redactor = CredentialRedactor::from_headers(headers.iter().copied());
        redactor.add_proxy(route.proxy.as_ref());
        let request_headers = plain_headers(headers)
            .map_err(|error| BoundedGetError::InvalidHeader(error.to_string()))?;
        let read_all = async {
            let response = route
                .client
                .get(url)
                .headers(request_headers)
                .send()
                .await
                .map_err(|error| bounded_transport_error(error, &redactor))?;
            read_bounded_response(response, policy.max_bytes, &redactor).await
        };
        let timed = tokio::time::timeout(policy.timeout, read_all);
        let outcome = tokio::select! {
            biased;
            () = token.cancelled() => return Err(BoundedGetError::Aborted),
            outcome = timed => outcome,
        };
        outcome.unwrap_or(Err(BoundedGetError::Timeout))
    }

    /// One GET without redirects or retries, for an HTTP/1.1 upgrade.
    ///
    /// Every status reaches the caller: the caller validates the 101 response
    /// and consumes the connection through `Response::upgrade`; timeouts race
    /// the caller's whole handshake instead of this send.
    pub(crate) async fn upgrade_get(
        &self,
        url: &str,
        headers: &[(&str, impl AsRef<[u8]> + Sync)],
        redactor: &mut CredentialRedactor,
        token: &CancellationToken,
    ) -> Result<reqwest::Response, SendError> {
        let route = self.client_for(url, Redirects::Manual)?;
        redactor.add_proxy(route.proxy.as_ref());
        let request_headers = plain_headers(headers)?;
        let send = route.client.get(url).headers(request_headers).send();
        let outcome = tokio::select! {
            biased;
            () = token.cancelled() => return Err(SendError::Aborted),
            outcome = send => outcome,
        };
        outcome.map_err(classify_reqwest_error)
    }

    /// Follow up to twenty same-origin redirects without inventing a Referer.
    pub(crate) fn fetch_post(
        &self,
        url: String,
        body: Bytes,
        headers: &[(&str, Vec<u8>)],
        redactor: &mut CredentialRedactor,
    ) -> Result<FetchPost, SendError> {
        let headers = request_headers(headers)?;
        let route = self.client_for(&url, Redirects::Fetch)?;
        redactor.add_proxy(route.proxy.as_ref());
        Ok(FetchPost {
            client: route.client,
            url,
            body,
            headers,
        })
    }

    /// One POST without redirects or retries. An optional deadline covers headers only.
    /// All statuses leave the body unread for the adapter's response hook.
    pub(crate) async fn send_single(
        &self,
        url: &str,
        body: &Bytes,
        headers: &[(&str, impl AsRef<[u8]> + Sync)],
        redactor: &mut CredentialRedactor,
        timeout: Option<Duration>,
        token: &CancellationToken,
    ) -> Result<reqwest::Response, SendError> {
        let route = self.client_for(url, Redirects::Manual)?;
        redactor.add_proxy(route.proxy.as_ref());
        send_once(
            &route.client,
            url,
            body,
            request_headers(headers)?,
            timeout,
            token,
        )
        .await
    }

    /// POST `body` (built with `crate::json::to_vec`) with `headers`.
    ///
    /// Retries per the provider retry policy (`retry-after(-ms)` delays,
    /// jittered backoff from `rand`, the `maxRetryDelayMs` cap,
    /// `x-should-retry` and the retryable status set) and races the
    /// in-flight request and the backoff sleep against `token`. Returns the
    /// streaming response on success.
    ///
    /// # Errors
    /// [`SendError::Provider`] for a normalized error response,
    /// [`SendError::Timeout`]/[`SendError::Connect`]/[`SendError::Request`]
    /// for a transport failure, and [`SendError::Aborted`] on cancellation.
    pub async fn post_json(
        &self,
        url: &str,
        body: &Bytes,
        headers: &[(&str, &str)],
        policy: &RequestPolicy,
        token: &CancellationToken,
        rand: &(dyn Fn() -> f64 + Send + Sync),
    ) -> Result<reqwest::Response, SendError> {
        self.post_json_inner(
            url,
            body,
            PostHeaders {
                pairs: headers,
                redactor: None,
            },
            policy,
            token,
            rand,
            None,
        )
        .await
    }

    /// [`post_json`](Self::post_json), additionally observing every error
    /// response as upstream's `onErrorResponse` does inside the retry loop.
    ///
    /// # Errors
    /// As [`post_json`](Self::post_json).
    #[expect(
        clippy::too_many_arguments,
        reason = "the request carries upstream's full retry option set plus its observer"
    )]
    pub async fn post_json_with_error_observer(
        &self,
        url: &str,
        body: &Bytes,
        headers: &[(&str, &str)],
        policy: &RequestPolicy,
        token: &CancellationToken,
        rand: &(dyn Fn() -> f64 + Send + Sync),
        observer: &ErrorResponseObserver,
    ) -> Result<reqwest::Response, SendError> {
        self.post_json_inner(
            url,
            body,
            PostHeaders {
                pairs: headers,
                redactor: None,
            },
            policy,
            token,
            rand,
            Some(observer),
        )
        .await
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the request carries upstream's full retry option set plus its observer"
    )]
    pub(crate) async fn post_json_inner(
        &self,
        url: &str,
        body: &Bytes,
        request: PostHeaders<'_>,
        policy: &RequestPolicy,
        token: &CancellationToken,
        rand: &(dyn Fn() -> f64 + Send + Sync),
        error_observer: Option<&ErrorResponseObserver>,
    ) -> Result<reqwest::Response, SendError> {
        let post = self.prepare_post(url, request.pairs)?;
        let cap = request.redactor.map_or(Cap::Probe, |redactor| {
            redactor.add_proxy(post.route.proxy.as_ref());
            self.adapter_cap()
        });
        let mut retries_remaining = policy.max_retries;
        let mut attempt = 0u32;
        loop {
            let sent = send_once(
                &post.route.client,
                url,
                body,
                post.headers.clone(),
                Some(policy.timeout),
                token,
            )
            .await;
            let (status, response_headers) = match &sent {
                Ok(response) if !response.status().is_success() => (
                    Some(response.status().as_u16()),
                    header_record(response.headers()),
                ),
                Err(SendError::Timeout { .. } | SendError::Connect(_)) => {
                    (None, HeaderRecord::default())
                }
                _ => return sent,
            };
            if let (Ok(response), Some(observer)) = (&sent, error_observer) {
                observer(response.status().as_u16(), response_headers.clone()).await;
            }
            match provider_retry_decision(
                status.map(u32::from),
                &response_headers,
                attempt,
                retries_remaining,
                &[],
                policy.max_retry_delay_ms,
                now_ms(),
                rand,
            ) {
                RetryDecision::GiveUp => {
                    let error = finish_default_error(sent?, token, &post, cap, None).await?;
                    return Err(SendError::Provider(error));
                }
                RetryDecision::FailOverCap {
                    requested_ms,
                    max_ms,
                } => {
                    let retry_delay_cap = Some(RetryDelayCap {
                        requested_ms,
                        max_ms,
                    });
                    let error =
                        finish_default_error(sent?, token, &post, cap, retry_delay_cap).await?;
                    return Err(SendError::Provider(error));
                }
                RetryDecision::Retry { delay_ms } => {
                    drop(sent);
                    retries_remaining = retries_remaining.saturating_sub(1);
                    backoff(delay_ms, token).await?;
                }
            }
            attempt += 1;
        }
    }

    /// Execute a scoped Anthropic or Google POST request using a single typed
    /// [`ProviderAttemptOutcome`] boundary: every non-2xx body settles and
    /// converts to its SDK-equivalent error before any callback or retry check.
    pub(crate) async fn post_provider_json(
        &self,
        mut request: ProviderPostRequest<'_, '_>,
    ) -> ProviderPostOutcome {
        let mut retries_remaining = request.policy.max_retries;
        let mut attempt = 0u32;
        loop {
            let error = match self.attempt_provider_once(&mut request).await {
                Err(RenewablePostError::Cancelled) | Ok(ProviderAttemptOutcome::Cancelled) => {
                    return ProviderPostOutcome::Cancelled;
                }
                Err(RenewablePostError::Setup(message)) => {
                    return ProviderPostOutcome::SetupError(message);
                }
                Ok(ProviderAttemptOutcome::Success(response)) => {
                    return ProviderPostOutcome::Success(response);
                }
                Ok(ProviderAttemptOutcome::LocalBodyLimit { status, notice }) => {
                    return finish_local_body_limit(&request, status, notice).await;
                }
                Ok(ProviderAttemptOutcome::StatuslessFailure(failure)) => {
                    return finish_statusless_failure(&request, failure).await;
                }
                Ok(ProviderAttemptOutcome::SdkError(error)) => error,
            };
            let delay_ms =
                match settle_sdk_attempt(error, &request, attempt, retries_remaining).await {
                    SdkAttemptStep::Retry(delay_ms) => delay_ms,
                    SdkAttemptStep::Return(outcome) => return outcome,
                };
            retries_remaining = retries_remaining.saturating_sub(1);
            attempt += 1;
            if backoff(delay_ms, request.token).await.is_err() {
                return ProviderPostOutcome::Cancelled;
            }
        }
    }

    async fn attempt_provider_once(
        &self,
        request: &mut ProviderPostRequest<'_, '_>,
    ) -> Result<ProviderAttemptOutcome, RenewablePostError> {
        let (client, headers) = match &mut request.attempt {
            ProviderAttemptPost::Fixed { post, .. } => {
                (post.route.client.clone(), post.headers.clone())
            }
            ProviderAttemptPost::Renewable(renewable) => {
                let post = renewable.prepare(request.token).await?;
                (post.route.client, post.headers)
            }
        };
        let sent = send_once(
            &client,
            request.url,
            request.body,
            headers,
            Some(request.policy.timeout),
            request.token,
        )
        .await;
        if let Ok(response) = &sent
            && response.status().as_u16() == 401
            && let ProviderAttemptPost::Renewable(renewable) = &mut request.attempt
        {
            renewable.unauthorized();
        }
        Ok(match sent {
            Ok(response) if response.status().is_success() => {
                ProviderAttemptOutcome::Success(response)
            }
            Ok(response) => settle_provider_error_response(response, request).await,
            Err(SendError::Aborted) => ProviderAttemptOutcome::Cancelled,
            Err(SendError::Timeout { source }) => match request.protocol {
                ProviderProtocol::Anthropic => {
                    ProviderAttemptOutcome::SdkError(Box::new(ProviderSdkError {
                        status: None,
                        retry_headers: None,
                        callback_response: None,
                        body: ProviderSdkBody::AnthropicTransport(with_cause_detail(
                            &SendError::Timeout { source },
                        )),
                        retry_delay_cap: None,
                    }))
                }
                ProviderProtocol::Google => {
                    ProviderAttemptOutcome::StatuslessFailure(ProviderStatuslessFailure {
                        transport_status: None,
                        kind: StatuslessKind::Transport(String::from("Request timed out.")),
                    })
                }
            },
            Err(SendError::Connect(error) | SendError::Request(error)) => {
                let error = error.without_url();
                let source: &(dyn std::error::Error + 'static) = &error;
                match request.protocol {
                    ProviderProtocol::Anthropic => {
                        ProviderAttemptOutcome::SdkError(Box::new(ProviderSdkError {
                            status: None,
                            retry_headers: None,
                            callback_response: None,
                            body: ProviderSdkBody::AnthropicTransport(format_connection_error(
                                "Connection error.",
                                Some(source),
                            )),
                            retry_delay_cap: None,
                        }))
                    }
                    ProviderProtocol::Google => {
                        ProviderAttemptOutcome::StatuslessFailure(ProviderStatuslessFailure {
                            transport_status: None,
                            kind: StatuslessKind::Transport(format_connection_error(
                                "fetch failed",
                                Some(source),
                            )),
                        })
                    }
                }
            }
            Err(other) => ProviderAttemptOutcome::StatuslessFailure(ProviderStatuslessFailure {
                transport_status: None,
                kind: StatuslessKind::Transport(with_cause_detail(&other)),
            }),
        })
    }

    pub(crate) fn prepare_post(
        &self,
        url: &str,
        pairs: &[(&str, &str)],
    ) -> Result<PreparedPost, SendError> {
        // Credentialed key requests use `redirect: manual`: a redirect must
        // never forward the key. Cloudflare AI Gateway's bearer is such a key.
        let disable_redirects = pairs.iter().any(|(name, _)| {
            name.eq_ignore_ascii_case("api-key")
                || name.eq_ignore_ascii_case("cf-aig-authorization")
        });
        Ok(PreparedPost {
            route: self.client_for(
                url,
                if disable_redirects {
                    Redirects::Manual
                } else {
                    Redirects::Sdk
                },
            )?,
            headers: request_headers(pairs)?,
            signing: CredentialRedactor::unconfigured(),
        })
    }

    pub(crate) fn prepare_signed_post(
        &self,
        url: &str,
        pairs: &[(&str, &str)],
        signing: &CredentialRedactor,
    ) -> Result<PreparedPost, SendError> {
        Ok(PreparedPost {
            route: self.client_for(url, Redirects::Manual)?,
            headers: request_headers(pairs)?,
            signing: signing.clone(),
        })
    }

    /// Resolve the configured forward proxy for `url` from the injected
    /// environment snapshot, without consulting process or platform proxy
    /// settings.
    pub(crate) fn configured_proxy_for(&self, url: &str) -> Result<Option<url::Url>, SendError> {
        self.config.env.as_ref().map_or_else(
            || Ok(None),
            |env| {
                resolve_http_proxy_url_for_target(url, env).map_err(|_| SendError::ProxyResolution)
            },
        )
    }

    /// The pooled client for `url`'s proxy decision and redirect mode,
    /// built on first use. Setup errors must not retain sources: providers
    /// render the cause chain and it can include the proxy credentials.
    fn client_for(&self, url: &str, redirects: Redirects) -> Result<Route, SendError> {
        let proxy = self.configured_proxy_for(url)?;
        let key = (proxy.clone(), redirects);
        let mut clients = self.clients.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(client) = clients.get(&key) {
            return Ok(Route {
                client: client.clone(),
                proxy,
            });
        }
        let mut builder = reqwest::Client::builder().http1_only();
        builder = match redirects {
            Redirects::Sdk => builder,
            Redirects::Manual => builder.redirect(reqwest::redirect::Policy::none()),
            Redirects::Fetch => builder
                .redirect(reqwest::redirect::Policy::custom(|attempt| {
                    // A 307 or 308 replays the transcript even if credentials are stripped.
                    if attempt
                        .previous()
                        .first()
                        .is_some_and(|original| original.origin() == attempt.url().origin())
                    {
                        reqwest::redirect::Policy::limited(20).redirect(attempt)
                    } else {
                        attempt.stop()
                    }
                }))
                .referer(false),
        };
        if let Some(timeout) = self.config.idle_timeout {
            builder = builder.read_timeout(timeout);
        }
        if let Some(proxy) = &proxy {
            let built =
                reqwest::Proxy::all(proxy.as_str()).map_err(|_| SendError::InvalidProxy {})?;
            builder = builder.proxy(built);
        } else {
            // reqwest 0.13 otherwise installs `ProxyMatcher::system()`
            // and honors process env / platform proxy settings.
            builder = builder.no_proxy();
        }
        let client = builder.build().map_err(|_| SendError::ClientBuild)?;
        clients.insert(key, client.clone());
        drop(clients);
        Ok(Route { client, proxy })
    }
}

fn bounded_transport_error(
    error: reqwest::Error,
    redactor: &CredentialRedactor,
) -> BoundedGetError {
    let mut message = error.without_url().to_string();
    redactor.redact_field(&mut message);
    BoundedGetError::Transport(message)
}

async fn read_bounded_response(
    mut response: reqwest::Response,
    max_bytes: usize,
    redactor: &CredentialRedactor,
) -> Result<BoundedResponse, BoundedGetError> {
    let status = response.status().as_u16();
    let headers = header_record(response.headers());
    let mut body = bytes::BytesMut::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| bounded_transport_error(error, redactor))?
    {
        if body.len().saturating_add(chunk.len()) > max_bytes {
            return Err(BoundedGetError::BodyTooLarge { limit: max_bytes });
        }
        body.extend_from_slice(&chunk);
    }
    Ok(BoundedResponse {
        status,
        headers,
        body: body.freeze(),
    })
}

fn classify_reqwest_error(error: reqwest::Error) -> SendError {
    if error.is_timeout() {
        SendError::Timeout {
            source: Some(error),
        }
    } else if error.is_connect() {
        SendError::Connect(error)
    } else {
        SendError::Request(error)
    }
}

/// One send, cancelled by `token` and limited by `timeout` until the
/// headers arrive. Timeouts and connect failures report no status so the
/// retry decision treats them as retryable.
async fn send_once(
    client: &reqwest::Client,
    url: &str,
    body: &Bytes,
    headers: HeaderMap,
    timeout: Option<Duration>,
    token: &CancellationToken,
) -> Result<reqwest::Response, SendError> {
    let builder = client.post(url).headers(headers).body(body.clone());
    let send = async {
        match timeout {
            Some(limit) => tokio::time::timeout(limit, builder.send()).await,
            None => Ok(builder.send().await),
        }
    };
    let outcome = tokio::select! {
        biased;
        () = token.cancelled() => return Err(SendError::Aborted),
        outcome = send => outcome,
    };
    match outcome {
        Ok(result) => result.map_err(classify_reqwest_error),
        Err(_elapsed) => Err(SendError::Timeout { source: None }),
    }
}

/// Node truncates valid delays to whole milliseconds and uses 1 ms outside the timer range.
pub(crate) fn node_timer(delay_ms: f64) -> Duration {
    if (1.0..=2_147_483_647.0).contains(&delay_ms) {
        Duration::from_secs_f64(delay_ms.trunc() / 1000.0)
    } else {
        Duration::from_millis(1)
    }
}

/// The backoff sleep, cancelled by `token`.
pub(crate) async fn backoff(delay_ms: f64, token: &CancellationToken) -> Result<(), SendError> {
    tokio::select! {
        biased;
        () = token.cancelled() => Err(SendError::Aborted),
        () = tokio::time::sleep(node_timer(delay_ms)) => Ok(()),
    }
}

/// The same case-insensitive last writes govern every attempt and its error.
fn request_headers(headers: &[(&str, impl AsRef<[u8]>)]) -> Result<HeaderMap, SendError> {
    let mut map = plain_headers(headers)?;
    if !map.contains_key(CONTENT_TYPE) {
        map.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    }
    Ok(map)
}

/// The header map as passed, without the JSON content-type default.
fn plain_headers(headers: &[(&str, impl AsRef<[u8]>)]) -> Result<HeaderMap, SendError> {
    let mut map = HeaderMap::new();
    for (name, value) in headers {
        let header_name =
            HeaderName::from_bytes(name.as_bytes()).map_err(|_| SendError::InvalidHeaderName)?;
        let header_value =
            HeaderValue::from_bytes(value.as_ref()).map_err(|_| SendError::InvalidHeaderValue)?;
        map.insert(header_name, header_value);
    }
    Ok(map)
}

fn header_record(headers: &HeaderMap) -> HeaderRecord {
    HeaderRecord::from_pairs(headers.keys().filter_map(|name| {
        headers
            .get_all(name)
            .iter()
            .filter_map(|value| value.to_str().ok())
            .next_back()
            .map(|value| (name.as_str(), value))
    }))
}

#[expect(
    clippy::cast_precision_loss,
    reason = "milliseconds since the epoch stay below 2^53"
)]
pub(crate) fn now_ms() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or_default(|elapsed| elapsed.as_millis() as f64)
}

/// An HTTP error body must reach EOF within 65,536 bytes.
///
/// A read failure is a transport error. At byte 65,537 the entire body is
/// replaced with `response body exceeded 65536 bytes`. A one-second stall
/// at the limit yields `<truncated>` even when idle timeouts are disabled.
pub const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy)]
enum Cap {
    Probe,
    TransportTimeout,
}

/// Format a connection failure with optional deepest source cause (walking at
/// most five levels, matching `with_cause_detail`). Causeless failures return
/// `top` verbatim.
pub(crate) fn format_connection_error(
    top: &str,
    source: Option<&(dyn std::error::Error + 'static)>,
) -> String {
    let mut deepest: Option<String> = None;
    let mut current = source;
    let mut depth = 0;
    while let Some(cause) = current {
        if depth >= 5 {
            break;
        }
        deepest = Some(cause.to_string());
        current = cause.source();
        depth += 1;
    }
    let Some(detail) = deepest else {
        return top.to_owned();
    };
    let detail = detail.trim();
    if detail.is_empty() || top.contains(detail) {
        return top.to_owned();
    }
    format!("{top}: {detail}")
}

/// Strip up to two leading UTF-8 BOMs, matching Node 26.13.0 Fetch `text()`
/// and `json()` body decoding (a third leading BOM remains in the decoded text).
fn decode_fetch_utf8_text(bytes: &[u8]) -> String {
    const BOM: &[u8] = b"\xEF\xBB\xBF";
    let mut rest = bytes;
    for _ in 0..2 {
        if let Some(stripped) = rest.strip_prefix(BOM) {
            rest = stripped;
        } else {
            break;
        }
    }
    String::from_utf8_lossy(rest).into_owned()
}

/// Invoke the optional response callback raced against cancellation. Returns
/// `false` if cancelled before completion or if the callback itself cancelled
/// the token before returning (even when no retries remain).
async fn invoke_response_callback(
    on_response: Option<&ResponseCallback>,
    metadata: ResponseMetadata,
    token: &CancellationToken,
) -> bool {
    if token.is_cancelled() {
        return false;
    }
    if let Some(callback) = on_response {
        let completed = tokio::select! {
            biased;
            () = callback(metadata) => true,
            () = token.cancelled() => false,
        };
        if !completed {
            return false;
        }
    }
    !token.is_cancelled()
}

enum SdkAttemptStep {
    Retry(f64),
    Return(ProviderPostOutcome),
}

async fn finish_local_body_limit(
    request: &ProviderPostRequest<'_, '_>,
    status: u16,
    notice: &'static str,
) -> ProviderPostOutcome {
    if !notify_empty_headers(request.on_response, status, request.token).await {
        return ProviderPostOutcome::Cancelled;
    }
    ProviderPostOutcome::LocalBodyLimit { status, notice }
}

async fn finish_statusless_failure(
    request: &ProviderPostRequest<'_, '_>,
    failure: ProviderStatuslessFailure,
) -> ProviderPostOutcome {
    if let Some(status) = failure.transport_status
        && !notify_empty_headers(request.on_response, status, request.token).await
    {
        return ProviderPostOutcome::Cancelled;
    }
    ProviderPostOutcome::StatuslessFailure(failure)
}

async fn settle_sdk_attempt(
    mut error: Box<ProviderSdkError>,
    request: &ProviderPostRequest<'_, '_>,
    attempt: u32,
    retries_remaining: u32,
) -> SdkAttemptStep {
    if let Some(metadata) = error.callback_response.take()
        && !invoke_response_callback(request.on_response, metadata, request.token).await
    {
        return SdkAttemptStep::Return(ProviderPostOutcome::Cancelled);
    }
    let headers = error
        .retry_headers
        .as_ref()
        .map_or_default(FetchResponseHeaders::to_retry_record);
    let decision = provider_retry_with_delay(
        error.status.map(u32::from),
        &headers,
        attempt,
        retries_remaining,
        request.policy.max_retry_delay_ms,
        || fetch_server_delay_ms(&headers, now_ms()),
        request.rand,
    );
    match decision {
        RetryDecision::Retry { delay_ms } => SdkAttemptStep::Retry(delay_ms),
        RetryDecision::FailOverCap {
            requested_ms,
            max_ms,
        } => {
            error.retry_delay_cap = Some(RetryDelayCap {
                requested_ms,
                max_ms,
            });
            SdkAttemptStep::Return(ProviderPostOutcome::SdkError(error))
        }
        RetryDecision::GiveUp => SdkAttemptStep::Return(ProviderPostOutcome::SdkError(error)),
    }
}

async fn notify_empty_headers(
    on_response: Option<&ResponseCallback>,
    status: u16,
    token: &CancellationToken,
) -> bool {
    invoke_response_callback(
        on_response,
        ResponseMetadata {
            status,
            headers: Map::new(),
        },
        token,
    )
    .await
}

async fn settle_provider_error_response(
    mut response: reqwest::Response,
    request: &ProviderPostRequest<'_, '_>,
) -> ProviderAttemptOutcome {
    let status = response.status().as_u16();
    let completion = match ErrorBody::read(&mut response, request.token, Cap::Probe).await {
        Ok(completion) => completion,
        Err(SendError::Aborted) => return ProviderAttemptOutcome::Cancelled,
        Err(other) => {
            return ProviderAttemptOutcome::StatuslessFailure(ProviderStatuslessFailure {
                transport_status: Some(status),
                kind: StatuslessKind::Transport(with_cause_detail(&other)),
            });
        }
    };
    match completion {
        ErrorBody::Overflow => ProviderAttemptOutcome::LocalBodyLimit {
            status,
            notice: "response body exceeded 65536 bytes",
        },
        ErrorBody::Unconfirmed => {
            ProviderAttemptOutcome::StatuslessFailure(ProviderStatuslessFailure {
                transport_status: Some(status),
                kind: StatuslessKind::Unconfirmed("<truncated>"),
            })
        }
        ErrorBody::Disconnected(error) => {
            settle_disconnected_provider_error(&response, status, error, request)
        }
        ErrorBody::Complete(bytes) => {
            settle_complete_provider_error(&response, status, &bytes, request)
        }
    }
}

fn settle_disconnected_provider_error(
    response: &reqwest::Response,
    status: u16,
    error: reqwest::Error,
    request: &ProviderPostRequest<'_, '_>,
) -> ProviderAttemptOutcome {
    let message = with_cause_detail(&SendError::Request(error.without_url()));
    match request.protocol {
        ProviderProtocol::Anthropic => {
            ProviderAttemptOutcome::SdkError(Box::new(ProviderSdkError {
                status: Some(status),
                retry_headers: Some(FetchResponseHeaders::from_header_map(response.headers())),
                callback_response: Some(request.publication().response(response)),
                body: ProviderSdkBody::AnthropicText(SecretString::from(message)),
                retry_delay_cap: None,
            }))
        }
        ProviderProtocol::Google => {
            ProviderAttemptOutcome::StatuslessFailure(ProviderStatuslessFailure {
                transport_status: Some(status),
                kind: StatuslessKind::Transport(message),
            })
        }
    }
}

fn settle_complete_provider_error(
    response: &reqwest::Response,
    status: u16,
    bytes: &[u8],
    request: &ProviderPostRequest<'_, '_>,
) -> ProviderAttemptOutcome {
    let text = decode_fetch_utf8_text(bytes);
    match request.protocol {
        ProviderProtocol::Anthropic => {
            ProviderAttemptOutcome::SdkError(Box::new(ProviderSdkError {
                status: Some(status),
                retry_headers: Some(FetchResponseHeaders::from_header_map(response.headers())),
                callback_response: Some(request.publication().response(response)),
                body: ProviderSdkBody::AnthropicText(SecretString::from(text)),
                retry_delay_cap: None,
            }))
        }
        ProviderProtocol::Google => settle_google_complete_error(response, status, text),
    }
}

fn settle_google_complete_error(
    response: &reqwest::Response,
    status: u16,
    text: String,
) -> ProviderAttemptOutcome {
    let fetch_headers = FetchResponseHeaders::from_header_map(response.headers());
    let is_json = fetch_headers
        .get("content-type")
        .is_some_and(|value| value.contains("application/json"));
    if !is_json {
        return ProviderAttemptOutcome::SdkError(Box::new(ProviderSdkError {
            status: Some(status),
            retry_headers: None,
            callback_response: Some(ResponseMetadata {
                status,
                headers: Map::new(),
            }),
            body: ProviderSdkBody::GoogleText {
                body: SecretString::from(text),
                status_text: SecretString::from(response_status_text(response)),
            },
            retry_delay_cap: None,
        }));
    }
    match crate::json::from_str::<Value>(&text) {
        Ok(value) => ProviderAttemptOutcome::SdkError(Box::new(ProviderSdkError {
            status: Some(status),
            retry_headers: None,
            callback_response: Some(ResponseMetadata {
                status,
                headers: Map::new(),
            }),
            body: ProviderSdkBody::GoogleJson(SecretJsonValue::new(value)),
            retry_delay_cap: None,
        })),
        Err(error) => ProviderAttemptOutcome::StatuslessFailure(ProviderStatuslessFailure {
            transport_status: Some(status),
            kind: StatuslessKind::Parse(error.to_string()),
        }),
    }
}

/// Only confirmed EOF carries provider bytes beyond the read boundary.
enum ErrorBody {
    Complete(Vec<u8>),
    Unconfirmed,
    Disconnected(reqwest::Error),
    Overflow,
}

impl ErrorBody {
    async fn read(
        response: &mut reqwest::Response,
        token: &CancellationToken,
        cap: Cap,
    ) -> Result<Self, SendError> {
        let mut out = Vec::new();
        let mut probe = None;
        loop {
            let next = tokio::select! {
                biased;
                () = token.cancelled() => return Err(SendError::Aborted),
                () = async { if let Some(timer) = &mut probe { timer.await; } }, if probe.is_some() => return Ok(Self::Unconfirmed),
                next = response.chunk() => next,
            };
            let chunk = match next {
                Err(error) => return Ok(Self::Disconnected(error)),
                Ok(None) => return Ok(Self::Complete(out)),
                Ok(Some(chunk)) => chunk,
            };
            if chunk.len() > MAX_ERROR_BODY_BYTES - out.len() {
                return Ok(Self::Overflow);
            }
            out.extend_from_slice(&chunk);
            if out.len() == MAX_ERROR_BODY_BYTES && matches!(cap, Cap::Probe) {
                probe.get_or_insert_with(|| Box::pin(tokio::time::sleep(Duration::from_secs(1))));
            }
        }
    }

    fn into_wire(
        self,
        response: &mut reqwest::Response,
    ) -> Result<Result<String, &'static str>, SendError> {
        let notice = match self {
            Self::Complete(bytes) => {
                return Ok(Ok(String::from_utf8_lossy(&bytes).into_owned()));
            }
            Self::Disconnected(error) => return Err(SendError::Request(error)),
            Self::Unconfirmed => "<truncated>",
            Self::Overflow => "response body exceeded 65536 bytes",
        };
        response.headers_mut().remove(CONTENT_TYPE);
        Ok(Err(notice))
    }
}

impl HttpClient {
    // Single-send and OpenAI adapters wait for delayed chunk terminators
    // under their own idle timeout, unless that timeout is disabled.
    const fn adapter_cap(&self) -> Cap {
        if self.config.idle_timeout.is_some() {
            Cap::TransportTimeout
        } else {
            Cap::Probe
        }
    }

    pub(crate) async fn read_error_body(
        &self,
        response: &mut reqwest::Response,
        token: &CancellationToken,
    ) -> Result<String, SendError> {
        Ok(ErrorBody::read(response, token, self.adapter_cap())
            .await?
            .into_wire(response)?
            .unwrap_or_else(str::to_owned))
    }

    /// Read an HTTP error body and return its text only when EOF is confirmed
    /// within [`MAX_ERROR_BODY_BYTES`]. Overflow, unconfirmed stalls and
    /// disconnects return `Ok(None)` so callers never parse truncated JSON.
    pub(crate) async fn read_complete_error_body(
        &self,
        response: &mut reqwest::Response,
        token: &CancellationToken,
    ) -> Result<Option<String>, SendError> {
        match ErrorBody::read(response, token, Cap::Probe).await? {
            ErrorBody::Complete(bytes) => Ok(Some(String::from_utf8_lossy(&bytes).into_owned())),
            ErrorBody::Overflow | ErrorBody::Unconfirmed | ErrorBody::Disconnected(_) => Ok(None),
        }
    }
}

async fn finish_default_error(
    mut response: reqwest::Response,
    token: &CancellationToken,
    post: &PreparedPost,
    cap: Cap,
    retry_delay_cap: Option<RetryDelayCap>,
) -> Result<HttpError, SendError> {
    let status = response.status().as_u16();
    let wire = ErrorBody::read(&mut response, token, cap)
        .await?
        .into_wire(&mut response)?;
    let publication = CredentialPublication::new(post.credentials());
    let content_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(|text| publication.text(text.to_owned()));
    let (body, protocol) = match wire {
        Ok(text) => {
            let body = publication.http_body(&text);
            let protocol = ProtocolError::Text { body: text.into() };
            (body, protocol)
        }
        Err(notice) => (notice.to_owned(), ProtocolError::Notice(notice)),
    };
    let fields = serde_json::json!({"status": status, "body": body});
    let message = format_provider_error(&normalize_provider_error("", Some(&fields)), None);
    Ok(HttpError {
        message,
        status: Some(status),
        body: Some(body),
        protocol: Box::new(protocol),
        content_type,
        retry_delay_cap,
    })
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    /// parity: AI-API-BEDROCK
    #[test]
    fn bedrock_strict_sessions_evict_in_insertion_order() {
        let client = HttpClient::default();
        client.mark_strict_limit(None);
        assert!(!client.exceeded_strict_limit(None));
        for i in 0..10_000 {
            client.mark_strict_limit(Some(&i.to_string()));
        }
        client.mark_strict_limit(Some("0"));
        assert!(client.exceeded_strict_limit(Some("0")));
        client.mark_strict_limit(Some("10000"));
        assert!(!client.exceeded_strict_limit(Some("0")));
        assert!(client.exceeded_strict_limit(Some("1")));
        assert!(client.exceeded_strict_limit(Some("10000")));
        assert!(!HttpClient::default().exceeded_strict_limit(Some("10000")));
    }

    #[test]
    fn format_connection_error_handles_causeless_and_caused() {
        assert_eq!(
            format_connection_error("fetch failed", None),
            "fetch failed",
            "causeless Google failure stays exact"
        );
        assert_eq!(
            format_connection_error(
                "Connection error.",
                Some(&std::io::Error::other("fetch failed"))
            ),
            "Connection error.: fetch failed",
            "Anthropic wraps deepest cause"
        );
        assert_eq!(
            format_connection_error(
                "fetch failed",
                Some(&std::io::Error::other("connection reset"))
            ),
            "fetch failed: connection reset",
            "Google appends deepest cause"
        );
    }

    #[test]
    fn decode_fetch_utf8_text_strips_at_most_two_boms() {
        assert_eq!(decode_fetch_utf8_text(b"{}"), "{}", "zero BOMs");
        assert_eq!(
            decode_fetch_utf8_text("\u{FEFF}{}".as_bytes()),
            "{}",
            "one BOM stripped"
        );
        assert_eq!(
            decode_fetch_utf8_text("\u{FEFF}\u{FEFF}{}".as_bytes()),
            "{}",
            "two BOMs stripped"
        );
        assert_eq!(
            decode_fetch_utf8_text("\u{FEFF}\u{FEFF}\u{FEFF}{}".as_bytes()),
            "\u{FEFF}{}",
            "third BOM preserved"
        );
    }
}

#[cfg(test)]
mod timer_tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn backoff_uses_node_timer_minimum() {
        let signal = CancellationToken::new();
        for delay in [
            -1.0,
            0.0,
            0.5,
            1.0,
            f64::NAN,
            f64::INFINITY,
            2_147_483_648.0,
        ] {
            let start = tokio::time::Instant::now();
            let result = backoff(delay, &signal).await;
            assert!(result.is_ok(), "unexpected cancellation at {delay}");
            assert_eq!(start.elapsed(), Duration::from_millis(1), "delay {delay}");
        }
        assert_eq!(
            node_timer(2_147_483_647.0),
            Duration::from_millis(2_147_483_647),
            "inclusive upper bound"
        );
    }
}
