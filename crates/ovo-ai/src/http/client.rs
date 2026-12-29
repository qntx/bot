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
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::auth::redact::CredentialRedactor;
use crate::http::error_body::{display_body, format_provider_error, normalize_provider_error};
use crate::http::headers::HeaderRecord;
use crate::http::proxy::resolve_http_proxy_url_for_target;
use crate::http::retry::{RetryDecision, provider_retry_decision};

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

type ObserverFuture = std::pin::Pin<Box<dyn Future<Output = ()> + Send>>;

/// Observes every response that arrived with an error status, before the
/// retry decision consumes or drops it. The owned status and headers match
/// the metadata shape of `onResponse`.
pub type ErrorResponseObserver = Arc<dyn Fn(u16, HeaderRecord) -> ObserverFuture + Send + Sync>;

/// Pooled HTTP clients, one per proxy decision, so connections are reused
/// across requests.
#[derive(Default)]
pub struct HttpClient {
    config: HttpClientConfig,
    clients: Mutex<HashMap<(Option<url::Url>, bool), reqwest::Client>>,
}

struct Route {
    client: reqwest::Client,
    proxy: Option<url::Url>,
}

/// Adapter requests also bind the selected proxy to their stream snapshot.
pub(crate) struct PostHeaders<'a> {
    pub pairs: &'a [(&'a str, &'a str)],
    pub redactor: Option<&'a mut CredentialRedactor>,
}

/// SDK errors either expose Fetch headers or carry only the status.
#[derive(Clone, Copy)]
pub(crate) enum ErrorHeaders {
    Fetch,
    StatusOnly,
}

type ResponseHook<'a> = dyn Fn(&reqwest::Response, &CredentialRedactor, ErrorHeaders) -> Option<ObserverFuture>
    + Sync
    + 'a;

pub(crate) enum ResponsePolicy<'a> {
    Default {
        redactor: Option<&'a mut CredentialRedactor>,
        observer: Option<&'a ErrorResponseObserver>,
    },
    Stream {
        redactor: &'a mut CredentialRedactor,
        errors: ErrorHeaders,
        observe: &'a ResponseHook<'a>,
    },
}

impl ResponsePolicy<'_> {
    fn bind_credentials(&mut self, headers: &HeaderMap, proxy: Option<&url::Url>) {
        if let Self::Stream { redactor, .. } = self {
            // A server can echo the UTF-8 request bytes as a Latin-1 string
            // even when its SDK never exposes response headers.
            redactor.extend_headers(
                headers
                    .iter()
                    .filter(|(_, value)| !value.as_bytes().is_ascii())
                    .map(|(name, value)| (name.as_str(), crate::http::headers::byte_string(value))),
            );
        }
        match self {
            Self::Default {
                redactor: Some(redactor),
                ..
            }
            | Self::Stream { redactor, .. } => redactor.add_proxy(proxy),
            Self::Default { redactor: None, .. } => {}
        }
    }

    /// A status-only SDK constructs a retryable error only after `response.json()`
    /// succeeds. Fetch exposes all Content-Type values, not just the first one.
    fn parses_json(&self, response: &reqwest::Response) -> bool {
        matches!(
            self,
            Self::Stream {
                errors: ErrorHeaders::StatusOnly,
                ..
            }
        ) && crate::http::headers::fetch_value(response.headers(), "content-type")
            .is_some_and(|mime| mime.contains("application/json"))
    }

    /// Timer coercion must follow the cap check, which uses the full server delay.
    async fn backoff(&self, delay_ms: f64, token: &CancellationToken) -> Result<(), SendError> {
        let delay = if let Self::Stream {
            errors: ErrorHeaders::Fetch,
            ..
        } = self
        {
            node_timeout(delay_ms)
        } else {
            let Ok(delay) = Duration::try_from_secs_f64(delay_ms.max(0.0) / 1000.0) else {
                return Ok(());
            };
            delay
        };
        tokio::select! {
            () = tokio::time::sleep(delay) => Ok(()),
            () = token.cancelled() => Err(SendError::Aborted),
        }
    }

    /// Observe the original response, never reusing a display projection for retry.
    async fn received(
        &self,
        response: &reqwest::Response,
        token: &CancellationToken,
    ) -> Result<Option<HeaderRecord>, SendError> {
        if let Self::Stream {
            redactor,
            observe,
            errors,
        } = self
            && let Some(callback) = observe(response, redactor, *errors)
        {
            // A ready hook may cancel synchronously. Let the adapter start
            // the stream before it observes that cancellation, as pi does.
            tokio::select! {
                biased;
                () = callback => {}
                () = token.cancelled() => return Err(SendError::Aborted),
            }
        }
        let status = response.status();
        if status.is_success() {
            return Ok(None);
        }
        let hints = match self {
            Self::Stream {
                errors: ErrorHeaders::StatusOnly,
                ..
            } => HeaderRecord::default(),
            Self::Stream {
                errors: ErrorHeaders::Fetch,
                ..
            } => tokio::select! {
                biased;
                hints = HeaderRecord::fetch_retry_hints(response.headers()) => hints,
                () = token.cancelled() => return Err(SendError::Aborted),
            },
            Self::Default { .. } => header_record(response.headers()),
        };
        if let Self::Default {
            observer: Some(observer),
            ..
        } = self
        {
            observer(status.as_u16(), hints.clone()).await;
        }
        Ok(Some(hints))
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

/// A normalized provider HTTP error.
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
    pub(crate) protocol_body: Box<ProtocolBody>,
    /// Set when this response failed because its requested retry delay
    /// exceeded the cap; adapters render the plain upstream failover error.
    pub retry_delay_cap: Option<RetryDelayCap>,
}

pub(crate) enum ProtocolBody {
    Text {
        text: secrecy::SecretString,
        status_text: secrecy::SecretString,
    },
    Json(Result<secrecy::SecretString, crate::json::JsonError>),
}

impl HttpError {
    /// Bounded wire data for adapter classification only, never for display.
    pub(crate) fn protocol_body(&self) -> Option<&str> {
        match self.protocol_body.as_ref() {
            ProtocolBody::Text { text, .. } => Some(secrecy::ExposeSecret::expose_secret(text)),
            ProtocolBody::Json(_) => None,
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
#[cfg(feature = "runtime")]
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

/// What the retry loop does after a failed attempt.
enum Outcome {
    /// Give up or the cap was exceeded: normalize the response.
    Error {
        /// The rejected server-requested delay, when that caused the failure.
        retry_delay_cap: Option<RetryDelayCap>,
    },
    /// Sleep this many milliseconds, then send the next attempt.
    Wait(f64),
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

impl HttpClient {
    /// A client pool using `config` for every request.
    #[must_use]
    pub fn new(config: HttpClientConfig) -> Self {
        Self {
            config,
            clients: Mutex::new(HashMap::new()),
        }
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
        let route = self.client_for(url, true)?;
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
            headers,
            policy,
            token,
            rand,
            ResponsePolicy::Default {
                redactor: None,
                observer: None,
            },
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
            headers,
            policy,
            token,
            rand,
            ResponsePolicy::Default {
                redactor: None,
                observer: Some(observer),
            },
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
        pairs: &[(&str, &str)],
        policy: &RequestPolicy,
        token: &CancellationToken,
        rand: &(dyn Fn() -> f64 + Send + Sync),
        mut responses: ResponsePolicy<'_>,
    ) -> Result<reqwest::Response, SendError> {
        // Credentialed key requests use `redirect: manual`: a redirect must
        // never forward the key. Cloudflare AI Gateway's bearer is such a key.
        let disable_redirects = pairs.iter().any(|(name, _)| {
            name.eq_ignore_ascii_case("api-key")
                || name.eq_ignore_ascii_case("cf-aig-authorization")
        });
        let route = self.client_for(url, disable_redirects)?;
        let headers = request_headers(pairs)?;
        responses.bind_credentials(&headers, route.proxy.as_ref());
        let mut retries_remaining = policy.max_retries;
        let mut attempt = 0u32;
        loop {
            let sent = send_once(
                &route.client,
                url,
                body,
                headers.clone(),
                Some(policy.timeout),
                token,
            )
            .await;
            let failure = match &sent {
                Ok(response) => responses
                    .received(response, token)
                    .await?
                    .map(|hints| (Some(u32::from(response.status().as_u16())), hints)),
                Err(SendError::Timeout { .. } | SendError::Connect(_)) => {
                    Some((None, HeaderRecord::default()))
                }
                Err(_) => None,
            };
            let Some((status, response_headers)) = failure else {
                return sent;
            };
            let outcome = decide(
                status,
                &response_headers,
                attempt,
                retries_remaining,
                policy,
                rand,
            );
            let delay_ms = match (sent, outcome) {
                (Err(error), Outcome::Error { .. }) => return Err(error),
                (Err(_), Outcome::Wait(delay_ms)) => delay_ms,
                (Ok(response), outcome) => {
                    self.response_delay(
                        response,
                        &headers,
                        route.proxy.as_ref(),
                        token,
                        outcome,
                        &responses,
                    )
                    .await?
                }
            };
            retries_remaining = retries_remaining.saturating_sub(1);
            responses.backoff(delay_ms, token).await?;
            attempt += 1;
        }
    }

    /// The pooled client for `url`'s proxy decision and redirect mode,
    /// built on first use. Setup errors must not retain sources: providers
    /// render the cause chain and it can include the proxy credentials.
    fn client_for(&self, url: &str, disable_redirects: bool) -> Result<Route, SendError> {
        let proxy = match &self.config.env {
            Some(env) => resolve_http_proxy_url_for_target(url, env)
                .map_err(|_| SendError::ProxyResolution)?,
            None => None,
        };
        let key = (proxy.clone(), disable_redirects);
        let mut clients = self.clients.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(client) = clients.get(&key) {
            return Ok(Route {
                client: client.clone(),
                proxy,
            });
        }
        let mut builder = reqwest::Client::builder().http1_only();
        if disable_redirects {
            builder = builder.redirect(reqwest::redirect::Policy::none());
        }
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

/// The provider retry decision for one failed attempt.
fn decide(
    status: Option<u32>,
    headers: &HeaderRecord,
    attempt: u32,
    retries_remaining: u32,
    policy: &RequestPolicy,
    rand: &(dyn Fn() -> f64 + Send + Sync),
) -> Outcome {
    match provider_retry_decision(
        status,
        headers,
        attempt,
        retries_remaining,
        &[],
        policy.max_retry_delay_ms,
        now_ms(),
        rand,
    ) {
        RetryDecision::Retry { delay_ms } => Outcome::Wait(delay_ms),
        RetryDecision::GiveUp => Outcome::Error {
            retry_delay_cap: None,
        },
        RetryDecision::FailOverCap {
            requested_ms,
            max_ms,
        } => Outcome::Error {
            retry_delay_cap: Some(RetryDelayCap {
                requested_ms,
                max_ms,
            }),
        },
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
        outcome = send => outcome,
        () = token.cancelled() => return Err(SendError::Aborted),
    };
    match outcome {
        Ok(Ok(response)) => Ok(response),
        Err(_elapsed) => Err(SendError::Timeout { source: None }),
        Ok(Err(error)) if error.is_timeout() => Err(SendError::Timeout {
            source: Some(error),
        }),
        Ok(Err(error)) if error.is_connect() => Err(SendError::Connect(error)),
        Ok(Err(error)) => Err(SendError::Request(error)),
    }
}

/// Node's `setTimeout` range coercion: non-numbers, values below 1 ms and
/// values outside the signed 32-bit range become a 1 ms timer. pi's `sleep`
/// inherits that behavior from the pinned runtime.
pub(crate) fn node_timeout(delay_ms: f64) -> Duration {
    const NODE_MAX_TIMEOUT_MS: f64 = 2_147_483_647.0;
    let delay_ms = if (1.0..=NODE_MAX_TIMEOUT_MS).contains(&delay_ms) {
        delay_ms
    } else {
        1.0
    };
    Duration::from_secs_f64(delay_ms / 1000.0)
}

/// The same case-insensitive last writes govern every attempt and its error.
fn request_headers(headers: &[(&str, impl AsRef<[u8]>)]) -> Result<HeaderMap, SendError> {
    let mut map = HeaderMap::new();
    for (name, value) in headers {
        let header_name =
            HeaderName::from_bytes(name.as_bytes()).map_err(|_| SendError::InvalidHeaderName)?;
        let header_value =
            HeaderValue::from_bytes(value.as_ref()).map_err(|_| SendError::InvalidHeaderValue)?;
        map.insert(header_name, header_value);
    }
    if !map.contains_key(CONTENT_TYPE) {
        map.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    }
    Ok(map)
}

fn header_record(headers: &HeaderMap) -> HeaderRecord {
    let map: Map<String, Value> = headers
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|v| (name.as_str().to_owned(), Value::from(v)))
        })
        .collect();
    HeaderRecord::from_record(&map)
}

#[cfg(test)]
mod retry_dates;

#[expect(
    clippy::cast_precision_loss,
    reason = "milliseconds since the epoch stay below 2^53"
)]
pub(crate) fn now_ms() -> f64 {
    #[cfg(test)]
    if let Some(now) = retry_dates::NOW_MS.get() {
        return *now;
    }
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or_default(|elapsed| elapsed.as_millis() as f64)
}

/// An HTTP error body must reach EOF within 65,536 bytes.
///
/// A read failure is a transport error. At byte 65,537 the entire body is
/// replaced with `response body exceeded 65536 bytes`. A stalled EOF probe
/// yields `<truncated>` when the diagnostic deadline precedes the idle timeout.
pub const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Fetch's HTTP/1 status text preserves one Unicode character per byte.
pub(crate) fn response_status_text(response: &reqwest::Response) -> String {
    response
        .extensions()
        .get::<hyper::ext::ReasonPhrase>()
        .map(|phrase| phrase.as_bytes().iter().copied().map(char::from).collect())
        .or_else(|| response.status().canonical_reason().map(str::to_owned))
        .unwrap_or_default()
}

/// Pinned Node strips one BOM in Fetch and one in its UTF-8 decoder.
pub(crate) fn fetch_text(body: &str) -> &str {
    body.strip_prefix("\u{feff}\u{feff}")
        .or_else(|| body.strip_prefix('\u{feff}'))
        .unwrap_or(body)
}

/// Only EOF confirms that a diagnostic contains no cut credential.
pub(crate) enum ErrorBody {
    Complete(String),
    Overflow,
    Unconfirmed,
    Interrupted,
}

impl ErrorBody {
    fn diagnostic(self, response: &mut reqwest::Response) -> String {
        let notice = match self {
            Self::Complete(body) => return body,
            Self::Overflow => "response body exceeded 65536 bytes",
            Self::Unconfirmed => "<truncated>",
            Self::Interrupted => "<redacted>",
        };
        // Local notices are plain text even when the withheld response was JSON.
        response.headers_mut().remove(CONTENT_TYPE);
        notice.into()
    }
}

/// When the one-second completion budget starts for an error response.
pub(crate) enum EofProbe {
    /// Rely on the transport's own read deadline.
    Transport,
    /// Only wait for EOF at the byte cap.
    Diagnostic,
    /// A retry must not wait indefinitely for even the first body byte.
    Provisional,
}

pub(crate) async fn whole_error_body(
    response: &mut reqwest::Response,
    token: &CancellationToken,
    probe: EofProbe,
) -> Result<ErrorBody, SendError> {
    let mut out = Vec::new();
    // The first enabled poll starts one budget; later chunks cannot reset it.
    let mut deadline = std::pin::pin!(async { tokio::time::sleep(Duration::from_secs(1)).await });
    loop {
        let bounded = match probe {
            EofProbe::Transport => false,
            EofProbe::Diagnostic => out.len() == MAX_ERROR_BODY_BYTES,
            EofProbe::Provisional => true,
        };
        let next = tokio::select! {
            biased;
            () = token.cancelled() => return Err(SendError::Aborted),
            next = response.chunk() => next.map_err(SendError::Request)?,
            () = &mut deadline, if bounded => return Ok(ErrorBody::Unconfirmed),
        };
        let Some(chunk) = next else {
            return Ok(ErrorBody::Complete(
                String::from_utf8_lossy(&out).into_owned(),
            ));
        };
        if chunk.len() > MAX_ERROR_BODY_BYTES - out.len() {
            return Ok(ErrorBody::Overflow);
        }
        out.extend_from_slice(&chunk);
    }
}

impl HttpClient {
    pub(crate) async fn read_error_body(
        &self,
        response: &mut reqwest::Response,
        token: &CancellationToken,
    ) -> Result<String, SendError> {
        let probe = if self.config.idle_timeout.is_some() {
            EofProbe::Transport
        } else {
            EofProbe::Diagnostic
        };
        Ok(whole_error_body(response, token, probe)
            .await?
            .diagnostic(response))
    }

    /// A disconnected stream still has a status for the SDK, but no usable text.
    async fn stream_error_body(
        &self,
        response: &mut reqwest::Response,
        token: &CancellationToken,
        outcome: &Outcome,
    ) -> Result<ErrorBody, SendError> {
        let probe = match (outcome, self.config.idle_timeout) {
            (Outcome::Wait(_), None) => EofProbe::Provisional,
            _ => EofProbe::Diagnostic,
        };
        match whole_error_body(response, token, probe).await {
            Err(SendError::Request(error)) if !error.is_timeout() => Ok(ErrorBody::Interrupted),
            other => other,
        }
    }

    /// A retryable status is provisional until the SDK has accepted the body.
    async fn response_delay(
        &self,
        mut response: reqwest::Response,
        headers: &HeaderMap,
        proxy: Option<&url::Url>,
        token: &CancellationToken,
        outcome: Outcome,
        responses: &ResponsePolicy<'_>,
    ) -> Result<f64, SendError> {
        let parse_json = responses.parses_json(&response);
        if let Outcome::Wait(delay_ms) = outcome
            && !parse_json
        {
            return Ok(delay_ms);
        }
        let status = response.status().as_u16();
        let mut parsed = None;
        let mut status_text = String::new();
        let wire = match responses {
            ResponsePolicy::Default { .. } => self.read_error_body(&mut response, token).await?,
            ResponsePolicy::Stream { errors, .. } => match self
                .stream_error_body(&mut response, token, &outcome)
                .await?
            {
                ErrorBody::Complete(mut body) => {
                    let prefix = body.len() - fetch_text(&body).len();
                    body.drain(..prefix);
                    if parse_json {
                        parsed = Some(crate::json::from_str::<Value>(&body));
                    } else if matches!(errors, ErrorHeaders::StatusOnly) {
                        status_text = response_status_text(&response);
                    }
                    body
                }
                body => body.diagnostic(&mut response),
            },
        };
        // Local notices for withheld bodies are not JSON parse failures.
        let retry_delay_cap = match outcome {
            Outcome::Wait(delay_ms) if !matches!(parsed, Some(Err(_))) => return Ok(delay_ms),
            Outcome::Wait(_) => None,
            Outcome::Error { retry_delay_cap } => retry_delay_cap,
        };
        let mut content_type = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let mut snapshot;
        let redactor = match responses {
            ResponsePolicy::Stream { redactor, .. } => &**redactor,
            ResponsePolicy::Default { .. } => {
                snapshot = CredentialRedactor::from_headers(headers.iter().map(|(name, value)| {
                    (name.as_str(), String::from_utf8_lossy(value.as_bytes()))
                }));
                snapshot.add_proxy(proxy);
                &snapshot
            }
        };
        let protocol_body = parsed.map_or_else(
            || ProtocolBody::Text {
                text: wire.clone().into(),
                status_text: status_text.into(),
            },
            |parsed| {
                ProtocolBody::Json(
                    parsed
                        .and_then(|value| crate::json::to_string(&value))
                        .map(Into::into),
                )
            },
        );
        if let Some(mime) = &mut content_type {
            redactor.redact_field(mime);
        }
        let body =
            display_body(redactor, &Value::String(wire)).unwrap_or_else(|error| error.to_string());
        let fields = serde_json::json!({"status":status,"body":body});
        let message = format_provider_error(&normalize_provider_error("", Some(&fields)), None);
        Err(SendError::Provider(HttpError {
            message,
            status: Some(status),
            body: Some(body),
            protocol_body: Box::new(protocol_body),
            content_type,
            retry_delay_cap,
        }))
    }
}
