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
use reqwest::header::{
    CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue, InvalidHeaderName, InvalidHeaderValue,
};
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

/// Observes every response that arrived with an error status, before the
/// retry decision consumes or drops it. The owned status and headers match
/// the metadata shape of `onResponse`.
pub type ErrorResponseObserver = Arc<
    dyn Fn(u16, HeaderRecord) -> std::pin::Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync,
>;

/// Pooled HTTP clients, one per proxy decision, so connections are reused
/// across requests.
#[derive(Default)]
pub struct HttpClient {
    config: HttpClientConfig,
    clients: Mutex<HashMap<(Option<String>, bool), reqwest::Client>>,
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
    /// Raw response text for SDK-specific error rendering. It can contain
    /// echoed credentials and is excluded from `Debug`.
    pub body: Option<String>,
    /// The body's `content-type`, absent for a withheld response. SDK rendering branches on it
    /// (`@google/genai`'s `throwErrorIfNotOK`).
    pub content_type: Option<String>,
    /// Set when this response failed because its requested retry delay
    /// exceeded the cap; adapters render the plain upstream failover error.
    pub retry_delay_cap: Option<RetryDelayCap>,
}

/// The public transport exposes the local notice as body text. Internal
/// SDK consumers must keep absence distinct from identical provider bytes.
fn public_error(mut error: SendError) -> SendError {
    if let SendError::Provider(http) = &mut error
        && http.body.is_none()
    {
        http.body = Some(OVERFLOW.into());
    }
    error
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

/// Fetch exposes a noncanonical HTTP/1 reason phrase as one character per byte.
pub(crate) fn custom_status_text(response: &reqwest::Response) -> Option<String> {
    response
        .extensions()
        .get::<hyper::ext::ReasonPhrase>()
        .map(|phrase| phrase.as_bytes().iter().copied().map(char::from).collect())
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
    /// A credential violates the HTTP chat token grammar.
    #[error("{}", crate::auth::redact::InvalidCredential)]
    InvalidCredential,
    /// A caller header name is not a valid header name.
    #[error("invalid request header name {name:?}")]
    InvalidHeaderName {
        /// The offending name.
        name: String,
        /// The header parsing error.
        #[source]
        source: InvalidHeaderName,
    },
    /// A caller header value is not a valid header value.
    #[error("invalid request header value for {name}")]
    InvalidHeaderValue {
        /// The header name.
        name: String,
        /// The header parsing error.
        #[source]
        source: InvalidHeaderValue,
    },
    /// The configured proxy URL is invalid.
    #[error("invalid proxy url {url:?}")]
    InvalidProxy {
        /// The offending URL.
        url: String,
        /// The reqwest error.
        #[source]
        source: reqwest::Error,
    },
    /// Proxy resolution against the process environment failed.
    #[error("proxy resolution failed")]
    ProxyResolution(#[source] crate::http::proxy::ProxyError),
    /// The pooled reqwest client failed to build.
    #[error("failed to build the HTTP client")]
    ClientBuild(#[source] reqwest::Error),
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

    /// One POST without redirects or retries. The deadline covers headers only.
    /// All statuses leave the body unread for the adapter's response hook.
    pub(crate) async fn send_single(
        &self,
        url: &str,
        body: &Bytes,
        headers: &[(&str, impl AsRef<[u8]> + Sync)],
        timeout: Duration,
        token: &CancellationToken,
    ) -> Result<reqwest::Response, SendError> {
        let client = self.client_for(url, true)?;
        send_once(
            &client,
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
        self.post_json_inner(url, body, headers, policy, token, rand, None)
            .await
            .map_err(public_error)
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
        self.post_json_inner(url, body, headers, policy, token, rand, Some(observer))
            .await
            .map_err(public_error)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the request carries upstream's full retry option set plus its observer"
    )]
    pub(crate) async fn post_json_inner(
        &self,
        url: &str,
        body: &Bytes,
        headers: &[(&str, &str)],
        policy: &RequestPolicy,
        token: &CancellationToken,
        rand: &(dyn Fn() -> f64 + Send + Sync),
        error_observer: Option<&ErrorResponseObserver>,
    ) -> Result<reqwest::Response, SendError> {
        // Credentialed key requests use `redirect: manual`: a redirect must
        // never forward the key. Cloudflare AI Gateway's bearer is such a key.
        let disable_redirects = headers.iter().any(|(name, _)| {
            name.eq_ignore_ascii_case("api-key")
                || name.eq_ignore_ascii_case("cf-aig-authorization")
        });
        let client = self.client_for(url, disable_redirects)?;
        let headers = request_headers(headers)?;
        let mut retries_remaining = policy.max_retries;
        let mut attempt = 0u32;
        loop {
            let sent = send_once(&client, url, body, headers.clone(), policy.timeout, token).await;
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
            if let (Some(status), Some(observer)) = (status, error_observer) {
                observer(status, response_headers.clone()).await;
            }
            let outcome = decide(
                status.map(u32::from),
                &response_headers,
                attempt,
                retries_remaining,
                policy,
                rand,
            );
            match outcome {
                Outcome::Error { retry_delay_cap } => {
                    let error = finish_error(sent?, &headers, token, retry_delay_cap).await?;
                    return Err(SendError::Provider(error));
                }
                Outcome::Wait(delay_ms) => {
                    drop(sent);
                    retries_remaining = retries_remaining.saturating_sub(1);
                    backoff(delay_ms, token).await?;
                }
            }
            attempt += 1;
        }
    }

    /// The pooled client for `url`'s proxy decision and redirect mode,
    /// built on first use.
    fn client_for(&self, url: &str, disable_redirects: bool) -> Result<reqwest::Client, SendError> {
        let proxy = match &self.config.env {
            Some(env) => resolve_http_proxy_url_for_target(url, env)
                .map_err(SendError::ProxyResolution)?
                .map(|proxy| proxy.to_string()),
            None => None,
        };
        let key = (proxy.clone(), disable_redirects);
        let mut clients = self.clients.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(client) = clients.get(&key) {
            return Ok(client.clone());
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
                reqwest::Proxy::all(proxy.as_str()).map_err(|source| SendError::InvalidProxy {
                    url: proxy.clone(),
                    source,
                })?;
            builder = builder.proxy(built);
        } else {
            // reqwest 0.13 otherwise installs `ProxyMatcher::system()`
            // and honors process env / platform proxy settings.
            builder = builder.no_proxy();
        }
        let client = builder.build().map_err(SendError::ClientBuild)?;
        clients.insert(key, client.clone());
        drop(clients);
        Ok(client)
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
    timeout: Duration,
    token: &CancellationToken,
) -> Result<reqwest::Response, SendError> {
    let builder = client.post(url).headers(headers).body(body.clone());
    let send = tokio::time::timeout(timeout, builder.send());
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

/// The backoff sleep, cancelled by `token`.
async fn backoff(delay_ms: f64, token: &CancellationToken) -> Result<(), SendError> {
    let delay = delay_ms.max(0.0);
    if !delay.is_finite() {
        return Ok(());
    }
    tokio::select! {
        () = tokio::time::sleep(Duration::from_secs_f64(delay / 1000.0)) => Ok(()),
        () = token.cancelled() => Err(SendError::Aborted),
    }
}

/// The same case-insensitive last writes govern every attempt and its error.
fn request_headers(headers: &[(&str, impl AsRef<[u8]>)]) -> Result<HeaderMap, SendError> {
    let mut map = HeaderMap::new();
    for (name, value) in headers.iter().rev() {
        let header_name = HeaderName::from_bytes(name.as_bytes()).map_err(|source| {
            SendError::InvalidHeaderName {
                name: (*name).to_owned(),
                source,
            }
        })?;
        if map.contains_key(&header_name) {
            continue;
        }
        let value = value.as_ref();
        let credential = crate::auth::redact::checked_value(name, value)
            .map_err(|_| SendError::InvalidCredential)?;
        let bytes = credential.as_deref().map_or(value, str::as_bytes);
        let header_value =
            HeaderValue::from_bytes(bytes).map_err(|source| SendError::InvalidHeaderValue {
                name: (*name).to_owned(),
                source,
            })?;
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

#[expect(
    clippy::cast_precision_loss,
    reason = "milliseconds since the epoch stay below 2^53"
)]
fn now_ms() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or_default(|elapsed| elapsed.as_millis() as f64)
}

/// An HTTP error body must reach EOF within 65,536 bytes. A read failure
/// is a transport error. At byte 65,537 the entire body is withheld and
/// replaced with `response body exceeded 65536 bytes`.
pub const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

pub(crate) const OVERFLOW: &str = "response body exceeded 65536 bytes";

pub(crate) enum ErrorBody {
    Provider(String),
    Overflow,
}

impl ErrorBody {
    pub(crate) fn provider(&self) -> &str {
        match self {
            Self::Provider(raw) => raw,
            Self::Overflow => "",
        }
    }
}

/// Wait for EOF even at the limit. An incomplete prefix can expose part
/// of a credential that the redactor cannot recognize.
pub(crate) async fn read_error_body(
    response: &mut reqwest::Response,
    token: &CancellationToken,
) -> Result<ErrorBody, SendError> {
    let mut out = Vec::new();
    loop {
        let next = tokio::select! {
            biased;
            () = token.cancelled() => return Err(SendError::Aborted),
            next = response.chunk() => next.map_err(SendError::Request)?,
        };
        let Some(chunk) = next else {
            return Ok(ErrorBody::Provider(
                String::from_utf8_lossy(&out).into_owned(),
            ));
        };
        if chunk.len() > MAX_ERROR_BODY_BYTES - out.len() {
            // The local notice is plain text even when the withheld body was JSON.
            response.headers_mut().remove(CONTENT_TYPE);
            return Ok(ErrorBody::Overflow);
        }
        out.extend_from_slice(&chunk);
    }
}

/// Only an actual final HTTP response needs a credential snapshot for display.
async fn finish_error(
    mut response: reqwest::Response,
    headers: &HeaderMap,
    token: &CancellationToken,
    retry_delay_cap: Option<RetryDelayCap>,
) -> Result<HttpError, SendError> {
    let status = response.status().as_u16();
    let body = read_error_body(&mut response, token).await?;
    let content_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let redactor = CredentialRedactor::from_headers(
        headers
            .iter()
            .filter_map(|(name, value)| Some((name.as_str(), value.to_str().ok()?))),
    );
    let (body, text) = match body {
        ErrorBody::Overflow => (None, OVERFLOW.to_owned()),
        ErrorBody::Provider(raw) => {
            let text = display_body(&redactor, &raw).text();
            (Some(raw), text)
        }
    };
    let fields = serde_json::json!({"status":status,"body":text});
    let message = format_provider_error(&normalize_provider_error("", Some(&fields)), None);
    Ok(HttpError {
        message,
        status: Some(status),
        body,
        content_type,
        retry_delay_cap,
    })
}
