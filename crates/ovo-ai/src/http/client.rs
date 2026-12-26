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

use crate::http::error_body::{format_provider_error, normalize_provider_error};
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
    strict_limit_sessions: Mutex<indexmap::IndexSet<String>>,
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
#[derive(Debug)]
pub struct HttpError {
    /// The model-facing message (`formatProviderError` output).
    pub message: String,
    /// HTTP status when a response arrived.
    pub status: Option<u16>,
    /// The raw response body, for SDK-family specific error rendering.
    pub body: Option<String>,
    /// The response's `content-type` — SDK error rendering branches on it
    /// (`@google/genai`'s `throwErrorIfNotOK`).
    pub content_type: Option<String>,
    /// Set when this response failed because its requested retry delay
    /// exceeded the cap; adapters render the plain upstream failover error.
    pub retry_delay_cap: Option<RetryDelayCap>,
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

/// Why an attempt produced no response: the retry decision treats both
/// as status-less (retryable), but the final error keeps the cause.
enum AttemptFailure {
    /// `tokio::time::timeout` elapsed (`None`) or reqwest reported a
    /// timeout (`Some`).
    Timeout(Option<reqwest::Error>),
    /// reqwest reported a connect failure.
    Connect(reqwest::Error),
}

/// One attempt's result for the retry decision: status (`None` for a
/// timeout or connect failure), headers, the response itself, and the
/// transport failure when no response arrived.
struct Attempt {
    status: Option<u32>,
    headers: HeaderRecord,
    response: Option<reqwest::Response>,
    failure: Option<AttemptFailure>,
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
            ..Self::default()
        }
    }

    pub(crate) fn exceeded_strict_limit(&self, session: Option<&str>) -> bool {
        session.is_some_and(|id| {
            self.strict_limit_sessions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains(id)
        })
    }

    pub(crate) fn mark_strict_limit(&self, session: Option<&str>) {
        let Some(id) = session else { return };
        let mut sessions = self
            .strict_limit_sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if sessions.insert(id.to_owned()) && sessions.len() > 10_000 {
            sessions.shift_remove_index(0);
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
        let sent = send_once(&client, url, body, headers, timeout, token).await?;
        match sent.response {
            Some(response) => Ok(response),
            None => Err(give_up(None, sent.failure, token, None).await),
        }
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
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the request carries upstream's full retry option set plus its observer"
    )]
    async fn post_json_inner(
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
        let mut retries_remaining = policy.max_retries;
        let mut attempt = 0u32;
        loop {
            let sent = send_once(&client, url, body, headers, policy.timeout, token).await?;
            let response = match sent.response {
                Some(response) if response.status().is_success() => return Ok(response),
                response => response,
            };
            // Successful responses returned above; every remaining response is
            // an error response upstream's retry loop observes.
            if let (Some(status), Some(observer)) = (sent.status, error_observer) {
                observer(
                    u16::try_from(status).unwrap_or(u16::MAX),
                    sent.headers.clone(),
                )
                .await;
            }
            let outcome = decide(
                sent.status,
                &sent.headers,
                attempt,
                retries_remaining,
                policy,
                rand,
            );
            match outcome {
                Outcome::Error { retry_delay_cap } => {
                    return Err(give_up(response, sent.failure, token, retry_delay_cap).await);
                }
                Outcome::Wait(delay_ms) => {
                    drop(response);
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
    headers: &[(&str, impl AsRef<[u8]> + Sync)],
    timeout: Duration,
    token: &CancellationToken,
) -> Result<Attempt, SendError> {
    let builder = request(client, url, body, headers)?;
    let send = tokio::time::timeout(timeout, builder.send());
    let outcome = tokio::select! {
        outcome = send => outcome,
        () = token.cancelled() => return Err(SendError::Aborted),
    };
    match outcome {
        Ok(Ok(response)) => Ok(Attempt {
            status: Some(u32::from(response.status().as_u16())),
            headers: header_record(response.headers()),
            response: Some(response),
            failure: None,
        }),
        Err(_elapsed) => Ok(Attempt {
            status: None,
            headers: HeaderRecord::default(),
            response: None,
            failure: Some(AttemptFailure::Timeout(None)),
        }),
        Ok(Err(error)) if error.is_timeout() => Ok(Attempt {
            status: None,
            headers: HeaderRecord::default(),
            response: None,
            failure: Some(AttemptFailure::Timeout(Some(error))),
        }),
        Ok(Err(error)) if error.is_connect() => Ok(Attempt {
            status: None,
            headers: HeaderRecord::default(),
            response: None,
            failure: Some(AttemptFailure::Connect(error)),
        }),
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

/// The POST with the caller's headers and a JSON content type unless the
/// caller set one.
fn request(
    client: &reqwest::Client,
    url: &str,
    body: &Bytes,
    headers: &[(&str, impl AsRef<[u8]>)],
) -> Result<reqwest::RequestBuilder, SendError> {
    let mut map = HeaderMap::new();
    for (name, value) in headers {
        let header_name = HeaderName::from_bytes(name.as_bytes()).map_err(|source| {
            SendError::InvalidHeaderName {
                name: (*name).to_owned(),
                source,
            }
        })?;
        let header_value = HeaderValue::from_bytes(value.as_ref()).map_err(|source| {
            SendError::InvalidHeaderValue {
                name: (*name).to_owned(),
                source,
            }
        })?;
        map.insert(header_name, header_value);
    }
    if !map.contains_key(CONTENT_TYPE) {
        map.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    }
    Ok(client.post(url).headers(map).body(body.clone()))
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

/// `MAX_ERROR_BODY_BYTES`: cap on the bytes read of an error response
/// body.
///
/// The normalized message keeps only `MAX_PROVIDER_ERROR_BODY_CHARS` =
/// 4000 chars anyway and upstream MCP caps error bodies at 8 KiB; 64 KiB
/// keeps enough for the JSON error object to parse.
pub const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Read an error body whole or not at all, a stricter rule
/// than the shared capped reader: more than `MAX_ERROR_BODY_BYTES` received
/// is over-cap and stops the read at once, a read error anywhere is a
/// transport failure with no part of the body, and Content-Length is not
/// consulted. Cancellation ends the read as aborted.
pub(crate) async fn read_error_body(
    response: &mut reqwest::Response,
    signal: &CancellationToken,
) -> Result<(String, bool), SendError> {
    let mut out: Vec<u8> = Vec::new();
    let mut received = 0usize;
    loop {
        let next = tokio::select! {
            biased;
            () = signal.cancelled() => return Err(SendError::Aborted),
            next = response.chunk() => next,
        };
        match next {
            Ok(Some(chunk)) => {
                received = received.saturating_add(chunk.len());
                if received > MAX_ERROR_BODY_BYTES {
                    return Ok((String::new(), true));
                }
                out.extend(chunk.iter().copied());
            }
            Ok(None) => return Ok((String::from_utf8_lossy(&out).into_owned(), false)),
            Err(source) => return Err(SendError::Request(source)),
        }
    }
}

/// Read at most `cap` bytes of the response body, lossy-decoded.
pub(crate) async fn read_capped_body(
    response: &mut reqwest::Response,
    cap: usize,
    token: &CancellationToken,
) -> Result<String, SendError> {
    let mut out: Vec<u8> = Vec::new();
    loop {
        if out.len() >= cap {
            break;
        }
        let next = tokio::select! {
            biased;
            () = token.cancelled() => return Err(SendError::Aborted),
            next = response.chunk() => next,
        };
        match next {
            Ok(Some(chunk)) => {
                let remaining = cap - out.len();
                out.extend(chunk.iter().copied().take(remaining));
            }
            Ok(None) | Err(_) => break,
        }
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// The typed transport error for a response-less attempt, when one was
/// recorded.
fn transport_failure(failure: Option<AttemptFailure>) -> Option<SendError> {
    match failure {
        Some(AttemptFailure::Timeout(source)) => Some(SendError::Timeout { source }),
        Some(AttemptFailure::Connect(source)) => Some(SendError::Connect(source)),
        None => None,
    }
}

/// Give up after a failed attempt: the typed transport error when no
/// response arrived, else the normalized provider error.
async fn give_up(
    response: Option<reqwest::Response>,
    failure: Option<AttemptFailure>,
    token: &CancellationToken,
    retry_delay_cap: Option<RetryDelayCap>,
) -> SendError {
    if response.is_none()
        && let Some(error) = transport_failure(failure)
    {
        return error;
    }
    let mut error = match finish_error(response, token).await {
        Ok(error) => error,
        Err(error) => return error,
    };
    error.retry_delay_cap = retry_delay_cap;
    SendError::Provider(error)
}

/// Normalize the final error response like upstream `error-body.ts`, or a
/// bare transport message when no response arrived.
async fn finish_error(
    response: Option<reqwest::Response>,
    token: &CancellationToken,
) -> Result<HttpError, SendError> {
    let Some(mut response) = response else {
        return Ok(HttpError {
            message: String::from("request failed"),
            status: None,
            body: None,
            content_type: None,
            retry_delay_cap: None,
        });
    };
    let status = response.status().as_u16();
    let content_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let body = match read_error_body(&mut response, token).await {
        Ok((body, false)) => body,
        Ok((_, true)) => format!("response body exceeded {MAX_ERROR_BODY_BYTES} bytes"),
        Err(SendError::Request(_)) => String::from("could not read response body"),
        Err(error) => return Err(error),
    };
    let fields = serde_json::json!({ "status": status, "body": body });
    let normalized = normalize_provider_error("", Some(&fields));
    Ok(HttpError {
        message: format_provider_error(&normalized, None),
        status: Some(status),
        body: Some(body),
        content_type,
        retry_delay_cap: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
