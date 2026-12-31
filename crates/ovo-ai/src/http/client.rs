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
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::auth::redact::CredentialRedactor;
use crate::http::error_body::{format_provider_error, normalize_provider_error};
use crate::http::headers::HeaderRecord;
use crate::http::proxy::resolve_http_proxy_url_for_target;
use crate::http::retry::{RetryDecision, provider_retry_decision};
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
    clients: Mutex<HashMap<(Option<url::Url>, Redirects), reqwest::Client>>,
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
}

impl PreparedPost {
    /// Use the actual last-write-wins map and only the selected proxy.
    pub(crate) fn credentials(&self) -> CredentialRedactor {
        let mut matcher = CredentialRedactor::from_headers(
            self.headers
                .iter()
                .map(|(name, value)| (name.as_str(), String::from_utf8_lossy(value.as_bytes()))),
        );
        matcher.add_proxy(self.route.proxy.as_ref());
        matcher
    }
}

#[derive(Clone, Copy)]
pub(crate) enum StatusHeaders {
    Fetch,
    Sdk,
}

pub(crate) enum PostRequest<'a> {
    Standard(PostHeaders<'a>),
    Published {
        post: PreparedPost,
        publication: &'a CredentialPublication,
        status_headers: StatusHeaders,
    },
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
    pub(crate) protocol: Box<ProtocolError>,
    /// Set when this response failed because its requested retry delay
    /// exceeded the cap; adapters render the plain upstream failover error.
    pub retry_delay_cap: Option<RetryDelayCap>,
}

/// Raw protocol inputs never participate in `HttpError`'s Debug rendering.
pub(crate) enum ProtocolError {
    Text {
        body: secrecy::SecretString,
        status: secrecy::SecretString,
    },
    Notice(&'static str),
    SdkJson(Result<Value, crate::json::JsonError>),
}

impl HttpError {
    /// Bounded wire data for adapter classification only, never for display.
    pub(crate) fn protocol_body(&self) -> Option<&str> {
        match self.protocol.as_ref() {
            ProtocolError::Text { body, .. } => Some(secrecy::ExposeSecret::expose_secret(body)),
            ProtocolError::Notice(notice) => Some(notice),
            ProtocolError::SdkJson(_) => None,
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
        match outcome {
            Ok(response) => Ok(response),
            Err(error) if error.is_timeout() => Err(SendError::Timeout {
                source: Some(error),
            }),
            Err(error) if error.is_connect() => Err(SendError::Connect(error)),
            Err(error) => Err(SendError::Request(error)),
        }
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
            PostRequest::Standard(PostHeaders {
                pairs: headers,
                redactor: None,
            }),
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
            PostRequest::Standard(PostHeaders {
                pairs: headers,
                redactor: None,
            }),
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
        request: PostRequest<'_>,
        policy: &RequestPolicy,
        token: &CancellationToken,
        rand: &(dyn Fn() -> f64 + Send + Sync),
        error_observer: Option<&ErrorResponseObserver>,
    ) -> Result<reqwest::Response, SendError> {
        let (post, published, cap) = match request {
            PostRequest::Standard(request) => {
                let post = self.prepare_post(url, request.pairs)?;
                let cap = request.redactor.map_or(Cap::Probe, |redactor| {
                    redactor.add_proxy(post.route.proxy.as_ref());
                    self.adapter_cap()
                });
                (post, None, cap)
            }
            PostRequest::Published {
                post,
                publication,
                status_headers,
            } => (post, Some((publication, status_headers)), Cap::Probe),
        };
        let observation = Observation {
            published,
            hook: error_observer,
            cap,
        };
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
            if let Ok(response) = &sent {
                observation.transport(response, &response_headers).await;
            }
            let outcome = decide(
                status.map(u32::from),
                &response_headers,
                attempt,
                retries_remaining,
                policy,
                rand,
            );
            if matches!(outcome, Outcome::Wait(_))
                && let Ok(response) = &sent
            {
                observation.sdk(response, true).await;
            }
            match outcome {
                Outcome::Error { retry_delay_cap } => {
                    let error = observation
                        .finish_error(sent?, token, &post, retry_delay_cap)
                        .await?;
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
        })
    }

    /// The pooled client for `url`'s proxy decision and redirect mode,
    /// built on first use. Setup errors must not retain sources: providers
    /// render the cause chain and it can include the proxy credentials.
    fn client_for(&self, url: &str, redirects: Redirects) -> Result<Route, SendError> {
        let proxy = match &self.config.env {
            Some(env) => resolve_http_proxy_url_for_target(url, env)
                .map_err(|_| SendError::ProxyResolution)?,
            None => None,
        };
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

/// Only confirmed EOF carries provider bytes beyond the read boundary.
enum ErrorBody {
    Complete(String),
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
                Ok(None) => return Ok(Self::Complete(String::from_utf8_lossy(&out).into_owned())),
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
            Self::Complete(text) => return Ok(Ok(text)),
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
}

struct Observation<'a> {
    published: Option<(&'a CredentialPublication, StatusHeaders)>,
    hook: Option<&'a ErrorResponseObserver>,
    cap: Cap,
}

impl Observation<'_> {
    async fn transport(&self, response: &reqwest::Response, headers: &HeaderRecord) {
        let Some(observer) = self.hook else { return };
        let observed = match self.published {
            None => headers.clone(),
            Some((publication, StatusHeaders::Fetch)) => {
                HeaderRecord::from_record(&publication.response(response).headers)
            }
            Some((_, StatusHeaders::Sdk)) => return,
        };
        observer(response.status().as_u16(), observed).await;
    }

    /// SDK status errors lose their headers. Conversion and local limit
    /// failures instead observe the underlying transport response.
    async fn sdk(&self, response: &reqwest::Response, converted: bool) {
        let (Some((publication, StatusHeaders::Sdk)), Some(observer)) = (self.published, self.hook)
        else {
            return;
        };
        let headers = if converted {
            HeaderRecord::default()
        } else {
            HeaderRecord::from_record(&publication.response(response).headers)
        };
        observer(response.status().as_u16(), headers).await;
    }

    async fn finish_error(
        &self,
        mut response: reqwest::Response,
        token: &CancellationToken,
        post: &PreparedPost,
        retry_delay_cap: Option<RetryDelayCap>,
    ) -> Result<HttpError, SendError> {
        let status = response.status().as_u16();
        let completion = ErrorBody::read(&mut response, token, self.cap).await?;
        let sdk = matches!(self.published, Some((_, StatusHeaders::Sdk)));
        let json = match &completion {
            ErrorBody::Complete(body)
                if sdk
                    && response
                        .headers()
                        .get(CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .is_some_and(|s| s.contains("application/json")) =>
            {
                Some(crate::json::from_str(body))
            }
            _ => None,
        };
        let complete = matches!(completion, ErrorBody::Complete(_));
        self.sdk(
            &response,
            complete && json.as_ref().is_none_or(Result::is_ok),
        )
        .await;
        let wire = completion.into_wire(&mut response)?;
        let local;
        let publication = if let Some((publication, _)) = self.published {
            publication
        } else {
            local = CredentialPublication::new(post.credentials());
            &local
        };
        let content_type = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(|text| publication.text(text.to_owned()));
        let (body, protocol) = match wire {
            Ok(text) => {
                let body = publication.http_body(&text);
                let protocol = json.map_or_else(
                    || ProtocolError::Text {
                        body: text.into(),
                        status: if sdk {
                            crate::http::headers::response_status_text(&response).into()
                        } else {
                            String::new().into()
                        },
                    },
                    ProtocolError::SdkJson,
                );
                (body, protocol)
            }
            Err(notice) => (notice.to_owned(), ProtocolError::Notice(notice)),
        };
        let fields = serde_json::json!({"status":status,"body":body});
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
