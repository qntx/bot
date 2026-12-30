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

pub(crate) struct PreparedPost {
    route: Route,
    headers: HeaderMap,
}

impl PreparedPost {
    pub(crate) fn proxy(&self) -> Option<&url::Url> {
        self.route.proxy.as_ref()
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
    protocol_body: Option<secrecy::SecretString>,
    pub(crate) json_content: bool,
    pub(crate) status_text: secrecy::SecretString,
    /// Set when this response failed because its requested retry delay
    /// exceeded the cap; adapters render the plain upstream failover error.
    pub retry_delay_cap: Option<RetryDelayCap>,
}

impl HttpError {
    /// Bounded wire data for adapter classification only, never for display.
    pub(crate) fn protocol_body(&self) -> Option<&str> {
        self.protocol_body
            .as_ref()
            .map(secrecy::ExposeSecret::expose_secret)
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
        let route = self.client_for(url, true)?;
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
        let (post, published) = match request {
            PostRequest::Standard(request) => {
                let post = self.prepare_post(url, request.pairs)?;
                if let Some(redactor) = request.redactor {
                    redactor.add_proxy(post.proxy());
                }
                (post, None)
            }
            PostRequest::Published {
                post,
                publication,
                status_headers,
            } => (post, Some((publication, status_headers))),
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
            if let (Ok(response), Some(observer)) = (&sent, error_observer) {
                let status = response.status().as_u16();
                match published {
                    None => observer(status, response_headers.clone()).await,
                    Some((publication, StatusHeaders::Fetch)) => {
                        observer(
                            status,
                            HeaderRecord::from_record(&publication.response(response).headers),
                        )
                        .await;
                    }
                    // SDK status errors lose their headers. A conversion failure
                    // instead observes the transport, known only after the read.
                    Some((_, StatusHeaders::Sdk)) => (),
                }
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
                    let mut response = sent?;
                    let completion = ErrorBody::read(&mut response, token).await?;
                    if let (Some((publication, StatusHeaders::Sdk)), Some(observer)) =
                        (published, error_observer)
                    {
                        let headers = if completion.sdk_status(&response) {
                            HeaderRecord::default()
                        } else {
                            HeaderRecord::from_record(&publication.response(&response).headers)
                        };
                        observer(response.status().as_u16(), headers).await;
                    }
                    let error = Self::finish_error(
                        response,
                        completion,
                        &post,
                        published.map(|(publication, _)| publication),
                        retry_delay_cap,
                    )?;
                    return Err(SendError::Provider(error));
                }
                Outcome::Wait(delay_ms) => {
                    if let (Some((_, StatusHeaders::Sdk)), Some(observer), Some(status)) =
                        (published, error_observer, status)
                    {
                        observer(status, HeaderRecord::default()).await;
                    }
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
            route: self.client_for(url, disable_redirects)?,
            headers: request_headers(pairs)?,
        })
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
            if out.len() == MAX_ERROR_BODY_BYTES {
                probe.get_or_insert_with(|| Box::pin(tokio::time::sleep(Duration::from_secs(1))));
            }
        }
    }

    fn sdk_status(&self, response: &reqwest::Response) -> bool {
        let Self::Complete(body) = self else {
            return false;
        };
        !response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|s| s.contains("application/json"))
            || crate::json::from_str::<Value>(body).is_ok()
    }

    fn into_text(self, response: &mut reqwest::Response) -> Result<String, SendError> {
        let notice = match self {
            Self::Complete(text) => return Ok(text),
            Self::Disconnected(error) => return Err(SendError::Request(error)),
            Self::Unconfirmed => "<truncated>",
            Self::Overflow => "response body exceeded 65536 bytes",
        };
        response.headers_mut().remove(CONTENT_TYPE);
        Ok(notice.into())
    }
}

impl HttpClient {
    pub(crate) async fn read_error_body(
        &self,
        response: &mut reqwest::Response,
        token: &CancellationToken,
    ) -> Result<String, SendError> {
        ErrorBody::read(response, token).await?.into_text(response)
    }

    /// Only an actual final HTTP response needs a credential snapshot for display.
    fn finish_error(
        mut response: reqwest::Response,
        completion: ErrorBody,
        post: &PreparedPost,
        publication: Option<&CredentialPublication>,
        retry_delay_cap: Option<RetryDelayCap>,
    ) -> Result<HttpError, SendError> {
        let status = response.status().as_u16();
        let status_text = crate::http::headers::response_status_text(&response).into();
        let wire = completion.into_text(&mut response)?;
        let mut content_type = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let json_content = content_type
            .as_ref()
            .is_some_and(|mime| mime.contains("application/json"));
        let body = if let Some(publication) = publication {
            content_type = content_type.map(|text| publication.text(text));
            publication.http_body(&wire)
        } else {
            let mut redactor =
                CredentialRedactor::from_headers(post.headers.iter().map(|(name, value)| {
                    (name.as_str(), String::from_utf8_lossy(value.as_bytes()))
                }));
            redactor.add_proxy(post.proxy());
            if let Some(mime) = &mut content_type {
                redactor.redact_field(mime);
            }
            display_body(&redactor, &Value::String(wire.clone()))
                .unwrap_or_else(|error| error.to_string())
        };
        let fields = serde_json::json!({"status":status,"body":body});
        let message = format_provider_error(&normalize_provider_error("", Some(&fields)), None);
        Ok(HttpError {
            message,
            status: Some(status),
            body: Some(body),
            protocol_body: Some(wire.into()),
            status_text,
            json_content,
            content_type,
            retry_delay_cap,
        })
    }
}
