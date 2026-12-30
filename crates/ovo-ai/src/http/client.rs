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

/// Observes every response that arrived with an error status, before the
/// retry decision consumes or drops it. The owned status and headers match
/// the metadata shape of `onResponse`.
pub type ErrorResponseObserver = Arc<
    dyn Fn(u16, HeaderRecord) -> std::pin::Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync,
>;

/// How the SDK turns an unsuccessful response into a retryable status.
#[derive(Clone, Copy)]
pub(crate) enum SdkErrors {
    Fetch,
    /// No headers, and a JSON parse failure carries no SDK status.
    StatusOnly,
}

type ResponseHook<'a> = dyn Fn(&reqwest::Response, &CredentialRedactor) -> Option<futures::future::BoxFuture<'static, ()>>
    + Sync
    + 'a;

/// Default observers receive last-write headers on failures only. Adapters
/// that own both statuses project their own metadata before the body is read.
pub(crate) enum Responses<'a> {
    Errors(Option<&'a ErrorResponseObserver>),
    All {
        errors: SdkErrors,
        notify: &'a ResponseHook<'a>,
    },
}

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

/// A server-requested retry delay rejected by `maxRetryDelayMs`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RetryDelayCap {
    /// The delay the server requested.
    pub requested_ms: f64,
    /// The configured limit it exceeded.
    pub max_ms: f64,
}

/// Only status-only SDKs consume a JSON rejection before retrying. Retain
/// the result of that parse, not a second copy of the wire body.
pub(crate) enum ProtocolBody {
    Text {
        text: secrecy::SecretString,
        status_text: secrecy::SecretString,
    },
    Json(Result<secrecy::SecretString, crate::json::JsonError>),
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

impl HttpError {
    /// Bounded wire data for adapter classification only, never for display.
    pub(crate) fn protocol_body(&self) -> Option<&str> {
        match self.protocol_body.as_ref() {
            ProtocolBody::Text { text, .. } | ProtocolBody::Json(Ok(text)) => {
                Some(secrecy::ExposeSecret::expose_secret(text))
            }
            ProtocolBody::Json(Err(_)) => None,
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
            PostHeaders {
                pairs: headers,
                redactor: None,
            },
            policy,
            token,
            rand,
            Responses::Errors(None),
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
            Responses::Errors(Some(observer)),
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
        responses: Responses<'_>,
    ) -> Result<reqwest::Response, SendError> {
        // Credentialed key requests use `redirect: manual`: a redirect must
        // never forward the key. Cloudflare AI Gateway's bearer is such a key.
        let disable_redirects = request.pairs.iter().any(|(name, _)| {
            name.eq_ignore_ascii_case("api-key")
                || name.eq_ignore_ascii_case("cf-aig-authorization")
        });
        let route = self.client_for(url, disable_redirects)?;
        let headers = request_headers(request.pairs)?;
        let mut snapshot = CredentialRedactor::unconfigured();
        let redactor = request.redactor.unwrap_or(&mut snapshot);
        if !redactor.is_configured() {
            redactor.extend_headers(
                headers.iter().map(|(name, value)| {
                    (name.as_str(), String::from_utf8_lossy(value.as_bytes()))
                }),
            );
        }
        redactor.add_proxy(route.proxy.as_ref());
        if matches!(responses, Responses::All { .. }) {
            redactor.include_fetch_values();
        }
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
            let (status, response_headers) = match &sent {
                Ok(response) => (
                    Some(response.status()),
                    responses.observe(response, redactor, token).await?,
                ),
                Err(SendError::Timeout { .. } | SendError::Connect(_)) => {
                    (None, HeaderRecord::default())
                }
                _ => return sent,
            };
            if status.is_some_and(|status| status.is_success()) {
                return sent;
            }
            let outcome = decide(
                status.map(|status| u32::from(status.as_u16())),
                &response_headers,
                attempt,
                retries_remaining,
                policy,
                rand,
            );
            let delay_ms = self
                .resolve_failure(sent, outcome, &responses, redactor, token)
                .await?;
            retries_remaining = retries_remaining.saturating_sub(1);
            backoff(delay_ms, token).await?;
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

enum ErrorFormat {
    Transport,
    Fetch,
    StatusText,
    StatusJson,
}

impl Responses<'_> {
    fn error_format(&self, response: &reqwest::Response) -> ErrorFormat {
        match self {
            Self::Errors(_) => ErrorFormat::Transport,
            Self::All {
                errors: SdkErrors::Fetch,
                ..
            } => ErrorFormat::Fetch,
            Self::All {
                errors: SdkErrors::StatusOnly,
                ..
            } => {
                // Fetch exposes all Content-Type fields, not only the first.
                if crate::http::headers::fetch_value(response.headers(), "content-type")
                    .is_some_and(|mime| mime.contains("application/json"))
                {
                    ErrorFormat::StatusJson
                } else {
                    ErrorFormat::StatusText
                }
            }
        }
    }

    /// Callback headers never feed the retry classifier. In particular,
    /// joining repeated values can change the meaning of a retry hint.
    async fn observe(
        &self,
        response: &reqwest::Response,
        redactor: &CredentialRedactor,
        token: &CancellationToken,
    ) -> Result<HeaderRecord, SendError> {
        let success = response.status().is_success();
        if let Self::All { errors, notify } = self {
            if let Some(callback) = notify(response, redactor) {
                // A ready success hook may itself cancel. It still precedes
                // start; only an unfinished hook aborts at this boundary.
                tokio::select! {
                    biased;
                    () = callback => (),
                    () = token.cancelled() => return Err(SendError::Aborted),
                }
            }
            if !success && token.is_cancelled() {
                return Err(SendError::Aborted);
            }
            if matches!(errors, SdkErrors::StatusOnly) {
                return Ok(HeaderRecord::default());
            }
        }
        if success {
            return Ok(HeaderRecord::default());
        }
        let hints = header_record(response.headers());
        if let Self::Errors(Some(observer)) = self {
            observer(response.status().as_u16(), hints.clone()).await;
        }
        Ok(hints)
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
/// replaced with `response body exceeded 65536 bytes`. Diagnostic probes
/// and reads without an idle timeout withhold unconfirmed bytes after a
/// second at the cap.
pub const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Fetch's HTTP/1 status text preserves one Unicode character per byte.
pub(crate) fn response_status_text(response: &reqwest::Response) -> String {
    response
        .extensions()
        .get::<hyper::ext::ReasonPhrase>()
        .map(|phrase| crate::http::headers::byte_string(phrase.as_bytes()))
        .or_else(|| response.status().canonical_reason().map(str::to_owned))
        .unwrap_or_default()
}

/// Pinned Node strips one BOM in Fetch and one in its UTF-8 decoder.
pub(crate) fn fetch_text(body: &str) -> &str {
    body.strip_prefix("\u{feff}\u{feff}")
        .or_else(|| body.strip_prefix('\u{feff}'))
        .unwrap_or(body)
}

/// Only a confirmed body may carry provider bytes into diagnostics.
pub(crate) enum WholeBody {
    Complete(String),
    Overflow,
    Unconfirmed,
    Disconnected,
}

#[derive(Clone, Copy)]
pub(crate) enum EofProbe {
    Transport,
    Diagnostic,
    /// Without an idle timeout a provisional rejection may stall before the first byte.
    Provisional,
}

impl WholeBody {
    /// Local notices are plain text even when the withheld body was JSON.
    fn into_text(self, response: &mut reqwest::Response) -> String {
        let notice = match self {
            Self::Complete(body) => return body,
            Self::Overflow => "response body exceeded 65536 bytes",
            Self::Unconfirmed => "<truncated>",
            Self::Disconnected => "<redacted>",
        };
        response.headers_mut().remove(CONTENT_TYPE);
        notice.into()
    }
}

impl ErrorFormat {
    /// Only confirmed SDK bodies undergo Fetch decoding. The retry decision
    /// and terminal error consume the same parse; local notices are never JSON.
    fn decode(self, body: WholeBody, response: &mut reqwest::Response) -> (Value, ProtocolBody) {
        let (format, wire) = match body {
            WholeBody::Complete(wire) => (self, wire),
            notice => (Self::Transport, notice.into_text(response)),
        };
        let text = match format {
            Self::Transport => wire.as_str(),
            _ => fetch_text(&wire),
        };
        let status_text = match format {
            Self::StatusJson => {
                return match crate::json::from_str::<Value>(text) {
                    Ok(value) => {
                        let message = crate::json::to_string(&value).map(Into::into);
                        (value, ProtocolBody::Json(message))
                    }
                    Err(error) => (
                        Value::String(error.to_string()),
                        ProtocolBody::Json(Err(error)),
                    ),
                };
            }
            Self::StatusText => response_status_text(response),
            Self::Fetch | Self::Transport => String::new(),
        };
        (
            Value::from(text),
            ProtocolBody::Text {
                text: text.into(),
                status_text: status_text.into(),
            },
        )
    }
}

impl HttpClient {
    pub(crate) async fn read_error_body(
        &self,
        response: &mut reqwest::Response,
        token: &CancellationToken,
    ) -> Result<String, SendError> {
        Ok(self
            .read_whole_body(response, token, EofProbe::Transport)
            .await?
            .into_text(response))
    }

    /// Wait for EOF even at the limit. An incomplete prefix can expose part
    /// of a credential that the redactor cannot recognize.
    pub(crate) async fn read_whole_body(
        &self,
        response: &mut reqwest::Response,
        token: &CancellationToken,
        probe: EofProbe,
    ) -> Result<WholeBody, SendError> {
        let mut out = Vec::new();
        // The first enabled poll starts one budget; later chunks cannot reset it.
        let mut deadline =
            std::pin::pin!(async { tokio::time::sleep(Duration::from_secs(1)).await });
        loop {
            let bounded = match probe {
                EofProbe::Transport if self.config.idle_timeout.is_some() => false,
                EofProbe::Transport | EofProbe::Diagnostic => out.len() == MAX_ERROR_BODY_BYTES,
                EofProbe::Provisional => true,
            };
            let chunk = tokio::select! {
                biased;
                () = token.cancelled() => return Err(SendError::Aborted),
                next = response.chunk() => next.map_err(SendError::Request)?,
                () = &mut deadline, if bounded => return Ok(WholeBody::Unconfirmed),
            };
            let Some(chunk) = chunk else { break };
            if chunk.len() > MAX_ERROR_BODY_BYTES - out.len() {
                return Ok(WholeBody::Overflow);
            }
            out.extend_from_slice(&chunk);
        }
        Ok(WholeBody::Complete(
            String::from_utf8_lossy(&out).into_owned(),
        ))
    }

    /// A delay is provisional until the SDK has a status error. For JSON
    /// responses a parse failure replaces that error and ends the request.
    async fn resolve_failure(
        &self,
        sent: Result<reqwest::Response, SendError>,
        outcome: Outcome,
        responses: &Responses<'_>,
        redactor: &CredentialRedactor,
        token: &CancellationToken,
    ) -> Result<f64, SendError> {
        let mut response = match (sent, &outcome) {
            (Err(_), Outcome::Wait(delay)) => return Ok(*delay),
            (result, _) => result?,
        };
        let status = response.status().as_u16();
        let format = responses.error_format(&response);
        let probe = match (&outcome, &format) {
            (Outcome::Wait(_), ErrorFormat::StatusJson) if self.config.idle_timeout.is_none() => {
                EofProbe::Provisional
            }
            (Outcome::Wait(_), ErrorFormat::StatusJson) => EofProbe::Diagnostic,
            (Outcome::Wait(delay), _) => return Ok(*delay),
            (_, ErrorFormat::Transport) => EofProbe::Transport,
            _ => EofProbe::Diagnostic,
        };
        let completion = match self.read_whole_body(&mut response, token, probe).await {
            Ok(body) => body,
            // A disconnected SDK rejection retains its status and delay
            // classification, never the fragment preceding the cut.
            Err(SendError::Request(error))
                if !matches!(probe, EofProbe::Transport) && !error.is_timeout() =>
            {
                WholeBody::Disconnected
            }
            Err(error) => return Err(error),
        };
        let (display, protocol_body) = format.decode(completion, &mut response);
        let retry_delay_cap = match outcome {
            Outcome::Wait(delay) if !matches!(protocol_body, ProtocolBody::Json(Err(_))) => {
                return Ok(delay);
            }
            Outcome::Wait(_) => None,
            Outcome::Error { retry_delay_cap } => retry_delay_cap,
        };
        let mut content_type = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        if let Some(mime) = &mut content_type {
            redactor.redact_field(mime);
        }
        // A JSON string is a quoted SDK message, not a plain transport body.
        let body = match &protocol_body {
            ProtocolBody::Json(Ok(_)) => redactor.display_json(&display),
            _ => display_body(redactor, &display),
        }
        .unwrap_or_else(|error| error.to_string());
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
