//! Anthropic workload-identity federation (`@anthropic-ai/sdk` credentials).
//!
//! The exchange is deliberately narrow: a file-backed OIDC assertion is
//! traded once per adapter/configuration through `/v1/oauth/token`, cached in
//! memory, and renewed with the SDK's two-tier thresholds. Nothing is
//! persisted and error text never carries the file path or assertion.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures::FutureExt;
use futures::future::{BoxFuture, Shared};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::auth::env::{Env, env_value};
use crate::auth::file_read::FileRead;
use crate::http::client::{HttpClient, SendError};

/// `OAUTH_API_BETA_HEADER` — required when the federated bearer is used.
pub(crate) const OAUTH_API_BETA_HEADER: &str = "oauth-2025-04-20";

/// `FEDERATION_BETA_HEADER` — required on the JWT bearer exchange.
const FEDERATION_BETA_HEADER: &str = "oidc-federation-2026-04-01";

/// The token endpoint enforces a 16 KiB assertion limit, measured as JS
/// string length — UTF-16 code units.
const ASSERTION_LIMIT_UNITS: usize = 16 * 1024;

/// Successful token JSON is bounded at 1 MiB; one byte more is invalid.
const MAX_TOKEN_RESPONSE_BYTES: usize = 1 << 20;

const EXCHANGE_DEADLINE: Duration = Duration::from_secs(15);
const GRANT_TYPE_JWT_BEARER: &str = "urn:ietf:params:oauth:grant-type:jwt-bearer";
const ADVISORY_REFRESH_THRESHOLD_SECONDS: f64 = 120.0;
const MANDATORY_REFRESH_THRESHOLD_SECONDS: f64 = 30.0;
const ADVISORY_REFRESH_BACKOFF_SECONDS: f64 = 5.0;
const ANTHROPIC_SDK_VERSION: &str = "0.129.0";

/// The federation configuration resolved from the environment. The identity
/// file path is configuration, not a credential, but it is still host-local
/// information and stays out of `Debug` and errors.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct FederationConfig {
    /// `federation_rule_id` in the exchange body.
    pub(crate) federation_rule_id: String,
    /// `organization_id` in the exchange body.
    pub(crate) organization_id: String,
    /// File read again for every exchange (rotation/restart semantics).
    pub(crate) identity_token_file: String,
    /// Optional `service_account_id` in the exchange body.
    pub(crate) service_account_id: Option<String>,
    /// Optional `workspace_id` in the exchange body.
    pub(crate) workspace_id: Option<String>,
}

impl std::fmt::Debug for FederationConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FederationConfig")
            .field("federation_rule_id", &self.federation_rule_id)
            .field("organization_id", &self.organization_id)
            .field("identity_token_file", &"<redacted>")
            .field("service_account_id", &self.service_account_id)
            .field("workspace_id", &self.workspace_id)
            .finish()
    }
}

/// `getAnthropicFederation` for an auth-less request. Values in the request's
/// provider env win over the injected ambient env, matching
/// `getProviderEnvValue`; empty strings mean absent.
pub(crate) fn config_from_env(
    env: Option<&Map<String, Value>>,
    ambient_env: &dyn Env,
) -> Option<FederationConfig> {
    let required = |name| env_value(name, env, ambient_env);
    Some(FederationConfig {
        federation_rule_id: required("ANTHROPIC_FEDERATION_RULE_ID")?,
        organization_id: required("ANTHROPIC_ORGANIZATION_ID")?,
        identity_token_file: required("ANTHROPIC_IDENTITY_TOKEN_FILE")?,
        service_account_id: required("ANTHROPIC_SERVICE_ACCOUNT_ID"),
        workspace_id: required("ANTHROPIC_WORKSPACE_ID"),
    })
}

/// A token returned by the exchange.
#[derive(Clone)]
struct AccessToken {
    token: String,
    /// Unix epoch seconds; fractional because `expires_in` may be fractional.
    expires_at: f64,
}

impl std::fmt::Debug for AccessToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AccessToken")
            .field("token", &"<redacted>")
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

/// The typed failures of workload identity federation. Every message is safe
/// to surface: host file paths, assertions, bearer tokens and unfiltered
/// service response material are not included.
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub(crate) enum FederationError {
    /// The identity token file could not be read.
    #[error("Failed to read the identity token file")]
    IdentityTokenRead,
    /// The trimmed identity token file was empty.
    #[error("Identity token file is empty")]
    IdentityTokenEmpty,
    /// The trimmed assertion exceeded the endpoint limit.
    #[error("Identity token is {size_kib} KiB, exceeds the 16 KiB assertion limit")]
    IdentityTokenTooLarge {
        /// `Math.ceil(jwt.length / 1024)`.
        size_kib: usize,
    },
    /// The model base URL is not a URL.
    #[error("Invalid token endpoint base URL")]
    InvalidBaseUrl,
    /// The token endpoint would receive the assertion over cleartext HTTP.
    #[error("Refusing to send credential over non-https token endpoint")]
    InsecureBaseUrl,
    /// The exchange transport failed before a response arrived.
    #[error("Failed to reach token endpoint: {message}")]
    ExchangeTransport {
        /// Redacted transport text.
        message: String,
    },
    /// The token endpoint returned an error status.
    #[error("Token endpoint error (status {status}): {body}")]
    ExchangeStatus {
        /// HTTP status.
        status: u16,
        /// RFC 6749 fields or bounded redacted text.
        body: String,
    },
    /// A successful response was not JSON.
    #[error("Token endpoint returned non-JSON response (status {status})")]
    TokenResponseJson {
        /// HTTP status.
        status: u16,
    },
    /// A successful response had no nonempty access token.
    #[error("Token endpoint response missing access_token: {body}")]
    TokenResponseMissingAccessToken {
        /// RFC 6749 fields or bounded redacted text.
        body: String,
    },
    /// A successful response named a non-Bearer token type.
    #[error("Token endpoint response: unsupported token_type {token_type:?} (want Bearer)")]
    TokenResponseUnsupportedType {
        /// The endpoint's token type, redacted.
        token_type: String,
    },
    /// A successful response had no finite positive lifetime.
    #[error("Token endpoint response missing or invalid expires_in")]
    TokenResponseInvalidLifetime,
    /// The response body crossed the byte ceiling.
    #[error("Token endpoint response exceeded the {limit} byte limit")]
    TokenResponseTooLarge {
        /// The enforced ceiling.
        limit: usize,
    },
    /// The whole exchange exceeded its deadline.
    #[error("Token exchange timed out")]
    ExchangeTimeout,
    /// The caller cancellation token fired.
    #[error("This operation was aborted")]
    Aborted,
    /// The exchange task itself failed before producing a typed result.
    #[error("Token exchange failed")]
    ExchangeTask,
}

/// The cache key: the effective base URL plus every federation field. It is
/// compared field by field rather than serialized.
#[derive(Clone, PartialEq, Eq)]
struct CacheKey {
    base_url: String,
    config: FederationConfig,
}

struct CurrentCache {
    key: CacheKey,
    generation: u64,
    cached: Option<AccessToken>,
    pending: Option<Arc<PendingExchange>>,
    last_advisory_error: f64,
}

impl CurrentCache {
    const fn new(key: CacheKey, generation: u64) -> Self {
        Self {
            key,
            generation,
            cached: None,
            pending: None,
            last_advisory_error: 0.0,
        }
    }
}

#[derive(Default)]
struct CacheState {
    generation: u64,
    current: Option<CurrentCache>,
}

type ExchangeResult = Result<AccessToken, FederationError>;
type SharedExchange = Shared<BoxFuture<'static, ExchangeResult>>;

/// What the cache decided for one caller before any wait begins.
enum TokenAcquisition {
    /// A still-usable bearer token.
    Cached(String),
    /// The shared exchange the caller must wait for, plus its cancellation share.
    Wait(SharedExchange, ExchangeWaiter),
}

struct PendingExchange {
    shared: SharedExchange,
    cancel: CancellationToken,
    waiters: AtomicUsize,
    cancel_with_waiters: bool,
}

/// Decrements the waiter count when a caller leaves, whether by success,
/// cancellation or stream teardown. Once the last caller of a caller-started
/// exchange is gone, the HTTP exchange is cancelled too.
struct ExchangeWaiter {
    pending: Arc<PendingExchange>,
}

impl Drop for ExchangeWaiter {
    fn drop(&mut self) {
        if self.pending.waiters.fetch_sub(1, Ordering::AcqRel) == 1
            && self.pending.cancel_with_waiters
        {
            self.pending.cancel.cancel();
        }
    }
}

/// Federation token acquisition shared by one `AnthropicMessagesApi` clone
/// family. The only retained state is the current configuration's token and
/// in-flight exchange; a configuration change increments the generation so a
/// late completion for old configuration cannot install its token.
pub(crate) struct FederationTokens {
    http: Arc<HttpClient>,
    files: Arc<dyn FileRead>,
    state: Arc<Mutex<CacheState>>,
}

impl Clone for FederationTokens {
    fn clone(&self) -> Self {
        Self {
            http: Arc::clone(&self.http),
            files: Arc::clone(&self.files),
            state: Arc::clone(&self.state),
        }
    }
}

impl std::fmt::Debug for FederationTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FederationTokens").finish_non_exhaustive()
    }
}

impl FederationTokens {
    /// A token cache using the process clock.
    pub(crate) fn new(http: Arc<HttpClient>, files: Arc<dyn FileRead>) -> Self {
        Self {
            http,
            files,
            state: Arc::new(Mutex::new(CacheState::default())),
        }
    }

    /// The bearer token for `config`, refreshing or joining an exchange per
    /// the SDK cache policy.
    ///
    /// # Errors
    /// File, validation, transport, response, timeout or cancellation errors
    /// stop the caller before inference.
    pub(crate) async fn token(
        &self,
        base_url: &str,
        config: &FederationConfig,
        signal: &CancellationToken,
    ) -> Result<String, FederationError> {
        if signal.is_cancelled() {
            return Err(FederationError::Aborted);
        }
        let key = CacheKey {
            base_url: base_url.trim_end_matches('/').to_owned(),
            config: config.clone(),
        };
        let (shared, waiter) = match self.acquire_token(&key, now_seconds()) {
            TokenAcquisition::Cached(token) => return Ok(token),
            TokenAcquisition::Wait(shared, waiter) => (shared, waiter),
        };
        let result = tokio::select! {
            biased;
            () = signal.cancelled() => Err(FederationError::Aborted),
            result = shared => result,
        };
        drop(waiter);
        result.map(|token| token.token)
    }

    /// Choose a cached token or join/start the current exchange while the
    /// state lock is held. The lock never crosses the caller's wait.
    fn acquire_token(&self, key: &CacheKey, now: f64) -> TokenAcquisition {
        let mut state = lock_cache(&self.state);
        if state
            .current
            .as_ref()
            .is_some_and(|current| current.key != *key)
        {
            state.generation = state.generation.wrapping_add(1);
            state.current = None;
        }
        let generation = state.generation;
        let current = state
            .current
            .get_or_insert_with(|| CurrentCache::new(key.clone(), generation));
        let acquisition = if let Some(token) = self.cached_or_start_advisory(current, now) {
            TokenAcquisition::Cached(token)
        } else {
            let pending = current.pending.get_or_insert_with(|| {
                self.start_exchange(&current.key, current.generation, false)
            });
            pending.waiters.fetch_add(1, Ordering::AcqRel);
            TokenAcquisition::Wait(
                pending.shared.clone(),
                ExchangeWaiter {
                    pending: Arc::clone(pending),
                },
            )
        };
        drop(state);
        acquisition
    }

    /// The cache-hit half of the SDK renewal policy. Advisory renewal starts
    /// in the background and the caller keeps the stale-but-valid token.
    fn cached_or_start_advisory(&self, current: &mut CurrentCache, now: f64) -> Option<String> {
        let cached = current.cached.as_ref()?;
        let remaining = cached.expires_at - now;
        if remaining > ADVISORY_REFRESH_THRESHOLD_SECONDS {
            return Some(cached.token.clone());
        }
        if remaining <= MANDATORY_REFRESH_THRESHOLD_SECONDS {
            return None;
        }
        if current.pending.is_none()
            && now - current.last_advisory_error >= ADVISORY_REFRESH_BACKOFF_SECONDS
        {
            current.pending = Some(self.start_exchange(&current.key, current.generation, true));
        }
        Some(cached.token.clone())
    }

    /// Start one exchange task and expose its cloneable result to every
    /// waiter. `advisory` records failure backoff without making callers fail.
    fn start_exchange(
        &self,
        key: &CacheKey,
        generation: u64,
        advisory: bool,
    ) -> Arc<PendingExchange> {
        let cancel = CancellationToken::new();
        let exchange_cancel = cancel.clone();
        let http = Arc::clone(&self.http);
        let files = Arc::clone(&self.files);
        let state = Arc::clone(&self.state);
        let run_key = key.clone();
        let finish_key = key.clone();
        let join = tokio::spawn(async move {
            let exchange = exchange_token(
                &http,
                &run_key.base_url,
                &run_key.config,
                &files,
                &exchange_cancel,
            );
            let result = match tokio::time::timeout(EXCHANGE_DEADLINE, exchange).await {
                Ok(result) => result,
                Err(_elapsed) => Err(FederationError::ExchangeTimeout),
            };
            finish_exchange(
                &state,
                &finish_key,
                generation,
                &result,
                advisory,
                now_seconds(),
            );
            result
        });
        let shared = async move {
            match join.await {
                Ok(result) => result,
                Err(_join) => Err(FederationError::ExchangeTask),
            }
        }
        .boxed()
        .shared();
        Arc::new(PendingExchange {
            shared,
            cancel,
            waiters: AtomicUsize::new(0),
            cancel_with_waiters: !advisory,
        })
    }
}

/// Commit a completed exchange only when it still belongs to the current
/// generation and configuration. Dropping `pending` here is what lets the
/// next caller start another exchange; when the generation is stale neither
/// the token nor the pending slot of the new configuration is touched.
fn finish_exchange(
    state: &Arc<Mutex<CacheState>>,
    key: &CacheKey,
    generation: u64,
    result: &ExchangeResult,
    advisory: bool,
    now: f64,
) {
    let mut state = lock_cache(state);
    if state.generation != generation {
        return;
    }
    let Some(current) = state.current.as_mut() else {
        return;
    };
    if current.key != *key {
        return;
    }
    current.pending = None;
    match result {
        Ok(token) => current.cached = Some(token.clone()),
        Err(_) if advisory => current.last_advisory_error = now,
        Err(_) => {}
    }
    drop(state);
}

fn lock_cache(state: &Arc<Mutex<CacheState>>) -> std::sync::MutexGuard<'_, CacheState> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `identityTokenFromFile`: the file is read on every exchange so rotation
/// and process restarts see fresh bytes. The Node runtime decodes as UTF-8
/// with replacement; Rust does the same before applying JS `trim` and string
/// length semantics.
async fn read_identity_token(
    files: &Arc<dyn FileRead>,
    config: &FederationConfig,
    signal: &CancellationToken,
) -> Result<String, FederationError> {
    let path = config.identity_token_file.clone();
    let reader = Arc::clone(files);
    let reading = tokio::task::spawn_blocking(move || reader.read_file(&path));
    let bytes = tokio::select! {
        biased;
        () = signal.cancelled() => return Err(FederationError::Aborted),
        read = reading => read.map_err(|_join| FederationError::IdentityTokenRead)?,
    };
    let bytes = bytes.map_err(|_io| FederationError::IdentityTokenRead)?;
    if signal.is_cancelled() {
        return Err(FederationError::Aborted);
    }
    let text = String::from_utf8_lossy(&bytes);
    let token = crate::text::js_trim(&text);
    if token.is_empty() {
        return Err(FederationError::IdentityTokenEmpty);
    }
    let len = crate::text::js_len(token);
    if len > ASSERTION_LIMIT_UNITS {
        return Err(FederationError::IdentityTokenTooLarge {
            size_kib: len.div_ceil(1024),
        });
    }
    Ok(token.to_owned())
}

/// The JWT bearer exchange. Validation and the file read happen before any
/// request is constructed; failures therefore send zero requests.
async fn exchange_token(
    http: &Arc<HttpClient>,
    base_url: &str,
    config: &FederationConfig,
    files: &Arc<dyn FileRead>,
    signal: &CancellationToken,
) -> ExchangeResult {
    require_secure_token_endpoint(base_url)?;
    let assertion = read_identity_token(files, config, signal).await?;
    let mut body = Map::new();
    body.insert("grant_type".into(), Value::from(GRANT_TYPE_JWT_BEARER));
    body.insert("assertion".into(), Value::from(assertion.clone()));
    body.insert(
        "federation_rule_id".into(),
        Value::from(config.federation_rule_id.clone()),
    );
    body.insert(
        "organization_id".into(),
        Value::from(config.organization_id.clone()),
    );
    if let Some(service_account_id) = &config.service_account_id {
        body.insert(
            "service_account_id".into(),
            Value::from(service_account_id.clone()),
        );
    }
    if let Some(workspace_id) = &config.workspace_id {
        body.insert("workspace_id".into(), Value::from(workspace_id.clone()));
    }
    let body = crate::json::to_vec(&Value::Object(body))
        .map_err(|_error| FederationError::ExchangeTask)?;
    let url = format!("{base_url}/v1/oauth/token");
    let beta = format!("{OAUTH_API_BETA_HEADER},{FEDERATION_BETA_HEADER}");
    let user_agent = format!("Anthropic/JS {ANTHROPIC_SDK_VERSION}");
    let headers: Vec<(&str, &str)> = vec![
        ("content-type", "application/json"),
        ("anthropic-beta", beta.as_str()),
        ("user-agent", user_agent.as_str()),
    ];
    let policy = crate::http::client::RequestPolicy {
        timeout: EXCHANGE_DEADLINE,
        max_retries: 0,
        max_retry_delay_ms: None,
    };
    let response = http
        .post_json(
            &url,
            &bytes::Bytes::from(body),
            &headers,
            &policy,
            signal,
            &crate::http::retry::jitter,
        )
        .await
        .map_err(|error| exchange_send_error(error, &assertion))?;
    let status = response.status().as_u16();
    let bytes = read_bounded_body(response, signal).await?;
    parse_token_response(&bytes, &assertion, now_seconds(), status)
}

/// `requireSecureTokenEndpoint`: HTTPS everywhere except loopback HTTP.
fn require_secure_token_endpoint(base_url: &str) -> Result<(), FederationError> {
    let url = url::Url::parse(base_url).map_err(|_error| FederationError::InvalidBaseUrl)?;
    if url.scheme() == "https" {
        return Ok(());
    }
    if url.scheme() == "http" {
        let loopback = match url.host() {
            Some(url::Host::Domain(host)) => host.eq_ignore_ascii_case("localhost"),
            Some(url::Host::Ipv4(address)) => address == std::net::Ipv4Addr::LOCALHOST,
            Some(url::Host::Ipv6(address)) => address == std::net::Ipv6Addr::LOCALHOST,
            None => false,
        };
        if loopback {
            return Ok(());
        }
    }
    Err(FederationError::InsecureBaseUrl)
}

/// Read a successful token response with the hard 1 MiB ceiling. Unlike the
/// SDK's truncation-then-parse behavior, the contract requires rejection one
/// byte over the ceiling.
async fn read_bounded_body(
    mut response: reqwest::Response,
    signal: &CancellationToken,
) -> Result<bytes::Bytes, FederationError> {
    let mut body = bytes::BytesMut::new();
    loop {
        let chunk = tokio::select! {
            biased;
            () = signal.cancelled() => return Err(FederationError::Aborted),
            chunk = response.chunk() => chunk,
        };
        let chunk = match chunk {
            Ok(Some(chunk)) => chunk,
            Ok(None) => break,
            Err(error) => {
                return Err(FederationError::ExchangeTransport {
                    message: error.without_url().to_string(),
                });
            }
        };
        if body.len().saturating_add(chunk.len()) > MAX_TOKEN_RESPONSE_BYTES {
            return Err(FederationError::TokenResponseTooLarge {
                limit: MAX_TOKEN_RESPONSE_BYTES,
            });
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body.freeze())
}

/// `parseTokenResponse` plus the federation `expires_in` validation. Service
/// objects in error messages keep only the RFC 6749 error keys; the exact
/// assertion is additionally removed in raw, form and JSON encodings.
fn parse_token_response(bytes: &[u8], assertion: &str, now: f64, status: u16) -> ExchangeResult {
    let text = String::from_utf8_lossy(bytes);
    let data: Value = crate::json::from_str(&text)
        .map_err(|_error| FederationError::TokenResponseJson { status })?;
    let access_token = data
        .get("access_token")
        .and_then(Value::as_str)
        .filter(|token| !token.is_empty())
        .ok_or_else(|| FederationError::TokenResponseMissingAccessToken {
            body: redact_sensitive_json(&data, assertion),
        })?;
    if let Some(token_type) = data.get("token_type").filter(|value| !value.is_null()) {
        let valid = token_type
            .as_str()
            .is_some_and(|token_type| token_type.eq_ignore_ascii_case("bearer"));
        if !valid {
            let token_type = token_type.as_str().map_or_else(
                || crate::json::to_string(token_type).unwrap_or_default(),
                str::to_owned,
            );
            return Err(FederationError::TokenResponseUnsupportedType {
                token_type: crate::auth::redact::redact_secret_values(
                    token_type,
                    [assertion, access_token],
                ),
            });
        }
    }
    let expires_in = data
        .get("expires_in")
        .and_then(Value::as_f64)
        .filter(|expires_in| expires_in.is_finite() && *expires_in > 0.0)
        .ok_or(FederationError::TokenResponseInvalidLifetime)?;
    Ok(AccessToken {
        token: access_token.to_owned(),
        expires_at: now + expires_in,
    })
}

/// Normalize a transport or HTTP-status failure. The normalized provider body
/// is untrusted and passes through the same redaction as a malformed success
/// body; transport errors use reqwest's URL-less rendering.
fn exchange_send_error(error: SendError, assertion: &str) -> FederationError {
    match error {
        SendError::Aborted => FederationError::Aborted,
        SendError::Timeout { .. } => FederationError::ExchangeTimeout,
        SendError::Provider(provider) => {
            let body = provider.body.as_deref().map_or_else(
                || String::from("status code (no body)"),
                |body| redact_sensitive_text(body, assertion),
            );
            match provider.status {
                Some(status) => FederationError::ExchangeStatus { status, body },
                None => FederationError::ExchangeTransport {
                    message: provider.message,
                },
            }
        }
        other => FederationError::ExchangeTransport {
            message: match other {
                SendError::Connect(source) | SendError::Request(source) => {
                    source.without_url().to_string()
                }
                SendError::InvalidProxy { .. } => String::from("Invalid proxy URL"),
                SendError::ProxyResolution(_) => String::from("Proxy resolution failed"),
                other => other.to_string(),
            },
        },
    }
}

/// SDK `redactSensitive` for response text: JSON objects keep only RFC 6749
/// error fields; plain text is cut at 2000 JS string units. Exact assertions
/// are then removed in every transport encoding used by the request.
fn redact_sensitive_text(text: &str, assertion: &str) -> String {
    let redacted = crate::json::from_str::<Value>(text).map_or_else(
        |_| {
            const MAX_CHARS: usize = 2000;
            if crate::text::js_len(text) <= MAX_CHARS {
                text.to_owned()
            } else {
                let len = crate::text::js_len(text);
                format!(
                    "{}... <{} more chars>",
                    crate::text::js_slice(text, 0, MAX_CHARS),
                    len - MAX_CHARS
                )
            }
        },
        |value| redact_sensitive_json(&value, assertion),
    );
    crate::auth::redact::redact_secret_values(redacted, [assertion])
}

fn redact_sensitive_json(data: &Value, assertion: &str) -> String {
    let mut safe = Map::new();
    if let Some(object) = data.as_object() {
        for key in ["error", "error_description", "error_uri"] {
            if let Some(value) = object.get(key) {
                safe.insert(String::from(key), value.clone());
            }
        }
    }
    let rendered = crate::json::to_string(&Value::Object(safe)).unwrap_or_default();
    crate::auth::redact::redact_secret_values(rendered, [assertion])
}

/// `nowAsSeconds`: whole unix epoch seconds, like `Math.floor(Date.now()/1000)`.
#[expect(
    clippy::cast_precision_loss,
    reason = "epoch seconds stay far below 2^53"
)]
fn now_seconds() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or_default(|elapsed| elapsed.as_secs() as f64)
}
