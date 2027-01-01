//! Anthropic workload-identity federation (`@anthropic-ai/sdk` credentials).
//!
//! The exchange is deliberately narrow: a file-backed OIDC assertion is
//! traded once per adapter/configuration through `/v1/oauth/token`, cached in
//! memory, and renewed with the SDK's two-tier thresholds. Nothing is
//! persisted and error text never carries the file path or assertion.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures::FutureExt;
use futures::future::{BoxFuture, Shared};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::auth::env::{Env, env_value};
use crate::auth::file_read::FileRead;
use crate::auth::redact::CredentialRedactor;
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
pub(crate) struct AccessToken {
    pub(crate) token: String,
    /// Unix epoch seconds; fractional because `expires_in` may be fractional.
    expires_at: f64,
    issued: tokio::time::Instant,
    lifetime: f64,
    // Requests keep a grant across payload hooks and backoff. Rejection
    // must reach all holders, even after a configuration switch.
    revoked: Arc<AtomicBool>,
}

impl std::fmt::Debug for AccessToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AccessToken")
            .field("token", &"<redacted>")
            .field("expires_at", &self.expires_at)
            .finish_non_exhaustive()
    }
}

impl AccessToken {
    fn remaining(&self, now: f64) -> f64 {
        // A backwards wall-clock adjustment must not extend the grant.
        (self.expires_at - now).min(self.lifetime - self.issued.elapsed().as_secs_f64().floor())
    }

    pub(crate) fn is_current(&self) -> bool {
        !self.revoked.load(Ordering::Acquire) && self.remaining(now_seconds()) > 0.0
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
    /// A non-whitespace character fell outside the assertion budget.
    #[error("Identity token exceeds the 16 KiB assertion limit")]
    IdentityTokenTooLarge,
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
    #[error("Token endpoint error (status {status})")]
    ExchangeStatus {
        /// HTTP status.
        status: u16,
    },
    /// A successful response was not JSON.
    #[error("Token endpoint returned non-JSON response (status {status})")]
    TokenResponseJson {
        /// HTTP status.
        status: u16,
    },
    /// A successful response had no nonempty access token.
    #[error("Token endpoint response missing access_token")]
    TokenResponseMissingAccessToken,
    /// The bearer cannot be represented as an HTTP header value.
    #[error("Token endpoint response: invalid access_token")]
    TokenResponseInvalidAccessToken,
    /// A successful response named a non-Bearer token type.
    #[error("Token endpoint response: unsupported token_type (want Bearer)")]
    TokenResponseUnsupportedType,
    /// A successful response had no finite positive lifetime.
    #[error("Token endpoint response missing or invalid expires_in")]
    TokenResponseInvalidLifetime,
    /// A waiting caller resumed after the grant expired.
    #[error("Federated access token expired before dispatch")]
    Expired,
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

#[derive(Default)]
struct CacheState {
    cached: Option<AccessToken>,
    pending: Option<Arc<PendingExchange>>,
    last_advisory_error: f64,
}

type ExchangeResult = Result<AccessToken, FederationError>;
type SharedExchange = Shared<BoxFuture<'static, ExchangeResult>>;

/// What the cache decided for one caller before any wait begins.
enum TokenAcquisition {
    /// A still-usable bearer token.
    Cached(AccessToken),
    /// The shared exchange the caller must wait for, plus its cancellation share.
    Wait(SharedExchange, ExchangeWaiter),
}

struct PendingExchange {
    shared: SharedExchange,
    cancel: Arc<CancellationToken>,
    waiters: AtomicUsize,
    cancel_with_waiters: bool,
}

/// Decrements the waiter count when a caller leaves, whether by success,
/// cancellation or stream teardown. Once the last caller of a caller-started
/// exchange is gone, the HTTP exchange is cancelled too.
struct ExchangeWaiter {
    state: Arc<Mutex<CacheState>>,
    pending: Arc<PendingExchange>,
}

impl Drop for ExchangeWaiter {
    fn drop(&mut self) {
        let mut state = lock_cache(&self.state);
        if self.pending.waiters.fetch_sub(1, Ordering::AcqRel) != 1
            || !self.pending.cancel_with_waiters
        {
            return;
        }
        if state
            .pending
            .as_ref()
            .is_some_and(|pending| Arc::ptr_eq(pending, &self.pending))
        {
            state.pending = None;
        }
        drop(state);
        self.pending.cancel.cancel();
    }
}

/// Federation token acquisition shared by one `AnthropicMessagesApi` clone
/// family. The only retained state is the current configuration's token and
/// in-flight exchange; each exchange has one identity so a late completion
/// cannot install or clear the state of its replacement.
#[derive(Clone)]
pub(crate) struct FederationTokens {
    http: Arc<HttpClient>,
    files: Arc<dyn FileRead>,
    current: Arc<Mutex<Option<FederationCache>>>,
}

/// One configuration generation. Every attempt of a request uses the same
/// handle, even if another request has since switched the adapter's cache.
#[derive(Clone)]
pub(crate) struct FederationCache {
    key: CacheKey,
    http: Arc<HttpClient>,
    files: Arc<dyn FileRead>,
    state: Arc<Mutex<CacheState>>,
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
            current: Arc::default(),
        }
    }

    /// Only starting a request may change the current configuration.
    pub(crate) fn select(&self, base_url: &str, config: FederationConfig) -> FederationCache {
        let key = CacheKey {
            base_url: base_url.trim_end_matches('/').to_owned(),
            config,
        };
        let mut current = self.current.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(cache) = &*current
            && cache.key == key
        {
            return cache.clone();
        }
        current
            .insert(FederationCache {
                key,
                http: Arc::clone(&self.http),
                files: Arc::clone(&self.files),
                state: Arc::default(),
            })
            .clone()
    }

    /// A delayed 401 can arrive after switching away and back to the same
    /// configuration. Revoke the matching grant without selecting a cache.
    pub(crate) fn invalidate(&self, selected: &FederationCache, rejected: &AccessToken) {
        let current = self.current.lock().unwrap_or_else(PoisonError::into_inner);
        selected.retire_matching(rejected);
        rejected.revoked.store(true, Ordering::Release);
        if let Some(cache) = &*current
            && cache.key == selected.key
            && !Arc::ptr_eq(&cache.state, &selected.state)
        {
            cache.retire_matching(rejected);
        }
    }
}

impl FederationCache {
    /// The bearer token for this configuration, refreshing or joining an exchange per
    /// the SDK cache policy.
    ///
    /// # Errors
    /// File, validation, transport, response, timeout or cancellation errors
    /// stop the caller before inference.
    pub(crate) async fn token(
        &self,
        signal: &CancellationToken,
    ) -> Result<AccessToken, FederationError> {
        if signal.is_cancelled() {
            return Err(FederationError::Aborted);
        }
        let (shared, waiter) = match self.acquire_token(now_seconds()) {
            TokenAcquisition::Cached(token) => return Ok(token),
            TokenAcquisition::Wait(shared, waiter) => (shared, waiter),
        };
        let result = tokio::select! {
            biased;
            () = signal.cancelled() => Err(FederationError::Aborted),
            result = shared => result,
        };
        drop(waiter);
        let access = result?;
        if !access.is_current() {
            return Err(FederationError::Expired);
        }
        Ok(access)
    }

    /// Choose a cached token or join/start the current exchange while the
    /// state lock is held. The lock never crosses the caller's wait.
    fn acquire_token(&self, now: f64) -> TokenAcquisition {
        let mut state = lock_cache(&self.state);
        if let Some(token) = self.cached_or_start_advisory(&mut state, now) {
            return TokenAcquisition::Cached(token);
        }
        let pending = Arc::clone(
            state
                .pending
                .get_or_insert_with(|| self.start_exchange(false)),
        );
        pending.waiters.fetch_add(1, Ordering::AcqRel);
        drop(state);
        TokenAcquisition::Wait(
            pending.shared.clone(),
            ExchangeWaiter {
                state: Arc::clone(&self.state),
                pending,
            },
        )
    }

    // A different grant won by a concurrent renewal must survive.
    fn retire_matching(&self, rejected: &AccessToken) {
        let mut state = lock_cache(&self.state);
        if let Some(cached) = state
            .cached
            .take_if(|cached| cached.token == rejected.token)
        {
            cached.revoked.store(true, Ordering::Release);
        }
    }

    /// The cache-hit half of the SDK renewal policy. Advisory renewal starts
    /// in the background and the caller keeps the stale-but-valid token.
    fn cached_or_start_advisory(&self, current: &mut CacheState, now: f64) -> Option<AccessToken> {
        let cached = current.cached.as_ref()?;
        let remaining = cached.remaining(now);
        if remaining > ADVISORY_REFRESH_THRESHOLD_SECONDS {
            return Some(cached.clone());
        }
        if remaining <= MANDATORY_REFRESH_THRESHOLD_SECONDS {
            return None;
        }
        if current.pending.is_none()
            && now - current.last_advisory_error >= ADVISORY_REFRESH_BACKOFF_SECONDS
        {
            current.pending = Some(self.start_exchange(true));
        }
        Some(cached.clone())
    }

    /// The caller holds the publication lock until the pending entry is installed.
    fn start_exchange(&self, advisory: bool) -> Arc<PendingExchange> {
        let cancel = Arc::new(CancellationToken::new());
        let exchange_cancel = Arc::clone(&cancel);
        let http = Arc::clone(&self.http);
        let files = Arc::clone(&self.files);
        let state = Arc::clone(&self.state);
        let run_key = self.key.clone();
        let join = tokio::spawn(async move {
            let exchange = exchange_token(
                &http,
                &run_key.base_url,
                &run_key.config,
                &files,
                &exchange_cancel,
            );
            let result = tokio::time::timeout(EXCHANGE_DEADLINE, exchange)
                .await
                .unwrap_or(Err(FederationError::ExchangeTimeout));
            finish_exchange(&state, &exchange_cancel, &result, now_seconds());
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

/// Commit a completed exchange only while its exact pending entry is still
/// installed. Cancellation retirement detaches that entry under the same
/// lock acquisition uses, so a stale completion can neither install a token
/// nor clear its replacement.
fn finish_exchange(
    state: &Arc<Mutex<CacheState>>,
    cancel: &Arc<CancellationToken>,
    result: &ExchangeResult,
    now: f64,
) {
    let mut state = lock_cache(state);
    let Some(pending) = state
        .pending
        .take_if(|entry| Arc::ptr_eq(&entry.cancel, cancel))
    else {
        return;
    };
    match result {
        Ok(token) => state.cached = Some(token.clone()),
        Err(_) if !pending.cancel_with_waiters => state.last_advisory_error = now,
        Err(_) => {}
    }
    drop(state);
}

fn lock_cache(state: &Arc<Mutex<CacheState>>) -> std::sync::MutexGuard<'_, CacheState> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Keep at most one assertion and an incomplete UTF-8 sequence. Whitespace
/// beyond the budget is harmless until another non-whitespace character.
fn read_assertion(
    mut file: impl std::io::Read,
    signal: &CancellationToken,
) -> Result<String, FederationError> {
    use std::io::Read as _;
    let mut buffer = Vec::new();
    let mut token = String::new();
    let mut units = 0usize;
    let mut end = 0;
    loop {
        if signal.is_cancelled() {
            return Err(FederationError::Aborted);
        }
        let read = file
            .by_ref()
            .take(8192)
            .read_to_end(&mut buffer)
            .map_err(|_| FederationError::IdentityTokenRead)?;
        if read == 0 && !buffer.is_empty() {
            return Err(FederationError::IdentityTokenRead);
        }
        let mut chunks = buffer.utf8_chunks();
        let Some(chunk) = chunks.next() else { break };
        if chunks.next().is_some() {
            return Err(FederationError::IdentityTokenRead);
        }
        for ch in chunk.valid().chars() {
            let whitespace = crate::text::is_js_whitespace(ch);
            if whitespace && units == 0 {
                continue;
            }
            units = units.saturating_add(ch.len_utf16());
            if units > ASSERTION_LIMIT_UNITS && !whitespace {
                return Err(FederationError::IdentityTokenTooLarge);
            }
            if units <= ASSERTION_LIMIT_UNITS {
                token.push(ch);
            }
            if !whitespace {
                end = token.len();
            }
        }
        buffer.drain(..chunk.valid().len());
    }
    if token.is_empty() {
        return Err(FederationError::IdentityTokenEmpty);
    }
    token.truncate(end);
    Ok(token)
}

async fn read_identity_token(
    files: &Arc<dyn FileRead>,
    config: &FederationConfig,
    signal: &CancellationToken,
) -> Result<String, FederationError> {
    let path = config.identity_token_file.clone();
    let reader = Arc::clone(files);
    let cancel = signal.child_token();
    let _guard = cancel.clone().drop_guard();
    let reading = tokio::task::spawn_blocking(move || {
        let file = reader
            .open_file(&path)
            .map_err(|_| FederationError::IdentityTokenRead)?;
        read_assertion(file, &cancel)
    });
    tokio::select! {
        biased;
        () = signal.cancelled() => Err(FederationError::Aborted),
        read = reading => read.map_err(|_| FederationError::IdentityTokenRead)?,
    }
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
    body.insert("assertion".into(), Value::from(assertion));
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
    let mut redactor = CredentialRedactor::unconfigured();
    let response = http
        .send_single(
            &url,
            &bytes::Bytes::from(body),
            &headers,
            &mut redactor,
            Some(EXCHANGE_DEADLINE),
            signal,
        )
        .await
        .map_err(|error| exchange_send_error(error, &redactor))?;
    let status = response.status().as_u16();
    if !response.status().is_success() {
        return Err(FederationError::ExchangeStatus { status });
    }
    let bytes = read_bounded_body(response, &redactor, signal).await?;
    parse_token_response(&bytes, now_seconds(), status)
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
    redactor: &CredentialRedactor,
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
                let mut message = error.without_url().to_string();
                redactor.redact_field(&mut message);
                return Err(FederationError::ExchangeTransport { message });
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

/// `parseTokenResponse` plus the federation `expires_in` validation. The
/// service controls every malformed-success field, so typed failures carry no
/// response values.
fn parse_token_response(bytes: &[u8], now: f64, status: u16) -> ExchangeResult {
    let text = String::from_utf8_lossy(bytes);
    let data: Value = crate::json::from_str(&text)
        .map_err(|_error| FederationError::TokenResponseJson { status })?;
    let access_token = data
        .get("access_token")
        .and_then(Value::as_str)
        .filter(|token| !token.is_empty())
        .ok_or(FederationError::TokenResponseMissingAccessToken)?;
    reqwest::header::HeaderValue::from_bytes(access_token.as_bytes())
        .map_err(|_| FederationError::TokenResponseInvalidAccessToken)?;
    if let Some(token_type) = data.get("token_type").filter(|value| !value.is_null()) {
        let valid = token_type
            .as_str()
            .is_some_and(|token_type| token_type.eq_ignore_ascii_case("bearer"));
        if !valid {
            return Err(FederationError::TokenResponseUnsupportedType);
        }
    }
    let expires_at = data
        .get("expires_in")
        .and_then(Value::as_f64)
        .map(|lifetime| now + lifetime)
        .filter(|expiry| expiry.is_finite() && *expiry > now)
        .ok_or(FederationError::TokenResponseInvalidLifetime)?;
    Ok(AccessToken {
        token: access_token.to_owned(),
        expires_at,
        issued: tokio::time::Instant::now(),
        lifetime: expires_at - now,
        revoked: Arc::default(),
    })
}

/// Normalize a transport failure. Response statuses are typed separately so
/// service-controlled bodies never become error text.
fn exchange_send_error(error: SendError, redactor: &CredentialRedactor) -> FederationError {
    match error {
        SendError::Aborted => FederationError::Aborted,
        SendError::Timeout { .. } => FederationError::ExchangeTimeout,
        SendError::Connect(source) | SendError::Request(source) => {
            let mut message = source.without_url().to_string();
            redactor.redact_field(&mut message);
            FederationError::ExchangeTransport { message }
        }
        SendError::InvalidProxy {} => FederationError::ExchangeTransport {
            message: String::from("Invalid proxy URL"),
        },
        SendError::ProxyResolution => FederationError::ExchangeTransport {
            message: String::from("Proxy resolution failed"),
        },
        other => {
            let mut message = other.to_string();
            redactor.redact_field(&mut message);
            FederationError::ExchangeTransport { message }
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::file_read::NoFileRead;
    use crate::http::client::HttpClientConfig;

    #[tokio::test]
    async fn anthropic_federation_waiter_orders() -> Result<(), &'static str> {
        check_order(true)?;
        check_order(false)
    }

    fn key() -> CacheKey {
        CacheKey {
            base_url: "https://test.invalid".into(),
            config: FederationConfig {
                identity_token_file: "unused".into(),
                federation_rule_id: "r".into(),
                organization_id: "o".into(),
                service_account_id: None,
                workspace_id: None,
            },
        }
    }

    fn check_order(retire_first: bool) -> Result<(), &'static str> {
        let key = key();
        let cache = FederationTokens::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(NoFileRead),
        )
        .select(&key.base_url, key.config);
        let acquire = || {
            let TokenAcquisition::Wait(_, waiter) = cache.acquire_token(0.0) else {
                return Err("unexpected cache hit");
            };
            Ok(waiter)
        };
        // No await until both lock orders have run. The exchange tasks
        // cannot finish before we deliver their results below.
        let first = acquire()?;
        let old = Arc::clone(&first.pending);
        let next = if retire_first {
            drop(first);
            acquire()?
        } else {
            let next = acquire()?;
            drop(first);
            next
        };
        if old.cancel.is_cancelled() != retire_first || next.pending.cancel.is_cancelled() {
            return Err("cancelled an active exchange or left retired work alive");
        }
        if Arc::ptr_eq(&old, &next.pending) == retire_first {
            return Err("joined retired work or failed to join active work");
        }
        let complete = |pending: &PendingExchange, value: &str| {
            finish_exchange(
                &cache.state,
                &pending.cancel,
                &Ok(AccessToken {
                    token: value.into(),
                    expires_at: 3600.0,
                    issued: tokio::time::Instant::now(),
                    lifetime: 3600.0,
                    revoked: Arc::default(),
                }),
                0.0,
            );
        };
        complete(&next.pending, "current");
        if retire_first {
            complete(&old, "retired");
        }
        let TokenAcquisition::Cached(token) = cache.acquire_token(0.0) else {
            return Err("current result was lost");
        };
        if token.token != "current" {
            return Err("retired work replaced the current token");
        }
        Ok(())
    }

    #[tokio::test]
    async fn anthropic_federation_expiry_after_publication()
    -> Result<(), Box<dyn std::error::Error>> {
        use wiremock::{Mock, MockServer, ResponseTemplate, matchers::path};

        let server = MockServer::start().await;
        Mock::given(path("/v1/oauth/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token":"short", "expires_in":1
            })))
            .mount(&server)
            .await;
        let key = CacheKey {
            base_url: server.uri(),
            ..key()
        };
        let files = crate::auth::file_read::MapFileRead::new([(
            key.config.identity_token_file.clone(),
            b"assertion".to_vec(),
        )]);
        let cache = FederationTokens::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(files),
        )
        .select(&key.base_url, key.config);
        let signal = CancellationToken::new();
        let _initial = cache.token(&signal).await?;
        let mut renewal = Box::pin(cache.token(&signal));
        if futures::poll!(&mut renewal).is_ready() {
            return Err("mandatory renewal did not wait".into());
        }
        let published = lock_cache(&cache.state)
            .pending
            .as_ref()
            .ok_or("missing exchange")?
            .shared
            .clone();
        published.await?;
        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(2)).await;
        let result = renewal.await;
        tokio::time::resume();
        if !matches!(result, Err(FederationError::Expired)) {
            return Err("expired replacement was accepted".into());
        }
        if server.received_requests().await.ok_or("requests")?.len() != 2 {
            return Err("expected only the initial and replacement exchanges".into());
        }
        Ok(())
    }
}
