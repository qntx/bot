//! Vertex token acquisition (design §4.4).
//!
//! The two google-auth-library credential file types pi's Vertex ADC
//! path can encounter: `service_account` (JWT bearer grant) and
//! `authorized_user` (the `gcloud` ADC file's refresh-token grant).
//! Every other credential type errors with a text naming the type,
//! per A5.

use std::sync::Mutex;

use serde_json::Value;

/// The token endpoint google-auth-library 10.x posts to — a constant in
/// `gtoken/getToken.js`, not the credential file's `token_uri`.
pub const GOOGLE_TOKEN_URL: &str = "https://oauth2.googleapis.com/token";

/// `gtoken`'s grant type for the JWT bearer exchange.
pub const GOOGLE_GRANT_TYPE: &str = "urn:ietf:params:oauth:grant-type:jwt-bearer";

/// The scope `@google/genai` requires for Vertex
/// (`REQUIRED_VERTEX_AI_SCOPE`).
pub const VERTEX_SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";

/// A parsed credentials file.
#[derive(Clone, PartialEq, Eq)]
pub enum GcpCredentials {
    /// `type: "service_account"` — the JWT bearer grant with the PEM key.
    ServiceAccount {
        /// `client_email` — the JWT `iss`.
        client_email: String,
        /// `private_key` — the PEM-encoded RSA key.
        private_key: String,
    },
    /// `type: "authorized_user"` — the `gcloud` ADC refresh grant.
    AuthorizedUser {
        /// `client_id`.
        client_id: String,
        /// `client_secret`.
        client_secret: String,
        /// `refresh_token`.
        refresh_token: String,
    },
}

impl std::fmt::Debug for GcpCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ServiceAccount { .. } => f
                .debug_struct("ServiceAccount")
                .field("client_email", &"<redacted>")
                .field("private_key", &"<redacted>")
                .finish(),
            Self::AuthorizedUser { .. } => f
                .debug_struct("AuthorizedUser")
                .field("client_id", &"<redacted>")
                .field("client_secret", &"<redacted>")
                .field("refresh_token", &"<redacted>")
                .finish(),
        }
    }
}

/// The typed failures of Google application-default-credential auth.
/// Server- and transport-supplied messages are redacted before they are
/// stored in a variant.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum GcpError {
    /// No explicit or well-known ADC path resolved.
    #[error("Could not determine the Google application default credentials path")]
    CredentialsPathMissing,
    /// The credential file could not be read.
    #[error("Could not read the Google credentials file {path}: {message}")]
    CredentialsRead {
        /// The resolved path.
        path: String,
        /// The host error text.
        message: String,
    },
    /// The credential file was not JSON.
    #[error("Could not parse the Google credentials file {path}: {message}")]
    CredentialsParse {
        /// The resolved path.
        path: String,
        /// The JSON parser text.
        message: String,
    },
    /// The credential file type is outside the two ported grants.
    #[error("Unsupported Google credential type: {credential_type}")]
    UnsupportedCredentialType {
        /// The file's `type` value (`<missing>` when absent).
        credential_type: String,
    },
    /// A required field is absent or empty.
    #[error("{credential_type} credentials missing {field}")]
    MissingCredentialField {
        /// The credential file type.
        credential_type: &'static str,
        /// The missing field.
        field: &'static str,
    },
    /// The service-account PEM is not an RSA private key.
    #[error("Invalid service account private key: {message}")]
    InvalidPrivateKey {
        /// The key parser text.
        message: String,
    },
    /// RS256 signing failed.
    #[error("Could not sign the service account JWT: {message}")]
    JwtSign {
        /// The signer text.
        message: String,
    },
    /// The token endpoint refused or the exchange transport failed.
    #[error("Could not fetch the Google access token: {message}")]
    TokenExchange {
        /// Redacted error text.
        message: String,
    },
    /// The token response body could not be read.
    #[error("Could not read the Google token response: {message}")]
    TokenResponseRead {
        /// The transport text.
        message: String,
    },
    /// The token response body was not JSON.
    #[error("Could not parse the Google token response: {message}")]
    TokenResponseParse {
        /// The JSON parser text.
        message: String,
    },
    /// The successful token response was already expired.
    #[error("The Google token response carried an already-expired access token")]
    TokenResponseExpired,
    /// The token response body exceeded the response byte ceiling.
    #[error("The Google token response exceeded the {limit} byte limit")]
    TokenResponseTooLarge {
        /// The enforced byte ceiling.
        limit: usize,
    },
    /// The successful token response had no usable access token.
    #[error("The Google token response carried no access_token")]
    TokenResponseMissingAccessToken,
}

/// Parse a credentials file's JSON. Errors name the type like A5 demands:
/// every type other than the two ported ones is a typed error.
///
/// # Errors
/// The file is not one of the two ported types or misses their fields.
pub fn parse_credentials(json: &Value) -> Result<GcpCredentials, GcpError> {
    let credential_type = json.get("type").and_then(Value::as_str).unwrap_or_default();
    let string = |key: &str| {
        json.get(key)
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    };
    match credential_type {
        "service_account" => {
            let client_email = string("client_email").ok_or(GcpError::MissingCredentialField {
                credential_type: "service_account",
                field: "client_email",
            })?;
            let private_key = string("private_key").ok_or(GcpError::MissingCredentialField {
                credential_type: "service_account",
                field: "private_key",
            })?;
            Ok(GcpCredentials::ServiceAccount {
                client_email,
                private_key,
            })
        }
        "authorized_user" => {
            let client_id = string("client_id").ok_or(GcpError::MissingCredentialField {
                credential_type: "authorized_user",
                field: "client_id",
            })?;
            let client_secret =
                string("client_secret").ok_or(GcpError::MissingCredentialField {
                    credential_type: "authorized_user",
                    field: "client_secret",
                })?;
            let refresh_token =
                string("refresh_token").ok_or(GcpError::MissingCredentialField {
                    credential_type: "authorized_user",
                    field: "refresh_token",
                })?;
            Ok(GcpCredentials::AuthorizedUser {
                client_id,
                client_secret,
                refresh_token,
            })
        }
        other => Err(GcpError::UnsupportedCredentialType {
            credential_type: if other.is_empty() {
                String::from("<missing>")
            } else {
                other.to_owned()
            },
        }),
    }
}

/// `buildPayloadForJwsSign` — the assertion payload.
///
/// gtoken's exact key order (`iss, scope, aud, exp, iat`; `sub` only
/// when a subject is set, since `JSON.stringify` drops undefined).
/// `now` is injectable so vectors freeze the bytes.
#[must_use]
pub fn jwt_payload(
    iss: &str,
    scope: &str,
    now_secs: i64,
    sub: Option<&str>,
) -> serde_json::Map<String, Value> {
    let mut payload = serde_json::Map::new();
    payload.insert("iss".into(), Value::from(iss));
    payload.insert("scope".into(), Value::from(scope));
    payload.insert("aud".into(), Value::from(GOOGLE_TOKEN_URL));
    payload.insert("exp".into(), Value::from(now_secs + 3600));
    payload.insert("iat".into(), Value::from(now_secs));
    if let Some(sub) = sub {
        payload.insert("sub".into(), Value::from(sub));
    }
    payload
}

/// `getJwsSign` — the RS256-signed JWT.
///
/// Header `{"alg":"RS256"}` exactly (`jws` adds nothing else), payload
/// per [`jwt_payload`], base64url no-padding. RS256 `PKCS1v15` is
/// deterministic: the same inputs produce the same bytes.
///
/// # Errors
/// The PEM key is not a valid RSA key or signing failed.
#[cfg(feature = "http")]
pub fn jws_sign(
    iss: &str,
    scope: &str,
    pem: &str,
    now_secs: i64,
    sub: Option<&str>,
) -> Result<String, GcpError> {
    let key = jsonwebtoken::EncodingKey::from_rsa_pem(pem.as_bytes()).map_err(|error| {
        GcpError::InvalidPrivateKey {
            message: error.to_string(),
        }
    })?;
    let mut header = jsonwebtoken::Header::new(jsonwebtoken::Algorithm::RS256);
    header.kid = None;
    header.typ = None;
    header.jku = None;
    header.jwk = None;
    header.x5u = None;
    header.x5c = None;
    header.x5t = None;
    header.x5t_s256 = None;
    jsonwebtoken::encode(
        &header,
        &Value::Object(jwt_payload(iss, scope, now_secs, sub)),
        &key,
    )
    .map_err(|error| GcpError::JwtSign {
        message: error.to_string(),
    })
}

/// `URLSearchParams` — the exact form body.
///
/// Keys in insertion order, percent-encoded per the
/// `application/x-www-form-urlencoded` spec (the HTML escaping rules
/// `URLSearchParams` follows: `*` unescaped, space as `+`, the
/// unreserved set `A-Za-z0-9*-._`).
#[must_use]
pub fn url_search_params(entries: &[(&str, &str)]) -> String {
    let mut out = String::new();
    for (index, (key, value)) in entries.iter().enumerate() {
        if index > 0 {
            out.push('&');
        }
        out.push_str(&super::redact::form_encode(key));
        out.push('=');
        out.push_str(&super::redact::form_encode(value));
    }
    out
}

/// The JWT bearer grant form body (`gtoken`'s `generateRequestOptions`):
/// `grant_type` first, then `assertion`.
#[cfg(feature = "http")]
#[must_use]
pub fn jwt_bearer_form(assertion: &str) -> String {
    url_search_params(&[("grant_type", GOOGLE_GRANT_TYPE), ("assertion", assertion)])
}

/// The refresh-token grant form body in upstream's key order:
/// `refresh_token, client_id, client_secret, grant_type`.
#[cfg(feature = "http")]
#[must_use]
pub fn refresh_token_form(client_id: &str, client_secret: &str, refresh_token: &str) -> String {
    url_search_params(&[
        ("refresh_token", refresh_token),
        ("client_id", client_id),
        ("client_secret", client_secret),
        ("grant_type", "refresh_token"),
    ])
}

/// The application-default-credential auth material of one request.
///
/// The bearer token plus the quota project upstream puts on the request.
/// Neither value is cached together — the token cache owns token reuse,
/// while the quota project is resolved from the credential file and
/// effective environment on every request.
pub struct AdcAuth {
    /// The bearer token.
    pub access_token: String,
    /// `x-goog-user-project`, when the environment or credential file has one.
    pub quota_project: Option<String>,
}

impl std::fmt::Debug for AdcAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdcAuth")
            .field("access_token", &"<redacted>")
            .field("quota_project", &self.quota_project)
            .finish()
    }
}

/// A cached access token: the value plus its expiry in unix millis.
///
/// `eagerRefreshThresholdMillis` — the cached token is reused unless it
/// expires within the margin; google-auth-library's default is 5 minutes
/// (`OAuth2Client`'s `eagerRefreshThresholdMillis`, `300_000` ms).
#[derive(Clone)]
pub struct CachedToken {
    /// The bearer token.
    pub access_token: String,
    /// Expiry in unix millis (`Date.now() + expires_in * 1000`).
    pub expires_at_ms: i64,
}

impl std::fmt::Debug for CachedToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedToken")
            .field("access_token", &"<redacted>")
            .field("expires_at_ms", &self.expires_at_ms)
            .finish()
    }
}

/// The token cache keyed per credentials+scope, mirroring the library's
/// one-token-per-client caching: a token is reused unless it expires
/// within `margin_ms`.
#[derive(Default)]
pub struct TokenCache {
    entries: Mutex<std::collections::HashMap<String, CachedToken>>,
}

impl std::fmt::Debug for TokenCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenCache").finish_non_exhaustive()
    }
}

impl TokenCache {
    /// A fresh cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The cached token when still valid outside the margin.
    #[must_use]
    pub fn get(&self, key: &str, now_ms: i64, margin_ms: i64) -> Option<String> {
        self.entries.lock().ok().and_then(|entries| {
            entries.get(key).and_then(|token| {
                now_ms
                    .checked_add(margin_ms)
                    .is_some_and(|threshold| token.expires_at_ms > threshold)
                    .then(|| token.access_token.clone())
            })
        })
    }

    /// Cache a fresh token.
    pub fn insert(&self, key: &str, token: CachedToken) {
        if let Ok(mut entries) = self.entries.lock() {
            entries.insert(key.to_owned(), token);
        }
    }
}

/// The ADC file resolution and token exchange — the async half.
#[cfg(feature = "http")]
pub mod acquire {
    use std::sync::Arc;

    use serde_json::Value;
    use tokio_util::sync::CancellationToken;

    use super::{
        CachedToken, GOOGLE_TOKEN_URL, GcpCredentials, GcpError, TokenCache, VERTEX_SCOPE,
        jws_sign, jwt_bearer_form, parse_credentials, refresh_token_form,
    };
    use crate::auth::env::{Env, env_get};
    use crate::auth::file_read::FileRead;
    use crate::http::client::{HttpClient, HttpError, SendError};
    use crate::http::retry::jitter;

    /// google-auth-library's default `eagerRefreshThresholdMillis`.
    pub const EAGER_REFRESH_THRESHOLD_MS: i64 = 300_000;

    /// OAuth token JSON is small; the read uses the same order of bound as
    /// provider error bodies while failing rather than truncating success JSON.
    const MAX_TOKEN_RESPONSE_BYTES: usize = 64 * 1024;

    /// The well-known ADC path, per platform: `CLOUDSDK_CONFIG` wins
    /// everywhere, then `$HOME/.config/gcloud` on unix or `%APPDATA%\gcloud`
    /// on Windows, with `application_default_credentials.json` inside.
    #[must_use]
    pub fn well_known_adc_path(ambient_env: &dyn Env) -> Option<String> {
        let adc_file = |config_dir: &std::path::Path| {
            config_dir
                .join("application_default_credentials.json")
                .to_string_lossy()
                .into_owned()
        };
        if let Some(config_dir) = env_get(ambient_env, "CLOUDSDK_CONFIG") {
            return Some(adc_file(std::path::Path::new(&config_dir)));
        }
        #[cfg(windows)]
        {
            env_get(ambient_env, "APPDATA")
                .map(|appdata| adc_file(&std::path::Path::new(&appdata).join("gcloud")))
        }
        #[cfg(not(windows))]
        {
            env_get(ambient_env, "HOME")
                .map(|home| adc_file(&std::path::Path::new(&home).join(".config").join("gcloud")))
        }
    }

    /// Expand a leading `~/` through the injected environment.
    #[must_use]
    pub fn expand_tilde(path: &str, ambient_env: &dyn Env) -> String {
        if let Some(rest) = path.strip_prefix("~/")
            && let Some(home) = env_get(ambient_env, "HOME")
        {
            return format!("{home}/{rest}");
        }
        path.to_owned()
    }

    /// Resolve the credential file path from one effective environment.
    ///
    /// `GOOGLE_APPLICATION_CREDENTIALS` wins, then the well-known path.
    /// Unlike upstream — whose provider probes a fixed home path while its
    /// auth library reads only the process environment — ovo deliberately
    /// resolves one file for both the probe and the read.
    #[must_use]
    pub fn resolve_credentials_path(env: &dyn Env) -> Option<String> {
        if let Some(path) = env_get(env, "GOOGLE_APPLICATION_CREDENTIALS") {
            return Some(expand_tilde(&path, env));
        }
        well_known_adc_path(env)
    }

    /// Resolve the ADC auth material for one request.
    ///
    /// Load and parse the file through the host capability, reuse a cached
    /// token outside the eager-refresh margin, else run the grant. The
    /// credential path and quota project come from one effective environment.
    ///
    /// # Errors
    /// File/read/parse errors, unsupported credential types, grant errors.
    pub async fn resolve_adc(
        http: &Arc<HttpClient>,
        cache: &TokenCache,
        provider_env: Option<&serde_json::Map<String, Value>>,
        ambient_env: &Arc<dyn Env>,
        file_read: &Arc<dyn FileRead>,
        signal: &CancellationToken,
    ) -> Result<super::AdcAuth, GcpError> {
        let effective_env = provider_env.map(|provider_env| {
            crate::auth::env::OverlayEnv::new(provider_env, ambient_env.as_ref())
        });
        let env: &dyn Env = effective_env
            .as_ref()
            .map_or_else(|| ambient_env.as_ref(), |env| env);
        let path = resolve_credentials_path(env).ok_or(GcpError::CredentialsPathMissing)?;
        let read_path = path.clone();
        let reader = Arc::clone(file_read);
        // Blocking file read inside `spawn_blocking` — the census rule's
        // sanctioned shape for file I/O in async contexts. The filesystem
        // access itself is the host-injected capability.
        let bytes = tokio::task::spawn_blocking(move || reader.read_file(&read_path))
            .await
            .map_err(|error| GcpError::CredentialsRead {
                path: path.clone(),
                message: error.to_string(),
            })?
            .map_err(|error| GcpError::CredentialsRead {
                path: path.clone(),
                message: error.to_string(),
            })?;
        let text = String::from_utf8_lossy(&bytes);
        let json: Value =
            crate::json::from_str(&text).map_err(|error| GcpError::CredentialsParse {
                path: path.clone(),
                message: error.to_string(),
            })?;
        let credentials = parse_credentials(&json)?;
        let quota_project = env_get(env, "GOOGLE_CLOUD_QUOTA_PROJECT").or_else(|| {
            json.get("quota_project_id")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
        });
        let access_token = access_token_for(http, cache, &credentials, signal).await?;
        Ok(super::AdcAuth {
            access_token,
            quota_project,
        })
    }

    /// The grant for already-parsed credentials — the wire shape the
    /// vectors freeze.
    ///
    /// # Errors
    /// The signing or the token-exchange request failed.
    pub async fn access_token_for(
        http: &Arc<HttpClient>,
        cache: &TokenCache,
        credentials: &GcpCredentials,
        signal: &CancellationToken,
    ) -> Result<String, GcpError> {
        access_token_for_url(http, cache, credentials, signal, GOOGLE_TOKEN_URL).await
    }

    /// The grant against an explicit endpoint. Production calls use
    /// [`GOOGLE_TOKEN_URL`]; unit tests pass a local server.
    async fn access_token_for_url(
        http: &Arc<HttpClient>,
        cache: &TokenCache,
        credentials: &GcpCredentials,
        signal: &CancellationToken,
        token_url: &str,
    ) -> Result<String, GcpError> {
        let cache_key = cache_key(credentials);
        let now_ms = crate::stream::accumulator::wall_ms();
        if let Some(token) = cache.get(&cache_key, now_ms, EAGER_REFRESH_THRESHOLD_MS) {
            return Ok(token);
        }
        let (body, assertion) = match credentials {
            GcpCredentials::ServiceAccount {
                client_email,
                private_key,
            } => {
                let assertion =
                    jws_sign(client_email, VERTEX_SCOPE, private_key, now_ms / 1000, None)?;
                (jwt_bearer_form(&assertion), Some(assertion))
            }
            GcpCredentials::AuthorizedUser {
                client_id,
                client_secret,
                refresh_token,
            } => (
                refresh_token_form(client_id, client_secret, refresh_token),
                None,
            ),
        };
        let headers: Vec<(&str, &str)> =
            vec![("content-type", "application/x-www-form-urlencoded")];
        let response = http
            .post_json(
                token_url,
                &bytes::Bytes::from(body.into_bytes()),
                &headers,
                &crate::http::client::RequestPolicy::default(),
                signal,
                &jitter,
            )
            .await
            .map_err(|error| token_exchange_error(error, credentials, assertion.as_deref()))?;
        let bytes = bounded_token_body(response).await?;
        let text = String::from_utf8_lossy(&bytes);
        let data: Value =
            crate::json::from_str(&text).map_err(|error| GcpError::TokenResponseParse {
                message: error.to_string(),
            })?;
        // A 2xx OAuth error body is unusual, but keep the same redacted
        // shape as a refused exchange.
        if data.get("error").and_then(Value::as_str).is_some() {
            return Err(GcpError::TokenExchange {
                message: redact_credential_values(
                    oauth_error_text(&data).unwrap_or_else(|| String::from("OAuth error")),
                    credentials,
                    assertion.as_deref(),
                ),
            });
        }
        let access_token = data
            .get("access_token")
            .and_then(Value::as_str)
            .filter(|token| !token.is_empty())
            .ok_or(GcpError::TokenResponseMissingAccessToken)?;
        let expires_in_value = data.get("expires_in").and_then(Value::as_i64);
        if expires_in_value.is_some_and(|expires_in| expires_in <= 0) {
            return Err(GcpError::TokenResponseExpired);
        }
        let expires_in = expires_in_value.unwrap_or_default();
        cache.insert(
            &cache_key,
            CachedToken {
                access_token: access_token.to_owned(),
                expires_at_ms: crate::stream::accumulator::wall_ms()
                    .saturating_add(expires_in.saturating_mul(1000)),
            },
        );
        Ok(access_token.to_owned())
    }

    /// Collect a successful token response through the response byte
    /// ceiling instead of buffering it without a bound.
    async fn bounded_token_body(response: reqwest::Response) -> Result<bytes::Bytes, GcpError> {
        use futures::StreamExt as _;

        let limit = MAX_TOKEN_RESPONSE_BYTES;
        let mut stream = response.bytes_stream();
        let mut body = bytes::BytesMut::new();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|error| GcpError::TokenResponseRead {
                message: error.to_string(),
            })?;
            if body.len().saturating_add(chunk.len()) > limit {
                return Err(GcpError::TokenResponseTooLarge { limit });
            }
            body.extend_from_slice(&chunk);
        }
        Ok(body.freeze())
    }

    /// The error for a refused or failed token POST. An OAuth JSON body
    /// keeps the `Error code <error>[: description][ - uri]` shape of
    /// google-auth-library; any other body keeps the crate's normalized
    /// provider-error text. Either way credential material is redacted.
    fn token_exchange_error(
        error: SendError,
        credentials: &GcpCredentials,
        assertion: Option<&str>,
    ) -> GcpError {
        let message = match error {
            SendError::Provider(provider) => {
                oauth_error_response_text(&provider).unwrap_or(provider.message)
            }
            other => other.to_string(),
        };
        GcpError::TokenExchange {
            message: redact_credential_values(message, credentials, assertion),
        }
    }

    fn oauth_error_response_text(error: &HttpError) -> Option<String> {
        let body = error.body.as_deref()?;
        let data: Value = crate::json::from_str(body).ok()?;
        oauth_error_text(&data)
    }

    fn oauth_error_text(data: &Value) -> Option<String> {
        let code = data.get("error").and_then(Value::as_str)?;
        let mut message = format!("Error code {code}");
        if let Some(description) = data.get("error_description").and_then(Value::as_str) {
            message.push_str(": ");
            message.push_str(description);
        }
        if let Some(uri) = data.get("error_uri").and_then(Value::as_str) {
            message.push_str(" - ");
            message.push_str(uri);
        }
        Some(message)
    }

    /// Replace exact and form-encoded occurrences of the credential
    /// material that went into the token request. OAuth errors sometimes
    /// echo request parameters; the cache key and `Debug` output never
    /// carry them either.
    fn redact_credential_values(
        text: String,
        credentials: &GcpCredentials,
        assertion: Option<&str>,
    ) -> String {
        let mut secrets: Vec<String> = match credentials {
            GcpCredentials::ServiceAccount {
                client_email,
                private_key,
            } => {
                vec![client_email.clone(), private_key.clone()]
            }
            GcpCredentials::AuthorizedUser {
                client_id,
                client_secret,
                refresh_token,
            } => {
                vec![
                    client_id.clone(),
                    client_secret.clone(),
                    refresh_token.clone(),
                ]
            }
        };
        if let Some(assertion) = assertion {
            secrets.push(assertion.to_owned());
        }
        crate::auth::redact::redact_secret_values(text, secrets.iter().map(String::as_str))
    }

    /// The cache key of one credential grant, stable across token
    /// acquisitions without exposing key material.
    pub(crate) fn cache_key(credentials: &GcpCredentials) -> String {
        match credentials {
            GcpCredentials::ServiceAccount {
                client_email,
                private_key,
            } => {
                format!(
                    "sa:{client_email}:{VERTEX_SCOPE}:{}",
                    key_fingerprint(private_key)
                )
            }
            GcpCredentials::AuthorizedUser {
                client_id,
                refresh_token,
                ..
            } => {
                format!("au:{client_id}:{}", key_fingerprint(refresh_token))
            }
        }
    }

    /// A short stable fingerprint of the key material for the cache key —
    /// not a security boundary, just cache identity.
    fn key_fingerprint(secret: &str) -> String {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for byte in secret.bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        format!("{hash:016x}")
    }

    #[cfg(test)]
    #[expect(clippy::panic, reason = "test assertions fail by panicking")]
    mod tests {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        use super::*;
        use crate::auth::env::MapEnv;
        use crate::auth::file_read::MapFileRead;
        use crate::http::client::HttpClientConfig;

        fn http() -> Arc<HttpClient> {
            Arc::new(HttpClient::new(HttpClientConfig::default()))
        }

        fn authorized_user() -> GcpCredentials {
            GcpCredentials::AuthorizedUser {
                client_id: String::from("client-id"),
                client_secret: String::from("client-secret-value"),
                refresh_token: String::from("refresh-token-value"),
            }
        }

        #[test]
        fn token_cache_expiry_arithmetic_does_not_overflow() {
            let cache = TokenCache::new();
            cache.insert(
                "min",
                CachedToken {
                    access_token: String::from("expired"),
                    expires_at_ms: i64::MIN,
                },
            );
            assert!(cache.get("min", 1, EAGER_REFRESH_THRESHOLD_MS).is_none());
            cache.insert(
                "max",
                CachedToken {
                    access_token: String::from("fresh"),
                    expires_at_ms: i64::MAX,
                },
            );
            assert!(cache.get("max", 1, EAGER_REFRESH_THRESHOLD_MS).is_some());
        }

        #[test]
        fn adc_auth_debug_redacts_the_access_token() {
            let auth = crate::auth::gcp::AdcAuth {
                access_token: String::from("secret-access-token"),
                quota_project: Some(String::from("quota-project")),
            };
            let debug = format!("{auth:?}");
            assert!(debug.contains("<redacted>"), "{debug}");
            assert!(debug.contains("quota-project"), "{debug}");
            assert!(!debug.contains("secret-access-token"), "{debug}");
        }

        #[tokio::test]
        async fn resolve_adc_reads_path_and_quota_from_one_effective_env() {
            let credential_json = serde_json::json!({
                "type": "authorized_user",
                "client_id": "client-id",
                "client_secret": "client-secret-value",
                "refresh_token": "refresh-token-value",
                "quota_project_id": "file-quota",
            });
            let credentials = parse_credentials(&credential_json)
                .unwrap_or_else(|error| panic!("credentials: {error}"));
            let cache = TokenCache::new();
            cache.insert(
                &cache_key(&credentials),
                CachedToken {
                    access_token: String::from("fixture-access-token"),
                    expires_at_ms: crate::stream::accumulator::wall_ms() + 3_600_000,
                },
            );
            let mut overlay = serde_json::Map::new();
            overlay.insert(
                String::from("GOOGLE_APPLICATION_CREDENTIALS"),
                Value::from("/overlay/adc.json"),
            );
            overlay.insert(
                String::from("GOOGLE_CLOUD_QUOTA_PROJECT"),
                Value::from("overlay-quota"),
            );
            let ambient: Arc<dyn Env> = Arc::new(MapEnv::new([
                (
                    String::from("GOOGLE_APPLICATION_CREDENTIALS"),
                    String::from("/ambient/adc.json"),
                ),
                (
                    String::from("GOOGLE_CLOUD_QUOTA_PROJECT"),
                    String::from("ambient-quota"),
                ),
            ]));
            let files: Arc<dyn FileRead> = Arc::new(MapFileRead::new([(
                String::from("/overlay/adc.json"),
                credential_json.to_string().into_bytes(),
            )]));
            let auth = resolve_adc(
                &http(),
                &cache,
                Some(&overlay),
                &ambient,
                &files,
                &CancellationToken::new(),
            )
            .await
            .unwrap_or_else(|error| panic!("resolve adc: {error}"));
            assert_eq!(auth.access_token, "fixture-access-token");
            assert_eq!(auth.quota_project.as_deref(), Some("overlay-quota"));
        }

        #[test]
        fn cloudsdk_config_overrides_the_well_known_adc_directory() {
            let env = MapEnv::new([(
                String::from("CLOUDSDK_CONFIG"),
                String::from("/virtual/gcloud-config"),
            )]);
            assert_eq!(
                well_known_adc_path(&env).unwrap_or_default(),
                std::path::Path::new("/virtual/gcloud-config")
                    .join("application_default_credentials.json")
                    .to_string_lossy()
            );
        }

        #[tokio::test]
        async fn missing_credential_file_is_a_typed_error() {
            let files: Arc<dyn FileRead> = Arc::new(MapFileRead::new([]));
            let env: Arc<dyn Env> = Arc::new(MapEnv::new([(
                String::from("GOOGLE_APPLICATION_CREDENTIALS"),
                String::from("/missing/adc.json"),
            )]));
            let error = resolve_adc(
                &http(),
                &TokenCache::new(),
                None,
                &env,
                &files,
                &CancellationToken::new(),
            )
            .await
            .unwrap_err();
            assert!(
                matches!(error, GcpError::CredentialsRead { .. }),
                "expected CredentialsRead, got {error:?}"
            );
            assert!(error.to_string().contains("/missing/adc.json"));
        }

        #[tokio::test]
        async fn refresh_refusal_is_typed_and_redacts_credentials() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/token"))
                .respond_with(ResponseTemplate::new(400).set_body_json(serde_json::json!({
                    "error": "invalid_grant",
                    "error_description": "refused refresh-token-value for client-secret-value"
                })))
                .mount(&server)
                .await;
            let error = access_token_for_url(
                &http(),
                &TokenCache::new(),
                &authorized_user(),
                &CancellationToken::new(),
                &format!("{}/token", server.uri()),
            )
            .await
            .unwrap_err();
            assert!(
                matches!(error, GcpError::TokenExchange { .. }),
                "expected TokenExchange, got {error:?}"
            );
            let text = error.to_string();
            assert!(text.contains("invalid_grant"), "{text}");
            assert!(!text.contains("refresh-token-value"), "{text}");
            assert!(!text.contains("client-secret-value"), "{text}");
        }

        #[tokio::test]
        async fn non_json_token_error_body_is_typed_and_redacted() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/token"))
                .respond_with(
                    ResponseTemplate::new(500)
                        .set_body_string("not json refresh-token-value")
                        .insert_header("content-type", "text/plain"),
                )
                .mount(&server)
                .await;
            let error = access_token_for_url(
                &http(),
                &TokenCache::new(),
                &authorized_user(),
                &CancellationToken::new(),
                &format!("{}/token", server.uri()),
            )
            .await
            .unwrap_err();
            assert!(
                matches!(error, GcpError::TokenExchange { .. }),
                "expected TokenExchange, got {error:?}"
            );
            assert!(!error.to_string().contains("refresh-token-value"));
        }

        #[tokio::test]
        async fn non_json_successful_token_response_is_a_typed_error() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/token"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_string("not json")
                        .insert_header("content-type", "text/plain"),
                )
                .mount(&server)
                .await;
            let error = access_token_for_url(
                &http(),
                &TokenCache::new(),
                &authorized_user(),
                &CancellationToken::new(),
                &format!("{}/token", server.uri()),
            )
            .await
            .unwrap_err();
            assert!(
                matches!(error, GcpError::TokenResponseParse { .. }),
                "expected TokenResponseParse, got {error:?}"
            );
        }

        #[tokio::test]
        async fn oversized_successful_token_response_is_rejected() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/token"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_bytes(vec![b'x'; MAX_TOKEN_RESPONSE_BYTES + 1])
                        .insert_header("content-type", "application/json"),
                )
                .mount(&server)
                .await;
            let error = access_token_for_url(
                &http(),
                &TokenCache::new(),
                &authorized_user(),
                &CancellationToken::new(),
                &format!("{}/token", server.uri()),
            )
            .await
            .unwrap_err();
            assert!(
                matches!(error, GcpError::TokenResponseTooLarge { .. }),
                "expected a typed overflow error, got {error:?}"
            );
        }

        async fn assert_expired_token_response_is_rejected(expires_in: i64) {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/token"))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "access_token": "expired-access-token",
                    "expires_in": expires_in
                })))
                .mount(&server)
                .await;
            let result = access_token_for_url(
                &http(),
                &TokenCache::new(),
                &authorized_user(),
                &CancellationToken::new(),
                &format!("{}/token", server.uri()),
            )
            .await;
            assert!(
                matches!(result, Err(GcpError::TokenResponseExpired)),
                "expires_in {expires_in} must be a typed error: {result:?}"
            );
        }

        #[tokio::test]
        async fn expired_successful_token_response_is_rejected() {
            assert_expired_token_response_is_rejected(0).await;
            assert_expired_token_response_is_rejected(-30).await;
        }

        #[tokio::test]
        async fn token_inside_the_refresh_margin_is_refreshed() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/token"))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "access_token": "fresh-access-token",
                    "expires_in": 3600
                })))
                .mount(&server)
                .await;
            let cache = TokenCache::new();
            let key = format!("au:client-id:{}", key_fingerprint("refresh-token-value"));
            cache.insert(
                &key,
                CachedToken {
                    access_token: String::from("stale-access-token"),
                    // Expires within the eager-refresh margin.
                    expires_at_ms: crate::stream::accumulator::wall_ms()
                        + EAGER_REFRESH_THRESHOLD_MS
                        - 1,
                },
            );
            let token = access_token_for_url(
                &http(),
                &cache,
                &authorized_user(),
                &CancellationToken::new(),
                &format!("{}/token", server.uri()),
            )
            .await
            .unwrap_or_else(|error| panic!("token exchange: {error}"));
            assert_eq!(token, "fresh-access-token");
        }
    }
}

#[cfg(feature = "http")]
pub use acquire::resolve_adc;
