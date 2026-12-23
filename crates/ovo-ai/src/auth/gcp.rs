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
#[derive(Clone, Debug, PartialEq, Eq)]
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

/// Parse a credentials file's JSON. Errors name the type like A5 demands:
/// every type other than the two ported ones is a typed error.
///
/// # Errors
/// The file is not one of the two ported types or misses their fields.
pub fn parse_credentials(json: &Value) -> Result<GcpCredentials, String> {
    let credential_type = json.get("type").and_then(Value::as_str).unwrap_or_default();
    let string = |key: &str| {
        json.get(key)
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    };
    match credential_type {
        "service_account" => {
            let client_email = string("client_email")
                .ok_or_else(|| String::from("service_account credentials missing client_email"))?;
            let private_key = string("private_key")
                .ok_or_else(|| String::from("service_account credentials missing private_key"))?;
            Ok(GcpCredentials::ServiceAccount {
                client_email,
                private_key,
            })
        }
        "authorized_user" => {
            let client_id = string("client_id")
                .ok_or_else(|| String::from("authorized_user credentials missing client_id"))?;
            let client_secret = string("client_secret")
                .ok_or_else(|| String::from("authorized_user credentials missing client_secret"))?;
            let refresh_token = string("refresh_token")
                .ok_or_else(|| String::from("authorized_user credentials missing refresh_token"))?;
            Ok(GcpCredentials::AuthorizedUser {
                client_id,
                client_secret,
                refresh_token,
            })
        }
        other => Err(format!(
            "Unsupported Google credential type: {}",
            if other.is_empty() { "<missing>" } else { other }
        )),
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
) -> Result<String, String> {
    let key = jsonwebtoken::EncodingKey::from_rsa_pem(pem.as_bytes())
        .map_err(|error| format!("Invalid service account private key: {error}"))?;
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
    .map_err(|error| format!("Could not sign the service account JWT: {error}"))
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
        out.push_str(&percent_encode_form(key));
        out.push('=');
        out.push_str(&percent_encode_form(value));
    }
    out
}

/// One uppercase hex digit of a nibble (0–15).
fn hex_digit(nibble: u8) -> char {
    if nibble < 10 {
        char::from(b'0' + nibble)
    } else {
        char::from(b'A' + nibble - 10)
    }
}

fn percent_encode_form(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'*' | b'-' | b'.' | b'_' => {
                out.push(char::from(byte));
            }
            b' ' => out.push('+'),
            _ => {
                out.push('%');
                out.push(hex_digit(byte >> 4));
                out.push(hex_digit(byte & 0xF));
            }
        }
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

/// A cached access token: the value plus its expiry in unix millis.
///
/// `eagerRefreshThresholdMillis` — the cached token is reused unless it
/// expires within the margin; google-auth-library's default is 5 minutes
/// (`OAuth2Client`'s `eagerRefreshThresholdMillis`, `300_000` ms).
#[derive(Clone, Debug)]
pub struct CachedToken {
    /// The bearer token.
    pub access_token: String,
    /// Expiry in unix millis (`Date.now() + expires_in * 1000`).
    pub expires_at_ms: i64,
}

/// The token cache keyed per credentials+scope, mirroring the library's
/// one-token-per-client caching: a token is reused unless it expires
/// within `margin_ms`.
#[derive(Debug, Default)]
pub struct TokenCache {
    entries: Mutex<std::collections::HashMap<String, CachedToken>>,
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
                (token.expires_at_ms - now_ms > margin_ms).then(|| token.access_token.clone())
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
        CachedToken, GOOGLE_TOKEN_URL, GcpCredentials, TokenCache, VERTEX_SCOPE, jws_sign,
        jwt_bearer_form, parse_credentials, refresh_token_form,
    };
    use crate::http::client::HttpClient;
    use crate::http::retry::jitter;

    /// google-auth-library's default `eagerRefreshThresholdMillis`.
    pub const EAGER_REFRESH_THRESHOLD_MS: i64 = 300_000;

    /// The well-known ADC path with `~` expanded, per platform:
    /// `$HOME/.config/gcloud/application_default_credentials.json` on unix,
    /// `%APPDATA%\gcloud\application_default_credentials.json` on Windows.
    #[must_use]
    pub fn well_known_adc_path() -> Option<String> {
        #[cfg(windows)]
        {
            std::env::var("APPDATA")
                .ok()
                .map(|appdata| format!("{appdata}\\gcloud\\application_default_credentials.json"))
        }
        #[cfg(not(windows))]
        {
            std::env::var("HOME")
                .ok()
                .map(|home| format!("{home}/.config/gcloud/application_default_credentials.json"))
        }
    }

    /// Expand a leading `~/` like upstream's path handling.
    #[must_use]
    pub fn expand_tilde(path: &str) -> String {
        if let Some(rest) = path.strip_prefix("~/")
            && let Ok(home) = std::env::var("HOME")
        {
            return format!("{home}/{rest}");
        }
        path.to_owned()
    }

    /// The credential file path resolution: `GOOGLE_APPLICATION_CREDENTIALS`
    /// (option env first, then process env), then the well-known path.
    #[must_use]
    pub fn resolve_credentials_path(
        env: Option<&serde_json::Map<String, Value>>,
    ) -> Option<String> {
        if let Some(path) =
            crate::api::google_vertex::env_value("GOOGLE_APPLICATION_CREDENTIALS", env)
        {
            return Some(expand_tilde(&path));
        }
        well_known_adc_path()
    }

    /// Acquire an access token for the resolved ADC credentials: load and
    /// parse the file, reuse a cached token outside the eager-refresh
    /// margin, else run the grant through the shared client.
    ///
    /// # Errors
    /// File/read/parse errors, unsupported credential types, grant errors.
    pub async fn access_token(
        http: &Arc<HttpClient>,
        cache: &TokenCache,
        options: &crate::api::google_vertex::GoogleVertexOptions,
        signal: &CancellationToken,
    ) -> Result<String, String> {
        let path = resolve_credentials_path(options.env.as_ref()).ok_or_else(|| {
            String::from("Could not determine the Google application default credentials path")
        })?;
        let read_path = path.clone();
        // Blocking file read inside `spawn_blocking` — the census rule's
        // sanctioned shape for file I/O in async contexts.
        let bytes = tokio::task::spawn_blocking(move || std::fs::read(&read_path))
            .await
            .map_err(|error| format!("Could not read the Google credentials file {path}: {error}"))?
            .map_err(|error| {
                format!("Could not read the Google credentials file {path}: {error}")
            })?;
        let text = String::from_utf8_lossy(&bytes);
        let json: Value = crate::json::from_str(&text).map_err(|error| {
            format!("Could not parse the Google credentials file {path}: {error}")
        })?;
        let credentials = parse_credentials(&json)?;
        access_token_for(http, cache, &credentials, signal).await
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
    ) -> Result<String, String> {
        let cache_key = match credentials {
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
                format!("au:{client_id}:{refresh_token}")
            }
        };
        let now_ms = crate::stream::accumulator::wall_ms();
        if let Some(token) = cache.get(&cache_key, now_ms, EAGER_REFRESH_THRESHOLD_MS) {
            return Ok(token);
        }
        let (body, cache_key) = match credentials {
            GcpCredentials::ServiceAccount {
                client_email,
                private_key,
            } => {
                let assertion =
                    jws_sign(client_email, VERTEX_SCOPE, private_key, now_ms / 1000, None)?;
                (jwt_bearer_form(&assertion), cache_key)
            }
            GcpCredentials::AuthorizedUser {
                client_id,
                client_secret,
                refresh_token,
            } => (
                refresh_token_form(client_id, client_secret, refresh_token),
                cache_key,
            ),
        };
        let headers: Vec<(&str, &str)> =
            vec![("content-type", "application/x-www-form-urlencoded")];
        let response = http
            .post_json(
                GOOGLE_TOKEN_URL,
                &bytes::Bytes::from(body.into_bytes()),
                &headers,
                &crate::http::client::RequestPolicy::default(),
                signal,
                &jitter,
            )
            .await
            .map_err(|error| format!("Could not fetch the Google access token: {error}"))?;
        let bytes = response
            .bytes()
            .await
            .map_err(|error| format!("Could not read the Google token response: {error}"))?;
        let text = String::from_utf8_lossy(&bytes);
        let data: Value = crate::json::from_str(&text)
            .map_err(|error| format!("Could not parse the Google token response: {error}"))?;
        // gtoken surfaces `<error>: <error_description>` for an error body.
        if let Some(error) = data.get("error").and_then(Value::as_str) {
            let description = data
                .get("error_description")
                .and_then(Value::as_str)
                .unwrap_or_default();
            return Err(format!("{error}: {description}"));
        }
        let access_token = data
            .get("access_token")
            .and_then(Value::as_str)
            .filter(|token| !token.is_empty())
            .ok_or_else(|| String::from("The Google token response carried no access_token"))?;
        let expires_in = data
            .get("expires_in")
            .and_then(Value::as_i64)
            .unwrap_or_default();
        cache.insert(
            &cache_key,
            CachedToken {
                access_token: access_token.to_owned(),
                expires_at_ms: crate::stream::accumulator::wall_ms() + expires_in * 1000,
            },
        );
        Ok(access_token.to_owned())
    }

    /// A short stable fingerprint of the key material for the cache key —
    /// not a security boundary, just cache identity.
    fn key_fingerprint(pem: &str) -> String {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for byte in pem.bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        format!("{hash:016x}")
    }
}

#[cfg(feature = "http")]
pub use acquire::access_token;
