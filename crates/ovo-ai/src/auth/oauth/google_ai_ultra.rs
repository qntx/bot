// Ported from earendil-works/pi packages/ai/src/auth/oauth/google-ai-ultra.ts (MIT).
//! Google AI Ultra OAuth flow with PKCE, loopback redirect, and ES256 `DPoP` (RFC 9449).
//!
//! No installed-app credentials are bundled; callers inject their own
//! [`GoogleAiUltraClient`] credentials.

use std::sync::Arc;
use std::time::Duration;

use aws_lc_rs::digest::{SHA256, digest};
use aws_lc_rs::encoding::AsBigEndian as _;
use aws_lc_rs::rand::SystemRandom;
use aws_lc_rs::signature::{ECDSA_P256_SHA256_FIXED_SIGNING, EcdsaKeyPair, KeyPair as _};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use secrecy::{ExposeSecret as _, SecretString};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::callback_server::{
    CallbackOrManual, CallbackParams, CallbackServer, CallbackServerOptions,
    wait_for_callback_or_manual_input,
};
use super::pkce::{generate_pkce, random_base64url};
use super::{OAUTH_REQUEST_TIMEOUT, oauth_error, post_form, safe_error_detail};
use crate::auth::resolve::{AuthClock, OAuthAuth};
use crate::auth::types::{AuthEvent, AuthInfoLink, AuthInteraction, ModelAuth, OAuthCredential};
use crate::http::client::HttpClient;
use crate::http::retry::parse_http_date_ms;

const AUTHORIZE_URL: &str = "https://accounts.google.com/o/oauth2/v2/auth";
const TOKEN_URL: &str = "https://oauth2.googleapis.com/token";
const QUOTA_SCOPE: &str = "https://www.googleapis.com/auth/generative-language.peruserquota";
const SCOPES: &str =
    "openid email profile https://www.googleapis.com/auth/generative-language.peruserquota";
const CALLBACK_PATH: &str = "/oauth2callback";
const CALLBACK_TIMEOUT: Duration = Duration::from_mins(10);
const SIGN_IN_AGAIN: &str =
    "Your Google AI Ultra plan sign-in is no longer valid. Run /login to sign in again.";
const UNPAID_SERVICES_TERMS_URL: &str = "https://ai.google.dev/gemini-api/terms#unpaid-services";
const DEFAULT_EXPIRES_IN_SECONDS: f64 = 3599.0;

/// Caller-supplied Google OAuth desktop-app client credentials.
#[derive(Clone)]
pub struct GoogleAiUltraClient {
    /// Approved OAuth client ID.
    pub client_id: String,
    /// Approved OAuth client secret (redacted in `Debug`).
    pub client_secret: SecretString,
}

impl std::fmt::Debug for GoogleAiUltraClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GoogleAiUltraClient")
            .field("client_id", &self.client_id)
            .field("client_secret", &"<redacted>")
            .finish()
    }
}

/// Endpoint configuration for Google AI Ultra OAuth (loopback-overridable in tests).
#[derive(Clone, Debug)]
pub struct GoogleAiUltraEndpoints {
    /// Google OAuth authorize endpoint.
    pub authorize_url: String,
    /// Google OAuth token endpoint (also used as `DPoP` `htu`).
    pub token_url: String,
}

impl Default for GoogleAiUltraEndpoints {
    fn default() -> Self {
        Self {
            authorize_url: AUTHORIZE_URL.to_owned(),
            token_url: TOKEN_URL.to_owned(),
        }
    }
}

/// Build the Google AI Ultra [`OAuthAuth`] for the caller's client credentials.
#[must_use]
pub fn google_ai_ultra_oauth(
    http: &Arc<HttpClient>,
    client: GoogleAiUltraClient,
    clock: &AuthClock,
) -> OAuthAuth {
    google_ai_ultra_oauth_with_endpoints(http, client, clock, GoogleAiUltraEndpoints::default())
}

/// Build the Google AI Ultra [`OAuthAuth`] with custom endpoints (for tests).
#[must_use]
pub fn google_ai_ultra_oauth_with_endpoints(
    http: &Arc<HttpClient>,
    client: GoogleAiUltraClient,
    clock: &AuthClock,
    endpoints: GoogleAiUltraEndpoints,
) -> OAuthAuth {
    OAuthAuth {
        name: String::from("Google AI Ultra plan"),
        is_subscription: true,
        login_label: Some(String::from("Sign in with Google (AI Ultra)")),
        signed_in_label: Some(String::from("Google AI Ultra plan connected")),
        login: Some({
            let http = Arc::clone(http);
            let client = client.clone();
            let clock = Arc::clone(clock);
            let endpoints = endpoints.clone();
            Arc::new(move |interaction, _options| {
                let http = Arc::clone(&http);
                let client = client.clone();
                let clock = Arc::clone(&clock);
                let endpoints = endpoints.clone();
                Box::pin(async move {
                    login_google_ultra(&http, &client, &clock, &endpoints, interaction).await
                })
            })
        }),
        refresh: {
            let http = Arc::clone(http);
            let clock = Arc::clone(clock);
            Arc::new(move |credential, signal| {
                let http = Arc::clone(&http);
                let client = client.clone();
                let clock = Arc::clone(&clock);
                let endpoints = endpoints.clone();
                Box::pin(async move {
                    refresh_google_ultra(
                        &http,
                        &client,
                        &clock,
                        &endpoints.token_url,
                        &credential,
                        &signal,
                    )
                    .await
                })
            })
        },
        to_auth: Arc::new(|credential| {
            let bearer = format!("Bearer {}", credential.access.expose_secret());
            Box::pin(async move {
                let mut headers = Map::new();
                headers.insert(String::from("Authorization"), Value::from(bearer));
                Ok(ModelAuth {
                    headers: Some(headers),
                    ..ModelAuth::default()
                })
            })
        }),
    }
}

#[derive(Clone)]
struct DpopJwk {
    x: String,
    y: String,
    d: String,
}

impl DpopJwk {
    fn generate() -> Result<(Self, EcdsaKeyPair), crate::models_error::ModelsError> {
        let key_pair = EcdsaKeyPair::generate(&ECDSA_P256_SHA256_FIXED_SIGNING)
            .map_err(|_| oauth_error("Failed to generate DPoP key"))?;
        let pub_bytes = key_pair.public_key().as_ref();
        if pub_bytes.len() != 65 || pub_bytes.first() != Some(&0x04) {
            return Err(oauth_error("Failed to export DPoP public key"));
        }
        let priv_bytes = key_pair
            .private_key()
            .as_be_bytes()
            .map_err(|_| oauth_error("Failed to export DPoP private key"))?;
        let (Some(x), Some(y)) = (pub_bytes.get(1..33), pub_bytes.get(33..65)) else {
            return Err(oauth_error("Failed to export DPoP public key"));
        };
        let d_raw = priv_bytes.as_ref();
        let d_padded = match d_raw.len().cmp(&32) {
            std::cmp::Ordering::Equal => d_raw.to_vec(),
            std::cmp::Ordering::Less => {
                let mut padded = vec![0_u8; 32];
                if let Some(tail) = padded.get_mut(32 - d_raw.len()..) {
                    tail.copy_from_slice(d_raw);
                }
                padded
            }
            std::cmp::Ordering::Greater => {
                return Err(oauth_error("Failed to export DPoP private key"));
            }
        };
        let jwk = Self {
            x: URL_SAFE_NO_PAD.encode(x),
            y: URL_SAFE_NO_PAD.encode(y),
            d: URL_SAFE_NO_PAD.encode(d_padded),
        };
        Ok((jwk, key_pair))
    }

    fn from_credential(
        credential: &OAuthCredential,
    ) -> Result<(Self, EcdsaKeyPair), crate::models_error::ModelsError> {
        let obj = credential
            .extra
            .get("dpopKey")
            .and_then(Value::as_object)
            .ok_or_else(|| oauth_error(SIGN_IN_AGAIN))?;
        let kty = obj.get("kty").and_then(Value::as_str);
        let crv = obj.get("crv").and_then(Value::as_str);
        let x = obj.get("x").and_then(Value::as_str);
        let y = obj.get("y").and_then(Value::as_str);
        let d = obj.get("d").and_then(Value::as_str);
        let (Some("EC"), Some("P-256"), Some(x), Some(y), Some(d)) = (kty, crv, x, y, d) else {
            return Err(oauth_error(SIGN_IN_AGAIN));
        };
        let x_bytes = URL_SAFE_NO_PAD
            .decode(x)
            .map_err(|_| oauth_error(SIGN_IN_AGAIN))?;
        let y_bytes = URL_SAFE_NO_PAD
            .decode(y)
            .map_err(|_| oauth_error(SIGN_IN_AGAIN))?;
        let d_bytes = URL_SAFE_NO_PAD
            .decode(d)
            .map_err(|_| oauth_error(SIGN_IN_AGAIN))?;
        if x_bytes.len() != 32 || y_bytes.len() != 32 || d_bytes.len() != 32 {
            return Err(oauth_error(SIGN_IN_AGAIN));
        }
        let mut public_uncompressed = Vec::with_capacity(65);
        public_uncompressed.push(0x04);
        public_uncompressed.extend_from_slice(&x_bytes);
        public_uncompressed.extend_from_slice(&y_bytes);
        let key_pair = EcdsaKeyPair::from_private_key_and_public_key(
            &ECDSA_P256_SHA256_FIXED_SIGNING,
            &d_bytes,
            &public_uncompressed,
        )
        .map_err(|_| oauth_error(SIGN_IN_AGAIN))?;
        Ok((
            Self {
                x: x.to_owned(),
                y: y.to_owned(),
                d: d.to_owned(),
            },
            key_pair,
        ))
    }

    fn to_value(&self) -> Value {
        serde_json::json!({
            "kty": "EC",
            "crv": "P-256",
            "x": self.x,
            "y": self.y,
            "d": self.d,
        })
    }

    fn sign_proof(
        &self,
        key_pair: &EcdsaKeyPair,
        token_url: &str,
        jti: &str,
        nonce: Option<&str>,
        iat_seconds: i64,
    ) -> Result<String, crate::models_error::ModelsError> {
        let header = serde_json::json!({
            "typ": "dpop+jwt",
            "alg": "ES256",
            "jwk": {
                "kty": "EC",
                "crv": "P-256",
                "x": self.x,
                "y": self.y,
            }
        });
        let mut payload_map = Map::new();
        payload_map.insert(String::from("jti"), Value::from(jti));
        if let Some(nonce) = nonce {
            payload_map.insert(String::from("nonce"), Value::from(nonce));
        }
        payload_map.insert(String::from("htm"), Value::from("POST"));
        payload_map.insert(String::from("htu"), Value::from(token_url));
        payload_map.insert(String::from("iat"), Value::from(iat_seconds));
        let header_json = crate::json::to_vec(&header)
            .map_err(|_| oauth_error("Failed to encode DPoP header"))?;
        let payload_json = crate::json::to_vec(&Value::Object(payload_map))
            .map_err(|_| oauth_error("Failed to encode DPoP payload"))?;
        let signing_input = format!(
            "{}.{}",
            URL_SAFE_NO_PAD.encode(header_json),
            URL_SAFE_NO_PAD.encode(payload_json)
        );
        let rng = SystemRandom::new();
        let signature = key_pair
            .sign(&rng, signing_input.as_bytes())
            .map_err(|_| oauth_error("Failed to sign DPoP proof"))?;
        Ok(format!(
            "{signing_input}.{}",
            URL_SAFE_NO_PAD.encode(signature.as_ref())
        ))
    }
}

struct TokenResponse {
    status: u16,
    body: Map<String, Value>,
    nonce: Option<String>,
    server_time_seconds: Option<i64>,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Unix seconds fit comfortably in i64"
)]
fn clock_seconds(clock: &AuthClock) -> i64 {
    (clock() / 1000.0).floor() as i64
}

async fn post_token(
    http: &Arc<HttpClient>,
    token_url: &str,
    client: &GoogleAiUltraClient,
    params: &[(&str, &str)],
    dpop_proof: &str,
    secrets: &[&str],
    signal: &CancellationToken,
) -> Result<TokenResponse, crate::models_error::ModelsError> {
    let client_secret = client.client_secret.expose_secret();
    let mut all_params = Vec::with_capacity(params.len() + 2);
    all_params.extend_from_slice(params);
    all_params.push(("client_id", client.client_id.as_str()));
    all_params.push(("client_secret", client_secret));
    let mut all_secrets = Vec::with_capacity(secrets.len() + 2);
    all_secrets.extend_from_slice(secrets);
    all_secrets.push(client_secret);
    all_secrets.push(dpop_proof);
    let response = post_form(
        http,
        token_url,
        &all_params,
        &[("dpop", dpop_proof)],
        &all_secrets,
        OAUTH_REQUEST_TIMEOUT,
        signal,
    )
    .await?;
    let nonce = response
        .header_str("dpop-nonce")
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let server_time_seconds = response
        .header_str("date")
        .and_then(parse_http_date_ms)
        .map(|ms| ms.div_euclid(1000));
    let body = response.json_object().unwrap_or_else(|| {
        let mut map = Map::new();
        map.insert(
            String::from("error"),
            Value::from(format!("HTTP {}", response.status)),
        );
        map
    });
    Ok(TokenResponse {
        status: response.status,
        body,
        nonce,
        server_time_seconds,
    })
}

fn check_id_token(
    id_token: Option<&str>,
    expected_nonce: &str,
    expected_client_id: &str,
    clock: &AuthClock,
) -> Result<(), crate::models_error::ModelsError> {
    let token = id_token
        .filter(|s| !s.is_empty())
        .ok_or_else(|| oauth_error("Google sign-in returned no ID token"))?;
    let payload_b64 = token
        .split('.')
        .nth(1)
        .ok_or_else(|| oauth_error("Google sign-in returned an ID token that failed validation"))?;
    let payload_bytes = URL_SAFE_NO_PAD
        .decode(payload_b64.trim_end_matches('='))
        .map_err(|_| oauth_error("Google sign-in returned an ID token that failed validation"))?;
    let claims: Map<String, Value> = serde_json::from_slice(&payload_bytes)
        .map_err(|_| oauth_error("Google sign-in returned an ID token that failed validation"))?;
    let issuer_ok = matches!(
        claims.get("iss").and_then(Value::as_str),
        Some("https://accounts.google.com" | "accounts.google.com")
    );
    let aud_ok = claims.get("aud").and_then(Value::as_str) == Some(expected_client_id);
    let nonce_ok = claims.get("nonce").and_then(Value::as_str) == Some(expected_nonce);
    let exp_ms = claims.get("exp").and_then(Value::as_f64).unwrap_or(0.0) * 1000.0;
    let not_expired = exp_ms > clock() - 60_000.0;
    if !issuer_ok || !aud_ok || !nonce_ok || !not_expired {
        return Err(oauth_error(
            "Google sign-in returned an ID token that failed validation",
        ));
    }
    Ok(())
}

fn access_expiry(body: &Map<String, Value>, clock: &AuthClock) -> f64 {
    let expires_in = body
        .get("expires_in")
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0.0)
        .unwrap_or(DEFAULT_EXPIRES_IN_SECONDS);
    expires_in.mul_add(1000.0, clock())
}

fn parse_manual_url(
    input: &str,
    expected_state: &str,
) -> Result<String, crate::models_error::ModelsError> {
    let parsed = url::Url::parse(input.trim()).map_err(|_| oauth_error("Invalid redirect URL"))?;
    let mut state = None;
    let mut error = None;
    let mut code = None;
    for (k, v) in parsed.query_pairs() {
        match k.as_ref() {
            "state" => state = Some(v.into_owned()),
            "error" => error = Some(v.into_owned()),
            "code" => code = Some(v.into_owned()),
            _ => {}
        }
    }
    if state.as_deref() != Some(expected_state) {
        return Err(oauth_error("Sign-in state mismatch"));
    }
    if let Some(error) = error.filter(|e| !e.is_empty()) {
        if error == "access_denied" {
            return Err(oauth_error("Sign-in was canceled"));
        }
        return Err(oauth_error(format!("Google sign-in failed: {error}")));
    }
    code.filter(|c| !c.is_empty())
        .ok_or_else(|| oauth_error("Missing authorization code"))
}

struct ExchangeSession {
    verifier: String,
    nonce: String,
    redirect_uri: String,
    jwk: DpopJwk,
    key_pair: Arc<EcdsaKeyPair>,
}

async fn finish_sign_in(
    http: &Arc<HttpClient>,
    client: &GoogleAiUltraClient,
    clock: &AuthClock,
    token_url: &str,
    code: &str,
    session: &ExchangeSession,
    interaction: &Arc<dyn AuthInteraction>,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    interaction.notify(AuthEvent::Progress {
        message: String::from("Finishing sign-in..."),
    });
    let jti = URL_SAFE_NO_PAD.encode(digest(&SHA256, code.as_bytes()).as_ref());
    let proof = session.jwk.sign_proof(
        &session.key_pair,
        token_url,
        &jti,
        None,
        clock_seconds(clock),
    )?;
    let response = post_token(
        http,
        token_url,
        client,
        &[
            ("grant_type", "authorization_code"),
            ("code", code),
            ("code_verifier", &session.verifier),
            ("redirect_uri", &session.redirect_uri),
        ],
        &proof,
        &[code, &session.verifier],
        &interaction.signal(),
    )
    .await?;
    let access = response
        .body
        .get("access_token")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let refresh = response
        .body
        .get("refresh_token")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    if response.status != 200 || access.is_none() || refresh.is_none() {
        let detail = safe_error_detail(
            Some(&response.body),
            &[
                code,
                &session.verifier,
                client.client_secret.expose_secret(),
            ],
        );
        let suffix = detail.map_or_else(String::new, |d| format!(" {d}"));
        return Err(oauth_error(format!(
            "Google sign-in failed: {}{suffix}",
            response.status
        )));
    }
    let scope_ok = response
        .body
        .get("scope")
        .and_then(Value::as_str)
        .is_some_and(|scope| scope.split(' ').any(|part| part == QUOTA_SCOPE));
    if !scope_ok {
        return Err(oauth_error(
            "Google did not grant access to the Google AI Ultra plan. Try signing in again.",
        ));
    }
    check_id_token(
        response.body.get("id_token").and_then(Value::as_str),
        &session.nonce,
        &client.client_id,
        clock,
    )?;
    let (Some(access), Some(refresh)) = (access, refresh) else {
        return Err(oauth_error("Google sign-in failed"));
    };
    let mut extra = Map::new();
    extra.insert(String::from("dpopKey"), session.jwk.to_value());
    Ok(OAuthCredential {
        access: SecretString::from(access.to_owned()),
        refresh: SecretString::from(refresh.to_owned()),
        expires: access_expiry(&response.body, clock),
        extra,
        key_order: Vec::new(),
    })
}

fn build_google_authorize_url(
    base: &str,
    client_id: &str,
    redirect_uri: &str,
    challenge: &str,
    state: &str,
    nonce: &str,
) -> Result<String, crate::models_error::ModelsError> {
    let mut auth_url =
        url::Url::parse(base).map_err(|_| oauth_error("Invalid Google authorize URL"))?;
    auth_url
        .query_pairs_mut()
        .append_pair("client_id", client_id)
        .append_pair("redirect_uri", redirect_uri)
        .append_pair("response_type", "code")
        .append_pair("scope", SCOPES)
        .append_pair("access_type", "offline")
        .append_pair("prompt", "consent")
        .append_pair("code_challenge", challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("state", state)
        .append_pair("nonce", nonce);
    Ok(auth_url.into())
}

fn notify_google_sign_in(interaction: &Arc<dyn AuthInteraction>, url: String) {
    interaction.notify(AuthEvent::AuthUrl {
        url,
        instructions: None,
    });
    interaction.notify(AuthEvent::Info {
        message: String::from(
            "Requests on the Google AI Ultra plan follow Google's Unpaid Services terms: Google may log and review prompts and responses.",
        ),
        links: vec![AuthInfoLink {
            url: UNPAID_SERVICES_TERMS_URL.to_owned(),
            label: Some(String::from("Unpaid Services terms")),
        }],
    });
}

async fn login_google_ultra(
    http: &Arc<HttpClient>,
    client: &GoogleAiUltraClient,
    clock: &AuthClock,
    endpoints: &GoogleAiUltraEndpoints,
    interaction: Arc<dyn AuthInteraction>,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let pkce = generate_pkce()?;
    let state = random_base64url(32)?;
    let nonce = random_base64url(32)?;
    let (jwk, key_pair) = DpopJwk::generate()?;
    let key_pair = Arc::new(key_pair);
    let signal = interaction.signal();
    let redirect_holder = Arc::new(std::sync::Mutex::new(String::new()));

    let cb_http = Arc::clone(http);
    let cb_client = client.clone();
    let cb_clock = Arc::clone(clock);
    let cb_token_url = endpoints.token_url.clone();
    let cb_interaction = Arc::clone(&interaction);
    let cb_verifier = pkce.verifier.clone();
    let cb_nonce = nonce.clone();
    let cb_jwk = jwk.clone();
    let cb_key = Arc::clone(&key_pair);
    let cb_redirect = Arc::clone(&redirect_holder);

    let callback = CallbackServer::start(CallbackServerOptions {
        provider_name: String::from("Google"),
        host: String::from("127.0.0.1"),
        port: 0,
        redirect_host: None,
        path: CALLBACK_PATH.to_owned(),
        state: Some(state.clone()),
        require_client_id: false,
        timeout: Some(CALLBACK_TIMEOUT),
        signal,
        complete: Arc::new(move |params: CallbackParams| {
            let req_http = Arc::clone(&cb_http);
            let req_client = cb_client.clone();
            let req_clock = Arc::clone(&cb_clock);
            let token_url = cb_token_url.clone();
            let req_interaction = Arc::clone(&cb_interaction);
            let redirect_uri = cb_redirect
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            let session = ExchangeSession {
                verifier: cb_verifier.clone(),
                nonce: cb_nonce.clone(),
                redirect_uri,
                jwk: cb_jwk.clone(),
                key_pair: Arc::clone(&cb_key),
            };
            Box::pin(async move {
                finish_sign_in(
                    &req_http,
                    &req_client,
                    &req_clock,
                    &token_url,
                    &params.code,
                    &session,
                    &req_interaction,
                )
                .await
            })
        }),
    })
    .await
    .map_err(|error| oauth_error(format!("Failed to start Google callback server: {error}")))?;

    let redirect_uri = callback.redirect_uri().to_owned();
    redirect_holder
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone_from(&redirect_uri);
    let auth_url = build_google_authorize_url(
        &endpoints.authorize_url,
        &client.client_id,
        &redirect_uri,
        &pkce.challenge,
        &state,
        &nonce,
    )?;
    notify_google_sign_in(&interaction, auth_url);

    let wait_res = wait_for_callback_or_manual_input(
        &interaction,
        Some(&callback),
        "Continue with Google in your browser. If the browser is on another machine, paste the final URL from its address bar here:",
        &redirect_uri,
    )
    .await;
    callback.close().await;

    match wait_res? {
        CallbackOrManual::Callback(credential) => Ok(credential),
        CallbackOrManual::Manual(input) => {
            let code = parse_manual_url(&input, &state)?;
            let session = ExchangeSession {
                verifier: pkce.verifier,
                nonce,
                redirect_uri,
                jwk,
                key_pair,
            };
            finish_sign_in(
                http,
                client,
                clock,
                &endpoints.token_url,
                &code,
                &session,
                &interaction,
            )
            .await
        }
    }
}

async fn refresh_google_ultra(
    http: &Arc<HttpClient>,
    client: &GoogleAiUltraClient,
    clock: &AuthClock,
    token_url: &str,
    credential: &OAuthCredential,
    signal: &CancellationToken,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let (jwk, key_pair) = DpopJwk::from_credential(credential)?;
    let refresh_token = credential.refresh.expose_secret();
    let mut nonce = credential
        .extra
        .get("dpopNonce")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let mut iat_override: Option<i64> = None;

    let mut result = {
        let jti = random_base64url(24)?;
        let iat = iat_override.unwrap_or_else(|| clock_seconds(clock));
        let proof = jwk.sign_proof(&key_pair, token_url, &jti, nonce.as_deref(), iat)?;
        post_token(
            http,
            token_url,
            client,
            &[
                ("grant_type", "refresh_token"),
                ("refresh_token", refresh_token),
            ],
            &proof,
            &[refresh_token],
            signal,
        )
        .await?
    };

    for _ in 0..2 {
        let error_code = result.body.get("error").and_then(Value::as_str);
        if error_code == Some("use_dpop_nonce")
            && let Some(server_nonce) = result.nonce.clone()
            && nonce.as_deref() != Some(server_nonce.as_str())
        {
            nonce = Some(server_nonce);
        } else if error_code == Some("invalid_dpop_proof")
            && iat_override.is_none()
            && let Some(server_time) = result.server_time_seconds
        {
            iat_override = Some(server_time);
        } else {
            break;
        }
        let jti = random_base64url(24)?;
        let iat = iat_override.unwrap_or_else(|| clock_seconds(clock));
        let proof = jwk.sign_proof(&key_pair, token_url, &jti, nonce.as_deref(), iat)?;
        result = post_token(
            http,
            token_url,
            client,
            &[
                ("grant_type", "refresh_token"),
                ("refresh_token", refresh_token),
            ],
            &proof,
            &[refresh_token],
            signal,
        )
        .await?;
    }

    let error_code = result.body.get("error").and_then(Value::as_str);
    let access = result
        .body
        .get("access_token")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    if result.status != 200 || access.is_none() {
        if matches!(error_code, Some("invalid_grant" | "unauthorized_client")) {
            return Err(oauth_error(SIGN_IN_AGAIN));
        }
        let detail = safe_error_detail(
            Some(&result.body),
            &[refresh_token, client.client_secret.expose_secret()],
        );
        let suffix = detail.map_or_else(String::new, |d| format!(" {d}"));
        return Err(oauth_error(format!(
            "Google token refresh failed: {}{suffix}",
            result.status
        )));
    }
    let Some(access) = access else {
        return Err(oauth_error("Google token refresh failed"));
    };
    let mut extra = credential.extra.clone();
    if let Some(dpop_nonce) = result.nonce.or(nonce) {
        extra.insert(String::from("dpopNonce"), Value::from(dpop_nonce));
    }
    Ok(OAuthCredential {
        access: SecretString::from(access.to_owned()),
        refresh: credential.refresh.clone(),
        expires: access_expiry(&result.body, clock),
        extra,
        key_order: credential.key_order.clone(),
    })
}
