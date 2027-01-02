// Ported from earendil-works/pi packages/ai/src/auth/oauth/openai-chatgpt.ts (MIT).
//! Sign in with `ChatGPT` (dynamic client registration, strict port 1455,
//! issued `clientId` persisted for refresh).

use std::sync::Arc;

use secrecy::{ExposeSecret as _, SecretString};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::callback_server::{
    CallbackOrManual, CallbackParams, CallbackServer, CallbackServerOptions,
    callback_host_from_env, wait_for_callback_or_manual_input,
};
use super::pkce::{generate_pkce, random_base64url};
use super::{OAUTH_REQUEST_TIMEOUT, oauth_error, post_form, safe_error_detail};
use crate::auth::env::Env;
use crate::auth::resolve::{AuthClock, OAuthAuth};
use crate::auth::types::{AuthEvent, AuthInteraction, LoginOptions, ModelAuth, OAuthCredential};
use crate::http::client::HttpClient;

const DYNAMIC_CLIENT_ID: &str = "dynamic_agent_client";
const AGENT_NAME_HINT: &str = "ovo";
const AUTHORIZE_URL: &str = "https://auth.openai.com/api/accounts/authorize";
const TOKEN_URL: &str = "https://auth.openai.com/api/accounts/oauth/token";
const RESOURCE: &str = "https://api.openai.com/v1";
const CALLBACK_PORT: u16 = 1455;
const CALLBACK_PATH: &str = "/auth/callback";
const REDIRECT_URI: &str = "http://127.0.0.1:1455/auth/callback";
const DIRECT_TOKEN_SCOPE: &str = "chatgpt.tokens.use.direct";
const SCOPE: &str = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";
const EXPIRY_MARGIN_MS: f64 = 3.0 * 60.0 * 1000.0;

/// Endpoint configuration for Sign in with `ChatGPT` (loopback-overridable in tests).
#[derive(Clone, Debug)]
pub struct ChatGptEndpoints {
    /// Authorization endpoint.
    pub authorize_url: String,
    /// Token exchange and refresh endpoint.
    pub token_url: String,
    /// Loopback callback port (`1455` in production).
    pub callback_port: u16,
    /// Loopback bind host (`127.0.0.1` in production).
    pub callback_host: String,
    /// Redirect URI sent to authorize and token endpoints.
    pub redirect_uri: String,
}

impl Default for ChatGptEndpoints {
    fn default() -> Self {
        Self {
            authorize_url: AUTHORIZE_URL.to_owned(),
            token_url: TOKEN_URL.to_owned(),
            callback_port: CALLBACK_PORT,
            callback_host: String::from("127.0.0.1"),
            redirect_uri: REDIRECT_URI.to_owned(),
        }
    }
}

/// Build the `OpenAI` `ChatGPT` [`OAuthAuth`] using production endpoints.
#[must_use]
pub fn openai_chatgpt_oauth(http: &Arc<HttpClient>, clock: &AuthClock) -> OAuthAuth {
    openai_chatgpt_oauth_with_endpoints(http, clock, ChatGptEndpoints::default(), None)
}

/// Build the `OpenAI` `ChatGPT` [`OAuthAuth`] with custom endpoints (for tests).
#[must_use]
pub fn openai_chatgpt_oauth_with_endpoints(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    mut endpoints: ChatGptEndpoints,
    env: Option<Arc<dyn Env>>,
) -> OAuthAuth {
    if let Some(env) = env {
        endpoints.callback_host = callback_host_from_env(env.as_ref());
    }
    OAuthAuth {
        name: String::from("OpenAI (ChatGPT subscription)"),
        is_subscription: true,
        login_label: Some(String::from("Sign in with ChatGPT")),
        signed_in_label: None,
        login: Some({
            let http = Arc::clone(http);
            let clock = Arc::clone(clock);
            let endpoints = endpoints.clone();
            Arc::new(move |interaction, options| {
                let http = Arc::clone(&http);
                let clock = Arc::clone(&clock);
                let endpoints = endpoints.clone();
                Box::pin(async move {
                    login_chatgpt(&http, &clock, &endpoints, interaction, options).await
                })
            })
        }),
        to_auth: Arc::new(|credential| {
            let access = credential.access.clone();
            Box::pin(async move {
                Ok(ModelAuth {
                    api_key: Some(access),
                    ..ModelAuth::default()
                })
            })
        }),
        refresh: {
            let http = Arc::clone(http);
            let clock = Arc::clone(clock);
            let token_url = endpoints.token_url;
            Arc::new(move |credential, signal| {
                let http = Arc::clone(&http);
                let clock = Arc::clone(&clock);
                let token_url = token_url.clone();
                Box::pin(async move {
                    refresh_chatgpt(&http, &clock, &token_url, &credential, &signal).await
                })
            })
        },
    }
}

fn agent_host_id(options: &LoginOptions) -> Result<String, crate::models_error::ModelsError> {
    let device_id = options
        .get_device_id
        .as_ref()
        .ok_or_else(|| {
            oauth_error("Sign in with ChatGPT requires a device ID (UUID) for this installation")
        })?
        .as_ref()()
    .map_err(oauth_error)?;
    let trimmed = device_id.trim();
    if uuid::Uuid::parse_str(trimmed).is_err() {
        return Err(oauth_error(
            "Sign in with ChatGPT requires a device ID (UUID) for this installation",
        ));
    }
    Ok(format!("urn:uuid:{}", trimmed.to_ascii_lowercase()))
}

fn parse_manual_callback(
    input: &str,
    expected_redirect: &str,
    expected_state: &str,
) -> Result<(String, String), crate::models_error::ModelsError> {
    let url = url::Url::parse(input.trim())
        .map_err(|_| oauth_error("Paste the full callback URL from the browser"))?;
    let expected = url::Url::parse(expected_redirect)
        .map_err(|_| oauth_error("Invalid ChatGPT redirect URI"))?;
    if url.origin() != expected.origin() || url.path() != expected.path() {
        return Err(oauth_error(format!(
            "The pasted callback URL must start with {expected_redirect}"
        )));
    }
    let mut code = None;
    let mut state = None;
    let mut client_id = None;
    let mut error = None;
    for (k, v) in url.query_pairs() {
        match k.as_ref() {
            "code" => code = Some(v.into_owned()),
            "state" => state = Some(v.into_owned()),
            "client_id" => client_id = Some(v.trim().to_owned()),
            "error" => error = Some(v.into_owned()),
            _ => {}
        }
    }
    if let Some(error) = error.filter(|e| !e.is_empty()) {
        return Err(oauth_error(format!(
            "ChatGPT authorization failed: {error}"
        )));
    }
    let code = code
        .filter(|c| !c.is_empty())
        .ok_or_else(|| oauth_error("Missing authorization code"))?;
    let state = state
        .filter(|s| !s.is_empty())
        .ok_or_else(|| oauth_error("Missing OAuth state"))?;
    if state != expected_state {
        return Err(oauth_error("OAuth state mismatch"));
    }
    let client_id = client_id.filter(|c| !c.is_empty()).ok_or_else(|| {
        oauth_error("OpenAI OAuth registration callback did not contain an issued client ID")
    })?;
    Ok((code, client_id))
}

fn require_token_string<'a>(
    json: &'a Map<String, Value>,
    field: &str,
) -> Result<&'a str, crate::models_error::ModelsError> {
    json.get(field)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| oauth_error(format!("OpenAI OAuth token response has invalid {field}")))
}

fn credential_from_token(
    json: &Map<String, Value>,
    client_id: &str,
    existing: Option<&OAuthCredential>,
    clock: &AuthClock,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let access = require_token_string(json, "access_token")?;
    let refresh = require_token_string(json, "refresh_token")?;
    let scope = require_token_string(json, "scope")?;
    let Some(expires_in) = json
        .get("expires_in")
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0.0)
    else {
        return Err(oauth_error(
            "OpenAI OAuth token response has invalid expires_in",
        ));
    };
    let scopes: Vec<&str> = scope.split_ascii_whitespace().collect();
    if !scopes.contains(&DIRECT_TOKEN_SCOPE) {
        return Err(oauth_error(format!(
            "OpenAI OAuth grant did not include {DIRECT_TOKEN_SCOPE}"
        )));
    }
    let expires = expires_in.mul_add(1000.0, clock()) - EXPIRY_MARGIN_MS;
    if !expires.is_finite() {
        return Err(oauth_error("Invalid OpenAI OAuth token response"));
    }
    let mut extra = existing.map_or_else(Map::new, |c| c.extra.clone());
    extra.insert(String::from("clientId"), Value::from(client_id));
    extra.insert(String::from("scopes"), Value::from(scopes));
    Ok(OAuthCredential {
        access: SecretString::from(access.to_owned()),
        refresh: SecretString::from(refresh.to_owned()),
        expires,
        extra,
        key_order: existing.map_or_else(Vec::new, |c| c.key_order.clone()),
    })
}

async fn login_chatgpt(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: &ChatGptEndpoints,
    interaction: Arc<dyn AuthInteraction>,
    options: LoginOptions,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let host_id = agent_host_id(&options)?;
    let pkce = generate_pkce()?;
    let state = random_base64url(32)?;
    let nonce = random_base64url(32)?;
    let signal = interaction.signal();
    let callback = CallbackServer::start(CallbackServerOptions {
        provider_name: String::from("ChatGPT"),
        host: endpoints.callback_host.clone(),
        port: endpoints.callback_port,
        redirect_host: None,
        path: CALLBACK_PATH.to_owned(),
        state: Some(state.clone()),
        require_client_id: true,
        timeout: None,
        signal: signal.clone(),
        complete: Arc::new(|params: CallbackParams| Box::pin(async move { Ok(params) })),
    })
    .await
    .map_err(|error| {
        if error.kind() == std::io::ErrorKind::AddrInUse {
            oauth_error(format!(
                "Port {} is in use, probably by an unfinished login in another session or by the Codex CLI. Cancel that login and try again.",
                endpoints.callback_port
            ))
        } else {
            oauth_error(format!("Failed to start ChatGPT callback server: {error}"))
        }
    })?;

    let mut auth_url = url::Url::parse(&endpoints.authorize_url)
        .map_err(|_| oauth_error("Invalid ChatGPT authorize URL"))?;
    let agent_name = options.agent_name.as_deref().unwrap_or(AGENT_NAME_HINT);
    auth_url
        .query_pairs_mut()
        .append_pair("client_id", DYNAMIC_CLIENT_ID)
        .append_pair("agent_name_hint", agent_name)
        .append_pair("ext_agent_host_id", &host_id)
        .append_pair("response_type", "code")
        .append_pair("redirect_uri", &endpoints.redirect_uri)
        .append_pair("resource", RESOURCE)
        .append_pair("scope", SCOPE)
        .append_pair("state", &state)
        .append_pair("code_challenge", &pkce.challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("nonce", &nonce);

    interaction.notify(AuthEvent::AuthUrl {
        url: auth_url.into(),
        instructions: Some(String::from(
            "Complete sign-in in your browser. If the callback does not complete, paste the final redirect URL here.",
        )),
    });

    let wait_res = wait_for_callback_or_manual_input(
        &interaction,
        Some(&callback),
        "Complete login in your browser, or paste the final redirect URL here:",
        &endpoints.redirect_uri,
    )
    .await;
    callback.close().await;

    let (code, client_id) = match wait_res? {
        CallbackOrManual::Callback(params) => {
            let client_id = params.client_id.ok_or_else(|| {
                oauth_error(
                    "OpenAI OAuth registration callback did not contain an issued client ID",
                )
            })?;
            (params.code, client_id)
        }
        CallbackOrManual::Manual(input) => {
            parse_manual_callback(&input, &endpoints.redirect_uri, &state)?
        }
    };

    interaction.notify(AuthEvent::Progress {
        message: String::from("Exchanging authorization code for tokens..."),
    });
    let response = post_form(
        http,
        &endpoints.token_url,
        &[
            ("grant_type", "authorization_code"),
            ("client_id", &client_id),
            ("code", &code),
            ("code_verifier", &pkce.verifier),
            ("redirect_uri", &endpoints.redirect_uri),
            ("resource", RESOURCE),
        ],
        &[],
        &[&code, &pkce.verifier],
        OAUTH_REQUEST_TIMEOUT,
        &signal,
    )
    .await?;
    let json = response.json_object();
    if !response.is_success() {
        let detail = safe_error_detail(json.as_ref(), &[&code, &pkce.verifier]);
        return Err(oauth_error(match detail {
            Some(detail) => format!(
                "OpenAI OAuth token request failed ({}): {detail}",
                response.status
            ),
            None => format!("OpenAI OAuth token request failed ({})", response.status),
        }));
    }
    let obj = json.ok_or_else(|| oauth_error("Invalid OpenAI OAuth token response"))?;
    let has_id_token = obj
        .get("id_token")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    if !has_id_token {
        return Err(oauth_error(
            "OpenAI OAuth token response did not contain an ID token",
        ));
    }
    credential_from_token(&obj, &client_id, None, clock)
}

async fn refresh_chatgpt(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    token_url: &str,
    credential: &OAuthCredential,
    signal: &CancellationToken,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let client_id = credential
        .extra
        .get("clientId")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            oauth_error(
                "Stored OpenAI OAuth credential does not contain an issued client ID; reconnect ChatGPT",
            )
        })?;
    let refresh = credential.refresh.expose_secret();
    let response = post_form(
        http,
        token_url,
        &[
            ("grant_type", "refresh_token"),
            ("client_id", client_id),
            ("refresh_token", refresh),
            ("resource", RESOURCE),
        ],
        &[],
        &[refresh],
        OAUTH_REQUEST_TIMEOUT,
        signal,
    )
    .await?;
    let json = response.json_object();
    if !response.is_success() {
        let detail = safe_error_detail(json.as_ref(), &[refresh]);
        return Err(oauth_error(match detail {
            Some(detail) => format!(
                "OpenAI OAuth token refresh failed ({}): {detail}",
                response.status
            ),
            None => format!("OpenAI OAuth token refresh failed ({})", response.status),
        }));
    }
    let obj = json.ok_or_else(|| oauth_error("Invalid OpenAI OAuth token response"))?;
    credential_from_token(&obj, client_id, Some(credential), clock)
}
