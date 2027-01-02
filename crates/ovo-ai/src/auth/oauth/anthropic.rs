// Ported from earendil-works/pi packages/ai/src/auth/oauth/anthropic.ts (MIT).
//! Anthropic (Claude Pro/Max) OAuth browser and copy-code flows.

use std::sync::Arc;

use base64::Engine as _;
use secrecy::{ExposeSecret as _, SecretString};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::callback_server::{
    CallbackOrManual, CallbackParams, CallbackServer, CallbackServerOptions,
    callback_host_from_env, wait_for_callback_or_manual_input,
};
use super::pkce::generate_pkce;
use super::{OAUTH_REQUEST_TIMEOUT, oauth_error, parse_authorization_input, post_json};
use crate::auth::env::Env;
use crate::auth::resolve::{AuthClock, OAuthAuth};
use crate::auth::types::{
    AuthEvent, AuthInteraction, AuthPrompt, AuthPromptKind, AuthSelectOption, ModelAuth,
    OAuthCredential,
};
use crate::http::client::HttpClient;

const CLIENT_ID_B64: &str = "OWQxYzI1MGEtZTYxYi00NGQ5LTg4ZWQtNTk0NGQxOTYyZjVl";
const AUTHORIZE_URL: &str = "https://claude.ai/oauth/authorize";
const TOKEN_URL: &str = "https://platform.claude.com/v1/oauth/token";
const CALLBACK_PORT: u16 = 53692;
const CALLBACK_PATH: &str = "/callback";
const COPY_CODE_REDIRECT_URI: &str = "https://platform.claude.com/oauth/code/callback";
const BROWSER_METHOD: &str = "browser";
const COPY_CODE_METHOD: &str = "copy_code";
const SCOPES: &str = "org:create_api_key user:profile user:inference user:sessions:claude_code user:mcp_servers user:file_upload";
const REFRESH_SKEW_MS: f64 = 5.0 * 60.0 * 1000.0;

fn client_id() -> Result<String, crate::models_error::ModelsError> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(CLIENT_ID_B64)
        .map_err(|_| oauth_error("Invalid Anthropic OAuth client ID"))?;
    String::from_utf8(bytes).map_err(|_| oauth_error("Invalid Anthropic OAuth client ID"))
}

/// Endpoint configuration for Anthropic OAuth (loopback-overridable in tests).
#[derive(Clone, Debug)]
pub struct AnthropicEndpoints {
    /// Browser authorization endpoint.
    pub authorize_url: String,
    /// Token exchange and refresh endpoint.
    pub token_url: String,
    /// Preferred loopback callback port (`53692` in production).
    pub callback_port: u16,
    /// Loopback bind host (`127.0.0.1` in production).
    pub callback_host: String,
    /// Redirect URI used in copy-code flow.
    pub copy_code_redirect_uri: String,
}

impl Default for AnthropicEndpoints {
    fn default() -> Self {
        Self {
            authorize_url: AUTHORIZE_URL.to_owned(),
            token_url: TOKEN_URL.to_owned(),
            callback_port: CALLBACK_PORT,
            callback_host: String::from("127.0.0.1"),
            copy_code_redirect_uri: COPY_CODE_REDIRECT_URI.to_owned(),
        }
    }
}

/// Build the Anthropic [`OAuthAuth`] using production endpoints.
#[must_use]
pub fn anthropic_oauth(http: &Arc<HttpClient>, clock: &AuthClock) -> OAuthAuth {
    anthropic_oauth_with_endpoints(http, clock, AnthropicEndpoints::default(), None)
}

/// Build the Anthropic [`OAuthAuth`] with custom endpoints (for tests).
#[must_use]
pub fn anthropic_oauth_with_endpoints(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    mut endpoints: AnthropicEndpoints,
    env: Option<Arc<dyn Env>>,
) -> OAuthAuth {
    if let Some(env) = env {
        endpoints.callback_host = callback_host_from_env(env.as_ref());
    }
    OAuthAuth {
        name: String::from("Anthropic (Claude Pro/Max)"),
        is_subscription: true,
        login_label: None,
        signed_in_label: None,
        login: Some({
            let http = Arc::clone(http);
            let clock = Arc::clone(clock);
            let endpoints = endpoints.clone();
            Arc::new(move |interaction, _options| {
                let http = Arc::clone(&http);
                let clock = Arc::clone(&clock);
                let endpoints = endpoints.clone();
                Box::pin(
                    async move { login_anthropic(&http, &clock, &endpoints, interaction).await },
                )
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
                    refresh_anthropic(&http, &clock, &token_url, &credential, &signal).await
                })
            })
        },
    }
}

fn parse_token_credential(
    json: &Map<String, Value>,
    existing: Option<&OAuthCredential>,
    clock: &AuthClock,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let access = json
        .get("access_token")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let refresh = json
        .get("refresh_token")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let expires_in = json
        .get("expires_in")
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0.0);
    let (Some(access), Some(refresh), Some(expires_in)) = (access, refresh, expires_in) else {
        return Err(oauth_error(
            "Anthropic token response missing required fields",
        ));
    };
    let expires = expires_in.mul_add(1000.0, clock()) - REFRESH_SKEW_MS;
    if !expires.is_finite() {
        return Err(oauth_error("Invalid Anthropic token response"));
    }
    Ok(OAuthCredential {
        access: SecretString::from(access.to_owned()),
        refresh: SecretString::from(refresh.to_owned()),
        expires,
        extra: existing.map_or_else(Map::new, |c| c.extra.clone()),
        key_order: existing.map_or_else(Vec::new, |c| c.key_order.clone()),
    })
}

struct CodeExchange<'a> {
    code: &'a str,
    state: &'a str,
    verifier: &'a str,
    redirect_uri: &'a str,
}

async fn exchange_code(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    token_url: &str,
    exchange: CodeExchange<'_>,
    signal: &CancellationToken,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let cid = client_id()?;
    let payload = serde_json::json!({
        "grant_type": "authorization_code",
        "client_id": cid,
        "code": exchange.code,
        "state": exchange.state,
        "redirect_uri": exchange.redirect_uri,
        "code_verifier": exchange.verifier,
    });
    let response = post_json(
        http,
        token_url,
        &payload,
        &[],
        &[exchange.code, exchange.verifier],
        OAUTH_REQUEST_TIMEOUT,
        signal,
    )
    .await?;
    if !response.is_success() {
        return Err(oauth_error(format!(
            "Anthropic token exchange failed (status {})",
            response.status
        )));
    }
    let obj = response
        .json_object()
        .ok_or_else(|| oauth_error("Anthropic token exchange returned invalid JSON"))?;
    parse_token_credential(&obj, None, clock)
}

async fn refresh_anthropic(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    token_url: &str,
    credential: &OAuthCredential,
    signal: &CancellationToken,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let cid = client_id()?;
    let refresh = credential.refresh.expose_secret();
    let payload = serde_json::json!({
        "grant_type": "refresh_token",
        "client_id": cid,
        "refresh_token": refresh,
    });
    let response = post_json(
        http,
        token_url,
        &payload,
        &[],
        &[refresh],
        OAUTH_REQUEST_TIMEOUT,
        signal,
    )
    .await?;
    if !response.is_success() {
        return Err(oauth_error(format!(
            "Anthropic token refresh failed (status {})",
            response.status
        )));
    }
    let obj = response
        .json_object()
        .ok_or_else(|| oauth_error("Anthropic token refresh returned invalid JSON"))?;
    parse_token_credential(&obj, Some(credential), clock)
}

async fn login_anthropic(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: &AnthropicEndpoints,
    interaction: Arc<dyn AuthInteraction>,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let method = interaction
        .prompt(AuthPrompt {
            kind: AuthPromptKind::Select {
                message: String::from("Select Anthropic login method:"),
                options: vec![
                    AuthSelectOption {
                        id: BROWSER_METHOD.to_owned(),
                        label: String::from("Browser login (default)"),
                        description: None,
                    },
                    AuthSelectOption {
                        id: COPY_CODE_METHOD.to_owned(),
                        label: String::from("Copy code login (headless)"),
                        description: None,
                    },
                ],
            },
            signal: Some(interaction.signal()),
        })
        .await?;
    match method.as_str() {
        COPY_CODE_METHOD => login_copy_code(http, clock, endpoints, interaction).await,
        BROWSER_METHOD => login_browser(http, clock, endpoints, interaction).await,
        other => Err(oauth_error(format!(
            "Unknown Anthropic login method: {other}"
        ))),
    }
}

async fn start_anthropic_callback(
    endpoints: &AnthropicEndpoints,
    state: &str,
    signal: &CancellationToken,
) -> Option<CallbackServer<String>> {
    let build = |port| CallbackServerOptions {
        provider_name: String::from("Anthropic"),
        host: endpoints.callback_host.clone(),
        port,
        redirect_host: Some(String::from("localhost")),
        path: CALLBACK_PATH.to_owned(),
        state: Some(state.to_owned()),
        require_client_id: false,
        timeout: None,
        signal: signal.clone(),
        complete: Arc::new(|params: CallbackParams| Box::pin(async move { Ok(params.code) })),
    };
    if let Ok(server) = CallbackServer::start(build(endpoints.callback_port)).await {
        return Some(server);
    }
    CallbackServer::start(build(0)).await.ok()
}

fn build_authorize_url(
    base: &str,
    cid: &str,
    redirect_uri: &str,
    challenge: &str,
    state: &str,
) -> Result<String, crate::models_error::ModelsError> {
    let mut url =
        url::Url::parse(base).map_err(|_| oauth_error("Invalid Anthropic authorize URL"))?;
    url.query_pairs_mut()
        .append_pair("code", "true")
        .append_pair("client_id", cid)
        .append_pair("response_type", "code")
        .append_pair("redirect_uri", redirect_uri)
        .append_pair("scope", SCOPES)
        .append_pair("code_challenge", challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("state", state);
    Ok(url.into())
}

async fn login_browser(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: &AnthropicEndpoints,
    interaction: Arc<dyn AuthInteraction>,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let pkce = generate_pkce()?;
    let cid = client_id()?;
    let signal = interaction.signal();
    let callback = start_anthropic_callback(endpoints, &pkce.verifier, &signal).await;
    let redirect_uri = callback.as_ref().map_or_else(
        || {
            format!(
                "http://localhost:{}{CALLBACK_PATH}",
                endpoints.callback_port
            )
        },
        |cb| cb.redirect_uri().to_owned(),
    );
    let url = build_authorize_url(
        &endpoints.authorize_url,
        &cid,
        &redirect_uri,
        &pkce.challenge,
        &pkce.verifier,
    )?;
    interaction.notify(AuthEvent::AuthUrl {
        url,
        instructions: Some(String::from(
            "Complete login in your browser. If the browser is on another machine, paste the final redirect URL here.",
        )),
    });
    let wait_res = wait_for_callback_or_manual_input(
        &interaction,
        callback.as_ref(),
        "Complete login in your browser, or paste the authorization code / redirect URL here:",
        &redirect_uri,
    )
    .await;
    if let Some(cb) = &callback {
        cb.close().await;
    }
    let (code, state) = match wait_res? {
        CallbackOrManual::Callback(code) => (code, pkce.verifier.clone()),
        CallbackOrManual::Manual(input) => {
            let parsed = parse_authorization_input(&input);
            if let Some(given_state) = parsed.state.as_deref()
                && given_state != pkce.verifier
            {
                return Err(oauth_error("OAuth state mismatch"));
            }
            let code = parsed
                .code
                .filter(|c| !c.is_empty())
                .ok_or_else(|| oauth_error("Missing authorization code"))?;
            (code, parsed.state.unwrap_or_else(|| pkce.verifier.clone()))
        }
    };
    interaction.notify(AuthEvent::Progress {
        message: String::from("Exchanging authorization code for tokens..."),
    });
    exchange_code(
        http,
        clock,
        &endpoints.token_url,
        CodeExchange {
            code: &code,
            state: &state,
            verifier: &pkce.verifier,
            redirect_uri: &redirect_uri,
        },
        &signal,
    )
    .await
}

async fn login_copy_code(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: &AnthropicEndpoints,
    interaction: Arc<dyn AuthInteraction>,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let pkce = generate_pkce()?;
    let cid = client_id()?;
    let signal = interaction.signal();
    let url = build_authorize_url(
        &endpoints.authorize_url,
        &cid,
        &endpoints.copy_code_redirect_uri,
        &pkce.challenge,
        &pkce.verifier,
    )?;
    interaction.notify(AuthEvent::AuthUrl {
        url,
        instructions: Some(String::from(
            "Complete login in your browser, then copy the code Anthropic shows and paste it here.",
        )),
    });
    let input = interaction
        .prompt(AuthPrompt {
            kind: AuthPromptKind::ManualCode {
                message: String::from("Paste the code Anthropic shows after you sign in:"),
                placeholder: Some(String::from("code#state")),
            },
            signal: Some(signal.clone()),
        })
        .await?;
    let parsed = parse_authorization_input(&input);
    if let Some(given_state) = parsed.state.as_deref()
        && given_state != pkce.verifier
    {
        return Err(oauth_error("OAuth state mismatch"));
    }
    let code = parsed
        .code
        .filter(|c| !c.is_empty())
        .ok_or_else(|| oauth_error("Missing authorization code"))?;
    let state = parsed.state.unwrap_or_else(|| pkce.verifier.clone());
    interaction.notify(AuthEvent::Progress {
        message: String::from("Exchanging authorization code for tokens..."),
    });
    exchange_code(
        http,
        clock,
        &endpoints.token_url,
        CodeExchange {
            code: &code,
            state: &state,
            verifier: &pkce.verifier,
            redirect_uri: &endpoints.copy_code_redirect_uri,
        },
        &signal,
    )
    .await
}
