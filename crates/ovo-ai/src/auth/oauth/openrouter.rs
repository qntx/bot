// Ported from earendil-works/pi packages/ai/src/auth/oauth/openrouter.ts (MIT).
//! `OpenRouter` OAuth PKCE flow exchanging an authorization code for a permanent API key.

use std::sync::Arc;
use std::time::Duration;

use secrecy::SecretString;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::callback_server::{
    CallbackOrManual, CallbackParams, CallbackServer, CallbackServerOptions,
    callback_host_from_env, wait_for_callback_or_manual_input,
};
use super::pkce::generate_pkce;
use super::{
    OAUTH_REQUEST_TIMEOUT, oauth_error, parse_authorization_input, post_json, safe_error_detail,
};
use crate::auth::env::Env;
use crate::auth::resolve::OAuthAuth;
use crate::auth::types::{AuthEvent, AuthInteraction, ModelAuth, OAuthCredential};
use crate::http::client::HttpClient;

const AUTHORIZE_URL: &str = "https://openrouter.ai/auth";
const TOKEN_URL: &str = "https://openrouter.ai/api/v1/auth/keys";
const LOGIN_TIMEOUT: Duration = Duration::from_mins(5);
const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;

/// Endpoint configuration for `OpenRouter` OAuth (loopback-overridable in tests).
#[derive(Clone, Debug)]
pub struct OpenRouterEndpoints {
    /// Browser authorization endpoint.
    pub authorize_url: String,
    /// API-key exchange endpoint.
    pub token_url: String,
    /// Loopback bind host (`127.0.0.1` in production).
    pub callback_host: String,
}

impl Default for OpenRouterEndpoints {
    fn default() -> Self {
        Self {
            authorize_url: AUTHORIZE_URL.to_owned(),
            token_url: TOKEN_URL.to_owned(),
            callback_host: String::from("127.0.0.1"),
        }
    }
}

/// Build the `OpenRouter` [`OAuthAuth`] using production endpoints.
#[must_use]
pub fn openrouter_oauth(http: &Arc<HttpClient>) -> OAuthAuth {
    openrouter_oauth_with_endpoints(http, OpenRouterEndpoints::default(), None)
}

/// Build the `OpenRouter` [`OAuthAuth`] with custom endpoints (for tests).
#[must_use]
pub fn openrouter_oauth_with_endpoints(
    http: &Arc<HttpClient>,
    mut endpoints: OpenRouterEndpoints,
    env: Option<Arc<dyn Env>>,
) -> OAuthAuth {
    if let Some(env) = env {
        endpoints.callback_host = callback_host_from_env(env.as_ref());
    }
    OAuthAuth {
        name: String::from("OpenRouter OAuth"),
        is_subscription: false,
        login_label: Some(String::from("Sign in with OpenRouter")),
        signed_in_label: None,
        login: Some({
            let http = Arc::clone(http);
            Arc::new(move |interaction, _options| {
                let http = Arc::clone(&http);
                let endpoints = endpoints.clone();
                Box::pin(async move { login_openrouter(&http, &endpoints, interaction).await })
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
        refresh: Arc::new(|credential, _signal| Box::pin(async move { Ok(credential) })),
    }
}

async fn exchange_key(
    http: &Arc<HttpClient>,
    token_url: &str,
    code: &str,
    verifier: &str,
    signal: &CancellationToken,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let payload = serde_json::json!({
        "code": code,
        "code_verifier": verifier,
        "code_challenge_method": "S256",
    });
    let response = post_json(
        http,
        token_url,
        &payload,
        &[],
        &[code, verifier],
        OAUTH_REQUEST_TIMEOUT,
        signal,
    )
    .await?;
    let json = response.json_object();
    if !response.is_success() {
        let detail = safe_error_detail(json.as_ref(), &[code, verifier]);
        return Err(oauth_error(match detail {
            Some(detail) => format!(
                "OpenRouter OAuth key exchange failed (HTTP {}): {detail}",
                response.status
            ),
            None => format!(
                "OpenRouter OAuth key exchange failed (HTTP {})",
                response.status
            ),
        }));
    }
    let obj = json.ok_or_else(|| oauth_error("OpenRouter OAuth returned invalid JSON"))?;
    let key = obj
        .get("key")
        .and_then(Value::as_str)
        .filter(|k| !k.is_empty())
        .ok_or_else(|| oauth_error("OpenRouter OAuth response carries no \"key\""))?;
    Ok(OAuthCredential {
        access: SecretString::from(key.to_owned()),
        refresh: SecretString::from(String::new()),
        expires: MAX_SAFE_INTEGER,
        extra: Map::new(),
        key_order: Vec::new(),
    })
}

async fn login_openrouter(
    http: &Arc<HttpClient>,
    endpoints: &OpenRouterEndpoints,
    interaction: Arc<dyn AuthInteraction>,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let pkce = generate_pkce()?;
    let signal = interaction.signal();
    let path = format!("/oauth/callback/{}", uuid::Uuid::new_v4());
    let exchange_http = Arc::clone(http);
    let exchange_url = endpoints.token_url.clone();
    let exchange_verifier = pkce.verifier.clone();
    let exchange_signal = signal.clone();
    let callback = CallbackServer::start(CallbackServerOptions {
        provider_name: String::from("OpenRouter"),
        host: endpoints.callback_host.clone(),
        port: 0,
        redirect_host: None,
        path,
        state: None,
        require_client_id: false,
        timeout: Some(LOGIN_TIMEOUT),
        signal: signal.clone(),
        complete: Arc::new(move |params: CallbackParams| {
            let req_http = Arc::clone(&exchange_http);
            let url = exchange_url.clone();
            let verifier = exchange_verifier.clone();
            let req_signal = exchange_signal.clone();
            Box::pin(async move {
                exchange_key(&req_http, &url, &params.code, &verifier, &req_signal).await
            })
        }),
    })
    .await
    .map_err(|error| {
        oauth_error(format!(
            "Failed to start OpenRouter callback server: {error}"
        ))
    })?;

    let mut auth_url = url::Url::parse(&endpoints.authorize_url)
        .map_err(|_| oauth_error("Invalid OpenRouter authorize URL"))?;
    auth_url
        .query_pairs_mut()
        .append_pair("callback_url", callback.redirect_uri())
        .append_pair("code_challenge", &pkce.challenge)
        .append_pair("code_challenge_method", "S256");

    interaction.notify(AuthEvent::Progress {
        message: format!(
            "Listening for OpenRouter OAuth callback on {}",
            callback.redirect_uri()
        ),
    });
    interaction.notify(AuthEvent::AuthUrl {
        url: auth_url.into(),
        instructions: Some(String::from(
            "Complete sign-in in your browser. If the browser is on another machine, paste the final redirect URL here.",
        )),
    });

    let wait_res = wait_for_callback_or_manual_input(
        &interaction,
        Some(&callback),
        "Complete sign-in in your browser, or paste the authorization code / redirect URL here:",
        callback.redirect_uri(),
    )
    .await;
    callback.close().await;

    match wait_res? {
        CallbackOrManual::Callback(credential) => Ok(credential),
        CallbackOrManual::Manual(input) => {
            let code = parse_authorization_input(&input)
                .code
                .filter(|c| !c.is_empty())
                .ok_or_else(|| oauth_error("Missing authorization code"))?;
            interaction.notify(AuthEvent::Progress {
                message: String::from("Exchanging authorization code for an API key..."),
            });
            exchange_key(http, &endpoints.token_url, &code, &pkce.verifier, &signal).await
        }
    }
}
