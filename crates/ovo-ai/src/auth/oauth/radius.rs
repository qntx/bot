// Ported from earendil-works/pi packages/ai/src/auth/oauth/radius.ts (MIT).
//! Radius gateway OAuth browser (with `/v1/oauth` discovery) and device-code flows.

use std::sync::Arc;

use secrecy::{ExposeSecret as _, SecretString};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::callback_server::{CallbackParams, CallbackServer, CallbackServerOptions};
use super::device_code::{DeviceCodePollOptions, DevicePollResult, poll_device_code_flow};
use super::pkce::generate_pkce;
use super::{OAUTH_REQUEST_TIMEOUT, get_bounded_json, oauth_error, post_form, trusted_http_url};
use crate::auth::resolve::{AuthClock, OAuthAuth};
use crate::auth::types::{
    AuthEvent, AuthInteraction, AuthPrompt, AuthPromptKind, AuthSelectOption, ModelAuth,
    OAuthCredential,
};
use crate::http::client::HttpClient;
use crate::providers::normalize_radius_gateway_url;

const CALLBACK_HOST: &str = "127.0.0.1";
const CALLBACK_PORT: u16 = 1456;
const CALLBACK_PATH: &str = "/oauth/callback";
const TOKEN_EXPIRY_SKEW_MS: f64 = 60_000.0;
const LOGIN_METHOD_BROWSER: &str = "browser";
const LOGIN_METHOD_DEVICE_CODE: &str = "device-code";
const OAUTH_CLIENT_ID: &str = "pi-gateway";
const OAUTH_SCOPE: &str = "gateway offline_access";
const DEVICE_CODE_GRANT_TYPE: &str = "urn:ietf:params:oauth:grant-type:device_code";

/// Build the Radius [`OAuthAuth`] for `gateway` using default callback port `1456`.
#[must_use]
pub fn radius_oauth(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    name: &str,
    gateway: &str,
) -> OAuthAuth {
    radius_oauth_with_port(http, clock, name, gateway, CALLBACK_PORT)
}

/// Build the Radius [`OAuthAuth`] with a configurable loopback callback port (for tests).
#[must_use]
pub fn radius_oauth_with_port(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    name: &str,
    gateway: &str,
    callback_port: u16,
) -> OAuthAuth {
    let gateway = normalize_radius_gateway_url(gateway);
    let display_name = name.to_owned();
    let refresh_gateway = gateway.clone();
    OAuthAuth {
        name: display_name.clone(),
        is_subscription: false,
        login_label: None,
        signed_in_label: None,
        login: Some({
            let http = Arc::clone(http);
            let clock = Arc::clone(clock);
            Arc::new(move |interaction, _options| {
                let http = Arc::clone(&http);
                let clock = Arc::clone(&clock);
                let gateway = gateway.clone();
                let display_name = display_name.clone();
                Box::pin(async move {
                    login_radius(
                        &http,
                        &clock,
                        &gateway,
                        &display_name,
                        callback_port,
                        interaction,
                    )
                    .await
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
            Arc::new(move |credential, signal| {
                let http = Arc::clone(&http);
                let clock = Arc::clone(&clock);
                let gw = refresh_gateway.clone();
                Box::pin(async move {
                    let refresh = credential.refresh.expose_secret().to_owned();
                    let result = request_token(
                        &http,
                        &clock,
                        &gw,
                        &[
                            ("grant_type", "refresh_token"),
                            ("client_id", OAUTH_CLIENT_ID),
                            ("refresh_token", &refresh),
                        ],
                        &[&refresh],
                        &signal,
                    )
                    .await;
                    result.map_err(|err| match err {
                        TokenError::Other(e) | TokenError::OAuth { error: e, .. } => e,
                    })
                })
            })
        },
    }
}

enum TokenError {
    OAuth {
        code: Option<String>,
        error: crate::models_error::ModelsError,
    },
    Other(crate::models_error::ModelsError),
}

async fn request_token(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    gateway: &str,
    fields: &[(&str, &str)],
    secrets: &[&str],
    signal: &CancellationToken,
) -> Result<OAuthCredential, TokenError> {
    let url = format!("{gateway}/v1/oauth/token");
    let response = post_form(
        http,
        &url,
        fields,
        &[],
        secrets,
        OAUTH_REQUEST_TIMEOUT,
        signal,
    )
    .await
    .map_err(TokenError::Other)?;
    let obj = response.json_object();
    if !response.is_success() {
        let code = obj
            .as_ref()
            .and_then(|map| map.get("error"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let detail = super::safe_error_detail(obj.as_ref(), secrets);
        let message = match detail {
            Some(detail) => format!("Radius OAuth token request failed: {detail}"),
            None => format!("Radius OAuth token request failed: {}", response.status),
        };
        return Err(TokenError::OAuth {
            code,
            error: oauth_error(message),
        });
    }
    let obj =
        obj.ok_or_else(|| TokenError::Other(oauth_error("Invalid Radius OAuth token response")))?;
    let access = obj
        .get("access_token")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let refresh = obj
        .get("refresh_token")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let expires_in = obj
        .get("expires_in")
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0.0);
    let (Some(access), Some(refresh), Some(expires_in)) = (access, refresh, expires_in) else {
        return Err(TokenError::Other(oauth_error(
            "Radius OAuth token response missing required fields",
        )));
    };
    let mut extra = Map::new();
    if let Some(scope) = obj.get("scope").and_then(Value::as_str) {
        extra.insert(String::from("scope"), Value::from(scope));
    }
    Ok(OAuthCredential {
        access: SecretString::from(access.to_owned()),
        refresh: SecretString::from(refresh.to_owned()),
        expires: expires_in.mul_add(1000.0, clock()) - TOKEN_EXPIRY_SKEW_MS,
        extra,
        key_order: Vec::new(),
    })
}

async fn load_discovery(
    http: &Arc<HttpClient>,
    gateway: &str,
    signal: &CancellationToken,
) -> Result<String, crate::models_error::ModelsError> {
    let url = format!("{gateway}/v1/oauth");
    let response = get_bounded_json(
        http,
        &url,
        &[("accept", "application/json")],
        OAUTH_REQUEST_TIMEOUT,
        signal,
    )
    .await?;
    if !response.is_success() {
        return Err(oauth_error(format!(
            "Could not load Radius OAuth config: {}",
            response.status
        )));
    }
    let obj = response
        .json_object()
        .ok_or_else(|| oauth_error("Invalid Radius OAuth config"))?;
    let endpoint = obj
        .get("authorizationEndpoint")
        .and_then(Value::as_str)
        .and_then(trusted_http_url)
        .ok_or_else(|| oauth_error("Invalid Radius OAuth config"))?;
    Ok(endpoint)
}

async fn login_radius(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    gateway: &str,
    name: &str,
    callback_port: u16,
    interaction: Arc<dyn AuthInteraction>,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let method = interaction
        .prompt(AuthPrompt {
            kind: AuthPromptKind::Select {
                message: format!("Sign in to {name}:"),
                options: vec![
                    AuthSelectOption {
                        id: LOGIN_METHOD_BROWSER.to_owned(),
                        label: String::from("Sign in with browser (recommended)"),
                        description: None,
                    },
                    AuthSelectOption {
                        id: LOGIN_METHOD_DEVICE_CODE.to_owned(),
                        label: String::from(
                            "Sign in with device code (when signing in from another device)",
                        ),
                        description: None,
                    },
                ],
            },
            signal: Some(interaction.signal()),
        })
        .await?;
    match method.as_str() {
        LOGIN_METHOD_DEVICE_CODE => login_device_code(http, clock, gateway, interaction).await,
        LOGIN_METHOD_BROWSER => {
            let authorization_endpoint =
                load_discovery(http, gateway, &interaction.signal()).await?;
            login_browser(
                http,
                clock,
                gateway,
                &authorization_endpoint,
                callback_port,
                interaction,
            )
            .await
        }
        other => Err(oauth_error(format!(
            "Unknown {name} sign-in method: {other}"
        ))),
    }
}

async fn login_browser(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    gateway: &str,
    authorization_endpoint: &str,
    callback_port: u16,
    interaction: Arc<dyn AuthInteraction>,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let pkce = generate_pkce()?;
    let state = uuid::Uuid::new_v4().to_string();
    let signal = interaction.signal();
    let redirect_holder = Arc::new(std::sync::Mutex::new(format!(
        "http://{CALLBACK_HOST}:{callback_port}{CALLBACK_PATH}"
    )));
    let complete_http = Arc::clone(http);
    let complete_clock = Arc::clone(clock);
    let complete_gateway = gateway.to_owned();
    let complete_verifier = pkce.verifier.clone();
    let complete_signal = signal.clone();
    let complete_redirect = Arc::clone(&redirect_holder);

    let callback = CallbackServer::start(CallbackServerOptions {
        provider_name: String::from("Radius"),
        host: CALLBACK_HOST.to_owned(),
        port: callback_port,
        redirect_host: None,
        path: CALLBACK_PATH.to_owned(),
        state: Some(state.clone()),
        require_client_id: false,
        timeout: None,
        signal: signal.clone(),
        complete: Arc::new(move |params: CallbackParams| {
            let req_http = Arc::clone(&complete_http);
            let req_clock = Arc::clone(&complete_clock);
            let req_gateway = complete_gateway.clone();
            let verifier = complete_verifier.clone();
            let req_signal = complete_signal.clone();
            let redirect_uri = complete_redirect
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            Box::pin(async move {
                request_token(
                    &req_http,
                    &req_clock,
                    &req_gateway,
                    &[
                        ("grant_type", "authorization_code"),
                        ("client_id", OAUTH_CLIENT_ID),
                        ("redirect_uri", &redirect_uri),
                        ("code", &params.code),
                        ("code_verifier", &verifier),
                    ],
                    &[&params.code, &verifier],
                    &req_signal,
                )
                .await
                .map_err(|err| match err {
                    TokenError::Other(e) | TokenError::OAuth { error: e, .. } => e,
                })
            })
        }),
    })
    .await
    .map_err(|error| oauth_error(format!("Failed to start Radius callback server: {error}")))?;

    let redirect_uri = callback.redirect_uri().to_owned();
    redirect_holder
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone_from(&redirect_uri);

    let mut authorize_url = url::Url::parse(authorization_endpoint)
        .map_err(|_| oauth_error("Invalid Radius OAuth authorization endpoint"))?;
    authorize_url
        .query_pairs_mut()
        .append_pair("response_type", "code")
        .append_pair("client_id", OAUTH_CLIENT_ID)
        .append_pair("redirect_uri", &redirect_uri)
        .append_pair("scope", OAUTH_SCOPE)
        .append_pair("code_challenge", &pkce.challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("handoff", "url")
        .append_pair("state", &state);

    interaction.notify(AuthEvent::Progress {
        message: format!("Listening for OAuth callback on {redirect_uri}"),
    });
    interaction.notify(AuthEvent::AuthUrl {
        url: authorize_url.into(),
        instructions: Some(String::from("Continue in your browser.")),
    });

    let wait_res = callback.wait().await;
    callback.close().await;
    wait_res?.ok_or_else(|| oauth_error("OAuth callback did not complete."))
}

struct RadiusDevice {
    device_code: String,
    user_code: String,
    verification_uri: String,
    expires_in: f64,
    interval: Option<f64>,
}

async fn start_device_auth(
    http: &Arc<HttpClient>,
    gateway: &str,
    signal: &CancellationToken,
) -> Result<RadiusDevice, crate::models_error::ModelsError> {
    let url = format!("{gateway}/v1/oauth/device");
    let response = post_form(
        http,
        &url,
        &[("client_id", OAUTH_CLIENT_ID), ("scope", OAUTH_SCOPE)],
        &[],
        &[],
        OAUTH_REQUEST_TIMEOUT,
        signal,
    )
    .await?;
    let obj = response.json_object();
    if !response.is_success() {
        let detail = super::safe_error_detail(obj.as_ref(), &[]);
        return Err(oauth_error(match detail {
            Some(detail) => format!("Radius OAuth device authorization failed: {detail}"),
            None => format!(
                "Radius OAuth device authorization failed: {}",
                response.status
            ),
        }));
    }
    let obj = obj.ok_or_else(|| {
        oauth_error("Radius OAuth device authorization response is missing required fields")
    })?;
    let device_code = obj
        .get("device_code")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            oauth_error("Radius OAuth device authorization response is missing required fields")
        })?
        .to_owned();
    let user_code = obj
        .get("user_code")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            oauth_error("Radius OAuth device authorization response is missing required fields")
        })?
        .to_owned();
    let verification_uri = obj
        .get("verification_uri")
        .and_then(Value::as_str)
        .and_then(trusted_http_url)
        .ok_or_else(|| {
            oauth_error("Untrusted verification_uri in Radius OAuth device authorization response")
        })?;
    let expires_in = obj
        .get("expires_in")
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0.0)
        .ok_or_else(|| {
            oauth_error("Radius OAuth device authorization response is missing required fields")
        })?;
    let interval = obj
        .get("interval")
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0.0);
    Ok(RadiusDevice {
        device_code,
        user_code,
        verification_uri,
        expires_in,
        interval,
    })
}

async fn login_device_code(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    gateway: &str,
    interaction: Arc<dyn AuthInteraction>,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let signal = interaction.signal();
    let device = start_device_auth(http, gateway, &signal).await?;
    interaction.notify(AuthEvent::DeviceCode {
        user_code: device.user_code,
        verification_uri: device.verification_uri,
        open_browser_on_confirm: true,
        copy_code_on_confirm: true,
        interval_seconds: device.interval,
        expires_in_seconds: Some(device.expires_in),
    });
    let poll_http = Arc::clone(http);
    let poll_clock = Arc::clone(clock);
    let poll_gateway = gateway.to_owned();
    let poll_signal = signal.clone();
    let device_code = device.device_code;
    poll_device_code_flow(
        DeviceCodePollOptions {
            interval_seconds: device.interval,
            expires_in_seconds: Some(device.expires_in),
            wait_before_first_poll: false,
            signal: &signal,
            clock,
        },
        move || {
            let req_http = Arc::clone(&poll_http);
            let req_clock = Arc::clone(&poll_clock);
            let req_gateway = poll_gateway.clone();
            let req_signal = poll_signal.clone();
            let device_code = device_code.clone();
            Box::pin(async move {
                match request_token(
                    &req_http,
                    &req_clock,
                    &req_gateway,
                    &[
                        ("grant_type", DEVICE_CODE_GRANT_TYPE),
                        ("client_id", OAUTH_CLIENT_ID),
                        ("device_code", &device_code),
                    ],
                    &[&device_code],
                    &req_signal,
                )
                .await
                {
                    Ok(cred) => Ok(DevicePollResult::Complete(cred)),
                    Err(TokenError::OAuth { code, error }) => match code.as_deref() {
                        Some("authorization_pending") => Ok(DevicePollResult::Pending),
                        Some("slow_down") => Ok(DevicePollResult::SlowDown {
                            interval_seconds: None,
                        }),
                        Some("expired_token") => Ok(DevicePollResult::Failed(String::from(
                            "Device authorization expired.",
                        ))),
                        Some("access_denied") => Ok(DevicePollResult::Failed(String::from(
                            "Device authorization was denied.",
                        ))),
                        _ => Err(error),
                    },
                    Err(TokenError::Other(err)) => Err(err),
                }
            })
        },
    )
    .await
}
