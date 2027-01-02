// Ported from earendil-works/pi packages/ai/src/auth/oauth/meta.ts (MIT).
//! Meta (Muse subscription) RFC 8628 device-code flow plus API-key minting.

use std::sync::Arc;

use secrecy::{ExposeSecret as _, SecretString};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::device_code::{DeviceCodePollOptions, DevicePollResult, poll_device_code_flow};
use super::{
    OAUTH_REQUEST_TIMEOUT, oauth_error, post_form, post_json, safe_error_detail, trusted_http_url,
};
use crate::auth::resolve::{AuthClock, OAuthAuth};
use crate::auth::types::{AuthEvent, AuthInteraction, ModelAuth, OAuthCredential};
use crate::http::client::HttpClient;

const CLIENT_ID: &str = "1031625952748946";
const DEVICE_AUTHORIZATION_URL: &str = "https://auth.meta.com/oidc/device/authorization/";
const DEVICE_TOKEN_URL: &str = "https://auth.meta.com/oidc/device/token/";
const API_KEY_MINT_URL: &str = "https://api.meta.ai/muse-code/key";
const API_KEY_LIFETIME_MS: f64 = 24.0 * 60.0 * 60.0 * 1000.0;

/// Endpoint configuration for Meta OAuth (loopback-overridable in tests).
#[derive(Clone, Debug)]
pub struct MetaEndpoints {
    /// Device authorization endpoint.
    pub device_authorization_url: String,
    /// Device token polling endpoint.
    pub device_token_url: String,
    /// Muse Code API-key mint endpoint.
    pub api_key_mint_url: String,
}

impl Default for MetaEndpoints {
    fn default() -> Self {
        Self {
            device_authorization_url: DEVICE_AUTHORIZATION_URL.to_owned(),
            device_token_url: DEVICE_TOKEN_URL.to_owned(),
            api_key_mint_url: API_KEY_MINT_URL.to_owned(),
        }
    }
}

/// Build the Meta [`OAuthAuth`] using production endpoints.
#[must_use]
pub fn meta_oauth(http: &Arc<HttpClient>, clock: &AuthClock) -> OAuthAuth {
    meta_oauth_with_endpoints(http, clock, MetaEndpoints::default())
}

/// Build the Meta [`OAuthAuth`] with custom endpoints (for tests).
#[must_use]
pub fn meta_oauth_with_endpoints(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: MetaEndpoints,
) -> OAuthAuth {
    OAuthAuth {
        name: String::from("Meta (Muse subscription)"),
        is_subscription: true,
        login_label: Some(String::from("Sign in with Meta")),
        signed_in_label: None,
        login: Some({
            let http = Arc::clone(http);
            let clock = Arc::clone(clock);
            let endpoints = endpoints.clone();
            Arc::new(move |interaction, _options| {
                let http = Arc::clone(&http);
                let clock = Arc::clone(&clock);
                let endpoints = endpoints.clone();
                Box::pin(async move { login_meta(&http, &clock, &endpoints, interaction).await })
            })
        }),
        refresh: {
            let http = Arc::clone(http);
            let clock = Arc::clone(clock);
            let mint_url = endpoints.api_key_mint_url;
            Arc::new(move |credential, signal| {
                let http = Arc::clone(&http);
                let clock = Arc::clone(&clock);
                let mint_url = mint_url.clone();
                Box::pin(async move {
                    mint_api_key(
                        &http,
                        &clock,
                        &mint_url,
                        credential.refresh.expose_secret(),
                        &signal,
                    )
                    .await
                })
            })
        },
        to_auth: Arc::new(|credential| {
            let access = credential.access.clone();
            Box::pin(async move {
                Ok(ModelAuth {
                    api_key: Some(access),
                    ..ModelAuth::default()
                })
            })
        }),
    }
}

struct MetaDevice {
    device_code: String,
    user_code: String,
    verification_uri: String,
    interval_seconds: Option<f64>,
    expires_in_seconds: Option<f64>,
}

fn positive_number(value: Option<&Value>) -> Option<f64> {
    value
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0.0)
}

async fn start_device_auth(
    http: &Arc<HttpClient>,
    url: &str,
    signal: &CancellationToken,
) -> Result<MetaDevice, crate::models_error::ModelsError> {
    let response = post_form(
        http,
        url,
        &[("client_id", CLIENT_ID)],
        &[],
        &[],
        OAUTH_REQUEST_TIMEOUT,
        signal,
    )
    .await?;
    let obj = response.json_object();
    if !response.is_success() {
        let detail = safe_error_detail(obj.as_ref(), &[]);
        return Err(oauth_error(match detail {
            Some(d) => format!(
                "Meta device authorization failed with status {}: {d}",
                response.status
            ),
            None => format!(
                "Meta device authorization failed with status {}",
                response.status
            ),
        }));
    }
    let obj = obj.ok_or_else(|| oauth_error("Invalid Meta device authorization response"))?;
    let device_code = obj
        .get("device_code")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| oauth_error("Invalid Meta device authorization response"))?
        .to_owned();
    let user_code = obj
        .get("user_code")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| oauth_error("Invalid Meta device authorization response"))?
        .to_owned();
    let raw_uri = obj
        .get("verification_uri_complete")
        .or_else(|| obj.get("verification_uri"))
        .and_then(Value::as_str)
        .ok_or_else(|| oauth_error("Invalid Meta device authorization response"))?;
    let verification_uri = trusted_http_url(raw_uri)
        .ok_or_else(|| oauth_error("Untrusted verification URI in Meta response"))?;
    Ok(MetaDevice {
        device_code,
        user_code,
        verification_uri,
        interval_seconds: positive_number(obj.get("interval")),
        expires_in_seconds: positive_number(obj.get("expires_in")),
    })
}

async fn mint_api_key(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    mint_url: &str,
    identity_token: &str,
    signal: &CancellationToken,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let auth_header = format!("Bearer {identity_token}");
    let payload = serde_json::json!({});
    let response = post_json(
        http,
        mint_url,
        &payload,
        &[("authorization", &auth_header), ("x-api-version", "1.0.0")],
        &[identity_token],
        OAUTH_REQUEST_TIMEOUT,
        signal,
    )
    .await?;
    let obj = response.json_object();
    if response.status == 401 || response.status == 403 {
        let detail = safe_error_detail(obj.as_ref(), &[identity_token]);
        let suffix = detail.map_or_else(String::new, |d| format!(": {d}"));
        return Err(oauth_error(format!(
            "Meta session expired (status {}). Run `/login meta` to sign in again.{suffix}",
            response.status
        )));
    }
    if !response.is_success() {
        let detail = safe_error_detail(obj.as_ref(), &[identity_token]);
        let suffix = detail.map_or_else(String::new, |d| format!(": {d}"));
        return Err(oauth_error(format!(
            "Meta API key mint failed with status {}{suffix}",
            response.status
        )));
    }
    let obj = obj.ok_or_else(|| oauth_error("Meta did not issue an API key."))?;
    let api_key = obj
        .get("api_key")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let Some(api_key) = api_key else {
        let action_url = obj
            .get("action_url")
            .and_then(Value::as_str)
            .and_then(trusted_http_url);
        let msg = action_url.map_or_else(
            || String::from("Meta did not issue an API key."),
            |url| format!("Meta did not issue an API key. Complete setup at {url}"),
        );
        return Err(oauth_error(msg));
    };
    Ok(OAuthCredential {
        access: SecretString::from(api_key.to_owned()),
        refresh: SecretString::from(identity_token.to_owned()),
        expires: clock() + API_KEY_LIFETIME_MS,
        extra: Map::new(),
        key_order: Vec::new(),
    })
}

async fn login_meta(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: &MetaEndpoints,
    interaction: Arc<dyn AuthInteraction>,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let signal = interaction.signal();
    let device = start_device_auth(http, &endpoints.device_authorization_url, &signal).await?;
    interaction.notify(AuthEvent::DeviceCode {
        user_code: device.user_code.clone(),
        verification_uri: device.verification_uri.clone(),
        open_browser_on_confirm: true,
        copy_code_on_confirm: true,
        interval_seconds: device.interval_seconds,
        expires_in_seconds: device.expires_in_seconds,
    });
    let poll_http = Arc::clone(http);
    let poll_url = endpoints.device_token_url.clone();
    let poll_signal = signal.clone();
    let device_code = device.device_code;
    let identity_token = poll_device_code_flow(
        DeviceCodePollOptions {
            interval_seconds: device.interval_seconds,
            expires_in_seconds: device.expires_in_seconds,
            wait_before_first_poll: true,
            signal: &signal,
            clock,
        },
        move || {
            let req_http = Arc::clone(&poll_http);
            let url = poll_url.clone();
            let req_signal = poll_signal.clone();
            let device_code = device_code.clone();
            Box::pin(async move {
                let response = post_form(
                    &req_http,
                    &url,
                    &[
                        ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
                        ("device_code", &device_code),
                        ("client_id", CLIENT_ID),
                    ],
                    &[],
                    &[&device_code],
                    OAUTH_REQUEST_TIMEOUT,
                    &req_signal,
                )
                .await?;
                let obj = response.json_object();
                if response.is_success()
                    && let Some(token) = obj
                        .as_ref()
                        .and_then(|m| m.get("access_token"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                {
                    return Ok(DevicePollResult::Complete(token.to_owned()));
                }
                let error = obj
                    .as_ref()
                    .and_then(|m| m.get("error"))
                    .and_then(Value::as_str);
                match error {
                    Some("authorization_pending") => Ok(DevicePollResult::Pending),
                    Some("slow_down") => Ok(DevicePollResult::SlowDown {
                        interval_seconds: positive_number(
                            obj.as_ref().and_then(|m| m.get("interval")),
                        ),
                    }),
                    Some("access_denied") => Ok(DevicePollResult::Failed(String::from(
                        "Meta login was denied.",
                    ))),
                    Some("expired_token") => Ok(DevicePollResult::Failed(String::from(
                        "Meta device authorization expired. Please restart login.",
                    ))),
                    _ => {
                        let detail = safe_error_detail(obj.as_ref(), &[&device_code]);
                        let suffix = detail.map_or_else(String::new, |d| format!(": {d}"));
                        Ok(DevicePollResult::Failed(format!(
                            "Meta device token request failed with status {}{suffix}",
                            response.status
                        )))
                    }
                }
            })
        },
    )
    .await?;
    interaction.notify(AuthEvent::Progress {
        message: String::from("Enabling Meta Model API access..."),
    });
    mint_api_key(
        http,
        clock,
        &endpoints.api_key_mint_url,
        &identity_token,
        &signal,
    )
    .await
}
