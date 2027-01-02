// Ported from earendil-works/pi packages/ai/src/auth/oauth/xai.ts (MIT).
//! xAI (`SuperGrok` / X Premium) RFC 8628 device-code OAuth flow and refresh.

use std::sync::Arc;

use secrecy::{ExposeSecret as _, SecretString};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::device_code::{DeviceCodePollOptions, DevicePollResult, poll_device_code_flow};
use super::{OAUTH_REQUEST_TIMEOUT, oauth_error, post_form, safe_error_detail};
use crate::auth::resolve::{AuthClock, OAuthAuth};
use crate::auth::types::{AuthEvent, AuthInteraction, ModelAuth, OAuthCredential};
use crate::http::client::HttpClient;

const XAI_CLIENT_ID: &str = "b1a00492-073a-47ea-816f-4c329264a828";
const XAI_SCOPE: &str = "openid profile email offline_access grok-cli:access api:access";
const XAI_DEVICE_CODE_URL: &str = "https://auth.x.ai/oauth2/device/code";
const XAI_TOKEN_URL: &str = "https://auth.x.ai/oauth2/token";
const REFRESH_SKEW_MS: f64 = 5.0 * 60.0 * 1000.0;
const DEFAULT_TOKEN_LIFETIME_SECONDS: f64 = 3600.0;

/// Endpoint configuration for xAI OAuth (loopback-overridable in tests).
#[derive(Clone, Debug)]
pub struct XaiEndpoints {
    /// Device authorization endpoint.
    pub device_code_url: String,
    /// Token polling and refresh endpoint.
    pub token_url: String,
}

impl Default for XaiEndpoints {
    fn default() -> Self {
        Self {
            device_code_url: XAI_DEVICE_CODE_URL.to_owned(),
            token_url: XAI_TOKEN_URL.to_owned(),
        }
    }
}

/// Build the xAI [`OAuthAuth`] using production endpoints.
#[must_use]
pub fn xai_oauth(http: &Arc<HttpClient>, clock: &AuthClock) -> OAuthAuth {
    xai_oauth_with_endpoints(http, clock, XaiEndpoints::default())
}

/// Build the xAI [`OAuthAuth`] with custom endpoints (for tests).
#[must_use]
pub fn xai_oauth_with_endpoints(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: XaiEndpoints,
) -> OAuthAuth {
    OAuthAuth {
        name: String::from("xAI (Grok/X subscription)"),
        is_subscription: true,
        login_label: Some(String::from("Sign in with SuperGrok or X Premium")),
        signed_in_label: None,
        login: Some({
            let http = Arc::clone(http);
            let clock = Arc::clone(clock);
            let endpoints = endpoints.clone();
            Arc::new(move |interaction, _options| {
                let http = Arc::clone(&http);
                let clock = Arc::clone(&clock);
                let endpoints = endpoints.clone();
                Box::pin(async move { login_xai(&http, &clock, &endpoints, interaction).await })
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
                    refresh_xai(
                        &http,
                        &clock,
                        &token_url,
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

fn validate_https_uri(raw: &str) -> Result<String, crate::models_error::ModelsError> {
    let parsed = url::Url::parse(raw)
        .map_err(|_| oauth_error("Untrusted verification URI in xAI OAuth response"))?;
    if parsed.scheme() != "https" {
        return Err(oauth_error(
            "Untrusted verification URI in xAI OAuth response",
        ));
    }
    Ok(parsed.into())
}

fn required_string<'a>(
    obj: &'a Map<String, Value>,
    field: &str,
) -> Result<&'a str, crate::models_error::ModelsError> {
    obj.get(field)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| oauth_error(format!("Invalid xAI OAuth response field: {field}")))
}

fn positive_number(
    obj: &Map<String, Value>,
    field: &str,
) -> Result<f64, crate::models_error::ModelsError> {
    obj.get(field)
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0.0)
        .ok_or_else(|| oauth_error(format!("Invalid xAI OAuth response field: {field}")))
}

fn credential_from_token(
    obj: &Map<String, Value>,
    previous_refresh: Option<&str>,
    clock: &AuthClock,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let access = required_string(obj, "access_token")?;
    let refresh = match (obj.get("refresh_token"), previous_refresh) {
        (None, Some(prev)) => prev,
        _ => required_string(obj, "refresh_token")?,
    };
    let expires_in = if obj.contains_key("expires_in") {
        positive_number(obj, "expires_in")?
    } else {
        DEFAULT_TOKEN_LIFETIME_SECONDS
    };
    Ok(OAuthCredential {
        access: SecretString::from(access.to_owned()),
        refresh: SecretString::from(refresh.to_owned()),
        expires: expires_in.mul_add(1000.0, clock()) - REFRESH_SKEW_MS,
        extra: Map::new(),
        key_order: Vec::new(),
    })
}

struct XaiDevice {
    device_code: String,
    user_code: String,
    verification_uri: String,
    verification_uri_complete: Option<String>,
    interval_seconds: Option<f64>,
    expires_in_seconds: f64,
}

async fn start_device_auth(
    http: &Arc<HttpClient>,
    url: &str,
    signal: &CancellationToken,
) -> Result<XaiDevice, crate::models_error::ModelsError> {
    let response = post_form(
        http,
        url,
        &[
            ("client_id", XAI_CLIENT_ID),
            ("scope", XAI_SCOPE),
            ("referrer", "pi"),
        ],
        &[],
        &[],
        OAUTH_REQUEST_TIMEOUT,
        signal,
    )
    .await?;
    let obj = response.json_object();
    if !response.is_success() {
        let detail = safe_error_detail(obj.as_ref(), &[]);
        let suffix = detail.map_or_else(String::new, |d| format!(": {d}"));
        return Err(oauth_error(format!(
            "xAI OAuth device authorization failed (HTTP {}){suffix}",
            response.status
        )));
    }
    let obj = obj.ok_or_else(|| oauth_error("Invalid xAI OAuth device response"))?;
    let interval_seconds = obj
        .get("interval")
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0.0);
    let verification_uri_complete = match obj
        .get("verification_uri_complete")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => Some(validate_https_uri(raw)?),
        None => None,
    };
    Ok(XaiDevice {
        device_code: required_string(&obj, "device_code")?.to_owned(),
        user_code: required_string(&obj, "user_code")?.to_owned(),
        verification_uri: validate_https_uri(required_string(&obj, "verification_uri")?)?,
        verification_uri_complete,
        interval_seconds,
        expires_in_seconds: positive_number(&obj, "expires_in")?,
    })
}

async fn login_xai(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: &XaiEndpoints,
    interaction: Arc<dyn AuthInteraction>,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let signal = interaction.signal();
    let device = start_device_auth(http, &endpoints.device_code_url, &signal).await?;
    let verification_uri = device
        .verification_uri_complete
        .clone()
        .unwrap_or(device.verification_uri);
    interaction.notify(AuthEvent::DeviceCode {
        user_code: device.user_code,
        verification_uri,
        open_browser_on_confirm: true,
        copy_code_on_confirm: true,
        interval_seconds: device.interval_seconds,
        expires_in_seconds: Some(device.expires_in_seconds),
    });
    let poll_http = Arc::clone(http);
    let poll_clock = Arc::clone(clock);
    let poll_url = endpoints.token_url.clone();
    let poll_signal = signal.clone();
    let device_code = device.device_code;
    poll_device_code_flow(
        DeviceCodePollOptions {
            interval_seconds: device.interval_seconds,
            expires_in_seconds: Some(device.expires_in_seconds),
            wait_before_first_poll: true,
            signal: &signal,
            clock,
        },
        move || {
            let req_http = Arc::clone(&poll_http);
            let req_clock = Arc::clone(&poll_clock);
            let url = poll_url.clone();
            let req_signal = poll_signal.clone();
            let device_code = device_code.clone();
            Box::pin(async move {
                let response = post_form(
                    &req_http,
                    &url,
                    &[
                        ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
                        ("client_id", XAI_CLIENT_ID),
                        ("device_code", &device_code),
                    ],
                    &[],
                    &[&device_code],
                    OAUTH_REQUEST_TIMEOUT,
                    &req_signal,
                )
                .await?;
                let obj = response.json_object();
                if response.is_success() {
                    let map = obj.ok_or_else(|| oauth_error("Invalid xAI OAuth token response"))?;
                    return Ok(DevicePollResult::Complete(credential_from_token(
                        &map, None, &req_clock,
                    )?));
                }
                let error = obj
                    .as_ref()
                    .and_then(|m| m.get("error"))
                    .and_then(Value::as_str);
                match error {
                    Some("authorization_pending") => Ok(DevicePollResult::Pending),
                    Some("slow_down") => Ok(DevicePollResult::SlowDown {
                        interval_seconds: obj
                            .as_ref()
                            .and_then(|m| m.get("interval"))
                            .and_then(Value::as_f64)
                            .filter(|n| n.is_finite() && *n > 0.0),
                    }),
                    Some("access_denied" | "authorization_denied") => Ok(DevicePollResult::Failed(
                        String::from("xAI device authorization was denied"),
                    )),
                    Some("expired_token") => Ok(DevicePollResult::Failed(String::from(
                        "xAI device code expired",
                    ))),
                    _ => {
                        let detail = safe_error_detail(obj.as_ref(), &[&device_code]);
                        let suffix = detail.map_or_else(String::new, |d| format!(": {d}"));
                        Ok(DevicePollResult::Failed(format!(
                            "xAI OAuth device token polling failed (HTTP {}){suffix}",
                            response.status
                        )))
                    }
                }
            })
        },
    )
    .await
}

async fn refresh_xai(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    token_url: &str,
    refresh_token: &str,
    signal: &CancellationToken,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let response = post_form(
        http,
        token_url,
        &[
            ("grant_type", "refresh_token"),
            ("client_id", XAI_CLIENT_ID),
            ("refresh_token", refresh_token),
        ],
        &[],
        &[refresh_token],
        OAUTH_REQUEST_TIMEOUT,
        signal,
    )
    .await?;
    let obj = response.json_object();
    if !response.is_success() {
        let detail = safe_error_detail(obj.as_ref(), &[refresh_token]);
        let suffix = detail.map_or_else(String::new, |d| format!(": {d}"));
        return Err(oauth_error(format!(
            "xAI OAuth token refresh failed (HTTP {}){suffix}",
            response.status
        )));
    }
    let map = obj.ok_or_else(|| oauth_error("Invalid xAI OAuth token response"))?;
    credential_from_token(&map, Some(refresh_token), clock)
}
