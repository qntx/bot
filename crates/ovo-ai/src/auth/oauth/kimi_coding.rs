// Ported from earendil-works/pi packages/ai/src/auth/oauth/kimi-coding.ts (MIT).
//! Kimi Code (subscription) RFC 8628 device-code OAuth flow and refresh.

use std::sync::Arc;
use std::time::Duration;

use secrecy::{ExposeSecret as _, SecretString};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::device_code::{
    DeviceCodePollOptions, DevicePollResult, abortable_sleep, poll_device_code_flow,
};
use super::{OAUTH_REQUEST_TIMEOUT, oauth_error, post_form, safe_error_detail, trusted_http_url};
use crate::auth::env::{Env, env_get};
use crate::auth::resolve::{AuthClock, OAuthAuth};
use crate::auth::types::{AuthEvent, AuthInteraction, ModelAuth, OAuthCredential};
use crate::http::client::HttpClient;

const CLIENT_ID: &str = "17e5f671-d194-4dfb-9706-5516cb48c098";
const DEFAULT_OAUTH_HOST: &str = "https://auth.kimi.com";
const DEVICE_CODE_TIMEOUT_SECONDS: f64 = 15.0 * 60.0;
const DEFAULT_POLL_INTERVAL_SECONDS: f64 = 5.0;
const REFRESH_MAX_RETRIES: u32 = 3;

fn resolve_oauth_host(env: &dyn Env) -> Result<String, crate::models_error::ModelsError> {
    let raw = env_get(env, "KIMI_CODE_OAUTH_HOST")
        .or_else(|| env_get(env, "KIMI_OAUTH_HOST"))
        .unwrap_or_else(|| DEFAULT_OAUTH_HOST.to_owned());
    let normalized =
        trusted_http_url(&raw).ok_or_else(|| oauth_error("Untrusted Kimi Code OAuth host URL"))?;
    Ok(normalized.trim_end_matches('/').to_owned())
}

/// Build the Kimi Code [`OAuthAuth`] reading optional `KIMI_CODE_OAUTH_HOST` from `env`.
#[must_use]
pub fn kimi_coding_oauth(
    http: &Arc<HttpClient>,
    env: &Arc<dyn Env>,
    clock: &AuthClock,
) -> OAuthAuth {
    OAuthAuth {
        name: String::from("Kimi Code (subscription)"),
        is_subscription: true,
        login_label: Some(String::from("Sign in with Kimi Code")),
        signed_in_label: None,
        login: Some({
            let http = Arc::clone(http);
            let env = Arc::clone(env);
            let clock = Arc::clone(clock);
            Arc::new(move |interaction, _options| {
                let http = Arc::clone(&http);
                let env = Arc::clone(&env);
                let clock = Arc::clone(&clock);
                Box::pin(async move { login_kimi(&http, env.as_ref(), &clock, interaction).await })
            })
        }),
        refresh: {
            let http = Arc::clone(http);
            let env = Arc::clone(env);
            let clock = Arc::clone(clock);
            Arc::new(move |credential, signal| {
                let http = Arc::clone(&http);
                let env = Arc::clone(&env);
                let clock = Arc::clone(&clock);
                Box::pin(async move {
                    let host = resolve_oauth_host(env.as_ref())?;
                    refresh_kimi(
                        &http,
                        &host,
                        &clock,
                        credential.refresh.expose_secret(),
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

struct KimiDevice {
    device_code: String,
    user_code: String,
    verification_uri_complete: String,
    interval_seconds: f64,
    expires_in_seconds: f64,
}

fn parse_token(
    json: &Map<String, Value>,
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
        return Err(oauth_error("Kimi Code token response missing fields"));
    };
    Ok(OAuthCredential {
        access: SecretString::from(access.to_owned()),
        refresh: SecretString::from(refresh.to_owned()),
        expires: expires_in.mul_add(1000.0, clock()),
        extra: Map::new(),
        key_order: Vec::new(),
    })
}

async fn start_device_auth(
    http: &Arc<HttpClient>,
    host: &str,
    signal: &CancellationToken,
) -> Result<KimiDevice, crate::models_error::ModelsError> {
    let url = format!("{host}/api/oauth/device_authorization");
    let response = post_form(
        http,
        &url,
        &[("client_id", CLIENT_ID)],
        &[],
        &[],
        OAUTH_REQUEST_TIMEOUT,
        signal,
    )
    .await?;
    if !response.is_success() {
        return Err(oauth_error(format!(
            "Kimi Code device authorization failed with status {}",
            response.status
        )));
    }
    let obj = response
        .json_object()
        .ok_or_else(|| oauth_error("Invalid Kimi Code device authorization response"))?;
    let device_code = obj
        .get("device_code")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| oauth_error("Invalid Kimi Code device authorization response"))?
        .to_owned();
    let user_code = obj
        .get("user_code")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| oauth_error("Invalid Kimi Code device authorization response"))?
        .to_owned();
    let _verification_uri = obj
        .get("verification_uri")
        .and_then(Value::as_str)
        .and_then(trusted_http_url)
        .ok_or_else(|| oauth_error("Invalid Kimi Code device authorization response"))?;
    let verification_uri_complete = obj
        .get("verification_uri_complete")
        .and_then(Value::as_str)
        .and_then(trusted_http_url)
        .ok_or_else(|| oauth_error("Invalid Kimi Code device authorization response"))?;
    let interval_seconds = obj
        .get("interval")
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0.0)
        .unwrap_or(DEFAULT_POLL_INTERVAL_SECONDS);
    let expires_in_seconds = obj
        .get("expires_in")
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0.0)
        .unwrap_or(DEVICE_CODE_TIMEOUT_SECONDS);
    Ok(KimiDevice {
        device_code,
        user_code,
        verification_uri_complete,
        interval_seconds,
        expires_in_seconds,
    })
}

async fn login_kimi(
    http: &Arc<HttpClient>,
    env: &dyn Env,
    clock: &AuthClock,
    interaction: Arc<dyn AuthInteraction>,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let host = resolve_oauth_host(env)?;
    let signal = interaction.signal();
    let device = start_device_auth(http, &host, &signal).await?;
    interaction.notify(AuthEvent::DeviceCode {
        user_code: device.user_code.clone(),
        verification_uri: device.verification_uri_complete.clone(),
        open_browser_on_confirm: true,
        copy_code_on_confirm: true,
        interval_seconds: Some(device.interval_seconds),
        expires_in_seconds: Some(device.expires_in_seconds),
    });
    let poll_http = Arc::clone(http);
    let poll_clock = Arc::clone(clock);
    let poll_signal = signal.clone();
    let url = format!("{host}/api/oauth/token");
    let device_code = device.device_code;
    poll_device_code_flow(
        DeviceCodePollOptions {
            interval_seconds: Some(device.interval_seconds),
            expires_in_seconds: Some(device.expires_in_seconds),
            wait_before_first_poll: true,
            signal: &signal,
            clock,
        },
        move || {
            let req_http = Arc::clone(&poll_http);
            let req_clock = Arc::clone(&poll_clock);
            let url = url.clone();
            let req_signal = poll_signal.clone();
            let device_code = device_code.clone();
            Box::pin(async move {
                let response = post_form(
                    &req_http,
                    &url,
                    &[
                        ("client_id", CLIENT_ID),
                        ("device_code", &device_code),
                        ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
                    ],
                    &[],
                    &[&device_code],
                    OAUTH_REQUEST_TIMEOUT,
                    &req_signal,
                )
                .await?;
                if response.status >= 500 {
                    return Ok(DevicePollResult::Failed(format!(
                        "Kimi Code device token request failed with status {}",
                        response.status
                    )));
                }
                let obj = response.json_object();
                if response.is_success()
                    && let Some(ref map) = obj
                    && map.get("access_token").and_then(Value::as_str).is_some()
                {
                    return match parse_token(map, &req_clock) {
                        Ok(cred) => Ok(DevicePollResult::Complete(cred)),
                        Err(err) => Ok(DevicePollResult::Failed(err.to_string())),
                    };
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
                    Some("expired_token") => Ok(DevicePollResult::Failed(String::from(
                        "Kimi Code device authorization expired. Please restart login.",
                    ))),
                    Some("access_denied") => Ok(DevicePollResult::Failed(String::from(
                        "Kimi Code login was denied.",
                    ))),
                    _ => {
                        let detail = safe_error_detail(obj.as_ref(), &[&device_code]);
                        let msg = match detail {
                            Some(d) => format!(
                                "Kimi Code device token request failed (status {}): {d}",
                                response.status
                            ),
                            None => format!(
                                "Kimi Code device token request failed (status {})",
                                response.status
                            ),
                        };
                        Ok(DevicePollResult::Failed(msg))
                    }
                }
            })
        },
    )
    .await
}

async fn refresh_kimi(
    http: &Arc<HttpClient>,
    host: &str,
    clock: &AuthClock,
    refresh_token: &str,
    signal: &CancellationToken,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let url = format!("{host}/api/oauth/token");
    let mut last_error: Option<crate::models_error::ModelsError> = None;
    for attempt in 0..=REFRESH_MAX_RETRIES {
        if attempt > 0 {
            let backoff_secs = 1_u64 << (attempt - 1);
            abortable_sleep(Duration::from_secs(backoff_secs), signal).await?;
        }
        if signal.is_cancelled() {
            return Err(oauth_error("Kimi Code token refresh aborted"));
        }
        let response = match post_form(
            http,
            &url,
            &[
                ("client_id", CLIENT_ID),
                ("grant_type", "refresh_token"),
                ("refresh_token", refresh_token),
            ],
            &[],
            &[refresh_token],
            OAUTH_REQUEST_TIMEOUT,
            signal,
        )
        .await
        {
            Ok(resp) => resp,
            Err(err) => {
                if signal.is_cancelled() {
                    return Err(oauth_error("Kimi Code token refresh aborted"));
                }
                last_error = Some(err);
                continue;
            }
        };
        let obj = response.json_object();
        if response.is_success() {
            let map =
                obj.ok_or_else(|| oauth_error("Kimi Code token refresh returned invalid JSON"))?;
            return parse_token(&map, clock);
        }
        let error_code = obj
            .as_ref()
            .and_then(|m| m.get("error"))
            .and_then(Value::as_str);
        if response.status == 401 || response.status == 403 || error_code == Some("invalid_grant") {
            let detail = safe_error_detail(obj.as_ref(), &[refresh_token]);
            return Err(oauth_error(match detail {
                Some(d) => format!(
                    "Kimi Code token refresh unauthorized (status {}): {d}",
                    response.status
                ),
                None => format!(
                    "Kimi Code token refresh unauthorized (status {})",
                    response.status
                ),
            }));
        }
        if (response.status == 429 || response.status >= 500) && attempt < REFRESH_MAX_RETRIES {
            last_error = Some(oauth_error(format!(
                "Kimi Code token refresh failed with status {}",
                response.status
            )));
            continue;
        }
        return Err(oauth_error(format!(
            "Kimi Code token refresh failed with status {}",
            response.status
        )));
    }
    Err(last_error.unwrap_or_else(|| oauth_error("Kimi Code token refresh failed")))
}
