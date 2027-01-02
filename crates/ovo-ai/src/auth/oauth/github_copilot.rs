// Ported from earendil-works/pi packages/ai/src/auth/oauth/github-copilot.ts (MIT).
//! GitHub Copilot device-code OAuth, token exchange, account `/models` policy
//! filtering, and opt-in model enabling.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use secrecy::{ExposeSecret as _, SecretString};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::device_code::{
    DeviceCodePollOptions, DevicePollResult, abortable_sleep, poll_device_code_flow,
};
use super::{
    OAUTH_REQUEST_TIMEOUT, OAuthHttpResponse, get_bounded_json, oauth_error, post_form, post_json,
    trusted_http_url,
};
use crate::auth::resolve::{AuthClock, OAuthAuth};
use crate::auth::types::{
    AuthEvent, AuthInteraction, AuthPrompt, AuthPromptKind, ModelAuth, OAuthCredential,
};
use crate::http::client::HttpClient;
use crate::http::retry::parse_http_date_ms;
use crate::provider::ModelType;

const CLIENT_ID_B64: &str = "SXYxLmI1MDdhMDhjODdlY2ZlOTg=";
const COPILOT_USER_AGENT: &str = "GitHubCopilotChat/0.35.0";
const COPILOT_EDITOR_VERSION: &str = "vscode/1.107.0";
const COPILOT_PLUGIN_VERSION: &str = "copilot-chat/0.35.0";
const COPILOT_INTEGRATION_ID: &str = "vscode-chat";
const COPILOT_API_VERSION: &str = "2026-06-01";
const INDIVIDUAL_BASE_URL: &str = "https://api.individual.githubcopilot.com";
const REFRESH_SKEW_MS: f64 = 5.0 * 60.0 * 1000.0;
const MODEL_REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

fn client_id() -> Result<String, crate::models_error::ModelsError> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(CLIENT_ID_B64)
        .map_err(|_| oauth_error("Invalid GitHub Copilot client ID"))?;
    String::from_utf8(bytes).map_err(|_| oauth_error("Invalid GitHub Copilot client ID"))
}

const fn copilot_headers() -> [(&'static str, &'static str); 4] {
    [
        ("user-agent", COPILOT_USER_AGENT),
        ("editor-version", COPILOT_EDITOR_VERSION),
        ("editor-plugin-version", COPILOT_PLUGIN_VERSION),
        ("copilot-integration-id", COPILOT_INTEGRATION_ID),
    ]
}

/// Optional endpoint overrides for GitHub Copilot OAuth (loopback tests).
#[derive(Clone, Debug, Default)]
pub struct CopilotEndpoints {
    /// Device authorization endpoint override.
    pub device_code_url: Option<String>,
    /// Device token endpoint override.
    pub access_token_url: Option<String>,
    /// Copilot token exchange endpoint override.
    pub copilot_token_url: Option<String>,
    /// Copilot API base URL override (also enables policy fallback when matching individual URL).
    pub api_base_url: Option<String>,
}

/// Normalize a GitHub Enterprise domain or URL to its hostname.
#[must_use]
pub fn normalize_domain(input: &str) -> Option<String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let candidate = if trimmed.contains("://") {
        trimmed.to_owned()
    } else {
        format!("https://{trimmed}")
    };
    let parsed = url::Url::parse(&candidate).ok()?;
    parsed.host_str().map(str::to_owned)
}

fn device_code_url(domain: &str, overrides: &CopilotEndpoints) -> String {
    overrides
        .device_code_url
        .clone()
        .unwrap_or_else(|| format!("https://{domain}/login/device/code"))
}

fn access_token_url(domain: &str, overrides: &CopilotEndpoints) -> String {
    overrides
        .access_token_url
        .clone()
        .unwrap_or_else(|| format!("https://{domain}/login/oauth/access_token"))
}

fn copilot_token_url(domain: &str, overrides: &CopilotEndpoints) -> String {
    overrides
        .copilot_token_url
        .clone()
        .unwrap_or_else(|| format!("https://api.{domain}/copilot_internal/v2/token"))
}

/// Extract the API base URL from a Copilot token's `proxy-ep=...` field.
#[must_use]
pub fn base_url_from_token(token: &str) -> Option<String> {
    let rest = token.split(';').find_map(|part| {
        let trimmed = part.trim();
        trimmed.strip_prefix("proxy-ep=")
    })?;
    let proxy_host = rest.trim();
    if proxy_host.is_empty() {
        return None;
    }
    let api_host = proxy_host
        .strip_prefix("proxy.")
        .map_or_else(|| proxy_host.to_owned(), |suffix| format!("api.{suffix}"));
    Some(format!("https://{api_host}"))
}

/// Resolve the GitHub Copilot API base URL from token `proxy-ep`, enterprise domain, or default.
#[must_use]
pub fn github_copilot_base_url(token: Option<&str>, enterprise_domain: Option<&str>) -> String {
    if let Some(token) = token
        && let Some(url) = base_url_from_token(token)
    {
        return url;
    }
    if let Some(domain) = enterprise_domain.filter(|d| !d.is_empty()) {
        return format!("https://copilot-api.{domain}");
    }
    INDIVIDUAL_BASE_URL.to_owned()
}

/// Build the GitHub Copilot [`OAuthAuth`] using production endpoints.
#[must_use]
pub fn github_copilot_oauth(http: &Arc<HttpClient>, clock: &AuthClock) -> OAuthAuth {
    github_copilot_oauth_with_endpoints(http, clock, CopilotEndpoints::default())
}

/// Build the GitHub Copilot [`OAuthAuth`] with custom endpoints (for tests).
#[must_use]
pub fn github_copilot_oauth_with_endpoints(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: CopilotEndpoints,
) -> OAuthAuth {
    OAuthAuth {
        name: String::from("GitHub Copilot"),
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
                Box::pin(async move { login_copilot(&http, &clock, &endpoints, interaction).await })
            })
        }),
        refresh: {
            let http = Arc::clone(http);
            let clock = Arc::clone(clock);
            Arc::new(move |credential, signal| {
                let http = Arc::clone(&http);
                let clock = Arc::clone(&clock);
                let endpoints = endpoints.clone();
                Box::pin(async move {
                    let domain = enterprise_domain_from_credential(&credential);
                    let refresh = credential.refresh.expose_secret().to_owned();
                    refresh_copilot_token(
                        &http,
                        &clock,
                        &endpoints,
                        &refresh,
                        domain.as_deref(),
                        &signal,
                    )
                    .await
                })
            })
        },
        to_auth: Arc::new(|credential| {
            let access = credential.access.clone();
            let domain = enterprise_domain_from_credential(credential);
            Box::pin(async move {
                let base_url =
                    github_copilot_base_url(Some(access.expose_secret()), domain.as_deref());
                Ok(ModelAuth {
                    api_key: Some(access),
                    base_url: Some(base_url),
                    ..ModelAuth::default()
                })
            })
        }),
    }
}

fn enterprise_domain_from_credential(credential: &OAuthCredential) -> Option<String> {
    credential
        .extra
        .get("enterpriseUrl")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .and_then(normalize_domain)
}

struct CopilotDevice {
    device_code: String,
    user_code: String,
    verification_uri: String,
    interval: Option<f64>,
    expires_in: f64,
}

async fn start_device_flow(
    http: &Arc<HttpClient>,
    domain: &str,
    endpoints: &CopilotEndpoints,
    signal: &CancellationToken,
) -> Result<CopilotDevice, crate::models_error::ModelsError> {
    let cid = client_id()?;
    let url = device_code_url(domain, endpoints);
    let response = post_form(
        http,
        &url,
        &[("client_id", &cid), ("scope", "read:user")],
        &[("user-agent", COPILOT_USER_AGENT)],
        &[],
        OAUTH_REQUEST_TIMEOUT,
        signal,
    )
    .await?;
    if !response.is_success() {
        return Err(oauth_error(format!(
            "GitHub device code request failed ({})",
            response.status
        )));
    }
    let obj = response
        .json_object()
        .ok_or_else(|| oauth_error("Invalid device code response"))?;
    let device_code = obj
        .get("device_code")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| oauth_error("Invalid device code response fields"))?
        .to_owned();
    let user_code = obj
        .get("user_code")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| oauth_error("Invalid device code response fields"))?
        .to_owned();
    let verification_uri = obj
        .get("verification_uri")
        .and_then(Value::as_str)
        .and_then(trusted_http_url)
        .ok_or_else(|| oauth_error("Untrusted verification_uri in device code response"))?;
    let expires_in = obj
        .get("expires_in")
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0.0)
        .ok_or_else(|| oauth_error("Invalid device code response fields"))?;
    let interval = match obj.get("interval") {
        None => None,
        Some(Value::Number(n)) => Some(
            n.as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| oauth_error("Invalid device code response fields"))?,
        ),
        Some(_) => return Err(oauth_error("Invalid device code response fields")),
    };
    Ok(CopilotDevice {
        device_code,
        user_code,
        verification_uri,
        interval,
        expires_in,
    })
}

async fn poll_github_token(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    domain: &str,
    endpoints: &CopilotEndpoints,
    device: &CopilotDevice,
    signal: &CancellationToken,
) -> Result<String, crate::models_error::ModelsError> {
    let cid = client_id()?;
    let url = access_token_url(domain, endpoints);
    let poll_http = Arc::clone(http);
    let poll_signal = signal.clone();
    let device_code = device.device_code.clone();
    poll_device_code_flow(
        DeviceCodePollOptions {
            interval_seconds: device.interval,
            expires_in_seconds: Some(device.expires_in),
            wait_before_first_poll: true,
            signal,
            clock,
        },
        move || {
            let poll_http = Arc::clone(&poll_http);
            let url = url.clone();
            let poll_signal = poll_signal.clone();
            let cid = cid.clone();
            let device_code = device_code.clone();
            Box::pin(async move {
                let response = post_form(
                    &poll_http,
                    &url,
                    &[
                        ("client_id", &cid),
                        ("device_code", &device_code),
                        ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
                    ],
                    &[("user-agent", COPILOT_USER_AGENT)],
                    &[&device_code],
                    OAUTH_REQUEST_TIMEOUT,
                    &poll_signal,
                )
                .await?;
                if !response.is_success() {
                    return Ok(DevicePollResult::Failed(format!(
                        "Device flow failed ({})",
                        response.status
                    )));
                }
                let obj = response
                    .json_object()
                    .ok_or_else(|| oauth_error("Invalid device token response"))?;
                if let Some(token) = obj
                    .get("access_token")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    return Ok(DevicePollResult::Complete(token.to_owned()));
                }
                let Some(err) = obj.get("error").and_then(Value::as_str) else {
                    return Ok(DevicePollResult::Failed(String::from(
                        "Invalid device token response",
                    )));
                };
                match err {
                    "authorization_pending" => Ok(DevicePollResult::Pending),
                    "slow_down" => Ok(DevicePollResult::SlowDown {
                        interval_seconds: obj
                            .get("interval")
                            .and_then(Value::as_f64)
                            .filter(|n| n.is_finite() && *n > 0.0),
                    }),
                    other => {
                        let desc = super::safe_error_detail(Some(&obj), &[&device_code]);
                        let msg = desc.map_or_else(
                            || format!("Device flow failed: {other}"),
                            |d| format!("Device flow failed: {other}: {d}"),
                        );
                        Ok(DevicePollResult::Failed(msg))
                    }
                }
            })
        },
    )
    .await
}

async fn exchange_copilot_token(
    http: &Arc<HttpClient>,
    endpoints: &CopilotEndpoints,
    github_token: &str,
    enterprise_domain: Option<&str>,
    signal: &CancellationToken,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let domain = enterprise_domain.unwrap_or("github.com");
    let url = copilot_token_url(domain, endpoints);
    let auth_header = format!("Bearer {github_token}");
    let mut headers = Vec::with_capacity(6);
    headers.push(("accept", "application/json"));
    headers.push(("authorization", auth_header.as_str()));
    headers.extend_from_slice(&copilot_headers());
    let response = get_bounded_json(http, &url, &headers, OAUTH_REQUEST_TIMEOUT, signal).await?;
    if !response.is_success() {
        return Err(oauth_error(format!(
            "Copilot token exchange failed ({})",
            response.status
        )));
    }
    let obj = response
        .json_object()
        .ok_or_else(|| oauth_error("Invalid Copilot token response"))?;
    let token = obj
        .get("token")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| oauth_error("Invalid Copilot token response fields"))?;
    let expires_at = obj
        .get("expires_at")
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite())
        .ok_or_else(|| oauth_error("Invalid Copilot token response fields"))?;
    let mut extra = Map::new();
    if let Some(enterprise) = enterprise_domain {
        extra.insert(String::from("enterpriseUrl"), Value::from(enterprise));
    }
    Ok(OAuthCredential {
        access: SecretString::from(token.to_owned()),
        refresh: SecretString::from(github_token.to_owned()),
        expires: expires_at.mul_add(1000.0, -REFRESH_SKEW_MS),
        extra,
        key_order: Vec::new(),
    })
}

#[derive(Clone, Copy)]
struct RetryPolicy {
    max_retries: u32,
    max_elapsed_ms: f64,
}

fn retry_after_delay_ms(response: &OAuthHttpResponse, retry: u32, now_ms: f64) -> Option<f64> {
    let raw = response.header_str("retry-after");
    let delay = match raw {
        Some(value) => {
            let trimmed = value.trim();
            if let Ok(seconds) = trimmed.parse::<f64>() {
                if !seconds.is_finite() {
                    return None;
                }
                seconds * 1000.0
            } else {
                let parsed = parse_http_date_ms(trimmed)?;
                (parsed as f64) - now_ms
            }
        }
        None => 500.0 * f64::from(1_u32 << retry),
    };
    Some(delay.max(0.0))
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "delay_ms is bounded to finite non-negative milliseconds"
)]
async fn with_rate_limit_retry<F>(
    policy: RetryPolicy,
    clock: &AuthClock,
    signal: &CancellationToken,
    mut send: F,
) -> Result<OAuthHttpResponse, crate::models_error::ModelsError>
where
    F: FnMut() -> crate::provider::BoxFuture<
        'static,
        Result<OAuthHttpResponse, crate::models_error::ModelsError>,
    >,
{
    let deadline = (policy.max_retries > 0 && policy.max_elapsed_ms > 0.0)
        .then(|| clock() + policy.max_elapsed_ms);
    let mut retry = 0_u32;
    loop {
        let response = send().await?;
        if response.status != 429 || retry >= policy.max_retries {
            return Ok(response);
        }
        let now = clock();
        let Some(delay_ms) = retry_after_delay_ms(&response, retry, now) else {
            return Ok(response);
        };
        if let Some(deadline) = deadline
            && delay_ms >= deadline - now
        {
            return Ok(response);
        }
        abortable_sleep(Duration::from_millis(delay_ms.floor() as u64), signal).await?;
        retry = retry.saturating_add(1);
    }
}

struct CopilotModelCatalog {
    available_model_ids: Vec<String>,
    classifier_model_ids: Vec<String>,
    policy_model_ids: Vec<String>,
}

fn known_copilot_chat_ids() -> HashSet<String> {
    crate::catalog::models("github-copilot", ModelType::Chat)
        .unwrap_or_default()
        .into_iter()
        .map(|model| crate::provider::model_ids(&model).1.to_owned())
        .collect()
}

fn parse_model_catalog(
    raw: &Map<String, Value>,
    allow_policy_fallback: bool,
) -> Result<CopilotModelCatalog, crate::models_error::ModelsError> {
    let data = raw
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| oauth_error("Invalid Copilot models response"))?;
    let known = known_copilot_chat_ids();
    let mut classifier_model_ids = Vec::new();
    let mut picker_model_ids = Vec::new();
    let mut enabled_model_ids = Vec::new();
    let mut unconfigured_candidates = Vec::new();

    for item in data {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(id) = obj.get("id").and_then(Value::as_str) else {
            continue;
        };
        let caps = obj.get("capabilities").and_then(Value::as_object);
        let tool_calls = caps
            .and_then(|c| c.get("supports"))
            .and_then(Value::as_object)
            .and_then(|s| s.get("tool_calls"))
            .and_then(Value::as_bool);
        if tool_calls == Some(false) {
            continue;
        }
        let kind = caps.and_then(|c| c.get("type")).and_then(Value::as_str);
        let picker_enabled = obj
            .get("model_picker_enabled")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let policy_state = obj
            .get("policy")
            .and_then(Value::as_object)
            .and_then(|p| p.get("state"))
            .and_then(Value::as_str);

        if kind == Some("decisions") && policy_state != Some("disabled") {
            classifier_model_ids.push(id.to_owned());
        }
        if picker_enabled && policy_state != Some("disabled") {
            picker_model_ids.push(id.to_owned());
        }
        if policy_state == Some("enabled") {
            enabled_model_ids.push(id.to_owned());
        }
        if policy_state == Some("unconfigured") && known.contains(id) {
            unconfigured_candidates.push((id.to_owned(), picker_enabled));
        }
    }

    let use_policy_fallback = allow_policy_fallback && picker_model_ids.is_empty();
    let available_model_ids = if !picker_model_ids.is_empty() || !allow_policy_fallback {
        picker_model_ids
    } else {
        enabled_model_ids
    };
    let policy_model_ids = unconfigured_candidates
        .into_iter()
        .filter(|(_, picker_enabled)| *picker_enabled || use_policy_fallback)
        .map(|(id, _)| id)
        .collect();
    Ok(CopilotModelCatalog {
        available_model_ids,
        classifier_model_ids,
        policy_model_ids,
    })
}

async fn fetch_models(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: &CopilotEndpoints,
    copilot_token: &str,
    enterprise_domain: Option<&str>,
    signal: &CancellationToken,
    policy: RetryPolicy,
) -> Result<CopilotModelCatalog, crate::models_error::ModelsError> {
    let base_url = endpoints
        .api_base_url
        .clone()
        .unwrap_or_else(|| github_copilot_base_url(Some(copilot_token), enterprise_domain));
    let allow_policy_fallback = base_url == INDIVIDUAL_BASE_URL;
    let url = format!("{base_url}/models");
    let auth_header = format!("Bearer {copilot_token}");
    let send_http = Arc::clone(http);
    let send_signal = signal.clone();
    let response = with_rate_limit_retry(policy, clock, signal, move || {
        let req_http = Arc::clone(&send_http);
        let url = url.clone();
        let auth_header = auth_header.clone();
        let req_signal = send_signal.clone();
        Box::pin(async move {
            let mut headers = Vec::with_capacity(7);
            headers.push(("accept", "application/json"));
            headers.push(("authorization", auth_header.as_str()));
            headers.extend_from_slice(&copilot_headers());
            headers.push(("x-github-api-version", COPILOT_API_VERSION));
            get_bounded_json(
                &req_http,
                &url,
                &headers,
                MODEL_REQUEST_TIMEOUT,
                &req_signal,
            )
            .await
        })
    })
    .await?;
    if !response.is_success() {
        return Err(oauth_error(format!(
            "Copilot models request failed ({})",
            response.status
        )));
    }
    let obj = response
        .json_object()
        .ok_or_else(|| oauth_error("Invalid Copilot models response"))?;
    parse_model_catalog(&obj, allow_policy_fallback)
}

async fn enable_model_policy(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: &CopilotEndpoints,
    token: &str,
    model_id: &str,
    enterprise_domain: Option<&str>,
    signal: &CancellationToken,
) -> Result<bool, crate::models_error::ModelsError> {
    let base_url = endpoints
        .api_base_url
        .clone()
        .unwrap_or_else(|| github_copilot_base_url(Some(token), enterprise_domain));
    let url = format!("{base_url}/models/{model_id}/policy");
    let auth_header = format!("Bearer {token}");
    let send_http = Arc::clone(http);
    let send_signal = signal.clone();
    let send_token = token.to_owned();
    let payload = serde_json::json!({ "state": "enabled" });
    let outcome = with_rate_limit_retry(
        RetryPolicy {
            max_retries: 2,
            max_elapsed_ms: 5000.0,
        },
        clock,
        signal,
        move || {
            let req_http = Arc::clone(&send_http);
            let url = url.clone();
            let auth_header = auth_header.clone();
            let send_token = send_token.clone();
            let req_signal = send_signal.clone();
            let payload = payload.clone();
            Box::pin(async move {
                let mut headers = Vec::with_capacity(7);
                headers.push(("authorization", auth_header.as_str()));
                headers.extend_from_slice(&copilot_headers());
                headers.push(("openai-intent", "chat-policy"));
                headers.push(("x-interaction-type", "chat-policy"));
                post_json(
                    &req_http,
                    &url,
                    &payload,
                    &headers,
                    &[&send_token],
                    MODEL_REQUEST_TIMEOUT,
                    &req_signal,
                )
                .await
            })
        },
    )
    .await;
    match outcome {
        Ok(response) if response.status == 429 => {
            Err(oauth_error("Copilot model policy rate limited (429)"))
        }
        Ok(response) => Ok(response.is_success()),
        Err(err) if signal.is_cancelled() => Err(err),
        // Uncertain POST outcome: never mark the model enabled.
        Err(_) => Ok(false),
    }
}

async fn enable_models(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: &CopilotEndpoints,
    token: &str,
    model_ids: &[String],
    enterprise_domain: Option<&str>,
    signal: &CancellationToken,
) -> Result<Vec<String>, crate::models_error::ModelsError> {
    let mut enabled = Vec::new();
    for id in model_ids {
        match enable_model_policy(http, clock, endpoints, token, id, enterprise_domain, signal)
            .await
        {
            Ok(true) => enabled.push(id.clone()),
            Ok(false) => {}
            Err(err) if signal.is_cancelled() => return Err(err),
            Err(_) => break,
        }
    }
    Ok(enabled)
}

async fn refresh_copilot_token(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: &CopilotEndpoints,
    github_token: &str,
    enterprise_domain: Option<&str>,
    signal: &CancellationToken,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let mut credential =
        exchange_copilot_token(http, endpoints, github_token, enterprise_domain, signal).await?;
    let models = fetch_models(
        http,
        clock,
        endpoints,
        credential.access.expose_secret(),
        enterprise_domain,
        signal,
        RetryPolicy {
            max_retries: 0,
            max_elapsed_ms: 0.0,
        },
    )
    .await?;
    credential.extra.insert(
        String::from("availableModelIds"),
        Value::from(models.available_model_ids),
    );
    credential.extra.insert(
        String::from("availableClassifierModelIds"),
        Value::from(models.classifier_model_ids),
    );
    Ok(credential)
}

async fn login_copilot(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: &CopilotEndpoints,
    interaction: Arc<dyn AuthInteraction>,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let signal = interaction.signal();
    let input = interaction
        .prompt(AuthPrompt {
            kind: AuthPromptKind::Text {
                message: String::from("GitHub Enterprise URL/domain (blank for github.com)"),
                placeholder: Some(String::from("company.ghe.com")),
            },
            signal: Some(signal.clone()),
        })
        .await?;
    if signal.is_cancelled() {
        return Err(oauth_error("Login cancelled"));
    }
    let trimmed = input.trim();
    let enterprise_domain = normalize_domain(&input);
    if !trimmed.is_empty() && enterprise_domain.is_none() {
        return Err(oauth_error("Invalid GitHub Enterprise URL/domain"));
    }
    let domain = enterprise_domain.as_deref().unwrap_or("github.com");
    let device = start_device_flow(http, domain, endpoints, &signal).await?;
    interaction.notify(AuthEvent::DeviceCode {
        user_code: device.user_code.clone(),
        verification_uri: device.verification_uri.clone(),
        open_browser_on_confirm: true,
        copy_code_on_confirm: true,
        interval_seconds: device.interval,
        expires_in_seconds: Some(device.expires_in),
    });
    let github_token = poll_github_token(http, clock, domain, endpoints, &device, &signal).await?;
    let mut credential = exchange_copilot_token(
        http,
        endpoints,
        &github_token,
        enterprise_domain.as_deref(),
        &signal,
    )
    .await?;
    let models = fetch_models(
        http,
        clock,
        endpoints,
        credential.access.expose_secret(),
        enterprise_domain.as_deref(),
        &signal,
        RetryPolicy {
            max_retries: 2,
            max_elapsed_ms: 5000.0,
        },
    )
    .await?;
    let enabled_ids = if models.policy_model_ids.is_empty() {
        Vec::new()
    } else {
        interaction.notify(AuthEvent::Progress {
            message: String::from("Enabling models..."),
        });
        enable_models(
            http,
            clock,
            endpoints,
            credential.access.expose_secret(),
            &models.policy_model_ids,
            enterprise_domain.as_deref(),
            &signal,
        )
        .await?
    };
    let mut seen = HashSet::new();
    let mut available: Vec<String> = Vec::new();
    for id in models.available_model_ids.into_iter().chain(enabled_ids) {
        if seen.insert(id.clone()) {
            available.push(id);
        }
    }
    credential
        .extra
        .insert(String::from("availableModelIds"), Value::from(available));
    credential.extra.insert(
        String::from("availableClassifierModelIds"),
        Value::from(models.classifier_model_ids),
    );
    Ok(credential)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_model_catalog_keeps_unconfigured_out_of_policy_fallback_available_ids() {
        let known_id = known_copilot_chat_ids()
            .into_iter()
            .next()
            .expect("copilot catalog has chat models");
        let raw = serde_json::json!({
            "data": [
                {
                    "id": known_id,
                    "model_picker_enabled": false,
                    "policy": { "state": "unconfigured" }
                },
                {
                    "id": "explicit-enabled",
                    "model_picker_enabled": false,
                    "policy": { "state": "enabled" }
                }
            ]
        });
        let parsed =
            parse_model_catalog(raw.as_object().expect("object"), true).expect("parse catalog");
        assert_eq!(parsed.available_model_ids, vec!["explicit-enabled"]);
        assert_eq!(parsed.policy_model_ids, vec![known_id]);
    }
}
