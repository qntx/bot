// Ported from earendil-works/pi packages/ai/src/auth/oauth/openai-codex.ts (MIT).
//! `OpenAI` Codex OAuth browser (PKCE + loopback/manual) and device-code flows,
//! plus refresh token exchange.

use std::sync::Arc;
use std::time::Duration;

use secrecy::SecretString;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use super::callback_server::{
    CallbackOrManual, CallbackParams, CallbackServer, CallbackServerOptions,
    callback_host_from_env, wait_for_callback_or_manual_input,
};
use super::device_code::{DeviceCodePollOptions, DevicePollResult, poll_device_code_flow};
use super::pkce::{generate_pkce, random_hex};
use super::{
    OAUTH_REQUEST_TIMEOUT, oauth_error, parse_authorization_input, post_form, post_json,
    read_bounded_body,
};
use crate::auth::env::Env;
use crate::auth::resolve::{AuthClock, OAuthAuth};
use crate::auth::types::{
    AuthEvent, AuthInteraction, AuthPrompt, AuthPromptKind, AuthSelectOption, LoginOptions,
    ModelAuth, OAuthCredential,
};
use crate::http::client::HttpClient;

const OPENAI_CODEX_CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
/// `https://auth.openai.com/oauth/token`.
pub const OPENAI_CODEX_TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
const AUTHORIZE_URL: &str = "https://auth.openai.com/oauth/authorize";
const REDIRECT_URI: &str = "http://localhost:1455/auth/callback";
const DEVICE_USER_CODE_URL: &str = "https://auth.openai.com/api/accounts/deviceauth/usercode";
const DEVICE_TOKEN_URL: &str = "https://auth.openai.com/api/accounts/deviceauth/token";
const DEVICE_VERIFICATION_URI: &str = "https://auth.openai.com/codex/device";
const DEVICE_REDIRECT_URI: &str = "https://auth.openai.com/deviceauth/callback";
const DEVICE_CODE_TIMEOUT_SECONDS: f64 = 15.0 * 60.0;
const CALLBACK_PORT: u16 = 1455;
const CALLBACK_PATH: &str = "/auth/callback";
const SCOPE: &str = "openid profile email offline_access";
const JWT_CLAIM_PATH: &str = "https://api.openai.com/auth";
const BROWSER_METHOD: &str = "browser";
const DEVICE_CODE_METHOD: &str = "device_code";

/// Endpoint configuration for `OpenAI` Codex OAuth (loopback-overridable in tests).
#[derive(Clone, Debug)]
pub struct CodexEndpoints {
    /// Browser authorization endpoint.
    pub authorize_url: String,
    /// Token exchange and refresh endpoint.
    pub token_url: String,
    /// Device user-code endpoint.
    pub device_user_code_url: String,
    /// Device polling endpoint.
    pub device_token_url: String,
    /// Device verification URI shown to the user.
    pub device_verification_uri: String,
    /// Redirect URI used in device-code token exchange.
    pub device_redirect_uri: String,
    /// Loopback callback port (`1455` in production).
    pub callback_port: u16,
    /// Loopback redirect URI sent to authorize and token endpoints.
    pub redirect_uri: String,
    /// Loopback bind host (`127.0.0.1` in production).
    pub callback_host: String,
}

impl Default for CodexEndpoints {
    fn default() -> Self {
        Self {
            authorize_url: AUTHORIZE_URL.to_owned(),
            token_url: OPENAI_CODEX_TOKEN_URL.to_owned(),
            device_user_code_url: DEVICE_USER_CODE_URL.to_owned(),
            device_token_url: DEVICE_TOKEN_URL.to_owned(),
            device_verification_uri: DEVICE_VERIFICATION_URI.to_owned(),
            device_redirect_uri: DEVICE_REDIRECT_URI.to_owned(),
            callback_port: CALLBACK_PORT,
            redirect_uri: REDIRECT_URI.to_owned(),
            callback_host: String::from("127.0.0.1"),
        }
    }
}

/// Build the `OpenAI` Codex [`OAuthAuth`] using production endpoints.
#[must_use]
pub fn openai_codex_oauth(http: &Arc<HttpClient>, clock: &AuthClock) -> OAuthAuth {
    openai_codex_oauth_with_endpoints(http, clock, CodexEndpoints::default(), None)
}

/// Build the `OpenAI` Codex [`OAuthAuth`] with custom endpoints (for tests).
#[must_use]
pub fn openai_codex_oauth_with_endpoints(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    mut endpoints: CodexEndpoints,
    env: Option<Arc<dyn Env>>,
) -> OAuthAuth {
    if let Some(env) = env {
        endpoints.callback_host = callback_host_from_env(env.as_ref());
    }
    OAuthAuth {
        name: String::from("OpenAI (ChatGPT Plus/Pro)"),
        is_subscription: true,
        login_label: None,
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
                    login_codex(&http, &clock, &endpoints, interaction, options).await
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
                    refresh_access_token_for_url(&http, &credential, &signal, &token_url, &clock)
                        .await
                })
            })
        },
    }
}

fn decode_jwt_payload(token: &str) -> Option<Value> {
    use base64::{
        Engine as _, alphabet,
        engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig},
    };
    const ATOB: GeneralPurpose = GeneralPurpose::new(
        &alphabet::STANDARD,
        GeneralPurposeConfig::new()
            .with_decode_padding_mode(DecodePaddingMode::Indifferent)
            .with_decode_allow_trailing_bits(true),
    );
    let mut parts = token.split('.');
    let payload = parts.nth(1)?;
    parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let payload: String = payload
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    if payload.ends_with('=') && !payload.len().is_multiple_of(4) {
        return None;
    }
    let latin1: String = ATOB
        .decode(payload)
        .ok()?
        .into_iter()
        .map(char::from)
        .collect();
    serde_json::from_str(&latin1).ok()
}

/// Extract `chatgpt_account_id` from the access token JWT payload claim path.
#[must_use]
pub fn account_id(access_token: &str) -> Option<String> {
    decode_jwt_payload(access_token)?
        .get(JWT_CLAIM_PATH)
        .and_then(|claim| claim.get("chatgpt_account_id"))
        .and_then(Value::as_str)
        .filter(|id| !id.trim().is_empty())
        .map(str::to_owned)
}

fn build_credential_from_json(
    json: &Value,
    existing: Option<&OAuthCredential>,
    clock: &AuthClock,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let access = json.get("access_token").and_then(Value::as_str);
    let refresh = json.get("refresh_token").and_then(Value::as_str);
    let expires_in = json.get("expires_in").and_then(Value::as_f64);
    let (Some(access), Some(refresh), Some(expires_in)) = (access, refresh, expires_in) else {
        return Err(oauth_error(
            "OpenAI Codex token response missing required fields",
        ));
    };
    let expires = expires_in.mul_add(1000.0, clock());
    if refresh.is_empty() || expires_in <= 0.0 || !expires.is_finite() {
        return Err(oauth_error("Invalid OpenAI Codex token response"));
    }
    let Some(account) = account_id(access) else {
        return Err(oauth_error("Failed to extract accountId from token"));
    };
    let mut extra = existing.map_or_else(serde_json::Map::new, |c| c.extra.clone());
    extra.insert(String::from("accountId"), Value::from(account));
    Ok(OAuthCredential {
        access: SecretString::from(access.to_owned()),
        refresh: SecretString::from(refresh.to_owned()),
        expires,
        extra,
        key_order: existing.map_or_else(Vec::new, |c| c.key_order.clone()),
    })
}

/// POST the Codex refresh grant and rebuild the credential with updated `accountId`.
///
/// # Errors
/// `ModelsErrorCode::Oauth` for transport, size, shape, and account-id failures.
pub async fn refresh_access_token_for_url(
    http: &Arc<HttpClient>,
    credential: &OAuthCredential,
    signal: &CancellationToken,
    token_url: &str,
    clock: &AuthClock,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    use secrecy::ExposeSecret as _;

    let form = crate::auth::gcp::url_search_params(&[
        ("grant_type", "refresh_token"),
        ("refresh_token", credential.refresh.expose_secret()),
        ("client_id", OPENAI_CODEX_CLIENT_ID),
    ]);
    let response = http
        .send_single(
            token_url,
            &bytes::Bytes::from(form),
            &[("content-type", "application/x-www-form-urlencoded")],
            &mut crate::auth::redact::CredentialRedactor::unconfigured(),
            None,
            signal,
        )
        .await
        .map_err(|_| oauth_error("OpenAI Codex token request failed"))?;
    if !response.status().is_success() {
        return Err(oauth_error("OpenAI Codex token request rejected"));
    }
    let body = read_bounded_body(
        response,
        signal,
        "OpenAI Codex token refresh response too large",
        "OpenAI Codex token read failed",
        "OpenAI Codex token refresh aborted",
    )
    .await?;
    let json: Value = serde_json::from_slice(&body)
        .map_err(|_| oauth_error("Invalid OpenAI Codex token response"))?;
    build_credential_from_json(&json, Some(credential), clock)
}

async fn exchange_code(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    token_url: &str,
    code: &str,
    verifier: &str,
    redirect_uri: &str,
    signal: &CancellationToken,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let response = post_form(
        http,
        token_url,
        &[
            ("grant_type", "authorization_code"),
            ("client_id", OPENAI_CODEX_CLIENT_ID),
            ("code", code),
            ("code_verifier", verifier),
            ("redirect_uri", redirect_uri),
        ],
        &[],
        &[code, verifier],
        OAUTH_REQUEST_TIMEOUT,
        signal,
    )
    .await?;
    if !response.is_success() {
        return Err(oauth_error(format!(
            "OpenAI Codex token exchange failed ({})",
            response.status
        )));
    }
    let json = response
        .json_value()
        .ok_or_else(|| oauth_error("Invalid OpenAI Codex token response"))?;
    build_credential_from_json(&json, None, clock)
}

async fn login_codex(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: &CodexEndpoints,
    interaction: Arc<dyn AuthInteraction>,
    options: LoginOptions,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let method = interaction
        .prompt(AuthPrompt {
            kind: AuthPromptKind::Select {
                message: String::from("Select OpenAI Codex login method:"),
                options: vec![
                    AuthSelectOption {
                        id: BROWSER_METHOD.to_owned(),
                        label: String::from("Browser login (default)"),
                        description: None,
                    },
                    AuthSelectOption {
                        id: DEVICE_CODE_METHOD.to_owned(),
                        label: String::from("Device code login (headless)"),
                        description: None,
                    },
                ],
            },
            signal: Some(interaction.signal()),
        })
        .await?;
    match method.as_str() {
        DEVICE_CODE_METHOD => login_device_code(http, clock, endpoints, interaction).await,
        BROWSER_METHOD => login_browser(http, clock, endpoints, interaction, options).await,
        other => Err(oauth_error(format!(
            "Unknown OpenAI Codex login method: {other}"
        ))),
    }
}

async fn login_browser(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: &CodexEndpoints,
    interaction: Arc<dyn AuthInteraction>,
    options: LoginOptions,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let pkce = generate_pkce()?;
    let state = random_hex(16)?;
    let originator = options.agent_name.as_deref().unwrap_or("ovo");
    let mut authorize_url = url::Url::parse(&endpoints.authorize_url)
        .map_err(|_| oauth_error("Invalid OpenAI Codex authorize URL"))?;
    authorize_url
        .query_pairs_mut()
        .append_pair("response_type", "code")
        .append_pair("client_id", OPENAI_CODEX_CLIENT_ID)
        .append_pair("redirect_uri", &endpoints.redirect_uri)
        .append_pair("scope", SCOPE)
        .append_pair("code_challenge", &pkce.challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("state", &state)
        .append_pair("id_token_add_organizations", "true")
        .append_pair("codex_cli_simplified_flow", "true")
        .append_pair("originator", originator);

    let signal = interaction.signal();
    let callback = CallbackServer::start(CallbackServerOptions {
        provider_name: String::from("OpenAI"),
        host: endpoints.callback_host.clone(),
        port: endpoints.callback_port,
        redirect_host: None,
        path: CALLBACK_PATH.to_owned(),
        state: Some(state.clone()),
        require_client_id: false,
        timeout: None,
        signal: signal.clone(),
        complete: Arc::new(|params: CallbackParams| Box::pin(async move { Ok(params.code) })),
    })
    .await
    .ok();

    interaction.notify(AuthEvent::AuthUrl {
        url: authorize_url.into(),
        instructions: Some(String::from(
            "A browser window should open. Complete login to finish.",
        )),
    });

    let code_result = wait_for_callback_or_manual_input(
        &interaction,
        callback.as_ref(),
        "Complete login in your browser, or paste the authorization code / redirect URL here:",
        &endpoints.redirect_uri,
    )
    .await;
    if let Some(cb) = &callback {
        cb.close().await;
    }
    let code = match code_result? {
        CallbackOrManual::Callback(code) => code,
        CallbackOrManual::Manual(input) => {
            let parsed = parse_authorization_input(&input);
            if let Some(given_state) = parsed.state.as_deref()
                && given_state != state
            {
                return Err(oauth_error("State mismatch"));
            }
            parsed
                .code
                .filter(|c| !c.is_empty())
                .ok_or_else(|| oauth_error("Missing authorization code"))?
        }
    };
    exchange_code(
        http,
        clock,
        &endpoints.token_url,
        &code,
        &pkce.verifier,
        &endpoints.redirect_uri,
        &signal,
    )
    .await
}

struct CodexDevice {
    device_auth_id: String,
    user_code: String,
    interval_seconds: f64,
}

async fn start_device_auth(
    http: &Arc<HttpClient>,
    url: &str,
    signal: &CancellationToken,
) -> Result<CodexDevice, crate::models_error::ModelsError> {
    let payload = serde_json::json!({ "client_id": OPENAI_CODEX_CLIENT_ID });
    let response = post_json(http, url, &payload, &[], &[], OAUTH_REQUEST_TIMEOUT, signal).await?;
    if response.status == 404 {
        return Err(oauth_error(
            "OpenAI Codex device code login is not enabled for this server. Use browser login or verify the server URL.",
        ));
    }
    if !response.is_success() {
        return Err(oauth_error(format!(
            "OpenAI Codex device code request failed with status {}",
            response.status
        )));
    }
    let obj = response
        .json_object()
        .ok_or_else(|| oauth_error("Invalid OpenAI Codex device code response"))?;
    let device_auth_id = obj
        .get("device_auth_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| oauth_error("Invalid OpenAI Codex device code response"))?
        .to_owned();
    let user_code = obj
        .get("user_code")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| oauth_error("Invalid OpenAI Codex device code response"))?
        .to_owned();
    let interval_seconds = match obj.get("interval") {
        Some(Value::String(s)) => s.trim().parse::<f64>().ok(),
        Some(Value::Number(n)) => n.as_f64(),
        _ => None,
    }
    .filter(|n| n.is_finite() && *n >= 0.0)
    .ok_or_else(|| oauth_error("Invalid OpenAI Codex device code response"))?;
    Ok(CodexDevice {
        device_auth_id,
        user_code,
        interval_seconds,
    })
}

async fn poll_device_token_once(
    http: &Arc<HttpClient>,
    url: &str,
    auth_id: &str,
    user_code: &str,
    signal: &CancellationToken,
) -> Result<DevicePollResult<(String, String)>, crate::models_error::ModelsError> {
    let payload = serde_json::json!({
        "device_auth_id": auth_id,
        "user_code": user_code,
    });
    let response = post_json(
        http,
        url,
        &payload,
        &[],
        &[auth_id, user_code],
        Duration::from_secs(30),
        signal,
    )
    .await?;
    if response.is_success() {
        let Some(obj) = response.json_object() else {
            return Err(oauth_error(
                "Invalid OpenAI Codex device auth token response",
            ));
        };
        let code = obj
            .get("authorization_code")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let verifier = obj
            .get("code_verifier")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        return match (code, verifier) {
            (Some(code), Some(verifier)) => Ok(DevicePollResult::Complete((
                code.to_owned(),
                verifier.to_owned(),
            ))),
            _ => Ok(DevicePollResult::Failed(String::from(
                "Invalid OpenAI Codex device auth token response",
            ))),
        };
    }
    if response.status == 403 || response.status == 404 {
        return Ok(DevicePollResult::Pending);
    }
    let error_code = response
        .json_object()
        .and_then(|obj| match obj.get("error") {
            Some(Value::String(s)) => Some(s.clone()),
            Some(Value::Object(inner)) => {
                inner.get("code").and_then(Value::as_str).map(str::to_owned)
            }
            _ => None,
        });
    match error_code.as_deref() {
        Some("deviceauth_authorization_pending") => Ok(DevicePollResult::Pending),
        Some("slow_down") => Ok(DevicePollResult::SlowDown {
            interval_seconds: None,
        }),
        _ => Ok(DevicePollResult::Failed(format!(
            "OpenAI Codex device auth failed with status {}",
            response.status
        ))),
    }
}

async fn login_device_code(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    endpoints: &CodexEndpoints,
    interaction: Arc<dyn AuthInteraction>,
) -> Result<OAuthCredential, crate::models_error::ModelsError> {
    let signal = interaction.signal();
    let device = start_device_auth(http, &endpoints.device_user_code_url, &signal).await?;
    interaction.notify(AuthEvent::DeviceCode {
        user_code: device.user_code.clone(),
        verification_uri: endpoints.device_verification_uri.clone(),
        open_browser_on_confirm: true,
        copy_code_on_confirm: true,
        interval_seconds: Some(device.interval_seconds),
        expires_in_seconds: Some(DEVICE_CODE_TIMEOUT_SECONDS),
    });
    let poll_http = Arc::clone(http);
    let poll_url = endpoints.device_token_url.clone();
    let poll_signal = signal.clone();
    let auth_id = device.device_auth_id;
    let user_code = device.user_code;
    let (code, verifier) = poll_device_code_flow(
        DeviceCodePollOptions {
            interval_seconds: Some(device.interval_seconds),
            expires_in_seconds: Some(DEVICE_CODE_TIMEOUT_SECONDS),
            wait_before_first_poll: false,
            signal: &signal,
            clock,
        },
        move || {
            let req_http = Arc::clone(&poll_http);
            let url = poll_url.clone();
            let req_signal = poll_signal.clone();
            let auth_id = auth_id.clone();
            let user_code = user_code.clone();
            Box::pin(async move {
                poll_device_token_once(&req_http, &url, &auth_id, &user_code, &req_signal).await
            })
        },
    )
    .await?;
    exchange_code(
        http,
        clock,
        &endpoints.token_url,
        &code,
        &verifier,
        &endpoints.device_redirect_uri,
        &signal,
    )
    .await
}

#[cfg(test)]
mod tests {
    use base64::Engine as _;

    use super::*;

    fn jwt(payload: &str) -> String {
        let encode = |part: &str| base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(part);
        format!(
            "{}.{}.{}",
            encode("{\"alg\":\"none\"}"),
            encode(payload),
            encode("sig")
        )
    }

    #[test]
    fn account_id_comes_out_of_the_jwt_claim_path() {
        let token = jwt(r#"{"https://api.openai.com/auth":{"chatgpt_account_id":"acct-1"}}"#);
        assert_eq!(account_id(&token).as_deref(), Some("acct-1"));
        for payload in [
            r#"{"https://api.openai.com/auth":{"chatgpt_account_id":""}}"#,
            r#"{"https://api.openai.com/auth":{}}"#,
            r"{}",
            "not json",
        ] {
            assert_eq!(account_id(&jwt(payload)), None, "payload {payload}");
        }
        assert_eq!(account_id("not-a-jwt"), None);
        assert_eq!(account_id("a.b"), None);
        assert_eq!(account_id("a.b.c.d"), None);
    }

    #[test]
    fn jwt_decoding_matches_atobs_standard_alphabet() {
        let standard = "header.-w.c2ln";
        assert_eq!(account_id(standard), None, "not object json");
        let url_safe_only = format!(
            "header.{}.c2ln",
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0xfb, 0xff])
        );
        assert!(url_safe_only.contains(['-', '_']));
        assert_eq!(decode_jwt_payload(&url_safe_only), None);
    }
}
