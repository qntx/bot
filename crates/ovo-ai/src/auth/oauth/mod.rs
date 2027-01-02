// Ported from earendil-works/pi packages/ai/src/auth/oauth/load.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/auth/oauth/trusted-url.ts (MIT).
//! OAuth interactive sign-in, token refresh, and shared HTTP/callback helpers.

pub mod anthropic;
pub mod callback_server;
pub mod device_code;
pub mod github_copilot;
pub mod google_ai_ultra;
pub mod kimi_coding;
pub mod meta;
pub mod openai_chatgpt;
pub mod openai_codex;
pub mod openrouter;
pub mod pkce;
pub mod radius;
pub mod xai;

use std::sync::Arc;
use std::time::Duration;

pub use anthropic::anthropic_oauth;
use bytes::Bytes;
use futures::StreamExt as _;
pub use github_copilot::github_copilot_oauth;
pub use google_ai_ultra::{GoogleAiUltraClient, google_ai_ultra_oauth};
pub use kimi_coding::kimi_coding_oauth;
pub use meta::meta_oauth;
pub use openai_chatgpt::openai_chatgpt_oauth;
pub use openai_codex::{
    OPENAI_CODEX_TOKEN_URL, account_id, openai_codex_oauth, refresh_access_token_for_url,
};
pub use openrouter::openrouter_oauth;
pub use radius::radius_oauth;
use serde_json::Value;
use tokio_util::sync::CancellationToken;
pub use xai::xai_oauth;

use crate::auth::redact::CredentialRedactor;
use crate::http::client::{BoundedGetPolicy, HttpClient};
use crate::models_error::{ModelsError, ModelsErrorCode};

/// Maximum response body size accepted from any OAuth endpoint (1 MiB).
pub(crate) const MAX_TOKEN_RESPONSE_BYTES: usize = 1024 * 1024;
/// Per-request timeout for OAuth discovery/exchange/refresh calls (30 s).
pub(crate) const OAUTH_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Build a typed `ModelsErrorCode::Oauth` error.
pub(crate) fn oauth_error(message: impl Into<String>) -> ModelsError {
    ModelsError::new(ModelsErrorCode::Oauth, message.into())
}

/// Normalize `value` as an `http:` or `https:` URL, rejecting other schemes.
#[must_use]
pub fn trusted_http_url(value: &str) -> Option<String> {
    let parsed = url::Url::parse(value).ok()?;
    matches!(parsed.scheme(), "http" | "https").then(|| parsed.into())
}

/// Parsed redirect URL, `code#state`, query string, or bare code pasted by the user.
#[derive(Clone, Default)]
pub(crate) struct ParsedAuthInput {
    pub code: Option<String>,
    pub state: Option<String>,
}

/// Parse manual OAuth input (full URL, `code#state`, query string, or raw code).
#[must_use]
pub(crate) fn parse_authorization_input(input: &str) -> ParsedAuthInput {
    let value = input.trim();
    if value.is_empty() {
        return ParsedAuthInput::default();
    }
    if let Ok(parsed) = url::Url::parse(value) {
        let mut out = ParsedAuthInput::default();
        for (k, v) in parsed.query_pairs() {
            if k == "code" {
                out.code = Some(v.into_owned());
            } else if k == "state" {
                out.state = Some(v.into_owned());
            }
        }
        return out;
    }
    if let Some((code, state)) = value.split_once('#') {
        return ParsedAuthInput {
            code: (!code.is_empty()).then(|| code.to_owned()),
            state: (!state.is_empty()).then(|| state.to_owned()),
        };
    }
    if value.contains("code=") {
        let mut out = ParsedAuthInput::default();
        for (k, v) in url::form_urlencoded::parse(value.as_bytes()) {
            if k == "code" {
                out.code = Some(v.into_owned());
            } else if k == "state" {
                out.state = Some(v.into_owned());
            }
        }
        return out;
    }
    ParsedAuthInput {
        code: Some(value.to_owned()),
        state: None,
    }
}

/// Parsed HTTP response from an OAuth endpoint with bounded body bytes.
pub(crate) struct OAuthHttpResponse {
    pub status: u16,
    pub headers: reqwest::header::HeaderMap,
    pub body: Bytes,
}

impl OAuthHttpResponse {
    pub(crate) fn is_success(&self) -> bool {
        (200..300).contains(&self.status)
    }

    pub(crate) fn header_str(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
    }

    pub(crate) fn json_value(&self) -> Option<Value> {
        serde_json::from_slice(&self.body).ok()
    }

    pub(crate) fn json_object(&self) -> Option<serde_json::Map<String, Value>> {
        match self.json_value()? {
            Value::Object(map) => Some(map),
            _ => None,
        }
    }
}

/// Read a streaming HTTP response body up to [`MAX_TOKEN_RESPONSE_BYTES`], racing `signal`.
pub(crate) async fn read_bounded_body(
    response: reqwest::Response,
    signal: &CancellationToken,
    too_large_msg: &'static str,
    read_failed_msg: &'static str,
    aborted_msg: &'static str,
) -> Result<Bytes, ModelsError> {
    let mut stream = response.bytes_stream();
    let mut body = bytes::BytesMut::new();
    let collect = async {
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|_| oauth_error(read_failed_msg))?;
            if body.len().saturating_add(chunk.len()) > MAX_TOKEN_RESPONSE_BYTES {
                return Err(oauth_error(too_large_msg));
            }
            body.extend_from_slice(&chunk);
        }
        Ok(body.freeze())
    };
    tokio::select! {
        biased;
        () = signal.cancelled() => Err(oauth_error(aborted_msg)),
        collected = collect => collected,
    }
}

/// Send a single non-redirecting POST with `application/x-www-form-urlencoded` body.
pub(crate) async fn post_form(
    http: &Arc<HttpClient>,
    url: &str,
    fields: &[(&str, &str)],
    extra_headers: &[(&str, &str)],
    secrets: &[&str],
    timeout: Duration,
    signal: &CancellationToken,
) -> Result<OAuthHttpResponse, ModelsError> {
    let form = crate::auth::gcp::url_search_params(fields);
    let mut headers = Vec::with_capacity(extra_headers.len() + 2);
    headers.push(("accept", "application/json"));
    headers.push(("content-type", "application/x-www-form-urlencoded"));
    headers.extend_from_slice(extra_headers);
    post_bytes(
        http,
        url,
        Bytes::from(form),
        &headers,
        secrets,
        timeout,
        signal,
    )
    .await
}

/// Send a single non-redirecting POST with JSON body serialized via `ovo_ai::json`.
pub(crate) async fn post_json(
    http: &Arc<HttpClient>,
    url: &str,
    payload: &Value,
    extra_headers: &[(&str, &str)],
    secrets: &[&str],
    timeout: Duration,
    signal: &CancellationToken,
) -> Result<OAuthHttpResponse, ModelsError> {
    let body =
        crate::json::to_vec(payload).map_err(|_| oauth_error("Failed to encode OAuth JSON"))?;
    let mut headers = Vec::with_capacity(extra_headers.len() + 2);
    headers.push(("accept", "application/json"));
    headers.push(("content-type", "application/json"));
    headers.extend_from_slice(extra_headers);
    post_bytes(
        http,
        url,
        Bytes::from(body),
        &headers,
        secrets,
        timeout,
        signal,
    )
    .await
}

async fn post_bytes(
    http: &Arc<HttpClient>,
    url: &str,
    body: Bytes,
    headers: &[(&str, &str)],
    secrets: &[&str],
    timeout: Duration,
    signal: &CancellationToken,
) -> Result<OAuthHttpResponse, ModelsError> {
    if signal.is_cancelled() {
        return Err(oauth_error("Login cancelled"));
    }
    let mut redactor = CredentialRedactor::from_headers(headers.iter().copied());
    redactor.extend_confidential_headers(secrets.iter().map(|s| ("secret", *s)));
    let response = http
        .send_single(url, &body, headers, &mut redactor, Some(timeout), signal)
        .await
        .map_err(|_| {
            if signal.is_cancelled() {
                oauth_error("Login cancelled")
            } else {
                oauth_error("OAuth request failed")
            }
        })?;
    let status = response.status().as_u16();
    let resp_headers = response.headers().clone();
    let bytes = read_bounded_body(
        response,
        signal,
        "OAuth response too large",
        "OAuth response read failed",
        "Login cancelled",
    )
    .await?;
    Ok(OAuthHttpResponse {
        status,
        headers: resp_headers,
        body: bytes,
    })
}

/// Send a single non-redirecting bounded GET (1 MiB cap, `timeout`).
pub(crate) async fn get_bounded_json(
    http: &Arc<HttpClient>,
    url: &str,
    headers: &[(&str, &str)],
    timeout: Duration,
    signal: &CancellationToken,
) -> Result<OAuthHttpResponse, ModelsError> {
    if signal.is_cancelled() {
        return Err(oauth_error("Login cancelled"));
    }
    #[expect(
        clippy::field_reassign_with_default,
        reason = "BoundedGetPolicy is non_exhaustive"
    )]
    let policy = {
        let mut policy = BoundedGetPolicy::default();
        policy.timeout = timeout;
        policy.max_bytes = MAX_TOKEN_RESPONSE_BYTES;
        policy
    };
    let response = http
        .get_bounded(url, headers, policy, signal)
        .await
        .map_err(|err| match err {
            crate::http::client::BoundedGetError::Aborted => oauth_error("Login cancelled"),
            _ => oauth_error("OAuth GET request failed"),
        })?;
    let mut header_map = reqwest::header::HeaderMap::new();
    for (name, value) in response.headers.iter() {
        if let (Ok(hname), Ok(hval)) = (
            reqwest::header::HeaderName::from_bytes(name.as_bytes()),
            reqwest::header::HeaderValue::from_str(value),
        ) {
            header_map.append(hname, hval);
        }
    }
    Ok(OAuthHttpResponse {
        status: response.status,
        headers: header_map,
        body: response.body,
    })
}

/// Extract a redacted OAuth error code/description from a JSON error response.
pub(crate) fn safe_error_detail(
    json: Option<&serde_json::Map<String, Value>>,
    secrets: &[&str],
) -> Option<String> {
    let obj = json?;
    for key in ["error_description", "detail", "message", "error"] {
        if let Some(text) = obj.get(key).and_then(Value::as_str).map(str::trim)
            && !text.is_empty()
        {
            return Some(crate::auth::redact::redact_secret_values(
                text,
                secrets.iter().copied(),
            ));
        }
    }
    None
}
