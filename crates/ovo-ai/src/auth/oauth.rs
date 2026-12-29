//! Codex refresh grant and the routing claim shared with request dispatch.

use base64::{
    Engine, alphabet,
    engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig},
};
use futures::StreamExt as _;
use secrecy::{ExposeSecret, SecretString};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use super::redact::CredentialRedactor;
use super::resolve::AuthClock;
use super::types::OAuthCredential;
use crate::http::client::{HttpClient, SendError};
use crate::models_error::{Dispatch, ModelsError, ModelsErrorCode};

pub(super) const TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
const CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
const MAX_TOKEN_RESPONSE_BYTES: usize = 1024 * 1024;

// Decode only the routing claim. This is not authentication or signature verification.
pub(crate) fn account_id(token: &str) -> Option<String> {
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
    // atob allows omitted padding but rejects partial padding. Each decoded
    // byte becomes one character in the string passed to JSON.parse.
    let payload: String = payload
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    if payload.ends_with('=') && !payload.len().is_multiple_of(4) {
        return None;
    }
    let decoded: String = ATOB
        .decode(payload)
        .ok()?
        .into_iter()
        .map(char::from)
        .collect();
    let claims: Value = serde_json::from_str(&decoded).ok()?;
    let id = claims
        .get("https://api.openai.com/auth")?
        .get("chatgpt_account_id")?
        .as_str()?;
    (!id.trim().is_empty()).then(|| id.to_owned())
}

#[derive(serde::Deserialize)]
struct TokenResponse {
    access_token: String,
    refresh_token: String,
    expires_in: f64,
}

fn failed() -> ModelsError {
    ModelsError::new(
        ModelsErrorCode::Oauth,
        "OAuth refresh failed for openai-codex",
    )
}

fn send_failure(error: SendError) -> ModelsError {
    // Only construction errors prove that no POST was attempted. Even a
    // missing response or a cancelled send can mean the grant was spent.
    let mut failure = failed();
    failure.dispatch = match error {
        SendError::InvalidHeaderName
        | SendError::InvalidHeaderValue
        | SendError::InvalidProxy {}
        | SendError::ProxyResolution
        | SendError::ClientBuild => Dispatch::NotSent,
        SendError::Request(cause) if cause.is_builder() => Dispatch::NotSent,
        _ => Dispatch::Unknown,
    };
    failure
}

/// A single-use grant must not be retried or forwarded by a redirect.
pub(super) async fn refresh_access_token(
    http: &HttpClient,
    mut credential: OAuthCredential,
    signal: &CancellationToken,
    endpoint: &str,
    clock: &AuthClock,
) -> Result<OAuthCredential, ModelsError> {
    let form = super::gcp::url_search_params(&[
        ("grant_type", "refresh_token"),
        ("refresh_token", credential.refresh.expose_secret()),
        ("client_id", CLIENT_ID),
    ]);
    let response = http
        .send_single(
            endpoint,
            &bytes::Bytes::from(form),
            &[("content-type", "application/x-www-form-urlencoded")],
            &mut CredentialRedactor::unconfigured(),
            None,
            signal,
        )
        .await
        .map_err(send_failure)?;
    if !response.status().is_success() {
        return Err(failed());
    }
    let mut body = bytes::BytesMut::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|_| failed())?;
        if chunk.len() > MAX_TOKEN_RESPONSE_BYTES - body.len() {
            return Err(failed());
        }
        body.extend_from_slice(&chunk);
    }
    // Serde also accepts positional arrays for a struct; this grant requires named fields.
    if !body.trim_ascii_start().starts_with(b"{") {
        return Err(failed());
    }
    let token: TokenResponse = serde_json::from_slice(&body).map_err(|_| failed())?;
    let account = account_id(&token.access_token).ok_or_else(failed)?;
    let expires = token.expires_in.mul_add(1000.0, clock());
    if token.refresh_token.is_empty() || token.expires_in <= 0.0 || !expires.is_finite() {
        return Err(failed());
    }
    credential.access = SecretString::from(token.access_token);
    credential.refresh = SecretString::from(token.refresh_token);
    credential.expires = expires;
    credential
        .extra
        .insert(String::from("accountId"), Value::from(account));
    Ok(credential)
}

#[cfg(test)]
mod tests;
