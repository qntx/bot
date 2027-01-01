// Ported from earendil-works/pi packages/ai/src/auth/oauth/openai-codex.ts (MIT).
//! `auth/oauth/openai-codex.ts` refresh half: the `ChatGPT` token
//! exchange. Interactive login (browser/device flows) is not ported.
//!
//! `refreshAccessToken` posts the refresh grant and rebuilds the
//! credential from the response: `expires` is `Date.now() +
//! expires_in * 1000` at receipt and `accountId` comes out of the
//! access token's JWT payload. The exchange replaces the known fields
//! without discarding extensions from the stored credential.

use std::sync::Arc;

use secrecy::SecretString;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::auth::types::OAuthCredential;
use crate::http::client::HttpClient;
use crate::models_error::{ModelsError, ModelsErrorCode};

/// The `OpenAI` Codex OAuth client id (`CLIENT_ID`).
const OPENAI_CODEX_CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";

/// `https://auth.openai.com/oauth/token`.
pub(crate) const OPENAI_CODEX_TOKEN_URL: &str = "https://auth.openai.com/oauth/token";

/// Token responses above this size are rejected unread — the
/// exchange's one-MiB response ceiling. Exactly one MiB accepts a
/// valid response; one byte over does not.
const MAX_TOKEN_RESPONSE_BYTES: usize = 1024 * 1024;

const JWT_CLAIM_PATH: &str = "https://api.openai.com/auth";

fn exchange_error(message: &'static str) -> ModelsError {
    ModelsError::new(ModelsErrorCode::Oauth, message)
}

/// `decodeJwt` — exactly three segments, the payload decoded with
/// upstream's `atob`: the standard base64 alphabet rejects the
/// base64url `-`/`_` a JWT may carry, and the bytes read as latin1
/// before `JSON.parse`. Both failure shapes — undecodable segment and
/// invalid JSON — read as `null` upstream, and a payload whose
/// base64url needs the url-safe alphabet loses the account id the
/// same way.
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
    // atob allows omitted padding but rejects partial padding.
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

/// `getAccountId` — `chatgpt_account_id` below the auth claim path,
/// used for routing, not authentication or signature verification.
pub(crate) fn account_id(access_token: &str) -> Option<String> {
    decode_jwt_payload(access_token)?
        .get(JWT_CLAIM_PATH)
        .and_then(|claim| claim.get("chatgpt_account_id"))
        .and_then(Value::as_str)
        .filter(|id| !id.trim().is_empty())
        .map(str::to_owned)
}

/// `refreshAccessToken(refreshToken)` — POST the refresh grant.
///
/// `credentialsFromToken` then validates: a missing field, an
/// unreadable or oversized body, or an access token without an
/// extractable account id fails the exchange. The caller's error
/// surface discards this message.
///
/// # Errors
/// `ModelsErrorCode::Oauth` for transport, size, shape, and account-id
/// failures.
pub async fn refresh_access_token_for_url(
    http: &Arc<HttpClient>,
    credential: &OAuthCredential,
    signal: &CancellationToken,
    token_url: &str,
    clock: &crate::auth::resolve::AuthClock,
) -> Result<OAuthCredential, ModelsError> {
    use secrecy::ExposeSecret as _;

    let form = crate::auth::gcp::url_search_params(&[
        ("grant_type", "refresh_token"),
        ("refresh_token", credential.refresh.expose_secret()),
        ("client_id", OPENAI_CODEX_CLIENT_ID),
    ]);
    // A redirect or retry could submit the single-use grant a second time.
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
        .map_err(|_| exchange_error("OpenAI Codex token request failed"))?;
    if !response.status().is_success() {
        return Err(exchange_error("OpenAI Codex token request rejected"));
    }
    let body = read_bounded_body(response, signal).await?;
    let json: Value = serde_json::from_slice(&body)
        .map_err(|_| exchange_error("Invalid OpenAI Codex token response"))?;
    let access = json.get("access_token").and_then(Value::as_str);
    let refresh = json.get("refresh_token").and_then(Value::as_str);
    let expires_in = json.get("expires_in").and_then(Value::as_f64);
    let (Some(access), Some(refresh), Some(expires_in)) = (access, refresh, expires_in) else {
        return Err(exchange_error(
            "OpenAI Codex token refresh response missing fields",
        ));
    };
    let expires = expires_in.mul_add(1000.0, clock());
    if refresh.is_empty() || expires_in <= 0.0 || !expires.is_finite() {
        return Err(exchange_error("Invalid OpenAI Codex token response"));
    }
    let Some(account) = account_id(access) else {
        return Err(exchange_error("Failed to extract accountId from token"));
    };
    let mut extra = credential.extra.clone();
    extra.insert(String::from("accountId"), Value::from(account));
    Ok(OAuthCredential {
        access: SecretString::from(access.to_owned()),
        refresh: SecretString::from(refresh.to_owned()),
        expires,
        extra,
        key_order: credential.key_order.clone(),
    })
}

/// Collect the response body with the token-size ceiling. At one byte
/// over the limit the whole exchange fails; an empty body fails the
/// field check afterwards.
///
/// The read races the exchange signal: upstream's timeout signal
/// aborts the whole fetch, headers and body alike. A reply whose body
/// never arrives must fail within the deadline — the rotation holds
/// the credential-store lock for the duration, and other processes
/// are entitled to their turn once the exchange can no longer win.
async fn read_bounded_body(
    response: reqwest::Response,
    signal: &CancellationToken,
) -> Result<bytes::Bytes, ModelsError> {
    use futures::StreamExt as _;

    let mut stream = response.bytes_stream();
    let mut body = bytes::BytesMut::new();
    let collect = async {
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|_| exchange_error("OpenAI Codex token read failed"))?;
            if body.len().saturating_add(chunk.len()) > MAX_TOKEN_RESPONSE_BYTES {
                return Err(exchange_error(
                    "OpenAI Codex token refresh response too large",
                ));
            }
            body.extend_from_slice(&chunk);
        }
        Ok(body.freeze())
    };
    tokio::select! {
        biased;
        () = signal.cancelled() => Err(exchange_error("OpenAI Codex token refresh aborted")),
        collected = collect => collected,
    }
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
        // A payload whose base64 encoding differs between the standard
        // and url-safe alphabets: bytes [251, 255] encode `+/` in
        // standard and `-_` in base64url. Upstream's `atob` parses the
        // standard spelling and rejects the url-safe one, so the same
        // JSON payload yields the account id only in its standard
        // spelling. The bytes are invalid UTF-8 either way, but
        // upstream's latin1 string parses fine.
        let standard = "header.-w.c2ln";
        assert_eq!(account_id(standard), None, "not object json");
        // JSON {"a":1} never spells url-safe characters, so real
        // account payloads round-trip; the alphabet only decides the
        // failure mode for byte sequences that need it.
        let url_safe_only = format!(
            "header.{}.c2ln",
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0xfb, 0xff])
        );
        assert!(
            url_safe_only.contains(['-', '_']),
            "the fixture exercises the url-safe alphabet: {url_safe_only}"
        );
        assert_eq!(
            decode_jwt_payload(&url_safe_only),
            None,
            "atob rejects base64url characters"
        );
    }
}
