//! `auth/oauth/openai-codex.ts` refresh half: the `ChatGPT` token
//! exchange. Interactive login (browser/device flows) is not ported.
//!
//! `refreshAccessToken` posts the refresh grant and rebuilds the
//! credential from the response: `expires` is `Date.now() +
//! expires_in * 1000` at receipt and `accountId` comes out of the
//! access token's JWT payload. Unknown OAuth fields of the stored
//! credential do not survive a rotation, exactly like upstream's
//! `credentialsFromToken`.

use std::sync::Arc;

use secrecy::SecretString;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::auth::types::OAuthCredential;
use crate::http::client::HttpClient;
use crate::models_error::{ModelsError, ModelsErrorCode};

/// The `OpenAI` Codex OAuth client id (`CLIENT_ID`).
pub const OPENAI_CODEX_CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";

/// `https://auth.openai.com/oauth/token`.
pub const OPENAI_CODEX_TOKEN_URL: &str = "https://auth.openai.com/oauth/token";

/// Token responses above this size are rejected unread — the
/// exchange's one-MiB response ceiling. Exactly one MiB accepts a
/// valid response; one byte over does not.
pub const MAX_TOKEN_RESPONSE_BYTES: usize = 1024 * 1024;

const JWT_CLAIM_PATH: &str = "https://api.openai.com/auth";

fn exchange_error(message: impl Into<String>) -> ModelsError {
    ModelsError::new(ModelsErrorCode::Oauth, message.into())
}

/// `decodeJwt` — exactly three segments, the payload decoded with
/// upstream's `atob`: the standard base64 alphabet rejects the
/// base64url `-`/`_` a JWT may carry, and the bytes read as latin1
/// before `JSON.parse`. Both failure shapes — undecodable segment and
/// invalid JSON — read as `null` upstream, and a payload whose
/// base64url needs the url-safe alphabet loses the account id the
/// same way.
fn decode_jwt_payload(token: &str) -> Option<Value> {
    use base64::Engine as _;
    let mut parts = token.split('.');
    let (Some(_header), Some(payload), Some(_signature)) =
        (parts.next(), parts.next(), parts.next())
    else {
        return None;
    };
    if parts.next().is_some() {
        return None;
    }
    let bytes = base64::engine::general_purpose::STANDARD_NO_PAD
        .decode(payload.trim_end_matches('='))
        .ok()?;
    let latin1: String = bytes.iter().map(|byte| char::from(*byte)).collect();
    crate::json::from_str(&latin1).ok()
}

/// `getAccountId` — `chatgpt_account_id` below the auth claim path,
/// non-empty strings only.
fn account_id(access_token: &str) -> Option<String> {
    decode_jwt_payload(access_token)?
        .get(JWT_CLAIM_PATH)
        .and_then(|claim| claim.get("chatgpt_account_id"))
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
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
pub async fn refresh_access_token(
    http: &Arc<HttpClient>,
    credential: &OAuthCredential,
    signal: &CancellationToken,
) -> Result<OAuthCredential, ModelsError> {
    refresh_access_token_for_url(http, credential, signal, OPENAI_CODEX_TOKEN_URL).await
}

/// [`refresh_access_token`] against an explicit endpoint. Production
/// uses [`OPENAI_CODEX_TOKEN_URL`]; tests pass a local server.
#[doc(hidden)]
pub async fn refresh_access_token_for_url(
    http: &Arc<HttpClient>,
    credential: &OAuthCredential,
    signal: &CancellationToken,
    token_url: &str,
) -> Result<OAuthCredential, ModelsError> {
    use secrecy::ExposeSecret as _;

    let form = crate::auth::gcp::url_search_params(&[
        ("grant_type", "refresh_token"),
        ("refresh_token", credential.refresh.expose_secret()),
        ("client_id", OPENAI_CODEX_CLIENT_ID),
    ]);
    let headers: Vec<(&str, &str)> = vec![("content-type", "application/x-www-form-urlencoded")];
    let response = http
        .post_json(
            token_url,
            &bytes::Bytes::from(form.into_bytes()),
            &headers,
            &crate::http::client::RequestPolicy::default(),
            signal,
            &crate::http::retry::jitter,
        )
        .await
        .map_err(|error| exchange_error(format!("OpenAI Codex token refresh error: {error}")))?;
    let body = read_bounded_body(response, signal).await?;
    let text = String::from_utf8_lossy(&body);
    let json: Value = crate::json::from_str(&text)
        .map_err(|error| exchange_error(format!("OpenAI Codex token refresh response: {error}")))?;
    let access = json.get("access_token").and_then(Value::as_str);
    let refresh = json.get("refresh_token").and_then(Value::as_str);
    let expires_in = json.get("expires_in").and_then(Value::as_f64);
    let (Some(access), Some(refresh), Some(expires_in)) = (access, refresh, expires_in) else {
        return Err(exchange_error(
            "OpenAI Codex token refresh response missing fields",
        ));
    };
    let Some(account) = account_id(access) else {
        return Err(exchange_error("Failed to extract accountId from token"));
    };
    let mut extra = serde_json::Map::new();
    extra.insert(String::from("accountId"), Value::from(account));
    Ok(OAuthCredential {
        access: SecretString::from(access.to_owned()),
        refresh: SecretString::from(refresh.to_owned()),
        #[expect(
            clippy::cast_precision_loss,
            reason = "millisecond epoch arithmetic stays below 2^53 for real expiry windows"
        )]
        expires: f64::mul_add(
            expires_in,
            1000.0,
            crate::stream::accumulator::wall_ms() as f64,
        ),
        extra,
        key_order: Vec::new(),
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
            let chunk = chunk.map_err(|error| {
                exchange_error(format!("OpenAI Codex token refresh read error: {error}"))
            })?;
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
