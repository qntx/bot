//! Cloudflare credential and endpoint-ID redaction for provider-controlled
//! error text.

use secrecy::ExposeSecret;

use crate::options::StreamOptions;
use crate::types::model::Model;

/// Redact the effective Cloudflare credentials and endpoint IDs from an error
/// before it is emitted. Other providers keep their existing error text.
pub(crate) fn redact_error_text(model: &Model, base: &StreamOptions, error: &str) -> String {
    if !matches!(
        model.provider.as_str(),
        "cloudflare-ai-gateway" | "cloudflare-workers-ai"
    ) {
        return error.to_owned();
    }
    let key_headers = ["api-key", "x-api-key", "cf-aig-authorization"];
    let mut redacted = error.to_owned();
    if let Some(headers) = model.headers.as_ref() {
        redacted = crate::auth::redact::redact_key_and_bearer_header_values(
            &redacted,
            headers,
            &key_headers,
        );
    }
    if let Some(headers) = base.headers.as_ref() {
        redacted = crate::auth::redact::redact_key_and_bearer_header_values(
            &redacted,
            headers,
            &key_headers,
        );
    }
    let mut secrets = Vec::new();
    if let Some(key) = base.api_key.as_ref() {
        secrets.push(key.expose_secret().to_owned());
    }
    if let Some(env) = base.env.as_ref() {
        for name in ["CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_GATEWAY_ID"] {
            if let Some(value) = env.get(name).and_then(serde_json::Value::as_str) {
                secrets.push(value.to_owned());
            }
        }
    }
    crate::auth::redact::redact_secret_values(redacted, secrets.iter().map(String::as_str))
}
