// Ported from earendil-works/pi packages/ai/src/utils/error-body.ts (MIT).
//! `error-body.ts`: normalizing the SDK error object shapes providers
//! surface (Mistral, `openai`, `@google/genai`, AWS Bedrock) and the
//! `formatProviderError` rendering.

use serde_json::Value;

#[cfg(feature = "http")]
use crate::auth::redact::CredentialRedactor;
use crate::text::{js_len, js_slice};

/// Render before applying any UTF-16 limit. Retain raw formatting unless
/// decoded escapes require replacing keys or string values.
#[cfg(feature = "http")]
pub(crate) fn display_body(
    redactor: &CredentialRedactor,
    body: &Value,
) -> Result<String, crate::json::JsonError> {
    let mut text = if let Value::String(text) = body {
        let mut rendered = text.clone();
        if text.contains('\\')
            && let Ok(parsed) = crate::json::from_str::<Value>(text)
        {
            let mut masked = parsed.clone();
            redactor.redact_json(&mut masked);
            if masked != parsed {
                rendered = crate::json::to_string(&masked)?;
            }
        }
        rendered
    } else {
        let mut masked = body.clone();
        redactor.prepare_display(&mut masked);
        crate::json::to_string(&masked)?
    };
    // JSON or Debug escaping can restore a credential even in plain text.
    redactor.redact_field(&mut text);
    Ok(text)
}

/// Normalized error body limit in UTF-16 units, excluding the truncation notice.
///
/// HTTP adapters mask credentials before cutting the display text. They
/// compact escaped JSON when masking changes decoded keys or values.
pub const MAX_PROVIDER_ERROR_BODY_CHARS: usize = 4000;

/// `NormalizedProviderError`: the struct each provider composes into
/// its display string.
#[derive(Clone, Debug, PartialEq)]
pub struct NormalizedProviderError {
    /// HTTP status, when one could be extracted.
    pub status: Option<f64>,
    /// Raw HTTP body reason, trimmed and truncated to the cap.
    pub body: Option<String>,
    /// `error.message` (or `safeJsonStringify(error)` upstream — the
    /// caller passes the message).
    pub message: String,
    /// `message` already contains the body (Anthropic's happy path).
    pub message_carries_body: bool,
}

/// `normalizeProviderError` over the JSON view of an SDK error object.
///
/// `message` is the error's message; `fields` carries the enumerable
/// properties the SDK attaches (`status`, `statusCode`, `body`,
/// `error`, `$metadata`, `$response`).
#[must_use]
pub fn normalize_provider_error(message: &str, fields: Option<&Value>) -> NormalizedProviderError {
    let Some(f) = fields.and_then(Value::as_object) else {
        return NormalizedProviderError {
            status: None,
            body: None,
            message: message.to_owned(),
            message_carries_body: false,
        };
    };
    let status = extract_status(f);
    let body = extract_body(f);
    let message_carries_body = body.as_ref().is_none_or(|b| message.contains(b.as_str()));
    NormalizedProviderError {
        status,
        body,
        message: message.to_owned(),
        message_carries_body,
    }
}

fn num_field(f: &serde_json::Map<String, Value>, key: &str) -> Option<f64> {
    f.get(key).and_then(Value::as_f64)
}

fn extract_status(f: &serde_json::Map<String, Value>) -> Option<f64> {
    num_field(f, "statusCode")
        .or_else(|| num_field(f, "status"))
        .or_else(|| {
            f.get("$metadata")
                .and_then(|m| m.get("httpStatusCode"))
                .and_then(Value::as_f64)
        })
        .or_else(|| {
            f.get("$response")
                .and_then(|m| m.get("statusCode"))
                .and_then(Value::as_f64)
        })
}

fn extract_body(f: &serde_json::Map<String, Value>) -> Option<String> {
    let body_text = pick_body_text(f)?;
    let trimmed = body_text.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(truncate_error_text(trimmed, MAX_PROVIDER_ERROR_BODY_CHARS))
}

fn pick_body_text(f: &serde_json::Map<String, Value>) -> Option<String> {
    if let Some(body) = f.get("body").and_then(Value::as_str) {
        return Some(body.to_owned());
    }
    if let Some(error) = f.get("error")
        && is_plain_non_empty_object(error)
    {
        return Some(crate::json::to_string(error).unwrap_or_default());
    }
    let response_body = f.get("$response").and_then(|r| r.get("body"));
    if let Some(body) = response_body.and_then(Value::as_str) {
        return Some(body.to_owned());
    }
    if let Some(body) = response_body
        && is_plain_non_empty_object(body)
    {
        return Some(crate::json::to_string(body).unwrap_or_default());
    }
    None
}

pub(crate) fn is_plain_non_empty_object(value: &Value) -> bool {
    value.as_object().is_some_and(|m| !m.is_empty())
}

/// `formatProviderError`.
#[must_use]
pub fn format_provider_error(norm: &NormalizedProviderError, prefix: Option<&str>) -> String {
    let status = norm.status;
    if norm.message_carries_body || status.is_none() || norm.body.is_none() {
        return match (prefix, status) {
            (Some(p), Some(s)) => format!("{p} ({s}): {}", norm.message),
            _ => norm.message.clone(),
        };
    }
    let body = norm.body.as_deref().unwrap_or_default();
    let status = status.unwrap_or_default();
    prefix.map_or_else(
        || format!("{status}: {body}"),
        |p| format!("{p} ({status}): {body}"),
    )
}

/// `truncateErrorText` — JS `length`/`slice` (UTF-16 units).
#[must_use]
pub fn truncate_error_text(text: &str, max_chars: usize) -> String {
    let total = js_len(text);
    if total <= max_chars {
        return text.to_owned();
    }
    format!(
        "{}... [truncated {} chars]",
        js_slice(text, 0, max_chars),
        total - max_chars
    )
}

/// Port of upstream `withCauseDetail` (error-body.ts).
///
/// Connection-level failures carry no status or body and SDKs replace
/// the reason with a generic message (`openai`: `"Connection error."`);
/// the real reason sits in the `source` chain. Returns the top `Display`
/// with `": <deepest source Display>"` appended, walking at most 5
/// sources, unless the detail is empty or already contained.
pub fn with_cause_detail(error: &dyn std::error::Error) -> String {
    let top = error.to_string();
    let mut deepest: Option<String> = None;
    let mut current = error.source();
    let mut depth = 0;
    while let Some(source) = current {
        if depth >= 5 {
            break;
        }
        deepest = Some(source.to_string());
        current = source.source();
        depth += 1;
    }
    let Some(detail) = deepest else {
        return top;
    };
    let detail = detail.trim();
    if detail.is_empty() || top.contains(detail) {
        return top;
    }
    format!("{top}: {detail}")
}
