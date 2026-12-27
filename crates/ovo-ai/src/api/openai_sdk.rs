//! The `OpenAI` SDK behavior both `OpenAI` protocols share: credential and
//! URL resolution, the request header merge order, and how the SDK turns
//! HTTP failures and streamed records into errors.

use serde_json::{Map, Value};

use crate::options::StreamOptions;
use crate::types::message::Message;
use crate::types::model::Model;
use crate::types::tool::ToolChoice;

/// `sessionAffinityFormat`: which headers carry `sessionId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SessionAffinityFormat {
    /// `session-id` (Responses) or `session_id` (Completions) plus the
    /// request id headers.
    Openai,
    /// The request id headers only.
    OpenaiNoSession,
    /// `x-session-id`.
    Openrouter,
}

impl SessionAffinityFormat {
    /// A `model.compat` value; unknown values behave like `openai`.
    #[must_use]
    pub fn parse(value: &str) -> Self {
        match value {
            "openrouter" => Self::Openrouter,
            "openai-nosession" => Self::OpenaiNoSession,
            _ => Self::Openai,
        }
    }
}

/// A simple tool choice as the `tool_choice` request value.
#[must_use]
pub(crate) fn tool_choice_value(choice: ToolChoice) -> Value {
    Value::from(match choice {
        ToolChoice::Auto => "auto",
        ToolChoice::None => "none",
    })
}

/// `getClientApiKey`: the API key, or `"unused"` when a request header
/// carries the credential.
///
/// # Errors
/// Returns upstream's message when neither is present.
pub(crate) fn client_api_key(provider: &str, options: &StreamOptions) -> Result<String, String> {
    if let Some(key) = options
        .api_key
        .as_ref()
        .map(secrecy::ExposeSecret::expose_secret)
        .filter(|key| !key.is_empty())
    {
        return Ok(key.to_owned());
    }
    let has_header = |expected: &str| {
        options.headers.iter().flatten().any(|(name, value)| {
            name.eq_ignore_ascii_case(expected)
                && value
                    .as_str()
                    .is_some_and(|value| !crate::text::js_trim(value).is_empty())
        })
    };
    if has_header("authorization") || has_header("cf-aig-authorization") {
        return Ok(String::from("unused"));
    }
    Err(format!("No API key for provider: {provider}"))
}

/// The SDK's `buildURL` for `path` under `base_url`, normalized like
/// `new URL`.
///
/// # Errors
/// Returns `"Invalid URL"` when the joined URL does not parse.
pub(crate) fn endpoint_url(base_url: &str, path: &str) -> Result<String, String> {
    endpoint_url_with_default_query(base_url, path, None)
}

/// `buildURL` with the client-level default query Azure uses for
/// `api-version`. The endpoint methods themselves pass no request query.
///
/// # Errors
/// Returns `"Invalid URL"` when the joined URL does not parse.
pub(crate) fn endpoint_url_with_default_query(
    base_url: &str,
    path: &str,
    default_query: Option<(&str, &str)>,
) -> Result<String, String> {
    let path = if path.starts_with('/') {
        path.to_owned()
    } else {
        format!("/{path}")
    };
    let (mut url, base_pairs) = if base_url.contains('?') {
        let mut base = url::Url::parse(base_url).map_err(|_| String::from("Invalid URL"))?;
        let base_pairs: Vec<(String, String)> =
            url::form_urlencoded::parse(base.query().unwrap_or_default().as_bytes())
                .map(|(name, value)| (name.into_owned(), value.into_owned()))
                .collect();
        let strip = base.path().ends_with('/') && path.starts_with('/');
        base.set_query(None);
        base.set_fragment(None);
        let suffix = if strip {
            path.strip_prefix('/').unwrap_or(&path)
        } else {
            &path
        };
        let joined = format!("{}{suffix}", base.as_str());
        (
            url::Url::parse(&joined).map_err(|_| String::from("Invalid URL"))?,
            base_pairs,
        )
    } else {
        let strip = base_url.ends_with('/') && path.starts_with('/');
        let suffix = if strip {
            path.strip_prefix('/').unwrap_or(&path)
        } else {
            &path
        };
        (
            url::Url::parse(&format!("{base_url}{suffix}"))
                .map_err(|_| String::from("Invalid URL"))?,
            Vec::new(),
        )
    };

    // `Object.fromEntries`: first insertion order, last value. The client
    // default then overrides the base value in place.
    let mut merged: Vec<(String, String)> = Vec::new();
    for (name, value) in &base_pairs {
        upsert_query_value(&mut merged, name, value.clone());
    }
    if let Some((name, value)) = default_query {
        upsert_query_value(&mut merged, name, value.to_owned());
    }

    let default_name = default_query.map(|(name, _)| name);
    let mut counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for (name, _) in &base_pairs {
        *counts.entry(name.as_str()).or_default() += 1;
    }
    let repeated =
        |name: &str| counts.get(name).is_some_and(|count| *count > 1) && Some(name) != default_name;
    let ordered = js_object_key_order(&merged);
    let query = if base_pairs.iter().any(|(name, _)| repeated(name)) {
        // When a base key repeats, the SDK rebuilds the result through
        // `URLSearchParams`, whose form encoding differs from `qs`.
        let mut pairs: Vec<(&str, &str)> = ordered
            .iter()
            .filter(|(name, _)| !repeated(name))
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect();
        for (name, value) in &base_pairs {
            if repeated(name) {
                pairs.push((name.as_str(), value.as_str()));
            }
        }
        pairs
            .iter()
            .map(|(name, value)| {
                format!(
                    "{}={}",
                    crate::auth::redact::form_encode(name),
                    crate::auth::redact::form_encode(value)
                )
            })
            .collect::<Vec<_>>()
            .join("&")
    } else {
        ordered
            .iter()
            .map(|(name, value)| format!("{}={}", qs_encode(name), qs_encode(value)))
            .collect::<Vec<_>>()
            .join("&")
    };
    if query.is_empty() {
        return Ok(url.to_string());
    }
    url.set_query(Some(&query));
    Ok(url.to_string())
}

fn upsert_query_value(pairs: &mut Vec<(String, String)>, key: &str, value: String) {
    if let Some((_, existing)) = pairs.iter_mut().find(|(name, _)| name == key) {
        *existing = value;
    } else {
        pairs.push((key.to_owned(), value));
    }
}

/// JavaScript object key order: canonical array indices first in numeric
/// order, then string keys in insertion order.
fn js_object_key_order(pairs: &[(String, String)]) -> Vec<&(String, String)> {
    let mut ordered: Vec<_> = pairs.iter().collect();
    ordered.sort_by(|(left, _), (right, _)| {
        match (
            crate::json::array_index(left),
            crate::json::array_index(right),
        ) {
            (Some(left), Some(right)) => left.cmp(&right),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        }
    });
    ordered
}

/// RFC 3986 percent-encoding used by the `OpenAI` SDK's `qs` query writer.
fn qs_encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(char::from(byte));
            }
            _ => {
                out.push('%');
                out.push(hex_digit(byte >> 4));
                out.push(hex_digit(byte & 0xF));
            }
        }
    }
    out
}

fn hex_digit(nibble: u8) -> char {
    char::from(if nibble < 10 {
        b'0' + nibble
    } else {
        b'A' + (nibble - 10)
    })
}

/// The request headers in the order the SDK applies them.
///
/// Accept and bearer auth, then pi's `defaultHeaders` (`createClient`: identity,
/// `model.headers`, GitHub Copilot's per-request headers, the adapter's
/// session `affinity` headers, the request headers), then the body content
/// type. Later sources win
/// case-insensitively and `null` removes a header.
pub(crate) fn request_headers(
    model: &Model,
    messages: &[Message],
    options: &StreamOptions,
    api_key: &str,
    affinity: &Map<String, Value>,
) -> Result<Map<String, Value>, String> {
    let mut sdk = Map::new();
    sdk.insert("Accept".into(), Value::from("application/json"));
    sdk.insert(
        "Authorization".into(),
        Value::from(format!("Bearer {api_key}")),
    );
    let target = crate::identity::ClientIdentityTarget {
        provider: model.provider.as_str().to_owned(),
        base_url: model.base_url.clone(),
    };
    let identity: Map<String, Value> = crate::identity::get_identity_headers(
        &target,
        options.identity.as_ref(),
        crate::identity::OVO_PRODUCT,
        crate::identity::OVO_VERSION,
    )
    .into_iter()
    .map(|(name, value)| (name, Value::from(value)))
    .collect();
    let copilot = (model.provider.as_str() == "github-copilot")
        .then(|| crate::api::github_copilot::dynamic_headers(messages));
    let mut body = Map::new();
    body.insert("Content-Type".into(), Value::from("application/json"));
    let headers = crate::http::headers::provider_headers_to_record(&[
        Some(&sdk),
        Some(&identity),
        model.headers.as_ref(),
        copilot.as_ref(),
        Some(affinity),
        options.headers.as_ref(),
        Some(&body),
    ])
    .unwrap_or_default();
    Ok(crate::auth::redact::checked_headers(headers)?)
}

#[cfg(feature = "http")]
pub(crate) use stream::{SdkError, SdkRecord, read_record, status_error};

#[cfg(feature = "http")]
mod stream {
    use serde_json::Value;

    use crate::auth::redact::CredentialRedactor;
    use crate::http::client::HttpError;
    use crate::http::error_body::{NormalizedProviderError, normalize_provider_error};
    use crate::http::sse::SseEvent;
    use crate::json::is_truthy;

    /// An error as the SDK throws it: the `APIError` message with its
    /// `status` and `error` fields, or a plain error's message.
    pub(crate) struct SdkError<'a> {
        raw: &'a str,
        /// `error.message`.
        pub message: String,
        /// `APIError.status`.
        pub status: Option<u16>,
        /// `APIError.error`: the provider's error object.
        pub error: Option<Value>,
    }

    impl<'a> SdkError<'a> {
        fn plain(message: &str) -> Self {
            Self {
                raw: "",
                message: message.to_owned(),
                status: None,
                error: None,
            }
        }

        /// `new APIError(status, error, message)`.
        fn api(
            raw: &'a str,
            status: Option<u16>,
            error: Option<&Value>,
            message: Option<&str>,
        ) -> Self {
            let error = error.filter(|error| is_truthy(error));
            Self {
                raw,
                message: api_error_message(status, error, message),
                status,
                error: error.cloned(),
            }
        }

        /// Consume the private error only after classification. Withholding
        /// discards metadata too, so no caller can append a sibling later.
        pub(crate) fn normalized(
            &mut self,
            redactor: &CredentialRedactor,
        ) -> NormalizedProviderError {
            if redactor.record(self.raw) == crate::auth::redact::Record::Echo {
                self.error = None;
                let fields = serde_json::json!({"status":self.status,"body":"<redacted>"});
                let message = self.status.map_or("<redacted>", |_| "");
                return normalize_provider_error(message, Some(&fields));
            }
            if let Some(error) = &mut self.error {
                crate::auth::redact::limit_json(error);
            }
            crate::auth::redact::limit_depth(&mut self.message);
            let fields = serde_json::json!({"status":self.status,"error":self.error});
            normalize_provider_error(&self.message, Some(&fields))
        }

        /// `String(error.error.metadata.raw)` when it is truthy: extra detail
        /// providers behind `OpenRouter` attach.
        #[must_use]
        pub(crate) fn raw_metadata(&self) -> Option<String> {
            self.error
                .as_ref()
                .and_then(|error| error.get("metadata"))
                .and_then(|metadata| metadata.get("raw"))
                .filter(|raw| is_truthy(raw))
                .map(js_string)
        }
    }

    /// The error the SDK throws for a failed request: `makeStatusError` from
    /// the response body, or its connection error when no response arrived
    /// (timeouts are not told apart from it).
    #[must_use]
    pub(crate) fn status_error(error: &HttpError) -> SdkError<'_> {
        let Some(status) = error.status.filter(|status| *status != 0) else {
            return SdkError::plain("Connection error.");
        };
        let text = error.body.as_deref().unwrap_or_default();
        let sdk = crate::json::from_str::<Value>(text)
            .ok()
            .filter(is_truthy)
            .map_or_else(
                || SdkError::api(text, Some(status), None, Some(text)),
                |json| {
                    // A JSON body without an `error` field is the error itself.
                    let field = match json.get("error") {
                        None | Some(Value::Null) if json.is_object() || json.is_array() => {
                            Some(&json)
                        }
                        field => field,
                    };
                    SdkError::api(text, Some(status), field, None)
                },
            );
        // Failover is a plain SDK error, but it still carries the original
        // provider text and must go through the same publication decision.
        let Some(cap) = error.retry_delay_cap else {
            return sdk;
        };
        SdkError {
            raw: text,
            message: crate::http::retry::retry_delay_cap_message(
                cap.requested_ms,
                cap.max_ms,
                &sdk.message,
            ),
            status: None,
            error: None,
        }
    }

    /// One SSE record as the SDK's stream iteration sees it.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum SdkRecord {
        /// `[DONE]`: the iteration ends.
        Done,
        /// A record the SDK yields as an `{event, data}` envelope, which
        /// carries no payload the adapters read.
        Skip,
        /// The parsed payload.
        Data(Value),
    }

    /// `Stream.fromSSEResponse` for one record.
    ///
    /// # Errors
    /// Returns the SDK's error for malformed JSON, an `error` event, or a
    /// payload with an `error` field.
    pub(crate) fn read_record(sse: &SseEvent) -> Result<SdkRecord, SdkError<'_>> {
        if sse.data == "[DONE]" {
            return Ok(SdkRecord::Done);
        }
        let data: Value = crate::json::from_str(&sse.data).map_err(|_| {
            SdkError::plain("Error reading response: malformed server-sent event JSON.")
        })?;
        let event = sse.event.as_deref();
        if event.is_some_and(|event| event.starts_with("thread.")) {
            return Ok(SdkRecord::Skip);
        }
        if event == Some("error") {
            let error = data
                .get("error")
                .filter(|error| !error.is_null())
                .unwrap_or(&data);
            return Err(SdkError::api(&sse.data, None, Some(error), None));
        }
        if let Some(error) = data.get("error").filter(|error| is_truthy(error)) {
            return Err(SdkError::api(&sse.data, None, Some(error), None));
        }
        Ok(SdkRecord::Data(data))
    }

    /// `APIError.makeMessage`.
    fn api_error_message(
        status: Option<u16>,
        error: Option<&Value>,
        message: Option<&str>,
    ) -> String {
        let msg = error.map_or_else(
            || message.unwrap_or_default().to_owned(),
            |error| match error.get("message").filter(|m| is_truthy(m)) {
                Some(Value::String(text)) => text.clone(),
                Some(other) => crate::json::to_string(other).unwrap_or_default(),
                None => crate::json::to_string(error).unwrap_or_default(),
            },
        );
        match (status, msg.is_empty()) {
            (Some(status), false) => format!("{status} {msg}"),
            (Some(status), true) => format!("{status} status code (no body)"),
            (None, false) => msg,
            (None, true) => String::from("(no status code or body)"),
        }
    }

    /// JavaScript `String(value)` for a JSON value.
    fn js_string(value: &Value) -> String {
        match value {
            Value::String(text) => text.clone(),
            Value::Object(_) => String::from("[object Object]"),
            Value::Array(items) => items
                .iter()
                .map(|item| {
                    if item.is_null() {
                        String::new()
                    } else {
                        js_string(item)
                    }
                })
                .collect::<Vec<_>>()
                .join(","),
            other => crate::json::to_string(other).unwrap_or_default(),
        }
    }
}
