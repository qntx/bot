//! Google AI Ultra Interactions (`google-interactions`).
//!
//! Supply the authorized
//! `Authorization` header in [`StreamOptions::headers`] on every call. There is
//! no API-key substitution, OAuth flow or provider registration here. Only
//! same-origin redirects may receive the transcript or credentials.
//!
//! Error classification reads through EOF independently of display. A selected
//! message or trimmed fallback above 65,536 UTF-8 bytes is withheld in full.
//! Otherwise effective credentials are masked before the 4,000 UTF-16 unit
//! display limit. The [sender](crate::stream::AssistantStreamSender) protects
//! metadata and terminal errors; raw provider hooks still receive wire data.
//!
//! A thought signature is replayable only if the intact field is safe. Signature
//! deltas stay private until assembled. Unsafe tool identifiers and names fail
//! before the call starts. Raw callbacks still see the original provider events.
//!
//! Counts must be exact nonnegative integers fitting `u64`, including decimal
//! and exponent spellings. Only missing or null counts default to zero. Invalid counts, cached
//! input exceeding input, and output plus thought exceeding `u64` terminate
//! with an error, preserving earlier partials without publishing invalid usage.

mod error;
mod request;
mod steps;
mod usage;

use std::sync::Arc;

use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::google_shared::resolve_google_thinking_level;
use super::stream_support::{
    self, STREAM_CAPACITY, byte_string_headers, closed, finish, initial_message,
};
use crate::cost::clamp_thinking_level;
use crate::http::client::{HttpClient, SendError, backoff, node_timer, now_ms};
use crate::http::headers::{
    HeaderRecord, byte_string_error, normalized_header_value, provider_headers_to_record,
    validate_header_name,
};
use crate::http::retry::{jitter, provider_retry_decision};
use crate::identity::{ClientIdentityTarget, OVO_PRODUCT, OVO_VERSION, get_identity_headers};
use crate::options::{ResponseMetadata, SimpleStreamOptions, StreamOptions};
use crate::provider::ChatApi;
use crate::stream::{AssistantStream, AssistantStreamSender};
use crate::transcript::TranscriptContext;
use crate::types::model::{Model, ModelThinkingLevel, ThinkingLevel};
use crate::types::tool::ToolChoice;

/// Native tool policy, sent only when tools are declared.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InteractionsToolChoice {
    /// The model decides whether to call tools.
    Auto,
    /// Disable tool calls.
    None,
    /// Require a tool call.
    Any,
}

/// `ResolvedGoogleThinkingLevel` excludes the generic `max` effort.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InteractionsThinkingLevel {
    /// Minimal thinking.
    Minimal,
    /// Low thinking.
    Low,
    /// Medium thinking.
    Medium,
    /// High thinking.
    High,
    /// Extra-high thinking.
    Xhigh,
}

/// Options for [`GoogleInteractionsApi::stream_with`].
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct GoogleInteractionsOptions {
    /// Shared request options, including caller authorization and hooks.
    pub base: StreamOptions,
    /// Omit for the model default.
    pub thinking_level: Option<InteractionsThinkingLevel>,
    /// Native tool choice.
    pub tool_choice: Option<InteractionsToolChoice>,
}

impl GoogleInteractionsOptions {
    fn from_simple(
        model: &Model,
        context: &TranscriptContext,
        options: &SimpleStreamOptions,
    ) -> Result<Self, String> {
        let level = clamp_thinking_level(
            model,
            options
                .reasoning
                .map_or(ModelThinkingLevel::Off, Into::into),
        );
        let thinking_level = level
            .thinking()
            .map(|level| {
                Ok(match resolve_google_thinking_level(model, level)? {
                    ThinkingLevel::Minimal => InteractionsThinkingLevel::Minimal,
                    ThinkingLevel::Low => InteractionsThinkingLevel::Low,
                    ThinkingLevel::Medium => InteractionsThinkingLevel::Medium,
                    ThinkingLevel::High => InteractionsThinkingLevel::High,
                    ThinkingLevel::Xhigh => InteractionsThinkingLevel::Xhigh,
                    ThinkingLevel::Max => {
                        return Err(String::from("Unsupported Google thinking level: max"));
                    }
                })
            })
            .transpose()?;
        Ok(Self {
            base: crate::options::build_base_options(model, context, Some(options), None),
            thinking_level,
            tool_choice: options.tool_choice.map(|choice| match choice {
                ToolChoice::Auto => InteractionsToolChoice::Auto,
                ToolChoice::None => InteractionsToolChoice::None,
            }),
        })
    }
}

/// Stateless Interactions adapter sharing an HTTP connection pool.
#[derive(Debug)]
pub struct GoogleInteractionsApi {
    http: Arc<HttpClient>,
}

impl GoogleInteractionsApi {
    /// Use the supplied pool for every request.
    #[must_use]
    pub const fn new(http: Arc<HttpClient>) -> Self {
        Self { http }
    }

    /// Submit one transcript. Header timeout does not cover the streaming body.
    #[must_use]
    pub fn stream_with(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: GoogleInteractionsOptions,
    ) -> AssistantStream {
        let initial = initial_message(model);
        let model = model.clone();
        let http = Arc::clone(&self.http);
        AssistantStream::spawn(initial.clone(), STREAM_CAPACITY, move |mut sender| async move {
            let signal = options.base.signal.clone().unwrap_or_default();
            let response = tokio::select! {
                biased;
                () = signal.cancelled() => Err(String::from("Request aborted")),
                result = exchange(&http, &model, &context, &options, &signal, &mut sender) => result,
            };
            let outcome = match response {
                Err(error) => Err(error),
                Ok(response) => tokio::select! {
                    biased;
                    () = signal.cancelled() => Err(String::from("This operation was aborted")),
                    result = steps::fold_response(response, &model, &options.base, &signal, &mut sender) => result,
                },
            };
            finish(sender, outcome, signal.is_cancelled()).await;
        }).unwrap_or_else(|error| AssistantStream::failed(initial, error.to_string()))
    }
}

impl ChatApi for GoogleInteractionsApi {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.stream_with(
            model,
            context,
            GoogleInteractionsOptions {
                base: options,
                ..Default::default()
            },
        )
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        match GoogleInteractionsOptions::from_simple(model, &context, &options) {
            Ok(native) => self.stream_with(model, context, native),
            Err(error) => AssistantStream::failed(initial_message(model), error),
        }
    }
}

fn request_headers(model: &Model, base: &StreamOptions) -> Result<Map<String, Value>, String> {
    let target = ClientIdentityTarget {
        provider: model.provider.as_str().to_owned(),
        base_url: model.base_url.clone(),
    };
    let mut defaults = Map::new();
    for (name, value) in
        get_identity_headers(&target, base.identity.as_ref(), OVO_PRODUCT, OVO_VERSION)
    {
        defaults.insert(name, Value::from(value));
    }
    defaults.insert("accept".into(), Value::from("text/event-stream"));
    defaults.insert("content-type".into(), Value::from("application/json"));
    let merged =
        provider_headers_to_record(&[Some(&defaults), base.headers.as_ref()]).unwrap_or_default();
    let mut headers = Map::new();
    for (name, value) in crate::json::js_entries(&merged) {
        let Some(value) = value.as_str() else {
            continue;
        };
        if let Some(error) = byte_string_error(name).or_else(|| byte_string_error(value)) {
            return Err(error);
        }
        validate_header_name("append", name)?;
        headers.insert(
            name.clone(),
            Value::String(normalized_header_value("append", value)?),
        );
    }
    if !headers
        .keys()
        .any(|name| name.eq_ignore_ascii_case("content-type"))
    {
        headers.insert(
            "content-type".into(),
            Value::from("text/plain;charset=UTF-8"),
        );
    }
    Ok(headers)
}

/// Fetch combines ordinary fields but iterates `set-cookie` separately, so
/// conversion to a record keeps the last cookie. Retry uses only ordinary fields.
fn response_headers(response: &reqwest::Response) -> Map<String, Value> {
    let headers = response.headers();
    let mut names = headers.keys().collect::<Vec<_>>();
    names.sort_unstable_by_key(|name| name.as_str());
    names
        .into_iter()
        .map(|name| {
            let mut values = headers.get_all(name).iter().map(|v| {
                v.as_bytes()
                    .iter()
                    .copied()
                    .map(char::from)
                    .collect::<String>()
            });
            let value = if name == reqwest::header::SET_COOKIE {
                values.next_back().unwrap_or_default()
            } else {
                values.collect::<Vec<_>>().join(", ")
            };
            (name.as_str().to_owned(), Value::from(value))
        })
        .collect()
}

/// Only the delay policy uses `parseFloat`. The hook and quota classifier
/// must see the unmodified Fetch values, including comma-joined duplicates.
fn retry_headers(mut headers: Map<String, Value>) -> Result<HeaderRecord, String> {
    static DECIMAL: std::sync::LazyLock<Result<regex::Regex, regex::Error>> =
        std::sync::LazyLock::new(|| {
            regex::Regex::new(r"^[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
        });
    let decimal = DECIMAL.as_ref().map_err(ToString::to_string)?;
    for (name, scale) in [("retry-after-ms", 1.0), ("retry-after", 1000.0)] {
        let Some(Value::String(value)) = headers.get_mut(name) else {
            continue;
        };
        if let Some(prefix) = decimal.find(crate::text::js_trim_start(value)) {
            let seconds_or_ms = crate::text::js_number_from_str(prefix.as_str());
            if (seconds_or_ms * scale).is_finite() {
                *value = prefix.as_str().to_owned();
            } else {
                value.clear();
            }
        } else if value.parse::<f64>().is_ok() {
            // Rust accepts Infinity and inf, neither of which is a usable delay.
            value.clear();
        } else if name == "retry-after"
            && let Some(date) = http_date(value)
        {
            *value = date;
        }
    }
    Ok(HeaderRecord::from_record(&headers))
}

/// Normalize obsolete HTTP dates to IMF-fixdate. The shared policy subtracts
/// its single clock sample, just as it does for an ordinary GMT header.
fn http_date(value: &str) -> Option<String> {
    let fields = value.split_ascii_whitespace().collect::<Vec<_>>();
    match fields.as_slice() {
        [weekday, month, day, clock, year] if weekday.len() == 3 => {
            Some(format!("{weekday}, {day} {month} {year} {clock} GMT"))
        }
        [weekday, date, clock, zone] if weekday.ends_with(',') => {
            let mut parts = date.split('-');
            let day = parts.next()?;
            let month = parts.next()?;
            let year = parts.next()?;
            if parts.next().is_some() || year.len() != 2 {
                return None;
            }
            // V8 interprets years 00..49 in the 2000s and 50..99 in the 1900s.
            let century = if year < "50" { 20 } else { 19 };
            Some(format!(
                "{weekday} {day} {month} {century}{year} {clock} {zone}"
            ))
        }
        _ => None,
    }
}

async fn exchange(
    http: &HttpClient,
    model: &Model,
    context: &TranscriptContext,
    options: &GoogleInteractionsOptions,
    signal: &CancellationToken,
    sender: &mut AssistantStreamSender,
) -> Result<reqwest::Response, String> {
    let base = &options.base;
    if !base
        .headers
        .iter()
        .flat_map(|headers| headers.keys())
        .any(|name| name.eq_ignore_ascii_case("authorization"))
    {
        return Err(format!("No credentials for provider: {}", model.provider));
    }
    let mut payload = request::build_request(model, context, options)?;
    if let Some(hook) = &base.on_payload {
        if let Some(replacement) = hook(&payload, model).await {
            payload = replacement;
        }
        if signal.is_cancelled() {
            return Err(String::from("Request aborted"));
        }
    }
    let outgoing = request_headers(model, base)?;
    sender.set_request_headers(&outgoing);
    let pairs = byte_string_headers(&outgoing);
    if pairs.iter().any(|(_, bytes)| !bytes.is_ascii()) {
        sender.redactor_mut().extend_headers(
            pairs
                .iter()
                .map(|(name, bytes)| (*name, String::from_utf8_lossy(bytes))),
        );
    }
    let body = crate::json::to_vec(&payload)
        .map_err(|error| error.to_string())?
        .into();
    let url = format!(
        "{}/interactions:createPerUserQuota",
        model.base_url.trim_end_matches('/')
    );
    let request = http
        .fetch_post(url, body, &pairs, sender.redactor_mut())
        .map_err(|error| error.to_string())?;
    let timeout = base
        .timeout_ms
        .filter(|ms| *ms != 0)
        .map(|ms| node_timer(ms as f64));
    let budget = base.max_retries.unwrap_or_default();
    let mut attempt = 0;
    loop {
        if signal.is_cancelled() {
            return Err(String::from("Request aborted"));
        }
        let response = request
            .send(timeout, signal)
            .await
            .map_err(|error| transport_error(error, base.timeout_ms))?;
        let metadata = ResponseMetadata {
            status: response.status().as_u16(),
            headers: response_headers(&response),
        };
        if let Some(hook) = &base.on_response {
            hook(&metadata, model).await;
            if signal.is_cancelled() {
                return Err(String::from("Request aborted"));
            }
        }
        if response.status().is_success() {
            if matches!(metadata.status, 204 | 205) {
                return Err(format!("{} response has no body", model.provider));
            }
            sender.start().await.map_err(|_| closed())?;
            return Ok(response);
        }
        // The header policy can propose a delay or a cap prefix. Only the
        // completed body can authorize the retry or select that prefix.
        let retry_after = metadata
            .headers
            .get("retry-after")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let proposal = provider_retry_decision(
            Some(u32::from(metadata.status)),
            &retry_headers(metadata.headers)?,
            attempt,
            budget - attempt,
            &[],
            base.max_retry_delay_ms,
            now_ms(),
            &jitter,
        );
        let delay_ms = error::retry_delay(
            response,
            retry_after.as_deref(),
            &model.id,
            proposal,
            sender,
        )
        .await?;
        backoff(delay_ms, signal)
            .await
            .map_err(|_| String::from("Request aborted"))?;
        attempt += 1;
    }
}

fn transport_error(error: SendError, timeout: Option<u64>) -> String {
    match error {
        SendError::Timeout { source: None } => format!(
            "Google response headers timed out after {}ms",
            timeout.unwrap_or_default()
        ),
        SendError::Connect(_) => String::from("fetch failed: connection error"),
        SendError::Request(source) if source.is_redirect() => {
            String::from("fetch failed: redirect count exceeded")
        }
        SendError::Request(_) => String::from("fetch failed: request error"),
        SendError::Aborted => String::from("Request aborted"),
        _ => error.to_string(),
    }
}
