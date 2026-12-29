// Ported from earendil-works/pi packages/ai/src/api/openai-codex-responses.ts (MIT).
//! Codex Responses SSE transport: compression, retries, event mapping and
//! the shared Responses fold.

use std::sync::LazyLock;
use std::time::Duration;

use futures::StreamExt;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use super::{ABORTED, OpenAiCodexResponsesApi, OpenAiCodexResponsesOptions, cancellable};
use crate::api::openai_responses::shared::ResponsesState;
use crate::api::stream_support::{
    STREAM_CAPACITY, bounded_sse, byte_string_headers, closed, finish, header_pairs,
    initial_message, on_provider_stream_event, publish_effort, response_status_text, send,
};
use crate::http::client::{HttpClient, SendError, now_ms};
use crate::http::error_body::with_cause_detail;
use crate::http::retry::{DEFAULT_MAX_RETRY_DELAY_MS, codex_retry_after_delay_ms};
use crate::options::{ResponseMetadata, SimpleStreamOptions, StreamOptions};
use crate::provider::ChatApi;
use crate::retry::{compile_patterns, matches};
use crate::stream::{AssistantStream, AssistantStreamSender, DoneReason, Metadata};
use crate::text::js_trim;
use crate::transcript::TranscriptContext;
use crate::types::content::StopReason;
use crate::types::model::Model;

type StaticRegex = LazyLock<Option<regex::Regex>>;

static TERMINAL_RATE_LIMIT: StaticRegex = LazyLock::new(|| {
    compile_patterns(&[
        "GoUsageLimitError",
        "FreeUsageLimitError",
        "Monthly usage limit reached",
        "available balance",
        "insufficient_quota",
        "out of budget",
        "quota exceeded",
        "billing",
    ])
});
static RETRYABLE_TEXT: StaticRegex = LazyLock::new(|| {
    compile_patterns(&[
        "rate.?limit",
        "overloaded",
        "service.?unavailable",
        "upstream.?connect",
        "connection.?refused",
    ])
});
static USAGE_LIMIT: StaticRegex = LazyLock::new(|| {
    compile_patterns(&[
        "usage_limit_reached",
        "usage_not_included",
        "rate_limit_exceeded",
    ])
});

impl ChatApi for OpenAiCodexResponsesApi {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.stream_with(
            model,
            context,
            OpenAiCodexResponsesOptions {
                base: options,
                ..OpenAiCodexResponsesOptions::default()
            },
        )
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        let options = OpenAiCodexResponsesOptions::from_simple(model, &context, &options);
        self.stream_with(model, context, options)
    }
}

impl OpenAiCodexResponsesApi {
    /// Stream one zstd-compressed request over SSE. Retries default to zero,
    /// apply only before streaming, and reuse the prepared body. A positive
    /// `timeout_ms` bounds response headers, not the body or callbacks.
    ///
    /// Unlike pi, the first terminal record must fit in 16 MiB of body bytes,
    /// including framing and heartbeats. Overflow preserves accepted partials
    /// without flushing a cut record. The raw event hook runs before folding;
    /// echoes of final request headers are masked in diagnostics and cause
    /// the entire affected text or thinking replay signature to be omitted.
    /// A contaminated backfill clears the signature without changing visible text.
    /// Unsafe tool item IDs and namespaces are omitted; an unsafe call ID or
    /// tool name fails the stream instead of publishing a rewritten identity.
    /// A terminal without a response fails even after a complete tool call.
    #[must_use]
    pub fn stream_with(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: OpenAiCodexResponsesOptions,
    ) -> AssistantStream {
        let api = self.clone();
        let initial = initial_message(model);
        let model = model.clone();
        AssistantStream::spawn(
            initial.clone(),
            STREAM_CAPACITY,
            move |mut sender| async move {
                let signal = options.base.signal.clone().unwrap_or_default();
                let outcome = api
                    .run(&model, &context, &options, &signal, &mut sender)
                    .await;
                finish(sender, outcome, signal.is_cancelled()).await;
            },
        )
        .unwrap_or_else(|error| AssistantStream::failed(initial, error.to_string()))
    }

    async fn run(
        &self,
        model: &Model,
        context: &TranscriptContext,
        options: &OpenAiCodexResponsesOptions,
        signal: &CancellationToken,
        sender: &mut AssistantStreamSender,
    ) -> Result<DoneReason, String> {
        let mut request = match self.prepare(model, context, options).await {
            Ok(request) => request,
            Err(error) => {
                let level = super::configuration_update_effort(model, options.reasoning_effort);
                publish_effort(sender, level.map(str::to_owned)).await?;
                return Err(error);
            }
        };
        request
            .headers
            .insert("content-encoding".into(), Value::from("zstd"));
        let headers = byte_string_headers(&request.headers);
        let redactor = sender.redactor_mut();
        redactor.extend_confidential_headers(header_pairs(&request.headers));
        if headers.iter().any(|(_, bytes)| !bytes.is_ascii()) {
            redactor.extend_confidential_headers(
                headers
                    .iter()
                    .map(|(name, bytes)| (*name, String::from_utf8_lossy(bytes))),
            );
        }
        publish_effort(sender, request.provider_thinking_level).await?;
        if signal.is_cancelled() {
            return Err(String::from(ABORTED));
        }
        let compressed =
            tokio::task::spawn_blocking(move || zstd::bulk::compress(&request.body, 3))
                .await
                .map_err(|_| String::from("Codex request compression task failed"))?
                .map_err(|error| format!("Failed to compress Codex request: {error}"))?;
        let input = AttemptInput {
            url: &request.url,
            headers: &headers,
            body: bytes::Bytes::from(compressed),
            timeout: header_timeout(options.base.timeout_ms),
            base: &options.base,
            signal,
            model,
        };
        let response = send_sse(&self.http, &input, sender).await?;
        if matches!(response.status().as_u16(), 204 | 205) {
            return Err(String::from("No response body"));
        }
        sender.start().await.map_err(|_| closed())?;
        let mut state = ResponsesState::codex(
            model,
            &request.grammar_tool_input_properties,
            options.service_tier,
        );
        process_events(&mut state, response, signal, sender, &options.base, model).await?;
        if signal.is_cancelled() {
            return Err(String::from(ABORTED));
        }
        match state.stop_reason {
            StopReason::Pending => Err(String::from("Codex stream ended without a stop reason")),
            StopReason::Aborted | StopReason::Error => Err(state
                .error_message
                .unwrap_or_else(|| String::from("An unknown error occurred"))),
            StopReason::Length => Ok(DoneReason::Length),
            StopReason::ToolUse => Ok(DoneReason::ToolUse),
            StopReason::Stop | StopReason::Deferred => Ok(DoneReason::Stop),
        }
    }
}

/// The result of one HTTP attempt before the outer `catch` retry decision.
enum Attempt {
    /// A successful streaming response.
    Success(reqwest::Response),
    /// A retryable denial, with an optional server-requested delay.
    Retry(Option<f64>),
}

struct AttemptInput<'a> {
    url: &'a str,
    headers: &'a [(&'a str, Vec<u8>)],
    body: bytes::Bytes,
    timeout: Option<Duration>,
    base: &'a StreamOptions,
    signal: &'a CancellationToken,
    model: &'a Model,
}

async fn send_sse(
    http: &HttpClient,
    input: &AttemptInput<'_>,
    sender: &mut AssistantStreamSender,
) -> Result<reqwest::Response, String> {
    let max_retries = input.base.max_retries.unwrap_or(0);
    let mut attempt = 0;
    loop {
        if input.signal.is_cancelled() {
            return Err(String::from(ABORTED));
        }
        let can_retry = attempt < max_retries;
        let delay = match send_attempt(http, input, sender, can_retry).await {
            Ok(Attempt::Success(response)) => return Ok(response),
            Ok(Attempt::Retry(Some(delay))) => {
                if let Some(message) = validate_retry_delay(delay, input.base.max_retry_delay_ms) {
                    return Err(message);
                }
                delay
            }
            Ok(Attempt::Retry(None)) => backoff_ms(attempt),
            // pi's catch can retry even a non-retryable status after selecting its message.
            Err(message) if can_retry && message != ABORTED && !message.contains("usage limit") => {
                backoff_ms(attempt)
            }
            Err(message) => return Err(message),
        };
        if !sleep(delay, input.signal).await {
            return Err(String::from(ABORTED));
        }
        attempt += 1;
    }
}

async fn send_attempt(
    http: &HttpClient,
    input: &AttemptInput<'_>,
    sender: &mut AssistantStreamSender,
    can_retry: bool,
) -> Result<Attempt, String> {
    let transport = |error| transport_message(error, input.base.timeout_ms);
    let mut response = http
        .send_single(
            input.url,
            &input.body,
            input.headers,
            sender.redactor_mut(),
            input.timeout,
            input.signal,
        )
        .await
        .map_err(transport)?;
    let status = response.status();
    let metadata = fetch_metadata(&response);
    if let Some(hook) = &input.base.on_response {
        cancellable(hook(&metadata, input.model), input.signal).await?;
    }
    if status.is_success() {
        return Ok(Attempt::Success(response));
    }
    let body = http
        .read_error_body(&mut response, input.signal)
        .await
        .map_err(transport)?;
    let body = fetch_text(&body);
    if can_retry && is_retryable_error(status.as_u16(), body) {
        let header = |name: &str| metadata.headers.get(name).and_then(Value::as_str);
        return Ok(Attempt::Retry(codex_retry_after_delay_ms(
            header("retry-after-ms"),
            header("retry-after"),
            now_ms(),
        )));
    }
    // pi wraps the text in a new Response and reads it again for the denial.
    Err(parse_error_response(&response, fetch_text(body), sender))
}

/// Pinned Node strips one BOM in Fetch and one in its UTF-8 decoder.
fn fetch_text(body: &str) -> &str {
    body.strip_prefix("\u{feff}\u{feff}")
        .or_else(|| body.strip_prefix('\u{feff}'))
        .unwrap_or(body)
}

/// The callback and the retry decision see the same Fetch header values.
fn fetch_metadata(response: &reqwest::Response) -> ResponseMetadata {
    let headers = response.headers();
    let mut metadata = ResponseMetadata {
        status: response.status().as_u16(),
        ..ResponseMetadata::default()
    };
    for name in headers.keys() {
        let mut value = String::new();
        for (index, part) in headers.get_all(name).iter().enumerate() {
            // Headers.entries exposes Set-Cookie separately; the last record wins.
            if name == reqwest::header::SET_COOKIE {
                value.clear();
            } else if index != 0 {
                value.push_str(", ");
            }
            value.extend(part.as_bytes().iter().copied().map(char::from));
        }
        metadata
            .headers
            .insert(name.as_str().into(), Value::String(value));
    }
    metadata
}

fn header_timeout(timeout_ms: Option<u64>) -> Option<Duration> {
    timeout_ms
        .filter(|timeout| *timeout > 0)
        .map(Duration::from_millis)
}

fn transport_message(error: SendError, timeout_ms: Option<u64>) -> String {
    match error {
        SendError::Timeout { source: None } => format!(
            "Codex SSE response headers timed out after {}ms",
            timeout_ms.unwrap_or_default()
        ),
        SendError::InvalidProxy { .. } => String::from("Invalid proxy URL"),
        SendError::Aborted => String::from(ABORTED),
        other => with_cause_detail(&other),
    }
}

fn backoff_ms(attempt: u32) -> f64 {
    // `u32` exponents beyond i32::MAX would wrap with `cast_signed`; every
    // exponent past 1023 is already infinite in JS, so cap the conversion.
    1000.0 * 2f64.powi(attempt.min(1024).cast_signed())
}

async fn sleep(delay_ms: f64, signal: &CancellationToken) -> bool {
    if signal.is_cancelled() {
        return false;
    }
    tokio::select! {
        biased;
        () = signal.cancelled() => false,
        () = tokio::time::sleep(node_timeout(delay_ms)) => true,
    }
}

/// Node's `setTimeout` range coercion: non-numbers, values below 1 ms and
/// values outside the signed 32-bit range become a 1 ms timer. pi's `sleep`
/// inherits that behavior from the pinned runtime.
fn node_timeout(delay_ms: f64) -> Duration {
    const NODE_MAX_TIMEOUT_MS: f64 = 2_147_483_647.0;
    let delay_ms = if (1.0..=NODE_MAX_TIMEOUT_MS).contains(&delay_ms) {
        delay_ms
    } else {
        1.0
    };
    Duration::from_secs_f64(delay_ms / 1000.0)
}

fn validate_retry_delay(delay_ms: f64, max_retry_delay_ms: Option<f64>) -> Option<String> {
    let maximum = max_retry_delay_ms.unwrap_or(DEFAULT_MAX_RETRY_DELAY_MS);
    if maximum > 0.0 && delay_ms > maximum {
        let requested = crate::text::js_number_to_string((delay_ms / 1000.0).ceil());
        let maximum = crate::text::js_number_to_string((maximum / 1000.0).ceil());
        return Some(format!(
            "Server requested {requested}s retry delay (max: {maximum}s)"
        ));
    }
    None
}

fn is_retryable_error(status: u16, error_text: &str) -> bool {
    match status {
        429 => !matches(&TERMINAL_RATE_LIMIT, error_text),
        500 | 502 | 503 | 504 => true,
        _ => matches(&RETRYABLE_TEXT, error_text),
    }
}

/// pi's `parseErrorResponse`: a friendly usage-limit message wins over the
/// provider's own message; raw non-JSON text remains the error.
fn parse_error_response(
    response: &reqwest::Response,
    error_text: &str,
    sender: &mut AssistantStreamSender,
) -> String {
    if error_text.is_empty() {
        let reason = response_status_text(response);
        return if reason.is_empty() {
            String::from("Request failed")
        } else {
            reason
        };
    }
    crate::json::from_str::<Value>(error_text)
        .ok()
        .as_ref()
        .and_then(|parsed| parsed.get("error"))
        .filter(|error| crate::json::is_truthy(error))
        .and_then(|error| provider_message(error, response.status().as_u16(), sender))
        .unwrap_or_else(|| error_text.to_owned())
}

fn provider_message(
    error: &Value,
    status: u16,
    sender: &mut AssistantStreamSender,
) -> Option<String> {
    let truthy = |name: &str| {
        error
            .get(name)
            .filter(|value| crate::json::is_truthy(value))
    };
    let usage_limited = match truthy("code").or_else(|| truthy("type")) {
        Some(value) => matches(&USAGE_LIMIT, &denial_string(value)?),
        None => false,
    };
    if !usage_limited && status != 429 {
        return truthy("message").and_then(denial_string);
    }
    let when = match truthy("resets_at") {
        Some(value) => reset_suffix(reset_seconds(value)?, now_ms()),
        None => String::new(),
    };
    let prefix = "You have hit your ChatGPT usage limit";
    let Some(plan) = truthy("plan_type") else {
        return Some(format!("{prefix}.{when}"));
    };
    // toLowerCase throws on non-strings. Friendly usage limits are final
    // even in pi's catch branch, so only now can we commit classification.
    let mut plan = plan.as_str()?.to_owned();
    let render = |text: &str| format!("{prefix} ({} plan).{when}", text.to_lowercase());
    sender.classify_terminal(&render(&plan));
    sender.redactor().redact_field(&mut plan);
    Some(render(&plan))
}

/// JSON cannot supply a callable replacement for Object.prototype.toString.
/// Array.join implicitly converts every non-null element in turn.
fn denial_string(value: &Value) -> Option<String> {
    fn throws(value: &Value) -> bool {
        match value {
            Value::Array(items) => items.iter().any(throws),
            Value::Object(object) => object.contains_key("toString"),
            _ => false,
        }
    }
    (!throws(value)).then(|| crate::json::js_string(value))
}

fn reset_seconds(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        Value::Bool(_) => Some(1.0),
        _ => Some(crate::text::js_number_from_str(&denial_string(value)?)),
    }
}

#[expect(
    clippy::suboptimal_flops,
    reason = "upstream multiplies reset seconds before subtracting Date.now; fusing changes rounding"
)]
fn reset_suffix(reset: f64, now_ms: f64) -> String {
    let rounded = ((reset * 1000.0 - now_ms) / 60_000.0).round();
    let minutes = if rounded.is_nan() {
        rounded
    } else {
        rounded.max(0.0)
    };
    format!(
        " Try again in ~{} min.",
        crate::text::js_number_to_string(minutes)
    )
}

enum EventMapping<'a> {
    Ignore,
    Error(String),
    Pass(&'a Value),
    Terminal {
        event: Value,
        end_turn: Option<bool>,
    },
}

async fn process_events(
    state: &mut ResponsesState<'_>,
    response: reqwest::Response,
    signal: &CancellationToken,
    sender: &mut AssistantStreamSender,
    base: &StreamOptions,
    model: &Model,
) -> Result<(), String> {
    let mut events = bounded_sse(response, "Codex");
    loop {
        let next = tokio::select! {
            biased;
            () = signal.cancelled() => return Err(String::from(ABORTED)),
            next = events.next() => next,
        };
        let Some(next) = next else { break };
        let sse = next?;
        let data = match js_trim(&sse.data) {
            "" | "[DONE]" => continue,
            data => data,
        };
        let event: Value = crate::json::from_str(data)
            .map_err(|error| format!("Invalid Codex SSE JSON: {error}"))?;
        cancellable(on_provider_stream_event(base, &event, model), signal).await?;
        match map_event(&event) {
            EventMapping::Ignore => {}
            EventMapping::Error(message) => return Err(message),
            EventMapping::Pass(event) => state.apply(event, sender).await?,
            EventMapping::Terminal { event, end_turn } => {
                if let Some(end_turn) = end_turn {
                    send(sender, Metadata::EndTurn(end_turn)).await?;
                }
                state.apply(&event, sender).await?;
                break;
            }
        }
    }
    state.finish_checks()
}

/// `mapCodexEvents`: hook ordering lives in the caller; this maps one raw
/// event before the shared Responses fold sees it.
fn map_event(event: &Value) -> EventMapping<'_> {
    let Some(kind) = event.get("type").and_then(Value::as_str) else {
        return EventMapping::Ignore;
    };
    if kind == "error" {
        let (code, message) = event_error_parts(event);
        let detail = message
            .filter(|message| !message.is_empty())
            .or_else(|| code.filter(|code| !code.is_empty()))
            .unwrap_or_else(|| crate::json::to_string(event).unwrap_or_default());
        return EventMapping::Error(format!("Codex error: {detail}"));
    }
    if kind == "response.failed" {
        let message = event
            .get("response")
            .and_then(|response| response.get("error"))
            .and_then(|error| error.get("message"))
            .and_then(Value::as_str)
            .filter(|message| !message.is_empty())
            .unwrap_or("Codex response failed");
        return EventMapping::Error(String::from(message));
    }
    if !matches!(
        kind,
        "response.done" | "response.completed" | "response.incomplete"
    ) {
        return EventMapping::Pass(event);
    }
    let missing = |value: &str| {
        EventMapping::Error(format!(
            "Cannot read properties of {value} (reading 'output')"
        ))
    };
    let end_turn = match event.get("response") {
        None => return missing("undefined"),
        Some(Value::Null) => return missing("null"),
        Some(raw) => raw.get("end_turn").and_then(Value::as_bool),
    };
    let mut mapped = event.clone();
    if let Some(object) = mapped.as_object_mut() {
        object.insert("type".into(), Value::from("response.completed"));
        if let Some(response) = object.get_mut("response").and_then(Value::as_object_mut) {
            let valid = response
                .get("status")
                .and_then(Value::as_str)
                .is_some_and(|status| {
                    matches!(
                        status,
                        "completed"
                            | "incomplete"
                            | "failed"
                            | "cancelled"
                            | "queued"
                            | "in_progress"
                    )
                });
            if !valid {
                response.shift_remove("status");
            }
        }
    }
    EventMapping::Terminal {
        event: mapped,
        end_turn,
    }
}

fn event_error_parts(event: &Value) -> (Option<String>, Option<String>) {
    let nested = event.get("error").and_then(Value::as_object);
    let pick = |field: &str| {
        event
            .get(field)
            .and_then(Value::as_str)
            .or_else(|| {
                nested
                    .and_then(|error| error.get(field))
                    .and_then(Value::as_str)
            })
            .map(str::to_owned)
    };
    (pick("code"), pick("message"))
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{backoff_ms, is_retryable_error as retryable, node_timeout, validate_retry_delay};
    use crate::http::retry::codex_retry_after_delay_ms;

    #[test]
    fn zero_retry_delay_cap_disables_the_cap() {
        assert_eq!(validate_retry_delay(120_000.0, Some(0.0)), None);
        assert!(validate_retry_delay(61_000.0, None).is_some());
        assert!(validate_retry_delay(2_000.0, Some(1.0)).is_some());
    }

    #[test]
    fn retry_after_uses_number_conversion_and_clamps_negative_delays() {
        assert_eq!(codex_retry_after_delay_ms(None, Some("NaN"), 0.0), None);
        assert_eq!(
            codex_retry_after_delay_ms(None, Some("Infinity"), 0.0),
            None
        );
        assert_eq!(
            codex_retry_after_delay_ms(None, Some("1.5"), 0.0),
            Some(1500.0)
        );
        assert_eq!(
            codex_retry_after_delay_ms(None, Some("0x3d"), 0.0),
            Some(61_000.0)
        );
        assert_eq!(codex_retry_after_delay_ms(None, Some("-1"), 0.0), Some(0.0));
        assert_eq!(
            codex_retry_after_delay_ms(None, Some("1e308"), 0.0),
            Some(f64::INFINITY)
        );
        assert_eq!(codex_retry_after_delay_ms(None, Some(""), 0.0), None);
    }

    #[test]
    fn retry_after_dates_are_bounded_and_iso_is_not_numeric() {
        assert_eq!(
            codex_retry_after_delay_ms(
                None,
                Some("Sun, 06 Nov 9223372036854775807 08:49:37 GMT"),
                0.0
            ),
            None
        );
        assert_eq!(
            codex_retry_after_delay_ms(None, Some("2099-01-01T00:00:00Z"), 0.0),
            Some(4_070_908_800_000.0)
        );
    }

    #[test]
    fn empty_retry_after_ms_is_a_numeric_zero_that_wins() {
        assert_eq!(
            codex_retry_after_delay_ms(Some(""), Some("61"), 0.0),
            Some(0.0)
        );
        assert_eq!(
            codex_retry_after_delay_ms(Some("not-a-number"), Some("0"), 0.0),
            Some(0.0)
        );
    }

    #[test]
    fn node_timeout_clamps_overflow_like_the_pinned_runtime() {
        assert_eq!(node_timeout(f64::INFINITY), Duration::from_millis(1));
        assert_eq!(node_timeout(2_147_483_648.0), Duration::from_millis(1));
        assert_eq!(node_timeout(0.0), Duration::from_millis(1));
        assert_eq!(node_timeout(0.5), Duration::from_millis(1));
        assert_eq!(node_timeout(-1.0), Duration::from_millis(1));
        assert_eq!(node_timeout(1.5), Duration::from_micros(1500));
        assert_eq!(node_timeout(250.0), Duration::from_millis(250));
    }

    #[test]
    fn backoff_exponents_do_not_wrap() {
        assert_eq!(backoff_ms(0), 1000.0);
        assert_eq!(backoff_ms(2), 4000.0);
        assert!(backoff_ms(1024).is_infinite());
        assert!(backoff_ms(u32::MAX).is_infinite());
    }

    #[test]
    fn usage_limit_numeric_string_reset_keeps_pi_suffix() {
        let error = serde_json::json!({
            "code": "usage_limit_reached",
            "resets_at": "1"
        });
        let mut sender = super::AssistantStreamSender::new(tokio::sync::mpsc::channel(1).0);
        let message = super::provider_message(&error, 429, &mut sender).unwrap();
        assert!(
            message.ends_with("Try again in ~0 min."),
            "numeric string reset lost its suffix: {message}"
        );
        assert_eq!(super::reset_suffix(90.0, 0.0), " Try again in ~2 min.");
        assert_eq!(super::reset_suffix(1.0, 2_000.0), " Try again in ~0 min.");
    }

    #[test]
    fn retry_classification_matches_pi() {
        assert!(!retryable(429, "quota exceeded"));
        assert!(retryable(429, "try again"));
        assert!(retryable(500, ""));
        assert!(retryable(502, ""));
        assert!(retryable(503, ""));
        assert!(retryable(504, ""));
        assert!(!retryable(501, ""));
        assert!(retryable(400, "Service Unavailable"));
        assert!(!retryable(400, "bad input"));
    }
}
