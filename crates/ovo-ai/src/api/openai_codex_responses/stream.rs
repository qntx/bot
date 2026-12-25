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
    STREAM_CAPACITY, closed, finish, header_pairs, initial_message, notify_response,
    on_provider_stream_event, send,
};
use crate::auth::redact::redact_header_values;
use crate::http::client::{MAX_ERROR_BODY_BYTES, SendError, read_capped_body};
use crate::http::error_body::with_cause_detail;
use crate::http::retry::{DEFAULT_MAX_RETRY_DELAY_MS, codex_retry_after_delay_ms};
use crate::http::sse::{EndOfStream, SseEventStream};
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::provider::ChatApi;
use crate::stream::{AssistantStream, AssistantStreamSender, DoneReason, Metadata};
use crate::text::js_trim;
use crate::transcript::TranscriptContext;
use crate::types::content::StopReason;
use crate::types::model::Model;

type StaticRegex = LazyLock<Result<regex::Regex, regex::Error>>;

static TERMINAL_RATE_LIMIT: StaticRegex = LazyLock::new(|| {
    regex::Regex::new(
        r"(?i)GoUsageLimitError|FreeUsageLimitError|Monthly usage limit reached|available balance|insufficient_quota|out of budget|quota exceeded|billing",
    )
});
static RETRYABLE_TEXT: StaticRegex = LazyLock::new(|| {
    regex::Regex::new(
        r"(?i)rate.?limit|overloaded|service.?unavailable|upstream.?connect|connection.?refused",
    )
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
    /// `stream`/`streamSimple` over the SSE transport.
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
        // Upstream writes the active mid-conversation effort before any failure.
        if let Some(level) = super::configuration_update_effort(model, options.reasoning_effort) {
            send(sender, Metadata::ProviderThinkingLevel(level.to_owned())).await?;
        }
        let mut request = self.prepare(model, context, options).await?;
        request
            .headers
            .insert("content-encoding".into(), Value::from("zstd"));
        let compressed = zstd::bulk::compress(&request.body, 3)
            .map_err(|error| format!("Failed to compress Codex request: {error}"))?;
        let result = self
            .run_prepared(
                model,
                options,
                signal,
                sender,
                &request,
                bytes::Bytes::from(compressed),
            )
            .await;
        result.map_err(|error| redact_header_values(error, &request.headers))
    }

    async fn run_prepared(
        &self,
        model: &Model,
        options: &OpenAiCodexResponsesOptions,
        signal: &CancellationToken,
        sender: &mut AssistantStreamSender,
        request: &super::CodexRequest,
        body: bytes::Bytes,
    ) -> Result<DoneReason, String> {
        let input = AttemptInput {
            url: &request.url,
            headers: &request.headers,
            body: &body,
            timeout: header_timeout(options.base.timeout_ms),
            base: &options.base,
            signal,
            model,
        };
        let response = send_sse(&self.http, &input).await?;
        sender.start().await.map_err(|_| closed())?;
        let mut state = ResponsesState::codex(
            model,
            &request.grammar_tool_input_properties,
            options.service_tier,
        );
        process_events(
            &mut state,
            response,
            signal,
            sender,
            &options.base,
            model,
            &request.headers,
        )
        .await?;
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
    /// The response branch already waited; try the next attempt.
    Retry,
    /// The error thrown out of pi's `try` branch.
    Failure(AttemptFailure),
}

struct AttemptFailure {
    message: String,
    kind: FailureKind,
}

enum FailureKind {
    /// Transport or friendly provider error; pi's `catch` can retry both.
    Ordinary,
    /// `RetryDelayExceededError`, which pi never retries.
    RetryDelayCap,
}

struct AttemptInput<'a> {
    url: &'a str,
    headers: &'a serde_json::Map<String, Value>,
    body: &'a bytes::Bytes,
    timeout: Option<Duration>,
    base: &'a StreamOptions,
    signal: &'a CancellationToken,
    model: &'a Model,
}

async fn send_sse(
    http: &crate::http::client::HttpClient,
    input: &AttemptInput<'_>,
) -> Result<reqwest::Response, String> {
    let max_retries = input.base.max_retries.unwrap_or(0);
    let mut attempt = 0;
    loop {
        if input.signal.is_cancelled() {
            return Err(String::from(ABORTED));
        }
        let can_retry = attempt < max_retries;
        match send_attempt(http, input, can_retry, attempt).await {
            Attempt::Success(response) => return Ok(response),
            Attempt::Retry => {}
            Attempt::Failure(failure) => {
                if input.signal.is_cancelled() {
                    return Err(String::from(ABORTED));
                }
                let retry = can_retry
                    && !matches!(failure.kind, FailureKind::RetryDelayCap)
                    && failure.message != ABORTED
                    && !failure.message.contains("usage limit");
                if !retry {
                    return Err(failure.message);
                }
                if !sleep(backoff_ms(attempt), input.signal).await {
                    return Err(String::from(ABORTED));
                }
            }
        }
        attempt += 1;
    }
}

async fn send_attempt(
    http: &crate::http::client::HttpClient,
    input: &AttemptInput<'_>,
    can_retry: bool,
    attempt: u32,
) -> Attempt {
    let headers = header_pairs(input.headers);
    let sent = http
        .send_single(input.url, input.body, &headers, input.timeout, input.signal)
        .await;
    let mut response = match sent {
        Ok(response) => response,
        Err(error) => {
            return Attempt::Failure(AttemptFailure {
                message: transport_message(error, input.base.timeout_ms),
                kind: FailureKind::Ordinary,
            });
        }
    };
    if let Err(message) = cancellable(
        notify_response(input.base, &response, input.model),
        input.signal,
    )
    .await
    {
        return Attempt::Failure(AttemptFailure {
            message,
            kind: FailureKind::Ordinary,
        });
    }
    let status = response.status();
    if status.is_success() {
        return Attempt::Success(response);
    }
    let Ok(error_body) = read_capped_body(&mut response, MAX_ERROR_BODY_BYTES, input.signal).await
    else {
        return Attempt::Failure(AttemptFailure {
            message: String::from(ABORTED),
            kind: FailureKind::Ordinary,
        });
    };
    let retryable = match is_retryable_error(status.as_u16(), &error_body) {
        Ok(retryable) => retryable,
        Err(message) => {
            return Attempt::Failure(AttemptFailure {
                message,
                kind: FailureKind::Ordinary,
            });
        }
    };
    if can_retry && retryable {
        let now = now_ms();
        let delay = codex_retry_after_delay_ms(
            response
                .headers()
                .get("retry-after-ms")
                .and_then(|value| value.to_str().ok()),
            response
                .headers()
                .get("retry-after")
                .and_then(|value| value.to_str().ok()),
            now,
        );
        if let Some(delay) = delay
            && let Some(message) = validate_retry_delay(delay, input.base.max_retry_delay_ms)
        {
            return Attempt::Failure(AttemptFailure {
                message,
                kind: FailureKind::RetryDelayCap,
            });
        }
        let delay = delay.unwrap_or_else(|| backoff_ms(attempt));
        drop(response);
        return if sleep(delay, input.signal).await {
            Attempt::Retry
        } else {
            Attempt::Failure(AttemptFailure {
                message: String::from(ABORTED),
                kind: FailureKind::Ordinary,
            })
        };
    }
    Attempt::Failure(AttemptFailure {
        message: parse_error_response(&response, &error_body),
        kind: FailureKind::Ordinary,
    })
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

fn regex_matches(pattern: &StaticRegex, text: &str) -> Result<bool, String> {
    match &**pattern {
        Ok(regex) => Ok(regex.is_match(text)),
        Err(error) => Err(format!("invalid Codex retry pattern: {error}")),
    }
}

fn is_retryable_error(status: u16, error_text: &str) -> Result<bool, String> {
    if status == 429 && regex_matches(&TERMINAL_RATE_LIMIT, error_text)? {
        return Ok(false);
    }
    if matches!(status, 429 | 500 | 502 | 503 | 504) {
        return Ok(true);
    }
    regex_matches(&RETRYABLE_TEXT, error_text)
}

/// pi's `parseErrorResponse`: a friendly usage-limit message wins over the
/// provider's own message; raw non-JSON text remains the error.
fn parse_error_response(response: &reqwest::Response, error_text: &str) -> String {
    let mut message = if error_text.is_empty() {
        error_status_text(response)
    } else {
        error_text.to_owned()
    };
    let parsed = crate::json::from_str::<Value>(error_text).ok();
    let Some(error_value) = parsed
        .as_ref()
        .and_then(|parsed| parsed.get("error"))
        .filter(|error| crate::json::is_truthy(error))
    else {
        return message;
    };
    let error = error_value.as_object();
    let friendly = usage_limit_message(error, response.status().as_u16());
    if let Some(provider_message) = error
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
    {
        provider_message.clone_into(&mut message);
    }
    friendly.unwrap_or(message)
}

fn usage_limit_message(
    error: Option<&serde_json::Map<String, Value>>,
    status: u16,
) -> Option<String> {
    let code = error.and_then(|error| {
        error
            .get("code")
            .and_then(Value::as_str)
            .filter(|code| !code.is_empty())
            .or_else(|| {
                error
                    .get("type")
                    .and_then(Value::as_str)
                    .filter(|kind| !kind.is_empty())
            })
    });
    let usage_limited = code.is_some_and(|code| {
        let code = code.to_lowercase();
        code.contains("usage_limit_reached")
            || code.contains("usage_not_included")
            || code.contains("rate_limit_exceeded")
    }) || status == 429;
    if !usage_limited {
        return None;
    }
    let plan = error
        .and_then(|error| error.get("plan_type"))
        .and_then(Value::as_str)
        .filter(|plan| !plan.is_empty())
        .map_or_default(|plan| format!(" ({} plan)", plan.to_lowercase()));
    let when = error
        .and_then(|error| error.get("resets_at"))
        .filter(|value| crate::json::is_truthy(value))
        .and_then(reset_seconds)
        .map_or_default(|reset| reset_suffix(reset, now_ms()));
    Some(
        format!("You have hit your ChatGPT usage limit{plan}.{when}")
            .trim()
            .to_owned(),
    )
}

fn now_ms() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |now| now.as_secs_f64() * 1000.0)
}

fn reset_seconds(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => Some(crate::text::js_number_from_str(text)),
        Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
        Value::Null | Value::Array(_) | Value::Object(_) => None,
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

fn error_status_text(response: &reqwest::Response) -> String {
    let status = response.status();
    let phrase = response
        .extensions()
        .get::<hyper::ext::ReasonPhrase>()
        .map(|phrase| {
            phrase
                .as_bytes()
                .iter()
                .copied()
                .map(char::from)
                .collect::<String>()
        });
    match phrase.as_deref().or_else(|| status.canonical_reason()) {
        None | Some("") => String::from("Request failed"),
        Some(text) => text.to_owned(),
    }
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
    headers: &serde_json::Map<String, Value>,
) -> Result<(), String> {
    let mut events = SseEventStream::new(response.bytes_stream(), EndOfStream::Flush);
    loop {
        let next = tokio::select! {
            biased;
            () = signal.cancelled() => return Err(String::from(ABORTED)),
            next = events.next() => next,
        };
        let Some(next) = next else { break };
        let sse = next.map_err(|error| error.to_string())?;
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
            EventMapping::Terminal {
                mut event,
                end_turn,
            } => {
                redact_terminal_diagnostics(&mut event, headers);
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

fn redact_json_string(value: &mut Value, headers: &serde_json::Map<String, Value>) {
    let Some(text) = value.as_str() else {
        return;
    };
    *value = Value::from(redact_header_values(text.to_owned(), headers));
}

/// The raw provider-event hook has already seen the original terminal event.
/// Before the shared fold stores provider diagnostics in the final message,
/// remove credential echoes from the fields that become `responseId` and
/// `rawStopReason`.
fn redact_terminal_diagnostics(event: &mut Value, headers: &serde_json::Map<String, Value>) {
    let Some(response) = event.get_mut("response").and_then(Value::as_object_mut) else {
        return;
    };
    if let Some(id) = response.get_mut("id") {
        redact_json_string(id, headers);
    }
    if let Some(reason) = response
        .get_mut("incomplete_details")
        .and_then(Value::as_object_mut)
        .and_then(|details| details.get_mut("reason"))
    {
        redact_json_string(reason, headers);
    }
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
    let end_turn = event
        .get("response")
        .and_then(|response| response.get("end_turn"))
        .and_then(Value::as_bool);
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

    use super::{backoff_ms, is_retryable_error, node_timeout, validate_retry_delay};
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

    fn retryable(status: u16, error_text: &str) -> bool {
        is_retryable_error(status, error_text).unwrap()
    }

    #[test]
    fn usage_limit_numeric_string_reset_keeps_pi_suffix() {
        let error = serde_json::json!({
            "code": "usage_limit_reached",
            "resets_at": "1"
        });
        let message = super::usage_limit_message(error.as_object(), 429).unwrap();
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
