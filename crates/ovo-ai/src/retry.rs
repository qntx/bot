// Ported from earendil-works/pi packages/ai/src/utils/retry.ts (MIT).
//! Agent-level retry classification and policy: upstream `utils/retry.ts`.
//!
//! Cancellation in ovo is `tokio_util::sync::CancellationToken` and the
//! backoff sleep uses the Tokio timer.
//!
//! Error-text classification keeps the upstream pattern fragments
//! verbatim and translates them into Rust regexes with the exact boolean
//! `.test()` semantics of JS non-unicode `/i` matching
//! (`js_fragment_to_rust`): per-letter case classes instead of Unicode
//! folding, the JS `.`/`\s`/`\S` classes, and the look-arounds as
//! boundary classes.

use std::future::Future;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

use crate::types::content::StopReason;
use crate::types::message::AssistantMessage;

/// Verbatim upstream `NON_RETRYABLE_PROVIDER_LIMIT_ERROR_PATTERN`
/// fragments (`utils/retry.ts` at the pinned commit), joined with `|`
/// under the JS `i` flag upstream.
const NON_RETRYABLE_FRAGMENTS: &[&str] = &[
    "GoUsageLimitError",
    "FreeUsageLimitError",
    "Monthly usage limit reached",
    "available balance",
    "insufficient_quota",
    "out of budget",
    "quota exceeded",
    "billing",
    "subscription_sharing_usage_limit_exceeded",
    "subscription_sharing_workplace_individual_usage_limit_exceeded",
    r#""code"\s*:\s*"?1308(?![0-9])"#,
    "reached (?:your monthly|today's) .*?(?:allowance|limit)",
    "Monthly Google AI Ultra allowance reached",
    "is not available on the Google AI Ultra plan",
];

/// Verbatim upstream `RETRYABLE_PROVIDER_ERROR_PATTERN` fragments.
const RETRYABLE_FRAGMENTS: &[&str] = &[
    "overloaded",
    "server_busy",
    "servers are currently busy",
    "currently experiencing high demand",
    "model is at capacity",
    "admission ceiling",
    "rate.?limit",
    "too many requests",
    "^throttling error:",
    "rate increased too quickly",
    r"(?<![a-z0-9])(?:429|500|502|503|504|520|524|525)(?![a-z0-9])",
    "service.?(?:is.?)?(?:temporarily.?)?unavailable",
    "provider.?(?:is.?)?temporarily.?unavailable",
    "server.?error",
    "internal.?error",
    "provider.?returned.?(?:an.?)?error",
    r#""type"\s*:\s*"api_error""#,
    "exceeded request buffer limit while retrying upstream",
    "unable to forward upstream",
    "upstream.?request.?failed",
    "upstream_stream_read_error",
    "stream was interrupted",
    "http/?2 stream failed",
    "upstream.?sse.?stream.?failed",
    "network.?error",
    "connection.?error",
    "connection.?refused",
    "connection.?lost",
    "connection.?closed",
    "other side closed",
    "fetch failed",
    r"request to \S+ failed, reason:",
    "getaddrinfo",
    r"(?<![a-z0-9_])(?:ECONNRESET|ECONNABORTED|ECONNREFUSED|ETIMEDOUT|EPIPE)(?![a-z0-9_])",
    "connection reset by peer",
    "ENOTFOUND",
    "EAI_AGAIN",
    "upstream.?connect",
    "reset before headers",
    "socket hang up",
    "socket connection was closed",
    "timed? out",
    "timeout",
    "terminated",
    "websocket.?closed",
    "websocket.?error",
    "websocket.?connection.?limit.?reached",
    "ended without",
    "stream ended before message_stop",
    "stream ended before a terminal response event",
    "http2 request did not get a response",
    "provider finish_reason: error",
    "provider stopped with: error",
    "provider stopped with: malformed_response",
    "returned an empty response",
    "stopped before completing the response",
    "stream disconnected before completion",
    "cut short after the reply had begun",
    "ended the response before it was complete",
    "connection to the provider was reset",
    "reported a failure while generating the response",
    "pending stream has been canceled",
    "retry delay",
    "you can retry your request",
    "try your request again",
    "please retry your request",
    "repeat the request later",
    "ResourceExhausted",
    "subscription_sharing_usage_unavailable",
    "subscription_sharing_user_unavailable",
];

/// The JS `\s` class as a Rust regex class: JS includes U+FEFF and
/// excludes U+0085, unlike the Rust Unicode `\s`.
const JS_SPACE_CLASS: &str = r"[\t\n\x0B\x0C\r \u{A0}\u{1680}\u{2000}-\u{200A}\u{2028}\u{2029}\u{202F}\u{205F}\u{3000}\u{FEFF}]";
/// The JS `\S` class (negation of [`JS_SPACE_CLASS`]).
const JS_NON_SPACE_CLASS: &str = r"[^\t\n\x0B\x0C\r \u{A0}\u{1680}\u{2000}-\u{200A}\u{2028}\u{2029}\u{202F}\u{205F}\u{3000}\u{FEFF}]";
/// A single JS `.` as a Rust class: JS excludes the line terminators
/// `\n\r\u{2028}\u{2029}` and matches one UTF-16 unit, so a whole astral
/// character is never one `.`; Rust strings carry no lone surrogates, so
/// excluding astral scalars reproduces the `.test()` semantics.
const JS_DOT_CLASS: &str = r"[^\n\r\u{2028}\u{2029}\u{10000}-\u{10FFFF}]";
/// Under an unbounded `*`/`+` repetition the UTF-16 unit count does not
/// matter for `.test()`: JS can spend two iterations on an astral scalar
/// and Rust one, reaching the same positions.
const JS_DOT_REPEATED_CLASS: &str = r"[^\n\r\u{2028}\u{2029}]";

/// Translate one upstream regex fragment into the exact Rust regex with
/// the same boolean `.test()` semantics under the JS non-unicode `i`
/// flag. Handles exactly the constructs the upstream fragments use:
/// ASCII letters (per-letter classes — the JS non-unicode `i` flag folds
/// no non-ASCII letters, unlike Rust's Unicode-aware `(?i)`), `.`, `\s`,
/// `\S`, the three look-arounds, operators and literals. Look-arounds
/// become consuming boundary classes, which is exact for the
/// exists-a-match question `.test()` asks. Anything else (e.g. a `[`
/// class or `{}` repetition in a future upstream edit) yields `None` so
/// the compile test flags it.
fn js_fragment_to_rust(fragment: &str) -> Option<String> {
    let mut out = String::new();
    let mut rest = fragment;
    'outer: while !rest.is_empty() {
        for (lookaround, replacement) in [
            ("(?<![a-z0-9])", "(?:^|[^a-zA-Z0-9])"),
            ("(?<![a-z0-9_])", "(?:^|[^a-zA-Z0-9_])"),
            ("(?![a-z0-9])", "(?:[^a-zA-Z0-9]|$)"),
            ("(?![a-z0-9_])", "(?:[^a-zA-Z0-9_]|$)"),
            ("(?![0-9])", "(?:[^0-9]|$)"),
        ] {
            if let Some(tail) = rest.strip_prefix(lookaround) {
                out.push_str(replacement);
                rest = tail;
                continue 'outer;
            }
        }
        let c = rest.chars().next()?;
        rest = &rest[c.len_utf8()..];
        match c {
            'a'..='z' | 'A'..='Z' => {
                out.push('[');
                out.push(c.to_ascii_lowercase());
                out.push(c.to_ascii_uppercase());
                out.push(']');
            }
            '.' if rest.starts_with('*') || rest.starts_with('+') => {
                out.push_str(JS_DOT_REPEATED_CLASS);
            }
            '.' => out.push_str(JS_DOT_CLASS),
            '\\' => {
                let escaped = rest.chars().next()?;
                rest = &rest[escaped.len_utf8()..];
                match escaped {
                    's' => out.push_str(JS_SPACE_CLASS),
                    'S' => out.push_str(JS_NON_SPACE_CLASS),
                    punctuation if punctuation.is_ascii_punctuation() => {
                        out.push('\\');
                        out.push(punctuation);
                    }
                    _ => return None,
                }
            }
            '(' | ')' | '?' | '*' | '+' | '|' => out.push(c),
            '^' => out.push('^'),
            '[' | ']' | '{' | '}' | '$' => return None,
            literal if literal.is_ascii() && !literal.is_ascii_control() => out.push(literal),
            _ => return None,
        }
    }
    Some(out)
}

/// Compile the upstream fragments: each must translate, then the joined
/// alternation compiles without `(?i)` — case-insensitivity is encoded
/// per letter by the translation.
pub(crate) fn compile_patterns(fragments: &[&str]) -> Option<regex::Regex> {
    let translated = fragments
        .iter()
        .map(|fragment| js_fragment_to_rust(fragment))
        .collect::<Option<Vec<_>>>()?;
    regex::Regex::new(&translated.join("|")).ok()
}

pub(crate) static NON_RETRYABLE: LazyLock<Option<regex::Regex>> =
    LazyLock::new(|| compile_patterns(NON_RETRYABLE_FRAGMENTS));

pub(crate) static RETRYABLE: LazyLock<Option<regex::Regex>> =
    LazyLock::new(|| compile_patterns(RETRYABLE_FRAGMENTS));

pub(crate) fn matches(pattern: &LazyLock<Option<regex::Regex>>, text: &str) -> bool {
    pattern.as_ref().is_some_and(|regex| regex.is_match(text))
}

/// `RetryPolicy`: bounded attempts with exponential backoff
/// (`baseDelayMs * 2^(attempt-1)`); `maxAgentDelayMs` caps each delay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct RetryPolicy {
    /// Whether retries are enabled.
    #[serde(default)]
    pub enabled: bool,
    /// Max retry attempts (0 = no retries). The initial call never counts.
    #[serde(default)]
    pub max_retries: u32,
    /// Base delay in ms; per-attempt delay is `baseDelayMs * 2^(attempt-1)`.
    #[serde(default)]
    pub base_delay_ms: f64,
    /// Optional cap for agent-level retry delays in ms.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_agent_delay_ms: Option<f64>,
}

/// `DEFAULT_MAX_AGENT_RETRY_DELAY_MS`: the default agent retry cap (60 s).
pub const DEFAULT_MAX_AGENT_RETRY_DELAY_MS: f64 = 60_000.0;

/// `retryDelayMs`: `min(baseDelayMs * 2^(attempt-1), maxAgentDelayMs ??
/// 60_000)`, saturating to `Number.MAX_SAFE_INTEGER` like upstream when the
/// product leaves the safe-integer range.
#[must_use]
pub fn retry_delay_ms(policy: &RetryPolicy, attempt: u32) -> f64 {
    let exponent = i32::try_from(attempt.saturating_sub(1)).unwrap_or(i32::MAX);
    let delay = policy.base_delay_ms * 2f64.powi(exponent);
    let is_safe_integer =
        delay.is_finite() && delay.fract() == 0.0 && delay.abs() <= 9_007_199_254_740_991.0;
    let safe_delay = if is_safe_integer {
        delay
    } else {
        9_007_199_254_740_991.0
    };
    safe_delay.min(
        policy
            .max_agent_delay_ms
            .unwrap_or(DEFAULT_MAX_AGENT_RETRY_DELAY_MS),
    )
}

/// `isRetryableAssistantError`: whether a failed assistant message looks
/// like a transient provider or transport error.
#[must_use]
pub fn is_retryable_assistant_error(message: &AssistantMessage) -> bool {
    if message.stop_reason != StopReason::Error {
        return false;
    }
    if let Some(classification) = message.error_classification {
        return classification.retryable;
    }
    message
        .error_message
        .as_deref()
        .is_some_and(retryable_error)
}

pub(crate) fn retryable_error(error_message: &str) -> bool {
    if matches(&NON_RETRYABLE, error_message) {
        return false;
    }
    matches(&RETRYABLE, error_message)
}

/// `RetryCallbacks`: emitted around each retry, mirroring upstream.
#[derive(Default)]
pub struct RetryCallbacks {
    /// `onRetryScheduled(attempt, maxAttempts, delayMs, errorMessage)` —
    /// before the backoff sleep of each retry attempt (1-indexed).
    pub on_retry_scheduled: Option<RetryScheduledCb>,
    /// `onRetryAttemptStart` — after the sleep, before the retried call.
    pub on_retry_attempt_start: Option<Box<dyn FnMut() + Send>>,
    /// `onRetryFinished(success, attempt, finalError?)` — once, at the end.
    pub on_retry_finished: Option<RetryFinishedCb>,
}

/// `onRetryScheduled` callback type.
pub type RetryScheduledCb = Box<dyn FnMut(u32, u32, f64, &str) + Send>;
/// `onRetryFinished` callback type.
pub type RetryFinishedCb = Box<dyn FnMut(bool, u32, Option<&str>) + Send>;

impl std::fmt::Debug for RetryCallbacks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RetryCallbacks")
            .field("on_retry_scheduled", &self.on_retry_scheduled.is_some())
            .field(
                "on_retry_attempt_start",
                &self.on_retry_attempt_start.is_some(),
            )
            .field("on_retry_finished", &self.on_retry_finished.is_some())
            .finish()
    }
}

/// `retryAssistantCall` (`utils/retry.ts`): one assistant-producing
/// call with bounded retry on transient errors.
///
/// Aborts are terminal and never retried; an abort during the backoff
/// sleep is normalized to an `aborted` [`AssistantMessage`] without
/// `errorMessage`. `token` stands in for `AbortSignal` (ovo uses
/// `CancellationToken`). When `policy` is `None` or
/// disabled the first response returns unchanged.
///
/// A failure before the response leaves the retry loop immediately, as an
/// exception leaving upstream's `produce` does: no retry callbacks are emitted
/// for it.
///
/// # Errors
/// Returns the producer's pre-response failure unchanged.
pub async fn retry_assistant_call<F, Fut, E>(
    mut produce: F,
    policy: Option<&RetryPolicy>,
    token: &tokio_util::sync::CancellationToken,
    callbacks: &mut RetryCallbacks,
) -> Result<AssistantMessage, E>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<AssistantMessage, E>>,
{
    let Some(policy) = policy.filter(|policy| policy.enabled) else {
        return produce().await;
    };
    let max_attempts = policy.max_retries;
    let mut attempt = 0u32;
    loop {
        let response = match produce().await {
            Ok(response) => response,
            Err(error) => return Err(error),
        };

        // Abort: terminal but not successful. Never retry an aborted message.
        if response.stop_reason == StopReason::Aborted {
            if attempt != 0
                && let Some(cb) = callbacks.on_retry_finished.as_deref_mut()
            {
                cb(false, attempt, None);
            }
            return Ok(response);
        }

        // Success: non-error, non-abort responses return as-is.
        if response.stop_reason != StopReason::Error {
            if attempt != 0
                && let Some(cb) = callbacks.on_retry_finished.as_deref_mut()
            {
                cb(true, attempt, None);
            }
            return Ok(response);
        }

        // Non-retryable, or budget exhausted: return the final error message.
        if attempt >= max_attempts || !is_retryable_assistant_error(&response) {
            if attempt != 0
                && let Some(cb) = callbacks.on_retry_finished.as_deref_mut()
            {
                cb(false, attempt, response.error_message.as_deref());
            }
            return Ok(response);
        }

        attempt += 1;
        let error_message = response.error_message.as_deref().unwrap_or("Unknown error");
        let delay_ms = retry_delay_ms(policy, attempt);
        if let Some(cb) = callbacks.on_retry_scheduled.as_deref_mut() {
            cb(attempt, max_attempts, delay_ms, error_message);
        }

        // The reported delay stays upstream-exact (it can be negative when
        // the unvalidated policy settings are); only the sleep duration is
        // clamped because `Duration::from_secs_f64` panics on negatives.
        let sleep_seconds = if delay_ms.is_finite() {
            (delay_ms / 1000.0).max(0.0)
        } else {
            0.0
        };

        // `abortableSleep`: the token races the timer; an abort is
        // normalized to an `aborted` AssistantMessage (no errorMessage).
        // Poll cancellation first and re-check after `select!` so a ready
        // backoff deadline can never start another attempt after cancellation.
        tokio::select! {
            biased;
            () = token.cancelled() => {}
            () = tokio::time::sleep(std::time::Duration::from_secs_f64(sleep_seconds)) => {}
        }
        if token.is_cancelled() {
            if let Some(cb) = callbacks.on_retry_finished.as_deref_mut() {
                cb(false, attempt, Some(error_message));
            }
            let mut aborted = response;
            aborted.stop_reason = StopReason::Aborted;
            aborted.error_message = None;
            return Ok(aborted);
        }
        if let Some(cb) = callbacks.on_retry_attempt_start.as_deref_mut() {
            cb();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};

    use tokio_util::sync::CancellationToken;

    use super::*;
    use crate::types::api::{Api, ProviderId};
    use crate::types::content::{AssistantContentBlock, StopReason, TextContent};
    use crate::types::usage::{Usage, UsageCost};

    fn msg(text: &str, stop_reason: StopReason, error_message: Option<&str>) -> AssistantMessage {
        AssistantMessage {
            content: if text.is_empty() {
                Vec::new()
            } else {
                vec![AssistantContentBlock::Text(TextContent {
                    text: text.to_owned(),
                    text_signature: None,
                })]
            },
            api: Api::ANTHROPIC_MESSAGES,
            provider: ProviderId::ANTHROPIC,
            model: String::from("m"),
            usage: Usage {
                input: 0,
                output: 0,
                cache_read: 0,
                cache_write: 0,
                total_tokens: 0,
                cost: UsageCost {
                    input: 0.0,
                    output: 0.0,
                    cache_read: 0.0,
                    cache_write: 0.0,
                    total: 0.0,
                    total_from_provider: None,
                },
                cache_write1h: None,
                reasoning: None,
                image_output: None,
            },
            stop_reason,
            timestamp: 0,
            provider_thinking_level: None,
            response_id: None,
            response_model: None,
            raw_stop_reason: None,
            error_classification: None,
            error_message: error_message.map(str::to_owned),
            diagnostics: None,
            deferred: None,
            end_turn: None,
            duration_ms: None,
            thinking_level: None,
        }
    }

    fn ok() -> AssistantMessage {
        msg("ok", StopReason::Stop, None)
    }

    fn err() -> AssistantMessage {
        msg("", StopReason::Error, Some("terminated"))
    }

    fn policy(enabled: bool) -> RetryPolicy {
        RetryPolicy {
            enabled,
            max_retries: 3,
            base_delay_ms: 0.0,
            max_agent_delay_ms: None,
        }
    }

    type Calls = Arc<AtomicU32>;
    type Finished = Arc<Mutex<Option<(bool, u32)>>>;
    type Produce = dyn FnMut() -> std::pin::Pin<
        Box<dyn Future<Output = Result<AssistantMessage, std::convert::Infallible>>>,
    >;

    fn counting_produce(calls: &Calls, outcome: fn(u32) -> AssistantMessage) -> Box<Produce> {
        let calls = Arc::clone(calls);
        Box::new(move || {
            let calls = Arc::clone(&calls);
            Box::pin(async move { Ok(outcome(calls.fetch_add(1, Ordering::Relaxed) + 1)) })
        })
    }

    fn err_then_ok(n: u32) -> AssistantMessage {
        if n < 3 {
            err()
        } else {
            msg("recovered", StopReason::Stop, None)
        }
    }

    fn err_then_aborted(n: u32) -> AssistantMessage {
        if n == 1 {
            err()
        } else {
            msg("", StopReason::Aborted, None)
        }
    }

    fn err_until_five(n: u32) -> AssistantMessage {
        if n < 5 { err() } else { ok() }
    }

    fn event_produce(calls: &Calls, events: &Arc<Mutex<Vec<String>>>) -> Box<Produce> {
        let calls = Arc::clone(calls);
        let events = Arc::clone(events);
        Box::new(move || {
            let calls = Arc::clone(&calls);
            let events = Arc::clone(&events);
            Box::pin(async move {
                let n = calls.fetch_add(1, Ordering::Relaxed);
                events
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(format!("produce:{n}"));
                Ok(err_then_ok(n + 1))
            })
        })
    }

    fn finished_cb() -> (Finished, RetryFinishedCb) {
        let finished: Finished = Arc::new(Mutex::new(None));
        let shared = Arc::clone(&finished);
        (
            finished,
            Box::new(move |success, attempt, _| {
                *shared
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((success, attempt));
            }),
        )
    }

    #[test]
    fn every_pattern_compiles() {
        assert!(
            NON_RETRYABLE.is_some(),
            "non-retryable patterns must compile"
        );
        assert!(RETRYABLE.is_some(), "retryable patterns must compile");
    }

    #[test]
    fn every_fragment_translates() {
        for fragment in NON_RETRYABLE_FRAGMENTS.iter().chain(RETRYABLE_FRAGMENTS) {
            assert!(
                js_fragment_to_rust(fragment).is_some(),
                "fragment does not translate: {fragment}"
            );
        }
    }

    #[test]
    fn translation_boundaries() {
        let retryable = |text: &str| !matches(&NON_RETRYABLE, text) && matches(&RETRYABLE, text);
        assert!(!retryable("status 429x"), "a letter must end the code");
        assert!(!retryable("HTTP 500ms"));
        assert!(retryable("HTTP 500 error"));
        assert!(!retryable("\u{17f}ocket hang up"));
        assert!(!retryable("rate\rlimit"));
        assert!(retryable("rate limit"));
        assert!(!retryable("rate\u{1f600}limit"));
        assert!(
            !retryable("so\u{212a}et hang up"),
            "JS does not fold U+212A"
        );
        assert!(retryable("cut short after the reply had begun"));
        assert!(matches(&NON_RETRYABLE, "429 {\"code\":\u{feff}1308}"));
        assert!(!matches(&NON_RETRYABLE, "{\"code\":\"13080\"}"));
    }

    /// Upstream "returns a successful response immediately without retrying".
    #[tokio::test(start_paused = true)]
    async fn success_immediately() {
        let calls: Calls = Arc::new(AtomicU32::new(0));
        let res = retry_assistant_call(
            counting_produce(&calls, |_| ok()),
            Some(&policy(true)),
            &CancellationToken::new(),
            &mut RetryCallbacks::default(),
        )
        .await
        .expect("infallible produce");
        assert_eq!(res.content.len(), 1);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    /// Upstream "does not retry an aborted message".
    #[tokio::test(start_paused = true)]
    async fn aborted_never_retried() {
        let calls: Calls = Arc::new(AtomicU32::new(0));
        let scheduled = Arc::new(AtomicU32::new(0));
        let scheduled_ref = Arc::clone(&scheduled);
        let mut callbacks = RetryCallbacks {
            on_retry_scheduled: Some(Box::new(move |_, _, _, _| {
                scheduled_ref.fetch_add(1, Ordering::Relaxed);
            })),
            ..RetryCallbacks::default()
        };
        let res = retry_assistant_call(
            counting_produce(&calls, |_| msg("", StopReason::Aborted, None)),
            Some(&policy(true)),
            &CancellationToken::new(),
            &mut callbacks,
        )
        .await
        .expect("infallible produce");
        assert_eq!(res.stop_reason, StopReason::Aborted);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(scheduled.load(Ordering::Relaxed), 0);
    }

    /// Upstream "does not retry a non-retryable error (quota/billing)".
    #[tokio::test(start_paused = true)]
    async fn non_retryable_error() {
        let calls: Calls = Arc::new(AtomicU32::new(0));
        let res = retry_assistant_call(
            counting_produce(&calls, |_| {
                msg("", StopReason::Error, Some("insufficient_quota"))
            }),
            Some(&policy(true)),
            &CancellationToken::new(),
            &mut RetryCallbacks::default(),
        )
        .await
        .expect("infallible produce");
        assert_eq!(res.stop_reason, StopReason::Error);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    /// Upstream "retries a transient error up to maxRetries then returns the final error".
    #[tokio::test(start_paused = true)]
    async fn exhausts_max_retries() {
        let calls: Calls = Arc::new(AtomicU32::new(0));
        let scheduled = Arc::new(AtomicU32::new(0));
        let scheduled_ref = Arc::clone(&scheduled);
        let (finished, on_finished) = finished_cb();
        let mut callbacks = RetryCallbacks {
            on_retry_scheduled: Some(Box::new(move |_, _, _, _| {
                scheduled_ref.fetch_add(1, Ordering::Relaxed);
            })),
            on_retry_finished: Some(on_finished),
            ..RetryCallbacks::default()
        };
        let res = retry_assistant_call(
            counting_produce(&calls, |_| err()),
            Some(&policy(true)),
            &CancellationToken::new(),
            &mut callbacks,
        )
        .await
        .expect("infallible produce");
        assert_eq!(res.stop_reason, StopReason::Error);
        assert_eq!(calls.load(Ordering::Relaxed), 4); // 1 initial + 3 retries
        assert_eq!(scheduled.load(Ordering::Relaxed), 3);
        assert_eq!(
            *finished
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            Some((false, 3))
        );
    }

    /// Upstream "reports capped retry delays" (regression #8826).
    #[tokio::test(start_paused = true)]
    async fn capped_delays() {
        let delays: Arc<Mutex<Vec<f64>>> = Arc::new(Mutex::new(Vec::new()));
        let calls: Calls = Arc::new(AtomicU32::new(0));
        let delays_ref = Arc::clone(&delays);
        let mut callbacks = RetryCallbacks {
            on_retry_scheduled: Some(Box::new(move |_, _, delay, _| {
                delays_ref
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(delay);
            })),
            ..RetryCallbacks::default()
        };
        let policy = RetryPolicy {
            enabled: true,
            max_retries: 4,
            base_delay_ms: 10.0,
            max_agent_delay_ms: Some(15.0),
        };
        retry_assistant_call(
            counting_produce(&calls, err_until_five),
            Some(&policy),
            &CancellationToken::new(),
            &mut callbacks,
        )
        .await;
        assert_eq!(
            *delays
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            vec![10.0, 15.0, 15.0, 15.0]
        );
    }

    /// A negative base delay or cap (reachable from the unvalidated
    /// `retry.baseDelayMs` setting) must not reach `Duration::from_secs_f64`:
    /// the sleep clamps to zero while the exact upstream `retryDelayMs`
    /// value still reaches the callbacks.
    #[tokio::test(start_paused = true)]
    async fn negative_delay_does_not_panic() {
        let delays: Arc<Mutex<Vec<f64>>> = Arc::new(Mutex::new(Vec::new()));
        let calls: Calls = Arc::new(AtomicU32::new(0));
        let delays_ref = Arc::clone(&delays);
        let mut callbacks = RetryCallbacks {
            on_retry_scheduled: Some(Box::new(move |_, _, delay, _| {
                delays_ref
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(delay);
            })),
            ..RetryCallbacks::default()
        };
        let policy = RetryPolicy {
            enabled: true,
            max_retries: 2,
            base_delay_ms: -500.0,
            max_agent_delay_ms: None,
        };
        retry_assistant_call(
            counting_produce(&calls, err_until_five),
            Some(&policy),
            &CancellationToken::new(),
            &mut callbacks,
        )
        .await;
        // The callbacks see the exact computed delay, negatives included.
        assert_eq!(
            *delays
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            vec![-500.0, -1000.0]
        );
        assert_eq!(calls.load(Ordering::Relaxed), 3);

        let negative_cap = RetryPolicy {
            enabled: true,
            max_retries: 2,
            base_delay_ms: 100.0,
            max_agent_delay_ms: Some(-1.0),
        };
        let cap_calls: Calls = Arc::new(AtomicU32::new(0));
        retry_assistant_call(
            counting_produce(&cap_calls, err_until_five),
            Some(&negative_cap),
            &CancellationToken::new(),
            &mut callbacks,
        )
        .await;
        assert_eq!(cap_calls.load(Ordering::Relaxed), 3);
        assert_eq!(
            *delays
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            vec![-500.0, -1000.0, -1.0, -1.0]
        );
    }

    /// Upstream "stops retrying once a call succeeds".
    #[tokio::test(start_paused = true)]
    async fn stops_on_success() {
        let calls: Calls = Arc::new(AtomicU32::new(0));
        let (finished, on_finished) = finished_cb();
        let mut callbacks = RetryCallbacks {
            on_retry_finished: Some(on_finished),
            ..RetryCallbacks::default()
        };
        let res = retry_assistant_call(
            counting_produce(&calls, err_then_ok),
            Some(&policy(true)),
            &CancellationToken::new(),
            &mut callbacks,
        )
        .await
        .expect("infallible produce");
        assert_eq!(res.content.len(), 1);
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        assert_eq!(
            *finished
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            Some((true, 2))
        );
    }

    /// Upstream "reports an aborted retried call as unsuccessful".
    #[tokio::test(start_paused = true)]
    async fn aborted_retried_call() {
        let calls: Calls = Arc::new(AtomicU32::new(0));
        let (finished, on_finished) = finished_cb();
        let mut callbacks = RetryCallbacks {
            on_retry_finished: Some(on_finished),
            ..RetryCallbacks::default()
        };
        let res = retry_assistant_call(
            counting_produce(&calls, err_then_aborted),
            Some(&policy(true)),
            &CancellationToken::new(),
            &mut callbacks,
        )
        .await
        .expect("infallible produce");
        assert_eq!(res.stop_reason, StopReason::Aborted);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(
            *finished
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            Some((false, 1))
        );
    }

    /// Upstream "does not retry when policy is disabled".
    #[tokio::test(start_paused = true)]
    async fn disabled_policy() {
        let calls: Calls = Arc::new(AtomicU32::new(0));
        let res = retry_assistant_call(
            counting_produce(&calls, |_| err()),
            Some(&policy(false)),
            &CancellationToken::new(),
            &mut RetryCallbacks::default(),
        )
        .await
        .expect("infallible produce");
        assert_eq!(res.stop_reason, StopReason::Error);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    /// Upstream "emits onRetryAttemptStart after backoff before each retried call".
    #[tokio::test(start_paused = true)]
    async fn attempt_start_order() {
        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let calls: Calls = Arc::new(AtomicU32::new(0));
        let produce = event_produce(&calls, &events);
        let events_sched = Arc::clone(&events);
        let events_start = Arc::clone(&events);
        let mut callbacks = RetryCallbacks {
            on_retry_scheduled: Some(Box::new(move |attempt, _, _, _| {
                events_sched
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(format!("retry:{attempt}"));
            })),
            on_retry_attempt_start: Some(Box::new(move || {
                events_start
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push("attempt-start".to_owned());
            })),
            ..RetryCallbacks::default()
        };
        retry_assistant_call(
            produce,
            Some(&policy(true)),
            &CancellationToken::new(),
            &mut callbacks,
        )
        .await;
        assert_eq!(
            *events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            vec![
                "produce:0",
                "retry:1",
                "attempt-start",
                "produce:1",
                "retry:2",
                "attempt-start",
                "produce:2"
            ]
        );
    }

    /// Aborts during the backoff sleep normalize to an `aborted`
    /// [`AssistantMessage`] without `errorMessage` (upstream path).
    #[tokio::test(start_paused = true)]
    async fn abort_during_sleep() {
        let token = CancellationToken::new();
        let (finished, on_finished) = finished_cb();
        let token_ref = token.clone();
        let mut callbacks = RetryCallbacks {
            on_retry_finished: Some(on_finished),
            on_retry_scheduled: Some(Box::new(move |_, _, _, _| {
                token_ref.cancel();
            })),
            ..RetryCallbacks::default()
        };
        let calls: Calls = Arc::new(AtomicU32::new(0));
        // A nonzero delay keeps `sleep` pending so the cancelled branch
        // wins `select!` deterministically (a 0 ms sleep would already be
        // ready and make the branch choice random).
        let policy = RetryPolicy {
            enabled: true,
            max_retries: 3,
            base_delay_ms: 1_000.0,
            max_agent_delay_ms: None,
        };
        let res = retry_assistant_call(
            counting_produce(&calls, |_| err()),
            Some(&policy),
            &token,
            &mut callbacks,
        )
        .await
        .expect("infallible produce");
        assert_eq!(res.stop_reason, StopReason::Aborted);
        assert!(res.error_message.is_none());
        assert_eq!(
            *finished
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            Some((false, 1))
        );
    }

    async fn assert_abort_wins_on_ready_deadline(zero_delay: bool, iteration: usize) {
        let token = CancellationToken::new();
        let (finished, on_finished) = finished_cb();
        let attempt_starts = Arc::new(AtomicU32::new(0));
        let starts_ref = Arc::clone(&attempt_starts);
        let token_ref = token.clone();
        let on_retry_scheduled: Option<RetryScheduledCb> = if zero_delay {
            Some(Box::new(move |_, _, _, _| {
                token_ref.cancel();
            }))
        } else {
            None
        };
        let mut callbacks = RetryCallbacks {
            on_retry_finished: Some(on_finished),
            on_retry_attempt_start: Some(Box::new(move || {
                starts_ref.fetch_add(1, Ordering::Relaxed);
            })),
            on_retry_scheduled,
        };
        let calls: Calls = Arc::new(AtomicU32::new(0));
        let calls_ref = Arc::clone(&calls);
        let produce = move || {
            let count = Arc::clone(&calls_ref);
            async move {
                count.fetch_add(1, Ordering::Relaxed);
                Ok::<_, std::convert::Infallible>(err())
            }
        };
        let policy = RetryPolicy {
            enabled: true,
            max_retries: 3,
            base_delay_ms: if zero_delay { 0.0 } else { 2_000.0 },
            max_agent_delay_ms: None,
        };
        let res = if zero_delay {
            retry_assistant_call(produce, Some(&policy), &token, &mut callbacks)
                .await
                .expect("infallible produce")
        } else {
            let fut = retry_assistant_call(produce, Some(&policy), &token, &mut callbacks);
            tokio::pin!(fut);
            let is_pending = {
                let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
                fut.as_mut().poll(&mut cx).is_pending()
            };
            assert!(
                is_pending,
                "iteration {iteration}: expected backoff sleep to be pending"
            );
            token.cancel();
            tokio::time::advance(std::time::Duration::from_millis(2_500)).await;
            fut.await.expect("infallible produce")
        };
        assert_eq!(
            res.stop_reason,
            StopReason::Aborted,
            "zero_delay={zero_delay}, iteration={iteration}"
        );
        assert!(
            res.error_message.is_none(),
            "zero_delay={zero_delay}, iteration={iteration}"
        );
        assert_eq!(
            calls.load(Ordering::Relaxed),
            1,
            "zero_delay={zero_delay}, iteration={iteration}: retry call ran after cancel"
        );
        assert_eq!(
            attempt_starts.load(Ordering::Relaxed),
            0,
            "zero_delay={zero_delay}, iteration={iteration}: attempt start fired after cancel"
        );
        assert_eq!(
            *finished
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            Some((false, 1)),
            "zero_delay={zero_delay}, iteration={iteration}: finished callback missing"
        );
    }

    /// Both sleep and cancellation can be ready together (either on a 0 ms
    /// delay or when a paused worker resumes after the backoff deadline).
    /// Cancellation must always win: zero retry calls, no `AttemptStart`,
    /// and `on_retry_finished(false, 1)` emitted.
    #[tokio::test(start_paused = true)]
    async fn abort_wins_when_backoff_deadline_also_ready() {
        for (zero_delay, iteration) in [true, false]
            .into_iter()
            .flat_map(|zero_delay| (0..32).map(move |iteration| (zero_delay, iteration)))
        {
            assert_abort_wins_on_ready_deadline(zero_delay, iteration).await;
        }
    }
}
