//! `provider-retry.ts` and the Stainless SDK retry policies the
//! providers wrap (`@anthropic-ai/sdk`, `openai`). Pure decisions —
//! `sleep` and the request loop live with the transport.

use crate::http::headers::HeaderRecord;

/// `DEFAULT_MAX_RETRY_DELAY_MS`: upstream's server-delay cap.
pub const DEFAULT_MAX_RETRY_DELAY_MS: f64 = 60_000.0;

/// `RetryDecision`: what the retry policy does with a failed request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RetryDecision {
    /// Retry after `delay_ms`.
    Retry {
        /// Milliseconds to wait before the next attempt.
        delay_ms: f64,
    },
    /// Give up — the error is not retryable or the budget ran out.
    GiveUp,
    /// `validateServerRetryDelayMs` overflow: the server asked for a
    /// delay above `maxRetryDelayMs` — upstream throws so a higher layer
    /// fails over instead of sleeping.
    FailOverCap {
        /// The delay the server requested.
        requested_ms: f64,
        /// The configured limit it exceeded.
        max_ms: f64,
    },
}

/// `isRetryableProviderError` / the SDKs' `shouldRetry`.
///
/// `x-should-retry` header wins, then 408/409/429/5xx; an absent
/// status (connection failure) is retryable for pi's wrapper — the
/// SDK `shouldRetry` only runs on responses, so `None` maps to the pi
/// path.
#[must_use]
pub fn is_retryable_status(status: Option<u32>, headers: &HeaderRecord) -> bool {
    match headers.get("x-should-retry") {
        Some("true") => return true,
        Some("false") => return false,
        _ => {}
    }
    match status {
        None | Some(408 | 409 | 429) => true,
        Some(s) => s >= 500,
    }
}

/// `retry-after-ms`, `retry-after` (seconds or HTTP-date) and the
/// exponential default — shared header parsing across all three
/// policies. `now_ms` stands in for `Date.now()`.
fn server_delay_ms(headers: &HeaderRecord, now_ms: f64) -> Option<f64> {
    if let Some(v) = headers.get("retry-after-ms")
        && let Ok(n) = v.parse::<f64>()
        && n.is_finite()
    {
        return Some(n);
    }
    if let Some(v) = headers.get("retry-after") {
        if let Ok(n) = v.parse::<f64>() {
            return Some(n * 1000.0);
        }
        let parsed = js_date_ms(v);
        if let Some(date) = parsed {
            return Some(date - now_ms);
        }
    }
    None
}

/// Codex's `getRetryAfterDelayMs`: unlike pi's shared provider retry,
/// numeric headers use `Number`, an empty `retry-after-ms` is still a value,
/// and negative server delays clamp to zero before validation.
#[cfg(feature = "http")]
pub(crate) fn codex_retry_after_delay_ms(
    retry_after_ms: Option<&str>,
    retry_after: Option<&str>,
    now_ms: f64,
) -> Option<f64> {
    if let Some(value) = retry_after_ms {
        let millis = crate::text::js_number_from_str(value);
        if millis.is_finite() {
            return Some(millis.max(0.0));
        }
    }
    let value = retry_after.filter(|value| !value.is_empty())?;
    let seconds = crate::text::js_number_from_str(value);
    if seconds.is_finite() {
        return Some((seconds * 1000.0).max(0.0));
    }
    js_date_ms(value).map(|date| (date - now_ms).max(0.0))
}

/// `Date.parse` for the date forms a retry header can carry: RFC 1123
/// `day, DD mon YYYY HH:MM:SS GMT` and ISO calendar date-times. Years are
/// bounded to their written widths before calendar arithmetic, so malformed
/// large years are invalid instead of overflowing.
fn js_date_ms(text: &str) -> Option<f64> {
    httpdate_ms(text)
        .or_else(|| crate::text::js_iso_date_parse(text).map(|milliseconds| milliseconds as f64))
}

/// RFC 1123 `day, DD mon YYYY HH:MM:SS GMT`.
fn httpdate_ms(text: &str) -> Option<f64> {
    let after_comma = text.trim().split_once(',')?.1.trim();
    let mut parts = after_comma.split_whitespace();
    let day = parse_bounded_digits(parts.next()?.as_bytes(), 2)?;
    let month_name = parts.next()?;
    let month = i64::try_from(
        [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ]
        .iter()
        .position(|month| *month == month_name)?,
    )
    .ok()?
        + 1;
    let year = parse_bounded_digits(parts.next()?.as_bytes(), 4)?;
    let hms = parts.next()?.as_bytes();
    if parts.next() != Some("GMT")
        || parts.next().is_some()
        || hms.len() != 8
        || hms.get(2) != Some(&b':')
        || hms.get(5) != Some(&b':')
    {
        return None;
    }
    let hour = parse_bounded_digits(hms.get(0..2)?, 2)?;
    let minute = parse_bounded_digits(hms.get(3..5)?, 2)?;
    let second = parse_bounded_digits(hms.get(6..8)?, 2)?;
    if !(1..=31).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=59).contains(&second)
    {
        return None;
    }
    let days = crate::text::js_days_from_civil(year, month, 1) + (day - 1);
    let time = days
        .checked_mul(86_400_000)?
        .checked_add(hour * 3_600_000 + minute * 60_000 + second * 1_000)?;
    if time.abs() > 8_640_000_000_000_000 {
        return None;
    }
    Some(time as f64)
}

/// Parse exactly `width` ASCII digits. The width bound is what makes the
/// later calendar arithmetic overflow-free for every accepted input.
fn parse_bounded_digits(digits: &[u8], width: usize) -> Option<i64> {
    if digits.len() != width || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    digits.iter().try_fold(0i64, |value, digit| {
        value.checked_mul(10)?.checked_add(i64::from(digit - b'0'))
    })
}

/// Exponential backoff with jitter:
/// `min(0.5 * 2^retry_index, 8) * (1 - rand * 0.25)` seconds → ms.
/// `rand` injects `Math.random`.
#[expect(
    clippy::suboptimal_flops,
    reason = "upstream computes `1 - Math.random() * 0.25` in this exact order"
)]
fn default_backoff_ms(retry_index: u32, rand: &dyn Fn() -> f64) -> f64 {
    let seconds = (0.5 * 2f64.powi(retry_index.cast_signed())).min(8.0);
    seconds * (1.0 - rand() * 0.25) * 1000.0
}

/// `getRetryDelayMs` of pi's `provider-retry.ts`.
///
/// Server delay wins (any finite value, capped by
/// `validateServerRetryDelayMs` — `maxRetryDelayMs` default `60_000`,
/// 0 disables); else exponential. `retry_index` is
/// `maxRetries - retriesRemaining`.
#[expect(
    clippy::too_many_arguments,
    reason = "the decision carries the full upstream option set"
)]
#[must_use]
pub fn provider_retry_decision(
    status: Option<u32>,
    headers: &HeaderRecord,
    retry_index: u32,
    retries_remaining: u32,
    no_retry_statuses: &[u32],
    max_retry_delay_ms: Option<f64>,
    now_ms: f64,
    rand: &dyn Fn() -> f64,
) -> RetryDecision {
    if retries_remaining == 0 || !is_retryable_status(status, headers) {
        return RetryDecision::GiveUp;
    }
    if status.is_some_and(|s| no_retry_statuses.contains(&s)) {
        return RetryDecision::GiveUp;
    }
    if let Some(delay) = server_delay_ms(headers, now_ms) {
        let cap = max_retry_delay_ms.unwrap_or(DEFAULT_MAX_RETRY_DELAY_MS);
        if cap > 0.0 && delay > cap {
            return RetryDecision::FailOverCap {
                requested_ms: delay,
                max_ms: cap,
            };
        }
        return RetryDecision::Retry { delay_ms: delay };
    }
    RetryDecision::Retry {
        delay_ms: default_backoff_ms(retry_index, rand),
    }
}

/// Anthropic SDK `retryRequest`: server delay accepted only when
/// `> 0 && <= 2^31-1`, else the exponential default.
#[must_use]
pub fn anthropic_retry_decision(
    status: Option<u32>,
    headers: &HeaderRecord,
    retries_remaining: u32,
    max_retries: u32,
    now_ms: f64,
    rand: &dyn Fn() -> f64,
) -> RetryDecision {
    if retries_remaining == 0 || status.is_none() || !is_retryable_status(status, headers) {
        return RetryDecision::GiveUp;
    }
    if let Some(delay) = server_delay_ms(headers, now_ms)
        && delay > 0.0
        && delay <= (1u64 << 31) as f64 - 1.0
    {
        return RetryDecision::Retry { delay_ms: delay };
    }
    RetryDecision::Retry {
        delay_ms: default_backoff_ms(max_retries - retries_remaining, rand),
    }
}

/// `OpenAI` SDK `retryRequest`: server delay accepted only when finite,
/// `>= 0` and `<= 60_000`, else the exponential default.
#[must_use]
pub fn openai_retry_decision(
    status: Option<u32>,
    headers: &HeaderRecord,
    retries_remaining: u32,
    max_retries: u32,
    now_ms: f64,
    rand: &dyn Fn() -> f64,
) -> RetryDecision {
    if retries_remaining == 0 || status.is_none() || !is_retryable_status(status, headers) {
        return RetryDecision::GiveUp;
    }
    if let Some(delay) = server_delay_ms(headers, now_ms)
        && delay.is_finite()
        && (0.0..=60_000.0).contains(&delay)
    {
        return RetryDecision::Retry { delay_ms: delay };
    }
    RetryDecision::Retry {
        delay_ms: default_backoff_ms(max_retries - retries_remaining, rand),
    }
}

/// The plain error `validateServerRetryDelayMs` throws when a server delay
/// exceeds the cap. `provider_error_message` is the underlying SDK error's
/// own `message`; it is not provider-formatted again.
#[must_use]
pub fn retry_delay_cap_message(
    requested_ms: f64,
    max_ms: f64,
    provider_error_message: &str,
) -> String {
    let requested = crate::text::js_number_to_string((requested_ms / 1000.0).ceil());
    let maximum = crate::text::js_number_to_string((max_ms / 1000.0).ceil());
    format!("Server requested {requested}s retry delay (max: {maximum}s). {provider_error_message}")
}

/// Uniform `[0, 1)` jitter source for retry backoff (`Math.random` in
/// upstream); not cryptographic.
#[must_use]
pub fn jitter() -> f64 {
    use std::hash::{BuildHasher, RandomState};
    let bits = RandomState::new().hash_one(std::time::Instant::now());
    // The top 53 bits make an exactly representable fraction.
    #[expect(
        clippy::cast_precision_loss,
        reason = "53-bit integer fits f64 exactly"
    )]
    let fraction = (bits >> 11) as f64 / (1u64 << 53) as f64;
    fraction
}
