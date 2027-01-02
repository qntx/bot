// Ported from earendil-works/pi packages/ai/src/utils/provider-retry.ts (MIT).
//! `provider-retry.ts` and the Stainless SDK retry policies the
//! providers wrap (`@anthropic-ai/sdk`, `openai`). Pure decisions —
//! `sleep` and the request loop live with the transport.

#[cfg(feature = "http")]
mod deadline;

use crate::http::headers::HeaderRecord;
use crate::text::parse_date_digits;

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
        if let Some(date) = httpdate_ms(v, str::eq) {
            return Some(date - now_ms);
        }
    }
    None
}

/// Longest leading ECMAScript `StrDecimalLiteral` prefix after JS
/// whitespace trimming, matching `Number.parseFloat`.
#[cfg(feature = "http")]
fn parse_float_prefix(value: &str) -> Option<&str> {
    let trimmed = crate::text::js_trim_start(value);
    let bytes = trimmed.as_bytes();
    let mut pos = usize::from(matches!(bytes.first(), Some(b'+' | b'-')));
    if bytes.get(pos..)?.starts_with(b"Infinity") {
        return trimmed.get(..pos + "Infinity".len());
    }
    let digits_start = pos;
    while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
        pos += 1;
    }
    let has_int_digits = pos > digits_start;
    let has_frac_digits = if bytes.get(pos) == Some(&b'.') {
        pos += 1;
        let frac_start = pos;
        while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
        pos > frac_start
    } else {
        false
    };
    if !has_int_digits && !has_frac_digits {
        return None;
    }
    let before_exp = pos;
    if matches!(bytes.get(pos), Some(b'e' | b'E')) {
        pos += 1;
        if matches!(bytes.get(pos), Some(b'+' | b'-')) {
            pos += 1;
        }
        let exp_start = pos;
        while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
        if pos == exp_start {
            pos = before_exp;
        }
    }
    trimmed.get(..pos)
}

/// Parse Fetch-joined `retry-after-ms` and `retry-after` headers with
/// ECMAScript `Number.parseFloat` and V8's legacy `Date.parse` fallback.
/// Only `NaN` falls through to `Date.parse`; infinity and overflow yield `None`.
#[cfg(feature = "http")]
pub(crate) fn fetch_server_delay_ms(headers: &HeaderRecord, now_ms: f64) -> Option<f64> {
    let parse_float = |value: &str| parse_float_prefix(value).map(crate::text::js_number_from_str);
    if let Some(ms) = headers
        .get("retry-after-ms")
        .and_then(parse_float)
        .filter(|ms| ms.is_finite())
    {
        return Some(ms);
    }
    let value = headers.get("retry-after")?;
    let delay = match parse_float(value) {
        Some(seconds) => seconds * 1000.0,
        None => deadline::parse(value)? as f64 - now_ms,
    };
    delay.is_finite().then_some(delay)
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
    httpdate_ms(value, str::eq_ignore_ascii_case)
        .or_else(|| crate::text::js_iso_date_parse(value).map(|milliseconds| milliseconds as f64))
        .map(|date| (date - now_ms).max(0.0))
}

/// Parse an RFC 1123 HTTP-date (`day, DD mon YYYY HH:MM:SS GMT`) to epoch ms.
#[cfg(feature = "http")]
pub(crate) fn parse_http_date_ms(header: &str) -> Option<i64> {
    httpdate_ms_with(header, str::eq_ignore_ascii_case)
}

/// RFC 1123 `day, DD mon YYYY HH:MM:SS GMT`.
fn httpdate_ms(header: &str, month_matches: fn(&str, &str) -> bool) -> Option<f64> {
    httpdate_ms_with(header, month_matches).map(|ms| ms as f64)
}

fn httpdate_ms_with(header: &str, month_matches: fn(&str, &str) -> bool) -> Option<i64> {
    let after_comma = header.split_once(',')?.1;
    let mut parts = after_comma.split_whitespace();
    let field = |text: &str, width: std::ops::RangeInclusive<usize>| {
        (width.contains(&text.len()) && text.as_bytes().iter().all(u8::is_ascii_digit))
            .then(|| parse_date_digits(text.as_bytes()))
    };
    let day = field(parts.next()?, 1..=2)?;
    let month_name = parts.next()?;
    let month = i64::try_from(
        [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ]
        .iter()
        .position(|month| month_matches(month, month_name))?,
    )
    .ok()?
        + 1;
    let year = field(parts.next()?, 4..=4)?;
    let mut clock = parts.next()?.split(':');
    let hour = field(clock.next()?, 2..=2)?;
    let minute = field(clock.next()?, 2..=2)?;
    let second = field(clock.next()?, 2..=2)?;
    if clock.next().is_some()
        || !parts.next()?.eq_ignore_ascii_case("GMT")
        || parts.next().is_some()
        || !(1..=31).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=59).contains(&second)
    {
        return None;
    }
    let days = crate::text::js_days_from_civil(year, month, day);
    Some(days * 86_400_000 + hour * 3_600_000 + minute * 60_000 + second * 1_000)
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
    if status.is_some_and(|s| no_retry_statuses.contains(&s)) {
        return RetryDecision::GiveUp;
    }
    provider_retry_with_delay(
        status,
        headers,
        retry_index,
        retries_remaining,
        max_retry_delay_ms,
        || server_delay_ms(headers, now_ms),
        rand,
    )
}

/// Fetch and SDK callers decode different header grammars. Apply eligibility,
/// cap and jitter once, without round-tripping a delay through synthetic headers.
pub(crate) fn provider_retry_with_delay(
    status: Option<u32>,
    headers: &HeaderRecord,
    retry_index: u32,
    retries_remaining: u32,
    max_retry_delay_ms: Option<f64>,
    server_delay: impl FnOnce() -> Option<f64>,
    rand: &dyn Fn() -> f64,
) -> RetryDecision {
    if retries_remaining == 0 || !is_retryable_status(status, headers) {
        return RetryDecision::GiveUp;
    }
    if let Some(delay) = server_delay() {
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

#[cfg(test)]
#[cfg(feature = "http")]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn headers_of(pairs: &[(&str, &str)]) -> HeaderRecord {
        HeaderRecord::from_pairs(pairs.iter().copied())
    }

    #[test]
    fn fetch_server_delay_ms_matches_parse_float_and_date_fallback() {
        assert_eq!(
            fetch_server_delay_ms(&headers_of(&[("retry-after", "120, 120")]), 0.0),
            Some(120_000.0)
        );
        assert_eq!(
            fetch_server_delay_ms(&headers_of(&[("retry-after", "5, 5")]), 0.0),
            Some(5_000.0)
        );
        assert_eq!(
            fetch_server_delay_ms(&headers_of(&[("retry-after", "5, 120")]), 0.0),
            Some(5_000.0)
        );
        assert_eq!(
            fetch_server_delay_ms(&headers_of(&[("retry-after", "120, 5")]), 0.0),
            Some(120_000.0)
        );
        assert_eq!(
            fetch_server_delay_ms(&headers_of(&[("retry-after-ms", "120000, 120000")]), 0.0),
            Some(120_000.0)
        );
        assert_eq!(
            fetch_server_delay_ms(&headers_of(&[("retry-after-ms", "1, 120000")]), 0.0),
            Some(1.0)
        );
        assert_eq!(
            fetch_server_delay_ms(&headers_of(&[("retry-after-ms", "Infinity, 120000")]), 0.0),
            None
        );
        assert_eq!(
            fetch_server_delay_ms(
                &headers_of(&[("retry-after-ms", "Infinity"), ("retry-after", "120")]),
                0.0
            ),
            Some(120_000.0)
        );
        for non_finite in [
            "Infinity",
            "+Infinity",
            "-Infinity",
            "inf",
            "INF",
            "1e308",
            "1e400",
        ] {
            assert_eq!(
                fetch_server_delay_ms(&headers_of(&[("retry-after", non_finite)]), 0.0),
                None,
                "non-finite retry-after: {non_finite}"
            );
        }
        assert_eq!(
            fetch_server_delay_ms(&headers_of(&[("retry-after", "12e")]), 0.0),
            Some(12_000.0)
        );
        assert_eq!(
            fetch_server_delay_ms(&headers_of(&[("retry-after", "12e+foo")]), 0.0),
            Some(12_000.0)
        );
        assert_eq!(
            fetch_server_delay_ms(&headers_of(&[("retry-after", "0x10")]), 0.0),
            Some(0.0)
        );
        assert_eq!(
            fetch_server_delay_ms(&headers_of(&[("retry-after", ".5")]), 0.0),
            Some(500.0)
        );
        assert_eq!(
            fetch_server_delay_ms(&headers_of(&[("retry-after", "1.")]), 0.0),
            Some(1_000.0)
        );
        assert_eq!(
            fetch_server_delay_ms(
                &headers_of(&[("retry-after", "wed, 21 oct 2099 07:28:00 gmt")]),
                0.0
            ),
            Some(4_096_250_880_000.0)
        );
    }

    proptest! {
        #[test]
        fn fetch_joined_retry_headers_use_first_finite_prefix(
            first in -1e100_f64..1e100_f64,
            tail in "[0-9a-zA-Z ,+._-]{0,32}"
        ) {
            let formatted = crate::text::js_number_to_string(first);
            let joined = format!("{formatted}, {tail}");
            let expected_s = crate::text::js_number_from_str(&formatted);
            prop_assert_eq!(
                fetch_server_delay_ms(&headers_of(&[("retry-after-ms", &joined)]), 0.0),
                Some(expected_s)
            );
            prop_assert_eq!(
                fetch_server_delay_ms(&headers_of(&[("retry-after", &joined)]), 0.0),
                Some(expected_s * 1000.0)
            );
        }

        #[test]
        fn non_finite_parse_float_retry_after_never_caps_or_returns_non_finite(
            token in prop::sample::select(vec![
                "Infinity", "+Infinity", "-Infinity", "1e308", "1e400",
            ]),
            tail in "[0-9a-zA-Z ,+._-]{0,16}"
        ) {
            let joined = if tail.is_empty() {
                token.to_owned()
            } else {
                format!("{token}, {tail}")
            };
            let headers = headers_of(&[("retry-after", &joined)]);
            prop_assert_eq!(fetch_server_delay_ms(&headers, 0.0), None);
            let decision = provider_retry_with_delay(
                Some(429),
                &headers,
                0,
                1,
                Some(DEFAULT_MAX_RETRY_DELAY_MS),
                || fetch_server_delay_ms(&headers, 0.0),
                &|| 0.5,
            );
            let is_finite_retry = matches!(decision, RetryDecision::Retry { delay_ms } if delay_ms.is_finite());
            prop_assert!(is_finite_retry, "expected finite retry, got {:?}", decision);
        }

        #[test]
        fn non_date_non_numeric_retry_after_never_caps(
            token in prop::sample::select(vec!["inf", "INF", "NaN"]),
            tail in "[a-zA-Z ,+._-]{0,16}"
        ) {
            let joined = if tail.is_empty() {
                token.to_owned()
            } else {
                format!("{token}, {tail}")
            };
            let headers = headers_of(&[("retry-after", &joined)]);
            prop_assert_eq!(fetch_server_delay_ms(&headers, 0.0), None);
            let decision = provider_retry_with_delay(
                Some(429),
                &headers,
                0,
                1,
                Some(DEFAULT_MAX_RETRY_DELAY_MS),
                || fetch_server_delay_ms(&headers, 0.0),
                &|| 0.5,
            );
            let is_finite_retry = matches!(decision, RetryDecision::Retry { delay_ms } if delay_ms.is_finite());
            prop_assert!(is_finite_retry, "expected finite retry, got {:?}", decision);
        }
    }
}
