// Ported from earendil-works/pi packages/ai/src/api/google-interactions-errors.ts (MIT).
//! Reduce the complete non-success response before applying retry policy.
//! Only the selected diagnostic, never quota fields or partial bytes, is public.

mod deadline;
mod json;
mod message;

use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

use self::message::{Limit, Message, Rate};
use crate::http::client::now_ms;
use crate::http::error_body::{MAX_PROVIDER_ERROR_BODY_CHARS, display_body, truncate_error_text};
use crate::http::headers::HeaderRecord;
use crate::http::retry::{
    RetryDecision, jitter, provider_retry_with_delay, retry_delay_cap_message,
};
use crate::options::StreamOptions;
use crate::stream::AssistantStreamSender;
use crate::stream::recovery::Recovery;
use crate::text::{js_number_from_str, js_number_to_string, js_trim_start};

#[derive(Clone, Copy, Default)]
enum Reason {
    #[default]
    Other,
    Scopes,
    Disabled,
}

#[derive(Clone, Copy, Default)]
struct Quota {
    allowance: bool,
    zero: bool,
}

struct Extracted {
    message: Message,
    reason: Reason,
    quota: Result<Quota, &'static str>,
}

impl Extracted {
    fn plain(message: Message) -> Self {
        Self {
            message,
            reason: Reason::Other,
            quota: Ok(Quota::default()),
        }
    }
}

/// A final quota denial ignores even a server delay over the cap. Keep both
/// possible diagnostic prefixes live until the selected message is complete.
#[derive(Clone)]
struct Candidates {
    plain: Recovery,
    capped: Recovery,
}

impl Candidates {
    fn push(&mut self, text: &str) -> Result<(), &'static str> {
        self.plain.push(text)?;
        self.capped.push(text)
    }
}

/// pi uses `parseFloat` here, not the whole-string `Number` used for quota.
/// Only NaN falls through to `Date.parse`; infinity and overflow use backoff.
fn server_delay_ms(headers: &HeaderRecord, prefix: &Regex) -> Option<f64> {
    let number = |value: &str| {
        prefix
            .find(js_trim_start(value))
            .map(|m| js_number_from_str(m.as_str()))
    };
    if let Some(ms) = headers
        .get("retry-after-ms")
        .and_then(number)
        .filter(|ms| ms.is_finite())
    {
        return Some(ms);
    }
    let value = headers.get("retry-after")?;
    let delay = match number(value) {
        Some(seconds) => seconds * 1000.0,
        None => deadline::parse(value)? as f64 - now_ms(),
    };
    delay.is_finite().then_some(delay)
}

fn retry_decision(
    status: u16,
    headers: &HeaderRecord,
    base: &StreamOptions,
    attempt: u32,
) -> Result<RetryDecision, String> {
    static FLOAT_PREFIX: LazyLock<Result<Regex, regex::Error>> = LazyLock::new(|| {
        Regex::new(r"^[+-]?(?:Infinity|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)")
    });
    let prefix = FLOAT_PREFIX.as_ref().map_err(ToString::to_string)?;
    Ok(provider_retry_with_delay(
        Some(u32::from(status)),
        headers,
        attempt,
        base.max_retries.unwrap_or_default() - attempt,
        base.max_retry_delay_ms,
        || server_delay_ms(headers, prefix),
        &jitter,
    ))
}

pub(super) async fn retry_delay(
    response: reqwest::Response,
    headers: &HeaderRecord,
    model: &str,
    base: &StreamOptions,
    attempt: u32,
    sender: &mut AssistantStreamSender,
) -> Result<f64, String> {
    let status = response.status().as_u16();
    let prefix = status.to_string();
    // The duration digits contribute no recovery matches. Seed the wrapped
    // matcher with the same wording and status, without sampling the clock.
    let seed = Candidates {
        plain: Recovery::new(&prefix)?,
        capped: Recovery::new(&retry_delay_cap_message(0.0, 0.0, &prefix))?,
    };
    let Extracted {
        message,
        reason,
        quota,
    } = json::extract(response, seed).await?;
    let quota = quota?;
    let (facts, display, candidates) = message.finish();
    let hint = match status {
        429 => rate_hint(&facts.rate, quota, headers.get("retry-after"), model),
        400 if facts.unsupported => Some(not_on_plan(model)),
        401 => Some(SIGN_IN.to_owned()),
        403 if matches!(reason, Reason::Scopes) || facts.scopes => Some(SIGN_IN.to_owned()),
        403 if matches!(reason, Reason::Disabled) || facts.disabled => Some(String::from(
            "The Google AI Ultra plan is currently unavailable in Pi.",
        )),
        402 | 403 => Some(String::from(
            "Your Google account does not have an eligible Google AI Ultra plan. Upgrade at https://ai.dev/ultra, or use a Gemini API key.",
        )),
        _ => None,
    };
    // A server deadline may have passed while the response was streaming.
    let decision = if status == 429 && hint.is_some() {
        RetryDecision::GiveUp
    } else {
        retry_decision(status, headers, base, attempt)?
    };
    let (mut diagnostic, mut recovery) = match decision {
        RetryDecision::Retry { delay_ms } => return Ok(delay_ms),
        RetryDecision::GiveUp => (prefix, candidates.plain),
        RetryDecision::FailOverCap {
            requested_ms,
            max_ms,
        } => (
            retry_delay_cap_message(requested_ms, max_ms, &prefix),
            candidates.capped,
        ),
    };
    let text = match display {
        None => String::from("response body exceeded 65536 bytes"),
        Some(text) => {
            let masked = display_body(sender.redactor(), &Value::String(text))
                .map_err(|error| error.to_string())?;
            truncate_error_text(&masked, MAX_PROVIDER_ERROR_BODY_CHARS)
        }
    };
    if !text.is_empty() {
        diagnostic.push(' ');
        diagnostic.push_str(&text);
    }
    if let Some(hint) = hint {
        recovery.push(" ")?;
        recovery.push(&hint)?;
        diagnostic.push(' ');
        diagnostic.push_str(&hint);
    }
    sender.set_terminal_class(recovery.finish()?);
    Err(diagnostic)
}

const ALLOWANCE: &str = "Monthly Google AI Ultra allowance reached";
const SIGN_IN: &str = "Run /login to sign in again.";

fn not_on_plan(model: &str) -> String {
    format!("{model} is not available on the Google AI Ultra plan. Choose another model.")
}

/// A per-minute limit is the only 429 without a hint and retains its status.
fn rate_hint(facts: &Rate, quota: Quota, retry_after: Option<&str>, model: &str) -> Option<String> {
    let wait = retry_after
        .map(js_number_from_str)
        .filter(|seconds| seconds.is_finite() && *seconds >= 0.0);
    let upgrade_only = facts.upgrade && !facts.retry && wait.is_none();
    if facts.limit == Some(Limit::Zero) || (!facts.allowance && (quota.zero || upgrade_only)) {
        return Some(not_on_plan(model));
    }
    let reset = wait.filter(|seconds| *seconds >= 300.0).map(duration);
    if !facts.allowance && facts.limit.is_none() && !quota.allowance && reset.is_none() {
        return None;
    }
    let explanation = if facts.allowance {
        reset.map_or_else(String::new, |time| format!("Resets in {time}. "))
    } else {
        let reset = reset.map_or_else(String::new, |time| format!(" (resets in {time})"));
        format!("{ALLOWANCE}{reset}. Use a Gemini API key until then. ")
    };
    Some(format!("{explanation}Learn more: https://ai.dev/connect"))
}

fn duration(seconds: f64) -> String {
    let total = (seconds / 60.0).ceil();
    let days = (total / 1440.0).floor();
    let hours = ((total % 1440.0) / 60.0).floor();
    let minutes = total % 60.0;
    if days > 0.0 {
        format!("{}d {hours}h", js_number_to_string(days))
    } else if hours > 0.0 {
        format!("{hours}h {minutes}m")
    } else {
        format!("{minutes}m")
    }
}
