//! Reduce the complete non-success response before applying retry policy.
//! Only the selected diagnostic, never quota fields or partial bytes, is public.

mod json;
mod message;

use serde_json::Value;

use self::message::{Limit, Message, Rate};
use crate::http::error_body::{MAX_PROVIDER_ERROR_BODY_CHARS, display_body, truncate_error_text};
use crate::stream::AssistantStreamSender;
use crate::text::{js_number_from_str, js_number_to_string};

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

pub(super) struct Failure {
    status: u16,
    display: Option<String>,
    hint: Option<String>,
}

impl Failure {
    pub(super) const fn final_limit(&self) -> bool {
        self.status == 429 && self.hint.is_some()
    }

    fn diagnostic(&self, text: &str) -> String {
        let mut message = self.status.to_string();
        for part in [text, self.hint.as_deref().unwrap_or_default()] {
            if !part.is_empty() {
                message.push(' ');
                message.push_str(part);
            }
        }
        message
    }

    /// Only terminal attempts may change the sender's live recovery decision.
    pub(super) fn render(&self, sender: &mut AssistantStreamSender) -> String {
        let Some(text) = &self.display else {
            // A withheld allowance explanation may have been the only
            // non-retryable phrase (the hint then contains just the guide).
            if self.final_limit() {
                sender.classify_terminal(ALLOWANCE);
            }
            return self.diagnostic("response body exceeded 65536 bytes");
        };
        sender.classify_terminal(&self.diagnostic(text));
        let masked = display_body(sender.redactor(), &Value::String(text.clone()))
            .unwrap_or_else(|error| error.to_string());
        self.diagnostic(&truncate_error_text(&masked, MAX_PROVIDER_ERROR_BODY_CHARS))
    }
}

pub(super) async fn read(
    response: reqwest::Response,
    retry_after: Option<&str>,
    model: &str,
) -> Result<Failure, String> {
    let status = response.status().as_u16();
    let Extracted {
        message,
        reason,
        quota,
    } = json::extract(response).await?;
    let quota = quota?;
    let (facts, display) = message.finish();
    let hint = match status {
        429 => rate_hint(&facts.rate, quota, retry_after, model),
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
    Ok(Failure {
        status,
        display,
        hint,
    })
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
