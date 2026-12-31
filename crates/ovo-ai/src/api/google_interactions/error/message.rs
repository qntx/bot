// Ported from earendil-works/pi packages/ai/src/api/google-interactions-errors.ts (MIT).
//! Incremental equivalents of the predicates in `google-interactions-errors.ts`.
//! Keep only a literal lookbehind, not the unbounded model, digit run or allowance line.

use super::Candidates;
use crate::http::client::MAX_ERROR_BODY_BYTES;
use crate::text::is_js_whitespace;

pub(super) struct Message {
    recovery: Candidates,
    display: String,
    retention: Retention,
    fallback: bool,
    tail: String,
    allowance_line: bool,
    sanitized: Sanitized,
    facts: Facts,
}

#[derive(Default)]
enum Retention {
    #[default]
    Complete,
    PendingWhitespace,
    Withheld,
}

#[derive(Default)]
pub(super) struct Facts {
    pub(super) rate: Rate,
    pub(super) unsupported: bool,
    pub(super) scopes: bool,
    pub(super) disabled: bool,
}

#[derive(Default)]
pub(super) struct Rate {
    pub(super) allowance: bool,
    pub(super) limit: Option<Limit>,
    pub(super) upgrade: bool,
    pub(super) retry: bool,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Limit {
    Zero,
    Other,
}

impl Message {
    pub(super) fn new(recovery: Candidates, fallback: bool) -> Self {
        Self {
            recovery,
            display: String::new(),
            retention: Retention::Complete,
            fallback,
            tail: String::new(),
            allowance_line: false,
            sanitized: Sanitized::Searching,
            facts: Facts::default(),
        }
    }

    pub(super) fn push(&mut self, c: char) -> Result<(), &'static str> {
        if self.display.is_empty() && matches!(self.retention, Retention::Complete) {
            self.recovery.push(" ")?;
        }
        self.recovery.push(c.encode_utf8(&mut [0; 4]))?;
        match self.retention {
            Retention::Withheld => {}
            Retention::Complete if self.display.len() + c.len_utf8() <= MAX_ERROR_BODY_BYTES => {
                self.display.push(c);
            }
            _ if self.fallback && is_js_whitespace(c) => {
                self.retention = Retention::PendingWhitespace;
            }
            _ => {
                self.retention = Retention::Withheld;
                self.display.clear();
            }
        }
        if self.tail.len() == 64 {
            self.tail.remove(0);
        }
        self.tail.push(if c.is_ascii() { c } else { '?' });
        let facts = &mut self.facts;
        let tail = &self.tail;
        facts.rate.upgrade |= tail.ends_with("Please upgrade your tier");
        facts.rate.retry |= tail.ends_with("Please retry in");
        let ends = |literal: &str| {
            tail.get(tail.len().wrapping_sub(literal.len())..)
                .is_some_and(|s| s.eq_ignore_ascii_case(literal))
        };
        facts.unsupported |= ends("not supported for per-user quota")
            || ends("isn't supported for this request")
            || ends("aren't supported for this request");
        facts.scopes |= ends("insufficient authentication scopes");
        facts.disabled |= ends("oauth client is not authorized");
        if matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
            self.allowance_line = false;
        } else if ends("reached your monthly ") || ends("reached today's ") {
            self.allowance_line = true;
        }
        facts.rate.allowance |= self.allowance_line && (ends("allowance") || ends("limit"));
        if facts.rate.limit.is_none() {
            if ends("rate limit exceeded ") {
                self.sanitized = Sanitized::BeforeParen;
            } else if ends("rate limit exceeded for model ") {
                self.sanitized = Sanitized::ModelStart;
            } else {
                facts.rate.limit = self.sanitized.push(c);
            }
        }
        Ok(())
    }

    pub(super) fn finish(mut self) -> (Facts, Option<String>, Candidates) {
        if self.fallback {
            self.display
                .truncate(crate::text::js_trim_end(&self.display).len());
        }
        (
            self.facts,
            (!matches!(self.retention, Retention::Withheld)).then_some(self.display),
            self.recovery,
        )
    }
}

#[derive(Default)]
enum Sanitized {
    #[default]
    Searching,
    ModelStart,
    Model,
    BeforeParen,
    Clause(String),
}

impl Sanitized {
    fn push(&mut self, c: char) -> Option<Limit> {
        *self = match self {
            Self::ModelStart | Self::Model if !is_js_whitespace(c) => Self::Model,
            Self::Model if c == ' ' => Self::BeforeParen,
            Self::BeforeParen if c == '(' => Self::Clause(String::new()),
            Self::Clause(text) if c == ')' => {
                let limit = clause(text);
                *self = Self::Searching;
                return limit;
            }
            Self::Clause(text) if c.is_ascii() && text.len() < 40 => {
                // Only a single zero is special. Preserve at most two digits.
                if !c.is_ascii_digit()
                    || !text
                        .as_bytes()
                        .last_chunk::<2>()
                        .is_some_and(|pair| pair.iter().all(u8::is_ascii_digit))
                {
                    text.push(c.to_ascii_lowercase());
                }
                return None;
            }
            _ => Self::Searching,
        };
        None
    }
}

fn clause(text: &str) -> Option<Limit> {
    let (limit, unit) = if let Some(rest) = text.strip_prefix("limit: ") {
        let (digits, unit) = rest.split_once(' ')?;
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        (
            if digits == "0" {
                Limit::Zero
            } else {
                Limit::Other
            },
            unit,
        )
    } else {
        (Limit::Other, text)
    };
    let (noun, period) = unit.split_once(" per ")?;
    (matches!(noun, "tokens" | "requests" | "usage" | "allowance")
        && matches!(period, "month" | "day"))
    .then_some(limit)
}
