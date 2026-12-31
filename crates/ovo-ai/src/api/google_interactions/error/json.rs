// Ported from earendil-works/pi packages/ai/src/api/google-interactions-errors.ts (MIT).
//! One forward-only cursor owns both the selected JSON value and the raw
//! fallback. No JSON tree, path strings or array items accumulate here.

use super::message::Message;
use super::{Candidates, Extracted, Quota, Reason};
use crate::text::{is_js_whitespace, js_number_from_str, js_trim};

const READ_ERROR: &str = "Failed to read Google error response";
const MAX_DEPTH: usize = 512;
const MAX_QUOTA_LITERAL: usize = 1024 * 1024;

enum Fault {
    Malformed,
    Resource,
    Transport,
}

type Parsed<T> = Result<T, Fault>;

pub(super) async fn extract(
    response: reqwest::Response,
    seed: Candidates,
) -> Result<Extracted, String> {
    let mut cursor = Cursor {
        response,
        chunk: String::new(),
        index: 0,
        pending: Vec::new(),
        current: None,
        fallback: Message::new(seed.clone(), true),
        seed,
    };
    let selection = match cursor.read().await {
        Ok(selection) => selection,
        Err(Fault::Malformed) => Selection::default(),
        Err(Fault::Resource) => {
            return Err(String::from("Google error response exceeded parser limits"));
        }
        Err(Fault::Transport) => return Err(READ_ERROR.to_owned()),
    };
    // Even when the first SSE payload has ended, EOF is the commit point:
    // a truncated HTTP body must never authorize a retry.
    while cursor.current.is_some() {
        cursor.advance().await.map_err(|_| READ_ERROR.to_owned())?;
    }
    Ok(selection.finish(cursor.fallback))
}

struct Cursor {
    response: reqwest::Response,
    chunk: String,
    index: usize,
    pending: Vec<u8>,
    current: Option<char>,
    seed: Candidates,
    fallback: Message,
}

impl Cursor {
    async fn next_char(&mut self) -> Parsed<Option<char>> {
        loop {
            if let Some(c) = self.chunk[self.index..].chars().next() {
                self.index += c.len_utf8();
                return Ok(Some(c));
            }
            let Some(chunk) = self.response.chunk().await.map_err(|_| Fault::Transport)? else {
                return Ok((!std::mem::take(&mut self.pending).is_empty())
                    .then_some(char::REPLACEMENT_CHARACTER));
            };
            self.decode(&chunk);
        }
    }

    fn decode(&mut self, chunk: &[u8]) {
        self.chunk.clear();
        self.index = 0;
        self.pending.extend_from_slice(chunk);
        let mut carry = 0;
        let mut parts = self.pending.utf8_chunks().peekable();
        while let Some(part) = parts.next() {
            self.chunk.push_str(part.valid());
            if part.invalid().is_empty() {
                continue;
            }
            if parts.peek().is_none()
                && std::str::from_utf8(part.invalid())
                    .is_err_and(|error| error.error_len().is_none())
            {
                carry = part.invalid().len();
            } else {
                self.chunk.push(char::REPLACEMENT_CHARACTER);
            }
        }
        self.pending.drain(..self.pending.len() - carry);
    }

    async fn advance(&mut self) -> Parsed<()> {
        if let Some(c) = self.current {
            self.fallback.push(c).map_err(|_| Fault::Resource)?;
        }
        self.current = self.next_char().await?;
        Ok(())
    }

    async fn take(&mut self) -> Parsed<char> {
        let c = self.current.ok_or(Fault::Malformed)?;
        self.advance().await?;
        Ok(c)
    }

    async fn expect_char(&mut self, expected: char) -> Parsed<()> {
        if self.take().await? == expected {
            Ok(())
        } else {
            Err(Fault::Malformed)
        }
    }

    async fn space(&mut self, sse: bool) -> Parsed<()> {
        while matches!(self.current, Some(' ' | '\t' | '\n' | '\r')) {
            if sse && self.current == Some('\n') {
                return Err(Fault::Malformed);
            }
            self.advance().await?;
        }
        Ok(())
    }

    async fn first_data(&mut self) -> Parsed<()> {
        let mut remaining = Some("data:");
        while let Some(c) = self.current {
            self.advance().await?;
            remaining = if c == '\n' {
                Some("data:")
            } else {
                remaining.and_then(|prefix| prefix.strip_prefix(c))
            };
            if remaining == Some("") {
                return Ok(());
            }
        }
        Err(Fault::Malformed)
    }

    async fn read(&mut self) -> Parsed<Selection> {
        loop {
            self.current = self.next_char().await?;
            if !self.current.is_some_and(is_js_whitespace) {
                break;
            }
        }
        let sse = !matches!(self.current, Some('[' | '{'));
        if sse {
            self.first_data().await?;
            while self
                .current
                .is_some_and(|c| c != '\n' && is_js_whitespace(c))
            {
                self.advance().await?;
            }
        }
        let mut selection = Selection::default();
        self.document(&mut selection, sse).await?;
        while self.current.is_some_and(is_js_whitespace) {
            if sse && self.current == Some('\n') {
                break;
            }
            self.advance().await?;
        }
        if self.current.is_some() && !(sse && self.current == Some('\n')) {
            return Err(Fault::Malformed);
        }
        Ok(selection)
    }

    async fn document(&mut self, selected: &mut Selection, sse: bool) -> Parsed<()> {
        let mut stack = Vec::new();
        self.value(Slot::Root, selected, &mut stack).await?;
        while let Some(frame) = stack.last_mut() {
            self.space(sse).await?;
            if self.current == Some(frame.close) {
                self.advance().await?;
                selected.end(frame.slot);
                stack.pop();
                continue;
            }
            let slot = self.child(frame, sse).await?;
            self.value(slot, selected, &mut stack).await?;
        }
        Ok(())
    }

    async fn child(&mut self, frame: &mut Frame, sse: bool) -> Parsed<Slot> {
        let first = std::mem::take(&mut frame.first);
        if !first {
            self.expect_char(',').await?;
            self.space(sse).await?;
        }
        if frame.close == ']' {
            return Ok(frame.slot.element(first));
        }
        let mut key = Capture::new(Slot::Key, &self.seed);
        self.string(&mut key).await?;
        self.space(sse).await?;
        self.expect_char(':').await?;
        self.space(sse).await?;
        Ok(frame.slot.field(&key.text))
    }

    async fn value(
        &mut self,
        slot: Slot,
        selected: &mut Selection,
        stack: &mut Vec<Frame>,
    ) -> Parsed<()> {
        let first = self.current.ok_or(Fault::Malformed)?;
        selected.begin(slot, first);
        match first {
            '{' | '[' => {
                if stack.len() == MAX_DEPTH {
                    return Err(Fault::Resource);
                }
                stack.push(Frame {
                    slot,
                    close: if first == '{' { '}' } else { ']' },
                    first: true,
                });
                return self.advance().await;
            }
            '"' => {
                let mut capture = Capture::new(slot, &self.seed);
                self.string(&mut capture).await?;
                selected.string(slot, capture);
            }
            'n' | 'f' | 't' => {
                let literal = match first {
                    'n' => "null",
                    'f' => "false",
                    _ => "true",
                };
                for c in literal.chars() {
                    self.expect_char(c).await?;
                }
            }
            '-' | '0'..='9' => {
                let mut capture = Capture::new(
                    if slot == Slot::Value {
                        slot
                    } else {
                        Slot::Ignored
                    },
                    &self.seed,
                );
                self.number(&mut capture).await?;
                if slot == Slot::Value {
                    selected.string(slot, capture);
                }
            }
            _ => return Err(Fault::Malformed),
        }
        selected.end(slot);
        Ok(())
    }

    async fn number(&mut self, capture: &mut Capture) -> Parsed<()> {
        if self.current == Some('-') {
            capture.push(self.take().await?)?;
        }
        if self.current == Some('0') {
            capture.push(self.take().await?)?;
        } else {
            self.digits(capture).await?;
        }
        if self.current == Some('.') {
            capture.push(self.take().await?)?;
            self.digits(capture).await?;
        }
        if matches!(self.current, Some('E' | 'e')) {
            capture.push(self.take().await?)?;
            if matches!(self.current, Some('+' | '-')) {
                capture.push(self.take().await?)?;
            }
            self.digits(capture).await?;
        }
        Ok(())
    }

    async fn digits(&mut self, capture: &mut Capture) -> Parsed<()> {
        if !self.current.is_some_and(|c| c.is_ascii_digit()) {
            return Err(Fault::Malformed);
        }
        while self.current.is_some_and(|c| c.is_ascii_digit()) {
            capture.push(self.take().await?)?;
        }
        Ok(())
    }

    async fn string(&mut self, capture: &mut Capture) -> Parsed<()> {
        self.expect_char('"').await?;
        let mut high = None;
        while self.current != Some('"') {
            let mut unit = match self.take().await? {
                '\\' => self.escape().await?,
                '\0'..='\x1f' => return Err(Fault::Malformed),
                c => u32::from(c),
            };
            match high.take() {
                Some(lead) if (0xdc00..=0xdfff).contains(&unit) => {
                    unit = 0x10000 + (lead - 0xd800) * 1024 + (unit - 0xdc00);
                }
                Some(_) => capture.push(char::REPLACEMENT_CHARACTER)?,
                None => {}
            }
            if (0xd800..=0xdbff).contains(&unit) {
                high = Some(unit);
            } else {
                capture.push(char::from_u32(unit).unwrap_or(char::REPLACEMENT_CHARACTER))?;
            }
        }
        if high.is_some() {
            capture.push(char::REPLACEMENT_CHARACTER)?;
        }
        self.advance().await
    }

    async fn escape(&mut self) -> Parsed<u32> {
        let c = match self.take().await? {
            c @ ('"' | '\\' | '/') => c,
            'b' => '\x08',
            'f' => '\x0c',
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            'u' => {
                let mut unit = 0;
                for _ in 0..4 {
                    unit = unit * 16 + self.take().await?.to_digit(16).ok_or(Fault::Malformed)?;
                }
                return Ok(unit);
            }
            _ => return Err(Fault::Malformed),
        };
        Ok(u32::from(c))
    }
}

struct Frame {
    slot: Slot,
    close: char,
    first: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Slot {
    Root,
    Envelope,
    Error,
    Message,
    Details,
    Detail,
    Type,
    TypeElement,
    ToString,
    Reason,
    Violations,
    Violation,
    Id,
    Value,
    Ignored,
    Key,
}

impl Slot {
    fn field(self, key: &str) -> Self {
        match (self, key) {
            (Self::Root | Self::Envelope, "error") => Self::Error,
            (Self::Error, "message") => Self::Message,
            (Self::Error, "details") => Self::Details,
            (Self::Detail, "@type") => Self::Type,
            (Self::Type | Self::TypeElement, "toString") => Self::ToString,
            (Self::Detail, "reason") => Self::Reason,
            (Self::Detail, "violations") => Self::Violations,
            (Self::Violation, "quotaId") => Self::Id,
            (Self::Violation, "quotaValue") => Self::Value,
            _ => Self::Ignored,
        }
    }

    const fn element(self, first: bool) -> Self {
        match self {
            Self::Root if first => Self::Envelope,
            Self::Details => Self::Detail,
            Self::Violations => Self::Violation,
            // Array.join converts every item, even though only the last
            // one's suffix can match a detail type.
            Self::Type | Self::TypeElement => Self::TypeElement,
            _ => Self::Ignored,
        }
    }
}

struct Capture {
    slot: Slot,
    text: String,
    message: Option<Message>,
    allowance: bool,
}

impl Capture {
    fn new(slot: Slot, seed: &Candidates) -> Self {
        Self {
            slot,
            text: String::new(),
            message: (slot == Slot::Message).then(|| Message::new(seed.clone(), false)),
            allowance: false,
        }
    }

    fn push(&mut self, c: char) -> Parsed<()> {
        if let Some(message) = &mut self.message {
            return message.push(c).map_err(|_| Fault::Resource);
        }
        match self.slot {
            Slot::Value => {
                if self.text.len() >= MAX_QUOTA_LITERAL {
                    return Err(Fault::Resource);
                }
                self.text.push(c);
            }
            Slot::Key | Slot::Reason if self.text.len() < 48 => self.text.push(c),
            Slot::Type | Slot::TypeElement | Slot::Id => {
                if self.text.len() >= 32 {
                    self.text.remove(0);
                }
                self.text.push(if c.is_ascii() { c } else { '?' });
                if self.slot == Slot::Id {
                    self.allowance |= ["Month", "Per30Days", "Week", "PerDay"]
                        .iter()
                        .any(|pattern| self.text.ends_with(pattern));
                }
            }
            _ => {}
        }
        Ok(())
    }
}

#[derive(Default)]
struct Selection {
    message: Option<Message>,
    details: Details,
    detail: Detail,
    violation: Quota,
}

#[derive(Default)]
struct Details {
    reason: Option<Reason>,
    quota: Option<Result<Quota, &'static str>>,
    fault: Option<&'static str>,
}

#[derive(Default)]
enum DetailType {
    #[default]
    Other,
    ErrorInfo,
    QuotaFailure,
    Invalid(&'static str),
}

#[derive(Default)]
struct Detail {
    kind: DetailType,
    reason: Reason,
    selected: Option<Result<Quota, &'static str>>,
}

impl Selection {
    /// Beginning a field replaces its entire previous value, including when
    /// the replacement has the wrong type. Ignored subtrees have no slots.
    fn begin(&mut self, slot: Slot, first: char) {
        match slot {
            Slot::Error => *self = Self::default(),
            Slot::Message => self.message = None,
            Slot::Details => self.details = Details::default(),
            Slot::Detail => {
                self.detail = Detail::default();
                if first == 'n' {
                    self.detail.kind =
                        DetailType::Invalid("Cannot read properties of null (reading '@type')");
                }
            }
            Slot::Type => self.detail.kind = DetailType::Other,
            Slot::TypeElement if !matches!(self.detail.kind, DetailType::Invalid(_)) => {
                self.detail.kind = DetailType::Other;
            }
            Slot::ToString => self.detail.kind = DetailType::Invalid(crate::json::PRIMITIVE_ERROR),
            Slot::Reason => self.detail.reason = Reason::Other,
            Slot::Violations => self.detail.selected = None,
            Slot::Violation => {
                self.violation = Quota::default();
                if first == 'n'
                    && !matches!(
                        self.detail.selected,
                        Some(Ok(Quota {
                            allowance: true,
                            ..
                        }))
                    )
                {
                    self.detail.selected =
                        Some(Err("Cannot read properties of null (reading 'quotaId')"));
                }
            }
            Slot::Id => self.violation.allowance = false,
            Slot::Value => self.violation.zero = false,
            _ => {}
        }
    }

    fn string(&mut self, slot: Slot, capture: Capture) {
        match slot {
            Slot::Message => self.message = capture.message,
            Slot::Type | Slot::TypeElement
                if !matches!(self.detail.kind, DetailType::Invalid(_)) =>
            {
                self.detail.kind = if capture.text.ends_with("google.rpc.ErrorInfo") {
                    DetailType::ErrorInfo
                } else if capture.text.ends_with("google.rpc.QuotaFailure") {
                    DetailType::QuotaFailure
                } else {
                    DetailType::Other
                };
            }
            Slot::Reason => {
                self.detail.reason = match capture.text.as_str() {
                    "ACCESS_TOKEN_SCOPE_INSUFFICIENT" => Reason::Scopes,
                    "SERVICE_DISABLED" => Reason::Disabled,
                    _ => Reason::Other,
                };
            }
            Slot::Id => self.violation.allowance = capture.allowance,
            Slot::Value => {
                self.violation.zero =
                    !js_trim(&capture.text).is_empty() && js_number_from_str(&capture.text) == 0.0;
            }
            _ => {}
        }
    }

    fn end(&mut self, slot: Slot) {
        match slot {
            Slot::Violation => {
                if self.detail.selected.is_none()
                    || (self.violation.allowance
                        && matches!(
                            self.detail.selected,
                            Some(Ok(Quota {
                                allowance: false,
                                ..
                            }))
                        ))
                {
                    self.detail.selected = Some(Ok(self.violation));
                }
            }
            Slot::Detail => match self.detail.kind {
                DetailType::ErrorInfo => {
                    self.details.reason.get_or_insert(self.detail.reason);
                }
                DetailType::QuotaFailure => {
                    self.details.quota.get_or_insert_with(|| {
                        self.detail.selected.unwrap_or_else(|| Ok(Quota::default()))
                    });
                }
                // Both find operations precede the violation lookup. Once both
                // find their first match, later types are never converted.
                DetailType::Invalid(error)
                    if self.details.reason.is_none() || self.details.quota.is_none() =>
                {
                    self.details.fault.get_or_insert(error);
                }
                DetailType::Other | DetailType::Invalid(_) => {}
            },
            _ => {}
        }
    }

    fn finish(self, fallback: Message) -> Extracted {
        let Some(message) = self.message else {
            return Extracted::plain(fallback);
        };
        let quota = match self.details.fault {
            Some(error) => Err(error),
            None => self.details.quota.unwrap_or_else(|| Ok(Quota::default())),
        };
        Extracted {
            message,
            reason: self.details.reason.unwrap_or_default(),
            quota,
        }
    }
}
