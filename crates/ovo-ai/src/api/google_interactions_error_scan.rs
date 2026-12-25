//! Bounded streaming extraction of the Google RPC error fields used by
//! the Interactions error classifier.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::http::client::SendError;
use crate::http::error_body::MAX_PROVIDER_ERROR_BODY_CHARS;
use crate::text::{js_number_from_str, js_trim};

const MAX_DEPTH: usize = 64;
const KEY_CAP: usize = 256;
const FACT_CAP: usize = 1024;
const MESSAGE_CAP: usize = MAX_PROVIDER_ERROR_BODY_CHARS * 2;
const PRIMITIVE_CAP: usize = 128;
const MAX_STORED_VIOLATIONS: usize = 16;

/// The bounded result of reading an error response body.
pub(crate) struct ErrorBodyScan {
    /// Lossy-decoded prefix of the wire body, capped by the caller.
    pub(crate) prefix: String,
    /// Whether bytes followed the retained prefix.
    pub(crate) truncated: bool,
    /// Facts extracted while the complete body streamed through the parser.
    pub(crate) facts: ErrorJsonFacts,
}

/// Facts of the first `error` object in a JSON object or array body.
#[derive(Default)]
pub(crate) struct ErrorJsonFacts {
    /// Whether the complete input was one syntactically valid JSON value.
    pub(crate) valid: bool,
    /// The bounded `error.message` string.
    pub(crate) message: Option<ScannedText>,
    /// The first `ErrorInfo` reason.
    pub(crate) reason: Option<String>,
    /// The selected quota violation is one of the period quota ids.
    pub(crate) quota_allowance: bool,
    /// The selected quota value as a finite JavaScript number.
    pub(crate) quota_limit: Option<f64>,
    /// Whether a quota violation was present.
    pub(crate) quota_present: bool,
}

/// A bounded string and whether its end was outside the retained prefix.
pub(crate) struct ScannedText {
    pub(crate) text: String,
    pub(crate) truncated: bool,
}

/// Read the complete error body with constant memory, retaining only the
/// capped display prefix and streaming the rest through the JSON extractor.
pub(crate) async fn read_error_body_scan(
    response: &mut reqwest::Response,
    cap: usize,
    token: &CancellationToken,
) -> Result<ErrorBodyScan, SendError> {
    let mut prefix: Vec<u8> = Vec::new();
    let mut read = 0usize;
    let mut scanner = ErrorInputScanner::new();
    loop {
        let next = tokio::select! {
            biased;
            () = token.cancelled() => return Err(SendError::Aborted),
            next = response.chunk() => next,
        };
        match next {
            Ok(Some(chunk)) => {
                scanner.feed(&chunk);
                read = read.saturating_add(chunk.len());
                if prefix.len() < cap {
                    let remaining = cap - prefix.len();
                    prefix.extend(chunk.iter().copied().take(remaining));
                }
            }
            Ok(None) => break,
            Err(error) => return Err(SendError::Request(error)),
        }
    }
    let facts = scanner.finish();
    Ok(ErrorBodyScan {
        prefix: String::from_utf8_lossy(&prefix).into_owned(),
        truncated: read > cap,
        facts,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Key {
    Error,
    Details,
    Violations,
    Message,
    Type,
    Reason,
    QuotaId,
    QuotaValue,
    Other,
}

impl Key {
    fn parse(text: &str) -> Self {
        match text {
            "error" => Self::Error,
            "details" => Self::Details,
            "violations" => Self::Violations,
            "message" => Self::Message,
            "@type" => Self::Type,
            "reason" => Self::Reason,
            "quotaId" => Self::QuotaId,
            "quotaValue" => Self::QuotaValue,
            _ => Self::Other,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContainerKind {
    Object,
    Array,
}

struct Container {
    kind: ContainerKind,
    key: Option<Key>,
    segment: Option<Key>,
    /// Direct array values completed before the current one.
    next_index: usize,
    detail: Option<DetailScan>,
    violation: Option<ViolationScan>,
}

#[derive(Default)]
struct DetailScan {
    detail_type: Option<String>,
    reason: Option<String>,
    violations: Vec<ViolationScan>,
    violations_truncated: bool,
}

#[derive(Default)]
struct ViolationScan {
    quota_id: Option<String>,
    quota_value: Option<QuotaValue>,
}

enum QuotaValue {
    Number(f64),
    Text(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Capture {
    None,
    ErrorMessage,
    DetailType,
    DetailReason,
    ViolationQuotaId,
    ViolationQuotaValue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Start,
    Value,
    ObjectKey { allow_end: bool },
    ObjectColon,
    ObjectAfterValue,
    ArrayValue { allow_end: bool },
    ArrayAfterValue,
    End,
}

enum Escape {
    None,
    Start,
    Unicode { value: u32, digits: u8 },
}

struct OpenString {
    key: bool,
    capture: Capture,
    bytes: Vec<u8>,
    cap: usize,
    truncated: bool,
    escape: Escape,
}

impl OpenString {
    fn new(key: bool, capture: Capture) -> Self {
        let cap = if key {
            KEY_CAP
        } else {
            match capture {
                Capture::ErrorMessage => MESSAGE_CAP,
                Capture::None => 0,
                _ => FACT_CAP,
            }
        };
        Self {
            key,
            capture,
            bytes: Vec::new(),
            cap,
            truncated: false,
            escape: Escape::None,
        }
    }

    fn push_byte(&mut self, byte: u8) {
        if self.bytes.len() < self.cap {
            self.bytes.push(byte);
        } else {
            self.truncated = true;
        }
    }

    fn push_char(&mut self, character: char) {
        let mut encoded = [0; 4];
        for byte in character.encode_utf8(&mut encoded).as_bytes() {
            self.push_byte(*byte);
        }
    }

    fn finish(self) -> ScannedText {
        ScannedText {
            text: String::from_utf8_lossy(&self.bytes).into_owned(),
            truncated: self.truncated,
        }
    }
}

struct OpenPrimitive {
    text: String,
    capture: Capture,
    truncated: bool,
}

/// Whether the wire body itself is JSON or an SSE-like text body whose
/// first `data:` line upstream extracts before `JSON.parse`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputMode {
    Undecided,
    Json,
    Sse,
}

/// Feed the exact JSON text upstream would parse into the streaming
/// extractor. SSE input keeps only the first `data:` payload and ignores all
/// later frames; no line or payload is materialized as a whole.
struct ErrorInputScanner {
    mode: InputMode,
    json: ErrorJsonScanner,
    at_line_start: bool,
    data_prefix: usize,
    in_data: bool,
    data_done: bool,
}

impl ErrorInputScanner {
    const fn new() -> Self {
        Self {
            mode: InputMode::Undecided,
            json: ErrorJsonScanner::new(),
            at_line_start: true,
            data_prefix: 0,
            in_data: false,
            data_done: false,
        }
    }

    fn feed(&mut self, bytes: &[u8]) {
        if self.mode == InputMode::Json {
            self.json.feed(bytes);
            return;
        }
        for &byte in bytes {
            self.feed_byte(byte);
        }
    }

    fn feed_byte(&mut self, byte: u8) {
        if self.mode == InputMode::Undecided {
            if byte.is_ascii_whitespace() {
                return;
            }
            if byte == b'{' || byte == b'[' {
                self.mode = InputMode::Json;
                self.json.feed(&[byte]);
                return;
            }
            self.mode = InputMode::Sse;
        }
        if self.mode == InputMode::Json {
            self.json.feed(&[byte]);
        } else {
            self.feed_sse_byte(byte);
        }
    }

    fn feed_sse_byte(&mut self, byte: u8) {
        if self.data_done {
            return;
        }
        if self.in_data {
            if byte == b'\n' {
                self.in_data = false;
                self.data_done = true;
            } else {
                self.json.feed(&[byte]);
            }
            return;
        }
        if self.at_line_start {
            let expected = b"data:"[self.data_prefix];
            if byte == expected {
                self.data_prefix += 1;
                if self.data_prefix == b"data:".len() {
                    self.in_data = true;
                }
                return;
            }
            self.at_line_start = false;
            self.data_prefix = 0;
        }
        if byte == b'\n' {
            self.at_line_start = true;
            self.data_prefix = 0;
        }
    }

    fn finish(self) -> ErrorJsonFacts {
        self.json.finish()
    }
}

struct ErrorJsonScanner {
    state: State,
    stack: Vec<Container>,
    string: Option<OpenString>,
    primitive: Option<OpenPrimitive>,
    invalid: bool,
    facts: ErrorJsonFacts,
    quota_detail_seen: bool,
}

impl ErrorJsonScanner {
    const fn new() -> Self {
        Self {
            state: State::Start,
            stack: Vec::new(),
            string: None,
            primitive: None,
            invalid: false,
            facts: ErrorJsonFacts {
                valid: false,
                message: None,
                reason: None,
                quota_allowance: false,
                quota_limit: None,
                quota_present: false,
            },
            quota_detail_seen: false,
        }
    }

    /// Feed one chunk. Once input is known invalid the scanner remains a
    /// constant-memory sink; the caller still drains the wire for EOF and
    /// cancellation semantics.
    fn feed(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            if self.invalid || self.state == State::End {
                break;
            }
            while !self.step(byte) {}
        }
    }

    fn finish(mut self) -> ErrorJsonFacts {
        if self.string.is_some() || !self.stack.is_empty() || self.state == State::Start {
            self.invalid = true;
        }
        if self.primitive.is_some() {
            self.finish_primitive();
        }
        self.facts.valid = !self.invalid && self.state == State::End;
        self.facts
    }

    /// Returns whether the byte was consumed; `false` requests one
    /// reprocessing step for a delimiter that closed a primitive.
    fn step(&mut self, byte: u8) -> bool {
        if self.string.is_some() {
            return self.step_string(byte);
        }
        if self.primitive.is_some() {
            return self.step_primitive(byte);
        }
        if byte.is_ascii_whitespace() {
            return true;
        }
        match self.state {
            State::Start | State::Value => self.start_value(byte),
            State::ObjectKey { allow_end } => {
                if byte == b'"' {
                    self.string = Some(OpenString::new(true, Capture::None));
                    true
                } else if byte == b'}' && allow_end {
                    self.close_container();
                    true
                } else {
                    self.invalid = true;
                    true
                }
            }
            State::ObjectColon => {
                if byte == b':' {
                    self.state = State::Value;
                } else {
                    self.invalid = true;
                }
                true
            }
            State::ObjectAfterValue => {
                if byte == b',' {
                    self.state = State::ObjectKey { allow_end: false };
                } else if byte == b'}' {
                    self.close_container();
                } else {
                    self.invalid = true;
                }
                true
            }
            State::ArrayValue { allow_end } => {
                if byte == b']' && allow_end {
                    self.close_container();
                    true
                } else {
                    self.state = State::Value;
                    false
                }
            }
            State::ArrayAfterValue => {
                if byte == b',' {
                    self.state = State::Value;
                } else if byte == b']' {
                    self.close_container();
                } else {
                    self.invalid = true;
                }
                true
            }
            State::End => {
                self.invalid = true;
                true
            }
        }
    }

    fn start_value(&mut self, byte: u8) -> bool {
        match byte {
            b'{' => {
                self.push_container(ContainerKind::Object);
                self.state = State::ObjectKey { allow_end: true };
            }
            b'[' => {
                self.push_container(ContainerKind::Array);
                self.state = State::ArrayValue { allow_end: true };
            }
            b'"' => {
                let capture = self.capture_for_value();
                self.string = Some(OpenString::new(false, capture));
            }
            b'0'..=b'9' | b'-' => {
                let capture = self.capture_for_value();
                let mut primitive = OpenPrimitive {
                    text: String::new(),
                    capture,
                    truncated: false,
                };
                primitive.text.push(char::from(byte));
                self.primitive = Some(primitive);
            }
            b'a'..=b'z' => {
                let capture = self.capture_for_value();
                let mut primitive = OpenPrimitive {
                    text: String::new(),
                    capture,
                    truncated: false,
                };
                primitive.text.push(char::from(byte));
                self.primitive = Some(primitive);
            }
            _ => self.invalid = true,
        }
        true
    }

    fn push_container(&mut self, kind: ContainerKind) {
        if self.stack.len() >= MAX_DEPTH {
            self.invalid = true;
            return;
        }
        let segment = self.stack.last().and_then(|parent| {
            (parent.kind == ContainerKind::Object)
                .then_some(parent.key)
                .flatten()
        });
        let path = self.path_segments();
        let extraction_active = self.extraction_active();
        let detail = (extraction_active
            && kind == ContainerKind::Object
            && self
                .stack
                .last()
                .is_some_and(|parent| parent.kind == ContainerKind::Array)
            && path == [Key::Error, Key::Details])
        .then(DetailScan::default);
        let violation = (extraction_active
            && kind == ContainerKind::Object
            && self
                .stack
                .last()
                .is_some_and(|parent| parent.kind == ContainerKind::Array)
            && path == [Key::Error, Key::Details, Key::Violations])
        .then(ViolationScan::default);
        self.stack.push(Container {
            kind,
            key: None,
            segment,
            next_index: 0,
            detail,
            violation,
        });
    }

    fn close_container(&mut self) {
        let Some(container) = self.stack.pop() else {
            self.invalid = true;
            return;
        };
        if let Some(violation) = container.violation {
            self.complete_violation(violation);
        }
        if let Some(detail) = container.detail {
            self.complete_detail(detail);
        }
        self.after_value();
    }

    fn after_value(&mut self) {
        let Some(parent) = self.stack.last_mut() else {
            self.state = State::End;
            return;
        };
        parent.key = None;
        if parent.kind == ContainerKind::Array {
            parent.next_index = parent.next_index.saturating_add(1);
        }
        self.state = match parent.kind {
            ContainerKind::Object => State::ObjectAfterValue,
            ContainerKind::Array => State::ArrayAfterValue,
        };
    }

    fn path_segments(&self) -> Vec<Key> {
        self.stack
            .iter()
            .filter_map(|container| container.segment)
            .collect()
    }

    /// Upstream uses only the first item of a top-level JSON array body.
    fn extraction_active(&self) -> bool {
        self.stack.first().map_or(true, |root| {
            root.kind != ContainerKind::Array || root.next_index == 0
        })
    }

    fn capture_for_value(&self) -> Capture {
        if !self.extraction_active() {
            return Capture::None;
        }
        let Some(parent) = self.stack.last() else {
            return Capture::None;
        };
        if parent.kind != ContainerKind::Object {
            return Capture::None;
        }
        let path = self.path_segments();
        match (parent.key, path.as_slice()) {
            (Some(Key::Message), [Key::Error]) => Capture::ErrorMessage,
            (Some(Key::Type), [Key::Error, Key::Details]) => Capture::DetailType,
            (Some(Key::Reason), [Key::Error, Key::Details]) => Capture::DetailReason,
            (Some(Key::QuotaId), [Key::Error, Key::Details, Key::Violations]) => {
                Capture::ViolationQuotaId
            }
            (Some(Key::QuotaValue), [Key::Error, Key::Details, Key::Violations]) => {
                Capture::ViolationQuotaValue
            }
            _ => Capture::None,
        }
    }

    fn step_string(&mut self, byte: u8) -> bool {
        let Some(mut open) = self.string.take() else {
            self.invalid = true;
            return true;
        };
        let mut closed = false;
        match open.escape {
            Escape::None => match byte {
                b'"' => closed = true,
                b'\\' => open.escape = Escape::Start,
                0..=0x1F => self.invalid = true,
                _ => open.push_byte(byte),
            },
            Escape::Start => {
                match byte {
                    b'"' => open.push_char('"'),
                    b'\\' => open.push_char('\\'),
                    b'/' => open.push_char('/'),
                    b'b' => open.push_char('\u{0008}'),
                    b'f' => open.push_char('\u{000C}'),
                    b'n' => open.push_char('\n'),
                    b'r' => open.push_char('\r'),
                    b't' => open.push_char('\t'),
                    b'u' => {
                        open.escape = Escape::Unicode {
                            value: 0,
                            digits: 0,
                        };
                        self.string = Some(open);
                        return true;
                    }
                    _ => self.invalid = true,
                }
                open.escape = Escape::None;
            }
            Escape::Unicode { mut value, digits } => {
                let Some(digit) = char::from(byte).to_digit(16) else {
                    self.invalid = true;
                    self.string = Some(open);
                    return true;
                };
                value = (value << 4) | digit;
                if digits + 1 == 4 {
                    let character = char::from_u32(value).unwrap_or('\u{FFFD}');
                    open.push_char(character);
                    open.escape = Escape::None;
                } else {
                    open.escape = Escape::Unicode {
                        value,
                        digits: digits + 1,
                    };
                }
            }
        }
        if closed {
            self.finish_string(open);
        } else {
            self.string = Some(open);
        }
        true
    }

    fn finish_string(&mut self, open: OpenString) {
        let key = open.key;
        let capture = open.capture;
        let text = open.finish();
        if key {
            let parsed = if text.truncated {
                Key::Other
            } else {
                Key::parse(&text.text)
            };
            if let Some(container) = self.stack.last_mut() {
                container.key = Some(parsed);
                self.state = State::ObjectColon;
            } else {
                self.invalid = true;
            }
            return;
        }
        self.record_text(capture, text);
        self.after_value();
    }

    fn step_primitive(&mut self, byte: u8) -> bool {
        if matches!(byte, b',' | b'}' | b']') || byte.is_ascii_whitespace() {
            self.finish_primitive();
            return false;
        }
        let Some(primitive) = &mut self.primitive else {
            self.invalid = true;
            return true;
        };
        if byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.') {
            if primitive.text.len() < PRIMITIVE_CAP {
                primitive.text.push(char::from(byte));
            } else {
                primitive.truncated = true;
            }
        } else {
            self.invalid = true;
        }
        true
    }

    fn finish_primitive(&mut self) {
        let Some(primitive) = self.primitive.take() else {
            return;
        };
        if primitive.truncated {
            self.invalid = true;
            return;
        }
        match primitive.text.as_str() {
            "true" | "false" | "null" => {}
            number => {
                let Ok(Value::Number(value)) = crate::json::from_str::<Value>(number) else {
                    self.invalid = true;
                    return;
                };
                if primitive.capture == Capture::ViolationQuotaValue
                    && let Some(value) = value.as_f64()
                {
                    self.record_quota_value(QuotaValue::Number(value));
                }
            }
        }
        self.after_value();
    }

    fn record_text(&mut self, capture: Capture, text: ScannedText) {
        match capture {
            Capture::ErrorMessage => self.facts.message = Some(text),
            Capture::DetailType => {
                if !text.truncated
                    && let Some(detail) = self.nearest_detail()
                {
                    detail.detail_type = Some(text.text);
                }
            }
            Capture::DetailReason => {
                if !text.truncated
                    && let Some(detail) = self.nearest_detail()
                {
                    detail.reason = Some(text.text);
                }
            }
            Capture::ViolationQuotaId => {
                if !text.truncated
                    && let Some(violation) = self.nearest_violation()
                {
                    violation.quota_id = Some(text.text);
                }
            }
            Capture::ViolationQuotaValue => {
                if !text.truncated
                    && let Some(violation) = self.nearest_violation()
                {
                    violation.quota_value = Some(QuotaValue::Text(text.text));
                }
            }
            Capture::None => {}
        }
    }

    fn record_quota_value(&mut self, value: QuotaValue) {
        if let Some(violation) = self.nearest_violation() {
            violation.quota_value = Some(value);
        }
    }

    fn nearest_detail(&mut self) -> Option<&mut DetailScan> {
        self.stack
            .iter_mut()
            .rev()
            .find_map(|container| container.detail.as_mut())
    }

    fn nearest_violation(&mut self) -> Option<&mut ViolationScan> {
        self.stack
            .iter_mut()
            .rev()
            .find_map(|container| container.violation.as_mut())
    }

    fn complete_violation(&mut self, violation: ViolationScan) {
        if let Some(detail) = self.nearest_detail() {
            if detail.violations.len() < MAX_STORED_VIOLATIONS {
                detail.violations.push(violation);
            } else {
                detail.violations_truncated = true;
            }
        }
    }

    fn complete_detail(&mut self, detail: DetailScan) {
        let Some(detail_type) = detail.detail_type else {
            return;
        };
        if detail_type.ends_with("google.rpc.ErrorInfo")
            && self.facts.reason.is_none()
            && detail.reason.is_some()
        {
            self.facts.reason = detail.reason;
        }
        if !detail_type.ends_with("google.rpc.QuotaFailure") || self.quota_detail_seen {
            return;
        }
        self.quota_detail_seen = true;
        let violation = detail
            .violations
            .iter()
            .find(|violation| {
                violation
                    .quota_id
                    .as_deref()
                    .is_some_and(quota_id_is_allowance)
            })
            .or_else(|| detail.violations.first());
        let Some(violation) = violation else {
            return;
        };
        self.facts.quota_present = true;
        self.facts.quota_allowance = violation
            .quota_id
            .as_deref()
            .is_some_and(quota_id_is_allowance);
        let limit = violation
            .quota_value
            .as_ref()
            .and_then(|value| match value {
                QuotaValue::Number(value) => Some(*value),
                QuotaValue::Text(text) => {
                    (!js_trim(text).is_empty()).then(|| js_number_from_str(text))
                }
            });
        if limit.is_some_and(f64::is_finite) {
            self.facts.quota_limit = limit;
        }
    }
}

pub(crate) fn quota_id_is_allowance(quota_id: &str) -> bool {
    static QUOTA_ID_ALLOWANCE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(r"Month|Per30Days|Week|PerDay").ok());
    QUOTA_ID_ALLOWANCE
        .as_ref()
        .is_some_and(|regex| regex.is_match(quota_id))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan_chunks(body: &str, size: usize) -> ErrorJsonFacts {
        let mut scanner = ErrorInputScanner::new();
        for chunk in body.as_bytes().chunks(size.max(1)) {
            scanner.feed(chunk);
        }
        scanner.finish()
    }

    #[expect(clippy::panic, reason = "test code asserts freely")]
    #[test]
    fn scanner_extracts_padded_quota_facts() {
        let body = format!(
            "{{\"error\":{{\"message\":\"daily quota\",{}\"details\":[{{\"@type\":\"type.googleapis.com/google.rpc.QuotaFailure\",\"violations\":[{{\"quotaId\":\"GenerateRequestsPerDayPerUserPerProject\",\"quotaValue\":\"5\"}}]}}]}}}}",
            " ".repeat(65_536)
        );
        for size in [1, 17, 65_536] {
            let facts = scan_chunks(&body, size);
            assert!(facts.valid, "size {size}");
            assert_eq!(
                facts.message.as_ref().map(|message| message.text.as_str()),
                Some("daily quota"),
                "size {size}"
            );
            assert!(facts.quota_allowance, "size {size}");
            assert_eq!(facts.quota_limit, Some(5.0), "size {size}");
        }
    }

    #[expect(clippy::panic, reason = "test code asserts freely")]
    #[test]
    fn scanner_extracts_only_first_sse_data_payload() {
        let body = concat!(
            "event: step.start\n",
            "data: {\"event_type\":\"step.start\"}\n\n",
            "event: error\n",
            "data: {\"error\":{\"message\":\"ignored\"}}\n\n"
        );
        let facts = scan_chunks(body, 3);
        assert!(facts.valid);
        assert!(facts.message.is_none());

        let body = concat!(
            "event: error\n",
            "data: {\"error\":{\"message\":\"Permission denied.\",\"details\":[{\"@type\":\"type.googleapis.com/google.rpc.ErrorInfo\",\"reason\":\"SERVICE_DISABLED\"}]}}\n\n",
            "event: error\n",
            "data: {\"error\":{\"message\":\"ignored\"}}\n\n"
        );
        let facts = scan_chunks(body, 2);
        assert!(facts.valid);
        assert_eq!(
            facts.message.as_ref().map(|message| message.text.as_str()),
            Some("Permission denied.")
        );
        assert_eq!(facts.reason.as_deref(), Some("SERVICE_DISABLED"));
    }

    #[expect(clippy::panic, reason = "test code asserts freely")]
    #[test]
    fn scanner_extracts_only_first_array_item() {
        let body = concat!(
            "[{},",
            "{\"error\":{\"message\":\"second\",\"details\":[",
            "{\"@type\":\"type.googleapis.com/google.rpc.ErrorInfo\",\"reason\":\"SERVICE_DISABLED\"}",
            "]}}]"
        );
        let facts = scan_chunks(body, 5);
        assert!(facts.valid);
        assert!(facts.message.is_none());
        assert!(facts.reason.is_none());

        let body = concat!(
            "[{\"error\":{\"message\":\"first\",\"details\":[",
            "{\"@type\":\"type.googleapis.com/google.rpc.ErrorInfo\",\"reason\":\"SERVICE_DISABLED\"}",
            "]}},{}]"
        );
        let facts = scan_chunks(body, 5);
        assert!(facts.valid);
        assert_eq!(
            facts.message.as_ref().map(|message| message.text.as_str()),
            Some("first")
        );
        assert_eq!(facts.reason.as_deref(), Some("SERVICE_DISABLED"));
    }
}
