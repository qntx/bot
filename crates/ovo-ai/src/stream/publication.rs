//! Request-local display copies. Protocol decisions never consume these values.

use serde_json::Value;

use super::AssistantMessageEvent;
use super::sender::{Item, Metadata};
use crate::auth::redact::CredentialRedactor;
use crate::http::sse::{RecordEnd, SseEvent};
use crate::types::diagnostic::{AssistantMessageDiagnostic, DiagnosticCode};
use crate::types::message::{AssistantMessage, ErrorClassification};

#[derive(Debug)]
pub(crate) struct CredentialPublication {
    pub(super) matcher: CredentialRedactor,
    header_names: CredentialRedactor,
}

/// Only protocol locations that carry generated content bypass matching.
#[derive(Clone, Copy)]
enum EventPart {
    Envelope,
    Message,
    Block,
    Candidate,
    Content,
    Part,
    FunctionCall,
    SdkResponse,
    Headers,
    Field,
    Metadata,
}

impl EventPart {
    fn generated(self, kind: Option<&str>) -> &'static [&'static str] {
        match (self, kind) {
            (Self::Block, Some("text" | "text_delta")) => &["text"],
            (Self::Block, Some("thinking")) => &["thinking", "signature"],
            (Self::Block, Some("thinking_delta")) => &["thinking"],
            (Self::Block, Some("signature_delta")) => &["signature"],
            (Self::Block, Some("redacted_thinking")) => &["data"],
            (Self::Block, Some("tool_use")) => &["input"],
            (Self::Block, Some("input_json_delta")) => &["partial_json"],
            (Self::Part, _) => &["text", "thoughtSignature"],
            (Self::FunctionCall, _) => &["args"],
            _ => &[],
        }
    }

    fn child(self, name: &str) -> Self {
        match (self, name) {
            (Self::Envelope, "message") => Self::Message,
            (Self::Envelope, "delta" | "content_block") | (Self::Message, "content") => Self::Block,
            (Self::Envelope, "candidates") => Self::Candidate,
            (Self::Candidate, "content") => Self::Content,
            (Self::Content, "parts") => Self::Part,
            (Self::Part, "functionCall") => Self::FunctionCall,
            (
                Self::Envelope,
                "type"
                | "index"
                | "responseId"
                | "modelVersion"
                | "promptFeedback"
                | "usageMetadata"
                | "usage"
                | "input_transformations",
            )
            | (Self::Message, "id" | "model" | "usage" | "input_transformations")
            | (Self::Block, "type" | "stop_reason" | "stop_details")
            | (Self::Candidate, "finishReason") => Self::Field,
            (_, "sdkHttpResponse") => Self::SdkResponse,
            (Self::SdkResponse, "headers") => Self::Headers,
            _ => Self::Metadata,
        }
    }
}

/// Classification follows the SDK rendering, even when the display must
/// replace a number with a string or withhold an entire field.
pub(crate) struct TerminalDiagnostic {
    pub(super) display: String,
    pub(super) classification: Option<ErrorClassification>,
}

pub(super) fn classify(text: &str) -> ErrorClassification {
    ErrorClassification {
        retryable: crate::retry::retryable_error(text),
        overflow: crate::overflow::overflow_match(text),
    }
}

impl TerminalDiagnostic {
    pub(crate) const fn plain(display: String) -> Self {
        Self {
            display,
            classification: None,
        }
    }

    fn projected(original: &str, display: String) -> Self {
        let classification = (original != display).then(|| classify(original));
        Self {
            display,
            classification,
        }
    }

    pub(crate) fn into_display(self) -> String {
        self.display
    }
}

impl CredentialPublication {
    pub(crate) const fn new(matcher: CredentialRedactor) -> Self {
        Self {
            matcher,
            header_names: CredentialRedactor::unconfigured(),
        }
    }

    pub(super) fn provider(mut matcher: CredentialRedactor) -> Self {
        let bytes = matcher
            .project(|text| (!text.is_ascii()).then(|| text.bytes().map(char::from).collect()));
        matcher.merge(bytes);
        let numbers = matcher.project(|text| {
            if text.starts_with('0') || !text.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let number = text.parse::<f64>().ok()?;
            number
                .is_finite()
                .then(|| crate::text::js_number_to_string(number))
        });
        matcher.merge(numbers);
        let header_names = matcher.project(|text| Some(text.to_ascii_lowercase()));
        Self {
            matcher,
            header_names,
        }
    }

    pub(crate) fn response(
        &self,
        response: &reqwest::Response,
    ) -> crate::options::ResponseMetadata {
        let mut metadata = crate::http::headers::fetch_metadata(response);
        metadata.headers = metadata
            .headers
            .into_iter()
            .map(|(mut name, mut value)| {
                self.header_names.redact_field(&mut name);
                self.matcher.redact_json(&mut value);
                (name, value)
            })
            .collect();
        metadata
    }

    pub(crate) fn provider_event(&self, event: &Value) -> Value {
        let mut copy = event.clone();
        self.event_part(&mut copy, EventPart::Envelope);
        copy
    }

    fn event_part(&self, value: &mut Value, part: EventPart) {
        match value {
            Value::Array(items) => {
                for item in items {
                    self.event_part(item, part);
                }
            }
            Value::Object(fields) => {
                let generated = part.generated(fields.get("type").and_then(Value::as_str));
                for (mut key, mut entry) in std::mem::take(fields) {
                    self.event_field(part, generated, &mut key, &mut entry);
                    fields.insert(key, entry);
                }
            }
            _ => self.matcher.redact_json(value),
        }
    }

    fn event_field(
        &self,
        part: EventPart,
        generated: &[&str],
        key: &mut String,
        value: &mut Value,
    ) {
        if generated.contains(&key.as_str()) {
            // Only values consumed as generated content by the fold are exempt.
            let content = match key.as_str() {
                "input" | "args" => value.is_object(),
                _ => value.is_string(),
            };
            if !content {
                self.event_part(value, EventPart::Field);
            }
            return;
        }
        let child = part.child(key);
        if matches!(part, EventPart::Headers) {
            self.header_names.redact_field(key);
        }
        if matches!(child, EventPart::Metadata) {
            self.matcher.redact_field(key);
        }
        self.event_part(value, child);
    }

    pub(crate) fn http_body(&self, text: &str) -> String {
        crate::http::error_body::display_body(&self.matcher, &Value::from(text))
            .unwrap_or_else(|error| error.to_string())
    }

    pub(crate) fn text(&self, mut text: String) -> String {
        self.matcher.redact_field(&mut text);
        text
    }

    /// Render the SDK value for classification and scrub a separate JSON
    /// tree before JS number formatting or escaping can lose information.
    pub(crate) fn json_diagnostic(
        &self,
        mut value: Value,
        render: impl Fn(&Value) -> Result<String, crate::json::JsonError>,
    ) -> Result<TerminalDiagnostic, String> {
        let original = render(&value).map_err(|e| e.to_string())?;
        self.matcher.redact_json(&mut value);
        let display = render(&value).map_err(|e| e.to_string())?;
        Ok(TerminalDiagnostic::projected(&original, display))
    }

    /// Inspect both excerpts before adding diagnostic punctuation. A cut in
    /// the data is also visible in raw, even if followed by an SSE comment.
    pub(crate) fn sse_diagnostic(
        &self,
        event: &SseEvent,
        end: RecordEnd,
        render: impl Fn(&str, &[String]) -> String,
    ) -> TerminalDiagnostic {
        let original = render(&event.data, &event.raw);
        let RecordEnd::EofFlushed(tail) = end else {
            return TerminalDiagnostic::plain(original);
        };
        let last = event.raw.last();
        let data_tail = if last.is_some_and(|line| line.starts_with("data:")) {
            tail.as_slice()
        } else {
            &[]
        };
        let cut_data = self.matcher.has_partial_suffix(&event.data, data_tail);
        if cut_data || last.is_some_and(|line| self.matcher.has_partial_suffix(line, &tail)) {
            let data = if cut_data { "<redacted>" } else { &event.data };
            return TerminalDiagnostic::projected(&original, render(data, &["<redacted>".into()]));
        }
        TerminalDiagnostic::plain(original)
    }

    /// Metadata is visible on partials before the terminal arrives.
    pub(super) fn item(&self, mut item: Item) -> Item {
        if !self.matcher.is_configured() {
            return item;
        }
        match &mut item {
            Item::Event(AssistantMessageEvent::Error { error_message, .. }, classification) => {
                self.error(error_message, classification);
            }
            Item::Meta(
                Metadata::RawStopReason(text)
                | Metadata::ResponseId(text)
                | Metadata::ResponseModel(text)
                | Metadata::ProviderThinkingLevel(text),
            ) => self.matcher.redact_field(text),
            Item::Meta(Metadata::Diagnostic(diagnostic)) => self.diagnostic(diagnostic),
            Item::Replace(message) => self.message(message),
            Item::DeferredTerminal { message, event, .. } => {
                self.message(message);
                if let AssistantMessageEvent::Error { error_message, .. } = event {
                    self.matcher.redact_field(error_message);
                }
            }
            _ => {}
        }
        item
    }

    fn error(&self, text: &mut String, class: &mut Option<ErrorClassification>) {
        let original = text.clone();
        self.matcher.redact_field(text);
        if *text != original {
            class.get_or_insert_with(|| classify(&original));
        }
    }

    fn message(&self, message: &mut AssistantMessage) {
        if let Some(error) = &mut message.error_message {
            self.error(error, &mut message.error_classification);
        }
        for text in [
            &mut message.raw_stop_reason,
            &mut message.response_id,
            &mut message.response_model,
            &mut message.provider_thinking_level,
        ]
        .into_iter()
        .flatten()
        {
            self.matcher.redact_field(text);
        }
        for diagnostic in message.diagnostics.iter_mut().flatten() {
            self.diagnostic(diagnostic);
        }
    }

    fn diagnostic(&self, diagnostic: &mut AssistantMessageDiagnostic) {
        let transformations = diagnostic.kind == super::sender::INPUT_TRANSFORMATIONS;
        self.matcher.redact_field(&mut diagnostic.kind);
        if let Some(error) = &mut diagnostic.error {
            self.matcher.redact_field(&mut error.message);
            for text in [&mut error.name, &mut error.stack].into_iter().flatten() {
                self.matcher.redact_field(text);
            }
            match &mut error.code {
                Some(DiagnosticCode::Text(code)) => self.matcher.redact_field(code),
                Some(DiagnosticCode::Number(n))
                    if self
                        .matcher
                        .contains_form(&crate::text::js_number_to_string(*n))
                        || self.matcher.contains_form(&format!("{n:?}")) =>
                {
                    error.code = Some(DiagnosticCode::Text("<redacted>".into()));
                }
                _ => {}
            }
        }
        let Some(details) = &mut diagnostic.details else {
            return;
        };
        for value in details.values_mut() {
            // The adapter constructs each transformation record too.
            if transformations && let Value::Array(entries) = value {
                entries
                    .iter_mut()
                    .filter_map(Value::as_object_mut)
                    .flat_map(serde_json::Map::values_mut)
                    .for_each(|field| self.matcher.redact_json(field));
            } else {
                self.matcher.redact_json(value);
            }
        }
    }
}
