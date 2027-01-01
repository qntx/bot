//! Request-local display copies. Protocol decisions never consume these values.

use serde_json::Value;

use super::sender::{Item, Metadata};
use super::{AssistantMessageEvent, ErrorReason};
use crate::auth::redact::CredentialRedactor;
use crate::http::sse::{RecordEnd, SseEvent};
use crate::types::diagnostic::{AssistantMessageDiagnostic, DiagnosticCode, DiagnosticErrorInfo};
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
    display: String,
    classification: Option<ErrorClassification>,
}

/// Unstructured errors still need matching. Only this module can construct
/// a rendered diagnostic whose provider fields have already been checked.
pub(crate) enum ProviderFailure {
    Text(String),
    Rendered(TerminalDiagnostic),
}

impl From<String> for ProviderFailure {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

impl From<TerminalDiagnostic> for ProviderFailure {
    fn from(diagnostic: TerminalDiagnostic) -> Self {
        Self::Rendered(diagnostic)
    }
}

pub(super) fn classify(text: &str) -> ErrorClassification {
    ErrorClassification {
        retryable: crate::retry::retryable_error(text),
        overflow: crate::overflow::overflow_match(text),
    }
}

impl TerminalDiagnostic {
    /// An adapter-owned message that carries no provider bytes.
    pub(crate) fn fixed(display: &'static str) -> Self {
        Self::fixed_owned(display.to_owned())
    }

    /// An adapter-owned formatted message that carries no provider bytes.
    pub(crate) const fn fixed_owned(display: String) -> Self {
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

    pub(super) fn into_error(self, reason: ErrorReason) -> Item {
        Item::Event(
            AssistantMessageEvent::Error {
                reason,
                error_message: self.display,
            },
            self.classification,
        )
    }

    pub(super) fn into_strict_fallback(self) -> Item {
        let mut details = serde_json::Map::new();
        details.insert("reason".into(), Value::from("strict_tool_limits_exceeded"));
        Item::Meta(Metadata::Diagnostic(AssistantMessageDiagnostic {
            kind: "anthropic_strict_tools_fallback".into(),
            timestamp: super::accumulator::wall_ms(),
            error: Some(DiagnosticErrorInfo {
                message: self.display,
                name: None,
                stack: None,
                code: None,
            }),
            details: Some(details),
        }))
    }

    pub(super) fn into_thread_fallback(self, reason: String) -> Item {
        let mut details = serde_json::Map::new();
        details.insert("reason".into(), Value::from(reason));
        Item::Meta(Metadata::Diagnostic(AssistantMessageDiagnostic {
            kind: "anthropic_thread_fallback".into(),
            timestamp: super::accumulator::wall_ms(),
            error: Some(DiagnosticErrorInfo {
                message: self.display,
                name: None,
                stack: None,
                code: None,
            }),
            details: Some(details),
        }))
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

    /// Only provider fields participate in matching, never the adapter's
    /// labels, HTTP status codes or separators between fields.
    pub(crate) fn text_diagnostic(
        &self,
        render: impl Fn(&dyn Fn(&str) -> String) -> String,
    ) -> TerminalDiagnostic {
        TerminalDiagnostic::projected(
            &render(&str::to_owned),
            render(&|text| self.text(text.to_owned())),
        )
    }

    pub(crate) fn unhandled_stop(&self, reason: &str) -> TerminalDiagnostic {
        self.text_diagnostic(|field| format!("Unhandled stop reason: {}", field(reason)))
    }

    pub(crate) fn stopped_with(&self, reason: &str) -> TerminalDiagnostic {
        self.text_diagnostic(|field| format!("Provider stopped with: {}", field(reason)))
    }

    /// Render the SDK value for classification and scrub a separate JSON
    /// tree before JS number formatting or escaping can lose information.
    pub(crate) fn json_diagnostic<const N: usize>(
        &self,
        mut fields: [Value; N],
        render: impl Fn(&[Value; N]) -> Result<String, crate::json::JsonError>,
    ) -> Result<TerminalDiagnostic, String> {
        let original = render(&fields).map_err(|e| e.to_string())?;
        for field in &mut fields {
            self.matcher.redact_diagnostic_json(field);
        }
        let display = render(&fields).map_err(|e| e.to_string())?;
        Ok(TerminalDiagnostic::projected(&original, display))
    }

    /// Inspect both excerpts before adding diagnostic punctuation. A cut in
    /// the data is also visible in raw, even if followed by an SSE comment.
    pub(crate) fn sse_diagnostic(
        &self,
        event: &SseEvent,
        end: RecordEnd,
        render: impl Fn(&str, &str, &str) -> String,
    ) -> TerminalDiagnostic {
        let name = event.event.as_deref().unwrap_or_default();
        let raw = event.raw.join("\\n");
        let original = render(name, &event.data, &raw);
        let cut = |text: &str| end != RecordEnd::Delimiter && self.matcher.has_partial_suffix(text);
        let cut_data = cut(&event.data);
        let data = if cut_data {
            "<redacted>".into()
        } else {
            self.text(event.data.clone())
        };
        let raw = if cut_data || event.raw.last().is_some_and(|line| cut(line)) {
            "<redacted>".into()
        } else {
            self.text(raw)
        };
        TerminalDiagnostic::projected(&original, render(&self.text(name.to_owned()), &data, &raw))
    }

    pub(super) fn input_transformations(&self, mut transformations: Vec<Value>) -> Item {
        transformations
            .iter_mut()
            .filter_map(Value::as_object_mut)
            .flat_map(serde_json::Map::values_mut)
            .for_each(|field| self.matcher.redact_json(field));
        let mut details = serde_json::Map::new();
        details.insert(
            String::from("transformations"),
            Value::Array(transformations),
        );
        Item::Meta(Metadata::Diagnostic(AssistantMessageDiagnostic {
            kind: String::from("anthropic_input_transformations"),
            timestamp: super::accumulator::wall_ms(),
            error: None,
            details: Some(details),
        }))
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
        if class.is_some() {
            self.matcher.redact_field(text);
            return;
        }
        let original = text.clone();
        self.matcher.redact_field(text);
        if *text != original {
            *class = Some(classify(&original));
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
            self.matcher.redact_json(value);
        }
    }
}
