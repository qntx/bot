//! Request-local display copies. Protocol decisions never consume these values.

use serde_json::Value;

use super::AssistantMessageEvent;
use super::sender::{Item, Metadata};
use crate::auth::redact::CredentialRedactor;
use crate::http::headers::ProviderHeaders;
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
    SdkResponse,
    Headers,
    Metadata,
}

impl EventPart {
    fn child(self, name: &str) -> Option<Self> {
        match (self, name) {
            (Self::Envelope, "message") => Some(Self::Message),
            (Self::Envelope, "delta" | "content_block") => Some(Self::Block),
            (Self::Envelope, "candidates") => Some(Self::Candidate),
            (Self::Candidate, "content") => Some(Self::Content),
            (Self::Content, "parts") | (Self::Message, "content") => Some(Self::Block),
            (
                Self::Block,
                "text" | "thinking" | "signature" | "data" | "input" | "partial_json"
                | "thoughtSignature" | "functionCall",
            ) => None,
            (_, "sdkHttpResponse") => Some(Self::SdkResponse),
            (Self::SdkResponse, "headers") => Some(Self::Headers),
            _ => Some(Self::Metadata),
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
    pub(crate) fn plain(display: String) -> Self {
        Self {
            display,
            classification: None,
        }
    }

    fn projected(original: String, display: String) -> Self {
        let classification = (original != display).then(|| classify(&original));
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
    pub(super) const fn offline() -> Self {
        Self {
            matcher: CredentialRedactor::unconfigured(),
            header_names: CredentialRedactor::unconfigured(),
        }
    }

    pub(super) fn provider(headers: &ProviderHeaders, proxy: Option<&url::Url>) -> Self {
        let mut matcher = CredentialRedactor::from(headers);
        matcher.add_proxy(proxy);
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
                for (mut key, mut entry) in std::mem::take(fields) {
                    if let Some(child) = part.child(&key) {
                        self.event_part(&mut entry, child);
                        if matches!(part, EventPart::Headers) {
                            self.header_names.redact_field(&mut key);
                        }
                        if matches!(child, EventPart::Metadata)
                            && !matches!(
                                (part, key.as_str()),
                                (
                                    EventPart::Envelope,
                                    "type"
                                        | "index"
                                        | "responseId"
                                        | "modelVersion"
                                        | "promptFeedback"
                                        | "usageMetadata"
                                        | "usage"
                                        | "input_transformations"
                                ) | (
                                    EventPart::Message,
                                    "id" | "model" | "usage" | "input_transformations"
                                ) | (EventPart::Block, "type" | "stop_reason" | "stop_details")
                                    | (EventPart::Candidate, "finishReason")
                            )
                        {
                            self.matcher.redact_field(&mut key);
                        }
                    }
                    fields.insert(key, entry);
                }
            }
            _ => self.matcher.redact_json(value),
        }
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
        Ok(TerminalDiagnostic::projected(original, display))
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
        if end == RecordEnd::EofFlushed {
            let cut_data = self.matcher.has_partial_suffix(&event.data);
            if cut_data
                || event
                    .raw
                    .last()
                    .is_some_and(|line| self.matcher.has_partial_suffix(line))
            {
                let data = if cut_data { "<redacted>" } else { &event.data };
                return TerminalDiagnostic::projected(
                    original,
                    render(data, &["<redacted>".into()]),
                );
            }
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
