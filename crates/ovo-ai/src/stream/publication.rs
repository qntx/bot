//! Request-local display copies. Protocol decisions never consume these values.

mod event;

pub(crate) use event::ProviderEvent;
use serde_json::Value;

use super::AssistantMessageEvent;
use super::sender::{Item, Metadata};
use crate::auth::redact::CredentialRedactor;
use crate::http::sse::{RecordEnd, SseEvent};
use crate::types::diagnostic::{AssistantMessageDiagnostic, DiagnosticCode};
use crate::types::message::{AssistantMessage, ErrorClassification};
use crate::types::usage::Usage;

#[derive(Debug)]
pub(crate) struct CredentialPublication {
    pub(super) matcher: CredentialRedactor,
    header_names: CredentialRedactor,
    verify_containers: bool,
    usage: Option<Box<PublishedUsage>>,
}

/// A replacement must retain the last accepted accounting snapshot, not
/// reset individual fields or invent a total after rejecting a new one.
#[derive(Debug, Default)]
struct PublishedUsage {
    last: Usage,
    reported: bool,
}

impl PublishedUsage {
    fn accept(&mut self, matcher: &CredentialRedactor, usage: Usage) -> bool {
        let counts = [
            Some(usage.input),
            Some(usage.output),
            Some(usage.total_tokens),
            Some(usage.cache_read),
            Some(usage.cache_write),
            usage.cache_write1h,
            usage.reasoning,
            usage.image_output,
        ];
        let cost = usage.cost;
        let costs = [
            cost.input,
            cost.output,
            cost.cache_read,
            cost.cache_write,
            cost.total,
        ];
        // Missing counts and costs are structural zeros. Withholding them
        // would publish the same zeros while discarding real accounting.
        let echo =
            |number: f64, debug: &str| number != 0.0 && matcher.matches_number(number, debug);
        if counts
            .into_iter()
            .flatten()
            .any(|n| echo(n as f64, &n.to_string()))
            || costs.into_iter().any(|n| echo(n, &format!("{n:?}")))
        {
            return false;
        }
        self.last = usage;
        true
    }

    // A stream can repeat the same contaminated snapshot on every chunk.
    fn report_once(&mut self) -> Option<Item> {
        if self.reported {
            return None;
        }
        self.reported = true;
        Some(Item::Meta(Metadata::Diagnostic(Self::diagnostic())))
    }

    fn diagnostic() -> AssistantMessageDiagnostic {
        AssistantMessageDiagnostic {
            kind: "provider_usage_withheld".into(),
            timestamp: super::accumulator::wall_ms(),
            error: None,
            details: None,
        }
    }
}

#[derive(Clone, Copy)]
enum RecordCut {
    Intact,
    Data,
    Raw,
}

/// A projected diagnostic has already crossed the credential boundary.
/// Its fixed syntax must not be matched as if it were provider input.
pub(crate) enum TerminalDiagnostic {
    Plain(String),
    Projected(ProjectedError),
}

/// Adapters cannot label arbitrary strings as already projected.
pub(crate) struct ProjectedError {
    pub(super) display: String,
    pub(super) classification: Option<ErrorClassification>,
}

pub(super) fn classify(text: &str) -> ErrorClassification {
    ErrorClassification {
        retryable: crate::retry::retryable_error(text),
        overflow: crate::overflow::overflow_match(text),
    }
}

impl From<String> for TerminalDiagnostic {
    fn from(text: String) -> Self {
        Self::Plain(text)
    }
}

impl TerminalDiagnostic {
    fn projected(original: &str, display: String) -> Self {
        let classification = (original != display).then(|| classify(original));
        Self::Projected(ProjectedError {
            display,
            classification,
        })
    }

    pub(crate) fn into_display(self) -> String {
        match self {
            Self::Plain(text) | Self::Projected(ProjectedError { display: text, .. }) => text,
        }
    }
}

impl CredentialPublication {
    pub(crate) const fn new(matcher: CredentialRedactor) -> Self {
        Self {
            matcher,
            header_names: CredentialRedactor::unconfigured(),
            verify_containers: false,
            usage: None,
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
        let usage = matcher.has_numeric_form().then(Box::default);
        Self {
            verify_containers: matcher.has_json_boundary(),
            matcher,
            header_names,
            usage,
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

    pub(crate) fn http_body(&self, text: &str) -> String {
        crate::http::error_body::display_body(&self.matcher, &Value::from(text))
            .unwrap_or_else(|error| error.to_string())
    }

    pub(crate) fn text(&self, mut text: String) -> String {
        self.matcher.redact_field(&mut text);
        text
    }

    /// The original Google synthetic SDK error classified an empty status.
    /// The Fetch reason phrase belongs only to its display copy.
    pub(crate) fn google_status(
        &self,
        body: &str,
        code: Option<u16>,
        status: &str,
    ) -> Result<TerminalDiagnostic, String> {
        let render = |message: &str, reason: &str| {
            crate::json::to_string(&serde_json::json!({"error": {
                "message": message, "code": code, "status": reason,
            }}))
            .map_err(|e| e.to_string())
        };
        let original = render(body, "")?;
        let display = render(&self.text(body.to_owned()), &self.text(status.to_owned()))?;
        Ok(TerminalDiagnostic::projected(&original, display))
    }

    /// Render the SDK value for classification and scrub a separate JSON
    /// tree before JS number formatting or escaping can lose information.
    pub(crate) fn json_diagnostic(
        &self,
        mut value: Value,
        render: impl Fn(&Value) -> Result<String, crate::json::JsonError>,
    ) -> Result<TerminalDiagnostic, String> {
        let original = render(&value).map_err(|e| e.to_string())?;
        self.redact_metadata(&mut value);
        let mut display = render(&value).map_err(|e| e.to_string())?;
        // Even clean leaves can join into a credential in the SDK display,
        // its serialized string payload or Debug. Never splice JSON syntax.
        if !self.matcher.safe_to_replay(&display) {
            display = "<redacted>".into();
        }
        Ok(TerminalDiagnostic::projected(&original, display))
    }

    /// Inspect the wire suffix before rendering parsed scalars or appending
    /// diagnostic punctuation. A trailing comment can hide the end of data.
    fn record_cut(&self, event: &SseEvent, end: &RecordEnd) -> RecordCut {
        let RecordEnd::EofFlushed(tail) = end else {
            return RecordCut::Intact;
        };
        let last = event.raw.last();
        let data_tail = if last.is_some_and(|line| line.starts_with("data:")) {
            tail.as_slice()
        } else {
            &[]
        };
        if self.matcher.has_partial_suffix(&event.data, data_tail) {
            RecordCut::Data
        } else if last.is_some_and(|line| self.matcher.has_partial_suffix(line, tail)) {
            RecordCut::Raw
        } else {
            RecordCut::Intact
        }
    }

    pub(crate) fn sse_diagnostic(
        &self,
        event: &SseEvent,
        end: &RecordEnd,
        render: impl Fn(&str, &[String]) -> String,
    ) -> TerminalDiagnostic {
        let original = render(&event.data, &event.raw);
        let data = match self.record_cut(event, end) {
            RecordCut::Intact => return TerminalDiagnostic::Plain(original),
            RecordCut::Data => "<redacted>",
            RecordCut::Raw => &event.data,
        };
        let display = self.text(render(data, &["<redacted>".into()]));
        TerminalDiagnostic::projected(&original, display)
    }

    /// Metadata is visible on partials before the terminal arrives.
    pub(super) fn item(&mut self, mut item: Item) -> Option<Item> {
        if !self.matcher.is_configured() {
            return Some(item);
        }
        match &mut item {
            Item::Event(AssistantMessageEvent::Error { error_message, .. }, classification) => {
                self.error(error_message, classification);
            }
            Item::Meta(Metadata::Usage(usage)) => {
                if let Some(state) = &mut self.usage
                    && !state.accept(&self.matcher, *usage)
                {
                    return state.report_once();
                }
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
        Some(item)
    }

    fn error(&self, text: &mut String, class: &mut Option<ErrorClassification>) {
        let original = text.clone();
        self.matcher.redact_field(text);
        if *text != original {
            class.get_or_insert_with(|| classify(&original));
        }
    }

    fn message(&mut self, message: &mut AssistantMessage) {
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
        if let Some(state) = &mut self.usage {
            state.reported = !state.accept(&self.matcher, message.usage);
            if state.reported {
                message.usage = state.last;
                message
                    .diagnostics
                    .get_or_insert_default()
                    .push(PublishedUsage::diagnostic());
            }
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
                    .for_each(|field| self.redact_metadata(field));
            } else {
                self.redact_metadata(value);
            }
        }
    }
}
