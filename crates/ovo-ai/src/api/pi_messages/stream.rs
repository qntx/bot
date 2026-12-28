//! pi-messages SSE transport and event conversion.

use std::time::Duration;

use futures::{Stream, StreamExt, TryStreamExt};
use serde::Deserialize;
use serde_json::{Map, Number, Value};
use tokio_util::sync::CancellationToken;

use super::{PiMessagesApi, PiMessagesOptions};
use crate::api::stream_support::{
    STREAM_CAPACITY, closed, header_pairs, initial_message, notify_response,
    on_provider_stream_event, send,
};
use crate::auth::redact::CredentialRedactor;
use crate::http::client::{SendError, custom_status_text, read_error_body};
use crate::http::sse::{EndOfStream, SseEvent, SseEventStream, SseStreamError};
use crate::http::url::redact_url_for_diagnostics;
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::provider::ChatApi;
use crate::stream::accumulator::wall_ms;
use crate::stream::{AssistantStream, AssistantStreamSender, DoneReason, ErrorReason, Metadata};
use crate::text::js_trim;
use crate::transcript::TranscriptContext;
use crate::types::content::{StopReason, TextContent, ThinkingContent, ToolCall};
use crate::types::diagnostic::{AssistantMessageDiagnostic, DiagnosticCode, DiagnosticErrorInfo};
use crate::types::model::Model;
use crate::types::usage::Usage;

/// Count the entire response body, including heartbeats discarded by the decoder.
const MAX_PI_MESSAGES_STREAM_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug)]
enum BodyError {
    Read(reqwest::Error),
    TooLarge,
}

fn response_events(
    response: reqwest::Response,
) -> impl Stream<Item = Result<SseEvent, LocalFailure>> {
    let mut remaining = MAX_PI_MESSAGES_STREAM_BYTES;
    let chunks = response.bytes_stream().flat_map(move |chunk| {
        // A terminal in the allowed prefix wins. Queue overflow after it
        // as an error, because EOF would flush a truncated record.
        let mut overflow = None;
        let accepted = chunk.map_err(BodyError::Read).map(|mut bytes| {
            if bytes.len() > remaining {
                bytes.truncate(remaining);
                overflow = Some(Err(BodyError::TooLarge));
            }
            remaining -= bytes.len();
            bytes
        });
        futures::stream::iter(std::iter::once(accepted).chain(overflow))
    });
    SseEventStream::new(chunks, EndOfStream::Flush).map_err(|error| {
        LocalFailure::new(match error {
            SseStreamError::Source(BodyError::TooLarge) => format!(
                "pi-messages response exceeded the {MAX_PI_MESSAGES_STREAM_BYTES} byte limit"
            ),
            SseStreamError::Source(BodyError::Read(error)) => {
                SseStreamError::Source(error).to_string()
            }
            SseStreamError::Limit(error) => error.to_string(),
        })
    })
}

impl ChatApi for PiMessagesApi {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.stream_with(
            model,
            context,
            PiMessagesOptions {
                base: options,
                ..PiMessagesOptions::default()
            },
        )
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        self.stream_with(model, context, PiMessagesOptions::from_simple(&options))
    }
}

impl PiMessagesApi {
    /// Stream one pi-messages request without retries. Unstructured diagnostic
    /// bodies preserve formatting through 8,192 UTF-16 units and append `…`
    /// on overflow. Credential echoes are checked before truncation.
    #[must_use]
    pub fn stream_with(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: PiMessagesOptions,
    ) -> AssistantStream {
        let api = self.clone();
        let initial = initial_message(model);
        let model = model.clone();
        AssistantStream::spawn(
            initial.clone(),
            STREAM_CAPACITY,
            move |mut sender| async move {
                let signal = options.base.signal.clone().unwrap_or_default();
                let outcome = tokio::select! {
                    biased;
                    () = signal.cancelled() => Err(LocalFailure::new("This operation was aborted")),
                    result = api.run(&model, &context, &options, &signal, &mut sender) => result,
                };
                finish_stream(sender, outcome, &model, signal.is_cancelled()).await;
            },
        )
        .unwrap_or_else(|error| AssistantStream::failed(initial, error.to_string()))
    }

    async fn run(
        &self,
        model: &Model,
        context: &TranscriptContext,
        options: &PiMessagesOptions,
        signal: &CancellationToken,
        sender: &mut AssistantStreamSender,
    ) -> Result<ServerTerminal, LocalFailure> {
        let request = self
            .prepare(model, context, options)
            .await
            .map_err(LocalFailure::new)?;
        if signal.is_cancelled() {
            return Err(LocalFailure::new("This operation was aborted"));
        }
        let timeout = options.base.timeout_ms.unwrap_or(60_000);
        let headers = byte_string_headers(&request.headers);
        sender.set_request_headers(&request.headers);
        let mut response = self
            .http
            .send_single(
                &request.url,
                &request.body.into(),
                &headers,
                Duration::from_millis(timeout),
                signal,
            )
            .await
            .map_err(transport_error)?;
        notify_response(&options.base, &response, model).await;
        let status = response.status();
        if !status.is_success() {
            let reason = custom_status_text(&response);
            let body = read_error_body(&mut response, signal)
                .await
                .map_err(transport_error)?;
            return Err(http_failure(
                status,
                reason.as_deref(),
                &body,
                model,
                &request.url,
                sender.redactor(),
            ));
        }
        if matches!(status.as_u16(), 204 | 205) {
            return Err(LocalFailure::new(format!(
                "{} response has no body",
                model.provider.as_str()
            )));
        }
        let mut events = response_events(response);
        let mut converter = EventConverter::default();
        while let Some(event) = events.try_next().await? {
            let data = match js_trim(&event.data) {
                "" | "[DONE]" => continue,
                data => data,
            };
            let raw: Value = crate::json::from_str(data)
                .map_err(|error| LocalFailure::new(error.to_string()))?;
            on_provider_stream_event(&options.base, &raw, model).await;
            if let Some(terminal) = converter
                .apply(&raw, sender)
                .await
                .map_err(LocalFailure::new)?
            {
                return Ok(terminal);
            }
        }
        Err(LocalFailure::new(format!(
            "{} stream ended without a terminal event",
            model.provider.as_str()
        )))
    }
}

/// Fetch sends one byte per UTF-16 code unit. Preparation has already
/// rejected units above 255, so the low byte is the complete value.
fn byte_string_headers(headers: &Map<String, Value>) -> Vec<(&str, Vec<u8>)> {
    header_pairs(headers)
        .into_iter()
        .map(|(name, value)| {
            let bytes = value
                .encode_utf16()
                .map(|unit| unit.to_le_bytes()[0])
                .collect();
            (name, bytes)
        })
        .collect()
}

fn transport_error(error: SendError) -> LocalFailure {
    LocalFailure::new(match error {
        SendError::InvalidProxy { .. } => String::from("Invalid proxy URL"),
        SendError::Aborted => String::from("This operation was aborted"),
        other => other.to_string(),
    })
}

enum ServerTerminal {
    Done(DoneReason),
    Error(ErrorReason, String),
}

/// Local failures replace the partial; server terminal records preserve it.
struct LocalFailure {
    message: String,
    diagnostic: Option<Box<AssistantMessageDiagnostic>>,
}

impl LocalFailure {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            diagnostic: None,
        }
    }
}

async fn finish_stream(
    sender: AssistantStreamSender,
    outcome: Result<ServerTerminal, LocalFailure>,
    model: &Model,
    aborted: bool,
) {
    let sent = match outcome {
        Ok(ServerTerminal::Done(reason)) => sender.done(reason).await,
        Ok(ServerTerminal::Error(reason, text)) => sender.error(reason, text).await,
        Err(failure) => {
            let reason = if aborted {
                ErrorReason::Aborted
            } else {
                ErrorReason::Error
            };
            let mut message = initial_message(model);
            message.stop_reason = StopReason::from(reason);
            message.error_message = Some(failure.message.clone());
            message.diagnostics = failure.diagnostic.map(|d| vec![*d]);
            sender
                .replace_then_error(message, reason, failure.message)
                .await
        }
    };
    sent.ok();
}

fn http_failure(
    status: reqwest::StatusCode,
    phrase: Option<&str>,
    body: &str,
    model: &Model,
    url: &str,
    redactor: &CredentialRedactor,
) -> LocalFailure {
    let status_text = phrase
        .or_else(|| status.canonical_reason())
        .unwrap_or_default();
    let status = status.as_u16();
    let parsed = crate::json::from_str::<Value>(body).unwrap_or_default();
    let error = parsed.get("error").filter(|v| v.is_object());
    let field = |name: &str| error?.get(name)?.as_str();
    let code = field("code");
    let suffix = field("message").unwrap_or(body);
    let code_suffix = code
        .filter(|s| !s.is_empty())
        .map_or_else(String::new, |s| format!(" ({s})"));
    let message = format!("{status} {status_text}: {suffix}{code_suffix}");
    let detail = error.map(|value| ("error", value.clone())).or_else(|| {
        redactor
            .diagnostic_body(body)
            .map(|text| ("body", text.into()))
    });
    let details = detail.map(|(key, value)| {
        Map::from_iter([
            ("version".into(), 1.into()),
            ("provider".into(), model.provider.as_str().into()),
            ("model".into(), model.id.as_str().into()),
            ("url".into(), redact_url_for_diagnostics(url).into()),
            ("status".into(), status.into()),
            ("statusText".into(), status_text.into()),
            (key.into(), value),
            ("timestampMs".into(), wall_ms().into()),
        ])
    });
    let diagnostic = AssistantMessageDiagnostic {
        kind: "pi_messages_response_failure".into(),
        timestamp: wall_ms(),
        error: Some(DiagnosticErrorInfo {
            name: Some("PiMessagesResponseError".into()),
            message: message.clone(),
            stack: None,
            code: code.map(|s| DiagnosticCode::Text(s.into())),
        }),
        details,
    };
    LocalFailure {
        message,
        diagnostic: Some(Box::new(diagnostic)),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
enum PiDoneReason {
    Stop,
    Length,
    ToolUse,
}

/// Preserve the wire representation of rewrite counts, including floats.
#[derive(Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct PiMessagesRewriteImpact {
    policy_id: String,
    policy_version: Number,
    changed: bool,
    token_count_change: Number,
    message_count_change: Number,
    system_prompt_changed: bool,
}

// Optional wire fields may be absent but not null.
fn present<'de, T: Deserialize<'de>, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TerminalFields {
    usage: Usage,
    #[serde(default, deserialize_with = "present")]
    response_id: Option<String>,
    #[serde(default, deserialize_with = "present")]
    response_model: Option<String>,
    #[serde(default, deserialize_with = "present")]
    provider_thinking_level: Option<String>,
    rewrite: Option<PiMessagesRewriteImpact>,
}

#[derive(Deserialize)]
#[serde(
    tag = "type",
    rename_all = "snake_case",
    rename_all_fields = "camelCase"
)]
enum Record {
    Start,
    TextStart,
    TextDelta {
        delta: String,
    },
    TextEnd {
        content: String,
        #[serde(default, deserialize_with = "present")]
        content_signature: Option<String>,
    },
    ThinkingStart,
    ThinkingDelta {
        delta: String,
    },
    ThinkingEnd {
        content: String,
        #[serde(default, deserialize_with = "present")]
        content_signature: Option<String>,
        #[serde(default, deserialize_with = "present")]
        redacted: Option<bool>,
    },
    ToolcallStart {
        id: String,
        tool_name: String,
    },
    ToolcallDelta {
        delta: String,
    },
    ToolcallEnd {
        tool_call: ToolCall,
    },
    Done {
        reason: PiDoneReason,
    },
    Error {
        reason: ErrorReason,
        #[serde(default, deserialize_with = "present")]
        error_message: Option<String>,
    },
}

impl Record {
    fn decode(raw: &Value) -> Result<(&str, Self), String> {
        // Serde also accepts positional arrays for structs and externally
        // tagged objects for unit variants. Neither is a pi wire record.
        if !raw.is_object() {
            return Err("pi-messages record must be a JSON object".into());
        }
        let tag = raw
            .get("type")
            .ok_or("missing field `type`")?
            .as_str()
            .ok_or("pi-messages field type must be a string")?;
        if tag == "toolcall_end" {
            let call = raw
                .get("toolCall")
                .ok_or("missing field `toolCall`")?
                .as_object()
                .ok_or("pi-messages toolCall must be a JSON object")?;
            if call.get("type").and_then(Value::as_str) != Some("toolCall") {
                return Err(
                    "pi-messages toolCall field type must be the string \"toolCall\"".into(),
                );
            }
        }
        if matches!(tag, "error" | "done") {
            if raw.get("reason").is_some_and(|v| !v.is_string()) {
                return Err("pi-messages field reason must be a string".into());
            }
            if let Some(key) = ["usage", "rewrite"]
                .into_iter()
                .find(|key| raw.get(key).is_some_and(|v| !v.is_object()))
            {
                return Err(format!("pi-messages {key} must be a JSON object"));
            }
        }
        Ok((tag, Self::deserialize(raw).map_err(|e| e.to_string())?))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Text,
    Thinking,
    ToolCall,
}

impl Kind {
    const fn name(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Thinking => "thinking",
            Self::ToolCall => "tool call",
        }
    }
}

#[derive(Default)]
struct EventConverter {
    started: bool,
    blocks: Vec<(Kind, bool)>,
}

impl EventConverter {
    async fn apply(
        &mut self,
        raw: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<Option<ServerTerminal>, String> {
        use Record::{
            Done, Error, Start, TextDelta, TextEnd, TextStart, ThinkingDelta, ThinkingEnd,
            ThinkingStart, ToolcallDelta, ToolcallEnd, ToolcallStart,
        };
        let (tag, event) = Record::decode(raw)?;
        let extra = matches!(event, Start | Done { .. } | Error { .. });
        if extra && raw.get("contentIndex").is_some() {
            self.index(raw, tag, false)?;
        }
        if !self.started && !matches!(event, Start) {
            return Err(format!("pi-messages {tag} event before the start event"));
        }
        let mut active = |kind, ending| self.active(raw, tag, kind, ending);
        match event {
            Start => {
                if self.started {
                    return Err("pi-messages start event repeated".into());
                }
                self.started = true;
                sender.start().await.map_err(|_| closed())?;
                return Ok(None);
            }
            Done { reason } => {
                Self::terminal(raw, sender).await?;
                return Ok(Some(ServerTerminal::Done(match reason {
                    PiDoneReason::Stop => DoneReason::Stop,
                    PiDoneReason::Length => DoneReason::Length,
                    PiDoneReason::ToolUse => DoneReason::ToolUse,
                })));
            }
            Error {
                reason,
                error_message,
            } => {
                Self::terminal(raw, sender).await?;
                return Ok(Some(ServerTerminal::Error(
                    reason,
                    error_message.unwrap_or_default(),
                )));
            }
            TextStart | ThinkingStart | ToolcallStart { .. } => {
                self.index(raw, tag, true)?;
                let kind = match event {
                    ToolcallStart { id, tool_name } => {
                        sender
                            .toolcall_start(ToolCall {
                                id,
                                name: tool_name,
                                arguments: Map::new(),
                                thought_signature: None,
                                namespace: None,
                                arguments_error: None,
                            })
                            .await
                            .map_err(|_| closed())?;
                        Kind::ToolCall
                    }
                    ThinkingStart => {
                        sender.thinking_start().await.map_err(|_| closed())?;
                        Kind::Thinking
                    }
                    _ => {
                        sender.text_start().await.map_err(|_| closed())?;
                        Kind::Text
                    }
                };
                self.blocks.push((kind, true));
                return Ok(None);
            }
            TextDelta { delta } => sender.text_delta(active(Kind::Text, false)?, &delta).await,
            ThinkingDelta { delta } => {
                sender
                    .thinking_delta(active(Kind::Thinking, false)?, &delta)
                    .await
            }
            ToolcallDelta { delta } => {
                sender
                    .toolcall_delta(active(Kind::ToolCall, false)?, &delta)
                    .await
            }
            TextEnd {
                content,
                content_signature,
            } => {
                sender
                    .text_end(
                        active(Kind::Text, true)?,
                        TextContent {
                            text: content,
                            text_signature: content_signature,
                        },
                    )
                    .await
            }
            ThinkingEnd {
                content,
                content_signature,
                redacted,
            } => {
                sender
                    .thinking_end(
                        active(Kind::Thinking, true)?,
                        ThinkingContent {
                            thinking: content,
                            thinking_signature: content_signature,
                            redacted,
                        },
                    )
                    .await
            }
            ToolcallEnd { tool_call } => {
                sender
                    .toolcall_end_direct(active(Kind::ToolCall, true)?, tool_call)
                    .await
            }
        }
        .map_err(|_| closed())?;
        Ok(None)
    }

    async fn terminal(raw: &Value, sender: &mut AssistantStreamSender) -> Result<(), String> {
        let fields = TerminalFields::deserialize(raw).map_err(|e| e.to_string())?;
        send(sender, Metadata::Usage(fields.usage)).await?;
        for field in [
            fields.response_id.map(Metadata::ResponseId),
            fields.response_model.map(Metadata::ResponseModel),
            fields
                .provider_thinking_level
                .map(Metadata::ProviderThinkingLevel),
        ]
        .into_iter()
        .flatten()
        {
            send(sender, field).await?;
        }
        if let Some(impact) = fields.rewrite {
            let details = serde_json::to_value(impact).map_err(|e| e.to_string())?;
            send(
                sender,
                Metadata::Diagnostic(AssistantMessageDiagnostic {
                    kind: "pi_messages_rewrite".into(),
                    timestamp: wall_ms(),
                    error: None,
                    details: details.as_object().cloned(),
                }),
            )
            .await?;
        }
        Ok(())
    }

    fn index(&self, raw: &Value, tag: &str, start: bool) -> Result<usize, String> {
        let field = raw.get("contentIndex");
        let limit = self.blocks.len() as f64;
        let Some(n) = field.and_then(Value::as_f64).filter(|n| {
            n.fract() == 0.0 && *n >= 0.0 && (if start { *n <= limit } else { *n < limit })
        }) else {
            let printed = match field {
                Some(value) => crate::json::to_string(value).map_err(|e| e.to_string())?,
                None => "undefined".into(),
            };
            return Err(format!(
                "Invalid contentIndex {printed} in pi-messages {tag} event"
            ));
        };
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "checked nonnegative integer bounded by the block vector length"
        )]
        let index = n as usize;
        if start && index != self.blocks.len() {
            return Err(format!(
                "pi-messages {tag} event repeats contentIndex {index}"
            ));
        }
        Ok(index)
    }

    fn active(
        &mut self,
        raw: &Value,
        tag: &str,
        kind: Kind,
        ending: bool,
    ) -> Result<usize, String> {
        let index = self.index(raw, tag, false)?;
        let Some((actual, open)) = self.blocks.get_mut(index) else {
            return Err(format!(
                "Invalid contentIndex {index} in pi-messages {tag} event"
            ));
        };
        let name = actual.name();
        if *actual != kind {
            return Err(format!(
                "pi-messages {tag} event at contentIndex {index} does not match the {name} block"
            ));
        }
        if !*open {
            return Err(format!(
                "pi-messages {tag} event at contentIndex {index} uses a closed {name} block"
            ));
        }
        *open = !ending;
        Ok(index)
    }
}
