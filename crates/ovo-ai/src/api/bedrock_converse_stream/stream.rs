//! Bearer-token transport, AWS `EventStream` decoding and the Bedrock stream fold.

use std::collections::BTreeMap;
use std::sync::Arc;

use aws_smithy_eventstream::frame::{DecodedFrame, MessageFrameDecoder};
use aws_smithy_types::event_stream::Message;
use base64::Engine as _;
use bytes::{Buf, BytesMut};
use futures::StreamExt;
use indexmap::IndexMap;
use indexmap::map::Entry;
use secrecy::ExposeSecret;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::{BedrockOptions, prepare_payload};
use crate::api::stream_support::{
    STREAM_CAPACITY, closed, finish, header_pairs, initial_message, notify_response,
    request_policy, send,
};
use crate::auth::env::{Env, env_value};
use crate::auth::redact::{CredentialRedactor, Published};
use crate::cost::calculate_cost;
use crate::http::client::{ErrorBody, HttpClient, OVERFLOW, SendError, read_error_body};
use crate::http::error_body::{format_provider_error, normalize_provider_error};
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::provider::ChatApi;
use crate::stream::{AssistantStream, AssistantStreamSender, DoneReason, Metadata};
use crate::transcript::TranscriptContext;
use crate::types::content::{AssistantContentBlock, TextContent, ThinkingContent, ToolCall};
use crate::types::diagnostic::AssistantMessageDiagnostic;
use crate::types::model::Model;
use crate::types::usage::Usage;

/// The largest frame accepted before its bytes are retained: 16 MiB of
/// payload, 128 KiB of headers and 16 framing bytes.
const MAX_FRAME_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
const MAX_FRAME_HEADERS_BYTES: usize = 128 * 1024;
const FRAME_OVERHEAD_BYTES: usize = 16;
const MAX_FRAME_BYTES: usize =
    MAX_FRAME_PAYLOAD_BYTES + MAX_FRAME_HEADERS_BYTES + FRAME_OVERHEAD_BYTES;
const PRELUDE_BYTES: usize = 12;
const REDACTED_THINKING_PLACEHOLDER: &str = "[Reasoning redacted]";
const RETENTION_HINT: &str = " See https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html for supported data retention modes.";
const MAX_DIAGNOSTIC_VALUE_CHARS: usize = 200;
const MAX_OPEN_BLOCKS: usize = 1024;
const MAX_SIGNATURE_BYTES: usize = 16 * 1024 * 1024;

/// The bearer-transport `bedrock-converse-stream` chat API.
///
/// Bearer resolution uses the explicit [`BedrockOptions::bearer_token`], then
/// the resolved request API key, then `AWS_BEARER_TOKEN_BEDROCK` from scoped
/// options before the injected ambient environment. Missing credentials fail
/// before dispatch. Callers cannot override `authorization`, `host` or
/// `x-amz-*` headers. Redirects are refused. Errors and diagnostics follow
/// the [HTTP disclosure rules](AssistantStreamSender).
///
/// AWS `EventStream` frames are decoded incrementally with checksum validation
/// and bounded at 16 MiB of payload plus 128 KiB of headers and 16 framing
/// bytes. Text, tool calls and reasoning can interleave across at most 1024
/// open blocks; signed and redacted reasoning share a 16 MiB response budget,
/// counted in UTF-8 and decoded bytes respectively and including closed
/// blocks. Unknown events are skipped. A union whose only member is unknown
/// keeps the SDK's `$unknown` representation, a recognized member wins a
/// mixed union, and multiple unknown members alone yield `{}`. Provider hooks
/// receive modeled events before folding, with canonical padded base64 for
/// binary members. Images, tool results and traces reach the hook without
/// creating assistant blocks. Signatures become available at block stop or
/// stream settlement. Cancellation interrupts pending hooks and reads,
/// retains accepted partials and ends as `aborted`; cache-aware usage is
/// still read after the raw stop reason arrives, and only failures carry
/// `bedrock_response_failure` diagnostics.
#[derive(Clone)]
pub struct BedrockConverseStreamApi {
    http: Arc<HttpClient>,
    env: Arc<dyn Env>,
}

impl std::fmt::Debug for BedrockConverseStreamApi {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BedrockConverseStreamApi")
            .field("http", &self.http)
            .finish_non_exhaustive()
    }
}

impl BedrockConverseStreamApi {
    /// An adapter sending requests through the shared `http` pool, with `env`
    /// as the injected ambient environment for bearer resolution.
    #[must_use]
    pub fn new(http: Arc<HttpClient>, env: Arc<dyn Env>) -> Self {
        Self { http, env }
    }

    /// `stream` with Bedrock-specific options.
    #[must_use]
    pub fn stream_with(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: BedrockOptions,
    ) -> AssistantStream {
        let api = self.clone();
        let initial = initial_message(model);
        let fallback = initial.clone();
        let model = model.clone();
        AssistantStream::spawn(initial, STREAM_CAPACITY, move |mut sender| async move {
            let signal = options.base.signal.clone().unwrap_or_default();
            let outcome = api
                .run(&model, &context, &options, &signal, &mut sender)
                .await;
            publish(sender, outcome).await;
        })
        .unwrap_or_else(|error| AssistantStream::failed(fallback, error.to_string()))
    }

    async fn run(
        &self,
        model: &Model,
        context: &TranscriptContext,
        options: &BedrockOptions,
        signal: &CancellationToken,
        sender: &mut AssistantStreamSender,
    ) -> Result<DoneReason, Exit> {
        if signal.is_cancelled() {
            return Err(Exit::Aborted);
        }
        let bearer = resolve_bearer(options, self.env.as_ref()).ok_or_else(|| {
            BedrockStreamError::plain("No Bedrock bearer token for provider: amazon-bedrock")
        })?;
        let headers =
            crate::auth::redact::checked_headers(request_headers(&bearer, &options.base, model))
                .map_err(|error| BedrockStreamError::plain(error.to_string()))?;
        sender.set_request_headers(&headers);
        let payload = wait(
            signal,
            prepare_payload(model, context, options, self.env.as_ref(), false),
        )
        .await?
        .map_err(|error| BedrockStreamError::plain(error.to_string()))?;
        let url = format!("{}{}", model.base_url.trim_end_matches('/'), payload.path);
        let mut response = self
            .http
            .send_single(
                &url,
                &bytes::Bytes::from(payload.body),
                &header_pairs(&headers),
                request_policy(&options.base).timeout,
                signal,
            )
            .await
            .map_err(transport_exit)?;
        wait(signal, notify_response(&options.base, &response, model)).await?;
        let request_id = ["x-amzn-requestid", "x-amzn-request-id", "x-amz-request-id"]
            .iter()
            .find_map(|name| response.headers().get(*name))
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        if !response.status().is_success() {
            let error_body = read_error_body(&mut response, signal)
                .await
                .map_err(transport_exit)?;
            return Err(http_error(
                response.status().as_u16(),
                &error_body,
                request_id.as_deref(),
                response
                    .headers()
                    .get("x-amzn-errortype")
                    .and_then(|value| value.to_str().ok()),
                sender.redactor(),
            )
            .into());
        }

        let mut state = FoldState::new(model);
        let call = StreamFoldContext {
            base: &options.base,
            signal,
            response_request_id: request_id.as_deref(),
        };
        let result = read_response_stream(response, &mut state, &call, sender).await;
        state.flush_thinking(sender).await?;
        if signal.is_cancelled() {
            return Err(Exit::Aborted);
        }
        let mut outcome = result.and_then(|()| state.settle().map_err(Exit::from));
        if let Err(Exit::Failed(error)) = &mut outcome
            && error.diagnostic.is_none()
            && let Some(id) = request_id.as_deref()
        {
            let ([id], _) = sender.redactor().publish([id], Value::Null);
            error.diagnostic = failure_diagnostic(None, None, id);
            if error
                .diagnostic
                .as_ref()
                .is_some_and(|d| d.details.is_none())
            {
                error.message = "<redacted>".into();
            }
        }
        outcome
    }
}

impl ChatApi for BedrockConverseStreamApi {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.stream_with(
            model,
            context,
            BedrockOptions {
                base: options,
                ..BedrockOptions::default()
            },
        )
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        let options = BedrockOptions::from_simple(model, &context, &options);
        self.stream_with(model, context, options)
    }
}

/// One terminal stream failure plus the diagnostic metadata pi attaches in
/// its catch path.
struct BedrockStreamError {
    message: String,
    diagnostic: Option<Box<AssistantMessageDiagnostic>>,
}

impl BedrockStreamError {
    fn plain(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            diagnostic: None,
        }
    }
}

enum Exit {
    Aborted,
    Failed(BedrockStreamError),
}

impl From<BedrockStreamError> for Exit {
    fn from(error: BedrockStreamError) -> Self {
        Self::Failed(error)
    }
}

async fn publish(mut sender: AssistantStreamSender, outcome: Result<DoneReason, Exit>) {
    match outcome {
        Err(Exit::Aborted) => finish(sender, Err("Request aborted".into()), true).await,
        Err(Exit::Failed(error)) => {
            if let Some(diagnostic) = error.diagnostic
                && sender
                    .metadata(Metadata::Diagnostic(*diagnostic))
                    .await
                    .is_err()
            {
                return;
            }
            finish(sender, Err(error.message), false).await;
        }
        Ok(reason) => finish(sender, Ok(reason), false).await,
    }
}

fn transport_exit(error: SendError) -> Exit {
    match error {
        SendError::Aborted => Exit::Aborted,
        error => {
            BedrockStreamError::plain(crate::http::error_body::with_cause_detail(&error)).into()
        }
    }
}

// Only race external waits. Once a hook accepts an event, finish its bounded
// channel writes before observing cancellation again.
async fn wait<T>(signal: &CancellationToken, work: impl Future<Output = T>) -> Result<T, Exit> {
    tokio::select! {
        biased;
        () = signal.cancelled() => Err(Exit::Aborted),
        result = work => if signal.is_cancelled() { Err(Exit::Aborted) } else { Ok(result) },
    }
}

async fn read_response_stream(
    response: reqwest::Response,
    state: &mut FoldState<'_>,
    call: &StreamFoldContext<'_>,
    sender: &mut AssistantStreamSender,
) -> Result<(), Exit> {
    let mut frames = EventStreamFrames::default();
    let mut bytes = response.bytes_stream();
    while let Some(chunk) = wait(call.signal, bytes.next()).await? {
        let chunk = chunk.map_err(|error| BedrockStreamError::plain(error.to_string()))?;
        frames.push(&chunk);
        while let Some(frame) = frames.next_item()? {
            let event = match decode_message(&frame).map_err(|error| {
                frame_failure(error, &frame, call.response_request_id, sender.redactor())
            })? {
                FrameItem::Skip => continue,
                FrameItem::Exception(exception) => {
                    return Err(stream_exception_error(
                        exception,
                        call.response_request_id,
                        sender.redactor(),
                    )
                    .into());
                }
                FrameItem::Event(event) => event,
            };
            if call.signal.is_cancelled() {
                return Err(Exit::Aborted);
            }
            if let Some(hook) = &call.base.on_provider_stream_event {
                let value = serde_json::to_value(&event)
                    .map_err(|error| malformed_wire(error.to_string()))?;
                wait(call.signal, hook(&value, state.model)).await?;
            }
            state
                .fold_event(event, call.response_request_id, sender)
                .await?;
        }
    }
    frames.finish()?;
    Ok(())
}

/// Decode failures can quote any field, even before an exception exists.
fn frame_failure(
    mut error: BedrockStreamError,
    frame: &Message,
    request_id: Option<&str>,
    redactor: &CredentialRedactor,
) -> BedrockStreamError {
    let payload = std::str::from_utf8(frame.payload()).unwrap_or_default();
    let data = crate::json::from_str(payload).unwrap_or_else(|_| Value::from(payload));
    let mut sources: Vec<_> = frame
        .headers()
        .iter()
        .filter_map(|h| Some(Value::from(h.value().as_string().ok()?.as_str())))
        .collect();
    match data {
        Value::Object(fields) => sources.extend(fields.into_values()),
        other => sources.push(other),
    }
    let ([message, id], _) = redactor.publish(
        [&error.message, request_id.unwrap_or_default()],
        Value::Array(sources),
    );
    error.message = message.text();
    error.diagnostic = failure_diagnostic(None, None, id);
    error
}

/// Resolve the bearer at the start of every attempt: explicit Bedrock token,
/// then the resolved API key, then `AWS_BEARER_TOKEN_BEDROCK` through the
/// scoped and injected environments.
fn resolve_bearer(options: &BedrockOptions, ambient: &dyn Env) -> Option<secrecy::SecretString> {
    if let Some(token) = &options.bearer_token
        && !token.expose_secret().is_empty()
    {
        return Some(token.clone());
    }
    if let Some(key) = &options.base.api_key
        && !key.expose_secret().is_empty()
    {
        return Some(key.clone());
    }
    env_value(
        "AWS_BEARER_TOKEN_BEDROCK",
        options.base.env.as_ref(),
        ambient,
    )
    .map(secrecy::SecretString::from)
}

/// Headers owned by the bearer transport. Caller headers cannot overwrite
/// authorization, host or `x-amz-*`, matching pi's middleware.
fn request_headers(
    bearer: &secrecy::SecretString,
    base: &StreamOptions,
    model: &Model,
) -> Map<String, Value> {
    let target = crate::identity::ClientIdentityTarget {
        provider: model.provider.as_str().to_owned(),
        base_url: model.base_url.clone(),
    };
    let mut identity = Map::new();
    for (name, value) in crate::identity::get_identity_headers(
        &target,
        base.identity.as_ref(),
        crate::identity::OVO_PRODUCT,
        crate::identity::OVO_VERSION,
    ) {
        identity.insert(name, Value::from(value));
    }
    let mut merged: Map<String, Value> =
        crate::http::headers::provider_headers_to_record(&[Some(&identity), base.headers.as_ref()])
            .unwrap_or_default()
            .into_iter()
            .filter(|(name, _)| !is_reserved_header(name))
            .collect();
    merged.insert(
        "authorization".into(),
        Value::from(format!("Bearer {}", bearer.expose_secret())),
    );
    merged
}

fn is_reserved_header(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "authorization" || lower == "host" || lower.starts_with("x-amz-")
}

/// Incremental frame input. Advertised total, header and payload lengths are
/// checked as soon as their prelude bytes arrive, before the frame can make
/// the accumulation buffer grow.
struct EventStreamFrames {
    buffer: BytesMut,
    decoder: MessageFrameDecoder,
    frame_started: bool,
}

impl Default for EventStreamFrames {
    fn default() -> Self {
        Self {
            buffer: BytesMut::new(),
            decoder: MessageFrameDecoder::new(),
            frame_started: false,
        }
    }
}

impl EventStreamFrames {
    fn push(&mut self, chunk: &[u8]) {
        self.buffer.extend_from_slice(chunk);
    }

    fn next_item(&mut self) -> Result<Option<Message>, BedrockStreamError> {
        if !self.frame_started
            && let Some(prefix) = self.buffer.first_chunk::<4>()
        {
            let advertised = u32::from_be_bytes(*prefix) as usize;
            if advertised > MAX_FRAME_BYTES {
                return Err(BedrockStreamError::plain(format!(
                    "Bedrock event frame length {advertised} exceeds the {MAX_FRAME_BYTES} byte limit"
                )));
            }
        }
        if !self.frame_started
            && let Some(prefix) = self.buffer.first_chunk::<8>()
        {
            let headers = u32::from_be_bytes([prefix[4], prefix[5], prefix[6], prefix[7]]) as usize;
            let advertised =
                u32::from_be_bytes([prefix[0], prefix[1], prefix[2], prefix[3]]) as usize;
            if headers > MAX_FRAME_HEADERS_BYTES {
                return Err(BedrockStreamError::plain(format!(
                    "Bedrock event frame header length {headers} exceeds the {MAX_FRAME_HEADERS_BYTES} byte limit"
                )));
            }
            let payload = advertised.saturating_sub(headers.saturating_add(FRAME_OVERHEAD_BYTES));
            if payload > MAX_FRAME_PAYLOAD_BYTES {
                return Err(BedrockStreamError::plain(format!(
                    "Bedrock event frame payload length {payload} exceeds the {MAX_FRAME_PAYLOAD_BYTES} byte limit"
                )));
            }
        }
        let can_start = !self.frame_started && self.buffer.remaining() >= PRELUDE_BYTES;
        let decoded = self
            .decoder
            .decode_frame(&mut self.buffer)
            .map_err(|error| BedrockStreamError::plain(error.to_string()))?;
        match decoded {
            DecodedFrame::Incomplete => {
                self.frame_started |= can_start;
                Ok(None)
            }
            DecodedFrame::Complete(message) => {
                self.frame_started = false;
                Ok(Some(message))
            }
        }
    }

    fn finish(&self) -> Result<(), BedrockStreamError> {
        if self.frame_started || !self.buffer.is_empty() {
            return Err(BedrockStreamError::plain(
                "Bedrock event stream ended in a truncated frame",
            ));
        }
        Ok(())
    }
}

/// A typed stream event decoded once at the wire boundary, an exception item
/// thrown by the SDK unmarshaller, or an unmodeled event the SDK skips.
enum FrameItem {
    Event(BedrockEvent),
    Exception(StreamException),
    Skip,
}

// Smithy keeps unclaimed fields only on the structure that carries a string tag.
// Serde flatten and the manual decoders both supply only the remaining fields.
#[derive(Serialize, Deserialize)]
#[serde(from = "Map<String, Value>")]
struct TaggedFields(Option<Box<Map<String, Value>>>);

impl From<Map<String, Value>> for TaggedFields {
    fn from(fields: Map<String, Value>) -> Self {
        Self(
            fields
                .get("__type")
                .is_some_and(Value::is_string)
                .then(|| Box::new(fields)),
        )
    }
}

macro_rules! wire_struct {
    ($name:ident { $($field:ident: $ty:ty),* $(,)? }) => {
        #[derive(Serialize, Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct $name {
            $(
                #[serde(skip_serializing_if = "Option::is_none")]
                $field: Option<$ty>,
            )*
            #[serde(flatten)]
            extra: TaggedFields,
        }
    };
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase", rename_all_fields = "camelCase")]
enum BedrockEvent {
    MessageStart {
        role: String,
        #[serde(flatten)]
        extra: TaggedFields,
    },
    ContentBlockStart {
        #[serde(skip_serializing_if = "Option::is_none")]
        start: Option<WireUnion<WireStart>>,
        content_block_index: usize,
        #[serde(flatten)]
        extra: TaggedFields,
    },
    ContentBlockDelta {
        #[serde(skip_serializing_if = "Option::is_none")]
        delta: Option<WireUnion<WireDelta>>,
        content_block_index: usize,
        #[serde(flatten)]
        extra: TaggedFields,
    },
    ContentBlockStop {
        content_block_index: usize,
        #[serde(flatten)]
        extra: TaggedFields,
    },
    MessageStop {
        stop_reason: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        additional_model_response_fields: Option<Value>,
        #[serde(flatten)]
        extra: TaggedFields,
    },
    Metadata {
        #[serde(skip_serializing_if = "Option::is_none")]
        usage: Option<WireUsage>,
        #[serde(skip_serializing_if = "Option::is_none")]
        metrics: Option<Metrics>,
        #[serde(skip_serializing_if = "Option::is_none")]
        trace: Option<Box<StreamTrace>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        performance_config: Option<PerformanceConfig>,
        #[serde(skip_serializing_if = "Option::is_none")]
        service_tier: Option<ServiceTier>,
        #[serde(flatten)]
        extra: TaggedFields,
    },
}

#[derive(Serialize)]
#[serde(untagged)]
enum WireUnion<T> {
    Known(T),
    Other {
        #[serde(rename = "$unknown", skip_serializing_if = "Option::is_none")]
        member: Option<(String, Value)>,
    },
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
enum WireStart {
    ToolUse(WireToolUseStart),
    Image {
        #[serde(skip_serializing_if = "Option::is_none")]
        format: Option<String>,
        #[serde(flatten)]
        extra: TaggedFields,
    },
    ToolResult(ToolResultStart),
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireToolUseStart {
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_use_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    r#type: Option<String>,
    #[serde(flatten)]
    extra: TaggedFields,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
enum WireDelta {
    Text(String),
    ToolUse {
        #[serde(skip_serializing_if = "Option::is_none")]
        input: Option<String>,
        #[serde(flatten)]
        extra: TaggedFields,
    },
    ReasoningContent(WireUnion<Reasoning>),
    Citation(Citation),
    Image {
        #[serde(skip_serializing_if = "Option::is_none")]
        source: Option<WireUnion<ImageSource>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<ImageError>,
        #[serde(flatten)]
        extra: TaggedFields,
    },
    ToolResult(Vec<WireUnion<ToolResultDelta>>),
}

wire_struct!(ToolResultStart {
    tool_use_id: String,
    r#type: String,
    status: String,
});

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
enum ToolResultDelta {
    Text(String),
    Json(Value),
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
enum ImageSource {
    Bytes(#[serde(serialize_with = "serialize_blob")] Vec<u8>),
    S3Location(S3Location),
}

wire_struct!(S3Location {
    uri: String,
    bucket_owner: String,
});

wire_struct!(ImageError { message: String });

wire_struct!(StreamTrace {
    guardrail: GuardrailTrace,
    prompt_router: PromptRouterTrace,
});

wire_struct!(GuardrailTrace {
    model_output: Vec<String>,
    input_assessment: BTreeMap<String, GuardrailAssessment>,
    output_assessments: BTreeMap<String, Vec<GuardrailAssessment>>,
    action_reason: String,
});

wire_struct!(GuardrailAssessment {
    invocation_metrics: Box<InvocationMetrics>,
    applied_guardrail_details: Box<AppliedGuardrailDetails>,
    topic_policy: TopicPolicy,
    content_policy: ContentPolicy,
    word_policy: WordPolicy,
    sensitive_information_policy: SensitiveInformationPolicy,
    contextual_grounding_policy: ContextualGroundingPolicy,
    automated_reasoning_policy: AutomatedReasoningPolicy,
});
wire_struct!(TopicPolicy { topics: Vec<Topic> });
wire_struct!(Topic {
    name: String,
    r#type: String,
    action: String,
    detected: bool
});
wire_struct!(ContentPolicy { filters: Vec<ContentFilter> });
wire_struct!(ContentFilter {
    r#type: String,
    confidence: String,
    action: String,
    filter_strength: String,
    detected: bool,
});
wire_struct!(WordPolicy {
    custom_words: Vec<CustomWord>,
    managed_word_lists: Vec<ManagedWord>,
});
wire_struct!(CustomWord {
    r#match: String,
    action: String,
    detected: bool
});
wire_struct!(ManagedWord {
    r#match: String,
    r#type: String,
    action: String,
    detected: bool
});
wire_struct!(SensitiveInformationPolicy {
    pii_entities: Vec<PiiEntity>,
    regexes: Vec<RegexFilter>,
});
wire_struct!(PiiEntity {
    r#match: String,
    r#type: String,
    action: String,
    detected: bool
});
wire_struct!(RegexFilter {
    action: String,
    name: String,
    r#match: String,
    regex: String,
    detected: bool,
});
wire_struct!(ContextualGroundingPolicy { filters: Vec<GroundingFilter> });
wire_struct!(GroundingFilter {
    r#type: String,
    threshold: f64,
    score: f64,
    action: String,
    detected: bool,
});
wire_struct!(InvocationMetrics {
    guardrail_processing_latency: u64,
    usage: GuardrailUsage,
    guardrail_coverage: GuardrailCoverage,
});
wire_struct!(GuardrailUsage {
    topic_policy_units: u64,
    content_policy_units: u64,
    word_policy_units: u64,
    sensitive_information_policy_units: u64,
    sensitive_information_policy_free_units: u64,
    contextual_grounding_policy_units: u64,
    content_policy_image_units: u64,
    automated_reasoning_policy_units: u64,
    automated_reasoning_policies: u64,
});
wire_struct!(GuardrailCoverage {
    text_characters: Coverage,
    images: Coverage
});
wire_struct!(Coverage {
    guarded: u64,
    total: u64
});
wire_struct!(AppliedGuardrailDetails {
    guardrail_id: String,
    guardrail_version: String,
    guardrail_arn: String,
    guardrail_origin: Vec<String>,
    guardrail_ownership: String,
});

wire_struct!(AutomatedReasoningPolicy { findings: Vec<WireUnion<Finding>> });
wire_struct!(Statement {
    logic: String,
    natural_language: String
});
wire_struct!(TextReference { text: String });
wire_struct!(Translation {
    premises: Vec<Statement>,
    claims: Vec<Statement>,
    untranslated_premises: Vec<TextReference>,
    untranslated_claims: Vec<TextReference>,
    confidence: f64,
});
wire_struct!(Scenario { statements: Vec<Statement> });
wire_struct!(Rule {
    identifier: String,
    policy_version_arn: String
});
wire_struct!(LogicWarning {
    r#type: String,
    premises: Vec<Statement>,
    claims: Vec<Statement>,
});
wire_struct!(ValidFinding {
    translation: Translation,
    claims_true_scenario: Scenario,
    supporting_rules: Vec<Rule>,
    logic_warning: LogicWarning,
});
wire_struct!(Contradiction {
    translation: Translation,
    contradicting_rules: Vec<Rule>,
    logic_warning: LogicWarning,
});
wire_struct!(SatisfiableFinding {
    translation: Translation,
    claims_true_scenario: Scenario,
    claims_false_scenario: Scenario,
    logic_warning: LogicWarning,
});
wire_struct!(TranslationOption { translations: Vec<Translation> });
wire_struct!(AmbiguousFinding {
    options: Vec<TranslationOption>,
    difference_scenarios: Vec<Scenario>,
});
wire_struct!(EmptyFinding {});

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
enum Finding {
    Valid(Box<ValidFinding>),
    Invalid(Box<Contradiction>),
    Satisfiable(Box<SatisfiableFinding>),
    Impossible(Box<Contradiction>),
    TranslationAmbiguous(Box<AmbiguousFinding>),
    TooComplex(EmptyFinding),
    NoTranslations(EmptyFinding),
}

impl<'de> Deserialize<'de> for WireUnion<Finding> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut value = Value::deserialize(deserializer)?;
        union(&mut value, "finding", |key, value| {
            Ok(Some(match key {
                "valid" => Finding::Valid(field(key, value)?),
                "invalid" => Finding::Invalid(field(key, value)?),
                "satisfiable" => Finding::Satisfiable(field(key, value)?),
                "impossible" => Finding::Impossible(field(key, value)?),
                "translationAmbiguous" => Finding::TranslationAmbiguous(field(key, value)?),
                "tooComplex" => Finding::TooComplex(field(key, value)?),
                "noTranslations" => Finding::NoTranslations(field(key, value)?),
                _ => return Ok(None),
            }))
        })
        .map_err(|error| serde::de::Error::custom(error.message))
    }
}

wire_struct!(PromptRouterTrace {
    invoked_model_id: String,
});

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
enum Reasoning {
    Text(String),
    Signature(String),
    RedactedContent(#[serde(serialize_with = "serialize_blob")] Vec<u8>),
}

fn serialize_blob<S: serde::Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&base64::engine::general_purpose::STANDARD.encode(bytes))
}

wire_struct!(Metrics { latency_ms: u64 });

wire_struct!(PerformanceConfig { latency: String });

wire_struct!(ServiceTier { r#type: String });

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Citation {
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_content: Option<Vec<CitationSource>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    location: Option<WireUnion<CitationLocation>>,
    #[serde(flatten)]
    extra: TaggedFields,
}

wire_struct!(CitationSource { text: String });

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
enum CitationLocation {
    Web(WebLocation),
    DocumentChar(DocumentRange),
    DocumentChunk(DocumentRange),
    DocumentPage(DocumentRange),
    SearchResultLocation(SearchRange),
}

wire_struct!(WebLocation {
    url: String,
    domain: String,
});

wire_struct!(SearchRange {
    search_result_index: u64,
    start: u64,
    end: u64,
});

wire_struct!(DocumentRange {
    document_index: u64,
    start: u64,
    end: u64,
});

#[derive(Serialize)]
struct WireUsage {
    #[serde(rename = "inputTokens", skip_serializing_if = "Option::is_none")]
    input: Option<u64>,
    #[serde(rename = "outputTokens", skip_serializing_if = "Option::is_none")]
    output: Option<u64>,
    #[serde(rename = "totalTokens", skip_serializing_if = "Option::is_none")]
    total: Option<u64>,
    #[serde(
        rename = "cacheReadInputTokens",
        skip_serializing_if = "Option::is_none"
    )]
    cache_read: Option<u64>,
    #[serde(
        rename = "cacheWriteInputTokens",
        skip_serializing_if = "Option::is_none"
    )]
    cache_write: Option<u64>,
    #[serde(rename = "cacheDetails", skip_serializing_if = "Option::is_none")]
    cache_details: Option<Vec<WireCacheDetail>>,
    #[serde(flatten)]
    extra: TaggedFields,
}

#[derive(Serialize)]
struct WireCacheDetail {
    #[serde(skip_serializing_if = "Option::is_none")]
    ttl: Option<String>,
    #[serde(rename = "inputTokens", skip_serializing_if = "Option::is_none")]
    input_tokens: Option<u64>,
    #[serde(flatten)]
    extra: TaggedFields,
}

enum StreamException {
    Modeled {
        code: &'static str,
        message: Option<String>,
    },
    Unknown {
        error_type: String,
        payload: Value,
    },
    Error {
        code: String,
        message: Option<String>,
    },
}

fn malformed_wire(detail: impl Into<String>) -> BedrockStreamError {
    BedrockStreamError::plain(format!("Malformed Bedrock event stream: {}", detail.into()))
}

/// Decode one binary frame into the SDK union shape `{eventType: payload}`.
/// Unmodeled events never reach the provider hook, as in the SDK union.
fn decode_message(message: &Message) -> Result<FrameItem, BedrockStreamError> {
    let mut message_type = None;
    let mut error_code = None;
    let mut error_message = None;
    for header in message.headers() {
        let Ok(value) = header.value().as_string() else {
            continue;
        };
        let value = value.as_str().to_owned();
        match header.name().as_str() {
            ":message-type" => message_type = Some(value),
            ":error-code" => error_code = Some(value),
            ":error-message" => error_message = Some(value),
            _ => {}
        }
    }
    if message_type.as_deref() == Some("error") {
        let code = error_code.ok_or_else(|| malformed_wire("error frame without :error-code"))?;
        return Ok(FrameItem::Exception(StreamException::Error {
            code,
            message: error_message,
        }));
    }
    let parsed = aws_smithy_eventstream::smithy::parse_response_headers(message)
        .map_err(|error| malformed_wire(error.to_string()))?;
    let kind = parsed.smithy_type.as_str();
    let payload = || -> Result<Map<String, Value>, BedrockStreamError> {
        if message.payload().is_empty() {
            return Ok(Map::new());
        }
        let text = std::str::from_utf8(message.payload())
            .map_err(|error| malformed_wire(format!("payload is not UTF-8: {error}")))?;
        crate::json::from_str(text)
            .map_err(|error| malformed_wire(format!("invalid {kind} payload: {error}")))
    };
    if parsed.message_type.as_str() == "exception" {
        return Ok(FrameItem::Exception(parse_exception(kind, payload()?)));
    }

    let event = match kind {
        "messageStart" => {
            let mut object = payload()?;
            BedrockEvent::MessageStart {
                role: required_string(&mut object, "role", "messageStart.role")?,
                extra: object.into(),
            }
        }
        "contentBlockStart" => {
            let mut object = payload()?;
            BedrockEvent::ContentBlockStart {
                content_block_index: wire_content_index(&mut object)?,
                start: object
                    .swap_remove("start")
                    .map(|mut start| union(&mut start, "start", parse_start))
                    .transpose()?,
                extra: object.into(),
            }
        }
        "contentBlockDelta" => {
            let mut object = payload()?;
            BedrockEvent::ContentBlockDelta {
                content_block_index: wire_content_index(&mut object)?,
                delta: object
                    .swap_remove("delta")
                    .map(|mut value| union(&mut value, "delta", parse_delta))
                    .transpose()?,
                extra: object.into(),
            }
        }
        "contentBlockStop" => {
            let mut object = payload()?;
            BedrockEvent::ContentBlockStop {
                content_block_index: wire_content_index(&mut object)?,
                extra: object.into(),
            }
        }
        "messageStop" => {
            let mut object = payload()?;
            BedrockEvent::MessageStop {
                stop_reason: required_string(&mut object, "stopReason", "messageStop.stopReason")?,
                additional_model_response_fields: object
                    .shift_remove("additionalModelResponseFields"),
                extra: object.into(),
            }
        }
        "metadata" => {
            let mut object = payload()?;
            BedrockEvent::Metadata {
                usage: parse_usage(&mut object)?,
                metrics: optional_field(&mut object, "metrics", "metadata.metrics")?,
                trace: optional_field(&mut object, "trace", "metadata.trace")?,
                performance_config: optional_field(
                    &mut object,
                    "performanceConfig",
                    "metadata.performanceConfig",
                )?,
                service_tier: optional_field(&mut object, "serviceTier", "metadata.serviceTier")?,
                extra: object.into(),
            }
        }
        _ => return Ok(FrameItem::Skip),
    };
    Ok(FrameItem::Event(event))
}

fn parse_exception(kind: &str, object: Map<String, Value>) -> StreamException {
    let code = match kind {
        "internalServerException" => "InternalServerException",
        "modelStreamErrorException" => "ModelStreamErrorException",
        "validationException" => "ValidationException",
        "throttlingException" => "ThrottlingException",
        "serviceUnavailableException" => "ServiceUnavailableException",
        _ => {
            return StreamException::Unknown {
                error_type: kind.to_owned(),
                payload: Value::Object(object),
            };
        }
    };
    let message = object
        .get("message")
        .or_else(|| object.get("Message"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    StreamException::Modeled { code, message }
}

fn field<T: serde::de::DeserializeOwned>(
    name: &str,
    value: &Value,
) -> Result<T, BedrockStreamError> {
    T::deserialize(value).map_err(|error| malformed_wire(format!("{name}: {error}")))
}

fn union<T>(
    input: &mut Value,
    name: &str,
    parse: impl Fn(&str, &mut Value) -> Result<Option<T>, BedrockStreamError>,
) -> Result<WireUnion<T>, BedrockStreamError> {
    let object = input
        .as_object_mut()
        .ok_or_else(|| malformed_wire(format!("{name} is not an object")))?;
    let members = object.iter_mut().filter(|(key, _)| *key != "__type");
    let mut known = None;
    let mut unknown = None;
    for (index, (key, value)) in members.enumerate() {
        if let Some(member) = parse(key, value)? {
            if known.is_some() {
                return Err(malformed_wire(format!(
                    "{name} has more than one union member"
                )));
            }
            known = Some(member);
        } else {
            unknown = (index == 0).then_some((key, value));
        }
    }
    Ok(known.map_or_else(
        || WireUnion::Other {
            member: unknown.map(|(key, value)| (key.clone(), value.take())),
        },
        WireUnion::Known,
    ))
}

fn parse_start(key: &str, value: &mut Value) -> Result<Option<WireStart>, BedrockStreamError> {
    Ok(Some(match key {
        "toolUse" => {
            let tool = value
                .as_object_mut()
                .ok_or_else(|| malformed_wire("start.toolUse is not an object"))?;
            WireStart::ToolUse(WireToolUseStart {
                tool_use_id: optional_field(tool, "toolUseId", "toolUse.toolUseId")?,
                name: optional_field(tool, "name", "toolUse.name")?,
                r#type: optional_field(tool, "type", "toolUse.type")?,
                extra: std::mem::take(tool).into(),
            })
        }
        "image" => {
            let image = value
                .as_object_mut()
                .ok_or_else(|| malformed_wire("start.image is not an object"))?;
            WireStart::Image {
                format: optional_field(image, "format", "image.format")?,
                extra: std::mem::take(image).into(),
            }
        }
        "toolResult" => WireStart::ToolResult(field("start.toolResult", value)?),
        _ => return Ok(None),
    }))
}

fn parse_delta(key: &str, value: &mut Value) -> Result<Option<WireDelta>, BedrockStreamError> {
    Ok(Some(match key {
        "text" => WireDelta::Text(field("delta.text", value)?),
        "toolUse" => {
            let tool = value
                .as_object_mut()
                .ok_or_else(|| malformed_wire("delta.toolUse is not an object"))?;
            WireDelta::ToolUse {
                input: optional_field(tool, "input", "delta.toolUse.input")?,
                extra: std::mem::take(tool).into(),
            }
        }
        "image" => {
            let image = value
                .as_object_mut()
                .ok_or_else(|| malformed_wire("delta.image is not an object"))?;
            WireDelta::Image {
                source: image
                    .swap_remove("source")
                    .map(|mut source| union(&mut source, "image.source", parse_image_source))
                    .transpose()?,
                error: optional_field(image, "error", "image.error")?,
                extra: std::mem::take(image).into(),
            }
        }
        "toolResult" => {
            let results = value
                .as_array_mut()
                .ok_or_else(|| malformed_wire("delta.toolResult is not an array"))?;
            WireDelta::ToolResult(
                results
                    .iter_mut()
                    .map(|item| union(item, "toolResult", parse_tool_result))
                    .collect::<Result<_, _>>()?,
            )
        }
        "citation" => {
            let item = value
                .as_object_mut()
                .ok_or_else(|| malformed_wire("delta.citation is not an object"))?;
            WireDelta::Citation(Citation {
                title: optional_field(item, "title", "citation.title")?,
                source: optional_field(item, "source", "citation.source")?,
                source_content: optional_field(item, "sourceContent", "citation.sourceContent")?,
                location: item
                    .swap_remove("location")
                    .map(|mut v| union(&mut v, "citation.location", parse_location))
                    .transpose()?,
                extra: std::mem::take(item).into(),
            })
        }
        "reasoningContent" => WireDelta::ReasoningContent(union(value, key, parse_reasoning)?),
        _ => return Ok(None),
    }))
}

fn parse_location(
    key: &str,
    value: &mut Value,
) -> Result<Option<CitationLocation>, BedrockStreamError> {
    Ok(Some(match key {
        "web" => CitationLocation::Web(field(key, value)?),
        "documentChar" => CitationLocation::DocumentChar(field(key, value)?),
        "documentChunk" => CitationLocation::DocumentChunk(field(key, value)?),
        "documentPage" => CitationLocation::DocumentPage(field(key, value)?),
        "searchResultLocation" => CitationLocation::SearchResultLocation(field(key, value)?),
        _ => return Ok(None),
    }))
}

fn parse_image_source(
    key: &str,
    value: &mut Value,
) -> Result<Option<ImageSource>, BedrockStreamError> {
    Ok(Some(match key {
        "bytes" => ImageSource::Bytes(decode_blob(key, value)?),
        "s3Location" => ImageSource::S3Location(field(key, value)?),
        _ => return Ok(None),
    }))
}

fn parse_tool_result(
    key: &str,
    value: &mut Value,
) -> Result<Option<ToolResultDelta>, BedrockStreamError> {
    Ok(Some(match key {
        "text" => ToolResultDelta::Text(field("toolResult.text", value)?),
        "json" => ToolResultDelta::Json(value.take()),
        _ => return Ok(None),
    }))
}

fn decode_blob(key: &str, value: &Value) -> Result<Vec<u8>, BedrockStreamError> {
    const PADDED: base64::engine::GeneralPurpose = base64::engine::GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        base64::engine::GeneralPurposeConfig::new().with_decode_allow_trailing_bits(true),
    );
    let text = value
        .as_str()
        .ok_or_else(|| malformed_wire(format!("{key} is not a string")))?;
    PADDED
        .decode(text)
        .map_err(|_| malformed_wire(format!("{key} is not valid padded base64")))
}

fn parse_reasoning(key: &str, value: &mut Value) -> Result<Option<Reasoning>, BedrockStreamError> {
    Ok(Some(match key {
        "text" => Reasoning::Text(field(key, value)?),
        "signature" => Reasoning::Signature(field(key, value)?),
        "redactedContent" => Reasoning::RedactedContent(decode_blob(key, value)?),
        _ => return Ok(None),
    }))
}

fn parse_usage(object: &mut Map<String, Value>) -> Result<Option<WireUsage>, BedrockStreamError> {
    let Some(mut usage) = object.swap_remove("usage") else {
        return Ok(None);
    };
    let usage = usage
        .as_object_mut()
        .ok_or_else(|| malformed_wire("metadata.usage is not an object"))?;
    let input = optional_field(usage, "inputTokens", "metadata.usage.inputTokens")?;
    let output = optional_field(usage, "outputTokens", "metadata.usage.outputTokens")?;
    let total = optional_field(usage, "totalTokens", "metadata.usage.totalTokens")?;
    let cache_read = optional_field(
        usage,
        "cacheReadInputTokens",
        "metadata.usage.cacheReadInputTokens",
    )?;
    let cache_write = optional_field(
        usage,
        "cacheWriteInputTokens",
        "metadata.usage.cacheWriteInputTokens",
    )?;
    let cache_details = match usage.swap_remove("cacheDetails") {
        None => None,
        Some(Value::Array(mut entries)) => Some(
            entries
                .iter_mut()
                .map(|entry| {
                    let entry = entry
                        .as_object_mut()
                        .ok_or_else(|| malformed_wire("cacheDetails entry is not an object"))?;
                    Ok(WireCacheDetail {
                        ttl: optional_field(entry, "ttl", "cacheDetails.ttl")?,
                        input_tokens: optional_field(
                            entry,
                            "inputTokens",
                            "cacheDetails.inputTokens",
                        )?,
                        extra: std::mem::take(entry).into(),
                    })
                })
                .collect::<Result<Vec<_>, BedrockStreamError>>()?,
        ),
        Some(_) => {
            return Err(malformed_wire(
                "metadata.usage.cacheDetails is not an array",
            ));
        }
    };
    Ok(Some(WireUsage {
        input,
        output,
        total,
        cache_read,
        cache_write,
        cache_details,
        extra: std::mem::take(usage).into(),
    }))
}

fn required_string(
    object: &mut Map<String, Value>,
    key: &str,
    path: &str,
) -> Result<String, BedrockStreamError> {
    optional_field(object, key, path)?.ok_or_else(|| malformed_wire(format!("{path} is missing")))
}

fn optional_field<T: serde::de::DeserializeOwned>(
    object: &mut Map<String, Value>,
    key: &str,
    path: &str,
) -> Result<Option<T>, BedrockStreamError> {
    object
        .swap_remove(key)
        .map(|value| field(path, &value))
        .transpose()
}

fn wire_content_index(object: &mut Map<String, Value>) -> Result<usize, BedrockStreamError> {
    optional_field(object, "contentBlockIndex", "contentBlockIndex")?
        .ok_or_else(|| malformed_wire("contentBlockIndex is missing"))
}

struct StreamFoldContext<'a> {
    base: &'a StreamOptions,
    signal: &'a CancellationToken,
    response_request_id: Option<&'a str>,
}

/// Fold one SDK-shaped provider event with pi's `handleContentBlock*` rules.
struct FoldState<'a> {
    model: &'a Model,
    started: bool,
    open: IndexMap<usize, OpenBlock>,
    stop: Option<Result<DoneReason, BedrockStreamError>>,
    signature_bytes: usize,
}

struct OpenBlock {
    content_index: usize,
    kind: OpenKind,
}

enum OpenKind {
    Text { text: String },
    Thinking(ThinkingState),
    Tool,
}

struct ThinkingState {
    thinking: String,
    signature: Signature,
}

enum Signature {
    Signed(String),
    Redacted(Vec<u8>),
}

impl ThinkingState {
    fn finish(self) -> ThinkingContent {
        let (signature, redacted) = match self.signature {
            Signature::Signed(text) => (text, None),
            Signature::Redacted(bytes) => (
                base64::engine::general_purpose::STANDARD.encode(bytes),
                Some(true),
            ),
        };
        ThinkingContent {
            thinking: self.thinking,
            thinking_signature: Some(signature),
            redacted,
        }
    }
}

fn open_slot(
    open: &mut IndexMap<usize, OpenBlock>,
    index: usize,
) -> Result<Entry<'_, usize, OpenBlock>, BedrockStreamError> {
    let full = open.len() == MAX_OPEN_BLOCKS;
    match open.entry(index) {
        Entry::Vacant(_) if full => Err(malformed_wire(format!(
            "more than {MAX_OPEN_BLOCKS} open content blocks"
        ))),
        slot => Ok(slot),
    }
}

impl<'a> FoldState<'a> {
    fn new(model: &'a Model) -> Self {
        Self {
            model,
            started: false,
            open: IndexMap::new(),
            stop: None,
            signature_bytes: 0,
        }
    }

    fn require_started(&self, event: &str) -> Result<(), BedrockStreamError> {
        if self.started {
            return Ok(());
        }
        Err(malformed_wire(format!("{event} before messageStart")))
    }

    async fn fold_event(
        &mut self,
        event: BedrockEvent,
        request_id: Option<&str>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        match event {
            BedrockEvent::MessageStart { role, .. } => self.message_start(&role, sender).await,
            BedrockEvent::ContentBlockStart {
                content_block_index,
                start,
                ..
            } => {
                self.content_block_start(content_block_index, start, sender)
                    .await
            }
            BedrockEvent::ContentBlockDelta {
                content_block_index,
                delta,
                ..
            } => {
                self.content_block_delta(content_block_index, delta, sender)
                    .await
            }
            BedrockEvent::ContentBlockStop {
                content_block_index,
                ..
            } => self.content_block_stop(content_block_index, sender).await,
            BedrockEvent::MessageStop { stop_reason, .. } => {
                self.message_stop(&stop_reason, request_id, sender).await
            }
            BedrockEvent::Metadata { usage, .. } => self.metadata(usage, sender).await,
        }
    }

    async fn message_start(
        &mut self,
        role: &str,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        if role != "assistant" {
            return Err(BedrockStreamError::plain(
                "Unexpected assistant message start but got user message start instead",
            ));
        }
        if self.started {
            return Err(malformed_wire("duplicate messageStart"));
        }
        self.started = true;
        sender
            .start()
            .await
            .map_err(|_| BedrockStreamError::plain(closed()))
    }

    async fn content_block_start(
        &mut self,
        index: usize,
        start: Option<WireUnion<WireStart>>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("contentBlockStart")?;
        let Some(WireUnion::Known(WireStart::ToolUse(tool))) = start else {
            return Ok(());
        };
        let Entry::Vacant(slot) = open_slot(&mut self.open, index)? else {
            return Err(malformed_wire(
                "tool start on an already open content block",
            ));
        };
        let call = ToolCall {
            id: tool.tool_use_id.unwrap_or_default(),
            name: tool.name.unwrap_or_default(),
            arguments: Map::new(),
            thought_signature: None,
            namespace: None,
            arguments_error: None,
        };
        let content_index = sender
            .toolcall_start(call)
            .await
            .map_err(|_| BedrockStreamError::plain(closed()))?;
        slot.insert(OpenBlock {
            content_index,
            kind: OpenKind::Tool,
        });
        Ok(())
    }

    async fn content_block_delta(
        &mut self,
        provider_index: usize,
        delta: Option<WireUnion<WireDelta>>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("contentBlockDelta")?;
        let Some(WireUnion::Known(delta)) = delta else {
            return Ok(());
        };
        match delta {
            WireDelta::Citation(_) | WireDelta::Image { .. } | WireDelta::ToolResult(_) => Ok(()),
            WireDelta::Text(text) => self.text_delta(provider_index, &text, sender).await,
            WireDelta::ToolUse { input, .. } => {
                self.tool_delta(provider_index, input.as_deref().unwrap_or_default(), sender)
                    .await
            }
            WireDelta::ReasoningContent(delta) => {
                self.reasoning_delta(provider_index, delta, sender).await
            }
        }
    }

    async fn text_delta(
        &mut self,
        provider_index: usize,
        text: &str,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        let slot = open_slot(&mut self.open, provider_index)?;
        let open = match slot {
            Entry::Vacant(entry) => {
                let content_index = sender
                    .text_start()
                    .await
                    .map_err(|_| BedrockStreamError::plain(closed()))?;
                entry.insert(OpenBlock {
                    content_index,
                    kind: OpenKind::Text {
                        text: String::new(),
                    },
                })
            }
            Entry::Occupied(entry) => entry.into_mut(),
        };
        let OpenKind::Text { text: block } = &mut open.kind else {
            return Ok(());
        };
        block.push_str(text);
        let index = open.content_index;
        sender
            .text_delta(index, text)
            .await
            .map_err(|_| BedrockStreamError::plain(closed()))
    }

    async fn tool_delta(
        &self,
        provider_index: usize,
        input: &str,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        let Some(open) = self.open.get(&provider_index) else {
            return Ok(());
        };
        if !matches!(open.kind, OpenKind::Tool) {
            return Ok(());
        }
        sender
            .toolcall_delta(open.content_index, input)
            .await
            .map_err(|_| BedrockStreamError::plain(closed()))
    }

    async fn reasoning_delta(
        &mut self,
        provider_index: usize,
        delta: WireUnion<Reasoning>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        let slot = open_slot(&mut self.open, provider_index)?;
        let charge = match &delta {
            WireUnion::Known(Reasoning::Signature(text)) => text.len(),
            WireUnion::Known(Reasoning::RedactedContent(bytes)) => bytes.len(),
            _ => 0,
        };
        if charge > MAX_SIGNATURE_BYTES - self.signature_bytes {
            return Err(malformed_wire(format!(
                "signature or retained redactedContent exceeds the {MAX_SIGNATURE_BYTES} byte response limit"
            )));
        }
        self.signature_bytes += charge;
        let open = match slot {
            Entry::Vacant(entry) => {
                let content_index = sender
                    .thinking_start()
                    .await
                    .map_err(|_| BedrockStreamError::plain(closed()))?;
                entry.insert(OpenBlock {
                    content_index,
                    kind: OpenKind::Thinking(ThinkingState {
                        thinking: String::new(),
                        signature: Signature::Signed(String::new()),
                    }),
                })
            }
            Entry::Occupied(entry) => entry.into_mut(),
        };
        let OpenKind::Thinking(block) = &mut open.kind else {
            return Ok(());
        };
        let text = match delta {
            WireUnion::Known(Reasoning::Text(text)) if !text.is_empty() => text,
            WireUnion::Known(Reasoning::Signature(fragment)) => {
                if let Signature::Signed(signature) = &mut block.signature {
                    signature.push_str(&fragment);
                }
                return Ok(());
            }
            WireUnion::Known(Reasoning::RedactedContent(fragment)) if !fragment.is_empty() => {
                if let Signature::Redacted(bytes) = &mut block.signature {
                    bytes.extend(fragment);
                    return Ok(());
                }
                block.signature = Signature::Redacted(fragment);
                REDACTED_THINKING_PLACEHOLDER.to_owned()
            }
            _ => return Ok(()),
        };
        block.thinking.push_str(&text);
        sender
            .thinking_delta(open.content_index, &text)
            .await
            .map_err(|_| BedrockStreamError::plain(closed()))
    }

    async fn content_block_stop(
        &mut self,
        provider_index: usize,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("contentBlockStop")?;
        let Some(open) = self.open.shift_remove(&provider_index) else {
            return Ok(());
        };
        let index = open.content_index;
        match open.kind {
            OpenKind::Text { text } => {
                sender
                    .text_end(
                        index,
                        TextContent {
                            text,
                            text_signature: None,
                        },
                    )
                    .await
            }
            OpenKind::Thinking(state) => sender.thinking_end(index, state.finish()).await,
            OpenKind::Tool => sender.toolcall_end(index).await,
        }
        .map_err(|_| BedrockStreamError::plain(closed()))
    }

    async fn message_stop(
        &mut self,
        reason: &str,
        request_id: Option<&str>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("messageStop")?;
        let done = match reason {
            "end_turn" | "stop_sequence" => Some(DoneReason::Stop),
            "max_tokens" | "model_context_window_exceeded" => Some(DoneReason::Length),
            "tool_use" => Some(DoneReason::ToolUse),
            _ => None,
        };
        let id = request_id.filter(|_| done.is_none());
        let ([stop, id], _) = sender
            .redactor()
            .publish([reason, id.unwrap_or_default()], Value::Null);
        send(sender, stop.clone().stop())
            .await
            .map_err(BedrockStreamError::plain)?;
        self.stop = Some(done.ok_or_else(|| BedrockStreamError {
            message: stop.render(|s| format!("Provider stopped with: {s}")),
            diagnostic: failure_diagnostic(None, None, id),
        }));
        Ok(())
    }

    async fn metadata(
        &self,
        wire_usage: Option<WireUsage>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("metadata")?;
        let Some(raw) = wire_usage else {
            return Ok(());
        };
        let input = raw.input.unwrap_or_default();
        let output = raw.output.unwrap_or_default();
        let cache_read = raw.cache_read.unwrap_or_default();
        let cache_write = raw.cache_write.unwrap_or_default();
        let cache_write1h = raw.cache_details.map(cache_write_1h).transpose()?;
        if cache_write1h.unwrap_or_default() > cache_write {
            return Err(malformed_wire(
                "cacheDetails inputTokens exceed cacheWriteInputTokens",
            ));
        }
        input
            .checked_add(cache_read)
            .and_then(|sum| sum.checked_add(cache_write))
            .ok_or_else(|| malformed_wire("metadata.usage billed input token count overflows"))?;
        let reported_total = raw.total.unwrap_or_default();
        let fallback_total = input
            .checked_add(output)
            .ok_or_else(|| malformed_wire("metadata.usage total token count overflows"))?;
        let mut usage = Usage {
            input,
            output,
            cache_read,
            cache_write,
            total_tokens: if reported_total == 0 {
                fallback_total
            } else {
                reported_total
            },
            cache_write1h,
            ..Usage::default()
        };
        calculate_cost(self.model, &mut usage);
        send(sender, Metadata::Usage(usage))
            .await
            .map_err(BedrockStreamError::plain)
    }

    async fn flush_thinking(
        &mut self,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        for (_, open) in self.open.drain(..) {
            if let OpenKind::Thinking(state) = open.kind {
                sender
                    .patch(
                        open.content_index,
                        AssistantContentBlock::Thinking(state.finish()),
                    )
                    .await
                    .map_err(|_| BedrockStreamError::plain(closed()))?;
            }
        }
        Ok(())
    }

    fn settle(self) -> Result<DoneReason, BedrockStreamError> {
        self.stop.unwrap_or_else(|| {
            Err(BedrockStreamError::plain(
                "Bedrock stream ended without a stop reason",
            ))
        })
    }
}

fn cache_write_1h(details: Vec<WireCacheDetail>) -> Result<u64, BedrockStreamError> {
    let mut sum = 0u64;
    for detail in details {
        if detail.ttl.as_deref() != Some("1h") {
            continue;
        }
        sum = sum
            .checked_add(detail.input_tokens.unwrap_or_default())
            .ok_or_else(|| malformed_wire("cacheDetails token count overflows"))?;
    }
    Ok(sum)
}

fn normalize_diagnostic_value(value: &str) -> Option<String> {
    let trimmed = crate::text::js_trim(value);
    if trimmed.is_empty() || crate::text::js_len(trimmed) > MAX_DIAGNOSTIC_VALUE_CHARS {
        return None;
    }
    Some(trimmed.to_owned())
}

fn failure_diagnostic(
    status: Option<u16>,
    error_code: Option<Published<String>>,
    request_id: Published<String>,
) -> Option<Box<AssistantMessageDiagnostic>> {
    let request_id = request_id.into_inner();
    let mut details = Map::new();
    if let Some(status) = status {
        details.insert("status".into(), Value::from(status));
    }
    if let Some(code) = error_code
        .and_then(Published::into_inner)
        .as_deref()
        .and_then(normalize_diagnostic_value)
    {
        details.insert("errorCode".into(), Value::from(code));
    }
    if let Some(id) = request_id.as_deref().and_then(normalize_diagnostic_value) {
        details.insert("requestId".into(), Value::from(id));
    }
    if details.is_empty() && request_id.is_some() {
        return None;
    }
    Some(Box::new(AssistantMessageDiagnostic {
        kind: "bedrock_response_failure".into(),
        timestamp: crate::stream::accumulator::wall_ms(),
        error: None,
        details: request_id.map(|_| details),
    }))
}

fn retention_hint(original: &str) -> &'static str {
    if original.to_lowercase().contains("data retention mode") {
        RETENTION_HINT
    } else {
        ""
    }
}

fn format_bedrock_error(core: &str, prefix: Option<&str>, hint: &str) -> String {
    prefix.map_or_else(
        || format!("{core}{hint}"),
        |prefix| format!("{prefix}: {core}{hint}"),
    )
}

fn sanitize_error_code(raw: &str) -> &str {
    let without_list = raw.split(',').next().unwrap_or(raw);
    let without_suffix = without_list.split(':').next().unwrap_or(without_list);
    without_suffix
        .split_once('#')
        .map_or(without_suffix, |(_, code)| code)
}

fn exception_prefix(code: &str) -> Option<&'static str> {
    Some(match code {
        "InternalServerException" => "Internal server error",
        "ModelStreamErrorException" => "Model stream error",
        "ValidationException" => "Validation error",
        "ThrottlingException" => "Throttling error",
        "ServiceUnavailableException" => "Service unavailable",
        _ => return None,
    })
}

fn stream_exception_error(
    exception: StreamException,
    response_request_id: Option<&str>,
    redactor: &CredentialRedactor,
) -> BedrockStreamError {
    let (kind, wire_code, data) = match exception {
        StreamException::Modeled { code, message } => {
            (Some(code), String::new(), Value::from(message))
        }
        StreamException::Unknown {
            error_type,
            payload,
        } => (None, error_type, payload),
        StreamException::Error { code, message } => (None, code, Value::from(message)),
    };
    let prefix = kind.and_then(exception_prefix);
    let hint = kind.and_then(|_| data.as_str()).map_or("", retention_hint);
    let exception_code = kind.is_some() || wire_code.ends_with("Exception");
    let ([wire, id], payload) =
        redactor.publish([&wire_code, response_request_id.unwrap_or_default()], data);
    let code = exception_code.then(|| wire.map(|s| kind.map_or(s, str::to_owned)));
    let core = payload.render(|v| match v {
        Value::Null if kind.is_some() => "Unknown".into(),
        Value::Null => "UnknownError".into(),
        Value::String(s) => s,
        _ => crate::json::to_string(&v).unwrap_or_default(),
    });
    BedrockStreamError {
        message: format_bedrock_error(&core, prefix, hint),
        diagnostic: failure_diagnostic(None, code, id),
    }
}

fn http_error(
    status: u16,
    body: &ErrorBody,
    response_request_id: Option<&str>,
    response_error_type: Option<&str>,
    redactor: &CredentialRedactor,
) -> BedrockStreamError {
    let raw = body.provider();
    let json = crate::json::from_str::<Value>(raw).unwrap_or_default();
    let parsed = json.as_object();
    let core = parsed
        .and_then(|o| o.get("message").or_else(|| o.get("Message")))
        .and_then(Value::as_str);
    let body_code = parsed.and_then(|object| {
        object
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case("code"))
            .and_then(|(_, value)| error_code_value(value))
            .or_else(|| object.get("__type").and_then(error_code_value))
    });
    let raw_code = response_error_type.map(str::to_owned).or(body_code);
    let original_code = raw_code.as_deref().map(sanitize_error_code);
    let known = original_code.and_then(exception_prefix);
    let exception_code = original_code.is_some_and(|s| s.ends_with("Exception"));
    let render = |text: &str| {
        if parsed.is_some() {
            return core.map_or_else(|| "UnknownError".into(), |_| text.to_owned());
        }
        let message = "expected JSON response body\n  Deserialization error: to see the raw response, inspect the hidden field {error}.$response on this object.";
        let text = if matches!(body, ErrorBody::Overflow) {
            OVERFLOW
        } else {
            text
        };
        let fields = serde_json::json!({"status":status,"body":text});
        format_provider_error(&normalize_provider_error(message, Some(&fields)), None)
    };
    let source = if parsed.is_some() {
        core.unwrap_or_default()
    } else {
        raw
    };
    let hint = retention_hint(&render(source));
    let inputs =
        [Some(source), raw_code.as_deref(), response_request_id].map(Option::unwrap_or_default);
    let ([text, code, id], _) = redactor.publish(
        inputs,
        if parsed.is_some() {
            Value::Null
        } else {
            json.clone()
        },
    );
    let code = code.map(|s| sanitize_error_code(&s).to_owned());
    let display = text.into_inner().filter(|s| parsed.is_some() || s == raw);
    let prefix = code.clone().into_inner().and_then(|s| {
        raw_code
            .map(|_| s)
            .or_else(|| parsed.map(|_| "Unknown".into()))
    });
    BedrockStreamError {
        message: format_bedrock_error(
            &display.map_or_else(|| format!("{status}: <redacted>"), |s| render(&s)),
            known.or(prefix.as_deref()),
            hint,
        ),
        diagnostic: failure_diagnostic(Some(status), exception_code.then_some(code), id),
    }
}

fn error_code_value(value: &Value) -> Option<String> {
    value
        .as_str()
        .map(str::to_owned)
        .or_else(|| value.as_f64().map(|number| number.to_string()))
}
