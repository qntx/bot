// Ported from earendil-works/pi packages/ai/src/api/bedrock-converse-stream.ts (MIT).
//! Authenticated transport, AWS `EventStream` decoding and the Bedrock stream fold.

use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use aws_smithy_eventstream::frame::{DecodedFrame, MessageFrameDecoder};
use aws_smithy_types::date_time::{DateTime, Format};
use aws_smithy_types::event_stream::Message;
use base64::Engine as _;
use bytes::{Buf, BytesMut};
use futures::StreamExt;
use indexmap::IndexMap;
use indexmap::map::Entry;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::{BedrockOptions, BedrockPayload, prepare_payload};
use crate::api::constrained_sampling::is_strict_tool_limit_error_message;
use crate::api::stream_support::{
    DeltaEvent, DeltaQueue, Field, Fragment, STREAM_CAPACITY, Settlement, closed, finish,
    header_pairs, initial_message, publish_response, request_policy, send,
};
use crate::auth::bedrock::{Auth, AwsCredentialChain, Endpoint, Profiles, ResolvedEndpoint};
use crate::auth::env::{Env, env_value};
use crate::auth::redact::CredentialRedactor;
use crate::cost::calculate_cost;
use crate::http::client::{HttpClient, SendError};
use crate::http::error_body::{display_body, format_provider_error, normalize_provider_error};
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::provider::ChatApi;
use crate::stream::{AssistantStream, AssistantStreamSender, DoneReason, Metadata};
use crate::transcript::TranscriptContext;
use crate::types::content::{AssistantContentBlock, TextContent, ThinkingContent, ToolCall};
use crate::types::diagnostic::{AssistantMessageDiagnostic, DiagnosticErrorInfo};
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

/// The `bedrock-converse-stream` chat API.
///
/// Bearer resolution uses the explicit [`BedrockOptions::bearer_token`], then
/// the resolved request API key, then `AWS_BEARER_TOKEN_BEDROCK` from scoped
/// options before the injected ambient environment. Otherwise each attempt
/// is signed with `SigV4` over the final payload and headers. Signing keys
/// come from the environment or an explicitly injected credential chain.
/// `AWS_BEDROCK_SKIP_AUTH=1` selects dummy signing keys for gateways.
/// Missing credentials fail before dispatch. Callers cannot override `authorization`, `host` or
/// `x-amz-*` headers; redirects are refused and credential-bearing header
/// values are redacted in errors and diagnostics. Only connection setup
/// failures and retryable rejections permit another attempt. If a sent POST
/// loses its response headers, acceptance is unknown; do not replay it.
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
    chain: Option<Arc<dyn AwsCredentialChain>>,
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
        Self {
            http,
            env,
            chain: None,
        }
    }

    /// Allow profile and role resolution when no higher-priority credential applies.
    #[must_use]
    pub fn with_credential_chain(mut self, chain: Arc<dyn AwsCredentialChain>) -> Self {
        self.chain = Some(chain);
        self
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

    async fn dispatch(
        &self,
        model: &Model,
        context: &TranscriptContext,
        options: &BedrockOptions,
        signal: &CancellationToken,
        sender: &mut AssistantStreamSender,
    ) -> Result<reqwest::Response, Exit> {
        if signal.is_cancelled() {
            return Err(Exit::Aborted);
        }
        let base = &options.base;
        let env = self.env.as_ref();
        let profiles = Profiles::new(base, options.profile.as_deref(), env);
        let choice = Auth::select(base, options.bearer_token.as_ref(), env);
        let resolved = wait(
            signal,
            Endpoint::resolve(
                model,
                super::configured_region(options, env).as_deref(),
                &profiles,
                self.chain.as_deref(),
                choice,
            ),
        )
        .await?
        .map_err(|e| BedrockStreamError::plain(e.to_string()))?;
        let max_attempts = env_value("AWS_MAX_ATTEMPTS", base.env.as_ref(), env)
            .map(|v| v.parse::<u32>())
            .transpose()
            .map_err(|_| BedrockStreamError::plain("Invalid AWS_MAX_ATTEMPTS"))?
            .unwrap_or(3);
        let (endpoint_base, auth) = match resolved {
            ResolvedEndpoint::Bearer {
                base: endpoint_base,
                token,
            } => (endpoint_base, Auth::Bearer(token)),
            ResolvedEndpoint::SkipAuth {
                base: endpoint_base,
                region,
            } => (endpoint_base, Auth::skip_auth(region)),
            ResolvedEndpoint::SigV4 {
                base: endpoint_base,
                region,
            } => (
                endpoint_base,
                wait(
                    signal,
                    Auth::resolve_sigv4(base, &profiles, env, self.chain.as_deref(), region),
                )
                .await?
                .map_err(|e| BedrockStreamError::plain(e.to_string()))?,
            ),
        };
        let headers = request_headers(base);
        sender.set_request_headers(&headers);
        let mut signing = CredentialRedactor::unconfigured();
        auth.bind(&mut signing);
        sender.redactor_mut().merge(signing.clone());
        let session = base.session_id.as_deref();
        let mut disable_preferred = self.http.exceeded_strict_limit(session);
        let mut dispatch = Dispatch {
            http: &self.http,
            model,
            base,
            signal,
            endpoint_base,
            auth,
            signing,
            headers,
            jitter: &crate::http::retry::jitter,
            now: &SystemTime::now,
            max_attempts,
            capacity: 500,
            clock_offset_ms: 0,
        };
        loop {
            let payload = wait(
                signal,
                prepare_payload(model, context, options, env, disable_preferred),
            )
            .await?
            .map_err(|error| BedrockStreamError::plain(error.to_string()))?;
            match dispatch.submit(payload, sender).await? {
                Submission::Streaming(response) => return Ok(response),
                Submission::StrictLimit(message) => {
                    self.http.mark_strict_limit(session);
                    disable_preferred = true;
                    send(
                        sender,
                        Metadata::Diagnostic(AssistantMessageDiagnostic {
                            kind: "bedrock_strict_tools_fallback".into(),
                            timestamp: crate::stream::accumulator::wall_ms(),
                            error: Some(DiagnosticErrorInfo {
                                name: None,
                                message,
                                stack: None,
                                code: None,
                            }),
                            details: Some(Map::from_iter([(
                                "reason".into(),
                                Value::from("strict_tool_limits_exceeded"),
                            )])),
                        }),
                    )
                    .await
                    .map_err(BedrockStreamError::plain)?;
                }
            }
        }
    }

    async fn run(
        &self,
        model: &Model,
        context: &TranscriptContext,
        options: &BedrockOptions,
        signal: &CancellationToken,
        sender: &mut AssistantStreamSender,
    ) -> Result<DoneReason, Exit> {
        let response = self
            .dispatch(model, context, options, signal, sender)
            .await?;
        let request_id = request_id(&response);
        let mut state = FoldState::new(model);
        let call = StreamFoldContext {
            base: &options.base,
            signal,
            response_request_id: request_id.as_deref(),
        };
        let mut queue = DeltaQueue::new();
        let mut result =
            read_response_stream(response, &mut state, &call, sender, &mut queue).await;
        let end = result.as_ref().copied().unwrap_or(Settlement::Truncated);
        for event in queue
            .finish(end, sender)
            .map_err(BedrockStreamError::plain)?
        {
            if let Err(error) = state.publish_event(event, &call, sender).await {
                result = result.and(Err(error));
                break;
            }
        }
        state.flush_thinking(sender).await?;
        if signal.is_cancelled() {
            return Err(Exit::Aborted);
        }
        match result.and_then(|_| state.settle().map_err(Exit::from)) {
            Err(Exit::Failed(mut error)) => {
                if error.diagnostic.is_none() {
                    error.diagnostic = failure_diagnostic(None, None, request_id.as_deref());
                }
                Err(Exit::Failed(error))
            }
            outcome => outcome,
        }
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
    queue: &mut DeltaQueue<BedrockEvent>,
) -> Result<Settlement, Exit> {
    let mut end = Settlement::Truncated;
    let mut frames = EventStreamFrames::default();
    let mut bytes = response.bytes_stream();
    while let Some(chunk) = wait(call.signal, bytes.next()).await? {
        let chunk = chunk.map_err(|error| BedrockStreamError::plain(error.to_string()))?;
        frames.push(&chunk);
        while let Some(item) = frames.next_item()? {
            let (incoming, size) = match item {
                FrameItem::Skip => continue,
                FrameItem::Exception(exception) => {
                    return Err(stream_exception_error(exception, call.response_request_id).into());
                }
                FrameItem::Event(event, len) => (event, len),
            };
            // A held prefix may keep the stop itself out of the fold.
            if matches!(incoming, BedrockEvent::MessageStop { .. }) {
                end = Settlement::Complete;
            }
            queue
                .push(incoming, size, sender)
                .map_err(BedrockStreamError::plain)?;
            for event in queue.ready() {
                state.publish_event(event, call, sender).await?;
            }
        }
    }
    frames.finish()?;
    Ok(end)
}

// Models has already merged defaults and applied the caller's final transform.
// Like pi's middleware, direct calls use only the supplied options.
fn request_headers(base: &StreamOptions) -> Map<String, Value> {
    use crate::identity::{OVO_PRODUCT, OVO_VERSION, UserAgentMode, get_client_version};
    let identity = base.identity.as_ref();
    let agent = match identity.and_then(|identity| identity.user_agent.as_ref()) {
        Some(UserAgentMode::Short) => OVO_PRODUCT.to_owned(),
        Some(UserAgentMode::Custom(custom)) => custom.clone(),
        Some(UserAgentMode::Detailed) | None => format!(
            "{OVO_PRODUCT}/{}",
            get_client_version(identity, OVO_VERSION)
        ),
    };
    let defaults = Map::from_iter([("user-agent".into(), Value::from(agent))]);
    let mut merged =
        crate::http::headers::provider_headers_to_record(&[Some(&defaults), base.headers.as_ref()])
            .unwrap_or_default();
    merged.retain(|name, _| !is_reserved_header(name));
    if !merged
        .keys()
        .any(|key| key.eq_ignore_ascii_case("content-type"))
    {
        merged.insert("content-type".into(), Value::from("application/json"));
    }
    merged
}

fn request_id(response: &reqwest::Response) -> Option<String> {
    ["x-amzn-requestid", "x-amzn-request-id", "x-amz-request-id"]
        .iter()
        .find_map(|name| response.headers().get(*name))
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

enum Submission {
    Streaming(reqwest::Response),
    StrictLimit(String),
}

struct Dispatch<'a> {
    http: &'a HttpClient,
    model: &'a Model,
    base: &'a StreamOptions,
    signal: &'a CancellationToken,
    endpoint_base: String,
    auth: Auth,
    signing: CredentialRedactor,
    headers: Map<String, Value>,
    jitter: &'a (dyn Fn() -> f64 + Sync),
    now: &'a (dyn Fn() -> SystemTime + Sync),
    max_attempts: u32,
    capacity: u32,
    clock_offset_ms: i64,
}

impl Dispatch<'_> {
    async fn submit(
        &mut self,
        payload: BedrockPayload,
        sender: &mut AssistantStreamSender,
    ) -> Result<Submission, Exit> {
        let url = format!("{}{}", self.endpoint_base, payload.path);
        let body = bytes::Bytes::from(payload.body);
        let mut attempt = 1;
        loop {
            let mut headers = self.headers.clone();
            let sent_at = (self.now)();
            self.auth
                .authorize(
                    &url,
                    &body,
                    &mut headers,
                    signing_time(sent_at, self.clock_offset_ms)?,
                    &mut self.signing,
                )
                .map_err(|e| BedrockStreamError::plain(e.to_string()))?;
            let post = self
                .http
                .prepare_signed_post(&url, &header_pairs(&headers), &self.signing)
                .map_err(transport_exit)?;
            sender.bind_provider(&post);
            let sent = wait(
                self.signal,
                post.send_signed(&url, &body, request_policy(self.base).timeout, self.signal),
            )
            .await?;
            let decision = match sent {
                Err(error) => {
                    let retry = transport_retry(&error)?;
                    let delay = self
                        .retry_delay(attempt, Some(retry), None)
                        .ok_or_else(|| transport_exit(error))?;
                    ControlFlow::Continue(delay)
                }
                Ok(response) => {
                    self.handle_response(
                        response,
                        sent_at,
                        attempt,
                        payload.has_preferred_strict_tools,
                        sender,
                    )
                    .await?
                }
            };
            match decision {
                ControlFlow::Break(submission) => return Ok(submission),
                ControlFlow::Continue(delay) => {
                    wait(self.signal, tokio::time::sleep(delay)).await?;
                }
            }
            attempt += 1;
        }
    }

    async fn handle_response(
        &mut self,
        mut response: reqwest::Response,
        sent_at: SystemTime,
        attempt: u32,
        preferred_strict: bool,
        sender: &mut AssistantStreamSender,
    ) -> Result<ControlFlow<Submission, Duration>, Exit> {
        publish_response(sender, self.base, &response, self.model, self.signal)
            .await
            .ok_or(Exit::Aborted)?;
        if response.status().is_success() {
            return Ok(ControlFlow::Break(Submission::Streaming(response)));
        }
        let error_body = self
            .http
            .read_error_body(&mut response, self.signal)
            .await
            .map_err(transport_exit)?;
        let status = response.status().as_u16();
        let error = ServiceError::parse(&response, &error_body);
        let received = (self.now)();
        let corrected = matches!(self.auth, Auth::SigV4 { .. })
            && update_clock(
                &mut self.clock_offset_ms,
                error.server_time,
                response.headers(),
                sent_at,
                received,
            );
        let code = error.code.as_deref().map(sanitize_error_code);
        let retry = Retry::classify(status, code, &error.core, corrected);
        let hint = retry_after(response.headers(), received);
        if let Some(delay) = self.retry_delay(attempt, retry, hint) {
            return Ok(ControlFlow::Continue(delay));
        }
        if preferred_strict
            && code == Some("ValidationException")
            && is_strict_tool_limit_error_message(&error.core)
        {
            return Ok(ControlFlow::Break(Submission::StrictLimit(error.core)));
        }
        Err(error
            .render(status, request_id(&response).as_deref(), sender)
            .into())
    }

    fn retry_delay(
        &mut self,
        attempt: u32,
        retry: Option<Retry>,
        hint: Option<Duration>,
    ) -> Option<Duration> {
        let retry = retry?;
        let cost = match retry {
            Retry::Transient => 10,
            Retry::Throttle => 5,
        };
        if attempt >= self.max_attempts || self.capacity < cost {
            return None;
        }
        self.capacity -= cost;
        Some(retry.delay(attempt, hint, (self.jitter)()))
    }
}

enum Retry {
    Throttle,
    Transient,
}

impl Retry {
    fn classify(status: u16, code: Option<&str>, message: &str, corrected: bool) -> Option<Self> {
        if status == 429
            || matches!(
                code,
                Some(
                    "BandwidthLimitExceeded"
                        | "EC2ThrottledException"
                        | "LimitExceededException"
                        | "PriorRequestNotComplete"
                        | "ProvisionedThroughputExceededException"
                        | "RequestLimitExceeded"
                        | "RequestThrottled"
                        | "RequestThrottledException"
                        | "SlowDown"
                        | "ThrottledException"
                        | "Throttling"
                        | "ThrottlingException"
                        | "TooManyRequestsException"
                        | "TransactionInProgressException"
                )
            )
        {
            return Some(Self::Throttle);
        }
        (code != Some("AbortError")
            && (corrected
                || matches!(status, 500 | 502..=504)
                || matches!(
                    code,
                    Some(
                        "TimeoutError"
                            | "RequestTimeout"
                            | "RequestTimeoutException"
                            | "ModelNotReadyException"
                    )
                )
                || (code == Some("InvalidSignatureException")
                    && message.contains("Signature expired"))))
        .then_some(Self::Transient)
    }

    fn delay(&self, attempt: u32, hint: Option<Duration>, jitter: f64) -> Duration {
        let base: u32 = match self {
            Self::Throttle => 500,
            Self::Transient => 100,
        };
        let window = base
            .saturating_mul(2u32.saturating_pow(attempt - 1))
            .min(20_000);
        let delay = Duration::from_secs_f64((f64::from(window) * jitter).floor() / 1000.0);
        hint.map_or(delay, |hint| {
            hint.clamp(delay, delay + Duration::from_secs(5))
        })
    }
}

fn transport_retry(error: &SendError) -> Result<Retry, Exit> {
    match error {
        SendError::Connect(_) => Ok(Retry::Transient),
        SendError::Timeout {
            source: Some(cause),
        } if cause.is_connect() => Ok(Retry::Transient),
        SendError::Aborted => Err(Exit::Aborted),
        // No idempotency key or status lookup exists for ConverseStream.
        // Do not pass transport text to the outer retry classifier either.
        _ => Err(BedrockStreamError::plain(
            "Bedrock inference acceptance is unknown; verify the request before resubmitting",
        )
        .into()),
    }
}

fn signing_time(now: SystemTime, offset: i64) -> Result<SystemTime, BedrockStreamError> {
    let delta = Duration::from_millis(offset.unsigned_abs());
    if offset < 0 {
        now.checked_sub(delta)
    } else {
        now.checked_add(delta)
    }
    .ok_or_else(|| BedrockStreamError::plain("Could not sign Bedrock request"))
}

fn update_clock(
    offset: &mut i64,
    server_time: Option<DateTime>,
    headers: &reqwest::header::HeaderMap,
    sent_at: SystemTime,
    received: SystemTime,
) -> bool {
    if headers.contains_key("age")
        || received
            .duration_since(sent_at)
            .is_ok_and(|d| d > Duration::from_mins(15))
    {
        return false;
    }
    let Some(server) = server_time.or_else(|| {
        headers
            .get("date")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| DateTime::from_str(v, Format::HttpDate).ok())
    }) else {
        return false;
    };
    let (Ok(server), Ok(now)) = (server.to_millis(), DateTime::from(received).to_millis()) else {
        return false;
    };
    let next = server.saturating_sub(now);
    let corrected = next.abs_diff(*offset) >= 240_000;
    *offset = next;
    corrected
}

fn retry_after(headers: &reqwest::header::HeaderMap, now: SystemTime) -> Option<Duration> {
    let (name, value) = headers
        .iter()
        .find(|(k, _)| matches!(k.as_str(), "retry-after" | "x-amz-retry-after"))?;
    let value = value.to_str().ok()?;
    if name == "x-amz-retry-after" {
        return Duration::try_from_secs_f64(value.parse::<f64>().ok()? / 1000.0).ok();
    }
    let numeric = value
        .rsplit_once(" GMT, ")
        .map_or(value, |(_, seconds)| seconds);
    if let Ok(seconds) = numeric.parse::<f64>() {
        return Duration::try_from_secs_f64(seconds).ok();
    }
    let date = DateTime::from_str(value, Format::HttpDate).ok()?;
    SystemTime::try_from(date).ok()?.duration_since(now).ok()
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

    fn next_item(&mut self) -> Result<Option<FrameItem>, BedrockStreamError> {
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
                decode_message(&message).map(Some)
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
    Event(BedrockEvent, usize),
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
    Modeled { code: String, message: String },
    Unknown { error_type: String, payload: Value },
    Error { code: String, message: String },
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
        let text = error_message.unwrap_or_else(|| "UnknownError".to_owned());
        return Ok(FrameItem::Exception(StreamException::Error {
            code,
            message: text,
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
    Ok(FrameItem::Event(event, message.payload().len()))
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
    let text = object
        .get("message")
        .or_else(|| object.get("Message"))
        .and_then(Value::as_str)
        .unwrap_or("Unknown")
        .to_owned();
    StreamException::Modeled {
        code: code.to_owned(),
        message: text,
    }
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

impl DeltaEvent for BedrockEvent {
    fn fragment(&mut self) -> Fragment<'_> {
        match self {
            Self::ContentBlockStart {
                content_block_index,
                start: Some(WireUnion::Known(WireStart::ToolUse(tool))),
                ..
            } => Fragment::Tool {
                index: *content_block_index as u64,
                id: tool.tool_use_id.as_deref().unwrap_or_default(),
                name: tool.name.as_deref().unwrap_or_default(),
                input: None,
            },
            Self::ContentBlockDelta {
                content_block_index,
                delta: Some(WireUnion::Known(delta)),
                ..
            } => {
                let key = *content_block_index as u64;
                match delta {
                    WireDelta::Text(text) => Fragment::Piece {
                        field: Field::Text(key),
                        text,
                        replaces_block: false,
                    },
                    WireDelta::ReasoningContent(WireUnion::Known(Reasoning::Text(text))) => {
                        Fragment::Piece {
                            field: Field::Thinking(key),
                            text,
                            replaces_block: false,
                        }
                    }
                    WireDelta::ToolUse { input, .. } => {
                        Fragment::Argument(key, input.as_deref().unwrap_or_default())
                    }
                    _ => Fragment::Other,
                }
            }
            Self::ContentBlockStop {
                content_block_index,
                ..
            } => Fragment::End(*content_block_index as u64),
            _ => Fragment::Other,
        }
    }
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
    stop: Option<StopState>,
    signature_bytes: usize,
}

enum StopState {
    Done(DoneReason),
    Error(String),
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
    fn finish(self, sender: &AssistantStreamSender) -> ThinkingContent {
        let (signature, redacted) = match self.signature {
            Signature::Signed(text) => (text, None),
            Signature::Redacted(bytes) => (
                base64::engine::general_purpose::STANDARD.encode(bytes),
                Some(true),
            ),
        };
        ThinkingContent {
            thinking: self.thinking,
            thinking_signature: sender
                .redactor()
                .safe_to_replay(&signature)
                .then_some(signature),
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

    async fn publish_event(
        &mut self,
        event: BedrockEvent,
        call: &StreamFoldContext<'_>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), Exit> {
        if call.signal.is_cancelled() {
            return Err(Exit::Aborted);
        }
        if let Some(hook) = &call.base.on_provider_stream_event {
            let mut value =
                serde_json::to_value(&event).map_err(|error| malformed_wire(error.to_string()))?;
            sender.redactor().redact_json(&mut value);
            wait(call.signal, hook(&value, self.model)).await?;
        }
        self.fold_event(event, sender).await.map_err(Exit::from)
    }

    async fn fold_event(
        &mut self,
        event: BedrockEvent,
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
                self.message_stop(&stop_reason, sender).await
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
            OpenKind::Thinking(state) => sender.thinking_end(index, state.finish(sender)).await,
            OpenKind::Tool => sender.toolcall_end(index).await,
        }
        .map_err(|_| BedrockStreamError::plain(closed()))
    }

    async fn message_stop(
        &mut self,
        reason: &str,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), BedrockStreamError> {
        self.require_started("messageStop")?;
        send(sender, Metadata::RawStopReason(reason.to_owned()))
            .await
            .map_err(BedrockStreamError::plain)?;
        self.stop = Some(match reason {
            "end_turn" | "stop_sequence" => StopState::Done(DoneReason::Stop),
            "max_tokens" | "model_context_window_exceeded" => StopState::Done(DoneReason::Length),
            "tool_use" => StopState::Done(DoneReason::ToolUse),
            _ => StopState::Error(format!("Provider stopped with: {reason}")),
        });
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
                        AssistantContentBlock::Thinking(state.finish(sender)),
                    )
                    .await
                    .map_err(|_| BedrockStreamError::plain(closed()))?;
            }
        }
        Ok(())
    }

    fn settle(self) -> Result<DoneReason, BedrockStreamError> {
        match self.stop {
            None => Err(BedrockStreamError::plain(
                "Bedrock stream ended without a stop reason",
            )),
            Some(StopState::Error(message)) => Err(BedrockStreamError::plain(message)),
            Some(StopState::Done(reason)) => Ok(reason),
        }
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
    error_code: Option<&str>,
    request_id: Option<&str>,
) -> Option<Box<AssistantMessageDiagnostic>> {
    let mut details = Map::new();
    if let Some(status) = status {
        details.insert("status".into(), Value::from(status));
    }
    if let Some(code) = error_code.and_then(normalize_diagnostic_value) {
        details.insert("errorCode".into(), Value::from(code));
    }
    if let Some(request_id) = request_id.and_then(normalize_diagnostic_value) {
        details.insert("requestId".into(), Value::from(request_id));
    }
    if details.is_empty() {
        return None;
    }
    Some(Box::new(AssistantMessageDiagnostic {
        kind: "bedrock_response_failure".into(),
        timestamp: crate::stream::accumulator::wall_ms(),
        error: None,
        details: Some(details),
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
) -> BedrockStreamError {
    let (code, message) = match exception {
        StreamException::Modeled { code, message } => {
            let message =
                format_bedrock_error(&message, exception_prefix(&code), retention_hint(&message));
            (code, message)
        }
        StreamException::Unknown {
            error_type,
            payload,
        } => {
            let message = match crate::json::to_string(&payload) {
                Ok(text) => text,
                Err(error) => return malformed_wire(error.to_string()),
            };
            (error_type, message)
        }
        StreamException::Error { code, message } => (code, message),
    };
    let diagnostic = failure_diagnostic(
        None,
        code.ends_with("Exception").then_some(code.as_str()),
        response_request_id,
    );
    BedrockStreamError {
        message,
        diagnostic,
    }
}

struct ServiceError<'a> {
    server_time: Option<DateTime>,
    core: String,
    code: Option<String>,
    raw: Option<&'a str>,
}

impl<'a> ServiceError<'a> {
    fn parse(response: &reqwest::Response, body: &'a str) -> Self {
        let response_error_type = response
            .headers()
            .get("x-amzn-errortype")
            .and_then(|value| value.to_str().ok());
        let parsed = crate::json::from_str::<Value>(body)
            .ok()
            .and_then(|value| value.as_object().cloned());
        let server_time = parsed
            .as_ref()
            .and_then(|object| object.get("ServerTime"))
            .and_then(Value::as_str)
            .and_then(|time| DateTime::from_str(time, Format::DateTimeWithOffset).ok());
        let parsed_json = parsed.is_some();
        let core = parsed.as_ref().map_or(
            "expected JSON response body\n  Deserialization error: to see the raw response, inspect the hidden field {error}.$response on this object.",
            |object| object.get("message").or_else(|| object.get("Message"))
                .and_then(Value::as_str).unwrap_or("UnknownError"),
        ).to_owned();
        let body_code = parsed.as_ref().and_then(|object| {
            object
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case("code"))
                .and_then(|(_, value)| error_code_value(value))
                .or_else(|| object.get("__type").and_then(error_code_value))
        });
        let code = response_error_type
            .map(str::to_owned)
            .or(body_code)
            .or_else(|| parsed_json.then(|| "Unknown".to_owned()));
        Self {
            server_time,
            core,
            code,
            raw: (!parsed_json).then_some(body),
        }
    }

    fn render(
        self,
        status: u16,
        response_request_id: Option<&str>,
        sender: &mut AssistantStreamSender,
    ) -> BedrockStreamError {
        let core = self.core;
        let mut raw_code = self.code;
        let parsed_json = self.raw.is_none();
        let body = self.raw.unwrap_or_default();
        let original = raw_code.as_deref().map(sanitize_error_code);
        let known = original.and_then(exception_prefix);
        let exception = original.is_some_and(|code| code.ends_with("Exception"));
        let render = |text: &str| {
            let fields = serde_json::json!({"status":status,"body":text});
            format_provider_error(&normalize_provider_error(&core, Some(&fields)), None)
        };
        let original_core = if parsed_json {
            core.clone()
        } else {
            render(body)
        };
        let hint = retention_hint(&original_core);
        sender.classify_terminal(&format_bedrock_error(
            &original_core,
            known.or(original),
            hint,
        ));
        // AWS separators can occur inside an echoed token. Split only after
        // masking for display, retaining the original exception classification.
        if let Some(raw) = &mut raw_code {
            sender.redactor().redact_field(raw);
        }
        let displayed = raw_code.as_deref().map(sanitize_error_code);
        let prefix = known.or(displayed);
        let message = if parsed_json {
            format_bedrock_error(&core, prefix, hint)
        } else {
            match display_body(sender.redactor(), &Value::String(body.to_owned())) {
                Ok(text) => format_bedrock_error(&render(&text), prefix, hint),
                Err(error) => return BedrockStreamError::plain(error.to_string()),
            }
        };
        let diagnostic = failure_diagnostic(
            Some(status),
            displayed.filter(|_| exception),
            response_request_id,
        );
        BedrockStreamError {
            message,
            diagnostic,
        }
    }
}
fn error_code_value(value: &Value) -> Option<String> {
    value
        .as_str()
        .map(str::to_owned)
        .or_else(|| value.as_f64().map(|number| number.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct RetryTrace {
        start: Option<tokio::time::Instant>,
        delays: Vec<Duration>,
    }

    impl RetryTrace {
        fn now(&mut self) -> SystemTime {
            if let Some(start) = self.start.take() {
                self.delays.push(start.elapsed());
                tokio::time::resume();
            }
            SystemTime::now()
        }
    }

    /// parity: AI-API-BEDROCK
    #[tokio::test]
    async fn bedrock_submit_waits_for_standard_backoff() -> Result<(), Box<dyn std::error::Error>> {
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let server = MockServer::start().await;
        Mock::given(wiremock::matchers::method("POST"))
            .respond_with(
                ResponseTemplate::new(429).set_body_json(serde_json::json!({"message":"probe"})),
            )
            .mount(&server)
            .await;
        let vectors = ovo_testkit::support::vector("vectors/ai/bedrock-stream.json");
        let model = serde_json::from_value(vectors.get("model").ok_or("model")?.clone())?;
        let (mut sender, _receiver) =
            AssistantStream::channel(initial_message(&model), STREAM_CAPACITY);
        // Pause only between retry classification and signing the next
        // attempt. Socket I/O never advances the paused Tokio clock.
        let observed = std::sync::Mutex::new(RetryTrace::default());
        let clock = || {
            observed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        let now = || clock().now();
        let jitter = || {
            tokio::time::pause();
            clock().start = Some(tokio::time::Instant::now());
            0.5
        };
        let base = StreamOptions::default();
        let mut dispatch = Dispatch {
            http: &HttpClient::default(),
            model: &model,
            base: &base,
            signal: &CancellationToken::new(),
            endpoint_base: server.uri(),
            auth: Auth::Bearer("test-marker".into()),
            signing: CredentialRedactor::unconfigured(),
            headers: Map::new(),
            jitter: &jitter,
            now: &now,
            max_attempts: 3,
            capacity: 500,
            clock_offset_ms: 0,
        };
        let payload = BedrockPayload {
            path: "/".into(),
            body: b"{}".to_vec(),
            has_preferred_strict_tools: false,
        };
        if !matches!(
            dispatch.submit(payload, &mut sender).await,
            Err(Exit::Failed(_))
        ) {
            return Err("expected throttle".into());
        }
        let trace = ovo_testkit::support::vector_cases("vectors/ai/bedrock-signing.json")
            .into_iter()
            .find(|case| case.get("status") == Some(&Value::from(429)))
            .ok_or("429 trace")?;
        let delays: Vec<u64> =
            serde_json::from_value(trace.get("delays").ok_or("delays")?.clone())?;
        let actual = observed
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .delays;
        // Tokio rounds a timer deadline up to the next millisecond.
        let matches = |(elapsed, delay): (&Duration, &u64)| {
            let expected = Duration::from_millis(*delay);
            (expected..=expected + Duration::from_millis(1)).contains(elapsed)
        };
        if actual.len() != delays.len() || !actual.iter().zip(&delays).all(matches) {
            return Err(format!("expected {delays:?} ms, waited {actual:?}").into());
        }
        Ok(())
    }

    /// parity: AI-API-BEDROCK
    #[test]
    fn bedrock_standard_retry_delays() -> Result<(), Box<dyn std::error::Error>> {
        for case in ovo_testkit::support::vector_cases("vectors/ai/bedrock-signing.json") {
            check_retry_delays(&case)?;
        }
        Ok(())
    }

    #[expect(
        clippy::panic_in_result_fn,
        reason = "assertions compare delays while ? propagates fixture errors"
    )]
    fn check_retry_delays(case: &Value) -> Result<(), Box<dyn std::error::Error>> {
        let status = serde_json::from_value(case.get("status").ok_or("status")?.clone())?;
        let code = case.get("code").and_then(Value::as_str);
        let mut headers = reqwest::header::HeaderMap::new();
        for (key, name) in [
            ("retryAfter", "retry-after"),
            ("amzRetryAfter", "x-amz-retry-after"),
        ] {
            if let Some(value) = case.get(key).and_then(Value::as_str) {
                headers.insert(name, value.parse()?);
            }
        }
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let skew = case.get("skewSeconds").and_then(Value::as_i64).unwrap_or(0);
        let date = DateTime::from_secs(1_700_000_000 + skew).fmt(Format::HttpDate)?;
        headers.insert("date", date.parse()?);
        if case.get("cached") == Some(&Value::Bool(true)) {
            headers.insert("age", "0".parse()?);
        }
        let server = case
            .get("serverTimeSeconds")
            .and_then(Value::as_i64)
            .map(|seconds| DateTime::from_secs(1_700_000_000 + seconds));
        let mut offset = 0;
        let corrected = update_clock(&mut offset, server, &headers, now, now);
        assert!(!update_clock(&mut offset, server, &headers, now, now));
        let hint = retry_after(&headers, now);
        let delays: Vec<u64> = serde_json::from_value(case.get("delays").ok_or("delays")?.clone())?;
        for (i, expected) in delays.into_iter().enumerate() {
            let retry = if case.get("reset") == Some(&Value::Bool(true)) {
                Retry::Transient
            } else {
                Retry::classify(status, code, "probe", corrected).ok_or("expected retry")?
            };
            assert_eq!(
                retry.delay(u32::try_from(i)? + 1, hint, 0.5),
                Duration::from_millis(expected)
            );
        }
        Ok(())
    }
}
