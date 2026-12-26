//! `google-interactions` — the Google AI Ultra Interactions API adapter.
//!
//! Upstream: `api/google-interactions.ts` and
//! `api/google-interactions-errors.ts`.
//!
//! Authorization is entirely caller-supplied through `options.headers`:
//! this adapter neither substitutes an API key nor registers a provider.
//! The request is one POST to `<baseUrl>/interactions:createPerUserQuota`;
//! the stream is pi's step/event fold over SSE.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Duration;

use futures::StreamExt;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::google_interactions_error_scan::{
    ErrorShapeError, quota_id_is_allowance, read_error_body_scan,
};
use super::stream_support::{
    STREAM_CAPACITY, byte_string_headers, finish, initial_message, on_provider_stream_event,
    validate_fetch_headers,
};
use crate::api::constrained_sampling::json_schema_tool_parameters;
use crate::api::google_shared::resolve_google_thinking_level;
use crate::auth::redact::{
    canonical_secret_values, key_and_bearer_header_secrets, redact_secret_prefixes_at_end,
    redact_with_canonical_secrets,
};
use crate::cost::{calculate_cost, clamp_thinking_level};
use crate::http::client::{HttpClient, MAX_ERROR_BODY_BYTES, RedirectMode, SendError, backoff};
use crate::http::error_body::MAX_PROVIDER_ERROR_BODY_CHARS;
use crate::http::headers::{
    HeaderRecord, fetch_header_record, fetch_headers_to_record, provider_headers_to_record,
};
use crate::http::retry::{RetryDecision, now_ms, provider_retry_decision};
use crate::http::sse::{EndOfStream, SseEventStream};
use crate::identity::{ClientIdentityTarget, OVO_PRODUCT, OVO_VERSION, get_identity_headers};
use crate::json::is_truthy;
use crate::options::{ResponseMetadata, SimpleStreamOptions, StreamOptions};
use crate::provider::ChatApi;
use crate::stream::{AssistantStream, AssistantStreamSender, DoneReason, Metadata};
use crate::text::{get_system_message_text, js_trim, sanitize_surrogates};
use crate::transcript::{
    TranscriptContext, collapse_system_messages, get_current_tools, get_initial_system_message,
    without_initial_system_message,
};
use crate::types::content::{
    AssistantContentBlock, TextContent, ThinkingContent, ToolCall, UserContentBlock,
};
use crate::types::message::Message;
use crate::types::model::Model;
use crate::types::tool::ToolChoice;
use crate::types::usage::Usage;

const PHASE_REQUEST: u8 = 0;
const PHASE_BODY: u8 = 1;

/// `InteractionsToolChoice` — the closed enum the Interactions API accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub enum InteractionsToolChoice {
    /// The model decides when to call tools.
    #[serde(rename = "auto")]
    Auto,
    /// Tool calls are disabled.
    #[serde(rename = "none")]
    None,
    /// A tool call is required.
    #[serde(rename = "any")]
    Any,
}

impl InteractionsToolChoice {
    /// The wire value.
    #[must_use]
    const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::None => "none",
            Self::Any => "any",
        }
    }
}

/// `GoogleInteractionsOptions`: `StreamOptions` plus the native controls.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct GoogleInteractionsOptions {
    /// The base stream options.
    pub base: StreamOptions,
    /// The resolved provider-native thinking level (`minimal` through `xhigh`).
    pub thinking_level: Option<String>,
    /// Native tool-choice control, sent only when tools exist.
    pub tool_choice: Option<InteractionsToolChoice>,
}

impl std::fmt::Debug for GoogleInteractionsOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GoogleInteractionsOptions")
            .field("base", &self.base)
            .field("thinking_level", &self.thinking_level)
            .field("tool_choice", &self.tool_choice)
            .finish()
    }
}

impl GoogleInteractionsOptions {
    /// `streamSimple` option resolution: base options plus clamped
    /// reasoning and the simple tool choice.
    fn from_simple(
        model: &Model,
        context: &TranscriptContext,
        options: &SimpleStreamOptions,
    ) -> Result<Self, String> {
        let base = crate::options::build_base_options(model, context, Some(options), None);
        let tool_choice = options.tool_choice.map(|choice| match choice {
            ToolChoice::Auto => InteractionsToolChoice::Auto,
            ToolChoice::None => InteractionsToolChoice::None,
        });
        let level = clamp_thinking_level(
            model,
            options
                .reasoning
                .map_or(crate::types::model::ModelThinkingLevel::Off, Into::into),
        );
        let Some(level) = level.thinking() else {
            return Ok(Self {
                base,
                thinking_level: None,
                tool_choice,
            });
        };
        let resolved = resolve_google_thinking_level(model, level)?;
        Ok(Self {
            base,
            thinking_level: Some(resolved.as_str().to_owned()),
            tool_choice,
        })
    }
}

/// The `google-interactions` adapter. Construction stores no credentials;
/// every request reads only the headers of that request's options.
pub struct GoogleInteractionsApi {
    http: Arc<HttpClient>,
}

impl std::fmt::Debug for GoogleInteractionsApi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GoogleInteractionsApi")
            .finish_non_exhaustive()
    }
}

impl GoogleInteractionsApi {
    /// An adapter sending requests through the shared `http` pool.
    #[must_use]
    pub const fn new(http: Arc<HttpClient>) -> Self {
        Self { http }
    }

    /// `stream` with the interactions-specific options.
    #[must_use]
    pub fn stream_with(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: GoogleInteractionsOptions,
    ) -> AssistantStream {
        let base_message = initial_message(model);
        let model = model.clone();
        let http = Arc::clone(&self.http);
        let fallback = base_message.clone();
        AssistantStream::spawn(
            base_message,
            STREAM_CAPACITY,
            move |mut sender| async move {
                let signal = options.base.signal.clone().unwrap_or_default();
                // Cancellation races the entire provider operation rather
                // than only socket waits. Dropping the future aborts transport
                // and prevents a pending hook from reaching a later dispatch.
                let phase = AtomicU8::new(PHASE_REQUEST);
                let outcome = {
                    let mut work =
                        Box::pin(run(&http, &model, &context, &options, &mut sender, &phase));
                    let outcome = tokio::select! {
                        biased;
                        () = signal.cancelled() => Err(String::from(
                            if phase.load(Ordering::Relaxed) == PHASE_BODY {
                                "This operation was aborted"
                            } else {
                                "Request aborted"
                            },
                        )),
                        outcome = &mut work => outcome,
                    };
                    drop(work);
                    outcome
                };
                finish(sender, outcome, signal.is_cancelled()).await;
            },
        )
        .unwrap_or_else(|error| AssistantStream::failed(fallback, error.to_string()))
    }
}

impl ChatApi for GoogleInteractionsApi {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.stream_with(
            model,
            context,
            GoogleInteractionsOptions {
                base: options,
                ..GoogleInteractionsOptions::default()
            },
        )
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        let options = match GoogleInteractionsOptions::from_simple(model, &context, &options) {
            Ok(options) => options,
            Err(error) => return AssistantStream::failed(initial_message(model), error),
        };
        self.stream_with(model, context, options)
    }
}

/// Build the payload once, apply the payload hook once, then run pi's
/// interactions-specific retry classification and step fold.
async fn run(
    http: &Arc<HttpClient>,
    model: &Model,
    context: &TranscriptContext,
    options: &GoogleInteractionsOptions,
    sender: &mut AssistantStreamSender,
    phase: &AtomicU8,
) -> Result<DoneReason, String> {
    let base = &options.base;
    let caller_headers = base.headers.as_ref();
    let has_authorization = caller_headers.is_some_and(|headers| {
        headers
            .keys()
            .any(|name| name.to_lowercase() == "authorization")
    });
    if !has_authorization {
        return Err(format!("No credentials for provider: {}", model.provider));
    }
    let url = format!(
        "{}/interactions:createPerUserQuota",
        model.base_url.trim_end_matches('/')
    );
    let headers = request_headers(model, base);
    let params = build_request(model, context, options)?;
    let body_value = match &base.on_payload {
        Some(hook) => hook(&params, model).await.unwrap_or(params),
        None => params,
    };
    let body = crate::json::to_vec(&body_value).map_err(|error| error.to_string())?;
    let signal = base.signal.clone().unwrap_or_default();
    let InteractionsResponse { response, redactor } =
        send_interactions(http, &url, &body, &headers, model, base, &signal).await?;
    if matches!(response.status().as_u16(), 204 | 205) {
        return Err(format!("{} response has no body", model.provider));
    }
    phase.store(PHASE_BODY, Ordering::Relaxed);
    sender
        .start()
        .await
        .map_err(|_| super::stream_support::closed())?;
    fold_response(response, model, base, &signal, sender, &redactor)
        .await
        .map_err(|error| redactor.redact_text(&error))
}

/// pi's `providerHeadersToRecord(getIdentityHeaders(...), defaults, options.headers)`.
/// Unlike the Gemini adapter there is no key substitution and no `model.headers` layer.
fn request_headers(model: &Model, base: &StreamOptions) -> Map<String, Value> {
    let target = ClientIdentityTarget {
        provider: model.provider.as_str().to_owned(),
        base_url: model.base_url.clone(),
    };
    let mut identity = Map::new();
    for (name, value) in
        get_identity_headers(&target, base.identity.as_ref(), OVO_PRODUCT, OVO_VERSION)
    {
        identity.insert(name, Value::from(value));
    }
    let mut defaults = Map::new();
    defaults.insert("accept".into(), Value::from("text/event-stream"));
    defaults.insert("content-type".into(), Value::from("application/json"));
    let caller = base.headers.as_ref().map(js_ordered_record);
    let merged = provider_headers_to_record(&[Some(&identity), Some(&defaults), caller.as_ref()])
        .unwrap_or_default();
    js_ordered_record(&merged)
}

/// Reinsert a record in JavaScript object property order. The merge helper
/// is shared with SDK adapters, so this plain-fetch adapter applies the
/// ordering locally.
fn js_ordered_record(record: &Map<String, Value>) -> Map<String, Value> {
    let mut out = Map::new();
    for (name, value) in crate::json::js_entries(record) {
        out.insert(name.clone(), value.clone());
    }
    out
}

/// `onResponse` receives `headersToRecord(response.headers)`: sorted fetch
/// entries, with ordinary repeated fields comma-joined and `set-cookie`'s
/// last separate entry winning the record assignment.
async fn notify_fetch_response(
    options: &StreamOptions,
    response: &reqwest::Response,
    model: &Model,
) {
    if let Some(on_response) = &options.on_response {
        let metadata = ResponseMetadata {
            status: response.status().as_u16(),
            headers: fetch_headers_to_record(response.headers()),
        };
        on_response(&metadata, model).await;
    }
}

/// `buildRequest`: system instruction, tools, generation config and
/// converted transcript in upstream key order.
fn build_request(
    model: &Model,
    context: &TranscriptContext,
    options: &GoogleInteractionsOptions,
) -> Result<Value, String> {
    let normalized = collapse_system_messages(context);
    let messages = normalized.messages();
    let system_instruction =
        get_initial_system_message(messages).map_or_default(get_system_message_text);
    let tools = get_current_tools(messages);
    let mut request = Map::new();
    request.insert("model".into(), Value::from(model.id.clone()));
    request.insert("store".into(), Value::from(false));
    request.insert("stream".into(), Value::from(true));
    if !system_instruction.is_empty() {
        request.insert(
            "system_instruction".into(),
            Value::from(sanitize_surrogates(&system_instruction)),
        );
    }
    if !tools.is_empty() {
        let mut converted = Vec::with_capacity(tools.len());
        for tool in &tools {
            let parameters = json_schema_tool_parameters(tool, Some(false))
                .map_err(|error| error.to_string())?;
            let mut declaration = Map::new();
            declaration.insert("type".into(), Value::from("function"));
            declaration.insert("name".into(), Value::from(tool.name.clone()));
            declaration.insert("description".into(), Value::from(tool.description.clone()));
            declaration.insert("parameters".into(), Value::Object(parameters));
            converted.push(Value::Object(declaration));
        }
        request.insert("tools".into(), Value::Array(converted));
    }
    let generation_config = generation_config(options, !tools.is_empty());
    if !generation_config.is_empty() {
        request.insert("generation_config".into(), Value::Object(generation_config));
    }
    request.insert(
        "input".into(),
        Value::Array(convert_messages(model, &normalized)),
    );
    Ok(Value::Object(request))
}

fn generation_config(options: &GoogleInteractionsOptions, has_tools: bool) -> Map<String, Value> {
    let mut config = Map::new();
    if let Some(level) = options
        .thinking_level
        .as_deref()
        .filter(|level| !level.is_empty())
    {
        config.insert("thinking_level".into(), Value::from(level));
        config.insert("thinking_summaries".into(), Value::from("auto"));
    }
    if let Some(max_tokens) = options.base.max_tokens {
        config.insert("max_output_tokens".into(), Value::from(max_tokens));
    }
    if has_tools && let Some(choice) = options.tool_choice {
        config.insert("tool_choice".into(), Value::from(choice.as_str()));
    }
    config
}

/// Signature value Google documents for replaying function calls the model
/// did not sign.
const SKIP_THOUGHT_SIGNATURE: &str = "skip_thought_signature_validator";

/// Convert the transcript to Interactions steps. Signed thought steps are
/// kept only for the same model by `transformMessages`.
fn convert_messages(model: &Model, context: &TranscriptContext) -> Vec<Value> {
    let messages = crate::transform::transform_messages(
        without_initial_system_message(context.messages()),
        model,
        None,
    );
    let mut steps = Vec::new();
    for message in messages {
        match message {
            Message::User(message) => {
                let content = match &message.content {
                    crate::types::content::TextOrBlocksWithImages::Text(text) => {
                        vec![text_content(text)]
                    }
                    crate::types::content::TextOrBlocksWithImages::Blocks(blocks) => {
                        blocks.iter().map(convert_content).collect()
                    }
                };
                if !content.is_empty() {
                    let mut step = Map::new();
                    step.insert("type".into(), Value::from("user_input"));
                    step.insert("content".into(), Value::Array(content));
                    steps.push(Value::Object(step));
                }
            }
            Message::Assistant(message) => {
                convert_assistant(&message.content, &mut steps);
            }
            Message::ToolResult(message) => {
                let result = convert_tool_result_content(&message.content);
                let mut step = Map::new();
                step.insert("type".into(), Value::from("function_result"));
                step.insert("call_id".into(), Value::from(message.tool_call_id));
                step.insert("name".into(), Value::from(message.tool_name));
                step.insert("result".into(), result);
                if message.is_error {
                    step.insert("is_error".into(), Value::from(true));
                }
                steps.push(Value::Object(step));
            }
            Message::System(_) => {}
        }
    }
    steps
}

fn convert_tool_result_content(content: &[UserContentBlock]) -> Value {
    let images: Vec<_> = content
        .iter()
        .filter(|block| matches!(block, UserContentBlock::Image(_)))
        .collect();
    let text = content
        .iter()
        .filter_map(|block| match block {
            UserContentBlock::Text(text) => Some(text.text.as_str()),
            UserContentBlock::Image(_) => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    if images.is_empty() {
        return Value::from(sanitize_surrogates(&text));
    }
    let mut parts = Vec::new();
    if !text.is_empty() {
        parts.push(text_content(&text));
    }
    for image in images {
        parts.push(convert_content(image));
    }
    Value::Array(parts)
}

fn convert_assistant(content: &[AssistantContentBlock], steps: &mut Vec<Value>) {
    let mut signed = false;
    for block in content {
        match block {
            AssistantContentBlock::Thinking(thinking) => {
                signed |= thinking
                    .thinking_signature
                    .as_deref()
                    .is_some_and(|signature| !signature.is_empty());
                let mut step = Map::new();
                step.insert("type".into(), Value::from("thought"));
                if let Some(signature) = &thinking.thinking_signature
                    && !signature.is_empty()
                {
                    step.insert("signature".into(), Value::from(signature.clone()));
                }
                if !js_trim(&thinking.thinking).is_empty() {
                    step.insert(
                        "summary".into(),
                        Value::Array(vec![text_content(&thinking.thinking)]),
                    );
                }
                steps.push(Value::Object(step));
            }
            AssistantContentBlock::Text(text) => {
                if text.text.is_empty() {
                    continue;
                }
                let text_value = text_content(&text.text);
                push_model_output_text(steps, text_value);
            }
            AssistantContentBlock::ToolCall(call) => {
                if !signed {
                    let mut thought = Map::new();
                    thought.insert("type".into(), Value::from("thought"));
                    thought.insert("signature".into(), Value::from(SKIP_THOUGHT_SIGNATURE));
                    steps.push(Value::Object(thought));
                    signed = true;
                }
                let mut step = Map::new();
                step.insert("type".into(), Value::from("function_call"));
                step.insert("id".into(), Value::from(call.id.clone()));
                step.insert("name".into(), Value::from(call.name.clone()));
                step.insert("arguments".into(), Value::Object(call.arguments.clone()));
                steps.push(Value::Object(step));
            }
        }
    }
}

fn push_model_output_text(steps: &mut Vec<Value>, text_value: Value) {
    let previous_items = steps
        .last_mut()
        .and_then(Value::as_object_mut)
        .filter(|previous| previous.get("type").and_then(Value::as_str) == Some("model_output"))
        .and_then(|previous| previous.get_mut("content"))
        .and_then(Value::as_array_mut);
    if let Some(items) = previous_items {
        items.push(text_value);
        return;
    }
    let mut step = Map::new();
    step.insert("type".into(), Value::from("model_output"));
    step.insert("content".into(), Value::Array(vec![text_value]));
    steps.push(Value::Object(step));
}

fn text_content(text: &str) -> Value {
    let mut object = Map::new();
    object.insert("type".into(), Value::from("text"));
    object.insert("text".into(), Value::from(sanitize_surrogates(text)));
    Value::Object(object)
}

fn convert_content(content: &UserContentBlock) -> Value {
    match content {
        UserContentBlock::Text(text) => text_content(&text.text),
        UserContentBlock::Image(image) => {
            let mut object = Map::new();
            object.insert("type".into(), Value::from("image"));
            object.insert("mime_type".into(), Value::from(image.mime_type.clone()));
            object.insert("data".into(), Value::from(image.data.clone()));
            Value::Object(object)
        }
    }
}

/// A successful Interactions response plus the credential scope derived
/// from its effective request headers.
struct InteractionsResponse {
    response: reqwest::Response,
    redactor: CredentialRedactor,
}

/// One response attempt under the interactions-specific error contract.
/// Final classified 429s carry no status upstream and therefore do not retry;
/// transport failures of plain `fetch` do not retry either.
async fn send_interactions(
    http: &Arc<HttpClient>,
    url: &str,
    body: &[u8],
    headers: &Map<String, Value>,
    model: &Model,
    base: &StreamOptions,
    signal: &CancellationToken,
) -> Result<InteractionsResponse, String> {
    let redactor = CredentialRedactor::new(headers);
    let timeout = base
        .timeout_ms
        .filter(|timeout| *timeout > 0)
        .map(|timeout| {
            // Node's timer overflow path uses a 1 ms timeout; the error
            // text below still carries the caller's original duration.
            Duration::from_millis(if timeout > 2_147_483_647 { 1 } else { timeout })
        });
    let mut retries_remaining = base.max_retries.unwrap_or(0);
    let mut retry_index = 0u32;
    let body = bytes::Bytes::copy_from_slice(body);
    validate_fetch_headers(headers)?;
    let mut pairs = byte_string_headers(headers);
    if !pairs
        .iter()
        .any(|(name, _)| name.eq_ignore_ascii_case("content-type"))
    {
        // Undici adds this for a string body after a caller suppresses the
        // adapter's JSON content type with `null`.
        pairs.push(("content-type", b"text/plain;charset=UTF-8".to_vec()));
    }
    loop {
        let attempt = http
            .send_single(
                url,
                &body,
                &pairs,
                timeout,
                signal,
                RedirectMode::PlainFetch,
            )
            .await;
        let mut response = match attempt {
            Ok(response) => response,
            Err(_) if signal.is_cancelled() => return Err(String::from("Request aborted")),
            Err(SendError::Timeout { source: None }) if timeout.is_some() => {
                return Err(format!(
                    "Google response headers timed out after {}ms",
                    base.timeout_ms.unwrap_or_default()
                ));
            }
            Err(error @ (SendError::Connect(_) | SendError::Request(_))) => {
                return Err(redactor.redact_text(&plain_fetch_transport_error(&error)));
            }
            Err(SendError::InvalidProxy { .. } | SendError::ProxyResolution(_)) => {
                return Err(String::from("Invalid proxy URL"));
            }
            Err(SendError::ClientBuild(_)) => {
                return Err(String::from("HTTP client configuration failed"));
            }
            Err(error) => {
                return Err(
                    redactor.redact_text(&crate::http::error_body::with_cause_detail(&error))
                );
            }
        };
        notify_fetch_response(base, &response, model).await;
        if response.status().is_success() {
            return Ok(InteractionsResponse { response, redactor });
        }
        let status = response.status().as_u16();
        let response_headers = fetch_header_record(response.headers());
        let body_scan = read_error_body_scan(&mut response, MAX_ERROR_BODY_BYTES, signal)
            .await
            .map_err(|error| {
                if signal.is_cancelled() || matches!(error, SendError::Aborted) {
                    String::from("Request aborted")
                } else {
                    redactor.redact_text(&crate::http::error_body::with_cause_detail(&error))
                }
            })?;
        let classified = classify_interactions_error(
            status,
            &response_headers,
            &body_scan,
            &model.id,
            &redactor,
        );
        let message = classified.message;
        if signal.is_cancelled() {
            return Err(String::from("Request aborted"));
        }
        if classified.final_error {
            return Err(message);
        }
        let decision = provider_retry_decision(
            Some(u32::from(status)),
            &response_headers,
            retry_index,
            retries_remaining,
            &[],
            base.max_retry_delay_ms,
            now_ms(),
            &crate::http::retry::jitter,
        );
        match decision {
            RetryDecision::GiveUp => return Err(message),
            RetryDecision::FailOverCap {
                requested_ms,
                max_ms,
            } => {
                return Err(crate::http::retry::retry_delay_cap_message(
                    requested_ms,
                    max_ms,
                    &message,
                ));
            }
            RetryDecision::Retry { delay_ms } => {
                retries_remaining = retries_remaining.saturating_sub(1);
                drop(response);
                backoff(delay_ms, signal)
                    .await
                    .map_err(|_| String::from("Request aborted"))?;
                retry_index = retry_index.saturating_add(1);
            }
        }
    }
}

/// Plain fetch reports request-phase transport failures as a `TypeError`
/// whose top text is `fetch failed`; `normalizeProviderError` keeps the
/// deepest cause after it.
fn plain_fetch_transport_error(error: &SendError) -> String {
    crate::http::error_body::cause_detail(error).map_or_else(
        || String::from("fetch failed"),
        |detail| {
            if detail.is_empty() {
                String::from("fetch failed")
            } else {
                format!("fetch failed: {detail}")
            }
        },
    )
}

/// Canonical credential forms for one prepared request. Server-controlled
/// metadata is scrubbed before it can be queued; errors are scrubbed before
/// classification output, display truncation or terminal publication.
struct CredentialRedactor {
    secrets: Vec<String>,
}

impl CredentialRedactor {
    fn new(headers: &Map<String, Value>) -> Self {
        let secrets =
            key_and_bearer_header_secrets(headers, &["x-goog-api-key", "api-key", "x-api-key"]);
        Self {
            secrets: canonical_secret_values(secrets.iter().map(String::as_str)),
        }
    }

    fn redact_text(&self, text: &str) -> String {
        redact_with_canonical_secrets(text.to_owned(), &self.secrets)
    }

    fn redact_incomplete_text(&self, text: &str) -> String {
        redact_secret_prefixes_at_end(self.redact_text(text), &self.secrets)
    }
}

/// Fold one successful SSE response through pi's `StepConverter`.
async fn fold_response(
    response: reqwest::Response,
    model: &Model,
    base: &StreamOptions,
    signal: &CancellationToken,
    sender: &mut AssistantStreamSender,
    redactor: &CredentialRedactor,
) -> Result<DoneReason, String> {
    let mut events = SseEventStream::new(response.bytes_stream(), EndOfStream::Flush);
    let mut converter = StepConverter::default();
    loop {
        let next = tokio::select! {
            biased;
            () = signal.cancelled() => return Err(String::from("This operation was aborted")),
            next = events.next() => next,
        };
        let Some(event) = next else { break };
        let event = event.map_err(|error| error.to_string())?;
        if event.data.is_empty() || event.data == "[DONE]" {
            continue;
        }
        let parsed: Value =
            crate::json::from_str(&event.data).map_err(|error| error.to_string())?;
        on_provider_stream_event(base, &parsed, model).await;
        converter.handle(&parsed, model, sender, redactor).await?;
        if converter.status.is_some() {
            break;
        }
    }
    if signal.is_cancelled() {
        return Err(String::from("Request was aborted"));
    }
    let Some(status) = converter.status else {
        return Err(String::from(
            "Google stream ended before interaction.completed",
        ));
    };
    if let Some(raw) = status.text() {
        sender
            .metadata(Metadata::RawStopReason(redactor.redact_text(raw)))
            .await
            .map_err(|_| super::stream_support::closed())?;
    }
    match status.text() {
        Some("completed") => Ok(DoneReason::Stop),
        Some("requires_action") => Ok(DoneReason::ToolUse),
        Some("incomplete") => Ok(DoneReason::Length),
        _ => Err(format!(
            "Interaction ended with status {}",
            status.js_display()
        )),
    }
}

/// The fold state upstream keeps in `StepConverter`.
#[derive(Default)]
struct StepConverter {
    blocks: HashMap<StepKey, OpenBlock>,
    next_object_key: u64,
    response_id_truthy: bool,
    status: Option<TerminalStatus>,
}

/// JavaScript `Map` keys use the wire value's type and numeric value, not
/// the schema's intended integer type. Object and array keys use identity,
/// so separately parsed events can never share one.
#[derive(Eq, Hash, PartialEq)]
enum StepKey {
    Undefined,
    Null,
    Bool(bool),
    Number(u64),
    String(String),
    ObjectIdentity(u64),
}

enum OpenBlock {
    Text {
        index: usize,
        text: String,
    },
    Thinking {
        index: usize,
        thinking: String,
        signature: Option<String>,
    },
    ToolCall {
        index: usize,
    },
}

/// The unvalidated terminal status as JavaScript receives it. Canonical
/// raw-stop metadata can only represent strings, but malformed non-string
/// values still terminate the stream in-band upstream.
enum TerminalStatus {
    Text(String),
    Null,
    Bool(bool),
    Number(f64),
    Array(Vec<Value>),
    Object,
}

impl TerminalStatus {
    fn from_value(value: &Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(value) => Self::Bool(*value),
            Value::Number(value) => Self::Number(value.as_f64().unwrap_or(f64::NAN)),
            Value::String(value) => Self::Text(value.clone()),
            Value::Array(values) => Self::Array(values.clone()),
            Value::Object(_) => Self::Object,
        }
    }

    fn text(&self) -> Option<&str> {
        match self {
            Self::Text(value) => Some(value),
            _ => None,
        }
    }

    fn js_display(&self) -> String {
        match self {
            Self::Text(value) => value.clone(),
            Self::Null => String::from("null"),
            Self::Bool(value) => value.to_string(),
            Self::Number(value) => crate::text::js_number_to_string(*value),
            Self::Array(values) => js_array_display(values),
            Self::Object => String::from("[object Object]"),
        }
    }
}

/// JavaScript array-to-string conversion over plain JSON values. Nested
/// arrays recurse rather than becoming objects; null elements are empty.
fn js_array_display(items: &[Value]) -> String {
    items
        .iter()
        .map(|value| match value {
            Value::Null => String::new(),
            Value::Bool(value) => value.to_string(),
            Value::Number(value) => {
                crate::text::js_number_to_string(value.as_f64().unwrap_or(f64::NAN))
            }
            Value::String(value) => value.clone(),
            Value::Array(nested) => js_array_display(nested),
            Value::Object(_) => String::from("[object Object]"),
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn number_key(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else if value.is_nan() {
        f64::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

/// Reading `.type` throws only for `undefined` and `null`; other primitive
/// values merely have no `type` property.
fn type_read_error(value: Option<&Value>) -> Option<String> {
    match value {
        None => Some(String::from(
            "Cannot read properties of undefined (reading 'type')",
        )),
        Some(Value::Null) => Some(String::from(
            "Cannot read properties of null (reading 'type')",
        )),
        _ => None,
    }
}

/// Integer-valued JSON numbers are integers to JavaScript no matter how
/// they were spelled (`1`, `1.0` or `1e2`). Absent optional counts remain
/// zero; fractional wire values are outside the schema and do not become a
/// different integer here.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the guard below restricts the input to integral values in u64 range"
)]
fn json_count(value: Option<&Value>) -> u64 {
    let Some(value) = value else { return 0 };
    if let Some(value) = value.as_u64() {
        return value;
    }
    let Some(value) = value.as_f64() else {
        return 0;
    };
    if value.is_finite() && value >= 0.0 && value.fract() == 0.0 && value <= u64::MAX as f64 {
        value as u64
    } else {
        0
    }
}

impl StepConverter {
    fn step_key(&mut self, value: Option<&Value>) -> StepKey {
        match value {
            None => StepKey::Undefined,
            Some(Value::Null) => StepKey::Null,
            Some(Value::Bool(value)) => StepKey::Bool(*value),
            Some(Value::Number(value)) => {
                StepKey::Number(number_key(value.as_f64().unwrap_or(f64::NAN)))
            }
            Some(Value::String(value)) => StepKey::String(value.clone()),
            Some(Value::Array(_) | Value::Object(_)) => {
                self.next_object_key = self.next_object_key.wrapping_add(1);
                StepKey::ObjectIdentity(self.next_object_key)
            }
        }
    }

    async fn handle(
        &mut self,
        event: &Value,
        model: &Model,
        sender: &mut AssistantStreamSender,
        redactor: &CredentialRedactor,
    ) -> Result<(), String> {
        if event.is_null() {
            return Err(String::from(
                "Cannot read properties of null (reading 'event_type')",
            ));
        }
        match event.get("event_type").and_then(Value::as_str) {
            Some("step.start") => {
                let key = self.step_key(event.get("index"));
                self.start(key, event.get("step"), sender).await?;
            }
            Some("step.delta") => {
                let key = self.step_key(event.get("index"));
                self.delta(key, event.get("delta"), sender).await?;
            }
            Some("step.stop") => {
                let key = self.step_key(event.get("index"));
                self.stop(key, sender).await?;
            }
            Some("interaction.completed") => {
                self.complete(event.get("interaction"), model, sender, redactor)
                    .await?;
            }
            Some("error") => {
                let message = event
                    .get("error")
                    .and_then(|error| error.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or("Google stream error");
                return Err(message.to_owned());
            }
            _ => {}
        }
        Ok(())
    }

    async fn start(
        &mut self,
        wire_index: StepKey,
        step: Option<&Value>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        if let Some(error) = type_read_error(step) {
            return Err(error);
        }
        let Some(step_type) = step
            .and_then(|step| step.get("type"))
            .and_then(Value::as_str)
        else {
            return Ok(());
        };
        match step_type {
            "thought" => {
                let signature = step
                    .and_then(|step| step.get("signature"))
                    .and_then(Value::as_str)
                    .filter(|signature| !signature.is_empty())
                    .map(str::to_owned);
                let index = sender
                    .thinking_start_with(ThinkingContent {
                        thinking: String::new(),
                        thinking_signature: signature.clone(),
                        redacted: None,
                    })
                    .await
                    .map_err(|_| super::stream_support::closed())?;
                self.blocks.insert(
                    wire_index,
                    OpenBlock::Thinking {
                        index,
                        thinking: String::new(),
                        signature,
                    },
                );
            }
            "model_output" => {
                let index = sender
                    .text_start()
                    .await
                    .map_err(|_| super::stream_support::closed())?;
                self.blocks.insert(
                    wire_index,
                    OpenBlock::Text {
                        index,
                        text: String::new(),
                    },
                );
            }
            "function_call" => {
                let call = ToolCall {
                    id: step
                        .and_then(|step| step.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    name: step
                        .and_then(|step| step.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    arguments: Map::new(),
                    thought_signature: None,
                    namespace: None,
                    arguments_error: None,
                };
                let index = sender
                    .toolcall_start(call)
                    .await
                    .map_err(|_| super::stream_support::closed())?;
                self.blocks
                    .insert(wire_index, OpenBlock::ToolCall { index });
            }
            _ => {}
        }
        Ok(())
    }

    async fn delta(
        &mut self,
        wire_index: StepKey,
        delta: Option<&Value>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        let Some(block) = self.blocks.get_mut(&wire_index) else {
            return Ok(());
        };
        if let Some(error) = type_read_error(delta) {
            return Err(error);
        }
        let Some(delta_type) = delta
            .and_then(|delta| delta.get("type"))
            .and_then(Value::as_str)
        else {
            return Ok(());
        };
        match (block, delta_type) {
            (OpenBlock::Text { index, text }, "text") => {
                let piece = delta
                    .and_then(|delta| delta.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                text.push_str(piece);
                sender
                    .text_delta(*index, piece)
                    .await
                    .map_err(|_| super::stream_support::closed())?;
            }
            (
                OpenBlock::Thinking {
                    index, thinking, ..
                },
                "thought_summary",
            ) => {
                let piece = delta
                    .and_then(|delta| delta.get("content"))
                    .filter(|content| content.get("type").and_then(Value::as_str) == Some("text"))
                    .and_then(|content| content.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if piece.is_empty() {
                    return Ok(());
                }
                thinking.push_str(piece);
                sender
                    .thinking_delta(*index, piece)
                    .await
                    .map_err(|_| super::stream_support::closed())?;
            }
            (
                OpenBlock::Thinking {
                    index,
                    thinking: _,
                    signature,
                },
                "thought_signature",
            ) => {
                let piece = delta
                    .and_then(|delta| delta.get("signature"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                signature.get_or_insert_with(String::new).push_str(piece);
                sender
                    .thinking_signature_append(*index, piece)
                    .await
                    .map_err(|_| super::stream_support::closed())?;
            }
            (OpenBlock::ToolCall { index }, "arguments_delta") => {
                let piece = delta
                    .and_then(|delta| delta.get("arguments"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if piece.is_empty() {
                    return Ok(());
                }
                sender
                    .toolcall_delta(*index, piece)
                    .await
                    .map_err(|_| super::stream_support::closed())?;
            }
            _ => {}
        }
        Ok(())
    }

    async fn stop(
        &mut self,
        wire_index: StepKey,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        let Some(block) = self.blocks.remove(&wire_index) else {
            return Ok(());
        };
        match block {
            OpenBlock::Text { index, text } => {
                sender
                    .text_end(
                        index,
                        TextContent {
                            text,
                            text_signature: None,
                        },
                    )
                    .await
                    .map_err(|_| super::stream_support::closed())?;
            }
            OpenBlock::Thinking {
                index,
                thinking,
                signature,
            } => {
                sender
                    .thinking_end(
                        index,
                        ThinkingContent {
                            thinking,
                            thinking_signature: signature,
                            redacted: None,
                        },
                    )
                    .await
                    .map_err(|_| super::stream_support::closed())?;
            }
            OpenBlock::ToolCall { index } => {
                sender
                    .toolcall_end(index)
                    .await
                    .map_err(|_| super::stream_support::closed())?;
            }
        }
        Ok(())
    }

    async fn complete(
        &mut self,
        interaction: Option<&Value>,
        model: &Model,
        sender: &mut AssistantStreamSender,
        redactor: &CredentialRedactor,
    ) -> Result<(), String> {
        match interaction {
            None => {
                return Err(String::from(
                    "Cannot destructure property 'status' of 'event.interaction' as it is undefined.",
                ));
            }
            Some(Value::Null) => {
                return Err(String::from(
                    "Cannot destructure property 'status' of 'event.interaction' as it is null.",
                ));
            }
            _ => {}
        }
        if !self.response_id_truthy
            && let Some(id_value) = interaction.and_then(|interaction| interaction.get("id"))
        {
            // `output.responseId ||= id`: once a truthy value is present,
            // later completed frames cannot replace it. Only string values
            // are representable in the typed metadata channel, but every
            // wire type still participates in JavaScript truthiness.
            match id_value {
                Value::String(id) => {
                    sender
                        .metadata(Metadata::ResponseId(redactor.redact_text(id)))
                        .await
                        .map_err(|_| super::stream_support::closed())?;
                    self.response_id_truthy = !id.is_empty();
                }
                Value::Bool(value) => self.response_id_truthy = *value,
                Value::Number(value) => {
                    self.response_id_truthy = value
                        .as_f64()
                        .is_some_and(|value| value != 0.0 && !value.is_nan());
                }
                Value::Array(_) | Value::Object(_) => self.response_id_truthy = true,
                Value::Null => {}
            }
        }
        if let Some(usage) = interaction
            .and_then(|interaction| interaction.get("usage"))
            .filter(|usage| is_truthy(usage))
        {
            let count = |key: &str| json_count(usage.get(key));
            let cached = count("total_cached_tokens");
            let thought = count("total_thought_tokens");
            let mut usage_out = Usage {
                input: count("total_input_tokens").saturating_sub(cached),
                output: count("total_output_tokens").saturating_add(thought),
                cache_read: cached,
                cache_write: 0,
                reasoning: Some(thought),
                total_tokens: count("total_tokens"),
                ..Usage::default()
            };
            calculate_cost(model, &mut usage_out);
            sender
                .metadata(Metadata::Usage(usage_out))
                .await
                .map_err(|_| super::stream_support::closed())?;
        }
        if let Some(status) = interaction.and_then(|interaction| interaction.get("status")) {
            self.status = Some(TerminalStatus::from_value(status));
        }
        Ok(())
    }
}

/// The classified provider error: `final_error` is upstream's `final`,
/// which makes the thrown error carry no status and therefore no retry.
struct ClassifiedError {
    message: String,
    final_error: bool,
}

struct ParsedProviderError {
    /// The display text before redaction: exact for a capped body, the
    /// bounded scan prefix of `error.message` for an over-cap body.
    message: String,
    /// Upstream regex/substring facts collected over the complete
    /// classification text even when display text is bounded.
    facts: super::google_interactions_error_scan::MessageFacts,
    /// The display-safe rendering, bounded like other provider errors.
    display_message: String,
    /// Original `ErrorInfo` reason for classification only; it is never
    /// published, so redaction must not rewrite it.
    reason: Option<String>,
    quota_limit_zero: bool,
    quota_allowance: bool,
    /// A null property access upstream does not catch while reading the
    /// provider error shape.
    shape_error: Option<ErrorShapeError>,
    /// Whether `message` is the prefix of a longer wire string rather than
    /// the complete provider text.
    message_incomplete: bool,
    /// Complete decoded message length in UTF-16 units.
    message_utf16_len: usize,
}

fn truncate_error_text_with_len(text: &str, utf16_len: usize, max_chars: usize) -> String {
    if utf16_len <= max_chars {
        return text.to_owned();
    }
    format!(
        "{}... [truncated {} chars]",
        crate::text::owned_slice(text, 0, max_chars),
        utf16_len - max_chars
    )
}

impl ParsedProviderError {
    fn new(
        message: String,
        reason: Option<String>,
        quota_limit_zero: bool,
        quota_allowance: bool,
        message_incomplete: bool,
        message_utf16_len: usize,
    ) -> Self {
        let display_message = truncate_error_text_with_len(
            &message,
            message_utf16_len,
            MAX_PROVIDER_ERROR_BODY_CHARS,
        );
        let facts = super::google_interactions_error_scan::MessageFacts::scan(&message);
        Self {
            message,
            facts,
            display_message,
            reason,
            quota_limit_zero,
            quota_allowance,
            shape_error: None,
            message_incomplete,
            message_utf16_len,
        }
    }

    fn shape_error(shape: ErrorShapeError) -> Self {
        let message = shape.text().to_owned();
        let len = crate::text::js_len(&message);
        let mut parsed = Self::new(message, None, false, false, false, len);
        parsed.shape_error = Some(shape);
        parsed
    }

    /// Scrub before the classifier composes or truncates display text.
    /// When redaction changes the text, measure the redacted rendering
    /// rather than leaking the original credential length in the suffix.
    fn redact(&mut self, redactor: &CredentialRedactor) {
        let redacted = if self.message_incomplete {
            redactor.redact_incomplete_text(&self.message)
        } else {
            redactor.redact_text(&self.message)
        };
        let display_len = if redacted == self.message {
            self.message_utf16_len
        } else {
            crate::text::js_len(&redacted)
        };
        self.message = redacted;
        self.display_message =
            truncate_error_text_with_len(&self.message, display_len, MAX_PROVIDER_ERROR_BODY_CHARS);
    }
}

enum RateLimit {
    PerMinute,
    NotOnPlan,
    Allowance {
        explained: bool,
        reset_seconds: Option<f64>,
    },
}

const UPGRADE_URL: &str = "https://ai.dev/ultra";
const GUIDE_URL: &str = "https://ai.dev/connect";
const SIGN_IN_AGAIN: &str = "Run /login to sign in again.";
const MIN_RESET_SECONDS: f64 = 300.0;

fn classify_interactions_error(
    status: u16,
    headers: &HeaderRecord,
    body: &super::google_interactions_error_scan::ErrorBodyScan,
    model_id: &str,
    redactor: &CredentialRedactor,
) -> ClassifiedError {
    let mut error = parse_error_body_scan(body);
    error.redact(redactor);
    if error.shape_error.is_some() {
        return ClassifiedError {
            message: error.display_message,
            final_error: true,
        };
    }
    let message = |hint: Option<String>| {
        [
            status.to_string(),
            error.display_message.clone(),
            hint.unwrap_or_default(),
        ]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
    };
    if status == 429 {
        match classify_rate_limit(&error, headers) {
            RateLimit::PerMinute => {
                return ClassifiedError {
                    message: message(None),
                    final_error: false,
                };
            }
            RateLimit::NotOnPlan => {
                return ClassifiedError {
                    message: message(Some(not_on_plan(model_id))),
                    final_error: true,
                };
            }
            RateLimit::Allowance {
                explained,
                reset_seconds,
            } => {
                let resets_in = reset_seconds.map(format_quota_duration);
                let learn_more = format!("Learn more: {GUIDE_URL}");
                let hint = if explained {
                    [
                        resets_in.map(|reset| format!("Resets in {reset}.")),
                        Some(learn_more),
                    ]
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>()
                    .join(" ")
                } else {
                    let reset =
                        resets_in.map_or_else(String::new, |reset| format!(" (resets in {reset})"));
                    format!(
                        "Monthly Google AI Ultra allowance reached{reset}. Use a Gemini API key until then. {learn_more}"
                    )
                };
                return ClassifiedError {
                    message: message(Some(hint)),
                    final_error: true,
                };
            }
        }
    }
    ClassifiedError {
        message: message(hint_for(status, &error, model_id)),
        final_error: false,
    }
}

fn classify_rate_limit(error: &ParsedProviderError, headers: &HeaderRecord) -> RateLimit {
    let retry_after = headers
        .get("retry-after")
        .map_or(f64::NAN, crate::text::js_number_from_str);
    let wait = (retry_after.is_finite() && retry_after >= 0.0).then_some(retry_after);
    let allowance_message = error.facts.allowance_message;
    let sanitized = error.facts.sanitized_rate_limit;
    // A tier-upgrade text with no retry time is Google's zero-limit answer
    // for a model or feature outside the plan.
    let upgrade_only = error.facts.upgrade_tier && !error.facts.retry_in && wait.is_none();
    if error.facts.sanitized_limit_zero
        || (!allowance_message && (error.quota_limit_zero || upgrade_only))
    {
        return RateLimit::NotOnPlan;
    }
    if allowance_message
        || sanitized
        || error.quota_allowance
        || wait.is_some_and(|wait| wait >= MIN_RESET_SECONDS)
    {
        return RateLimit::Allowance {
            explained: allowance_message,
            reset_seconds: wait.filter(|wait| *wait >= MIN_RESET_SECONDS),
        };
    }
    RateLimit::PerMinute
}

fn hint_for(status: u16, error: &ParsedProviderError, model_id: &str) -> Option<String> {
    if status == 400 && error.facts.not_supported_for_quota {
        return Some(not_on_plan(model_id));
    }
    if status == 401 {
        return Some(SIGN_IN_AGAIN.to_owned());
    }
    if status == 403
        && (error.reason.as_deref() == Some("ACCESS_TOKEN_SCOPE_INSUFFICIENT")
            || error.facts.insufficient_authentication_scopes)
    {
        return Some(SIGN_IN_AGAIN.to_owned());
    }
    if status == 403
        && (error.reason.as_deref() == Some("SERVICE_DISABLED")
            || error.facts.oauth_client_not_authorized)
    {
        return Some(String::from(
            "The Google AI Ultra plan is currently unavailable in Pi.",
        ));
    }
    if status == 402 || status == 403 {
        return Some(format!(
            "Your Google account does not have an eligible Google AI Ultra plan. Upgrade at {UPGRADE_URL}, or use a Gemini API key."
        ));
    }
    None
}

fn not_on_plan(model_id: &str) -> String {
    format!("{model_id} is not available on the Google AI Ultra plan. Choose another model.")
}

/// Parse a bounded error scan. Bodies inside the transport cap use the
/// exact upstream parser. Past the cap, classification uses the facts
/// streamed out of the complete body; only bounded prefixes ever become
/// display text.
fn parse_error_body_scan(
    scan: &super::google_interactions_error_scan::ErrorBodyScan,
) -> ParsedProviderError {
    if !scan.truncated {
        return parse_error_body(&scan.prefix);
    }
    if scan.facts.valid
        && let Some(message) = &scan.facts.message
    {
        if let Some(shape) = scan.facts.shape_error {
            return ParsedProviderError::shape_error(shape);
        }
        let mut parsed = ParsedProviderError::new(
            message.text.clone(),
            scan.facts.reason.clone(),
            scan.facts.quota_limit_zero,
            scan.facts.quota_allowance,
            message.truncated,
            message.utf16_len,
        );
        parsed.facts = scan.facts.message_facts;
        return parsed;
    }
    let fallback_text = js_trim(&scan.prefix).to_owned();
    let fallback_len = crate::text::js_len(&fallback_text);
    let mut fallback =
        ParsedProviderError::new(fallback_text, None, false, false, true, fallback_len);
    fallback.facts = scan.facts.body_facts;
    fallback
}

fn parse_error_body(body: &str) -> ParsedProviderError {
    let trimmed = js_trim(body);
    let json_text = if trimmed.starts_with('{') || trimmed.starts_with('[') {
        Some(trimmed.to_owned())
    } else {
        trimmed
            .split('\n')
            .find_map(|line| line.strip_prefix("data:").map(js_trim))
            .map(str::to_owned)
    };
    let fallback = || {
        let message = trimmed.to_owned();
        let len = crate::text::js_len(&message);
        ParsedProviderError::new(message, None, false, false, false, len)
    };
    let Ok(parsed) = crate::json::from_str::<Value>(&json_text.unwrap_or_default()) else {
        return fallback();
    };
    let first = match &parsed {
        Value::Array(items) => items.first().unwrap_or(&parsed),
        other => other,
    };
    let Some(error) = first.get("error") else {
        return fallback();
    };
    let Some(message) = error.get("message").and_then(Value::as_str) else {
        return fallback();
    };
    let empty = Vec::new();
    let details = error
        .get("details")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    if detail_type_scan_throws(details, "google.rpc.ErrorInfo") {
        return ParsedProviderError::shape_error(ErrorShapeError::DetailType);
    }
    let reason = details
        .iter()
        .find(|detail| {
            detail
                .get("@type")
                .is_some_and(|value| js_string_conversion_ends_with(value, "google.rpc.ErrorInfo"))
        })
        .and_then(|detail| detail.get("reason"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    if detail_type_scan_throws(details, "google.rpc.QuotaFailure") {
        return ParsedProviderError::shape_error(ErrorShapeError::DetailType);
    }
    let violations = details
        .iter()
        .find(|detail| {
            detail.get("@type").is_some_and(|value| {
                js_string_conversion_ends_with(value, "google.rpc.QuotaFailure")
            })
        })
        .and_then(|detail| detail.get("violations"))
        .and_then(Value::as_array);
    if let Some(list) = violations
        && violation_scan_throws(list)
    {
        return ParsedProviderError::shape_error(ErrorShapeError::QuotaId);
    }
    let violation = violations.and_then(|list| {
        list.iter()
            .find(|violation| is_allowance_violation(violation))
            .or_else(|| list.first())
    });
    let limit = violation
        .and_then(|violation| violation.get("quotaValue"))
        .and_then(|value| match value {
            Value::Number(number) => number.as_f64(),
            Value::String(text) if !js_trim(text).is_empty() => {
                Some(crate::text::js_number_from_str(text))
            }
            _ => None,
        })
        .filter(|value| value.is_finite());
    let quota_limit_zero = limit == Some(0.0);
    let message = message.to_owned();
    let message_len = crate::text::js_len(&message);
    ParsedProviderError::new(
        message,
        reason,
        quota_limit_zero,
        violation.is_some_and(is_allowance_violation),
        false,
        message_len,
    )
}

/// Whether upstream's detail `.find` reaches a null before the first type
/// match. Property access on numbers, strings, arrays and objects is safe;
/// null is the only JSON value that throws here.
fn detail_type_scan_throws(details: &[Value], suffix: &str) -> bool {
    for detail in details {
        if detail.is_null() {
            return true;
        }
        if detail
            .get("@type")
            .is_some_and(|value| js_string_conversion_ends_with(value, suffix))
        {
            return false;
        }
    }
    false
}

/// Whether upstream's allowance `.find` reaches a null violation before
/// the first allowance match.
fn violation_scan_throws(violations: &[Value]) -> bool {
    for violation in violations {
        if violation.is_null() {
            return true;
        }
        if is_allowance_violation(violation) {
            return false;
        }
    }
    false
}

/// Whether JavaScript `String(value)` ends with `suffix` for a JSON value.
/// Arrays join their elements with commas, so only their last element can
/// determine the suffix; plain objects, numbers, booleans and null cannot
/// end in the alphabetic detail-type suffixes used upstream.
fn js_string_conversion_ends_with(value: &Value, suffix: &str) -> bool {
    match value {
        Value::String(text) => text.ends_with(suffix),
        Value::Array(items) => items
            .last()
            .is_some_and(|last| js_string_conversion_ends_with(last, suffix)),
        _ => false,
    }
}

fn is_allowance_violation(violation: &Value) -> bool {
    violation
        .get("quotaId")
        .and_then(Value::as_str)
        .is_some_and(quota_id_is_allowance)
}

fn format_quota_duration(seconds: f64) -> String {
    let total_minutes = (seconds / 60.0).ceil();
    let days = (total_minutes / 1_440.0).floor();
    let hours = ((total_minutes % 1_440.0) / 60.0).floor();
    let minutes = total_minutes % 60.0;
    let days_text = crate::text::js_number_to_string(days);
    let hours_text = crate::text::js_number_to_string(hours);
    let minutes_text = crate::text::js_number_to_string(minutes);
    if days > 0.0 {
        return format!("{days_text}d {hours_text}h");
    }
    if hours > 0.0 {
        return format!("{hours_text}h {minutes_text}m");
    }
    format!("{minutes_text}m")
}
