// Ported from earendil-works/pi packages/ai/src/utils/headers.ts (MIT).
//! What every HTTP adapter's `stream` shares: the initial `output`
//! message, the request policy, the `onResponse` call and the terminal
//! event.

use std::sync::Arc;

use futures::{Stream, StreamExt, TryStreamExt};
use serde_json::{Map, Value};

use crate::http::client::{
    ErrorResponseObserver, HttpClient, PostHeaders, PreparedPost, ProviderPostOutcome,
    ProviderPostRequest, ProviderProtocol, RequestPolicy, ResponseCallback, SendError,
};
use crate::http::retry::jitter;
use crate::http::sse::{EndOfStream, SseEvent, SseEventStream, SseStreamError};
use crate::options::{ResponseMetadata, StreamOptions};
use crate::stream::accumulator::wall_ms;
use crate::stream::publication::{CredentialPublication, ProviderFailure};
use crate::stream::{AssistantStreamSender, DoneReason, ErrorReason, Metadata};
use crate::types::message::AssistantMessage;
use crate::types::model::Model;

/// Bounded capacity of an adapter's event channel.
pub(super) const STREAM_CAPACITY: usize = 64;

/// Provider hooks and assistant partials must see the same projection. A
/// later delta can complete an echo, even across interleaved open blocks.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Field {
    Text(u64),
    Thinking(u64),
}

pub(super) enum Fragment<'a> {
    Piece(Field, &'a mut String),
    Tool {
        index: u64,
        id: &'a str,
        name: &'a str,
        input: Option<&'a Value>,
    },
    Argument(u64, &'a str),
    End(u64),
    Other,
}

#[derive(Clone, Copy)]
pub(super) enum Settlement {
    Complete,
    Truncated,
}

enum Hold {
    Ready,
    // Offset of the first byte that a continuation could complete.
    Prefix(usize),
    Tool(u64),
}

const UNSAFE_TOOL: &str = "Provider tool call withheld: credential echo";

pub(super) trait DeltaEvent {
    fn fragment(&mut self) -> Fragment<'_>;
}

struct Held<E> {
    event: E,
    bytes: usize,
    hold: Hold,
}

pub(super) struct DeltaQueue<E> {
    held: std::collections::VecDeque<Held<E>>,
    bytes: usize,
}

impl<E: DeltaEvent> DeltaQueue<E> {
    pub(super) const fn new() -> Self {
        Self {
            held: std::collections::VecDeque::new(),
            bytes: 0,
        }
    }

    pub(super) fn push(
        &mut self,
        mut event: E,
        bytes: usize,
        sender: &AssistantStreamSender,
    ) -> Result<(), String> {
        // A hostile stream can leave one prefix unresolved and keep sending
        // unrelated (even empty) records. Bound both payload and overhead.
        if self.held.len() >= 1024 || bytes > MAX_RESPONSE_BYTES - self.bytes {
            return Err("Provider delta lookahead limit exceeded".into());
        }
        let hold = match event.fragment() {
            Fragment::Other => Hold::Ready,
            Fragment::End(index) => {
                self.end_block(index, sender)?;
                Hold::Ready
            }
            Fragment::Piece(key, piece) => self.project(key, piece, sender),
            Fragment::Tool {
                index,
                id,
                name,
                input,
            } => {
                let matcher = sender.redactor();
                if !matcher.safe_to_replay(id)
                    || !matcher.safe_to_replay(name)
                    || input.is_some_and(|value| !matcher.safe_json(value))
                {
                    return Err(UNSAFE_TOOL.into());
                }
                Hold::Tool(index)
            }
            Fragment::Argument(index, _) => Hold::Tool(index),
        };
        self.bytes += bytes;
        self.held.push_back(Held { event, bytes, hold });
        Ok(())
    }

    // Tool arguments are executable. Check the intact wire and decoded
    // document before releasing even the start, never edit an argument.
    fn end_block(&mut self, index: u64, sender: &AssistantStreamSender) -> Result<(), String> {
        use crate::json::streaming::{JsonChange, ToolCallArgumentsStream};
        let matcher = sender.redactor();
        let mut input = ToolCallArgumentsStream::new();
        for item in &mut self.held {
            // Use the accumulator's parser: a later duplicate key can hide
            // a decoded number that was visible in an earlier partial.
            if matches!(item.hold, Hold::Tool(key) if key == index)
                && let Fragment::Argument(_, piece) = item.event.fragment()
                && input.append(piece).iter().any(|change| {
                    matches!(change, JsonChange::Set { value, .. } if !matcher.safe_json(value))
                })
            {
                return Err(UNSAFE_TOOL.into());
            }
        }
        if !input.text().is_empty()
            && (!matcher.safe_to_replay(input.text())
                || !matcher.safe_json(&Value::Object(input.finish().arguments)))
        {
            return Err(UNSAFE_TOOL.into());
        }
        for item in &mut self.held {
            let key = match item.hold {
                Hold::Ready => continue,
                Hold::Tool(key) => key,
                Hold::Prefix(_) => match item.event.fragment() {
                    Fragment::Piece(Field::Text(key) | Field::Thinking(key), _) => key,
                    _ => continue,
                },
            };
            if key == index {
                item.hold = Hold::Ready;
            }
        }
        Ok(())
    }

    fn pending(&mut self, key: Field) -> impl Iterator<Item = (&mut String, &mut Hold)> {
        self.held
            .iter_mut()
            .filter(|item| matches!(item.hold, Hold::Prefix(_)))
            .filter_map(move |item| match item.event.fragment() {
                Fragment::Piece(field, text) if field == key => Some((text, &mut item.hold)),
                _ => None,
            })
    }

    fn project(&mut self, key: Field, piece: &mut String, sender: &AssistantStreamSender) -> Hold {
        let mut joined = String::new();
        for (text, _) in self.pending(key) {
            joined.push_str(text);
        }
        joined.push_str(piece);
        let display = sender.publication().text(joined.clone());
        if joined != display {
            // A match may span several records or change length on decoding.
            // Keep their envelopes, publishing the replacement only once.
            for (text, hold) in self.pending(key) {
                text.clear();
                *hold = Hold::Ready;
            }
            *piece = display;
            return prefix_hold(sender.redactor().delta_boundary(piece), piece.len());
        }
        let boundary = sender.redactor().delta_boundary(&joined);
        let mut offset = 0;
        for (text, hold) in self.pending(key) {
            *hold = prefix_hold(boundary.saturating_sub(offset), text.len());
            offset += text.len();
        }
        prefix_hold(boundary.saturating_sub(offset), piece.len())
    }

    pub(super) fn ready(&mut self) -> impl Iterator<Item = E> {
        let count = self
            .held
            .iter()
            .take_while(|item| matches!(item.hold, Hold::Ready))
            .count();
        self.held.drain(..count).map(|item| {
            self.bytes -= item.bytes;
            item.event
        })
    }

    pub(super) fn finish(
        mut self,
        end: Settlement,
        sender: &AssistantStreamSender,
    ) -> Result<impl Iterator<Item = E> + use<E>, String> {
        // A final message may have omitted individual block stops. Verify
        // those tools too; a broken transport cannot vouch for any open call.
        if matches!(end, Settlement::Complete) {
            while let Some(index) = self.held.iter().find_map(|item| match item.hold {
                Hold::Tool(index) => Some(index),
                _ => None,
            }) {
                self.end_block(index, sender)?;
            }
        }
        Ok(self.held.into_iter().filter_map(move |mut item| {
            if matches!(item.hold, Hold::Tool(_)) {
                return None;
            }
            if matches!(end, Settlement::Truncated)
                && let Hold::Prefix(safe) = item.hold
                && let Fragment::Piece(_, text) = item.event.fragment()
            {
                text.truncate(safe);
                text.push_str("<redacted>");
            }
            Some(item.event)
        }))
    }
}

const fn prefix_hold(safe: usize, len: usize) -> Hold {
    if safe < len {
        Hold::Prefix(safe)
    } else {
        Hold::Ready
    }
}

/// The `output` literal upstream adapters start every response from.
pub(super) fn initial_message(model: &Model) -> AssistantMessage {
    AssistantMessage::empty(model, wall_ms())
}

/// The request policy from upstream's `timeoutMs`, `maxRetries` and
/// `maxRetryDelayMs` options; absent ones keep the defaults.
pub(super) fn request_policy(options: &StreamOptions) -> RequestPolicy {
    let defaults = RequestPolicy::default();
    RequestPolicy {
        timeout: options
            .timeout_ms
            .map_or(defaults.timeout, std::time::Duration::from_millis),
        max_retries: options.max_retries.unwrap_or(defaults.max_retries),
        max_retry_delay_ms: options.max_retry_delay_ms,
    }
}

/// String-valued request headers as name/value pairs.
pub(super) fn header_pairs(headers: &Map<String, Value>) -> Vec<(&str, &str)> {
    headers
        .iter()
        .filter_map(|(name, value)| value.as_str().map(|v| (name.as_str(), v)))
        .collect()
}

/// Fetch sends one byte per UTF-16 code unit. Preparation has already
/// rejected units above 255, so the low byte is the complete value.
pub(super) fn byte_string_headers(headers: &Map<String, Value>) -> Vec<(&str, Vec<u8>)> {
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

pub(super) use crate::http::headers::response_status_text;

#[derive(Debug)]
enum BodyError {
    Read(reqwest::Error),
    TooLarge,
}

/// Cumulative inbound data limit, independent of individual frame limits.
pub(super) const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

pub(super) fn response_too_large(protocol: &str) -> String {
    format!("{protocol} response exceeded the {MAX_RESPONSE_BYTES} byte limit")
}

/// Count the entire response body, including heartbeats discarded by the decoder.
pub(super) fn bounded_sse(
    response: reqwest::Response,
    protocol: &'static str,
) -> impl Stream<Item = Result<SseEvent, String>> {
    let mut remaining = MAX_RESPONSE_BYTES;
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
    SseEventStream::new(chunks, EndOfStream::Flush).map_err(move |error| match error {
        SseStreamError::Source(BodyError::TooLarge) => response_too_large(protocol),
        SseStreamError::Source(BodyError::Read(error)) => SseStreamError::Source(error).to_string(),
        SseStreamError::Limit(error) => error.to_string(),
    })
}

/// `options.onResponse` with the status and lowercase response headers.
pub(super) async fn notify_response(
    options: &StreamOptions,
    response: &reqwest::Response,
    model: &Model,
) {
    if let Some(on_response) = &options.on_response {
        let metadata = ResponseMetadata {
            status: response.status().as_u16(),
            headers: headers_to_record(response.headers()),
        };
        on_response(&metadata, model).await;
    }
}

/// Race a response or provider-event hook against `signal`, polling the hook
/// first so a ready callback that cancels `signal` still completes in pinned
/// order while a pending callback is dropped immediately on cancellation.
pub(super) async fn await_hook<F>(future: F, signal: &tokio_util::sync::CancellationToken) -> bool
where
    F: Future<Output = ()>,
{
    tokio::select! {
        biased;
        () = future => true,
        () = signal.cancelled() => false,
    }
}

/// Google's SDK attaches the very same projected headers to every chunk.
/// Returns `None` if a pending `onResponse` hook was dropped on cancellation.
pub(super) async fn publish_response(
    sender: &AssistantStreamSender,
    options: &StreamOptions,
    response: &reqwest::Response,
    model: &Model,
    signal: &tokio_util::sync::CancellationToken,
) -> Option<Map<String, Value>> {
    let metadata = sender.publication().response(response);
    if let Some(hook) = &options.on_response
        && !await_hook(hook(&metadata, model), signal).await
    {
        return None;
    }
    Some(metadata.headers)
}

/// The retry-loop error-response observer that forwards upstream's
/// `onErrorResponse` notifications to `options.onResponse`.
pub(super) fn error_response_observer(
    options: &StreamOptions,
    model: &Model,
) -> Option<ErrorResponseObserver> {
    let hook = options.on_response.clone()?;
    let model = model.clone();
    Some(Arc::new(move |status, headers| {
        let metadata = ResponseMetadata {
            status,
            headers: headers
                .iter()
                .map(|(name, value)| (name.to_owned(), Value::from(value)))
                .collect(),
        };
        let hook = Arc::clone(&hook);
        let model = model.clone();
        Box::pin(async move {
            hook(&metadata, &model).await;
        })
    }))
}

fn provider_response_callback(
    options: &StreamOptions,
    model: &Model,
) -> Option<Arc<ResponseCallback>> {
    let hook = options.on_response.clone()?;
    let model = model.clone();
    Some(Arc::new(move |metadata: ResponseMetadata| {
        let hook = Arc::clone(&hook);
        let model = model.clone();
        Box::pin(async move {
            hook(&metadata, &model).await;
        })
    }))
}

/// Prepared inputs for a scoped Anthropic, Gemini or Vertex POST request.
pub(super) struct ScopedPost<'a> {
    pub url: &'a str,
    pub body: &'a bytes::Bytes,
    pub post: PreparedPost,
    pub publication: &'a CredentialPublication,
    pub protocol: ProviderProtocol,
}

/// Scoped provider POST for Anthropic, Gemini and Vertex using typed
/// attempt outcomes.
pub(super) async fn post_provider_json(
    http: &HttpClient,
    scoped: ScopedPost<'_>,
    options: &StreamOptions,
    signal: &tokio_util::sync::CancellationToken,
    model: &Model,
) -> ProviderPostOutcome {
    let on_response = provider_response_callback(options, model);
    http.post_provider_json(ProviderPostRequest {
        url: scoped.url,
        body: scoped.body,
        post: scoped.post,
        publication: scoped.publication,
        protocol: scoped.protocol,
        policy: request_policy(options),
        token: signal,
        rand: &jitter,
        on_response: on_response.as_deref(),
    })
    .await
}

/// POST one JSON body through the shared retrying client, notifying
/// `onResponse` for error responses inside the retry loop as well as for
/// the successful response the caller reports after this returns.
pub(super) async fn post_json(
    http: &HttpClient,
    url: &str,
    body: &bytes::Bytes,
    headers: PostHeaders<'_>,
    options: &StreamOptions,
    signal: &tokio_util::sync::CancellationToken,
    model: &Model,
) -> Result<reqwest::Response, SendError> {
    let observer = error_response_observer(options, model);
    http.post_json_inner(
        url,
        body,
        headers,
        &request_policy(options),
        signal,
        &jitter,
        observer.as_ref(),
    )
    .await
}

/// `headersToRecord`: response headers with lowercase names.
fn headers_to_record(headers: &reqwest::header::HeaderMap) -> Map<String, Value> {
    headers
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|v| (name.as_str().to_owned(), Value::from(v)))
        })
        .collect()
}

/// Emit the terminal event for `outcome` (upstream's `done` or the `catch`
/// branch: aborted when the signal fired, error otherwise).
pub(super) async fn finish(
    sender: AssistantStreamSender,
    outcome: Result<DoneReason, String>,
    aborted: bool,
) {
    finish_provider(sender, outcome.map_err(ProviderFailure::Text), aborted).await;
}

pub(super) async fn finish_provider(
    sender: AssistantStreamSender,
    outcome: Result<DoneReason, ProviderFailure>,
    aborted: bool,
) {
    let reason = if aborted {
        ErrorReason::Aborted
    } else {
        ErrorReason::Error
    };
    let sent = match outcome {
        Ok(done) => sender.done(done).await,
        Err(ProviderFailure::Text(message)) => sender.error(reason, message).await,
        Err(ProviderFailure::Rendered(diagnostic)) => sender.terminal(reason, diagnostic).await,
    };
    // A closed stream means the consumer dropped it; nothing is left to notify.
    sent.ok();
}

/// Publish the requested effort after binding any available request headers.
pub(super) async fn publish_effort(
    sender: &mut AssistantStreamSender,
    effort: Option<String>,
) -> Result<(), String> {
    if let Some(level) = effort {
        send(sender, Metadata::ProviderThinkingLevel(level)).await?;
    }
    Ok(())
}

/// Publish one metadata update.
pub(super) async fn send(
    sender: &mut AssistantStreamSender,
    metadata: Metadata,
) -> Result<(), String> {
    sender.metadata(metadata).await.map_err(|_| closed())
}

/// The consumer is gone; the producer stops.
pub(super) fn closed() -> String {
    String::from("stream consumer closed")
}

/// How `onPayload`'s replacement is folded into the request body.
pub(super) enum PayloadMerge {
    /// `{ ...nextParams, stream: true }` — the Anthropic merge.
    Stream,
    /// `params = nextParams` — replace entirely.
    Replace,
    /// Replace entirely, except that `null` fails before transport because
    /// the `OpenAI` SDK reads `body.stream` while building the request.
    ReplaceReadingStream,
}

/// `onPayload` at upstream's call site: `await onPayload(params,
/// model)`; `undefined` keeps the built body. `appended` adds a field
/// upstream spreads onto the send body after the hook's replacement
/// (Anthropic's `thread`).
pub(super) async fn on_payload_body(
    base: &StreamOptions,
    params: &Value,
    body: &[u8],
    model: &Model,
    merge: PayloadMerge,
    appended: Option<(&str, &Value)>,
) -> Result<Vec<u8>, String> {
    let Some(hook) = &base.on_payload else {
        return Ok(body.to_vec());
    };
    let Some(next) = hook(params, model).await else {
        return Ok(body.to_vec());
    };
    let mut value = match (merge, next) {
        // A non-object spreads to nothing — `{ stream: true }`.
        (PayloadMerge::Stream, Value::Object(mut map)) => {
            map.insert("stream".into(), Value::Bool(true));
            Value::Object(map)
        }
        (PayloadMerge::Stream, _) => serde_json::json!({"stream": true}),
        (PayloadMerge::ReplaceReadingStream, Value::Null) => {
            return Err(String::from(
                "Cannot read properties of null (reading 'stream')",
            ));
        }
        (PayloadMerge::Replace | PayloadMerge::ReplaceReadingStream, value) => value,
    };
    if let (Some((name, field)), Value::Object(map)) = (appended, &mut value) {
        map.insert(String::from(name), field.clone());
    }
    crate::json::to_vec(&value).map_err(|error| error.to_string())
}

/// The callback receives a display copy. Only the original enters the fold.
/// Returns `false` if a pending hook was dropped due to cancellation.
pub(super) async fn publish_provider_event(
    sender: &AssistantStreamSender,
    base: &StreamOptions,
    event: &Value,
    model: &Model,
    signal: &tokio_util::sync::CancellationToken,
) -> bool {
    if let Some(hook) = &base.on_provider_stream_event {
        return await_hook(
            hook(&sender.publication().provider_event(event), model),
            signal,
        )
        .await;
    }
    true
}

/// `onProviderStreamEvent` at upstream's call site: awaited for every
/// SDK-yielded event before the adapter folds it.
pub(super) async fn on_provider_stream_event(base: &StreamOptions, event: &Value, model: &Model) {
    if let Some(hook) = &base.on_provider_stream_event {
        hook(event, model).await;
    }
}
