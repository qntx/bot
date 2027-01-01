// Ported from earendil-works/pi packages/ai/src/utils/headers.ts (MIT).
//! What every HTTP adapter's `stream` shares: the initial `output`
//! message, the request policy, the `onResponse` call and the terminal
//! event.

use std::collections::HashMap;
use std::sync::Arc;

use futures::{Stream, StreamExt, TryStreamExt};
use serde_json::{Map, Value};

use crate::auth::redact::CredentialRedactor;
use crate::http::client::{
    ErrorResponseObserver, HttpClient, PostHeaders, PreparedPost, ProviderPostOutcome,
    ProviderPostRequest, ProviderProtocol, RequestPolicy, ResponseCallback, SendError,
};
use crate::http::retry::jitter;
use crate::http::sse::{EndOfStream, SseEvent, SseEventStream, SseStreamError};
use crate::json::streaming::{JsonChange, PathSegment, ToolCallArgumentsStream};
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

impl Field {
    const fn index(self) -> u64 {
        match self {
            Self::Text(index) | Self::Thinking(index) => index,
        }
    }
}

pub(super) enum Fragment<'a> {
    Piece {
        field: Field,
        text: &'a mut String,
        replaces_block: bool,
    },
    ReplaceBlock(u64),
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
    // Monotonic open tool instance ID, never a reusable wire block index.
    Tool(u64),
}

const UNSAFE_TOOL: &str = "Provider tool call withheld: credential echo";
const MAX_PREFIX_RECORDS: usize = 1024;
const RECORD_OVERHEAD_BYTES: usize = 256;

const fn record_charge<E>(bytes: usize) -> usize {
    let overhead = size_of::<Held<E>>();
    let floor = if overhead > RECORD_OVERHEAD_BYTES {
        overhead
    } else {
        RECORD_OVERHEAD_BYTES
    };
    bytes.saturating_add(floor)
}

const fn tool_overhead() -> usize {
    let size = size_of::<OpenTool>();
    if size > RECORD_OVERHEAD_BYTES {
        size
    } else {
        RECORD_OVERHEAD_BYTES
    }
}

fn resolve_path<'a>(target: &'a Value, path: &[PathSegment]) -> Option<&'a Value> {
    let mut value = target;
    for segment in path {
        value = match segment {
            PathSegment::Key(key) => value.as_object()?.get(key)?,
            PathSegment::Index(index) => value.as_array()?.get(*index)?,
        };
    }
    Some(value)
}

struct OpenTool {
    id: u64,
    input: ToolCallArgumentsStream,
    partial: Value,
    bytes: usize,
}

impl OpenTool {
    fn new(id: u64, overhead: usize) -> Self {
        Self {
            id,
            input: ToolCallArgumentsStream::new(),
            partial: Value::Object(Map::new()),
            bytes: overhead,
        }
    }

    // Track the live document incrementally so a later duplicate key cannot
    // hide a credential value that was visible in an earlier partial.
    fn append(&mut self, piece: &str, matcher: &CredentialRedactor) -> Result<(), String> {
        for change in self.input.append(piece) {
            if let JsonChange::Set { path, value } = &change
                && (!matcher.safe_json(value)
                    || resolve_path(&self.partial, path)
                        .is_some_and(|previous| !matcher.safe_json(previous)))
            {
                return Err(UNSAFE_TOOL.into());
            }
            change.apply(&mut self.partial);
        }
        Ok(())
    }

    // Tool arguments are executable. Check the intact wire and decoded
    // document before releasing even the start, never edit an argument.
    fn finish(self, matcher: &CredentialRedactor) -> Result<(), String> {
        if self.input.text().is_empty() {
            return Ok(());
        }
        if !matcher.safe_to_replay(self.input.text())
            || !matcher.safe_json(&self.partial)
            || !matcher.safe_json(&Value::Object(self.input.finish().arguments))
        {
            return Err(UNSAFE_TOOL.into());
        }
        Ok(())
    }
}

pub(super) trait DeltaEvent {
    fn fragment(&mut self) -> Fragment<'_>;
}

struct Held<E> {
    event: E,
    bytes: usize,
    hold: Hold,
    is_tool: bool,
}

pub(super) struct DeltaQueue<E> {
    held: std::collections::VecDeque<Held<E>>,
    held_bytes: usize,
    tool_bytes: usize,
    non_tool_held: usize,
    next_tool_id: u64,
    open_tools: HashMap<u64, OpenTool>,
}

impl<E: DeltaEvent> DeltaQueue<E> {
    pub(super) fn new() -> Self {
        Self {
            held: std::collections::VecDeque::new(),
            held_bytes: 0,
            tool_bytes: 0,
            non_tool_held: 0,
            next_tool_id: 0,
            open_tools: HashMap::new(),
        }
    }

    fn ensure_memory_after(&self, additional: usize, freed: usize) -> Result<(), String> {
        let used = self
            .held_bytes
            .saturating_add(self.tool_bytes)
            .saturating_sub(freed);
        if additional > MAX_RESPONSE_BYTES.saturating_sub(used) {
            return Err("Provider delta lookahead limit exceeded".into());
        }
        Ok(())
    }

    fn ensure_non_tool_after(&self, record_bytes: usize, freed: usize) -> Result<(), String> {
        // A hostile stream can leave one prefix unresolved and keep sending
        // unrelated (even empty) records. Bound non-tool lookahead count too.
        if self.non_tool_held >= MAX_PREFIX_RECORDS {
            return Err("Provider delta lookahead limit exceeded".into());
        }
        self.ensure_memory_after(record_bytes, freed)
    }

    fn ensure_immediate(bytes: usize) -> Result<(), String> {
        if bytes > MAX_RESPONSE_BYTES {
            return Err("Provider delta lookahead limit exceeded".into());
        }
        Ok(())
    }

    fn ensure_non_tool_or_immediate(
        &self,
        bytes: usize,
        record_bytes: usize,
        freed: usize,
    ) -> Result<(), String> {
        if self.held.is_empty() {
            Self::ensure_immediate(bytes)
        } else {
            self.ensure_non_tool_after(record_bytes, freed)
        }
    }

    fn push_piece(
        &mut self,
        field: Field,
        text: &mut String,
        replaces_block: bool,
        bytes: usize,
        sender: &AssistantStreamSender,
    ) -> Result<Hold, String> {
        let record_bytes = record_charge::<E>(bytes);
        if self.held.is_empty() {
            let hold = self.project(field, text, sender);
            if matches!(hold, Hold::Ready) {
                Self::ensure_immediate(bytes)?;
            } else {
                self.ensure_non_tool_after(record_bytes, 0)?;
            }
            return Ok(hold);
        }
        let freed = replaces_block
            .then(|| self.open_tools.get(&field.index()).map(|tool| tool.bytes))
            .flatten()
            .unwrap_or(0);
        // Admit before releasing or projecting so a rejected frame
        // cannot clear or rewrite previously held prefixes.
        self.ensure_non_tool_after(record_bytes, freed)?;
        if replaces_block && let Some(tool) = self.open_tools.remove(&field.index()) {
            self.release_tool(tool, sender)?;
        }
        Ok(self.project(field, text, sender))
    }

    pub(super) fn push(
        &mut self,
        mut event: E,
        bytes: usize,
        sender: &AssistantStreamSender,
    ) -> Result<(), String> {
        let record_bytes = record_charge::<E>(bytes);
        let (hold, is_tool) = match event.fragment() {
            Fragment::Other => {
                self.ensure_non_tool_or_immediate(bytes, record_bytes, 0)?;
                (Hold::Ready, false)
            }
            Fragment::End(index) => {
                let freed = self.open_tools.get(&index).map_or(0, |tool| tool.bytes);
                self.ensure_non_tool_or_immediate(bytes, record_bytes, freed)?;
                self.end_block(index, sender)?;
                (Hold::Ready, false)
            }
            Fragment::Piece {
                field,
                text,
                replaces_block,
            } => (
                self.push_piece(field, text, replaces_block, bytes, sender)?,
                false,
            ),
            Fragment::ReplaceBlock(index) => {
                let freed = self.open_tools.get(&index).map_or(0, |tool| tool.bytes);
                self.ensure_non_tool_or_immediate(bytes, record_bytes, freed)?;
                if let Some(tool) = self.open_tools.remove(&index) {
                    self.release_tool(tool, sender)?;
                }
                (Hold::Ready, false)
            }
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
                let overhead = tool_overhead();
                let freed = self.open_tools.get(&index).map_or(0, |tool| tool.bytes);
                let remaining_tools =
                    self.open_tools.len() - usize::from(self.open_tools.contains_key(&index));
                if remaining_tools >= MAX_PREFIX_RECORDS {
                    return Err("Provider delta lookahead limit exceeded".into());
                }
                self.ensure_memory_after(record_bytes.saturating_add(overhead), freed)?;
                if let Some(tool) = self.open_tools.remove(&index) {
                    self.release_tool(tool, sender)?;
                }
                let tool_id = self.next_tool_id;
                self.next_tool_id = self.next_tool_id.wrapping_add(1);
                self.open_tools
                    .insert(index, OpenTool::new(tool_id, overhead));
                self.tool_bytes = self.tool_bytes.saturating_add(overhead);
                (Hold::Tool(tool_id), true)
            }
            Fragment::Argument(index, piece) => {
                if !self.open_tools.contains_key(&index) {
                    // Match both folds: orphan argument deltas never open or
                    // feed a tool call, so discard them before publication.
                    return Ok(());
                }
                let delta_bytes = piece.len().saturating_mul(2);
                self.ensure_memory_after(record_bytes.saturating_add(delta_bytes), 0)?;
                let Some(open) = self.open_tools.get_mut(&index) else {
                    return Ok(());
                };
                open.append(piece, sender.redactor())?;
                open.bytes = open.bytes.saturating_add(delta_bytes);
                self.tool_bytes = self.tool_bytes.saturating_add(delta_bytes);
                (Hold::Tool(open.id), true)
            }
        };
        self.held_bytes = self.held_bytes.saturating_add(record_bytes);
        if !is_tool {
            self.non_tool_held += 1;
        }
        self.held.push_back(Held {
            event,
            bytes: record_bytes,
            hold,
            is_tool,
        });
        Ok(())
    }

    fn release_tool(
        &mut self,
        tool: OpenTool,
        sender: &AssistantStreamSender,
    ) -> Result<(), String> {
        let id = tool.id;
        let bytes = tool.bytes;
        tool.finish(sender.redactor())?;
        self.tool_bytes = self.tool_bytes.saturating_sub(bytes);
        for item in &mut self.held {
            if matches!(item.hold, Hold::Tool(tool_id) if tool_id == id) {
                item.hold = Hold::Ready;
            }
        }
        Ok(())
    }

    fn end_block(&mut self, index: u64, sender: &AssistantStreamSender) -> Result<(), String> {
        if let Some(tool) = self.open_tools.remove(&index) {
            self.release_tool(tool, sender)?;
        }
        for item in &mut self.held {
            if matches!(item.hold, Hold::Prefix(_))
                && matches!(
                    item.event.fragment(),
                    Fragment::Piece { field, .. } if field.index() == index
                )
            {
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
                Fragment::Piece { field, text, .. } if field == key => Some((text, &mut item.hold)),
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
            self.held_bytes = self.held_bytes.saturating_sub(item.bytes);
            if !item.is_tool {
                self.non_tool_held -= 1;
            }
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
            let pending: Vec<_> = std::mem::take(&mut self.open_tools).into_values().collect();
            for tool in pending {
                self.release_tool(tool, sender)?;
            }
        }
        Ok(self.held.into_iter().filter_map(move |mut item| {
            if matches!(item.hold, Hold::Tool(_)) {
                return None;
            }
            if matches!(end, Settlement::Truncated)
                && let Hold::Prefix(safe) = item.hold
                && let Fragment::Piece { text, .. } = item.event.fragment()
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
    body: Vec<u8>,
    model: &Model,
    merge: PayloadMerge,
    appended: Option<(&str, &Value)>,
) -> Result<Vec<u8>, String> {
    let Some(hook) = &base.on_payload else {
        return Ok(body);
    };
    let Some(next) = hook(params, model)
        .await
        .map_err(|error| error.to_string())?
    else {
        return Ok(body);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::AssistantStream;
    use crate::types::model::Model;

    enum TestEvent {
        Text(u64, String),
        ReplacingText(u64, String),
        ReplaceBlock(u64),
        Tool(u64),
        Arg(u64, String),
        End(u64),
        Other,
    }

    impl DeltaEvent for TestEvent {
        fn fragment(&mut self) -> Fragment<'_> {
            match self {
                Self::Text(index, text) => Fragment::Piece {
                    field: Field::Text(*index),
                    text,
                    replaces_block: false,
                },
                Self::ReplacingText(index, text) => Fragment::Piece {
                    field: Field::Text(*index),
                    text,
                    replaces_block: true,
                },
                Self::ReplaceBlock(index) => Fragment::ReplaceBlock(*index),
                Self::Tool(index) => Fragment::Tool {
                    index: *index,
                    id: "c",
                    name: "read",
                    input: None,
                },
                Self::Arg(index, piece) => Fragment::Argument(*index, piece),
                Self::End(index) => Fragment::End(*index),
                Self::Other => Fragment::Other,
            }
        }
    }

    fn test_sender(
        secret: &str,
    ) -> Result<(AssistantStream, AssistantStreamSender), serde_json::Error> {
        let model: Model = serde_json::from_value(serde_json::json!({
            "id": "m",
            "name": "m",
            "api": "anthropic-messages",
            "provider": "anthropic",
            "baseUrl": "https://example.invalid",
            "reasoning": false,
            "input": ["text"],
            "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
            "contextWindow": 1000,
            "maxTokens": 100
        }))?;
        let (mut sender, stream) = AssistantStream::channel(initial_message(&model), 4);
        sender.set_request_headers(&Map::from_iter([("x-api-key".into(), Value::from(secret))]));
        Ok((stream, sender))
    }

    #[test]
    fn empty_tool_fragments_hit_memory_bound() -> Result<(), String> {
        let (_stream, sender) = test_sender("secret-marker").map_err(|e| e.to_string())?;
        let mut queue = DeltaQueue::new();
        queue.push(TestEvent::Tool(0), 0, &sender)?;
        let charge = record_charge::<TestEvent>(0);
        let limit = (MAX_RESPONSE_BYTES - tool_overhead()) / charge;
        let pushed =
            (0..=limit).try_for_each(|_| queue.push(TestEvent::Arg(0, String::new()), 0, &sender));
        match pushed {
            Err(err) if err == "Provider delta lookahead limit exceeded" => Ok(()),
            Err(err) => Err(format!("unexpected error: {err}")),
            Ok(()) => Err("unbounded empty tool deltas must hit memory cap".into()),
        }
    }

    #[test]
    fn non_tool_prefix_records_remain_bounded() -> Result<(), String> {
        let (_stream, sender) = test_sender("secret-marker").map_err(|e| e.to_string())?;
        let mut queue = DeltaQueue::new();
        queue.push(TestEvent::Text(0, "sec".into()), 3, &sender)?;
        for _ in 1..MAX_PREFIX_RECORDS {
            queue.push(TestEvent::Other, 0, &sender)?;
        }
        match queue.push(TestEvent::Other, 0, &sender) {
            Err(err) if err == "Provider delta lookahead limit exceeded" => Ok(()),
            Err(err) => Err(format!("unexpected error: {err}")),
            Ok(()) => Err("expected non-tool prefix record cap".into()),
        }
    }

    fn expect_lookahead_limit(result: Result<(), String>, context: &str) -> Result<(), String> {
        match result {
            Err(err) if err == "Provider delta lookahead limit exceeded" => Ok(()),
            Err(err) => Err(format!("{context}: unexpected error: {err}")),
            Ok(()) => Err(format!("{context}: expected lookahead limit error")),
        }
    }

    #[test]
    fn immediately_publishable_full_wire_payload_succeeds() -> Result<(), String> {
        let (_stream, sender) = test_sender("secret-marker").map_err(|e| e.to_string())?;
        let mut queue = DeltaQueue::new();

        queue.push(TestEvent::Other, MAX_RESPONSE_BYTES, &sender)?;
        if queue.ready().count() != 1 {
            return Err("expected full-limit Other event to drain immediately".into());
        }

        queue.push(
            TestEvent::Text(0, "clean".into()),
            MAX_RESPONSE_BYTES,
            &sender,
        )?;
        if queue.ready().count() != 1 {
            return Err("expected full-limit clean Text event to drain immediately".into());
        }

        expect_lookahead_limit(
            queue.push(TestEvent::Other, MAX_RESPONSE_BYTES + 1, &sender),
            "over-limit Other",
        )?;
        expect_lookahead_limit(
            queue.push(
                TestEvent::Text(0, "sec".into()),
                MAX_RESPONSE_BYTES,
                &sender,
            ),
            "full-limit held prefix",
        )?;

        queue.push(TestEvent::Other, MAX_RESPONSE_BYTES, &sender)?;
        expect_lookahead_limit(
            queue.push(TestEvent::Other, 1, &sender),
            "second push behind undrained full-limit event",
        )
    }

    #[test]
    fn failed_admission_leaves_held_prefix_intact() -> Result<(), String> {
        let (_stream, sender) = test_sender("probe-314159").map_err(|e| e.to_string())?;
        let mut queue = DeltaQueue::new();

        queue.push(TestEvent::Text(0, "safe probe-".into()), 11, &sender)?;
        expect_lookahead_limit(
            queue.push(
                TestEvent::Text(0, "314159".into()),
                MAX_RESPONSE_BYTES,
                &sender,
            ),
            "oversized completing Text",
        )?;
        expect_lookahead_limit(
            queue.push(TestEvent::End(0), MAX_RESPONSE_BYTES, &sender),
            "oversized End",
        )?;

        let flushed: Vec<_> = queue.finish(Settlement::Truncated, &sender)?.collect();
        match flushed.as_slice() {
            [TestEvent::Text(0, text)] if text == "safe <redacted>" => {}
            _ => {
                return Err("expected intact safe <redacted> prefix after failed admission".into());
            }
        }

        let mut tool_queue = DeltaQueue::new();
        tool_queue.push(TestEvent::Tool(0), 16, &sender)?;
        expect_lookahead_limit(
            tool_queue.push(TestEvent::Tool(0), MAX_RESPONSE_BYTES, &sender),
            "oversized replacing Tool",
        )?;
        expect_lookahead_limit(
            tool_queue.push(TestEvent::End(0), MAX_RESPONSE_BYTES, &sender),
            "oversized End on held Tool",
        )?;
        expect_lookahead_limit(
            tool_queue.push(TestEvent::ReplaceBlock(0), MAX_RESPONSE_BYTES, &sender),
            "oversized ReplaceBlock on held Tool",
        )?;
        expect_lookahead_limit(
            tool_queue.push(
                TestEvent::ReplacingText(0, "safe".into()),
                MAX_RESPONSE_BYTES,
                &sender,
            ),
            "oversized ReplacingText on held Tool",
        )?;
        if tool_queue
            .finish(Settlement::Truncated, &sender)?
            .next()
            .is_none()
        {
            Ok(())
        } else {
            Err("rejected events must not release held tool on truncation".into())
        }
    }
}
