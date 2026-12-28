//! What every HTTP adapter's `stream` shares: the initial `output`
//! message, the request policy, the `onResponse` call and the terminal
//! event.

use std::sync::Arc;

use futures::{Stream, StreamExt, TryStreamExt};
use serde_json::{Map, Value};

use crate::auth::redact::CredentialRedactor;
use crate::http::client::{
    ErrorHeaders, ErrorResponseObserver, HttpClient, PostHeaders, RequestPolicy, ResponsePolicy,
    SendError,
};
use crate::http::retry::jitter;
use crate::http::sse::{EndOfStream, SseEvent, SseEventStream, SseStreamError};
use crate::options::{ResponseMetadata, StreamOptions};
use crate::stream::accumulator::wall_ms;
use crate::stream::{AssistantStreamSender, DoneReason, ErrorReason, Metadata};
use crate::types::message::AssistantMessage;
use crate::types::model::Model;

/// Bounded capacity of an adapter's event channel.
pub(super) const STREAM_CAPACITY: usize = 64;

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

/// Fetch's HTTP/1 status text preserves one Unicode character per byte.
pub(super) fn response_status_text(response: &reqwest::Response) -> String {
    response
        .extensions()
        .get::<hyper::ext::ReasonPhrase>()
        .map(|phrase| phrase.as_bytes().iter().copied().map(char::from).collect())
        .or_else(|| response.status().canonical_reason().map(str::to_owned))
        .unwrap_or_default()
}

#[derive(Debug)]
enum BodyError {
    Read(reqwest::Error),
    TooLarge,
}

/// Count the entire response body, including heartbeats discarded by the decoder.
pub(super) fn bounded_sse(
    response: reqwest::Response,
    protocol: &'static str,
) -> impl Stream<Item = Result<SseEvent, String>> {
    const LIMIT: usize = 16 * 1024 * 1024;
    let mut remaining = LIMIT;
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
        SseStreamError::Source(BodyError::TooLarge) => {
            format!("{protocol} response exceeded the {LIMIT} byte limit")
        }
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

/// The retry-loop error-response observer that forwards upstream's
/// `onErrorResponse` notifications to `options.onResponse`.
fn error_response_observer(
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

pub(super) enum PostRequest<'a> {
    Default(PostHeaders<'a>),
    Stream {
        pairs: &'a [(&'a str, &'a str)],
        redactor: &'a mut CredentialRedactor,
        errors: ErrorHeaders,
    },
}

impl<'a> From<PostHeaders<'a>> for PostRequest<'a> {
    fn from(headers: PostHeaders<'a>) -> Self {
        Self::Default(headers)
    }
}

/// The stream policy owns both successful and failed notifications. Other
/// adapters observe only failures here and announce success at their own boundary.
pub(super) async fn post_json<'a>(
    http: &HttpClient,
    url: &str,
    body: &bytes::Bytes,
    request: impl Into<PostRequest<'a>>,
    options: &StreamOptions,
    signal: &tokio_util::sync::CancellationToken,
    model: &Model,
) -> Result<reqwest::Response, SendError> {
    let observe = |response: &reqwest::Response, secrets: &CredentialRedactor, errors| {
        let hook = options.on_response.as_ref()?;
        let headers = match (response.status().is_success(), errors) {
            (true, _) => headers_to_record(response.headers()),
            (false, ErrorHeaders::Fetch) => fetch_error_headers(response.headers()),
            (false, ErrorHeaders::StatusOnly) => Map::new(),
        };
        let headers = headers
            .into_iter()
            .map(|(mut name, mut value)| {
                secrets.redact_field(&mut name);
                secrets.redact_json(&mut value);
                (name, value)
            })
            .collect();
        Some(hook(
            &ResponseMetadata {
                status: response.status().as_u16(),
                headers,
            },
            model,
        ))
    };
    let observer;
    let (pairs, responses) = match request.into() {
        PostRequest::Default(headers) => {
            observer = error_response_observer(options, model);
            (
                headers.pairs,
                ResponsePolicy::Default {
                    redactor: headers.redactor,
                    observer: observer.as_ref(),
                },
            )
        }
        PostRequest::Stream {
            pairs,
            redactor,
            errors,
        } => (
            pairs,
            ResponsePolicy::Stream {
                redactor,
                errors,
                observe: &observe,
            },
        ),
    };
    http.post_json_inner(
        url,
        body,
        pairs,
        &request_policy(options),
        signal,
        &jitter,
        responses,
    )
    .await
}

/// Fetch joins duplicates in arrival order, except for Set-Cookie whose
/// separate entries overwrite one another in pi's object projection.
fn fetch_error_headers(headers: &reqwest::header::HeaderMap) -> Map<String, Value> {
    let mut projected = Map::new();
    for (name, value) in headers {
        let text = String::from_utf8_lossy(value.as_bytes());
        if name != reqwest::header::SET_COOKIE
            && let Some(Value::String(previous)) = projected.get_mut(name.as_str())
        {
            previous.push_str(", ");
            previous.push_str(&text);
        } else {
            projected.insert(name.as_str().to_owned(), Value::from(text.into_owned()));
        }
    }
    projected
}

/// Only the callback copy is masked; the original event drives the fold.
pub(super) async fn notify_stream_event(
    options: &StreamOptions,
    event: &Value,
    model: &Model,
    redactor: &CredentialRedactor,
) -> Result<(), String> {
    if let Some(hook) = &options.on_provider_stream_event {
        let mut display = event.clone();
        redactor.redact_json(&mut display);
        let callback = hook(&display, model);
        if let Some(signal) = &options.signal {
            tokio::select! {
                biased;
                () = callback => {}
                () = signal.cancelled() => return Err(String::from("Request was aborted")),
            }
        } else {
            callback.await;
        }
    }
    Ok(())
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
    let sent = match outcome {
        Ok(reason) => sender.done(reason).await,
        Err(message) => {
            let reason = if aborted {
                ErrorReason::Aborted
            } else {
                ErrorReason::Error
            };
            sender.error(reason, message).await
        }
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

/// `onProviderStreamEvent` at upstream's call site: awaited for every
/// SDK-yielded event before the adapter folds it.
pub(super) async fn on_provider_stream_event(base: &StreamOptions, event: &Value, model: &Model) {
    if let Some(hook) = &base.on_provider_stream_event {
        hook(event, model).await;
    }
}
