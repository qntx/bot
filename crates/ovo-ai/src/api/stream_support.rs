//! What every HTTP adapter's `stream` shares: the initial `output`
//! message, the request policy, the `onResponse` call and the terminal
//! event.

use std::sync::Arc;

use futures::{Stream, StreamExt, TryStreamExt};
use serde_json::{Map, Value};

use crate::auth::redact::CredentialRedactor;
use crate::http::client::{
    ErrorResponseObserver, HttpClient, PostHeaders, RequestPolicy, Responses, SdkErrors, SendError,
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

/// Most adapters publish success themselves. SDKs with a scoped error
/// projection instead report both statuses at the same response boundary.
pub(super) enum ResponsePolicy<'a> {
    Default(&'a Model),
    All(&'a Model, SdkErrors),
}

impl<'a> From<&'a Model> for ResponsePolicy<'a> {
    fn from(model: &'a Model) -> Self {
        Self::Default(model)
    }
}

pub(super) async fn post_json<'a>(
    http: &HttpClient,
    url: &str,
    body: &bytes::Bytes,
    request: PostHeaders<'_>,
    options: &StreamOptions,
    signal: &tokio_util::sync::CancellationToken,
    policy: impl Into<ResponsePolicy<'a>>,
) -> Result<reqwest::Response, SendError> {
    let observer;
    let notify;
    let responses = match policy.into() {
        ResponsePolicy::Default(model) => {
            observer = error_response_observer(options, model);
            Responses::Errors(observer.as_ref())
        }
        ResponsePolicy::All(model, errors) => {
            notify = move |response: &reqwest::Response, redactor: &CredentialRedactor| {
                let hook = options.on_response.as_ref()?;
                Some(hook(&sdk_metadata(response, errors, redactor), model))
            };
            Responses::All {
                errors,
                notify: &notify,
            }
        }
    };
    http.post_json_inner(
        url,
        body,
        request,
        &request_policy(options),
        signal,
        &jitter,
        responses,
    )
    .await
}

fn sdk_metadata(
    response: &reqwest::Response,
    errors: SdkErrors,
    redactor: &CredentialRedactor,
) -> ResponseMetadata {
    let headers = if response.status().is_success() || matches!(errors, SdkErrors::Fetch) {
        fetch_headers(response.headers(), redactor)
    } else {
        Map::new()
    };
    ResponseMetadata {
        status: response.status().as_u16(),
        headers,
    }
}

/// Fetch joins ordinary field values in wire order. Set-Cookie entries
/// iterate individually, so converting them to a record keeps the last.
pub(super) fn fetch_headers(
    headers: &reqwest::header::HeaderMap,
    redactor: &CredentialRedactor,
) -> Map<String, Value> {
    let mut map = Map::new();
    for (name, value) in headers {
        let text: String = value.as_bytes().iter().copied().map(char::from).collect();
        if name != reqwest::header::SET_COOKIE
            && let Some(Value::String(existing)) = map.get_mut(name.as_str())
        {
            existing.push_str(", ");
            existing.push_str(&text);
        } else {
            map.insert(name.as_str().to_owned(), Value::String(text));
        }
    }
    let names = redactor.for_header_names();
    let values = redactor.for_fetch_values();
    map.into_iter()
        .map(|(mut name, mut value)| {
            names.redact_field(&mut name);
            values.redact_json(&mut value);
            (name, value)
        })
        .collect()
}

/// Only the callback sees the scrubbed copy. Classification and the fold
/// use the original SDK event; the sender guards every published diagnostic.
pub(super) async fn notify_sdk_event(
    base: &StreamOptions,
    event: &Value,
    model: &Model,
    sender: &AssistantStreamSender,
) {
    if let Some(hook) = &base.on_provider_stream_event {
        let mut scrubbed = event.clone();
        sender.redactor().redact_json(&mut scrubbed);
        hook(&scrubbed, model).await;
    }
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
