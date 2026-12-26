//! What every HTTP adapter's `stream` shares: the initial `output`
//! message, the request policy, the `onResponse` call and the terminal
//! event.

use std::sync::Arc;

use serde_json::{Map, Value};

use crate::http::client::{ErrorResponseObserver, HttpClient, RequestPolicy, SendError};
use crate::http::retry::jitter;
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
        ..defaults
    }
}

/// Effective outbound credentials for one request. Callbacks receive sanitized
/// copies so the original headers and stop reasons still drive classification.
#[derive(Clone)]
pub(super) struct ResponseRedactor(Arc<[String]>);

impl ResponseRedactor {
    pub(super) fn new(headers: &Map<String, Value>, key_headers: &[&str]) -> Self {
        let secrets = crate::auth::redact::key_and_bearer_header_secrets(headers, key_headers);
        let secrets = crate::auth::redact::canonical_secret_values(secrets);
        Self(crate::auth::redact::secret_forms(&secrets).into())
    }

    pub(super) fn text(&self, text: &str) -> String {
        crate::auth::redact::redact_with_forms(text.to_owned(), &self.0)
    }

    pub(super) fn body<'a>(&self, error: &'a crate::http::client::HttpError) -> Option<&'a str> {
        let body = error.body.as_deref()?;
        // A transport cut can leave only a prefix of a credential.
        if body.len() >= crate::http::client::MAX_ERROR_BODY_BYTES
            && self.0.iter().any(|form| {
                (1..form.len()).any(|end| {
                    form.as_bytes()
                        .get(..end)
                        .is_some_and(|prefix| body.as_bytes().ends_with(prefix))
                })
            })
        {
            return Some("<redacted>");
        }
        Some(body)
    }

    fn object(&self, map: &Map<String, Value>) -> Map<String, Value> {
        map.iter()
            .map(|(key, value)| (self.text(key), self.value(value)))
            .collect()
    }

    pub(super) fn value(&self, value: &Value) -> Value {
        match value {
            Value::String(text) => Value::String(self.text(text)),
            Value::Array(items) => {
                Value::Array(items.iter().map(|item| self.value(item)).collect())
            }
            Value::Object(map) => Value::Object(self.object(map)),
            other => other.clone(),
        }
    }

    pub(super) fn hooks(&self, options: &StreamOptions) -> StreamOptions {
        let mut guarded = options.clone();
        if let Some(hook) = guarded.on_response.take() {
            let redact = self.clone();
            guarded.on_response = Some(Arc::new(move |response, model| {
                hook(
                    &ResponseMetadata {
                        status: response.status,
                        headers: redact.object(&response.headers),
                    },
                    model,
                )
            }));
        }
        if let Some(hook) = guarded.on_provider_stream_event.take() {
            let redact = self.clone();
            guarded.on_provider_stream_event = Some(Arc::new(move |event, model| {
                hook(&redact.value(event), model)
            }));
        }
        guarded
    }
}

/// String-valued request headers as name/value pairs.
pub(super) fn header_pairs(headers: &Map<String, Value>) -> Vec<(&str, &str)> {
    headers
        .iter()
        .filter_map(|(name, value)| value.as_str().map(|v| (name.as_str(), v)))
        .collect()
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

/// POST one JSON body through the shared retrying client, notifying
/// `onResponse` for error responses inside the retry loop as well as for
/// the successful response the caller reports after this returns.
pub(super) async fn post_json(
    http: &HttpClient,
    url: &str,
    body: &bytes::Bytes,
    headers: &Map<String, Value>,
    options: &StreamOptions,
    signal: &tokio_util::sync::CancellationToken,
    model: &Model,
) -> Result<reqwest::Response, SendError> {
    let observer = error_response_observer(options, model);
    let headers = header_pairs(headers);
    let policy = request_policy(options);
    if let Some(observer) = &observer {
        http.post_json_with_error_observer(url, body, &headers, &policy, signal, &jitter, observer)
            .await
    } else {
        http.post_json(url, body, &headers, &policy, signal, &jitter)
            .await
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
