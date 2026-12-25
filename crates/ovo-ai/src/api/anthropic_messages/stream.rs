//! Streaming side of the anthropic-messages adapter: pi's event gating
//! (`iterateAnthropicEvents`) and the mapping of Anthropic stream events onto
//! the assistant stream (`stream` in `anthropic-messages.ts`).
//!
//! pi decodes SSE itself and delivers a record left pending at end of
//! stream, which is [`EndOfStream::Flush`].
//!

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytes::Bytes;
use futures::StreamExt;
use futures::future::BoxFuture;
use secrecy::ExposeSecret;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::convert::from_claude_code_name;
use super::{AnthropicMessagesSettings, AnthropicOptions, build_request, is_claude_oauth_token};
use crate::api::constrained_sampling::is_strict_tool_limit_error_message;
use crate::api::stream_support::{
    PayloadMerge, STREAM_CAPACITY, closed, finish, header_pairs, initial_message, notify_response,
    request_policy, send,
};
use crate::auth::env::Env;
use crate::auth::federation::{
    AccessToken, FederationConfig, FederationTokens, OAUTH_API_BETA_HEADER, config_from_env,
};
use crate::auth::file_read::FileRead;
use crate::cost::{apply_openrouter_reported_cost, calculate_cost, is_openrouter_model};
use crate::http::client::{HttpClient, HttpError, RenewableAttempt, SendError};
use crate::http::retry::jitter;
use crate::http::sse::{EndOfStream, SseEvent, SseEventStream};
use crate::json::repair::parse_json_with_repair;
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::provider::ChatApi;
use crate::stream::accumulator::wall_ms;
use crate::stream::{AssistantStream, AssistantStreamSender, DoneReason, Metadata};
use crate::transcript::{TranscriptContext, get_current_tools};
use crate::types::content::{StopReason, TextContent, ThinkingContent, ToolCall};
use crate::types::diagnostic::{AssistantMessageDiagnostic, DiagnosticErrorInfo};
use crate::types::model::Model;
use crate::types::tool::Tool;
use crate::types::usage::Usage;

/// SSE event names pi forwards; everything else (pings) is skipped.
const ANTHROPIC_MESSAGE_EVENTS: [&str; 6] = [
    "message_start",
    "message_delta",
    "message_stop",
    "content_block_start",
    "content_block_delta",
    "content_block_stop",
];

/// Host capabilities and the token cache of one federation-aware adapter.
/// Clones of the adapter share the cache; replacing the injection replaces it.
#[derive(Clone, Debug)]
struct FederationRuntime {
    env: Arc<dyn Env>,
    tokens: FederationTokens,
}

/// The `anthropic-messages` chat API.
#[derive(Clone, Debug)]
pub struct AnthropicMessagesApi {
    http: Arc<HttpClient>,
    settings: AnthropicMessagesSettings,
    federation: Option<FederationRuntime>,
}

impl AnthropicMessagesApi {
    /// An adapter sending requests through the shared `http` pool.
    #[must_use]
    pub const fn new(http: Arc<HttpClient>) -> Self {
        Self {
            http,
            settings: AnthropicMessagesSettings {
                claude_code_tool_names: None,
            },
            federation: None,
        }
    }

    /// An adapter with settings applied to every request; a request's own
    /// option wins.
    #[must_use]
    pub const fn with_settings(http: Arc<HttpClient>, settings: AnthropicMessagesSettings) -> Self {
        Self {
            http,
            settings,
            federation: None,
        }
    }

    /// Enable Anthropic workload-identity federation through the host's
    /// environment and file-read capabilities.
    #[must_use]
    pub fn with_federation(mut self, env: Arc<dyn Env>, files: Arc<dyn FileRead>) -> Self {
        self.federation = Some(FederationRuntime {
            env,
            tokens: FederationTokens::new(Arc::clone(&self.http), files),
        });
        self
    }
}

impl AnthropicMessagesApi {
    /// `stream` with the Anthropic-specific options.
    #[must_use]
    pub fn stream_with(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: AnthropicOptions,
    ) -> AssistantStream {
        let mut options = options;
        if options.claude_code_tool_names.is_none() {
            options.claude_code_tool_names = self.settings.claude_code_tool_names;
        }
        let base = initial_message(model);
        let model = model.clone();
        let http = Arc::clone(&self.http);
        let federation = self.federation.clone();
        let fallback = base.clone();
        AssistantStream::spawn(base, STREAM_CAPACITY, move |mut sender| async move {
            let signal = options.base.signal.clone().unwrap_or_default();
            let outcome = run(
                &http,
                &model,
                &context,
                &options,
                federation.as_ref(),
                &signal,
                &mut sender,
            )
            .await;
            finish(sender, outcome, signal.is_cancelled()).await;
        })
        .unwrap_or_else(|error| AssistantStream::failed(fallback, error.to_string()))
    }
}

impl ChatApi for AnthropicMessagesApi {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        let options = AnthropicOptions {
            base: options,
            ..AnthropicOptions::default()
        };
        self.stream_with(model, context, options)
    }

    /// `streamSimple`: the simple reasoning level becomes adaptive effort or a
    /// thinking budget.
    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        let options = AnthropicOptions::from_simple(model, &context, &options);
        self.stream_with(model, context, options)
    }
}

struct FederatedAttemptState {
    tokens: FederationTokens,
    config: FederationConfig,
    base_url: String,
    current_access: std::sync::Mutex<AccessToken>,
    force_refresh: AtomicBool,
    attempt_auth: std::sync::Mutex<Option<(String, Map<String, Value>)>>,
}

impl FederatedAttemptState {
    const fn new(
        tokens: FederationTokens,
        config: FederationConfig,
        base_url: String,
        access: AccessToken,
    ) -> Self {
        Self {
            tokens,
            config,
            base_url,
            current_access: std::sync::Mutex::new(access),
            force_refresh: AtomicBool::new(false),
            attempt_auth: std::sync::Mutex::new(None),
        }
    }

    /// Invalidate the exact bearer a 401 rejected and force the next
    /// preparation through token acquisition even when its expiry still
    /// looks valid.
    fn invalidate_rejected(&self) {
        let rejected = self
            .attempt_auth
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|(token, _)| token.clone());
        if let Some(rejected) = rejected {
            self.tokens
                .invalidate(&self.base_url, &self.config, &rejected);
            self.force_refresh.store(true, Ordering::SeqCst);
        }
    }

    fn headers_snapshot(&self) -> Option<Map<String, Value>> {
        self.attempt_auth
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|(_, headers)| headers.clone())
    }

    fn redact_message(&self, message: &str) -> String {
        let token = self
            .attempt_auth
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|(token, _)| token.clone());
        token.map_or_else(
            || message.to_owned(),
            |token| crate::auth::redact::redact_secret_values(message.to_owned(), [token.as_str()]),
        )
    }

    /// The credential-renewal callback the HTTP retry loop invokes
    /// immediately before each dispatch. Expiry — or a forced renewal after
    /// a 401 — is decided here rather than when the stream began.
    fn prepare_headers(
        self: &Arc<Self>,
        request_headers: Map<String, Value>,
        signal: CancellationToken,
    ) -> impl FnMut() -> BoxFuture<'static, Result<Vec<(String, String)>, String>> + Send + use<>
    {
        let state = Arc::clone(self);
        move || {
            Box::pin(prepare_federated_headers_once(
                Arc::clone(&state),
                request_headers.clone(),
                signal.clone(),
            ))
        }
    }
}

/// Renew the access token when dispatch would otherwise use an expired or
/// endpoint-rejected credential, then render the complete request headers.
async fn prepare_federated_headers_once(
    state: Arc<FederatedAttemptState>,
    request_headers: Map<String, Value>,
    signal: CancellationToken,
) -> Result<Vec<(String, String)>, String> {
    let cached = state
        .current_access
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let forced = state.force_refresh.swap(false, Ordering::SeqCst);
    let access = if cached.is_current() && !forced {
        cached
    } else {
        let renewed = state
            .tokens
            .token(&state.base_url, &state.config, &signal)
            .await
            .map_err(|error| error.to_string())?;
        *state
            .current_access
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = renewed.clone();
        renewed
    };
    let mut owned = Some(request_headers);
    insert_bearer_header(&mut owned, &access.token);
    let mut headers = owned.unwrap_or_default();
    append_federation_beta(&mut headers);
    *state
        .attempt_auth
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((access.token, headers.clone()));
    Ok(headers
        .iter()
        .filter_map(|(name, value)| value.as_str().map(|value| (name.clone(), value.to_owned())))
        .collect())
}

/// Resolve and authenticate the federated request when environment
/// configuration selects workload identity federation for this call.
async fn prepare_federated_options(
    federation: Option<&FederationRuntime>,
    model: &Model,
    options: &AnthropicOptions,
    signal: &CancellationToken,
) -> Result<Option<(AnthropicOptions, Arc<FederatedAttemptState>)>, String> {
    let federation = federation.and_then(|runtime| {
        (model.provider.as_str() == "anthropic" && !has_request_auth(&options.base))
            .then(|| config_from_env(options.base.env.as_ref(), runtime.env.as_ref()))
            .flatten()
            .map(|config| (runtime.tokens.clone(), config))
    });
    let Some((tokens, config)) = federation else {
        return Ok(None);
    };
    let access = tokens
        .token(&model.base_url, &config, signal)
        .await
        .map_err(|error| error.to_string())?;
    let mut owned = options.clone();
    insert_bearer_header(&mut owned.base.headers, &access.token);
    Ok(Some((
        owned,
        Arc::new(FederatedAttemptState::new(
            tokens,
            config,
            model.base_url.clone(),
            access,
        )),
    )))
}

/// Send the request and fold the response events; the error string is the
/// message upstream's `catch` records.
async fn run(
    http: &HttpClient,
    model: &Model,
    context: &TranscriptContext,
    options: &AnthropicOptions,
    federation: Option<&FederationRuntime>,
    signal: &CancellationToken,
    sender: &mut AssistantStreamSender,
) -> Result<DoneReason, String> {
    let (federated_options, attempt_state) =
        prepare_federated_options(federation, model, options, signal)
            .await?
            .map_or((None, None), |(owned, dispatch)| {
                (Some(owned), Some(dispatch))
            });
    let federated = federated_options.is_some();
    let options = federated_options.as_ref().unwrap_or(options);
    let base = &options.base;
    if !federated && !has_request_auth(base) {
        return Err(format!("No API key for provider: {}", model.provider));
    }
    let oauth = is_claude_oauth_token(
        model,
        base.api_key
            .as_ref()
            .map_or_default(ExposeSecret::expose_secret),
    );
    let mut disable_preferred_strict_tools = false;
    let response = loop {
        // `signal.throwIfAborted()` throws the signal's default reason.
        if signal.is_cancelled() {
            return Err(String::from("This operation was aborted"));
        }
        let mut request = build_request(model, context, options, disable_preferred_strict_tools)?;
        if federated {
            append_federation_beta(&mut request.headers);
        }
        if let Some(level) = &request.provider_thinking_level {
            send(sender, Metadata::ProviderThinkingLevel(level.clone())).await?;
        }
        // `onPayload` runs per attempt; a replacement is spread and
        // `stream` forced on like `{ ...nextParams, stream: true }`.
        let body = crate::api::stream_support::on_payload_body(
            base,
            &Value::Object(request.params.clone()),
            &request.body,
            model,
            PayloadMerge::Stream,
            request.thread.as_ref().map(|thread| ("thread", thread)),
        )
        .await?;
        let body = Bytes::from(body);
        let headers = header_pairs(&request.headers);
        let sent = if let Some(attempt_state) = attempt_state.as_ref() {
            let mut prepare =
                attempt_state.prepare_headers(request.headers.clone(), signal.clone());
            let unauthorized_state = Arc::clone(attempt_state);
            let mut on_unauthorized = move || unauthorized_state.invalidate_rejected();
            http.post_json_with_attempt_headers(
                &request.url,
                &body,
                RenewableAttempt {
                    prepare_headers: &mut prepare,
                    on_unauthorized: &mut on_unauthorized,
                },
                &request_policy(base),
                signal,
                &jitter,
            )
            .await
        } else {
            http.post_json(
                &request.url,
                &body,
                &headers,
                &request_policy(base),
                signal,
                &jitter,
            )
            .await
        };
        match sent {
            Ok(response) => break response,
            // `retryProviderRequest` replaces any failure of an aborted request.
            Err(_) if signal.is_cancelled() => return Err(String::from("Request aborted")),
            Err(SendError::Provider(error))
                if !disable_preferred_strict_tools
                    && request.has_preferred_strict_tools
                    && is_strict_tool_limit_rejection(&error) =>
            {
                // Only a rejected request is downgraded, never a started stream.
                disable_preferred_strict_tools = true;
                let actual_headers = attempt_state
                    .as_ref()
                    .and_then(|state| state.headers_snapshot());
                let message = request_error_message(
                    &error,
                    actual_headers.as_ref().unwrap_or(&request.headers),
                    federated,
                );
                send(
                    sender,
                    Metadata::Diagnostic(strict_fallback_diagnostic(message)),
                )
                .await?;
            }
            Err(SendError::Provider(error)) => {
                let actual_headers = attempt_state
                    .as_ref()
                    .and_then(|state| state.headers_snapshot());
                return Err(request_error_message(
                    &error,
                    actual_headers.as_ref().unwrap_or(&request.headers),
                    federated,
                ));
            }
            Err(SendError::Aborted) => return Err(String::from("Request aborted")),
            Err(SendError::RequestSetup { message }) => return Err(message),
            Err(error) => return Err(crate::http::error_body::with_cause_detail(&error)),
        }
    };
    notify_response(base, &response, model).await;
    consume_response_events(response, model, context, options, oauth, signal, sender)
        .await
        .map_err(|message| redact_federated_stream_message(&message, attempt_state.as_ref()))
}

/// Consume the successful SSE response into assistant-stream events.
async fn consume_response_events(
    response: reqwest::Response,
    model: &Model,
    context: &TranscriptContext,
    options: &AnthropicOptions,
    oauth: bool,
    signal: &CancellationToken,
    sender: &mut AssistantStreamSender,
) -> Result<DoneReason, String> {
    sender.start().await.map_err(|_| closed())?;
    let base = &options.base;
    let tools = get_current_tools(context.messages());
    let claude_code_tool_names = oauth && options.claude_code_tool_names != Some(false);
    let mut state = EventState::new(model, claude_code_tool_names, &tools);
    let mut events = SseEventStream::new(response.bytes_stream(), EndOfStream::Flush);
    let mut gate = Gate::default();
    loop {
        let next = tokio::select! {
            biased;
            () = signal.cancelled() => return Err(String::from("Request was aborted")),
            next = events.next() => next,
        };
        let Some(next) = next else { break };
        let sse = next.map_err(|error| error.to_string())?;
        if let Some(event) = gate.admit(&sse)? {
            if let Some(hook) = &base.on_provider_stream_event {
                hook(&event, model).await;
            }
            state.apply(&event, sender).await?;
        }
    }
    gate.finish()?;
    if signal.is_cancelled() {
        return Err(String::from("Request was aborted"));
    }
    let reason = state.outcome()?;
    if let Some(diagnostic) = state.input_transformations_diagnostic() {
        send(sender, Metadata::Diagnostic(diagnostic)).await?;
    }
    Ok(reason)
}

/// The Anthropic SDK's `APIError` message (`makeMessage`): status plus the
/// body's `message`, else the re-serialized JSON body, else the raw text.
fn sdk_error_message(error: &HttpError) -> String {
    let Some(body) = error.body.as_deref() else {
        return error.message.clone();
    };
    let message = crate::json::from_str::<Value>(body).map_or_else(
        |_| body.to_owned(),
        |parsed| match parsed.get("message") {
            Some(Value::String(text)) if !text.is_empty() => text.clone(),
            Some(other) if !other.is_null() && other != &Value::Bool(false) => {
                crate::json::to_string(other).unwrap_or_default()
            }
            _ => crate::json::to_string(&parsed).unwrap_or_default(),
        },
    );
    match (error.status, message.is_empty()) {
        (Some(status), false) => format!("{status} {message}"),
        (Some(status), true) => format!("{status} status code (no body)"),
        (None, _) => message,
    }
}

/// Redact the bearer actually sent before a federated stream failure. SSE
/// error records and malformed-event diagnostics are service-controlled and
/// can echo that credential in raw or transport-encoded form.
fn redact_federated_stream_message(
    message: &str,
    attempt_state: Option<&Arc<FederatedAttemptState>>,
) -> String {
    attempt_state.map_or_else(|| message.to_owned(), |state| state.redact_message(message))
}

/// The SDK error text with federated bearer material removed when the
/// request was token-authenticated. Service-controlled error bodies can echo
/// request headers verbatim or in their transport encodings.
fn request_error_message(
    error: &HttpError,
    headers: &Map<String, Value>,
    federated: bool,
) -> String {
    let message = sdk_error_message(error);
    if !federated {
        return message;
    }
    crate::auth::redact::redact_key_and_bearer_header_values(
        &message,
        headers,
        &["x-api-key", "cf-aig-authorization"],
    )
}

/// Put the federated bearer through the existing header-owned bearer path.
fn insert_bearer_header(headers: &mut Option<Map<String, Value>>, token: &str) {
    let headers = headers.get_or_insert_with(Map::new);
    if let Some(existing) = headers
        .keys()
        .find(|name| name.eq_ignore_ascii_case("authorization"))
        .cloned()
    {
        headers.shift_remove(&existing);
    }
    headers.insert(
        "authorization".into(),
        Value::from(format!("Bearer {token}")),
    );
}

/// `prepareRequest`: token auth carries the OAuth beta after every header
/// source has merged, preserving feature beta values already present.
fn append_federation_beta(headers: &mut Map<String, Value>) {
    for (name, value) in headers.iter_mut() {
        if name.eq_ignore_ascii_case("anthropic-beta")
            && let Some(existing) = value.as_str()
        {
            let present = existing
                .split(',')
                .any(|feature| crate::text::js_trim(feature) == OAUTH_API_BETA_HEADER);
            if !present {
                *value = Value::from(format!("{existing},{OAUTH_API_BETA_HEADER}"));
            }
            return;
        }
    }
    headers.insert("anthropic-beta".into(), Value::from(OAUTH_API_BETA_HEADER));
}

/// `hasRequestAuth`: an API key or an auth header pi accepts.
fn has_request_auth(options: &StreamOptions) -> bool {
    if options
        .api_key
        .as_ref()
        .is_some_and(|key| !key.expose_secret().is_empty())
    {
        return true;
    }
    options.headers.iter().flatten().any(|(name, value)| {
        ["authorization", "x-api-key", "cf-aig-authorization"]
            .iter()
            .any(|auth| name.eq_ignore_ascii_case(auth))
            && value
                .as_str()
                .is_some_and(|value| !crate::text::js_trim(value).is_empty())
    })
}

/// A 400 `invalid_request_error` saying the strict tools exceed Claude's limits.
fn is_strict_tool_limit_rejection(error: &HttpError) -> bool {
    let Some(body) = error.body.as_deref() else {
        return false;
    };
    let kind = crate::json::from_str::<Value>(body).ok().and_then(|body| {
        body.get("error")
            .and_then(|e| e.get("type"))
            .and_then(Value::as_str)
            .map(str::to_owned)
    });
    error.status == Some(400)
        && kind.as_deref() == Some("invalid_request_error")
        && is_strict_tool_limit_error_message(&sdk_error_message(error))
}

/// The diagnostic recorded when strict mode is dropped after a rejection.
fn strict_fallback_diagnostic(message: String) -> AssistantMessageDiagnostic {
    let mut details = Map::new();
    details.insert(
        String::from("reason"),
        Value::from("strict_tool_limits_exceeded"),
    );
    AssistantMessageDiagnostic {
        kind: String::from("anthropic_strict_tools_fallback"),
        timestamp: wall_ms(),
        error: Some(DiagnosticErrorInfo {
            name: None,
            message,
            stack: None,
            code: None,
        }),
        details: Some(details),
    }
}

/// `iterateAnthropicEvents`: SSE records to Anthropic events.
#[derive(Debug, Default)]
struct Gate {
    saw_start: bool,
    saw_stop: bool,
}

impl Gate {
    /// The parsed event for an admitted record, `None` for skipped ones.
    fn admit(&mut self, sse: &SseEvent) -> Result<Option<Value>, String> {
        let name = sse.event.as_deref().unwrap_or_default();
        if name == "error" {
            return Err(sse.data.clone());
        }
        if !ANTHROPIC_MESSAGE_EVENTS.contains(&name) {
            return Ok(None);
        }
        let event = parse_json_with_repair(&sse.data).map_err(|error| {
            format!(
                "Could not parse Anthropic SSE event {name}: {error}; data={}; raw={}",
                sse.data,
                sse.raw.join("\\n"),
            )
        })?;
        match event.get("type").and_then(Value::as_str) {
            Some("message_start") => self.saw_start = true,
            Some("message_stop") => self.saw_stop = true,
            _ => {}
        }
        Ok(Some(event))
    }

    /// The end-of-stream check upstream runs after the last record.
    fn finish(&self) -> Result<(), String> {
        if self.saw_start && !self.saw_stop {
            return Err(String::from("Anthropic stream ended before message_stop"));
        }
        Ok(())
    }
}

/// A content block still receiving deltas, keyed by Anthropic's block index.
#[derive(Debug)]
enum OpenBlock {
    Text {
        index: usize,
        text: String,
    },
    Thinking {
        index: usize,
        block: ThinkingContent,
    },
    ToolCall {
        index: usize,
    },
}

/// The response state upstream keeps on `output` plus the open blocks.
struct EventState<'a> {
    model: &'a Model,
    usage_model: Model,
    claude_code_tool_names: bool,
    tools: &'a [Tool],
    usage: Usage,
    stop_reason: StopReason,
    error_message: Option<String>,
    content_len: usize,
    open: HashMap<u64, OpenBlock>,
    input_transformations: Option<Vec<Value>>,
}

impl<'a> EventState<'a> {
    fn new(model: &'a Model, claude_code_tool_names: bool, tools: &'a [Tool]) -> Self {
        Self {
            model,
            usage_model: model.clone(),
            claude_code_tool_names,
            tools,
            usage: Usage::default(),
            stop_reason: StopReason::Pending,
            error_message: None,
            content_len: 0,
            open: HashMap::new(),
            input_transformations: None,
        }
    }

    /// Fold one Anthropic event into the stream.
    async fn apply(
        &mut self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        match event.get("type").and_then(Value::as_str) {
            Some("message_start") => self.message_start(event, sender).await,
            Some("content_block_start") => self.block_start(event, sender).await,
            Some("content_block_delta") => self.block_delta(event, sender).await,
            Some("content_block_stop") => self.block_stop(event, sender).await,
            Some("message_delta") => self.message_delta(event, sender).await,
            _ => Ok(()),
        }
    }

    async fn message_start(
        &mut self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        let message = event.get("message").unwrap_or(&Value::Null);
        if let Some(Value::Array(items)) = message.get("input_transformations") {
            self.input_transformations = Some(items.clone());
        }
        if let Some(id) = message.get("id").and_then(Value::as_str) {
            send(sender, Metadata::ResponseId(id.to_owned())).await?;
        }
        let response_model = message.get("model").and_then(Value::as_str);
        if let Some(response_model) = response_model.filter(|m| *m != self.model.id) {
            send(sender, Metadata::ResponseModel(response_model.to_owned())).await?;
            if let Some(cost) = fallback_cost(self.model, response_model) {
                response_model.clone_into(&mut self.usage_model.id);
                self.usage_model.cost = cost;
            }
        }
        let usage = message.get("usage").unwrap_or(&Value::Null);
        self.usage.input = token(usage, "input_tokens").unwrap_or(0);
        self.usage.output = token(usage, "output_tokens").unwrap_or(0);
        self.usage.cache_read = token(usage, "cache_read_input_tokens").unwrap_or(0);
        self.usage.cache_write = token(usage, "cache_creation_input_tokens").unwrap_or(0);
        self.usage.cache_write1h = Some(cache_write_1h(usage).unwrap_or(0));
        self.update_usage(None, sender).await
    }

    async fn block_start(
        &mut self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        let block = event.get("content_block").unwrap_or(&Value::Null);
        let key = event.get("index").and_then(Value::as_u64).unwrap_or(0);
        let open = match block.get("type").and_then(Value::as_str) {
            Some("fallback") => {
                if self.content_len > 0 {
                    return Err(String::from(
                        "Anthropic performed an unsupported mid-output model fallback",
                    ));
                }
                return Ok(());
            }
            Some("text") => {
                let index = sender.text_start().await.map_err(|_| closed())?;
                OpenBlock::Text {
                    index,
                    text: string_field(block, "text"),
                }
            }
            Some("thinking") => {
                let index = sender.thinking_start().await.map_err(|_| closed())?;
                OpenBlock::Thinking {
                    index,
                    block: ThinkingContent {
                        thinking: string_field(block, "thinking"),
                        thinking_signature: Some(string_field(block, "signature")),
                        redacted: None,
                    },
                }
            }
            Some("redacted_thinking") => {
                let index = sender.thinking_start().await.map_err(|_| closed())?;
                OpenBlock::Thinking {
                    index,
                    block: ThinkingContent {
                        thinking: String::from("[Reasoning redacted]"),
                        thinking_signature: block
                            .get("data")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                        redacted: Some(true),
                    },
                }
            }
            Some("tool_use") => {
                let name = string_field(block, "name");
                let call = ToolCall {
                    id: string_field(block, "id"),
                    name: if self.claude_code_tool_names {
                        from_claude_code_name(&name, self.tools)
                    } else {
                        name
                    },
                    arguments: block
                        .get("input")
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default(),
                    thought_signature: None,
                    namespace: None,
                    arguments_error: None,
                };
                let index = sender.toolcall_start(call).await.map_err(|_| closed())?;
                OpenBlock::ToolCall { index }
            }
            _ => return Ok(()),
        };
        self.content_len += 1;
        self.open.insert(key, open);
        Ok(())
    }

    async fn block_delta(
        &mut self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        let key = event.get("index").and_then(Value::as_u64).unwrap_or(0);
        let delta = event.get("delta").unwrap_or(&Value::Null);
        let Some(open) = self.open.get_mut(&key) else {
            return Ok(());
        };
        let sent = match (delta.get("type").and_then(Value::as_str), open) {
            (Some("text_delta"), OpenBlock::Text { index, text }) => {
                let piece = string_field(delta, "text");
                text.push_str(&piece);
                sender.text_delta(*index, &piece).await
            }
            (Some("thinking_delta"), OpenBlock::Thinking { index, block }) => {
                let piece = string_field(delta, "thinking");
                block.thinking.push_str(&piece);
                sender.thinking_delta(*index, &piece).await
            }
            (Some("input_json_delta"), OpenBlock::ToolCall { index }) => {
                sender
                    .toolcall_delta(*index, &string_field(delta, "partial_json"))
                    .await
            }
            (Some("signature_delta"), OpenBlock::Thinking { block, .. }) => {
                block
                    .thinking_signature
                    .get_or_insert_with(String::new)
                    .push_str(&string_field(delta, "signature"));
                Ok(())
            }
            _ => Ok(()),
        };
        sent.map_err(|_| closed())
    }

    async fn block_stop(
        &mut self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        let key = event.get("index").and_then(Value::as_u64).unwrap_or(0);
        let sent = match self.open.remove(&key) {
            Some(OpenBlock::Text { index, text }) => {
                let block = TextContent {
                    text,
                    text_signature: None,
                };
                sender.text_end(index, block).await
            }
            Some(OpenBlock::Thinking { index, block }) => sender.thinking_end(index, block).await,
            Some(OpenBlock::ToolCall { index }) => sender.toolcall_end(index).await,
            None => Ok(()),
        };
        sent.map_err(|_| closed())
    }

    async fn message_delta(
        &mut self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        if let Some(Value::Array(items)) = event.get("input_transformations") {
            self.input_transformations = Some(items.clone());
        }
        let delta = event.get("delta").unwrap_or(&Value::Null);
        if let Some(reason) = delta
            .get("stop_reason")
            .and_then(Value::as_str)
            .filter(|r| !r.is_empty())
        {
            send(sender, Metadata::RawStopReason(reason.to_owned())).await?;
            let (stop_reason, error_message) = map_stop_reason(reason, delta.get("stop_details"))?;
            self.stop_reason = stop_reason;
            if error_message.is_some() {
                self.error_message = error_message;
            }
        }
        let usage = event.get("usage").filter(|u| u.is_object());
        if let Some(usage) = usage {
            if let Some(n) = token(usage, "input_tokens") {
                self.usage.input = n;
            }
            if let Some(n) = token(usage, "output_tokens") {
                self.usage.output = n;
            }
            if let Some(n) = token(usage, "cache_read_input_tokens") {
                self.usage.cache_read = n;
            }
            if let Some(n) = token(usage, "cache_creation_input_tokens") {
                self.usage.cache_write = n;
            }
            if let Some(n) = cache_write_1h(usage) {
                self.usage.cache_write1h = Some(n);
            }
            if let Some(n) = usage
                .get("output_tokens_details")
                .and_then(|details| token(details, "thinking_tokens"))
            {
                self.usage.reasoning = Some(n);
            }
        }
        self.update_usage(usage, sender).await
    }

    /// Recompute the total and cost, take `OpenRouter`'s billed cost from a
    /// `message_delta` usage that reports one, then publish the usage.
    async fn update_usage(
        &mut self,
        reported: Option<&Value>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        self.usage.total_tokens =
            self.usage.input + self.usage.output + self.usage.cache_read + self.usage.cache_write;
        calculate_cost(&self.usage_model, &mut self.usage);
        if let Some(reported) = reported.filter(|_| is_openrouter_model(self.model)) {
            apply_openrouter_reported_cost(&mut self.usage, reported);
        }
        send(sender, Metadata::Usage(self.usage)).await
    }

    /// The terminal decision upstream makes after the event loop.
    /// `appendAssistantMessageDiagnostic` at stream end — emitted only when
    /// transformations were reported (upstream :902-912).
    fn input_transformations_diagnostic(&self) -> Option<AssistantMessageDiagnostic> {
        let transformations = self
            .input_transformations
            .as_ref()?
            .iter()
            .map(transformation_entry)
            .collect::<Vec<_>>();
        if transformations.is_empty() {
            return None;
        }
        let mut details = Map::new();
        details.insert(
            String::from("transformations"),
            Value::Array(transformations),
        );
        Some(AssistantMessageDiagnostic {
            kind: String::from("anthropic_input_transformations"),
            timestamp: wall_ms(),
            error: None,
            details: Some(details),
        })
    }

    fn outcome(&self) -> Result<DoneReason, String> {
        match self.stop_reason {
            StopReason::Pending => {
                Err(String::from("Anthropic stream ended without a stop reason"))
            }
            StopReason::Aborted | StopReason::Error => Err(self
                .error_message
                .clone()
                .unwrap_or_else(|| String::from("An unknown error occurred"))),
            StopReason::Stop => Ok(DoneReason::Stop),
            StopReason::Length => Ok(DoneReason::Length),
            StopReason::ToolUse => Ok(DoneReason::ToolUse),
            StopReason::Deferred => Ok(DoneReason::Deferred),
        }
    }
}

/// `input_transformations` entry → `{type?, path?, reason?}` — upstream
/// keeps only non-null fields.
fn transformation_entry(item: &Value) -> Value {
    let mut entry = Map::new();
    for key in ["type", "path", "reason"] {
        if let Some(value) = item.get(key).filter(|v| !v.is_null()) {
            entry.insert(String::from(key), value.clone());
        }
    }
    Value::Object(entry)
}

/// `mapStopReason`: Anthropic stop reason to pi's, with the error text for
/// refusals and safety stops.
fn map_stop_reason(
    reason: &str,
    details: Option<&Value>,
) -> Result<(StopReason, Option<String>), String> {
    match reason {
        "end_turn" | "pause_turn" | "stop_sequence" => Ok((StopReason::Stop, None)),
        "max_tokens" => Ok((StopReason::Length, None)),
        "tool_use" => Ok((StopReason::ToolUse, None)),
        "refusal" => {
            let explanation = details
                .and_then(|d| d.get("explanation"))
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .unwrap_or("The model refused to complete the request");
            Ok((StopReason::Error, Some(explanation.to_owned())))
        }
        "sensitive" => Ok((
            StopReason::Error,
            Some(String::from("Provider stopped with: sensitive")),
        )),
        other => Err(format!("Unhandled stop reason: {other}")),
    }
}

/// The catalog cost of an allowed fallback model the provider answered with.
fn fallback_cost(model: &Model, response_model: &str) -> Option<crate::types::model::ModelCost> {
    let fallbacks = model
        .compat
        .as_ref()?
        .get("allowedFallbackModels")?
        .as_array()?;
    let entry = fallbacks.iter().find(|fallback| {
        fallback.get("provider").and_then(Value::as_str) == Some(model.provider.as_str())
            && fallback.get("model").and_then(Value::as_str) == Some(response_model)
    })?;
    serde_json::from_value(entry.get("cost")?.clone()).ok()
}

/// A non-null token count; JS `|| 0` and `!= null` both treat absence alike.
fn token(usage: &Value, name: &str) -> Option<u64> {
    usage.get(name).and_then(Value::as_u64)
}

/// `cache_creation.ephemeral_1h_input_tokens`.
fn cache_write_1h(usage: &Value) -> Option<u64> {
    usage
        .get("cache_creation")
        .and_then(|creation| token(creation, "ephemeral_1h_input_tokens"))
}

/// A string field, `""` when absent (upstream's `?? ""`).
fn string_field(value: &Value, name: &str) -> String {
    value
        .get(name)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}
