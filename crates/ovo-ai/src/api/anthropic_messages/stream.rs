// Ported from earendil-works/pi packages/ai/src/api/anthropic-messages.ts (MIT).
//! Streaming side of the anthropic-messages adapter: pi's event gating
//! (`iterateAnthropicEvents`) and the mapping of Anthropic stream events onto
//! the assistant stream (`stream` in `anthropic-messages.ts`).
//!
//! pi decodes SSE itself and delivers a record left pending at end of
//! stream, which is [`EndOfStream::Flush`].
//!

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use secrecy::ExposeSecret;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::convert::from_claude_code_name;
use super::thread::{
    ThreadEntry, ThreadFallback, ThreadReplyContext, ThreadRequest, ThreadStore,
    classify_thread_error, create_thread_request, record_thread_reply,
};
use super::{
    AnthropicMessagesSettings, AnthropicOptions, PreparedRequest, build_prepared_request,
    is_claude_oauth_token,
};
use crate::api::constrained_sampling::is_strict_tool_limit_error_message;
use crate::api::stream_support::{
    DeltaEvent, DeltaQueue, Field, Fragment, STREAM_CAPACITY, ScopedPost, Settlement, closed,
    finish_provider, header_pairs, initial_message, post_provider_json, publish_effort,
    publish_provider_event, publish_response, send,
};
use crate::auth::env::Env;
use crate::auth::federation::{
    AccessToken, FederationCache, FederationError, FederationTokens, OAUTH_API_BETA_HEADER,
    config_from_env,
};
use crate::auth::file_read::FileRead;
use crate::auth::redact::CredentialRedactor;
use crate::cost::{apply_openrouter_reported_cost, calculate_cost, is_openrouter_model};
use crate::http::client::{
    HttpClient, PreparedPost, ProviderAttemptPost, ProviderPostOutcome, ProviderProtocol,
    ProviderSdkBody, ProviderSdkError, RenewablePostError, RenewableProviderPost, StatuslessKind,
};
use crate::http::sse::{EndOfStream, RecordEnd, SseEvent, SseEventStream};
use crate::json::repair::parse_json_with_repair;
use crate::json::streaming::ToolCallArgumentsStream;
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::provider::ChatApi;
use crate::stream::publication::{CredentialPublication, ProviderFailure, TerminalDiagnostic};
use crate::stream::{AssistantStream, AssistantStreamSender, DoneReason, Metadata};
use crate::transcript::{TranscriptContext, get_current_tools};
use crate::types::content::{
    AssistantContentBlock, StopReason, TextContent, ThinkingContent, ToolCall,
};
use crate::types::message::AssistantMessage;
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
    threads: Arc<Mutex<ThreadStore>>,
    federation: Option<FederationRuntime>,
}

impl AnthropicMessagesApi {
    /// An adapter sending requests through the shared `http` pool.
    #[must_use]
    pub fn new(http: Arc<HttpClient>) -> Self {
        Self {
            http,
            settings: AnthropicMessagesSettings {
                claude_code_tool_names: None,
            },
            threads: Arc::new(Mutex::new(ThreadStore::new())),
            federation: None,
        }
    }

    /// An adapter with settings applied to every request; a request's own
    /// option wins.
    #[must_use]
    pub fn with_settings(http: Arc<HttpClient>, settings: AnthropicMessagesSettings) -> Self {
        Self {
            http,
            settings,
            threads: Arc::new(Mutex::new(ThreadStore::new())),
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
        let threads = Arc::clone(&self.threads);
        let federation = self.federation.clone();
        let fallback = base.clone();
        AssistantStream::spawn(base, STREAM_CAPACITY, move |mut sender| async move {
            let signal = options.base.signal.clone().unwrap_or_default();
            let outcome = run(
                RunTarget {
                    http: &http,
                    threads: &threads,
                    federation: federation.as_ref(),
                    model: &model,
                },
                &context,
                &options,
                &signal,
                &mut sender,
            )
            .await;
            finish_provider(sender, outcome, signal.is_cancelled()).await;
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

enum AttemptRejection {
    StrictLimit(TerminalDiagnostic),
    Thread {
        diagnostic: TerminalDiagnostic,
        fallback: ThreadFallback,
    },
}

/// Convert an Anthropic `ProviderPostOutcome` into a response, a recoverable
/// thread or strict-tool downgrade (`Ok(Err(_))`), or a terminal failure.
fn handle_anthropic_outcome(
    outcome: ProviderPostOutcome,
    has_preferred_strict_tools: bool,
    disable_preferred_strict_tools: bool,
    allow_thread_fallback: bool,
    signal: &CancellationToken,
    publication: &CredentialPublication,
) -> Result<Result<reqwest::Response, AttemptRejection>, ProviderFailure> {
    match outcome {
        ProviderPostOutcome::Success(response) => Ok(Ok(response)),
        ProviderPostOutcome::Cancelled => Err(TerminalDiagnostic::fixed("Request aborted").into()),
        ProviderPostOutcome::SetupError(message) => {
            Err(TerminalDiagnostic::fixed_owned(message).into())
        }
        ProviderPostOutcome::LocalBodyLimit { status, notice } => {
            Err(TerminalDiagnostic::fixed_owned(with_status(Some(status), notice)).into())
        }
        ProviderPostOutcome::StatuslessFailure(failure) => {
            if signal.is_cancelled() {
                return Err(TerminalDiagnostic::fixed("Request aborted").into());
            }
            let diagnostic = match failure.kind {
                StatuslessKind::Unconfirmed(notice) => {
                    TerminalDiagnostic::fixed_owned(with_status(failure.transport_status, notice))
                }
                StatuslessKind::Parse(msg) | StatuslessKind::Transport(msg) => {
                    publication.text_diagnostic(|field| field(&msg))
                }
            };
            Err(diagnostic.into())
        }
        ProviderPostOutcome::SdkError(error) => {
            if signal.is_cancelled() {
                return Err(TerminalDiagnostic::fixed("Request aborted").into());
            }
            let (diagnostic, strict_limit, thread_fallback) =
                sdk_error_diagnostic(&error, publication)?;
            if allow_thread_fallback && let Some(fallback) = thread_fallback {
                return Ok(Err(AttemptRejection::Thread {
                    diagnostic,
                    fallback,
                }));
            }
            if !disable_preferred_strict_tools && has_preferred_strict_tools && strict_limit {
                return Ok(Err(AttemptRejection::StrictLimit(diagnostic)));
            }
            Err(diagnostic.into())
        }
    }
}

// pi exposes `betas` to the hook; the SDK lifts them out of the body.
// Use that same final list for every resend and for the thread fingerprint.
async fn apply_on_payload(
    prepared: &mut PreparedRequest,
    base: &StreamOptions,
    model: &Model,
    signal: &CancellationToken,
    federated: bool,
) -> Result<Option<String>, ProviderFailure> {
    let request = &mut prepared.request;
    let built = std::mem::take(&mut prepared.betas);
    let override_betas = if let Some(hook) = &base.on_payload {
        let mut input = std::mem::take(&mut request.params);
        if !built.is_empty() {
            input.insert("betas".into(), Value::from(built));
        }
        let payload = Value::Object(input);
        let next = tokio::select! {
            biased;
            () = signal.cancelled() => return Err(TerminalDiagnostic::fixed("This operation was aborted").into()),
            next = hook(&payload, model) => next.map_err(|error| error.to_string())?,
        };
        let mut params = match next.unwrap_or(payload) {
            Value::Object(map) => map,
            _ => Map::new(),
        };
        params.insert("stream".into(), Value::Bool(true));
        let list = params.shift_remove("betas").unwrap_or(Value::Null);
        request.params = params;
        serde_json::from_value::<Option<Vec<String>>>(list)
            .map_err(|_| TerminalDiagnostic::fixed("Invalid Anthropic beta list"))?
    } else {
        (!built.is_empty()).then_some(built)
    };
    // Absent/null inherits the SDK client default. An empty array instead
    // supplies an explicit empty header, distinct from no header at all.
    let mut beta = override_betas.map(|list| list.join(",")).or_else(|| {
        super::configured_beta(model, base)
            .and_then(Value::as_str)
            .map(str::to_owned)
    });
    if federated {
        // The SDK splits the merged header before appending OAuth. An
        // explicit empty override contributes one empty entry, not zero.
        let mut features: Vec<_> = beta
            .as_deref()
            .into_iter()
            .flat_map(|value| value.split(','))
            .map(crate::text::js_trim)
            .collect();
        if !features.contains(&OAUTH_API_BETA_HEADER) {
            features.push(OAUTH_API_BETA_HEADER);
            beta = Some(features.join(","));
        }
    }
    request
        .headers
        .retain(|name, _| !name.eq_ignore_ascii_case("anthropic-beta"));
    if let Some(value) = &beta {
        request
            .headers
            .insert("anthropic-beta".into(), Value::from(value.as_str()));
    }
    Ok(beta)
}

struct FederatedAuth {
    tokens: FederationTokens,
    cache: FederationCache,
    dispatched: bool,
    access: AccessToken,
    prior_credentials: CredentialRedactor,
}

impl FederatedAuth {
    fn prepare_headers(&self, headers: &mut Map<String, Value>) {
        headers.retain(|name, _| !name.eq_ignore_ascii_case("authorization"));
        headers.insert(
            String::from("authorization"),
            Value::from(format!("Bearer {}", self.access.token)),
        );
    }

    fn seed_sender(
        &mut self,
        http: &HttpClient,
        url: &str,
        headers: &mut Map<String, Value>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), String> {
        self.prepare_headers(headers);
        let post = http
            .prepare_signed_post(url, &header_pairs(headers), &self.prior_credentials)
            .map_err(|error| crate::http::error_body::with_cause_detail(&error))?;
        sender.bind_provider(&post);
        self.prior_credentials = post.credentials();
        Ok(())
    }
}

struct FederatedPost<'a> {
    http: &'a HttpClient,
    auth: &'a mut FederatedAuth,
    sender: &'a mut AssistantStreamSender,
    url: &'a str,
    headers: Map<String, Value>,
}

impl RenewableProviderPost for FederatedPost<'_> {
    fn prepare<'a>(
        &'a mut self,
        signal: &'a CancellationToken,
    ) -> futures::future::BoxFuture<'a, Result<PreparedPost, RenewablePostError>> {
        Box::pin(async move {
            // The first grant was acquired before the payload hook. Every
            // resend, even a fresh thread or strict attempt, re-enters the
            // cache so both SDK refresh windows apply.
            if self.auth.dispatched || !self.auth.access.is_current() {
                self.auth.access =
                    self.auth
                        .cache
                        .token(signal)
                        .await
                        .map_err(|error| match error {
                            FederationError::Aborted => RenewablePostError::Cancelled,
                            other => RenewablePostError::Setup(other.to_string()),
                        })?;
            }
            self.auth.prepare_headers(&mut self.headers);
            let post = self
                .http
                .prepare_signed_post(
                    self.url,
                    &header_pairs(&self.headers),
                    &self.auth.prior_credentials,
                )
                .map_err(|error| {
                    RenewablePostError::Setup(crate::http::error_body::with_cause_detail(&error))
                })?;
            self.sender.bind_provider(&post);
            self.auth.prior_credentials = post.credentials();
            self.auth.dispatched = true;
            Ok(post)
        })
    }

    fn publication(&self) -> &CredentialPublication {
        self.sender.publication()
    }

    fn unauthorized(&mut self) {
        self.auth
            .tokens
            .invalidate(&self.auth.cache, &self.auth.access);
    }
}

struct SendContext<'a> {
    http: &'a HttpClient,
    threads: &'a Mutex<ThreadStore>,
    model: &'a Model,
    base: &'a StreamOptions,
    signal: &'a CancellationToken,
    url: &'a str,
    headers: &'a Map<String, Value>,
    params: &'a Map<String, Value>,
    has_preferred_strict_tools: bool,
    disable_preferred_strict_tools: bool,
}

async fn post_once(
    ctx: &SendContext<'_>,
    auth: Option<&mut FederatedAuth>,
    body: Bytes,
    sender: &mut AssistantStreamSender,
    allow_thread_fallback: bool,
) -> Result<Result<reqwest::Response, AttemptRejection>, ProviderFailure> {
    let sent = if let Some(auth) = auth {
        let mut federated = FederatedPost {
            http: ctx.http,
            auth,
            sender,
            url: ctx.url,
            headers: ctx.headers.clone(),
        };
        post_provider_json(
            ctx.http,
            ScopedPost {
                url: ctx.url,
                body: &body,
                attempt: ProviderAttemptPost::Renewable(&mut federated),
                protocol: ProviderProtocol::Anthropic,
            },
            ctx.base,
            ctx.signal,
            ctx.model,
        )
        .await
    } else {
        let post = ctx
            .http
            .prepare_post(ctx.url, &header_pairs(ctx.headers))
            .map_err(|error| crate::http::error_body::with_cause_detail(&error))?;
        sender.bind_provider(&post);
        post_provider_json(
            ctx.http,
            ScopedPost {
                url: ctx.url,
                body: &body,
                attempt: ProviderAttemptPost::Fixed {
                    post: Box::new(post),
                    publication: sender.publication(),
                },
                protocol: ProviderProtocol::Anthropic,
            },
            ctx.base,
            ctx.signal,
            ctx.model,
        )
        .await
    };
    handle_anthropic_outcome(
        sent,
        ctx.has_preferred_strict_tools,
        ctx.disable_preferred_strict_tools,
        allow_thread_fallback,
        ctx.signal,
        sender.publication(),
    )
}

async fn send_thread_request(
    ctx: &SendContext<'_>,
    mut auth: Option<&mut FederatedAuth>,
    thread: Option<ThreadRequest>,
    sender: &mut AssistantStreamSender,
) -> Result<Result<(reqwest::Response, Option<ThreadRequest>), TerminalDiagnostic>, ProviderFailure>
{
    let Some(initial) = thread else {
        let body = crate::json::to_vec(&Value::Object(ctx.params.clone()))
            .map_err(|error| error.to_string())?;
        return match post_once(ctx, auth, Bytes::from(body), sender, false).await? {
            Ok(response) => Ok(Ok((response, None))),
            Err(AttemptRejection::StrictLimit(diagnostic)) => Ok(Err(diagnostic)),
            Err(AttemptRejection::Thread { diagnostic, .. }) => Err(diagnostic.into()),
        };
    };
    let (diagnostic, fallback) = match post_once(
        ctx,
        auth.as_deref_mut(),
        Bytes::from(initial.body.clone()),
        sender,
        true,
    )
    .await?
    {
        Ok(response) => return Ok(Ok((response, Some(initial)))),
        Err(AttemptRejection::StrictLimit(diagnostic)) => return Ok(Err(diagnostic)),
        Err(AttemptRejection::Thread {
            diagnostic,
            fallback,
        }) => (diagnostic, fallback),
    };
    let reason = match &fallback {
        ThreadFallback::StartNewThread(code) => (*code).to_owned(),
        ThreadFallback::DisableThreads(reason) => reason.clone(),
    };
    // Emit before the resend so a failed resend keeps the diagnostic.
    sender
        .thread_fallback(diagnostic, reason)
        .await
        .map_err(|_| closed())?;
    let (retry_body, next_thread) = match fallback {
        ThreadFallback::StartNewThread(_) => {
            let created = create_thread_request(&initial.session_id, ctx.params)?;
            (created.body.clone(), Some(created))
        }
        ThreadFallback::DisableThreads(_) => {
            let plain = crate::json::to_vec(&Value::Object(ctx.params.clone()))
                .map_err(|error| error.to_string())?;
            (plain, None)
        }
    };
    match post_once(ctx, auth, Bytes::from(retry_body), sender, false).await? {
        Ok(response) => {
            if next_thread.is_none() {
                ctx.threads
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .set(initial.session_id, ThreadEntry::Off);
            }
            Ok(Ok((response, next_thread)))
        }
        Err(AttemptRejection::StrictLimit(retry_diagnostic)) => Ok(Err(retry_diagnostic)),
        Err(AttemptRejection::Thread {
            diagnostic: retry_diagnostic,
            ..
        }) => Err(retry_diagnostic.into()),
    }
}

async fn resolve_federation(
    runtime: Option<&FederationRuntime>,
    model: &Model,
    base: &StreamOptions,
    signal: &CancellationToken,
) -> Result<Option<FederatedAuth>, String> {
    match merged_request_auth(model, base) {
        MergedAuth::Owned => Ok(None),
        MergedAuth::SuppressedAuthorization => {
            Err(format!("No API key for provider: {}", model.provider))
        }
        MergedAuth::None => {
            if model.provider.as_str() == "anthropic"
                && let Some(runtime) = runtime
                && let Some(config) = config_from_env(base.env.as_ref(), runtime.env.as_ref())
            {
                if signal.is_cancelled() {
                    return Err(FederationError::Aborted.to_string());
                }
                let cache = runtime.tokens.select(&model.base_url, config);
                let access = cache
                    .token(signal)
                    .await
                    .map_err(|error| error.to_string())?;
                return Ok(Some(FederatedAuth {
                    tokens: runtime.tokens.clone(),
                    cache,
                    dispatched: false,
                    access,
                    prior_credentials: CredentialRedactor::unconfigured(),
                }));
            }
            Err(format!("No API key for provider: {}", model.provider))
        }
    }
}

struct RunTarget<'a> {
    http: &'a HttpClient,
    threads: &'a Mutex<ThreadStore>,
    federation: Option<&'a FederationRuntime>,
    model: &'a Model,
}

/// Send the request and fold the response events; the error string is the
/// message upstream's `catch` records.
async fn run(
    target: RunTarget<'_>,
    context: &TranscriptContext,
    options: &AnthropicOptions,
    signal: &CancellationToken,
    sender: &mut AssistantStreamSender,
) -> Result<DoneReason, ProviderFailure> {
    let RunTarget {
        http,
        threads,
        federation,
        model,
    } = target;
    let base = &options.base;
    let mut auth = resolve_federation(federation, model, base, signal).await?;
    let oauth = is_claude_oauth_token(
        model,
        base.api_key
            .as_ref()
            .map_or_default(ExposeSecret::expose_secret),
    );
    let session = base.session_id.as_deref();
    let mut disable_preferred_strict_tools = http.exceeded_strict_limit(session);
    let (response, thread, params, prepared_betas, allow_empty_signature) = loop {
        // `signal.throwIfAborted()` throws the signal's default reason.
        if signal.is_cancelled() {
            return Err(TerminalDiagnostic::fixed("This operation was aborted").into());
        }
        let mut prepared =
            build_prepared_request(model, context, options, disable_preferred_strict_tools)?;
        let initial = &mut prepared.request;
        if let Some(auth) = &mut auth {
            auth.seed_sender(http, &initial.url, &mut initial.headers, sender)?;
        } else {
            let post = http
                .prepare_post(&initial.url, &header_pairs(&initial.headers))
                .map_err(|error| crate::http::error_body::with_cause_detail(&error))?;
            sender.bind_provider(&post);
        }
        publish_effort(sender, initial.provider_thinking_level.take()).await?;
        let beta = apply_on_payload(&mut prepared, base, model, signal, auth.is_some()).await?;
        // A hook can cancel and return Ready in the same poll. Do not take
        // the single-use reply for a turn that will never be submitted.
        if signal.is_cancelled() {
            return Err(TerminalDiagnostic::fixed("This operation was aborted").into());
        }
        let request = prepared.request;
        let params = request.params;
        let thread = if let Some(sid) = prepared.thread_session_id.as_deref()
            && base.disable_continuation != Some(true)
        {
            threads
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .prepare(model, sid, &params, beta.as_deref())?
        } else {
            None
        };
        let send_ctx = SendContext {
            http,
            threads,
            model,
            base,
            signal,
            url: &request.url,
            headers: &request.headers,
            params: &params,
            has_preferred_strict_tools: request.has_preferred_strict_tools,
            disable_preferred_strict_tools,
        };
        match send_thread_request(&send_ctx, auth.as_mut(), thread, sender).await? {
            Ok((response, active_thread)) => {
                break (
                    response,
                    active_thread,
                    params,
                    beta,
                    prepared.allow_empty_signature,
                );
            }
            Err(diagnostic) => {
                // Only a rejected request is downgraded, never a started stream.
                http.mark_strict_limit(session);
                disable_preferred_strict_tools = true;
                sender
                    .strict_fallback(diagnostic)
                    .await
                    .map_err(|_| closed())?;
            }
        }
    };
    if publish_response(sender, base, &response, model, signal)
        .await
        .is_none()
    {
        drop(response);
        return Err(TerminalDiagnostic::fixed("Request aborted").into());
    }
    sender.start().await.map_err(|_| closed())?;

    let claude_code_tool_names = oauth && options.claude_code_tool_names != Some(false);
    let tools = if claude_code_tool_names {
        get_current_tools(context.messages())
    } else {
        Vec::new()
    };
    let mut state = EventState::new(model, claude_code_tool_names, &tools);
    let reason = fold_response(response, &mut state, sender, base, signal).await?;
    if let Some(active_thread) = thread
        && let Some((reply_id, reply)) = state.into_thread_reply(reason, sender)
        && sender.redactor().safe_to_replay(&reply_id)
    {
        record_thread_reply(
            threads,
            &ThreadReplyContext {
                model,
                session_id: &active_thread.session_id,
                params: &params,
                beta: prepared_betas.as_deref(),
                claude_code_tool_names,
                allow_empty_signature,
            },
            &reply_id,
            reply,
        )?;
    }
    Ok(reason)
}

async fn fold_response(
    response: reqwest::Response,
    state: &mut EventState<'_>,
    sender: &mut AssistantStreamSender,
    base: &StreamOptions,
    signal: &CancellationToken,
) -> Result<DoneReason, ProviderFailure> {
    let mut events = SseEventStream::new(response.bytes_stream(), EndOfStream::Flush);
    let mut gate = Gate::default();
    let mut queue = DeltaQueue::new();
    let (end, outcome) = loop {
        let next = tokio::select! {
            biased;
            () = signal.cancelled() => {
                return Err(TerminalDiagnostic::fixed("Request was aborted").into());
            }
            next = events.next_record() => next,
        };
        let (sse, record_end) = match next {
            None => {
                break match gate.finish() {
                    Ok(()) => (Settlement::Complete, Ok(())),
                    Err(error) => (Settlement::Truncated, Err(ProviderFailure::from(error))),
                };
            }
            Some(Err(error)) => break (Settlement::Truncated, Err(error.to_string().into())),
            Some(Ok(record)) => record,
        };
        let incoming = match gate.admit(&sse, record_end, sender.publication()) {
            Ok(Some(event)) => event,
            Ok(None) => continue,
            Err(error) => {
                let end = if record_end == RecordEnd::Delimiter
                    && sse.event.as_deref() == Some("error")
                {
                    Settlement::Complete
                } else {
                    Settlement::Truncated
                };
                break (end, Err(error.into()));
            }
        };
        if let Err(error) = queue.push(incoming, sse.data.len(), sender) {
            break (Settlement::Truncated, Err(error.into()));
        }
        for event in queue.ready() {
            state.apply(&event, sender, base, signal).await?;
        }
    };
    for event in queue.finish(end, sender)? {
        state.apply(&event, sender, base, signal).await?;
    }
    outcome?;
    if signal.is_cancelled() {
        return Err(TerminalDiagnostic::fixed("Request was aborted").into());
    }
    let reason = state.outcome()?;
    if let Some(entries) = state.input_transformations() {
        sender
            .input_transformations(entries)
            .await
            .map_err(|_| closed())?;
    }
    Ok(reason)
}

/// The Anthropic SDK's `APIError` message (`makeMessage`): status plus the
/// body's truthy `message`, else the re-serialized truthy JSON body, else the
/// raw text, wrapped in the retry-delay-cap prefix when the cap was exceeded.
fn sdk_error_diagnostic(
    error: &ProviderSdkError,
    publication: &CredentialPublication,
) -> Result<(TerminalDiagnostic, bool, Option<ThreadFallback>), String> {
    let body = match &error.body {
        ProviderSdkBody::AnthropicTransport(message) => {
            let cap = error.retry_delay_cap;
            let diagnostic = publication.text_diagnostic(|field| {
                let inner = field(message);
                frame_cap(cap, inner)
            });
            return Ok((diagnostic, false, None));
        }
        ProviderSdkBody::AnthropicText(secret) => secret.expose_secret(),
        ProviderSdkBody::GoogleJson(_) | ProviderSdkBody::GoogleText { .. } => {
            return Err(String::from(
                "unexpected Google error payload in Anthropic adapter",
            ));
        }
    };
    let cap = error.retry_delay_cap;
    let Ok(parsed) = crate::json::from_str::<Value>(body) else {
        let original = with_status(error.status, body);
        let thread_fallback = cap
            .is_none()
            .then(|| classify_thread_error(error.status, None, &original))
            .flatten();
        let diagnostic = publication
            .text_diagnostic(|field| frame_cap(cap, with_status(error.status, &field(body))));
        return Ok((diagnostic, false, thread_fallback));
    };
    let invalid_request = error.status == Some(400)
        && parsed.pointer("/error/type").and_then(Value::as_str) == Some("invalid_request_error");
    let value = match parsed.get("message") {
        Some(Value::String(text)) if !text.is_empty() => {
            let original_sdk = with_status(error.status, text);
            let strict = cap.is_none()
                && invalid_request
                && is_strict_tool_limit_error_message(&original_sdk);
            let thread_fallback = cap
                .is_none()
                .then(|| classify_thread_error(error.status, Some(&parsed), &original_sdk))
                .flatten();
            let diagnostic = publication
                .text_diagnostic(|field| frame_cap(cap, with_status(error.status, &field(text))));
            return Ok((diagnostic, strict, thread_fallback));
        }
        Some(other) if crate::json::is_truthy(other) => other.clone(),
        _ if crate::json::is_truthy(&parsed) => parsed.clone(),
        _ => {
            let original = with_status(error.status, body);
            let thread_fallback = cap
                .is_none()
                .then(|| classify_thread_error(error.status, Some(&parsed), &original))
                .flatten();
            let diagnostic = publication
                .text_diagnostic(|field| frame_cap(cap, with_status(error.status, &field(body))));
            return Ok((diagnostic, false, thread_fallback));
        }
    };
    let render_sdk = |body_value: &Value| {
        Ok(with_status(
            error.status,
            &crate::json::to_string(body_value)?,
        ))
    };
    let original_sdk = render_sdk(&value).map_err(|e: crate::json::JsonError| e.to_string())?;
    let strict =
        cap.is_none() && invalid_request && is_strict_tool_limit_error_message(&original_sdk);
    let thread_fallback = cap
        .is_none()
        .then(|| classify_thread_error(error.status, Some(&parsed), &original_sdk))
        .flatten();
    let diagnostic =
        publication.json_diagnostic([value], |[field]| Ok(frame_cap(cap, render_sdk(field)?)))?;
    Ok((diagnostic, strict, thread_fallback))
}

fn frame_cap(cap: Option<crate::http::client::RetryDelayCap>, sdk_message: String) -> String {
    match cap {
        Some(cap) => {
            crate::http::retry::retry_delay_cap_message(cap.requested_ms, cap.max_ms, &sdk_message)
        }
        None => sdk_message,
    }
}

fn with_status(status: Option<u16>, message: &str) -> String {
    match (status, message.is_empty()) {
        (Some(status), false) => format!("{status} {message}"),
        (Some(status), true) => format!("{status} status code (no body)"),
        (None, _) => message.to_owned(),
    }
}

enum MergedAuth {
    Owned,
    SuppressedAuthorization,
    None,
}

/// Evaluate request auth across merged `model.headers` and caller headers
/// (last write wins, case-insensitively). An explicit `null` `authorization`
/// header suppresses federation without sending a token exchange.
fn merged_request_auth(model: &Model, options: &StreamOptions) -> MergedAuth {
    if options
        .api_key
        .as_ref()
        .is_some_and(|key| !key.expose_secret().is_empty())
    {
        return MergedAuth::Owned;
    }
    let mut authorization: Option<&Value> = None;
    let mut x_api_key: Option<&Value> = None;
    let mut cf_aig_authorization: Option<&Value> = None;
    for (name, value) in [model.headers.as_ref(), options.headers.as_ref()]
        .into_iter()
        .flatten()
        .flatten()
    {
        if name.eq_ignore_ascii_case("authorization") {
            authorization = Some(value);
        } else if name.eq_ignore_ascii_case("x-api-key") {
            x_api_key = Some(value);
        } else if name.eq_ignore_ascii_case("cf-aig-authorization") {
            cf_aig_authorization = Some(value);
        }
    }
    let has_value = |entry: Option<&Value>| {
        entry
            .and_then(Value::as_str)
            .is_some_and(|value| !crate::text::js_trim(value).is_empty())
    };
    if has_value(authorization) || has_value(x_api_key) || has_value(cf_aig_authorization) {
        MergedAuth::Owned
    } else if matches!(authorization, Some(Value::Null)) {
        MergedAuth::SuppressedAuthorization
    } else {
        MergedAuth::None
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
    fn admit(
        &mut self,
        sse: &SseEvent,
        end: RecordEnd,
        publication: &CredentialPublication,
    ) -> Result<Option<Value>, TerminalDiagnostic> {
        let name = sse.event.as_deref().unwrap_or_default();
        if name == "error" {
            return Err(publication.sse_diagnostic(sse, end, |_, data, _| data.to_owned()));
        }
        if !ANTHROPIC_MESSAGE_EVENTS.contains(&name) {
            return Ok(None);
        }
        let event = parse_json_with_repair(&sse.data).map_err(|error| {
            publication.sse_diagnostic(sse, end, |event_name, data, raw| {
                format!(
                    "Could not parse Anthropic SSE event {event_name}: {error}; data={data}; raw={raw}",
                )
            })
        })?;
        match event.get("type").and_then(Value::as_str) {
            Some("message_start") => self.saw_start = true,
            Some("message_stop") => self.saw_stop = true,
            _ => {}
        }
        Ok(Some(event))
    }

    /// The end-of-stream check upstream runs after the last record.
    fn finish(&self) -> Result<(), TerminalDiagnostic> {
        if self.saw_start && !self.saw_stop {
            return Err(TerminalDiagnostic::fixed(
                "Anthropic stream ended before message_stop",
            ));
        }
        Ok(())
    }
}

impl DeltaEvent for Value {
    fn fragment(&mut self) -> Fragment<'_> {
        let key = self.get("index").and_then(Self::as_u64).unwrap_or(0);
        let field = match self.get("type").and_then(Self::as_str) {
            Some("content_block_stop") => return Fragment::End(key),
            Some("content_block_start") => "content_block",
            Some("content_block_delta") => "delta",
            _ => return Fragment::Other,
        };
        let Some(part) = self.get_mut(field) else {
            return Fragment::Other;
        };
        // Match the fold's envelope and kind together. A malformed delta
        // tagged as a start must not release the real field's prefix.
        let replaces_block = field == "content_block";
        let (name, channel) = match (field, part.get("type").and_then(Self::as_str)) {
            ("content_block", Some("text")) | ("delta", Some("text_delta")) => {
                ("text", Field::Text(key))
            }
            ("content_block", Some("thinking")) | ("delta", Some("thinking_delta")) => {
                ("thinking", Field::Thinking(key))
            }
            ("content_block", Some("redacted_thinking")) => {
                return Fragment::ReplaceBlock(key);
            }
            ("content_block", Some("tool_use")) => {
                return Fragment::Tool {
                    index: key,
                    id: part.get("id").and_then(Self::as_str).unwrap_or_default(),
                    name: part.get("name").and_then(Self::as_str).unwrap_or_default(),
                    input: part.get("input"),
                };
            }
            ("delta", Some("input_json_delta")) => {
                return Fragment::Argument(
                    key,
                    part.get("partial_json")
                        .and_then(Self::as_str)
                        .unwrap_or_default(),
                );
            }
            _ => return Fragment::Other,
        };
        match part.get_mut(name) {
            Some(Self::String(text)) => Fragment::Piece {
                field: channel,
                text,
                replaces_block,
            },
            _ if replaces_block => Fragment::ReplaceBlock(key),
            _ => Fragment::Other,
        }
    }
}

/// A content block still receiving deltas, keyed by Anthropic's block index.
#[derive(Debug)]
enum OpenBlock {
    Text {
        index: usize,
        content_index: usize,
        text: String,
    },
    Thinking {
        index: usize,
        content_index: usize,
        block: ThinkingContent,
    },
    ToolCall {
        index: usize,
        content_index: usize,
        call: ToolCall,
        args: Box<ToolCallArgumentsStream>,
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
    error_message: Option<TerminalDiagnostic>,
    response_id: Option<String>,
    response_model: Option<String>,
    content: Vec<AssistantContentBlock>,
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
            response_id: None,
            response_model: None,
            content: Vec::new(),
            open: HashMap::new(),
            input_transformations: None,
        }
    }

    /// Fold one Anthropic event into the stream.
    async fn apply(
        &mut self,
        event: &Value,
        sender: &mut AssistantStreamSender,
        base: &StreamOptions,
        signal: &CancellationToken,
    ) -> Result<(), ProviderFailure> {
        if !publish_provider_event(sender, base, event, self.model, signal).await {
            return Err(TerminalDiagnostic::fixed("Request was aborted").into());
        }
        match event.get("type").and_then(Value::as_str) {
            Some("message_start") => self.message_start(event, sender).await,
            Some("content_block_start") => return self.block_start(event, sender).await,
            Some("content_block_delta") => self.block_delta(event, sender).await,
            Some("content_block_stop") => self.block_stop(event, sender).await,
            Some("message_delta") => return self.message_delta(event, sender).await,
            _ => Ok(()),
        }
        .map_err(Into::into)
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
            self.response_id = Some(id.to_owned());
            send(sender, Metadata::ResponseId(id.to_owned())).await?;
        }
        let response_model = message.get("model").and_then(Value::as_str);
        if let Some(response_model) = response_model.filter(|m| *m != self.model.id) {
            self.response_model = Some(response_model.to_owned());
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
    ) -> Result<(), ProviderFailure> {
        let block = event.get("content_block").unwrap_or(&Value::Null);
        let key = event.get("index").and_then(Value::as_u64).unwrap_or(0);
        let open = match block.get("type").and_then(Value::as_str) {
            Some("fallback") => {
                if !self.content.is_empty() {
                    return Err(TerminalDiagnostic::fixed(
                        "Anthropic performed an unsupported mid-output model fallback",
                    )
                    .into());
                }
                return Ok(());
            }
            Some("text") => {
                let index = sender.text_start().await.map_err(|_| closed())?;
                let text = string_field(block, "text");
                let content_index = self.content.len();
                self.content.push(AssistantContentBlock::Text(TextContent {
                    text: text.clone(),
                    text_signature: None,
                }));
                OpenBlock::Text {
                    index,
                    content_index,
                    text,
                }
            }
            Some("thinking") => {
                let index = sender.thinking_start().await.map_err(|_| closed())?;
                let thinking = ThinkingContent {
                    thinking: string_field(block, "thinking"),
                    thinking_signature: Some(string_field(block, "signature")),
                    redacted: None,
                };
                let content_index = self.content.len();
                self.content
                    .push(AssistantContentBlock::Thinking(thinking.clone()));
                OpenBlock::Thinking {
                    index,
                    content_index,
                    block: thinking,
                }
            }
            Some("redacted_thinking") => {
                let index = sender.thinking_start().await.map_err(|_| closed())?;
                let thinking = ThinkingContent {
                    thinking: String::from("[Reasoning redacted]"),
                    thinking_signature: block
                        .get("data")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    redacted: Some(true),
                };
                let content_index = self.content.len();
                self.content
                    .push(AssistantContentBlock::Thinking(thinking.clone()));
                OpenBlock::Thinking {
                    index,
                    content_index,
                    block: thinking,
                }
            }
            Some("tool_use") => {
                let name = if self.claude_code_tool_names {
                    from_claude_code_name(str_field(block, "name"), self.tools)
                } else {
                    string_field(block, "name")
                };
                let call = ToolCall {
                    id: string_field(block, "id"),
                    name,
                    arguments: block
                        .get("input")
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default(),
                    thought_signature: None,
                    namespace: None,
                    arguments_error: None,
                };
                let index = sender
                    .toolcall_start(call.clone())
                    .await
                    .map_err(|_| closed())?;
                let content_index = self.content.len();
                self.content
                    .push(AssistantContentBlock::ToolCall(call.clone()));
                OpenBlock::ToolCall {
                    index,
                    content_index,
                    call,
                    args: Box::new(ToolCallArgumentsStream::new()),
                }
            }
            _ => return Ok(()),
        };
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
            (Some("text_delta"), OpenBlock::Text { index, text, .. }) => {
                let piece = str_field(delta, "text");
                text.push_str(piece);
                sender.text_delta(*index, piece).await
            }
            (Some("thinking_delta"), OpenBlock::Thinking { index, block, .. }) => {
                let piece = str_field(delta, "thinking");
                block.thinking.push_str(piece);
                sender.thinking_delta(*index, piece).await
            }
            (Some("input_json_delta"), OpenBlock::ToolCall { index, args, .. }) => {
                let piece = str_field(delta, "partial_json");
                let _changes = args.append(piece);
                sender.toolcall_delta(*index, piece).await
            }
            (Some("signature_delta"), OpenBlock::Thinking { block, .. }) => {
                block
                    .thinking_signature
                    .get_or_insert_with(String::new)
                    .push_str(str_field(delta, "signature"));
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
        let Some(open) = self.open.remove(&key) else {
            return Ok(());
        };
        let (index, content_index, finalized) = finalize_open_block(open, sender.redactor());
        if let Some(slot) = self.content.get_mut(content_index) {
            *slot = finalized.clone();
        }
        let sent = match finalized {
            AssistantContentBlock::Text(block) => sender.text_end(index, block).await,
            AssistantContentBlock::Thinking(block) => sender.thinking_end(index, block).await,
            AssistantContentBlock::ToolCall(_) => sender.toolcall_end(index).await,
        };
        sent.map_err(|_| closed())
    }

    async fn message_delta(
        &mut self,
        event: &Value,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), ProviderFailure> {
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
            let (stop_reason, error_message) =
                map_stop_reason(reason, delta.get("stop_details"), sender.publication())?;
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
        self.update_usage(usage, sender).await.map_err(Into::into)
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
    fn input_transformations(&self) -> Option<Vec<Value>> {
        let transformations = self
            .input_transformations
            .as_ref()?
            .iter()
            .map(transformation_entry)
            .collect::<Vec<_>>();
        (!transformations.is_empty()).then_some(transformations)
    }

    fn outcome(&mut self) -> Result<DoneReason, ProviderFailure> {
        match self.stop_reason {
            StopReason::Pending => Err(TerminalDiagnostic::fixed(
                "Anthropic stream ended without a stop reason",
            )
            .into()),
            StopReason::Aborted | StopReason::Error => Err(self.error_message.take().map_or_else(
                || TerminalDiagnostic::fixed("An unknown error occurred").into(),
                ProviderFailure::Rendered,
            )),
            StopReason::Stop => Ok(DoneReason::Stop),
            StopReason::Length => Ok(DoneReason::Length),
            StopReason::ToolUse => Ok(DoneReason::ToolUse),
            StopReason::Deferred => Ok(DoneReason::Deferred),
        }
    }

    fn into_thread_reply(
        mut self,
        reason: DoneReason,
        sender: &AssistantStreamSender,
    ) -> Option<(String, AssistantMessage)> {
        if self.response_model.is_some() {
            return None;
        }
        let reply_id = self.response_id.take().filter(|id| !id.is_empty())?;
        for (_, open) in self.open.drain() {
            let (_, content_index, finalized) = finalize_open_block(open, sender.redactor());
            if let Some(slot) = self.content.get_mut(content_index) {
                *slot = finalized;
            }
        }
        let mut message = AssistantMessage::empty(self.model, 0);
        message.content = self.content;
        message.usage = self.usage;
        message.stop_reason = StopReason::from(reason);
        message.response_id = Some(reply_id.clone());
        Some((reply_id, message))
    }
}

fn finalize_open_block(
    open: OpenBlock,
    redactor: &CredentialRedactor,
) -> (usize, usize, AssistantContentBlock) {
    match open {
        OpenBlock::Text {
            index,
            content_index,
            text,
        } => (
            index,
            content_index,
            AssistantContentBlock::Text(TextContent {
                text,
                text_signature: None,
            }),
        ),
        OpenBlock::Thinking {
            index,
            content_index,
            mut block,
        } => {
            block.thinking_signature = block
                .thinking_signature
                .filter(|s| redactor.safe_to_replay(s));
            (index, content_index, AssistantContentBlock::Thinking(block))
        }
        OpenBlock::ToolCall {
            index,
            content_index,
            mut call,
            args,
        } => {
            if !args.text().is_empty() {
                let finished = args.finish();
                call.arguments = finished.arguments;
                call.arguments_error = finished.arguments_error;
            }
            (index, content_index, AssistantContentBlock::ToolCall(call))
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
    publication: &CredentialPublication,
) -> Result<(StopReason, Option<TerminalDiagnostic>), TerminalDiagnostic> {
    match reason {
        "end_turn" | "pause_turn" | "stop_sequence" => Ok((StopReason::Stop, None)),
        "max_tokens" => Ok((StopReason::Length, None)),
        "tool_use" => Ok((StopReason::ToolUse, None)),
        "refusal" => {
            let explanation = details
                .and_then(|d| d.get("explanation"))
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty());
            let diagnostic = publication.text_diagnostic(|field| {
                explanation
                    .map_or_else(|| "The model refused to complete the request".into(), field)
            });
            Ok((StopReason::Error, Some(diagnostic)))
        }
        "sensitive" => Ok((StopReason::Error, Some(publication.stopped_with(reason)))),
        other => Err(publication.unhandled_stop(other)),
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

/// A borrowed string field, `""` when absent (upstream's `?? ""`).
fn str_field<'a>(value: &'a Value, name: &str) -> &'a str {
    value.get(name).and_then(Value::as_str).unwrap_or_default()
}

/// A string field, `""` when absent (upstream's `?? ""`).
fn string_field(value: &Value, name: &str) -> String {
    str_field(value, name).to_owned()
}
