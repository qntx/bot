// Ported from earendil-works/pi packages/ai/src/api/openai-codex-responses.ts (MIT).
//! Codex Responses request preparation and its two transports.
//!
//! The default auto mode opens a WebSocket first and falls back to compressed
//! SSE when the connection fails before the first mapped event;
//! `Transport::Sse` skips the WebSocket entirely. Clones share in-memory
//! connections by original session ID and account. Only explicit `Auto` and
//! `WebsocketCached` can continue a matching input on the same connection.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use base64::{
    Engine, alphabet,
    engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig},
};
use secrecy::ExposeSecret;
use serde_json::{Map, Value, json};

use crate::api::constrained_sampling::create_grammar_tool_input_properties;
use crate::api::openai_prompt_cache::clamp_openai_prompt_cache_key;
use crate::api::openai_responses::convert::{
    ConvertOptions, EffortUpdates, PreparedResponsesPrompt, ToolOptions, prepare_responses_prompt,
};
use crate::api::openai_responses::{
    MIN_OUTPUT_TOKENS, OPENAI_TOOL_CALL_PROVIDERS, OpenAiResponsesCompat, ServiceTier,
    mapped_effort,
};
use crate::cost::clamp_thinking_level;
use crate::http::client::HttpClient;
use crate::http::headers::{FetchHeaders, ProviderHeaders};
use crate::identity::{ClientIdentityTarget, OVO_PRODUCT, OVO_VERSION, get_identity_headers};
use crate::options::{
    CacheRetention, SimpleStreamOptions, StreamOptions, Transport, build_base_options,
};
use crate::transcript::{TranscriptContext, get_declared_tools, resolve_transcript};
use crate::types::model::{Model, ModelThinkingLevel, ThinkingLevelMapValue};
use crate::types::tool::ToolChoice;

mod sessions;
mod stream;
mod websocket;

pub use sessions::OpenAiCodexWebSocketDebugStats;

const INVALID_TOKEN: &str = "Failed to extract accountId from token";
const ABORTED: &str = "Request was aborted";

/// Node's `setTimeout` coerces non-numbers and delays outside the signed
/// 32-bit timer range to 1 ms. Callers handle disabled timers separately.
fn node_timeout(delay_ms: f64) -> Duration {
    if (1.0..=f64::from(i32::MAX)).contains(&delay_ms) {
        Duration::from_secs_f64(delay_ms / 1000.0)
    } else {
        Duration::from_millis(1)
    }
}

/// Race a callback wait with cancellation. The future arm is biased first so
/// a hook that completes in the same poll as it cancels the signal still
/// observes pi's completion ordering; an already-aborted signal also lets an
/// immediately-ready hook complete, matching pi's pre-abort `onPayload`.
async fn cancellable<T>(
    future: impl Future<Output = T>,
    signal: &tokio_util::sync::CancellationToken,
) -> Result<T, String> {
    tokio::select! {
        biased;
        output = future => Ok(output),
        () = signal.cancelled() => Err(String::from(ABORTED)),
    }
}

/// Codex reasoning summary mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum CodexReasoningSummary {
    /// Let the provider choose.
    Auto,
    /// Request a concise summary.
    Concise,
    /// Request a detailed summary.
    Detailed,
    /// Disable summaries.
    Off,
    /// Enable summaries.
    On,
}

impl CodexReasoningSummary {
    /// The wire value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Concise => "concise",
            Self::Detailed => "detailed",
            Self::Off => "off",
            Self::On => "on",
        }
    }
}

/// Verbosity of the generated text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum CodexTextVerbosity {
    /// Keep the answer brief.
    Low,
    /// Use moderate detail.
    Medium,
    /// Provide a detailed answer.
    High,
}

impl CodexTextVerbosity {
    /// The wire value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// Tool selection for a Codex request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum CodexToolChoice {
    /// Let the model choose whether to call tools.
    Auto,
    /// Disable tool calls.
    None,
    /// Require a tool call.
    Required,
}

impl CodexToolChoice {
    /// The wire value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::None => "none",
            Self::Required => "required",
        }
    }
}

/// Codex Responses stream options.
#[derive(Clone, Default, Debug)]
#[non_exhaustive]
pub struct OpenAiCodexResponsesOptions {
    /// Shared options, including the resolved OAuth access token.
    pub base: StreamOptions,
    /// Explicit effort. Off maps to the provider's `none` level.
    pub reasoning_effort: Option<ModelThinkingLevel>,
    /// Summary mode for an explicit effort. Defaults to auto.
    pub reasoning_summary: Option<CodexReasoningSummary>,
    /// Requested processing tier.
    pub service_tier: Option<ServiceTier>,
    /// Text verbosity. Defaults to low.
    pub text_verbosity: Option<CodexTextVerbosity>,
    /// Tool selection. Defaults to auto.
    pub tool_choice: Option<CodexToolChoice>,
}

impl OpenAiCodexResponsesOptions {
    /// Derive pi's simple options, including the explicit off effort for reasoning models.
    #[must_use]
    pub fn from_simple(
        model: &Model,
        context: &TranscriptContext,
        options: &SimpleStreamOptions,
    ) -> Self {
        let effort = options.reasoning.map_or(ModelThinkingLevel::Off, |level| {
            clamp_thinking_level(model, level.into())
        });
        Self {
            base: build_base_options(model, context, Some(options), None),
            reasoning_effort: (model.reasoning || effort != ModelThinkingLevel::Off)
                .then_some(effort),
            tool_choice: options.tool_choice.map(|choice| match choice {
                ToolChoice::Auto => CodexToolChoice::Auto,
                ToolChoice::None => CodexToolChoice::None,
            }),
            ..Self::default()
        }
    }
}

/// Owned Codex request, with uncompressed JSON and replay metadata.
pub struct CodexRequest {
    /// Normalized Responses endpoint.
    pub url: String,
    /// Includes the bearer token and account routing header. Keep private.
    pub headers: ProviderHeaders,
    /// Exact JSON bytes after the payload hook.
    pub body: Vec<u8>,
    websocket: Option<WebsocketRequest>,
    /// Input property by custom grammar tool name.
    pub grammar_tool_input_properties: BTreeMap<String, String>,
    /// Current mapped effort for the reply, independent of the initial request effort.
    pub provider_thinking_level: Option<String>,
}

struct WebsocketRequest {
    headers: ProviderHeaders,
    body: Value,
    account: String,
}

impl std::fmt::Debug for CodexRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodexRequest")
            .field("body_bytes", &self.body.len())
            .finish_non_exhaustive()
    }
}

/// Codex Responses adapter over the shared client.
#[derive(Clone, Debug)]
pub struct OpenAiCodexResponsesApi {
    http: Arc<HttpClient>,
    sessions: sessions::Sessions,
}

impl OpenAiCodexResponsesApi {
    /// Construct the adapter without opening a connection.
    #[must_use]
    pub fn new(http: Arc<HttpClient>) -> Self {
        Self {
            http,
            sessions: sessions::Sessions::default(),
        }
    }

    /// Prepare the selected transports from one resolved credential snapshot, without I/O.
    ///
    /// Only the unsigned account routing claim is decoded locally; this is
    /// not token signature verification. Pass the credential resolved for the
    /// provider as `options.base.api_key`.
    ///
    /// # Errors
    /// Returns a setup error for missing credentials, invalid routing claims,
    /// conversion failures or an invalid HTTP envelope.
    pub async fn prepare(
        &self,
        model: &Model,
        context: &TranscriptContext,
        options: &OpenAiCodexResponsesOptions,
    ) -> Result<CodexRequest, String> {
        let base = &options.base;
        let token = base
            .api_key
            .as_ref()
            .map(ExposeSecret::expose_secret)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("No API key for provider: {}", model.provider.as_str()))?;
        let account = account_id(token).ok_or(INVALID_TOKEN)?;
        let url = codex_url(&model.base_url)?;
        let compat = OpenAiResponsesCompat::with_strict_default(model, true);
        let transcript =
            resolve_transcript(context, Some(compat.supports_mid_convo_system_messages));
        let grammar_tool_input_properties = create_grammar_tool_input_properties(
            &get_declared_tools(transcript.messages()),
            compat.supports_openai_grammar_tools,
        )
        .map_err(|e| e.to_string())?;
        let session = clamp_openai_prompt_cache_key(
            base.session_id
                .as_deref()
                .filter(|_| base.cache_retention != Some(CacheRetention::None)),
        );
        let headers = request_headers(model, base, token, &account, session.as_deref())?;
        let effort = resolve_effort(model, options.reasoning_effort);
        let current = configuration_update_effort(model, options.reasoning_effort);
        let prompt = prepare_responses_prompt(
            model,
            &transcript,
            &OPENAI_TOOL_CALL_PROVIDERS,
            &conversion(&compat, &grammar_tool_input_properties, current),
        )?;
        let mut body = request_body(
            model,
            options,
            prompt,
            session.as_deref(),
            effort,
            compat.supports_max_output_tokens,
        );
        if let Some(hook) = &base.on_payload {
            let next = if let Some(signal) = &base.signal {
                cancellable(hook(&body, model), signal).await?
            } else {
                hook(&body, model).await
            };
            if let Some(next) = next {
                body = next;
            }
        }
        let bytes = crate::json::to_vec(&body).map_err(|e| e.to_string())?;
        let websocket = if base.transport == Some(Transport::Sse) {
            None
        } else {
            Some(WebsocketRequest {
                headers: websocket_headers(headers.clone(), session),
                body,
                account,
            })
        };
        Ok(CodexRequest {
            url,
            headers,
            body: bytes,
            websocket,
            grammar_tool_input_properties,
            provider_thinking_level: current.map(str::to_owned),
        })
    }
}

fn conversion<'a>(
    compat: &OpenAiResponsesCompat,
    grammar: &'a BTreeMap<String, String>,
    effort: Option<&'a str>,
) -> ConvertOptions<'a> {
    ConvertOptions {
        grammar_tool_input_properties: grammar,
        supports_mid_convo_system_messages: compat.supports_mid_convo_system_messages,
        supports_additional_tools: compat.supports_additional_tools,
        supports_tool_search: compat.supports_tool_search,
        tool_options: ToolOptions {
            supports_strict_mode: compat.supports_strict_mode,
            default_strict: None,
            supports_openai_grammar_tools: compat.supports_openai_grammar_tools,
        },
        effort_updates: effort.map(|current| EffortUpdates {
            current,
            fixed_baseline: None,
        }),
    }
}

/// Effort reported as `providerThinkingLevel` for the reply, independent of
/// the initial request effort.
fn configuration_update_effort(model: &Model, level: Option<ModelThinkingLevel>) -> Option<&str> {
    let compat = OpenAiResponsesCompat::with_strict_default(model, true);
    resolve_effort(model, level).filter(|_| compat.supports_mid_convo_effort && level.is_some())
}

fn resolve_effort(model: &Model, level: Option<ModelThinkingLevel>) -> Option<&str> {
    if let Some(active) = level.and_then(ModelThinkingLevel::thinking) {
        return Some(mapped_effort(model, active.as_str()));
    }
    if level.is_none() && !model.reasoning {
        return None;
    }
    match model
        .thinking_level_map
        .as_ref()
        .and_then(|map| map.value_for("off"))
    {
        Some(ThinkingLevelMapValue::Unsupported) => None,
        Some(ThinkingLevelMapValue::Value(value)) => Some(value),
        None => Some("none"),
    }
}

fn request_body(
    model: &Model,
    options: &OpenAiCodexResponsesOptions,
    prompt: PreparedResponsesPrompt,
    session: Option<&str>,
    effort: Option<&str>,
    supports_max: bool,
) -> Value {
    let base = &options.base;
    let mut body = Map::new();
    body.insert("model".into(), Value::from(model.id.clone()));
    body.insert("store".into(), Value::Bool(false));
    body.insert("stream".into(), Value::Bool(true));
    body.insert("input".into(), Value::Array(prompt.input));
    body.insert(
        "text".into(),
        json!({ "verbosity": options.text_verbosity.unwrap_or(CodexTextVerbosity::Low).as_str() }),
    );
    body.insert("include".into(), json!(["reasoning.encrypted_content"]));
    if let Some(id) = session {
        body.insert("prompt_cache_key".into(), Value::from(id));
    }
    body.insert(
        "tool_choice".into(),
        Value::from(
            options
                .tool_choice
                .unwrap_or(CodexToolChoice::Auto)
                .as_str(),
        ),
    );
    body.insert("parallel_tool_calls".into(), Value::Bool(true));
    if let Some(max) = base.max_tokens.filter(|n| supports_max && *n != 0) {
        body.insert(
            "max_output_tokens".into(),
            Value::from(max.max(MIN_OUTPUT_TOKENS)),
        );
    }
    if let Some(temperature) = base.temperature {
        body.insert("temperature".into(), Value::from(temperature));
    }
    if let Some(tier) = options.service_tier {
        body.insert("service_tier".into(), Value::from(tier.as_str()));
    }
    if !prompt.request_tools.is_empty() {
        body.insert("tools".into(), Value::Array(prompt.request_tools));
    }
    if let Some(sent) = prompt.effort_baseline.as_deref().or(effort) {
        let reasoning = if options.reasoning_effort.is_some() {
            json!({ "effort": sent, "summary": options.reasoning_summary.unwrap_or(CodexReasoningSummary::Auto).as_str() })
        } else {
            json!({ "effort": sent })
        };
        body.insert("reasoning".into(), reasoning);
    }
    Value::Object(body)
}

// Decode only the routing claim. This is not authentication or signature verification.
fn account_id(token: &str) -> Option<String> {
    const ATOB: GeneralPurpose = GeneralPurpose::new(
        &alphabet::STANDARD,
        GeneralPurposeConfig::new()
            .with_decode_padding_mode(DecodePaddingMode::Indifferent)
            .with_decode_allow_trailing_bits(true),
    );
    let mut parts = token.split('.');
    let payload = parts.nth(1)?;
    parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    // atob allows omitted padding but rejects partial padding. Each decoded
    // byte becomes one character in the string passed to JSON.parse.
    let payload: String = payload
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    if payload.ends_with('=') && !payload.len().is_multiple_of(4) {
        return None;
    }
    let decoded: String = ATOB
        .decode(payload)
        .ok()?
        .into_iter()
        .map(char::from)
        .collect();
    let claims: Value = serde_json::from_str(&decoded).ok()?;
    let id = claims
        .get("https://api.openai.com/auth")?
        .get("chatgpt_account_id")?
        .as_str()?;
    (!id.trim().is_empty()).then(|| id.to_owned())
}

fn codex_url(base: &str) -> Result<String, String> {
    let base = if base.trim().is_empty() {
        "https://chatgpt.com/backend-api"
    } else {
        base.trim_end_matches('/')
    };
    let parsed = url::Url::parse(base).map_err(|_| "Invalid Codex URL")?;
    if !matches!(parsed.scheme(), "http" | "https")
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return Err("Invalid Codex URL".into());
    }
    Ok(if base.ends_with("/codex/responses") {
        base.to_owned()
    } else if base.ends_with("/codex") {
        format!("{base}/responses")
    } else {
        format!("{base}/codex/responses")
    })
}

fn websocket_headers(mut headers: ProviderHeaders, session: Option<String>) -> ProviderHeaders {
    for name in ["accept", "content-type", "content-encoding"] {
        headers.shift_remove(name);
    }
    headers.insert(
        "openai-beta".into(),
        Value::from(websocket::OPENAI_BETA_RESPONSES_WEBSOCKETS),
    );
    // A cache session was already normalized and installed by request_headers.
    if session.is_none_or(|id| id.is_empty()) {
        let id = uuid::Uuid::now_v7().to_string();
        for name in ["session-id", "x-client-request-id"] {
            headers.insert(String::from(name), Value::from(id.clone()));
        }
    }
    headers
}

fn request_headers(
    model: &Model,
    base: &StreamOptions,
    token: &str,
    account: &str,
    session: Option<&str>,
) -> Result<ProviderHeaders, String> {
    let target = ClientIdentityTarget {
        provider: model.provider.as_str().to_owned(),
        base_url: model.base_url.clone(),
    };
    let mut headers = FetchHeaders::default();
    headers.set("originator", OVO_PRODUCT)?;
    for (key, value) in
        get_identity_headers(&target, base.identity.as_ref(), OVO_PRODUCT, OVO_VERSION)
    {
        headers
            .set(&key, &value)
            .map_err(|_| "Invalid Codex identity header")?;
    }
    for source in [model.headers.as_ref(), base.headers.as_ref()] {
        headers.apply(source).map_err(|_| "Invalid Codex header")?;
    }
    headers
        .set("authorization", &format!("Bearer {token}"))
        .map_err(|_| INVALID_TOKEN)?;
    headers
        .set("chatgpt-account-id", account)
        .map_err(|_| INVALID_TOKEN)?;
    headers.set("openai-beta", "responses=experimental")?;
    headers.set("accept", "text/event-stream")?;
    headers.set("content-type", "application/json")?;
    if let Some(id) = session.filter(|s| !s.is_empty()) {
        for name in ["session-id", "x-client-request-id"] {
            headers
                .set(name, id)
                .map_err(|_| "Invalid Codex session ID")?;
        }
    }
    Ok(headers.into_record())
}
