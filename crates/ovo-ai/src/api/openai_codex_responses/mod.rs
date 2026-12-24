//! Offline request preparation for the Codex Responses SSE endpoint.

use std::collections::BTreeMap;
use std::sync::Arc;

use base64::{
    Engine, alphabet,
    engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig},
};
use reqwest::header::{HeaderName, HeaderValue};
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
use crate::http::headers::{ProviderHeaders, provider_headers_to_record, trim_http_whitespace};
use crate::identity::{ClientIdentityTarget, OVO_PRODUCT, OVO_VERSION, get_identity_headers};
use crate::options::{CacheRetention, SimpleStreamOptions, StreamOptions, build_base_options};
use crate::transcript::{TranscriptContext, get_declared_tools, resolve_transcript};
use crate::types::model::{Model, ModelThinkingLevel, ThinkingLevelMapValue};
use crate::types::tool::ToolChoice;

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

/// Owned Codex SSE request, with uncompressed JSON and replay metadata.
pub struct CodexRequest {
    /// Normalized Responses endpoint.
    pub url: String,
    /// Includes the bearer token and account routing header. Keep private.
    pub headers: ProviderHeaders,
    /// Exact JSON bytes after the payload hook.
    pub body: Vec<u8>,
    /// Input property by custom grammar tool name.
    pub grammar_tool_input_properties: BTreeMap<String, String>,
    /// Current mapped effort for the reply, independent of the initial request effort.
    pub provider_thinking_level: Option<String>,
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
    _http: Arc<HttpClient>,
}

impl OpenAiCodexResponsesApi {
    /// Construct the adapter without opening a connection.
    #[must_use]
    pub const fn new(http: Arc<HttpClient>) -> Self {
        Self { _http: http }
    }

    /// Prepare an SSE request from one resolved credential snapshot, without I/O.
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
        let account = account_id(token).ok_or("Failed to extract accountId from token")?;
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
        let effort = resolve_effort(model, options.reasoning_effort);
        let current = effort
            .filter(|_| compat.supports_mid_convo_effort && options.reasoning_effort.is_some());
        let prompt = prepare_responses_prompt(
            model,
            &transcript,
            &OPENAI_TOOL_CALL_PROVIDERS,
            &ConvertOptions {
                grammar_tool_input_properties: &grammar_tool_input_properties,
                supports_mid_convo_system_messages: compat.supports_mid_convo_system_messages,
                supports_additional_tools: compat.supports_additional_tools,
                supports_tool_search: compat.supports_tool_search,
                tool_options: ToolOptions {
                    supports_strict_mode: compat.supports_strict_mode,
                    default_strict: None,
                    supports_openai_grammar_tools: compat.supports_openai_grammar_tools,
                },
                effort_updates: current.map(|current| EffortUpdates {
                    current,
                    fixed_baseline: None,
                }),
            },
        )?;
        let mut body = request_body(
            model,
            options,
            prompt,
            session.as_deref(),
            effort,
            compat.supports_max_output_tokens,
        );
        if let Some(hook) = &base.on_payload
            && let Some(next) = hook(&body, model).await
        {
            body = next;
        }
        Ok(CodexRequest {
            url,
            headers: request_headers(model, base, token, account, session.as_deref())?,
            body: crate::json::to_vec(&body).map_err(|e| e.to_string())?,
            grammar_tool_input_properties,
            provider_thinking_level: current.map(str::to_owned),
        })
    }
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
    if parts.next().is_some() || HeaderValue::from_str(token).is_err() {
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
    (!id.trim().is_empty() && HeaderValue::from_str(id).is_ok()).then(|| id.to_owned())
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

fn request_headers(
    model: &Model,
    base: &StreamOptions,
    token: &str,
    account: String,
    session: Option<&str>,
) -> Result<ProviderHeaders, String> {
    let target = ClientIdentityTarget {
        provider: model.provider.as_str().to_owned(),
        base_url: model.base_url.clone(),
    };
    let mut defaults = Map::new();
    defaults.insert("originator".into(), Value::from(OVO_PRODUCT));
    for (key, value) in
        get_identity_headers(&target, base.identity.as_ref(), OVO_PRODUCT, OVO_VERSION)
    {
        defaults.insert(key, Value::from(value));
    }
    let merged = provider_headers_to_record(&[
        Some(&defaults),
        model.headers.as_ref(),
        base.headers.as_ref(),
    ])
    .unwrap_or_default();
    let mut headers = Map::new();
    for (key, value) in merged {
        let name =
            HeaderName::from_bytes(key.as_bytes()).map_err(|_| "Invalid Codex header name")?;
        let value = trim_http_whitespace(value.as_str().ok_or("Invalid Codex header value")?);
        HeaderValue::from_str(value).map_err(|_| "Invalid Codex header value")?;
        headers.insert(name.as_str().into(), Value::from(value));
    }
    headers.insert(
        "authorization".into(),
        Value::from(format!("Bearer {token}")),
    );
    headers.insert("chatgpt-account-id".into(), Value::from(account));
    headers.insert("openai-beta".into(), Value::from("responses=experimental"));
    headers.insert("accept".into(), Value::from("text/event-stream"));
    headers.insert("content-type".into(), Value::from("application/json"));
    if let Some(id) = session.filter(|s| !s.is_empty()) {
        HeaderValue::from_str(id).map_err(|_| "Invalid Codex session ID")?;
        headers.insert("session-id".into(), Value::from(id));
        headers.insert("x-client-request-id".into(), Value::from(id));
    }
    Ok(headers)
}
