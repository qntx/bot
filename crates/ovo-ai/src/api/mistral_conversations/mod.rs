//! `mistral-conversations` — Mistral Chat Completions requests and streaming.
//!
//! This module prepares the request exactly as upstream `stream` and
//! `streamSimple` do before `fetch`: transcript resolution and conversion,
//! the pre-hook camelCase payload, `onPayload`, URL and headers, then the
//! ordered snake_case wire renames and `JSON.stringify` bytes.

mod convert;
mod stream;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use serde_json::{Map, Value};

use crate::cost::clamp_thinking_level;
use crate::hash::short_hash;
use crate::http::client::HttpClient;
use crate::http::headers::{ProviderHeaders, trim_http_whitespace};
use crate::identity::{ClientIdentityTarget, OVO_PRODUCT, OVO_VERSION, get_identity_headers};
use crate::json::is_truthy;
use crate::options::{SimpleStreamOptions, StreamOptions, build_base_options};
use crate::transcript::{TranscriptContext, resolve_transcript};
use crate::transform::transform_messages;
use crate::types::model::{Model, ModelThinkingLevel, ThinkingLevelMap, ThinkingLevelMapValue};
use crate::types::tool::ToolChoice;

/// Mistral's maximum tool-call identifier length.
const MISTRAL_TOOL_CALL_ID_LENGTH: usize = 9;

/// Mistral `promptMode`. Upstream currently defines only `"reasoning"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MistralPromptMode {
    /// Put the model in reasoning mode.
    Reasoning,
}

/// Mistral `reasoningEffort` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MistralReasoningEffort {
    /// No reasoning effort.
    None,
    /// Low reasoning effort.
    Low,
    /// Medium reasoning effort.
    Medium,
    /// High reasoning effort.
    High,
    /// Maximum reasoning effort.
    Max,
}

impl MistralReasoningEffort {
    /// The wire value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Max => "max",
        }
    }

    fn from_mapped(value: &str) -> Result<Self, String> {
        match value {
            "none" => Ok(Self::None),
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "max" => Ok(Self::Max),
            _ => Err(format!(
                "Unsupported Mistral reasoning effort mapping: {value}"
            )),
        }
    }
}

/// `MistralOptions`: `StreamOptions` plus Mistral request controls.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct MistralOptions {
    /// Shared stream options.
    pub base: StreamOptions,
    /// `auto`/`none`/`any`/`required`, or a named function object.
    pub tool_choice: Option<Value>,
    /// Mistral prompt mode; only reasoning is defined upstream.
    pub prompt_mode: Option<MistralPromptMode>,
    /// Mistral reasoning effort.
    pub reasoning_effort: Option<MistralReasoningEffort>,
}

impl MistralOptions {
    /// `streamSimple`'s Mistral option derivation.
    ///
    /// Uses `buildBaseOptions` plus `clampThinkingLevel`. A model with a
    /// thinking-level map sends the mapped effort; a missing or null active
    /// mapping defaults to `high`, while `off` sends `map.off` only when it
    /// is a string. A reasoning model without a map sends reasoning prompt
    /// mode only for active reasoning.
    ///
    /// # Errors
    /// Returns an error when a Mistral model maps a level to a value outside
    /// the provider's closed effort union.
    pub fn from_simple(
        model: &Model,
        context: &TranscriptContext,
        options: &SimpleStreamOptions,
    ) -> Result<Self, String> {
        let api_key = options
            .base
            .api_key
            .as_ref()
            .map(secrecy::ExposeSecret::expose_secret);
        let base = build_base_options(model, context, Some(options), api_key);
        let reasoning = options
            .reasoning
            .map(|level| clamp_thinking_level(model, level.into()))
            .and_then(ModelThinkingLevel::thinking);
        let effort_map = if model.reasoning {
            model.thinking_level_map.as_ref()
        } else {
            None
        };
        let reasoning_effort = match effort_map {
            Some(map) => mapped_effort(map, reasoning)?,
            None => None,
        };
        let prompt_mode = if model.reasoning && effort_map.is_none() && reasoning.is_some() {
            Some(MistralPromptMode::Reasoning)
        } else {
            None
        };
        let tool_choice = options.tool_choice.map(|choice| match choice {
            ToolChoice::Auto => Value::from("auto"),
            ToolChoice::None => Value::from("none"),
        });
        Ok(Self {
            base,
            tool_choice,
            prompt_mode,
            reasoning_effort,
        })
    }
}

fn mapped_effort(
    map: &ThinkingLevelMap,
    reasoning: Option<crate::types::model::ThinkingLevel>,
) -> Result<Option<MistralReasoningEffort>, String> {
    let mapped = if let Some(level) = reasoning {
        match map.value_for(level.as_str()) {
            Some(ThinkingLevelMapValue::Value(value)) => value.as_str(),
            Some(ThinkingLevelMapValue::Unsupported) | None => "high",
        }
    } else {
        match map.value_for("off") {
            Some(ThinkingLevelMapValue::Value(value)) => value.as_str(),
            Some(ThinkingLevelMapValue::Unsupported) | None => return Ok(None),
        }
    };
    MistralReasoningEffort::from_mapped(mapped).map(Some)
}

/// A prepared Mistral request. Secrets are not exposed by `Debug`.
#[derive(Clone, PartialEq, Eq)]
pub struct MistralRequest {
    /// Resolved chat-completions endpoint.
    pub url: String,
    /// Headers after model and request overlays. Values may be sensitive.
    pub headers: Map<String, Value>,
    /// Exact `JSON.stringify` bytes of the post-hook wire payload.
    pub body: Vec<u8>,
}

impl MistralRequest {
    /// The fixed HTTP method of every chat-completions request.
    pub const METHOD: &'static str = "POST";
}

impl std::fmt::Debug for MistralRequest {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MistralRequest")
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("body_len", &self.body.len())
            .finish_non_exhaustive()
    }
}

/// Native Mistral chat streaming and request preparation.
#[derive(Clone)]
pub struct MistralConversationsApi {
    http: Arc<HttpClient>,
}

impl std::fmt::Debug for MistralConversationsApi {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MistralConversationsApi")
            .field("http", &self.http)
            .finish()
    }
}

impl MistralConversationsApi {
    /// Create the API over a shared HTTP client.
    #[must_use]
    pub const fn new(http: Arc<HttpClient>) -> Self {
        Self { http }
    }

    /// Prepare the single Mistral chat-completions request.
    ///
    /// The returned pieces are owned so callers can inspect or send them
    /// without borrowing the model, context or options. `onPayload` is
    /// awaited at most once and sees the pre-wire camelCase object.
    ///
    /// # Errors
    /// Returns upstream's exact request-preparation error text for a missing
    /// API key, malformed base URL, unsupported strict-tool requirement,
    /// invalid hook-produced messages payload, invalid header name, or a header
    /// value outside `ByteString`. Forbidden control bytes in a header value use
    /// redacted text because values can carry credentials.
    pub async fn prepare(
        &self,
        model: &Model,
        context: &TranscriptContext,
        options: &MistralOptions,
    ) -> Result<MistralRequest, String> {
        let api_key = options
            .base
            .api_key
            .as_ref()
            .map(secrecy::ExposeSecret::expose_secret)
            .filter(|key| !key.is_empty())
            .ok_or_else(|| format!("No API key for provider: {}", model.provider.as_str()))?;

        let supports_mid_conversation_system = model
            .compat
            .as_ref()
            .and_then(|compat| compat.get("supportsMidConvoSystemMessages"))
            .is_some_and(is_truthy);
        let resolved = resolve_transcript(context, Some(supports_mid_conversation_system));
        let normalizer = MistralToolCallIdNormalizer::default();
        let transformed = transform_messages(
            resolved.messages(),
            model,
            Some(&|id, _, _| normalizer.normalize(id)),
        );
        let mut payload = Value::Object(convert::build_chat_payload(
            model,
            &resolved,
            &transformed,
            options,
        )?);
        if let Some(on_payload) = &options.base.on_payload
            && let Some(next) = on_payload(&payload, model).await
        {
            payload = next;
        }

        let url = chat_completions_url(&model.base_url)?;
        let headers = build_mistral_headers(model, options, api_key)?;
        let wire = convert::to_mistral_wire_payload(&payload)?;
        let body = crate::json::to_vec(&wire).map_err(|error| error.to_string())?;
        Ok(MistralRequest { url, headers, body })
    }
}

fn chat_completions_url(base_url: &str) -> Result<String, String> {
    let mut base = url::Url::parse(base_url).map_err(|_| "Invalid URL".to_owned())?;
    let path = format!("{}/", base.path().trim_end_matches('/'));
    base.set_path(&path);
    base.join("v1/chat/completions")
        .map(|url| url.to_string())
        .map_err(|_| "Invalid URL".to_owned())
}

fn byte_string_error(value: &str) -> Option<String> {
    for (index, unit) in value.encode_utf16().enumerate() {
        if unit > 0xff {
            return Some(format!(
                "Cannot convert argument to a ByteString because the character at index {index} has a value of {unit} which is greater than 255."
            ));
        }
    }
    None
}

const fn is_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

fn validate_header_name(operation: &str, name: &str) -> Result<(), String> {
    if name.is_empty() || !name.bytes().all(is_token_byte) {
        return Err(format!(
            "Headers.{operation}: \"{name}\" is an invalid header name."
        ));
    }
    Ok(())
}

fn normalized_header_value(operation: &str, value: &str) -> Result<String, String> {
    let normalized = trim_http_whitespace(value);
    if normalized
        .chars()
        .any(|character| matches!(character, '\0' | '\r' | '\n'))
    {
        // Node's TypeError quotes the value. Do not copy that shape here:
        // authorization and custom headers can carry credentials.
        return Err(format!("Headers.{operation}: invalid header value."));
    }
    Ok(normalized.to_owned())
}

fn set_header(headers: &mut Vec<(String, String)>, name: &str, value: &str) -> Result<(), String> {
    // WebIDL converts both arguments to ByteString before the `set` algorithm
    // validates the name or value.
    if let Some(error) = byte_string_error(name) {
        return Err(error);
    }
    if let Some(error) = byte_string_error(value) {
        return Err(error);
    }
    validate_header_name("set", name)?;
    let value = normalized_header_value("set", value)?;
    let normalized = name.to_lowercase();
    if let Some((_, existing)) = headers
        .iter_mut()
        .find(|(existing, _)| *existing == normalized)
    {
        *existing = value;
    } else {
        headers.push((normalized, value));
    }
    Ok(())
}

fn delete_header(headers: &mut Vec<(String, String)>, name: &str) -> Result<(), String> {
    if let Some(error) = byte_string_error(name) {
        return Err(error);
    }
    validate_header_name("delete", name)?;
    let normalized = name.to_lowercase();
    headers.retain(|(existing, _)| *existing != normalized);
    Ok(())
}

fn apply_header_overrides(
    headers: &mut Vec<(String, String)>,
    overrides: Option<&ProviderHeaders>,
) -> Result<(), String> {
    for (name, value) in overrides.into_iter().flatten() {
        if value.is_null() {
            delete_header(headers, name)?;
        } else if let Some(value) = value.as_str() {
            set_header(headers, name, value)?;
        }
    }
    Ok(())
}

fn has_header(headers: Option<&ProviderHeaders>, name: &str) -> bool {
    headers.is_some_and(|headers| headers.keys().any(|key| key.eq_ignore_ascii_case(name)))
}

/// `buildMistralHeaders`. Fetch's `Headers` validates names and values,
/// normalizes names to lowercase, trims edge HTTP whitespace in values,
/// applies case-insensitive overrides, and iterates lexicographically.
fn build_mistral_headers(
    model: &Model,
    options: &MistralOptions,
    api_key: &str,
) -> Result<Map<String, Value>, String> {
    let target = ClientIdentityTarget {
        provider: model.provider.as_str().to_owned(),
        base_url: model.base_url.clone(),
    };
    let mut headers = Vec::new();
    for (name, value) in get_identity_headers(
        &target,
        options.base.identity.as_ref(),
        OVO_PRODUCT,
        OVO_VERSION,
    ) {
        set_header(&mut headers, &name, &value)?;
    }
    set_header(&mut headers, "accept", "text/event-stream")?;
    set_header(&mut headers, "authorization", &format!("Bearer {api_key}"))?;
    set_header(&mut headers, "content-type", "application/json")?;

    let explicit_affinity = has_header(model.headers.as_ref(), "x-affinity")
        || has_header(options.base.headers.as_ref(), "x-affinity");
    apply_header_overrides(&mut headers, model.headers.as_ref())?;
    apply_header_overrides(&mut headers, options.base.headers.as_ref())?;
    if options.base.cache_retention != Some(crate::options::CacheRetention::None)
        && let Some(session_id) = options
            .base
            .session_id
            .as_deref()
            .filter(|session_id| !session_id.is_empty())
        && !explicit_affinity
    {
        set_header(&mut headers, "x-affinity", session_id)?;
    }

    headers.sort_by(|(left, _), (right, _)| left.cmp(right));
    let mut output = Map::new();
    for (name, value) in headers {
        output.insert(name, Value::String(value));
    }
    Ok(output)
}

/// `createMistralToolCallIdNormalizer`: a request-local forward/reverse map.
/// The mutex is never held across an await; normalization is synchronous.
#[derive(Default)]
struct MistralToolCallIdNormalizer {
    maps: Mutex<ToolCallIdMaps>,
}

#[derive(Default)]
struct ToolCallIdMaps {
    forward: HashMap<String, String>,
    reverse: HashMap<String, String>,
}

impl MistralToolCallIdNormalizer {
    fn normalize(&self, id: &str) -> String {
        let mut maps = self
            .maps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = maps.forward.get(id).cloned() {
            drop(maps);
            return existing;
        }
        let mut attempt = 0_u32;
        loop {
            let candidate = derive_tool_call_id(id, attempt);
            let usable = maps
                .reverse
                .get(&candidate)
                .is_none_or(|owner| owner.is_empty() || owner == id);
            if usable {
                maps.forward.insert(id.to_owned(), candidate.clone());
                maps.reverse.insert(candidate.clone(), id.to_owned());
                drop(maps);
                return candidate;
            }
            attempt += 1;
        }
    }
}

fn ascii_alphanumerics(text: &str) -> String {
    text.chars().filter(char::is_ascii_alphanumeric).collect()
}

fn derive_tool_call_id(id: &str, attempt: u32) -> String {
    let normalized = ascii_alphanumerics(id);
    if attempt == 0 && normalized.len() == MISTRAL_TOOL_CALL_ID_LENGTH {
        return normalized;
    }
    let base = if normalized.is_empty() {
        id.to_owned()
    } else {
        normalized
    };
    let seed = if attempt == 0 {
        base
    } else {
        format!("{base}:{attempt}")
    };
    short_hash(&seed)
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(MISTRAL_TOOL_CALL_ID_LENGTH)
        .collect()
}
