//! The `bedrock-converse-stream` request-preparation adapter.
//!
//! This module prepares the exact `ConverseStream` path and body bytes.
//! Transport, signing and provider registration are separate surfaces.

mod convert;

use serde_json::{Map, Value, json};

use crate::api::constrained_sampling::{StrictSamplingRequired, UnsupportedStrictSchema};
use crate::auth::env::{Env, env_value};
use crate::options::{CacheRetention, SimpleStreamOptions, StreamOptions};
use crate::simple_options::{
    ThinkingBudgets, adjust_max_tokens_for_thinking, clamp_max_tokens_to_context,
};
use crate::transcript::TranscriptContext;
use crate::types::model::{Model, ThinkingLevel, ThinkingLevelMapValue};

/// The api identifier this adapter serves.
pub const API: &str = "bedrock-converse-stream";

/// A malformed hook-visible command payload. The path names schema members;
/// metadata keys are deliberately not included because they can identify
/// accounts, teams or workloads.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("Malformed Bedrock payload at {path}: expected {expected}")]
pub struct MalformedBedrockPayload {
    path: String,
    expected: String,
}

impl MalformedBedrockPayload {
    pub(crate) fn new(path: impl Into<String>, expected: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            expected: expected.into(),
        }
    }
}

/// Why Bedrock request preparation failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum BedrockPrepareError {
    /// pi rejected an image MIME type before building the command.
    #[error("Unknown image type: {0}")]
    UnsupportedImage(String),
    /// Image or redacted-reasoning base64 data is invalid.
    #[error("Invalid base64 data")]
    InvalidBase64,
    /// A tool requires strict constrained sampling that cannot be provided.
    #[error(transparent)]
    StrictSamplingRequired(#[from] StrictSamplingRequired),
    /// A strict tool schema uses an unsupported construct.
    #[error(transparent)]
    UnsupportedStrictSchema(#[from] UnsupportedStrictSchema),
    /// The payload hook returned a value outside the command schema.
    #[error(transparent)]
    MalformedPayload(#[from] MalformedBedrockPayload),
    /// The serialized command has no nonempty string HTTP `modelId` label.
    #[error("No value provided for input HTTP label: modelId.")]
    MissingModelId,
    /// Aggregate decoded blob data exceeds the local request budget.
    #[error("Bedrock payload contains more than 15,000,000 blob bytes")]
    BlobLimitExceeded,
    /// ECMAScript-byte serialization failed.
    #[error(transparent)]
    Json(#[from] crate::json::JsonError),
}

/// Claude thinking display control (`BedrockThinkingDisplay`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BedrockThinkingDisplay {
    /// Thinking text is summarized.
    Summarized,
    /// Thinking text is omitted while signatures continue to round-trip.
    Omitted,
}

impl BedrockThinkingDisplay {
    /// The wire value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Summarized => "summarized",
            Self::Omitted => "omitted",
        }
    }
}

/// Insertion-ordered request-metadata pairs.
///
/// JavaScript object assignment keeps a repeated key in its first position and
/// replaces its value; [`RequestMetadata::insert`] does the same. Keys and
/// values are strings at the type level; pi's size, count and prefix limits
/// are checked when the request is prepared.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct RequestMetadata {
    pairs: indexmap::IndexMap<String, String>,
}

impl std::fmt::Debug for RequestMetadata {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestMetadata")
            .field("pairs", &self.pairs.len())
            .finish_non_exhaustive()
    }
}

impl RequestMetadata {
    /// An empty metadata map.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pairs: indexmap::IndexMap::new(),
        }
    }

    /// Number of pairs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// Whether the map is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Pairs in JavaScript object insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.pairs
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_str()))
    }

    /// Insert or replace a pair. A repeated key keeps its first position.
    pub fn insert(&mut self, key: impl Into<String>, value: impl Into<String>) -> Option<String> {
        let key = key.into();
        let value = value.into();
        self.pairs.insert(key, value)
    }
}

impl FromIterator<(String, String)> for RequestMetadata {
    fn from_iter<T: IntoIterator<Item = (String, String)>>(iter: T) -> Self {
        let mut metadata = Self::new();
        for (key, value) in iter {
            metadata.insert(key, value);
        }
        metadata
    }
}

/// `BedrockOptions` — base stream options plus Bedrock-specific request fields.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct BedrockOptions {
    /// The underlying `StreamOptions`.
    pub base: StreamOptions,
    /// Optional AWS region override.
    pub region: Option<String>,
    /// Optional AWS profile override.
    pub profile: Option<String>,
    /// Bedrock bearer-token credential; `Debug` redacts it.
    pub bearer_token: Option<secrecy::SecretString>,
    /// `toolChoice`: `"auto"`, `"any"`, `"none"` or `{"type":"tool","name":...}`.
    pub tool_choice: Option<Value>,
    /// Requested pi thinking level.
    pub reasoning: Option<ThinkingLevel>,
    /// Custom token budgets for budget-based Claude thinking.
    pub thinking_budgets: Option<ThinkingBudgets>,
    /// Claude interleaved-thinking switch; absent means upstream's `true`.
    pub interleaved_thinking: Option<bool>,
    /// Claude thinking display control.
    pub thinking_display: Option<BedrockThinkingDisplay>,
    /// Cost-allocation request metadata. pi's documented caller contract is
    /// at most 50 pairs, keys of at most 64 characters without an `aws:`
    /// prefix, and values of at most 256 characters.
    pub request_metadata: Option<RequestMetadata>,
}

impl std::fmt::Debug for BedrockOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BedrockOptions")
            .field("base", &self.base)
            .field("region", &self.region.as_ref().map(|_| "<set>"))
            .field("profile", &self.profile.as_ref().map(|_| "<set>"))
            .field(
                "bearer_token",
                &self.bearer_token.as_ref().map(|_| "<redacted>"),
            )
            .field("tool_choice", &self.tool_choice)
            .field("reasoning", &self.reasoning)
            .field("thinking_budgets", &self.thinking_budgets)
            .field("interleaved_thinking", &self.interleaved_thinking)
            .field("thinking_display", &self.thinking_display)
            .field(
                "request_metadata",
                &self.request_metadata.as_ref().map(RequestMetadata::len),
            )
            .finish()
    }
}

impl BedrockOptions {
    /// `streamSimple`'s option resolution.
    ///
    /// Budget-based Claude thinking shares one output ceiling: the thinking
    /// budget is capped so 1024 answer tokens remain.
    #[must_use]
    pub fn from_simple(
        model: &Model,
        context: &TranscriptContext,
        options: &SimpleStreamOptions,
    ) -> Self {
        let mut base = crate::options::build_base_options(model, context, Some(options), None);
        let tool_choice = options.tool_choice.as_ref().map(|choice| match choice {
            crate::types::tool::ToolChoice::Auto => Value::from("auto"),
            crate::types::tool::ToolChoice::None => Value::from("none"),
        });
        let Some(reasoning) = options.reasoning else {
            return Self {
                base,
                tool_choice,
                ..Self::default()
            };
        };
        if !is_anthropic_claude_model(model)
            || supports_adaptive_thinking(&model.id, Some(model.name.as_str()))
        {
            return Self {
                base,
                tool_choice,
                reasoning: Some(reasoning),
                thinking_budgets: options.thinking_budgets,
                ..Self::default()
            };
        }
        let adjusted = adjust_max_tokens_for_thinking(
            base.max_tokens,
            model.max_tokens,
            reasoning,
            options.thinking_budgets.as_ref(),
        );
        let max_tokens = clamp_max_tokens_to_context(model, context, adjusted.max_tokens);
        base.max_tokens = Some(max_tokens);
        let mut budgets = options.thinking_budgets.unwrap_or_default();
        let level =
            crate::simple_options::clamp_reasoning(Some(reasoning)).unwrap_or(ThinkingLevel::High);
        let budget = adjusted
            .thinking_budget
            .min(max_tokens.saturating_sub(crate::simple_options::MIN_ANSWER_TOKENS));
        match level {
            ThinkingLevel::Minimal => budgets.minimal = Some(budget),
            ThinkingLevel::Low => budgets.low = Some(budget),
            ThinkingLevel::Medium => budgets.medium = Some(budget),
            ThinkingLevel::High | ThinkingLevel::Xhigh | ThinkingLevel::Max => {
                budgets.high = Some(budget);
            }
        }
        Self {
            base,
            tool_choice,
            reasoning: Some(reasoning),
            thinking_budgets: Some(budgets),
            ..Self::default()
        }
    }
}

/// One prepared `ConverseStream` command, without endpoint or authentication.
#[derive(Clone, PartialEq, Eq)]
pub struct BedrockPayload {
    /// `/model/{encoded modelId}/converse-stream`.
    pub path: String,
    /// The exact wire body bytes.
    pub body: Vec<u8>,
    /// Whether any strict-mode-preferred tool was sent as strict.
    pub has_preferred_strict_tools: bool,
}

impl std::fmt::Debug for BedrockPayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BedrockPayload")
            .field("body", &format_args!("{} bytes", self.body.len()))
            .field(
                "has_preferred_strict_tools",
                &self.has_preferred_strict_tools,
            )
            .finish_non_exhaustive()
    }
}

/// Prepare the command payload through pi's single request-construction path.
///
/// When a payload hook is configured, it sees the pre-serialization command
/// input with blob values represented as indexed JSON objects. A replacement
/// is then converted with the pinned SDK's schema ordering. Without a hook,
/// generated blobs remain compact base64 internally.
///
/// # Errors
/// Upstream's unsupported-image, strict-tool, malformed-hook-payload and JSON
/// serialization errors. Preparation also rejects aggregate decoded blob data
/// over the local 15,000,000-byte request budget.
pub async fn prepare_payload(
    model: &Model,
    context: &TranscriptContext,
    options: &BedrockOptions,
    ambient_env: &dyn Env,
    disable_preferred_strict_tools: bool,
) -> Result<BedrockPayload, BedrockPrepareError> {
    let normalized = crate::transcript::collapse_system_messages(context);
    let cache_retention = resolve_bedrock_cache_retention(
        options.base.cache_retention,
        options.base.env.as_ref(),
        ambient_env,
    );
    let initial_prompt = crate::transcript::get_initial_system_message(normalized.messages())
        .map(crate::text::get_system_message_text);
    let tools = convert::convert_tool_config(
        &crate::transcript::get_current_tools(normalized.messages()),
        options.tool_choice.as_ref(),
        supports_strict_mode(model),
        disable_preferred_strict_tools,
    )?;
    let blob_representation = if options.base.on_payload.is_some() {
        convert::BlobRepresentation::IndexedJson
    } else {
        convert::BlobRepresentation::CompactBase64
    };
    let mut blob_budget = convert::BlobBudget::new();
    let messages = convert::convert_messages(
        &normalized,
        model,
        cache_retention,
        options.base.env.as_ref(),
        ambient_env,
        blob_representation,
        &mut blob_budget,
    )?;
    let system = build_system_prompt(
        initial_prompt.as_deref(),
        model,
        cache_retention,
        options.base.env.as_ref(),
        ambient_env,
    );

    let mut inference_config = Map::new();
    let inference_max_tokens = options
        .base
        .max_tokens
        .or_else(|| is_anthropic_claude_model(model).then_some(model.max_tokens));
    if let Some(max_tokens) = inference_max_tokens {
        inference_config.insert("maxTokens".into(), Value::from(max_tokens));
    }
    if let Some(temperature) = options.base.temperature {
        inference_config.insert("temperature".into(), Value::from(temperature));
    }

    let mut input = Map::new();
    input.insert("modelId".into(), Value::from(model.id.clone()));
    input.insert("messages".into(), Value::Array(messages));
    if let Some(system) = system {
        input.insert("system".into(), Value::Array(system));
    }
    input.insert("inferenceConfig".into(), Value::Object(inference_config));
    if let Some(tool_config) = tools.tool_config {
        input.insert("toolConfig".into(), tool_config);
    }
    if let Some(fields) = build_additional_model_request_fields(model, options, ambient_env) {
        input.insert("additionalModelRequestFields".into(), fields);
    }
    if let Some(metadata) = &options.request_metadata {
        let metadata = metadata
            .iter()
            .map(|(key, value)| (key.to_owned(), Value::from(value)))
            .collect::<Map<_, _>>();
        // The caller contract is validated at the boundary, before any hook
        // can drop or replace the pair; the hook replacement itself is
        // validated in the serializer.
        convert::validate_request_metadata(&metadata)?;
        input.insert("requestMetadata".into(), Value::Object(metadata));
    }

    let mut input = Value::Object(input);
    let hook_replaced_payload = if let Some(hook) = &options.base.on_payload
        && let Some(next) = hook(&input, model).await
    {
        input = next;
        true
    } else {
        false
    };
    convert::serialize_command_input(
        input,
        blob_representation,
        hook_replaced_payload,
        &mut blob_budget,
    )
    .map(|wire| BedrockPayload {
        path: wire.path,
        body: wire.body,
        has_preferred_strict_tools: tools.has_preferred_strict_tools,
    })
}

/// `resolveCacheRetention`: the option, else provider-env `PI_CACHE_RETENTION=long`,
/// else short. As in pi, the scoped env falls back to the injected ambient env.
fn resolve_bedrock_cache_retention(
    cache_retention: Option<CacheRetention>,
    env: Option<&Map<String, Value>>,
    ambient_env: &dyn Env,
) -> CacheRetention {
    cache_retention.unwrap_or_else(|| {
        if env_value("PI_CACHE_RETENTION", env, ambient_env).as_deref() == Some("long") {
            CacheRetention::Long
        } else {
            CacheRetention::Short
        }
    })
}

/// `supportsStrictMode` compatibility flag.
fn supports_strict_mode(model: &Model) -> bool {
    model
        .compat
        .as_ref()
        .and_then(|compat| compat.get("supportsStrictMode"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// The lowercased id/name plus pi's punctuation-to-dash variants.
fn model_match_candidates(model_id: &str, model_name: Option<&str>) -> Vec<String> {
    let values: Vec<&str> = model_name.map_or_else(|| vec![model_id], |name| vec![model_id, name]);
    values
        .into_iter()
        .flat_map(|value| {
            let lower = value.to_lowercase();
            let mut dashed = String::with_capacity(lower.len());
            let mut in_separator_run = false;
            for c in lower.chars() {
                let separator = crate::text::is_js_whitespace(c) || matches!(c, '_' | '.' | ':');
                match (separator, in_separator_run) {
                    (true, false) => dashed.push('-'),
                    (true, true) => {}
                    (false, _) => dashed.push(c),
                }
                in_separator_run = separator;
            }
            [lower, dashed]
        })
        .collect()
}

fn any_candidate(model: &Model, needles: &[&str]) -> bool {
    model_match_candidates(&model.id, Some(model.name.as_str()))
        .iter()
        .any(|candidate| needles.iter().any(|needle| candidate.contains(needle)))
}

/// `supportsAdaptiveThinking`.
#[must_use]
pub(crate) fn supports_adaptive_thinking(model_id: &str, model_name: Option<&str>) -> bool {
    model_match_candidates(model_id, model_name)
        .iter()
        .any(|candidate| {
            [
                "opus-4-6",
                "opus-4-7",
                "opus-4-8",
                "opus-5",
                "sonnet-4-6",
                "sonnet-5",
                "haiku-5",
                "fable-5",
            ]
            .iter()
            .any(|needle| candidate.contains(needle))
        })
}

/// `supportsNativeXhighEffort`.
fn supports_native_xhigh_effort(model: &Model) -> bool {
    any_candidate(
        model,
        &[
            "opus-4-7", "opus-4-8", "opus-5", "sonnet-5", "haiku-5", "fable-5",
        ],
    )
}

/// `supportsThinkingBlockBinding`.
fn supports_thinking_block_binding(model: &Model) -> bool {
    any_candidate(
        model,
        &[
            "opus-4-7", "opus-4-8", "opus-5", "sonnet-5", "haiku-5", "fable-5",
        ],
    )
}

/// `isAnthropicClaudeModel`.
#[must_use]
pub(crate) fn is_anthropic_claude_model(model: &Model) -> bool {
    let id = model.id.to_lowercase();
    let name = model.name.to_lowercase();
    id.contains("anthropic.claude")
        || id.contains("anthropic/claude")
        || name.contains("anthropic.claude")
        || name.contains("anthropic/claude")
        || name.contains("claude")
}

/// `supportsPromptCaching`.
pub(crate) fn supports_prompt_caching(
    model: &Model,
    env: Option<&Map<String, Value>>,
    ambient_env: &dyn Env,
) -> bool {
    let candidates = model_match_candidates(&model.id, Some(model.name.as_str()));
    let has_claude = candidates
        .iter()
        .any(|candidate| candidate.contains("claude"));
    if !has_claude {
        return env_value("AWS_BEDROCK_FORCE_CACHE", env, ambient_env).as_deref() == Some("1");
    }
    candidates.iter().any(|candidate| {
        ["fable-5", "opus-5", "sonnet-5", "haiku-5"]
            .iter()
            .any(|needle| candidate.contains(needle))
            || candidate.contains("-4-")
            || candidate.contains("claude-3-7-sonnet")
            || candidate.contains("claude-3-5-haiku")
    })
}

/// `buildSystemPrompt`.
fn build_system_prompt(
    system_prompt: Option<&str>,
    model: &Model,
    cache_retention: CacheRetention,
    env: Option<&Map<String, Value>>,
    ambient_env: &dyn Env,
) -> Option<Vec<Value>> {
    let system_prompt = system_prompt.filter(|prompt| !prompt.is_empty());
    let mut blocks = vec![json!({ "text": crate::text::sanitize_surrogates(system_prompt?) })];
    if cache_retention != CacheRetention::None && supports_prompt_caching(model, env, ambient_env) {
        let mut cache_point = Map::new();
        cache_point.insert("type".into(), Value::from("default"));
        if cache_retention == CacheRetention::Long {
            cache_point.insert("ttl".into(), Value::from("1h"));
        }
        blocks.push(json!({ "cachePoint": cache_point }));
    }
    Some(blocks)
}

/// `getConfiguredBedrockRegion`.
fn configured_region(options: &BedrockOptions, ambient_env: &dyn Env) -> Option<String> {
    options
        .region
        .clone()
        .filter(|region| !region.is_empty())
        .or_else(|| env_value("AWS_REGION", options.base.env.as_ref(), ambient_env))
        .filter(|region| !region.is_empty())
        .or_else(|| env_value("AWS_DEFAULT_REGION", options.base.env.as_ref(), ambient_env))
        .filter(|region| !region.is_empty())
}

/// `isGovCloudBedrockTarget`.
fn is_govcloud_bedrock_target(
    model: &Model,
    options: &BedrockOptions,
    ambient_env: &dyn Env,
) -> bool {
    if configured_region(options, ambient_env)
        .is_some_and(|region| region.to_lowercase().starts_with("us-gov-"))
    {
        return true;
    }
    let model_id = model.id.to_lowercase();
    model_id.starts_with("us-gov.") || model_id.starts_with("arn:aws-us-gov:")
}

/// `mapThinkingLevelToEffort`.
fn map_thinking_level_to_effort(model: &Model, level: ThinkingLevel) -> String {
    if level == ThinkingLevel::Xhigh && supports_native_xhigh_effort(model) {
        return "xhigh".into();
    }
    if let Some(ThinkingLevelMapValue::Value(mapped)) = model
        .thinking_level_map
        .as_ref()
        .and_then(|map| map.value_for(level.as_str()))
    {
        return mapped.clone();
    }
    match level {
        ThinkingLevel::Minimal | ThinkingLevel::Low => "low",
        ThinkingLevel::Medium => "medium",
        ThinkingLevel::High | ThinkingLevel::Xhigh | ThinkingLevel::Max => "high",
    }
    .into()
}

/// Claude's adaptive/budget `additionalModelRequestFields` branch.
fn build_claude_additional_model_request_fields(
    model: &Model,
    options: &BedrockOptions,
    reasoning: ThinkingLevel,
    ambient_env: &dyn Env,
) -> Value {
    let govcloud = is_govcloud_bedrock_target(model, options, ambient_env);
    let display = (!govcloud).then(|| {
        options
            .thinking_display
            .unwrap_or(BedrockThinkingDisplay::Summarized)
    });
    let use_block_binding = !govcloud && supports_thinking_block_binding(model);
    let adaptive = supports_adaptive_thinking(&model.id, Some(model.name.as_str()));
    let mut result = if adaptive {
        let mut thinking = Map::new();
        thinking.insert("type".into(), Value::from("adaptive"));
        if let Some(display) = display {
            thinking.insert("display".into(), Value::from(display.as_str()));
        }
        if use_block_binding {
            thinking.insert(
                "block_binding".into(),
                json!({ "prefix_mismatch_behavior": "drop_block" }),
            );
        }
        let mut result = Map::new();
        result.insert("thinking".into(), Value::Object(thinking));
        result.insert(
            "output_config".into(),
            json!({ "effort": map_thinking_level_to_effort(model, reasoning) }),
        );
        if use_block_binding {
            result.insert(
                "anthropic_beta".into(),
                json!(["thinking-binding-controls-2026-08-01"]),
            );
        }
        result
    } else {
        let default_budget = match reasoning {
            ThinkingLevel::Minimal => 1024,
            ThinkingLevel::Low => 2048,
            ThinkingLevel::Medium => 8192,
            ThinkingLevel::High | ThinkingLevel::Xhigh | ThinkingLevel::Max => 16384,
        };
        let custom_level = match reasoning {
            ThinkingLevel::Xhigh | ThinkingLevel::Max => ThinkingLevel::High,
            other => other,
        };
        let custom = options
            .thinking_budgets
            .and_then(|budgets| match custom_level {
                ThinkingLevel::Minimal => budgets.minimal,
                ThinkingLevel::Low => budgets.low,
                ThinkingLevel::Medium => budgets.medium,
                ThinkingLevel::High | ThinkingLevel::Xhigh | ThinkingLevel::Max => budgets.high,
            });
        let mut thinking = Map::new();
        thinking.insert("type".into(), Value::from("enabled"));
        thinking.insert(
            "budget_tokens".into(),
            Value::from(custom.unwrap_or(default_budget)),
        );
        if let Some(display) = display {
            thinking.insert("display".into(), Value::from(display.as_str()));
        }
        let mut result = Map::new();
        result.insert("thinking".into(), Value::Object(thinking));
        result
    };
    if !adaptive && options.interleaved_thinking.unwrap_or(true) {
        result.insert(
            "anthropic_beta".into(),
            json!(["interleaved-thinking-2025-05-14"]),
        );
    }
    Value::Object(result)
}

/// `buildAdditionalModelRequestFields`.
fn build_additional_model_request_fields(
    model: &Model,
    options: &BedrockOptions,
    ambient_env: &dyn Env,
) -> Option<Value> {
    if !model.reasoning {
        return None;
    }
    let candidates = model_match_candidates(&model.id, Some(model.name.as_str()));
    let is_openai_gpt = candidates
        .iter()
        .any(|candidate| candidate.contains("gpt-"));
    if !is_anthropic_claude_model(model) && !is_openai_gpt {
        let level = options.reasoning.map_or("off", ThinkingLevel::as_str);
        let mapped = model
            .thinking_level_map
            .as_ref()
            .and_then(|map| map.value_for(level));
        return match mapped {
            Some(ThinkingLevelMapValue::Value(effort)) => {
                Some(json!({ "reasoning_effort": effort }))
            }
            _ => None,
        };
    }
    let reasoning = options.reasoning?;
    if is_anthropic_claude_model(model) {
        return Some(build_claude_additional_model_request_fields(
            model,
            options,
            reasoning,
            ambient_env,
        ));
    }
    if candidates
        .iter()
        .any(|candidate| candidate.contains("gpt-oss"))
    {
        let effort = match reasoning {
            ThinkingLevel::Minimal | ThinkingLevel::Low => "low",
            ThinkingLevel::Medium => "medium",
            ThinkingLevel::High | ThinkingLevel::Xhigh | ThinkingLevel::Max => "high",
        };
        return Some(json!({ "reasoning_effort": effort }));
    }
    let mapped = model
        .thinking_level_map
        .as_ref()
        .and_then(|map| map.value_for(reasoning.as_str()));
    let effort = match mapped {
        Some(ThinkingLevelMapValue::Value(mapped)) => mapped.clone(),
        _ => match reasoning {
            ThinkingLevel::Minimal | ThinkingLevel::Low => "low".into(),
            ThinkingLevel::Medium => "medium".into(),
            ThinkingLevel::High => "high".into(),
            ThinkingLevel::Xhigh => "xhigh".into(),
            ThinkingLevel::Max => "max".into(),
        },
    };
    Some(json!({ "reasoning": { "effort": effort } }))
}
