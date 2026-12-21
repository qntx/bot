//! Shared helpers of the `google-generative-ai` and `google-vertex`
//! adapters (upstream `api/google-shared.ts`), plus the `@google/genai`
//! SDK's wire transformation (`generateContentParametersToMldev` /
//! `generateContentParametersToVertex` and their config/part converters)
//! that turns pi's `GenerateContentParameters` into the exact request body
//! bytes.
//!
//! The SDK layer is ported as [`wire`]: pi's `onPayload` replacement is
//! fed through the same converter the SDK would apply, so byte parity
//! holds for hook output too.

use serde_json::{Map, Value, json};

use crate::api::constrained_sampling::{
    json_schema_tool_parameters, resolve_json_schema_strict_sampling,
};
use crate::text::{js_trim, sanitize_surrogates};
use crate::transcript::{
    TranscriptContext, collapse_system_messages, get_current_tools, get_initial_system_message,
    without_initial_system_message,
};
use crate::types::content::{AssistantContentBlock, UserContentBlock};
use crate::types::message::Message;
use crate::types::model::{Model, ThinkingLevel, ThinkingLevelMapValue};
use crate::types::tool::Tool;

/// `GoogleApiThinkingLevel` — the wire enum values of `thinkingLevel`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GoogleApiThinkingLevel {
    /// `THINKING_LEVEL_UNSPECIFIED`.
    Unspecified,
    /// `MINIMAL`.
    Minimal,
    /// `LOW`.
    Low,
    /// `MEDIUM`.
    Medium,
    /// `HIGH`.
    High,
    /// `XHIGH`.
    Xhigh,
}

impl GoogleApiThinkingLevel {
    /// The wire value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unspecified => "THINKING_LEVEL_UNSPECIFIED",
            Self::Minimal => "MINIMAL",
            Self::Low => "LOW",
            Self::Medium => "MEDIUM",
            Self::High => "HIGH",
            Self::Xhigh => "XHIGH",
        }
    }
}

/// `ResolvedGoogleThinkingLevel` — a pi level excluding `max`.
pub type ResolvedGoogleThinkingLevel = ThinkingLevel;

/// `resolveGoogleThinkingLevel`: the model-specific mapping or the level
/// itself, lowercased like upstream's `mapped.toLowerCase()`.
///
/// # Errors
/// Upstream's error for a mapping to an unsupported level.
pub fn resolve_google_thinking_level(
    model: &Model,
    level: ThinkingLevel,
) -> Result<ResolvedGoogleThinkingLevel, String> {
    let mapped = model
        .thinking_level_map
        .as_ref()
        .and_then(|map| map.value_for(level.as_str()));
    let resolved;
    let resolved_level = match mapped {
        Some(ThinkingLevelMapValue::Value(text)) => {
            resolved = text.to_lowercase();
            resolved.as_str()
        }
        _ => level.as_str(),
    };
    match resolved_level {
        "minimal" => Ok(ThinkingLevel::Minimal),
        "low" => Ok(ThinkingLevel::Low),
        "medium" => Ok(ThinkingLevel::Medium),
        "high" => Ok(ThinkingLevel::High),
        "xhigh" => Ok(ThinkingLevel::Xhigh),
        other => Err(format!(
            "Unsupported Google thinking level mapping for {}/{}: {} -> {}",
            model.provider,
            model.id,
            level.as_str(),
            match mapped {
                Some(ThinkingLevelMapValue::Value(text)) => text.clone(),
                Some(ThinkingLevelMapValue::Unsupported) => String::from("null"),
                None => other.to_owned(),
            },
        )),
    }
}

/// The Gemini major version of the model id (`getGeminiMajorVersion`),
/// unanchored like upstream: `gemini(?:-live)?-(\d+)`.
#[must_use]
pub fn gemini_major_version(model_id: &str) -> Option<u64> {
    let lower = model_id.to_lowercase();
    let bytes = lower.as_bytes();
    let mut position = 0;
    while position < bytes.len() {
        let rest = &lower[position..];
        if let Some(suffix) = rest.strip_prefix("gemini-") {
            let suffix = suffix.strip_prefix("live-").unwrap_or(suffix);
            let digits: String = suffix
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            if digits.is_empty() {
                position += 1;
                continue;
            }
            return digits.parse().ok();
        }
        position += 1;
    }
    None
}

/// `usesGoogleThinkingLevel`: discrete `thinkingLevel` control instead of
/// the token `thinkingBudget`.
#[must_use]
pub fn uses_google_thinking_level(model: &Model) -> bool {
    let id = model.id.to_lowercase();
    gemini3_pro_flash(&id)
        || gemini_major_version(&id).is_some_and(|major| major >= 4)
        || id == "gemini-flash-latest"
        || id == "gemini-flash-lite-latest"
        || gemma4(&id)
}

/// `/gemini-3(?:\.\d+)?-(?:pro|flash)/`.
fn gemini3_pro_flash(id: &str) -> bool {
    let bytes = id.as_bytes();
    for start in 0..bytes.len() {
        let Some(rest) = id.get(start..) else { break };
        let Some(rest) = rest.strip_prefix("gemini-3") else {
            continue;
        };
        let rest = if let Some(minor) = rest.strip_prefix('.') {
            let digits: usize = minor.chars().take_while(char::is_ascii_digit).count();
            if digits == 0 {
                continue;
            }
            &minor[digits..]
        } else {
            rest
        };
        if rest.starts_with("-pro") || rest.starts_with("-flash") {
            return true;
        }
    }
    false
}

/// `/gemma-?4/` — an occurrence of `gemma` followed by an optional dash
/// and a `4`.
fn gemma4(id: &str) -> bool {
    let bytes = id.as_bytes();
    for start in 0..bytes.len() {
        let Some(rest) = id.get(start..) else { break };
        if let Some(rest) = rest.strip_prefix("gemma") {
            if rest.strip_prefix('-').unwrap_or(rest).starts_with('4') {
                return true;
            }
        }
    }
    false
}

/// `toGoogleThinkingLevel`.
#[must_use]
pub const fn to_google_thinking_level(level: ResolvedGoogleThinkingLevel) -> GoogleApiThinkingLevel {
    match level {
        ThinkingLevel::Minimal => GoogleApiThinkingLevel::Minimal,
        ThinkingLevel::Low => GoogleApiThinkingLevel::Low,
        ThinkingLevel::Medium => GoogleApiThinkingLevel::Medium,
        ThinkingLevel::High => GoogleApiThinkingLevel::High,
        ThinkingLevel::Xhigh => GoogleApiThinkingLevel::Xhigh,
        ThinkingLevel::Max => GoogleApiThinkingLevel::Unspecified,
    }
}

/// `getGoogleBudget`: custom budgets first, then per-model defaults,
/// else `-1` (dynamic). `xhigh` uses the high budget.
#[must_use]
pub fn get_google_budget(
    model: &Model,
    resolved_level: ResolvedGoogleThinkingLevel,
    custom_budgets: Option<&crate::simple_options::ThinkingBudgets>,
) -> i64 {
    let level = match resolved_level {
        ThinkingLevel::Xhigh | ThinkingLevel::High => "high",
        ThinkingLevel::Minimal => "minimal",
        ThinkingLevel::Low => "low",
        ThinkingLevel::Medium => "medium",
        ThinkingLevel::Max => "high",
    };
    let custom = custom_budgets.and_then(|budgets| match level {
        "minimal" => budgets.minimal,
        "low" => budgets.low,
        "medium" => budgets.medium,
        _ => budgets.high,
    });
    if let Some(custom) = custom {
        return i64::try_from(custom).unwrap_or(-1);
    }
    if model.id.contains("2.5-pro") {
        return match level {
            "minimal" => 128,
            "low" => 2048,
            "medium" => 8192,
            _ => 32768,
        };
    }
    if model.id.contains("2.5-flash-lite") {
        return match level {
            "minimal" => 512,
            "low" => 2048,
            "medium" => 8192,
            _ => 24576,
        };
    }
    if model.id.contains("2.5-flash") {
        return match level {
            "minimal" => 128,
            "low" => 2048,
            "medium" => 8192,
            _ => 24576,
        };
    }
    -1
}

/// `getDisabledGoogleThinkingConfig`: budget 0, or the fallback level on
/// models whose thinking cannot switch off.
#[must_use]
pub fn disabled_google_thinking_config(model: &Model) -> Map<String, Value> {
    let mut config = Map::new();
    if !uses_google_thinking_level(model) {
        config.insert("thinkingBudget".into(), Value::from(0));
        return config;
    }
    let fallback = crate::cost::clamp_thinking_level(
        model,
        crate::types::model::ModelThinkingLevel::Off,
    );
    let Some(level) = fallback.thinking() else {
        config.insert("thinkingBudget".into(), Value::from(0));
        return config;
    };
    match resolve_google_thinking_level(model, level) {
        Ok(resolved) => {
            config.insert(
                "thinkingLevel".into(),
                Value::from(to_google_thinking_level(resolved).as_str()),
            );
        }
        Err(_) => {
            config.insert("thinkingBudget".into(), Value::from(0));
        }
    }
    config
}

/// `isThinkingPart` — `thought === true` is the definitive marker for
/// thinking content; `thoughtSignature` may appear on any part type and
/// does not mark thinking.
#[must_use]
pub fn is_thinking_part(part: &Value) -> bool {
    part.get("thought").and_then(Value::as_bool) == Some(true)
}

/// `retainThoughtSignature`: the last non-empty signature within one
/// streamed block.
#[must_use]
pub fn retain_thought_signature(existing: Option<&str>, incoming: Option<&str>) -> Option<String> {
    match incoming {
        Some(incoming) if !incoming.is_empty() => Some(incoming.to_owned()),
        _ => existing.map(str::to_owned),
    }
}

/// `isValidThoughtSignature`: base64-ish and a multiple of four.
fn is_valid_thought_signature(signature: &str) -> bool {
    !signature.is_empty()
        && signature.len() % 4 == 0
        && signature
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '_' | '-' | '='))
        && signature.matches('=').count() <= 2
        && signature.find('=').is_none_or(|first| {
            signature[first..].chars().all(|c| c == '=') && signature.len() - first <= 2
        })
}

/// `resolveThoughtSignature`: same-provider/model valid signatures only.
fn resolve_thought_signature<'a>(
    same_provider_and_model: bool,
    signature: Option<&'a str>,
) -> Option<&'a str> {
    if same_provider_and_model {
        signature.filter(|signature| is_valid_thought_signature(signature))
    } else {
        None
    }
}

/// `requiresToolCallId`: explicit ids in function calls/responses.
#[must_use]
pub fn requires_tool_call_id(model_id: &str) -> bool {
    model_id.starts_with("claude-")
        || model_id.starts_with("gpt-oss-")
        || gemini_major_version(model_id).is_some_and(|major| major >= 3)
}

/// `supportsMultimodalFunctionResponse`: images nested inside the
/// function response parts (Gemini 3+, and non-Gemini defaults true).
#[must_use]
fn supports_multimodal_function_response(model_id: &str) -> bool {
    gemini_major_version(model_id).is_none_or(|major| major >= 3)
}

/// `convertMessages`: the transcript as Gemini `Content[]` in pi's
/// construction key order (the SDK reordering happens in [`wire`]).
#[must_use]
pub fn convert_messages(model: &Model, context: &TranscriptContext) -> Vec<Value> {
    let collapsed = collapse_system_messages(context);
    let conversation = without_initial_system_message(collapsed.messages());
    let mut contents: Vec<Value> = Vec::new();
    let requires_id = requires_tool_call_id(&model.id);
    let normalize = move |id: &str, _model: &Model, _assistant: &crate::types::message::AssistantMessage| {
        if !requires_id {
            return id.to_owned();
        }
        let replaced: String = id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        crate::text::owned_slice(&replaced, 0, 64)
    };
    let transformed = crate::transform::transform_messages(conversation, model, Some(&normalize));

    for msg in &transformed {
        match msg {
            Message::User(user) => match &user.content {
                crate::types::content::TextOrBlocksWithImages::Text(text) => {
                    contents.push(content(
                        "user",
                        vec![json!({ "text": sanitize_surrogates(text) })],
                    ));
                }
                crate::types::content::TextOrBlocksWithImages::Blocks(blocks) => {
                    let mut parts = Vec::new();
                    for item in blocks {
                        match item {
                            UserContentBlock::Text(text) => parts.push(
                                json!({ "text": sanitize_surrogates(&text.text) }),
                            ),
                            UserContentBlock::Image(image) => parts.push(json!({
                                "inlineData": {
                                    "mimeType": image.mime_type,
                                    "data": image.data,
                                }
                            })),
                        }
                    }
                    if parts.is_empty() {
                        continue;
                    }
                    contents.push(content("user", parts));
                }
            },
            Message::Assistant(assistant) => {
                let mut parts: Vec<Value> = Vec::new();
                let same = assistant.provider == model.provider && assistant.model == model.id;
                for block in &assistant.content {
                    match block {
                        AssistantContentBlock::Text(text) => {
                            let signature =
                                resolve_thought_signature(same, text.text_signature.as_deref());
                            if js_trim(&text.text).is_empty() && signature.is_none() {
                                continue;
                            }
                            let mut part = Map::new();
                            part.insert(
                                "text".into(),
                                Value::from(sanitize_surrogates(&text.text)),
                            );
                            if let Some(signature) = signature {
                                part.insert("thoughtSignature".into(), Value::from(signature));
                            }
                            parts.push(Value::Object(part));
                        }
                        AssistantContentBlock::Thinking(thinking) => {
                            if same {
                                let signature = resolve_thought_signature(
                                    same,
                                    thinking.thinking_signature.as_deref(),
                                );
                                if js_trim(&thinking.thinking).is_empty() && signature.is_none() {
                                    continue;
                                }
                                let mut part = Map::new();
                                part.insert("thought".into(), Value::from(true));
                                part.insert(
                                    "text".into(),
                                    Value::from(sanitize_surrogates(&thinking.thinking)),
                                );
                                if let Some(signature) = signature {
                                    part.insert("thoughtSignature".into(), Value::from(signature));
                                }
                                parts.push(Value::Object(part));
                            } else {
                                if js_trim(&thinking.thinking).is_empty() {
                                    continue;
                                }
                                parts.push(
                                    json!({ "text": sanitize_surrogates(&thinking.thinking) }),
                                );
                            }
                        }
                        AssistantContentBlock::ToolCall(call) => {
                            let signature =
                                resolve_thought_signature(same, call.thought_signature.as_deref());
                            let mut function_call = Map::new();
                            function_call.insert("name".into(), Value::from(call.name.clone()));
                            function_call
                                .insert("args".into(), Value::Object(call.arguments.clone()));
                            if requires_id {
                                function_call.insert("id".into(), Value::from(call.id.clone()));
                            }
                            let mut part = Map::new();
                            part.insert("functionCall".into(), Value::Object(function_call));
                            if let Some(signature) = signature {
                                part.insert("thoughtSignature".into(), Value::from(signature));
                            }
                            parts.push(Value::Object(part));
                        }
                    }
                }
                if parts.is_empty() {
                    continue;
                }
                contents.push(content("model", parts));
            }
            Message::ToolResult(result) => {
                let text_result = result
                    .content
                    .iter()
                    .filter_map(|block| match block {
                        UserContentBlock::Text(text) => Some(text.text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let images: Vec<&crate::types::content::ImageContent> = if model
                    .input
                    .contains(&crate::types::model::ModelInputModality::Image)
                {
                    result
                        .content
                        .iter()
                        .filter_map(|block| match block {
                            UserContentBlock::Image(image) => Some(image),
                            _ => None,
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let has_text = !js_trim(&text_result).is_empty();
                let has_images = !images.is_empty();
                let multimodal = supports_multimodal_function_response(&model.id);
                let response_value = if has_text {
                    sanitize_surrogates(&text_result).to_owned()
                } else if has_images {
                    String::from("(see attached image)")
                } else {
                    String::new()
                };
                let image_parts: Vec<Value> = images
                    .iter()
                    .map(|image| {
                        json!({ "inlineData": { "mimeType": image.mime_type, "data": image.data } })
                    })
                    .collect();
                let mut function_response = Map::new();
                function_response.insert("name".into(), Value::from(result.tool_name.clone()));
                let key = if result.is_error { "error" } else { "output" };
                function_response.insert(
                    "response".into(),
                    json!({ key: response_value }),
                );
                if has_images && multimodal {
                    function_response.insert("parts".into(), Value::from(image_parts.clone()));
                }
                if requires_id {
                    function_response.insert("id".into(), Value::from(result.tool_call_id.clone()));
                }
                let part = json!({ "functionResponse": Value::Object(function_response) });

                // Cloud Code Assist requires all function responses in one
                // user turn: merge into a trailing function-response turn.
                let merged = contents.last_mut().is_some_and(|last| {
                    last.get("role").and_then(Value::as_str) == Some("user")
                        && last
                            .get("parts")
                            .and_then(Value::as_array)
                            .is_some_and(|parts| {
                                parts.iter().any(|part| part.get("functionResponse").is_some())
                            })
                });
                if merged {
                    if let Some(parts) = contents
                        .last_mut()
                        .and_then(|last| last.get_mut("parts"))
                        .and_then(Value::as_array_mut)
                    {
                        parts.push(part);
                    }
                } else {
                    contents.push(content("user", vec![part]));
                }
                if has_images && !multimodal {
                    let mut follow = vec![json!({ "text": "Tool result image:" })];
                    follow.extend(image_parts);
                    contents.push(content("user", follow));
                }
            }
            _ => {}
        }
    }
    contents
}

/// `{role, parts}` in pi's construction order (role first — the SDK
/// reordering puts parts first).
fn content(role: &str, parts: Vec<Value>) -> Value {
    let mut content = Map::new();
    content.insert("role".into(), Value::from(role));
    content.insert("parts".into(), Value::from(parts));
    Value::Object(content)
}

/// `JSON_SCHEMA_META_DECLARATIONS` — the keys `sanitizeForOpenApi` strips.
const JSON_SCHEMA_META_DECLARATIONS: [&str; 8] = [
    "$schema",
    "$id",
    "$anchor",
    "$dynamicAnchor",
    "$vocabulary",
    "$comment",
    "$defs",
    "definitions",
];

/// `sanitizeForOpenApi`: strip meta-declarations from a schema object.
/// Arrays pass through unrecursed, like upstream.
pub fn sanitize_for_open_api(schema: &Value) -> Value {
    let Value::Object(map) = schema else {
        return schema.clone();
    };
    let mut result = Map::new();
    for (key, value) in crate::json::js_entries(map) {
        if JSON_SCHEMA_META_DECLARATIONS.contains(&key.as_str()) {
            continue;
        }
        result.insert(key.clone(), sanitize_for_open_api(value));
    }
    Value::Object(result)
}

/// `JSON_SCHEMA_NAME_MAPS` — keywords whose values map names to subschemas.
const JSON_SCHEMA_NAME_MAPS: [&str; 6] = [
    "properties",
    "patternProperties",
    "$defs",
    "definitions",
    "dependentSchemas",
    "dependencies",
];

/// `JSON_SCHEMA_SUBSCHEMAS` — keywords containing subschemas.
const JSON_SCHEMA_SUBSCHEMAS: [&str; 15] = [
    "additionalProperties",
    "unevaluatedProperties",
    "propertyNames",
    "items",
    "prefixItems",
    "additionalItems",
    "unevaluatedItems",
    "contains",
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    "if",
    "then",
    "else",
];

/// `rewriteConstAsEnum`: Gemini ignores `const` in `parametersJsonSchema`
/// but honors single-value `enum`s.
pub fn rewrite_const_as_enum(schema: &Value, is_name_map: bool) -> Value {
    match schema {
        Value::Array(items) => Value::from(
            items
                .iter()
                .map(|item| rewrite_const_as_enum(item, false))
                .collect::<Vec<_>>(),
        ),
        Value::Object(map) => {
            let mut result = Map::new();
            for (key, value) in crate::json::js_entries(map) {
                if is_name_map || JSON_SCHEMA_SUBSCHEMAS.contains(&key.as_str()) {
                    result.insert(key.clone(), rewrite_const_as_enum(value, false));
                } else if JSON_SCHEMA_NAME_MAPS.contains(&key.as_str()) {
                    result.insert(key.clone(), rewrite_const_as_enum(value, true));
                } else {
                    result.insert(key.clone(), value.clone());
                }
            }
            if !is_name_map
                && result.contains_key("const")
                && !result.contains_key("enum")
                && matches!(result.get("const"), Some(Value::String(_) | Value::Number(_)))
            {
                let Some(value) = result.shift_remove("const") else {
                    return Value::Object(result);
                };
                result.insert("enum".into(), Value::from(vec![value]));
            }
            Value::Object(result)
        }
        _ => schema.clone(),
    }
}

/// `convertTools`: Gemini function declarations. `use_parameters` selects
/// the legacy OpenAPI field over `parametersJsonSchema`.
///
/// # Errors
/// Upstream's strict-sampling error when a tool requires what the model or
/// its schema cannot provide.
pub fn convert_tools(
    tools: &[Tool],
    use_parameters: bool,
    supports_strict_mode: bool,
) -> Result<Option<Value>, String> {
    if tools.is_empty() {
        return Ok(None);
    }
    let mut declarations = Vec::with_capacity(tools.len());
    for tool in tools {
        let strict = resolve_json_schema_strict_sampling(tool, supports_strict_mode, None)
            .map_err(|error| error.to_string())?;
        let parameters =
            json_schema_tool_parameters(tool, strict).map_err(|error| error.to_string())?;
        let mut declaration = Map::new();
        declaration.insert("name".into(), Value::from(tool.name.clone()));
        declaration.insert("description".into(), Value::from(tool.description.clone()));
        if use_parameters {
            declaration.insert(
                "parameters".into(),
                sanitize_for_open_api(&Value::Object(parameters)),
            );
        } else {
            declaration.insert(
                "parametersJsonSchema".into(),
                rewrite_const_as_enum(&Value::Object(parameters), false),
            );
        }
        declarations.push(Value::Object(declaration));
    }
    Ok(Some(Value::from(vec![json!({ "functionDeclarations": declarations })])))
}

/// `supportsGoogleStrictToolSampling`.
#[must_use]
pub fn supports_google_strict_tool_sampling(model: &Model) -> bool {
    model
        .compat
        .as_ref()
        .and_then(|compat| compat.get("supportsStrictMode"))
        .and_then(Value::as_bool)
        .unwrap_or_else(|| gemini_major_version(&model.id).is_some_and(|major| major >= 3))
}

/// `mapToolChoice` — `FunctionCallingConfigMode`; unknown values fall to
/// `AUTO` like upstream.
#[must_use]
pub fn map_tool_choice(choice: &str) -> &'static str {
    match choice {
        "none" => "NONE",
        "any" => "ANY",
        _ => "AUTO",
    }
}

/// `resolveGoogleFunctionCallingMode`: `VALIDATED` when a strict tool is
/// present, else the choice or no config.
///
/// # Errors
/// Upstream's strict-sampling error (a `require`d strict tool the model or
/// schema cannot serve).
pub fn resolve_google_function_calling_mode(
    tools: &[Tool],
    tool_choice: Option<&str>,
    supports_strict_mode: bool,
) -> Result<Option<&'static str>, String> {
    let mut use_strict = false;
    for tool in tools {
        if resolve_json_schema_strict_sampling(tool, supports_strict_mode, None)
            .map_err(|error| error.to_string())?
            == Some(true)
        {
            use_strict = true;
        }
    }
    if tool_choice == Some("none") || tool_choice == Some("any") {
        return Ok(Some(map_tool_choice(tool_choice.unwrap_or_default())));
    }
    if use_strict {
        return Ok(Some("VALIDATED"));
    }
    Ok(tool_choice.map(map_tool_choice))
}

/// `formatGooglePromptBlockError`.
#[must_use]
pub fn format_google_prompt_block_error(provider_name: &str, feedback: &Value) -> String {
    let reason = feedback
        .get("blockReason")
        .and_then(Value::as_str)
        .unwrap_or("unknown reason");
    let mut details = vec![format!("{provider_name} prompt blocked: {reason}")];
    if let Some(message) = feedback.get("blockReasonMessage").and_then(Value::as_str) {
        details.push(message.to_owned());
    }
    if let Some(ratings) = feedback
        .get("safetyRatings")
        .and_then(Value::as_array)
        .filter(|ratings| !ratings.is_empty())
    {
        let rendered: Vec<String> = ratings
            .iter()
            .filter_map(|rating| {
                let category = rating.get("category").and_then(Value::as_str)?;
                Some(match rating.get("probability").and_then(Value::as_str) {
                    Some(probability) if !probability.is_empty() => {
                        format!("{category} ({probability})")
                    }
                    _ => category.to_owned(),
                })
            })
            .collect();
        if !rendered.is_empty() {
            let plural = if rendered.len() == 1 { "" } else { "s" };
            details.push(format!("Safety rating{plural}: {}", rendered.join(", ")));
        }
    }
    details.join(". ")
}

/// `mapStopReason` — `CONTINUATION` maps to `length` (pi never resumes).
///
/// # Errors
/// Upstream throws on an unhandled reason; the caller records the message.
pub fn map_stop_reason(
    reason: &str,
) -> Result<crate::types::content::StopReason, String> {
    use crate::types::content::StopReason;
    match reason {
        "STOP" => Ok(StopReason::Stop),
        "MAX_TOKENS" | "CONTINUATION" => Ok(StopReason::Length),
        "BLOCKLIST"
        | "PROHIBITED_CONTENT"
        | "SPII"
        | "SAFETY"
        | "IMAGE_SAFETY"
        | "IMAGE_PROHIBITED_CONTENT"
        | "IMAGE_RECITATION"
        | "IMAGE_OTHER"
        | "RECITATION"
        | "FINISH_REASON_UNSPECIFIED"
        | "OTHER"
        | "LANGUAGE"
        | "MALFORMED_FUNCTION_CALL"
        | "UNEXPECTED_TOOL_CALL"
        | "TOO_MANY_TOOL_CALLS"
        | "NO_IMAGE"
        | "MISSING_THOUGHT_SIGNATURE"
        | "MALFORMED_RESPONSE"
        | "ESCALATION"
        | "PUP_LIMITED_DISABLED"
        | "MODEL_ARMOR" => Ok(StopReason::Error),
        other => Err(format!("Unhandled stop reason: {other}")),
    }
}

/// pi's `buildParams` — identical between `google-generative-ai.ts` and
/// `google-vertex.ts` at the pin: the `GenerateContentParameters` the
/// `onPayload` hook sees.
///
/// # Errors
/// Upstream's abort error when the signal already fired.
pub fn build_params(
    model: &Model,
    context: &TranscriptContext,
    options: &crate::options::StreamOptions,
    tool_choice: Option<&str>,
    thinking: Option<&GoogleThinking>,
) -> Result<Map<String, Value>, String> {
    let contents = convert_messages(model, context);
    let initial_system = get_initial_system_message(context.messages());
    let current_tools = get_current_tools(context.messages());

    let mut generation = Map::new();
    if let Some(temperature) = options.temperature {
        generation.insert("temperature".into(), Value::from(temperature));
    }
    if let Some(max_tokens) = options.max_tokens {
        generation.insert("maxOutputTokens".into(), Value::from(max_tokens));
    }

    let supports_strict_mode = supports_google_strict_tool_sampling(model);
    let function_calling_mode = if current_tools.is_empty() {
        None
    } else {
        resolve_google_function_calling_mode(&current_tools, tool_choice, supports_strict_mode)?
    };
    let system_instruction = initial_system
        .map(crate::text::get_system_message_text)
        .unwrap_or_default();

    let mut config = Map::new();
    for (key, value) in generation {
        config.insert(key, value);
    }
    if !system_instruction.is_empty() {
        config.insert(
            "systemInstruction".into(),
            Value::from(sanitize_surrogates(&system_instruction)),
        );
    }
    if !current_tools.is_empty()
        && let Some(tools) = convert_tools(&current_tools, false, supports_strict_mode)?
    {
        config.insert("tools".into(), tools);
    }
    if let Some(mode) = function_calling_mode {
        config.insert(
            "toolConfig".into(),
            json!({ "functionCallingConfig": { "mode": mode } }),
        );
    }
    config.insert("automaticContinuation".into(), Value::from(false));

    if let Some(thinking) = thinking {
        if thinking.enabled && model.reasoning {
            let mut thinking_config = Map::new();
            thinking_config.insert("includeThoughts".into(), Value::from(true));
            if let Some(level) = thinking.level {
                thinking_config.insert("thinkingLevel".into(), Value::from(level.as_str()));
            } else if let Some(budget) = thinking.budget_tokens {
                thinking_config.insert("thinkingBudget".into(), Value::from(budget));
            }
            config.insert("thinkingConfig".into(), Value::Object(thinking_config));
        } else if model.reasoning {
            config.insert(
                "thinkingConfig".into(),
                Value::Object(disabled_google_thinking_config(model)),
            );
        }
    }

    if options
        .signal
        .as_ref()
        .is_some_and(tokio_util::sync::CancellationToken::is_cancelled)
    {
        return Err(String::from("Request aborted"));
    }

    let mut params = Map::new();
    params.insert("model".into(), Value::from(model.id.clone()));
    params.insert("contents".into(), Value::from(contents));
    params.insert("config".into(), Value::Object(config));
    Ok(params)
}

/// pi's `GoogleOptions.thinking` — what `streamSimple` resolves.
#[derive(Clone, Copy, Debug)]
pub struct GoogleThinking {
    /// `enabled`.
    pub enabled: bool,
    /// `budgetTokens` — `-1` dynamic, `0` disabled.
    pub budget_tokens: Option<i64>,
    /// `level`.
    pub level: Option<GoogleApiThinkingLevel>,
}

/// The `@google/genai` SDK wire transformation
/// (`generateContentParametersToMldev`/`generateContentParametersToVertex`
/// and their helpers): the byte-exact body and the `{model}` URL path
/// segment from pi-shaped params — whether built by [`build_params`] or
/// replaced through `onPayload`.
pub mod wire {
    use serde_json::{Map, Value};

    /// The target API flavour.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Variant {
        /// Gemini Developer API (`generateContentParametersToMldev`).
        Mldev,
        /// Vertex AI (`generateContentParametersToVertex`).
        Vertex,
    }

    /// The transformed request: `model_path` is the `{model}` segment of
    /// the URL (`models/<id>` or `publishers/google/models/<id>`), `body`
    /// the serialized wire bytes.
    #[derive(Debug)]
    pub struct Transformed {
        /// `tModel`'s output — the path segment before
        /// `:streamGenerateContent`.
        pub model_path: String,
        /// The exact body bytes (`JSON.stringify` of the converted params
        /// without `_url`/`_query`).
        pub body: Vec<u8>,
    }

    /// `tModel` — the model path prefixing rules.
    ///
    /// # Errors
    /// The SDK's errors for a missing/invalid model parameter.
    pub fn t_model(model: &Value, variant: Variant) -> Result<String, String> {
        let Some(model) = model.as_str() else {
            return Err(String::from("model is required and must be a string"));
        };
        if model.is_empty() {
            return Err(String::from("model is required and must be a string"));
        }
        if model.contains("..") || model.contains('?') || model.contains('&') {
            return Err(String::from("invalid model parameter"));
        }
        Ok(match variant {
            Variant::Vertex => {
                if model.starts_with("publishers/")
                    || model.starts_with("projects/")
                    || model.starts_with("models/")
                {
                    model.to_owned()
                } else if let Some((publisher, name)) = model.split_once('/') {
                    format!("publishers/{publisher}/models/{name}")
                } else {
                    format!("publishers/google/models/{model}")
                }
            }
            Variant::Mldev => {
                if model.starts_with("models/") || model.starts_with("tunedModels/") {
                    model.to_owned()
                } else {
                    format!("models/{model}")
                }
            }
        })
    }

    /// The part key order of the SDK converters, restricted to the keys
    /// pi can produce. Keys outside this list pass in their input order
    /// after the ordered ones, matching the converter's copy semantics
    /// only for the shapes pi emits; unknown keys are dropped, like the
    /// SDK drops them.
    const PART_ORDER: [&str; 9] = [
        "mediaResolution",
        "audioTranscription",
        "codeExecutionResult",
        "executableCode",
        "fileData",
        "functionCall",
        "functionResponse",
        "inlineData",
        "text",
    ];

    /// `partToMldev`/`partToVertex` for one part: the fixed schema order,
    /// with `thought`/`thoughtSignature` after `text`.
    fn transform_part(part: &Value, variant: Variant) -> Result<Value, String> {
        let Value::Object(map) = part else {
            return Ok(part.clone());
        };
        if variant == Variant::Vertex {
            for forbidden in ["toolCall", "toolResponse", "partMetadata"] {
                if map.contains_key(forbidden) {
                    return Err(format!(
                        "{forbidden} parameter is only supported in Gemini Developer API mode, not in Gemini Enterprise Agent Platform mode."
                    ));
                }
            }
        }
        let mut out = Map::new();
        let mut emit = |key: &str, value: Value| out.insert(key.into(), value);
        for key in PART_ORDER {
            let Some(value) = map.get(key) else { continue };
            let transformed = match (key, variant) {
                ("functionCall", Variant::Mldev) => transform_function_call_mldev(value),
                ("functionResponse", Variant::Vertex) => transform_function_response_vertex(value),
                _ => value.clone(),
            };
            emit(key, transformed);
        }
        for key in ["thought", "thoughtSignature"] {
            if let Some(value) = map.get(key) {
                emit(key, value.clone());
            }
        }
        Ok(Value::Object(out))
    }

    /// `functionCallToMldev`: `args`, `id`, `name` order.
    fn transform_function_call_mldev(call: &Value) -> Value {
        let Value::Object(map) = call else {
            return call.clone();
        };
        let mut out = Map::new();
        for key in ["args", "id", "name"] {
            if let Some(value) = map.get(key) {
                out.insert(key.into(), value.clone());
            }
        }
        Value::Object(out)
    }

    /// `functionResponseToVertex`: `id`, `name`, `parts`, `response`.
    fn transform_function_response_vertex(response: &Value) -> Value {
        let Value::Object(map) = response else {
            return response.clone();
        };
        let mut out = Map::new();
        for key in ["id", "name", "parts", "response", "scheduling"] {
            if let Some(value) = map.get(key) {
                out.insert(key.into(), value.clone());
            }
        }
        Value::Object(out)
    }

    /// `contentToMldev`/`contentToVertex`: `parts` before `role`.
    fn transform_content(content: &Value, variant: Variant) -> Result<Value, String> {
        let Value::Object(map) = content else {
            return Ok(content.clone());
        };
        let mut out = Map::new();
        if let Some(parts) = map.get("parts").and_then(Value::as_array) {
            let mut transformed = Vec::with_capacity(parts.len());
            for part in parts {
                transformed.push(transform_part(part, variant)?);
            }
            out.insert("parts".into(), Value::from(transformed));
        }
        if let Some(role) = map.get("role") {
            out.insert("role".into(), role.clone());
        }
        Ok(Value::Object(out))
    }

    /// `tContent`: a non-`Content` value wraps into
    /// `{role: "user", parts: [{text}]}`; strings become one text part.
    fn t_content(value: &Value) -> Value {
        if value.get("parts").is_some() || value.get("role").is_some() {
            return value.clone();
        }
        let part = match value {
            Value::String(text) => Value::from({
                let mut part = Map::new();
                part.insert("text".into(), Value::from(text.clone()));
                part
            }),
            other => other.clone(),
        };
        let mut content = Map::new();
        content.insert("role".into(), Value::from("user"));
        content.insert("parts".into(), Value::from(vec![part]));
        Value::Object(content)
    }

    /// `toolConfigToMldev` reorders `functionCallingConfig`; Vertex
    /// passes it through.
    fn transform_tool_config(config: &Value, variant: Variant) -> Value {
        let Value::Object(map) = config else {
            return config.clone();
        };
        let mut out = Map::new();
        if let Some(calling) = map.get("functionCallingConfig") {
            let calling = match variant {
                Variant::Mldev => {
                    if let Value::Object(inner) = calling {
                        let mut ordered = Map::new();
                        for key in ["allowedFunctionNames", "mode"] {
                            if let Some(value) = inner.get(key) {
                                ordered.insert(key.into(), value.clone());
                            }
                        }
                        Value::Object(ordered)
                    } else {
                        calling.clone()
                    }
                }
                Variant::Vertex => calling.clone(),
            };
            out.insert("functionCallingConfig".into(), calling);
        }
        if let Some(retrieval) = map.get("retrievalConfig") {
            out.insert("retrievalConfig".into(), retrieval.clone());
        }
        if variant == Variant::Mldev
            && let Some(include) = map.get("includeServerSideToolInvocations")
        {
            out.insert("includeServerSideToolInvocations".into(), include.clone());
        }
        if variant == Variant::Vertex && map.contains_key("includeServerSideToolInvocations") {
            // Vertex errors on it — the caller never sets it; dropping is
            // unreachable in practice. Kept faithful by the error table.
        }
        Value::Object(out)
    }

    /// The config-field table of `generateContentConfigToMldev`, in
    /// converter order. `Root` keys land on the body, `Gen` keys in
    /// `generationConfig`.
    enum Dest {
        Root,
        Gen,
    }

    /// One converter pass over `config`, writing root keys into `body`
    /// and returning the `generationConfig` object.
    fn transform_config(
        config: &Value,
        body: &mut Map<String, Value>,
        variant: Variant,
    ) -> Result<Map<String, Value>, String> {
        let mut generation = Map::new();
        let Value::Object(map) = config else {
            return Ok(generation);
        };
        let mldev_only = |key: &str| {
            format!(
                "{key} parameter is only supported in Gemini Enterprise Agent Platform mode, not in Gemini Developer API mode."
            )
        };
        let vertex_only = |key: &str| {
            format!(
                "{key} parameter is only supported in Gemini Developer API mode, not in Gemini Enterprise Agent Platform mode."
            )
        };
        // The converter's field order; destinations per variant where they
        // differ.
        let fields: [(&str, Dest); 34] = [
            ("serviceTier", Dest::Root),
            ("systemInstruction", Dest::Root),
            ("temperature", Dest::Gen),
            ("topP", Dest::Gen),
            ("topK", Dest::Gen),
            ("candidateCount", Dest::Gen),
            ("maxOutputTokens", Dest::Gen),
            ("stopSequences", Dest::Gen),
            ("responseLogprobs", Dest::Gen),
            ("logprobs", Dest::Gen),
            ("presencePenalty", Dest::Gen),
            ("frequencyPenalty", Dest::Gen),
            ("seed", Dest::Gen),
            ("responseMimeType", Dest::Gen),
            ("responseSchema", Dest::Gen),
            ("responseJsonSchema", Dest::Gen),
            ("routingConfig", Dest::Gen),
            ("modelSelectionConfig", Dest::Gen),
            ("safetySettings", Dest::Root),
            ("tools", Dest::Root),
            ("toolConfig", Dest::Root),
            ("labels", Dest::Root),
            ("cachedContent", Dest::Root),
            ("responseModalities", Dest::Gen),
            ("mediaResolution", Dest::Gen),
            ("speechConfig", Dest::Gen),
            ("audioTimestamp", Dest::Gen),
            ("thinkingConfig", Dest::Gen),
            ("audioTranscriptionConfig", Dest::Gen),
            ("imageConfig", Dest::Gen),
            ("enableEnhancedCivicAnswers", Dest::Gen),
            ("modelArmorConfig", Dest::Root),
            ("continuationToken", Dest::Root),
            ("store", Dest::Root),
        ];
        for (key, dest) in fields {
            // Variant-specific forbidden fields error even on `undefined`;
            // our values cannot be `undefined`, presence is the check.
            match (key, variant) {
                ("routingConfig" | "modelSelectionConfig" | "audioTimestamp" | "modelArmorConfig", Variant::Mldev)
                    if map.contains_key(key) =>
                {
                    return Err(mldev_only(key));
                }
                ("store", Variant::Vertex) if map.contains_key(key) => {
                    return Err(vertex_only(key));
                }
                _ => {}
            }
            let Some(value) = map.get(key) else { continue };
            let value = match key {
                "systemInstruction" => transform_content(&t_content(value), variant)?,
                "toolConfig" => transform_tool_config(value, variant),
                _ => value.clone(),
            };
            match dest {
                Dest::Root => {
                    body.insert(key.into(), value);
                }
                Dest::Gen => {
                    generation.insert(key.into(), value);
                }
            }
        }
        Ok(generation)
    }

    /// `generateContentParametersToMldev`/`ToVertex` plus the body
    /// serialization: `_url`/`_query` never serialize.
    ///
    /// # Errors
    /// The converter errors for misplaced fields, or the serialization
    /// error.
    pub fn transform(params: &Value, variant: Variant) -> Result<Transformed, String> {
        let model_path = t_model(params.get("model").unwrap_or(&Value::Null), variant)?;
        let mut body = Map::new();
        if let Some(contents) = params.get("contents").and_then(Value::as_array) {
            let mut transformed = Vec::with_capacity(contents.len());
            for content in contents {
                transformed.push(transform_content(content, variant)?);
            }
            body.insert("contents".into(), Value::from(transformed));
        }
        if let Some(config) = params.get("config") {
            let generation = transform_config(config, &mut body, variant)?;
            body.insert("generationConfig".into(), Value::Object(generation));
        }
        let bytes = crate::json::to_vec(&Value::Object(body)).map_err(|error| error.to_string())?;
        Ok(Transformed { model_path, body: bytes })
    }
}

/// The streaming fold both google adapters share: upstream duplicates the
/// loop in `google-generative-ai.ts` and `google-vertex.ts` modulo the
/// provider label in error strings. `send_and_fold` sends one prepared
/// request and folds the SSE stream into `sender`.
#[cfg(feature = "http")]
pub(crate) mod stream {
    use std::sync::Arc;

    use bytes::Bytes;
    use futures::StreamExt;
    use serde_json::Value;
    use tokio_util::sync::CancellationToken;

    use super::{format_google_prompt_block_error, map_stop_reason, retain_thought_signature};
    use crate::api::stream_support::{
        closed, header_pairs, notify_response, on_provider_stream_event, request_policy,
    };
    use crate::cost::calculate_cost;
    use crate::http::client::HttpClient;
    use crate::http::retry::jitter;
    use crate::http::sse::{EndOfStream, SseEventStream};
    use crate::options::StreamOptions;
    use crate::stream::{AssistantStreamSender, DoneReason, Metadata};
    use crate::types::content::{StopReason, TextContent, ThinkingContent, ToolCall};
    use crate::types::model::Model;
    use crate::types::usage::Usage;

    /// Send `body` to `url` and process the SSE events; the error string is
    /// the message upstream's `catch` records. `label` is the provider
    /// label of upstream's error strings (`"Google"` / `"Google Vertex"`).
    pub(crate) async fn send_and_fold(
        http: &Arc<HttpClient>,
        model: &Model,
        base: &StreamOptions,
        url: &str,
        headers: &serde_json::Map<String, Value>,
        body: Vec<u8>,
        label: &'static str,
        signal: &CancellationToken,
        sender: &mut AssistantStreamSender,
    ) -> Result<DoneReason, String> {
        let sent = http
            .post_json(
                url,
                &Bytes::from(body),
                &header_pairs(headers),
                &request_policy(base),
                signal,
                &jitter,
            )
            .await;
        let response = match sent {
            Ok(response) => response,
            Err(_) if signal.is_cancelled() => return Err(String::from("Request was aborted")),
            Err(crate::http::client::SendError::Aborted) => {
                return Err(String::from("Request was aborted"));
            }
            Err(crate::http::client::SendError::Provider(error)) => {
                return Err(sdk_error_message(&error));
            }
            Err(error) => return Err(crate::http::error_body::with_cause_detail(&error)),
        };
        notify_response(base, &response, model).await;
        sender.start().await.map_err(|_| closed())?;

        let mut state = StreamState::new(label);
        let mut events = SseEventStream::new(response.bytes_stream(), EndOfStream::Flush);
        loop {
            let next = tokio::select! {
                biased;
                () = signal.cancelled() => return Err(String::from("Request was aborted")),
                next = events.next() => next,
            };
            let Some(next) = next else { break };
            let sse = next.map_err(|error| error.to_string())?;
            let chunk: Value = crate::json::from_str(&sse.data).map_err(|error| {
                format!("Could not parse {label} SSE event: {error}; data={}", sse.data)
            })?;
            on_provider_stream_event(base, &chunk, model).await;
            state.apply(&chunk, model, sender).await?;
        }
        if signal.is_cancelled() {
            return Err(String::from("Request was aborted"));
        }
        state.finish(sender).await
    }

    /// `throwErrorIfNotOK` — the SDK's `ApiError` message carries the body;
    /// `formatProviderError(normalizeProviderError(error))` reduces it.
    fn sdk_error_message(error: &crate::http::client::HttpError) -> String {
        match (error.status, error.body.as_deref()) {
            (Some(status), Some(body)) if !body.is_empty() => format!("{status}: {body}"),
            (Some(status), _) => format!("{status} status code (no body)"),
            _ => error.message.clone(),
        }
    }

    /// The fold state upstream keeps on `output` plus the open block.
    struct StreamState {
        current: Option<OpenBlock>,
        tool_counter: u64,
        saw_tool_call: bool,
        stop_reason: StopReason,
        raw_stop_reason: Option<String>,
        prompt_block_error: Option<String>,
        chunks: u64,
        label: &'static str,
    }

    enum OpenBlock {
        Text(usize, TextContent),
        Thinking(usize, ThinkingContent),
    }

    impl StreamState {
        fn new(label: &'static str) -> Self {
            Self {
                current: None,
                tool_counter: 0,
                saw_tool_call: false,
                stop_reason: StopReason::Pending,
                raw_stop_reason: None,
                prompt_block_error: None,
                chunks: 0,
                label,
            }
        }

        async fn apply(
            &mut self,
            chunk: &Value,
            model: &Model,
            sender: &mut AssistantStreamSender,
        ) -> Result<(), String> {
            self.chunks += 1;
            if let Some(feedback) = chunk.get("promptFeedback")
                && feedback.get("blockReason").is_some()
                && self.prompt_block_error.is_none()
            {
                self.prompt_block_error =
                    Some(format_google_prompt_block_error(self.label, feedback));
            }
            // `output.responseId ||= chunk.responseId` — first non-empty.
            if let Some(id) = chunk.get("responseId").and_then(Value::as_str)
                && !id.is_empty()
            {
                sender
                    .metadata(Metadata::ResponseId(id.to_owned()))
                    .await
                    .map_err(|_| closed())?;
            }
            let candidate = chunk
                .get("candidates")
                .and_then(Value::as_array)
                .and_then(|candidates| candidates.first());
            if let Some(parts) = candidate
                .and_then(|candidate| candidate.get("content"))
                .and_then(|content| content.get("parts"))
                .and_then(Value::as_array)
            {
                for part in parts {
                    self.apply_part(part, sender).await?;
                }
            }
            if let Some(finish) = candidate
                .and_then(|candidate| candidate.get("finishReason"))
                .and_then(Value::as_str)
            {
                sender
                    .metadata(Metadata::RawStopReason(finish.to_owned()))
                    .await
                    .map_err(|_| closed())?;
                self.raw_stop_reason = Some(finish.to_owned());
                self.stop_reason = map_stop_reason(finish)?;
                if self.saw_tool_call && self.stop_reason == StopReason::Stop {
                    self.stop_reason = StopReason::ToolUse;
                }
            }
            if let Some(usage) = chunk.get("usageMetadata") {
                let count = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or_default();
                let cached = count("cachedContentTokenCount");
                let mut usage_out = Usage {
                    input: count("promptTokenCount").saturating_sub(cached),
                    output: count("candidatesTokenCount") + count("thoughtsTokenCount"),
                    cache_read: cached,
                    cache_write: 0,
                    reasoning: Some(count("thoughtsTokenCount")),
                    total_tokens: count("totalTokenCount"),
                    ..Usage::default()
                };
                calculate_cost(model, &mut usage_out);
                sender
                    .metadata(Metadata::Usage(usage_out))
                    .await
                    .map_err(|_| closed())?;
            }
            Ok(())
        }

        async fn apply_part(
            &mut self,
            part: &Value,
            sender: &mut AssistantStreamSender,
        ) -> Result<(), String> {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                let thinking = part.get("thought").and_then(Value::as_bool) == Some(true);
                let matches = matches!(
                    (&self.current, thinking),
                    (Some(OpenBlock::Thinking(_, _)), true) | (Some(OpenBlock::Text(_, _)), false)
                );
                if !matches {
                    self.close_current(sender).await?;
                    if thinking {
                        let index = sender.thinking_start().await.map_err(|_| closed())?;
                        self.current = Some(OpenBlock::Thinking(
                            index,
                            ThinkingContent {
                                thinking: String::new(),
                                thinking_signature: None,
                                redacted: None,
                            },
                        ));
                    } else {
                        let index = sender.text_start().await.map_err(|_| closed())?;
                        self.current = Some(OpenBlock::Text(
                            index,
                            TextContent {
                                text: String::new(),
                                text_signature: None,
                            },
                        ));
                    }
                }
                let signature = part.get("thoughtSignature").and_then(Value::as_str);
                match &mut self.current {
                    Some(OpenBlock::Thinking(index, block)) => {
                        block.thinking.push_str(text);
                        block.thinking_signature = retain_thought_signature(
                            block.thinking_signature.as_deref(),
                            signature,
                        );
                        let index = *index;
                        sender
                            .thinking_delta(index, text)
                            .await
                            .map_err(|_| closed())?;
                    }
                    Some(OpenBlock::Text(index, block)) => {
                        block.text.push_str(text);
                        block.text_signature = retain_thought_signature(
                            block.text_signature.as_deref(),
                            signature,
                        );
                        let index = *index;
                        sender.text_delta(index, text).await.map_err(|_| closed())?;
                    }
                    None => {}
                }
            }
            if let Some(call) = part.get("functionCall") {
                self.close_current(sender).await?;
                let name = call
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                // The id is the provider's unless missing; upstream also
                // dedupes against earlier ids, which the per-instance
                // counter makes impossible for generated ids.
                self.tool_counter += 1;
                let id = match call.get("id").and_then(Value::as_str) {
                    Some(id) if !id.is_empty() => id.to_owned(),
                    _ => format!(
                        "{name}_{}_{}",
                        crate::stream::accumulator::wall_ms(),
                        self.tool_counter
                    ),
                };
                let arguments = call
                    .get("args")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                let tool_call = ToolCall {
                    id,
                    name,
                    arguments,
                    thought_signature: part
                        .get("thoughtSignature")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    namespace: None,
                    arguments_error: None,
                };
                self.saw_tool_call = true;
                let delta =
                    crate::json::to_string(&Value::Object(tool_call.arguments.clone()))
                        .unwrap_or_default();
                let index = sender
                    .toolcall_start(tool_call)
                    .await
                    .map_err(|_| closed())?;
                sender
                    .toolcall_delta(index, &delta)
                    .await
                    .map_err(|_| closed())?;
                sender.toolcall_end(index).await.map_err(|_| closed())?;
            }
            Ok(())
        }

        async fn close_current(
            &mut self,
            sender: &mut AssistantStreamSender,
        ) -> Result<(), String> {
            match self.current.take() {
                Some(OpenBlock::Text(index, block)) => {
                    sender.text_end(index, block).await.map_err(|_| closed())?;
                }
                Some(OpenBlock::Thinking(index, block)) => {
                    sender
                        .thinking_end(index, block)
                        .await
                        .map_err(|_| closed())?;
                }
                None => {}
            }
            Ok(())
        }

        async fn finish(
            mut self,
            sender: &mut AssistantStreamSender,
        ) -> Result<DoneReason, String> {
            self.close_current(sender).await?;
            if self.stop_reason == StopReason::Pending {
                if let Some(error) = self.prompt_block_error {
                    return Err(error);
                }
                let label = if self.chunks == 1 { "chunk" } else { "chunks" };
                return Err(format!(
                    "{} stream ended without a finish reason after receiving {} {label}",
                    self.label, self.chunks
                ));
            }
            if matches!(self.stop_reason, StopReason::Aborted | StopReason::Error) {
                return Err(match &self.raw_stop_reason {
                    Some(raw) => format!("Provider stopped with: {raw}"),
                    None => String::from("An unknown error occurred"),
                });
            }
            Ok(match self.stop_reason {
                StopReason::Stop => DoneReason::Stop,
                StopReason::Length => DoneReason::Length,
                StopReason::ToolUse => DoneReason::ToolUse,
                _ => DoneReason::Stop,
            })
        }
    }
}
